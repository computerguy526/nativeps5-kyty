#ifndef KYTY_GRAPHICS_PSM_INDIRECT_THREADS_H_
#define KYTY_GRAPHICS_PSM_INDIRECT_THREADS_H_

// psm: NPS5_PSM_INDIRECT_THREADS, thread-count indirect dispatches converted on the GPU (psm_compute.mm). Pure: the CPU twin
// of the conversion, the record layout, and the guard kernel's text (tests/psm/psm_indirect_threads_test.mm runs it).

#include <cstdint>

namespace Libs::Graphics::Psm::Compute {

// NPS5_PSM_INDIRECT_THREADS=1 (default off): a DISPATCH_INDIRECT whose arguments are thread counts (initiator bit 5) reaches
// Dispatch as indirect instead of being read by the command processor (CommandProcessor::ExecDispatchIndirect reads them with
// ReadGuestForCp, which waits for the GPU when the GPU wrote them: RenderExecutor::IndirectThreadsOnGpu answers this word).
// Dispatch then reads clean arguments itself (no wait) and converts GPU-written ones on the GPU: the guard pass rounds the
// thread counts up to group counts for dispatchThreadgroupsWithIndirectBuffer and keeps a copy of the thread counts, which
// the program reads through a device address (ShaderComputeInputInfo::dispatch_dimensions_indirect, the
// KYTY_INDIRECT_THREADS_GPU codegen of the Vulkan path).
[[nodiscard]] bool IndirectThreadsOnGpu() noexcept;

// NPS5_PSM_INDIRECT_THREADS=2: per record, the command processor asks IndirectThreadsOnGpuAt (psm_compute.mm) before it
// reads the counts. Converted on the GPU are only records whose writer is the command buffer being recorded (a CPU read
// would commit it and wait for all of it) or that stores through pointers are learned to write (PointerMayWrite); every
// other record is read by the command processor as with the word off (a writer in an older, committed tick: it waits
// for that tick, no commit), so it runs as a plain thread-dimension dispatch with no guard pass and no barrier.
// =1: every thread-count record is converted (wolvperf19: ~330 guard passes a frame, GPU +10.6 ms).
enum class ThreadsRoute : uint8_t { Cpu, CpuAfterWait, GpuOpenTick, GpuPointer };
// write_tick: the uncompleted tick that last wrote the record (0: none); open_tick: Sync::CurrentTick().
[[nodiscard]] inline ThreadsRoute RouteIndirectThreads(int mode, uint64_t write_tick, uint64_t open_tick,
                                                       bool pointer_may_write) noexcept {
	if (mode == 1) {
		return write_tick != 0 && write_tick >= open_tick ? ThreadsRoute::GpuOpenTick : ThreadsRoute::GpuPointer;
	}
	if (mode >= 2) {
		if (write_tick != 0 && write_tick >= open_tick) {
			return ThreadsRoute::GpuOpenTick;
		}
		if (pointer_may_write) {
			return ThreadsRoute::GpuPointer;
		}
	}
	return write_tick != 0 ? ThreadsRoute::CpuAfterWait : ThreadsRoute::Cpu;
}
[[nodiscard]] inline bool RouteOnGpu(ThreadsRoute route) noexcept {
	return route == ThreadsRoute::GpuOpenTick || route == ThreadsRoute::GpuPointer;
}
// Counts of IndirectThreadsOnGpuAt by route ("[psm] totals": "at cp open/ptr/wait/clean").
struct ThreadsRouteStats {
	uint64_t open_tick = 0, pointer = 0, after_wait = 0, clean = 0;
};
[[nodiscard]] ThreadsRouteStats GetThreadsRouteStats() noexcept;

// The groups of `size` threads that cover `threads` threads, per axis (a size of 0 counts as 1; no overflow at 2^32 - 1).
inline void ThreadsToGroups(const uint32_t threads[3], const uint32_t size[3], uint32_t groups[3]) {
	for (int axis = 0; axis < 3; axis++) {
		const uint32_t each = size[axis] > 1u ? size[axis] : 1u;
		groups[axis]        = threads[axis] / each + (threads[axis] % each != 0u ? 1u : 0u);
	}
}

// Where the guard pass of a thread-count indirect dispatch writes (Memory::Alloc'd record, IndirectThreadsRecordBytes):
// dwords 0-2 the group counts (the indirect arguments), 3 the loop budget (buffer 5's .w), 4-6 the thread counts the
// program reads (at IndirectThreadsOffset), 7 unused.
inline constexpr uint64_t IndirectThreadsRecordBytes = 32;
inline constexpr uint64_t IndirectThreadsOffset      = 16;
// The shader-data dwords of such a dispatch (dispatch_thread_dword): the device address of the thread counts, low and high.
inline void IndirectThreadsShaderData(uint64_t record_gpu_address, uint32_t out[3]) {
	const uint64_t address = record_gpu_address + IndirectThreadsOffset;
	out[0]                 = static_cast<uint32_t>(address);
	out[1]                 = static_cast<uint32_t>(address >> 32u);
	out[2]                 = 0;
}

// The guard pass for indirect arguments that are thread counts (psm_guard of psm_compute.mm plus the conversion). Rounds the
// thread counts up to groups of the guest's group size (l.sx..sz), refuses implausible groups (zeroes them, counts in hits[0]),
// writes the loop budget at dword 3 and keeps the thread counts at dword 4 (IndirectThreadsOffset) for the program.
// Buffers: 0 the guest's {x, y, z}, 1 the record, 2 the limits (GuardThreadsLimits), 3 two counters.
struct GuardThreadsLimits {
	uint32_t groups, words;
	uint64_t total, work;
	uint32_t tpg, pad;
	uint32_t size[3], pad2;
};
static_assert(sizeof(GuardThreadsLimits) == 48);
inline constexpr const char* GuardThreadsSource =
    "#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "struct Limits { uint groups; uint words; ulong total; ulong work; uint tpg; uint pad; uint sx; uint sy; uint sz; uint pad2; };\n"
     "kernel void psm_guard_threads(const device uint* s [[buffer(0)]], device uint* d [[buffer(1)]],\n"
     "                      constant Limits& l [[buffer(2)]], device atomic_uint* hits [[buffer(3)]],\n"
     "                      uint i [[thread_position_in_grid]]) {\n"
     "  if (i != 0) return;\n"
     "  uint3 t = uint3(s[0], s[1], s[2]);\n"
     "  uint3 size = max(uint3(l.sx, l.sy, l.sz), uint3(1u));\n"
     "  uint3 g = t / size + select(uint3(0u), uint3(1u), (t % size) != uint3(0u));\n"
     "  bool ok = all(g <= uint3(l.groups)) && ulong(g.x) * ulong(g.y) * ulong(g.z) <= l.total;\n"
     "  if (!ok) { g = uint3(0); atomic_fetch_add_explicit(hits, 1u, memory_order_relaxed); }\n"
     "  d[0] = g.x; d[1] = g.y; d[2] = g.z;\n"
     "  uint b = 0xffffffffu;\n"
     "  if (l.words != 0u) {\n"
     "    ulong threads = max(ulong(g.x) * ulong(g.y) * ulong(g.z), 1ul) * ulong(max(l.tpg, 1u));\n"
     "    ulong each = l.work / (threads * ulong(l.words));\n"
     "    b = each >= 0xfffffffful ? 0xffffffffu : each == 0ul ? 1u : uint(each);\n"
     "    if (b < 262144u) atomic_fetch_add_explicit(hits + 1, 1u, memory_order_relaxed);\n"
     "  }\n"
     "  d[3] = b;\n"
     "  d[4] = t.x; d[5] = t.y; d[6] = t.z; d[7] = 0u;\n"
     "}\n";

} // namespace Libs::Graphics::Psm::Compute

#endif // KYTY_GRAPHICS_PSM_INDIRECT_THREADS_H_
