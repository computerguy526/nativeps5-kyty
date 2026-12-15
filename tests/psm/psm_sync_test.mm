// psm_sync: ticks, completion operations (labels, interrupts), CP memory packets and the fence
// chain on a real device. The device, memory and pass packages are small stand-ins; all data is
// generated.
// psm-src: src/graphics/psm/psm_sync.mm
// psm-src: src/common/flightRec.cpp

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_dump_copy.h"
#include "graphics/psm/psm_guard.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_pass.h"
#include "graphics/psm/psm_present_order.h"
#include "graphics/psm/psm_present_shader.h"
#include "graphics/psm/psm_sync.h"
#include "graphics/psm/psm_target.h"
#include "psm_test.h"
#include "keel/stall.h"

#include <atomic>
#include <mutex>
#include <vector>

namespace Guest {
uint64_t g_bias = 0;
uint64_t (*g_call_guest)(uint64_t, const uint64_t*) = nullptr;
} // namespace Guest

namespace Libs::Graphics::Psm {

// --- stand-ins ----------------------------------------------------------------------------------
namespace {
id<MTLCommandBuffer>         g_cb      = nil;
id<MTLComputeCommandEncoder> g_compute = nil;
id<MTLBlitCommandEncoder>    g_blit    = nil;
id<MTLRenderCommandEncoder>  g_render  = nil;
id<MTLBuffer>                g_memory  = nil;
constexpr uint64_t           Base      = uint64_t {1} << 32u;
constexpr uint64_t           Bytes     = uint64_t {8} << 20u;
struct Write {
	uint64_t begin, end, tick;
};
std::vector<Write> g_writes;
int                g_metadata = 0;
// NPS5_PSM_WRITE_NOTE_ONCE stand-ins
int      g_note_once      = 0;
bool     g_versions_read  = false;
uint64_t g_surface_epoch  = 1, g_surface_changes = 0;
bool     g_notes_change   = false; // NoteMemoryWritten changes something each time (negative control)
int      g_memory_notes   = 0;
uint64_t g_counts[16]     = {};
} // namespace

void Unsupported(const char* what) {
	std::fprintf(stderr, "unsupported: %s\n", what);
}
void FatalGpu(const char* why, int) {
	std::fprintf(stderr, "FAIL fatal: %s\n", why);
	std::_Exit(3);
}
Counters& GetCounters() noexcept {
	static Counters counters;
	return counters;
}
id<MTLDevice> Device() noexcept {
	return PsmTest::Device();
}
bool CommandBufferOpen() noexcept {
	return g_cb != nil;
}
id<MTLCommandBuffer> CommandBuffer() {
	if (g_cb == nil) {
		g_cb = [PsmTest::Queue() commandBuffer];
	}
	return g_cb;
}
void EndEncoders() {
	if (g_render != nil) {
		Sync::OnRenderEncoderEnd(g_render);
		[g_render endEncoding];
		g_render = nil;
	}
	if (g_compute != nil) {
		Sync::OnComputeEncoderEnd(g_compute);
		[g_compute endEncoding];
		g_compute = nil;
	}
	if (g_blit != nil) {
		Sync::OnBlitEncoderEnd(g_blit);
		[g_blit endEncoding];
		g_blit = nil;
	}
}
id<MTLComputeCommandEncoder> ComputeEncoder() {
	if (g_compute == nil) {
		EndEncoders();
		g_compute = [CommandBuffer()
		    computeCommandEncoderWithDispatchType:Sync::OpenConcurrent()
		                                              ? MTLDispatchTypeConcurrent
		                                              : MTLDispatchTypeSerial];
		Sync::OnComputeEncoderBegin(g_compute);
	}
	return g_compute;
}
id<MTLBlitCommandEncoder> BlitEncoder() {
	if (g_blit == nil) {
		EndEncoders();
		g_blit = [CommandBuffer() blitCommandEncoder];
		Sync::OnBlitEncoderBegin(g_blit);
	}
	return g_blit;
}
uint64_t Commit(const char*) {
	if (g_cb == nil) {
		return 0;
	}
	EndEncoders();
	const auto tick = Sync::OnCommit(g_cb);
	[g_cb commit];
	g_cb = nil;
	return tick;
}
void NoteEndReason(EndReason) {}
void NoteGuestFlush() {}
void NoteMetadataWrite(uint64_t, uint64_t, bool, uint32_t) {
	g_metadata++;
}
void NoteSmallFill(uint64_t, uint64_t, uint32_t) {}
void NoteMemoryWritten(uint64_t, uint64_t) {
	g_memory_notes++;
	g_surface_changes += g_notes_change ? 1u : 0u;
}
uint64_t MemoryNoteEpoch() {
	return g_surface_epoch;
}
uint64_t MemoryNoteChanges() {
	return g_surface_changes;
}
bool ConsumeSurfaceFill(uint64_t, uint64_t, uint32_t) {
	return false;
}

namespace Memory {
void AddResident(id<MTLAllocation>, ResidencyClass) {}
bool IsMapped(uint64_t address, uint64_t size) noexcept {
	return address >= Base && size <= Bytes && address - Base <= Bytes - size;
}
void LogGuestWrite(const char*, uint64_t, uint64_t) {}
bool NoteCpuWrite(uint64_t, uint64_t) noexcept {
	return false;
}
void NoteWriterForLog(uint64_t) noexcept {}
BufferRef Resolve(uint64_t address, uint64_t size, Access) {
	if (!IsMapped(address, size)) {
		return {};
	}
	const auto offset = address - Base;
	return {g_memory, offset, g_memory.gpuAddress + offset, size};
}
BufferRef ResolveOrdered(uint64_t address, uint64_t size, Access access) {
	return Resolve(address, size, access);
}
UploadRef Alloc(uint64_t size, uint64_t) {
	static NSMutableArray* keep = [NSMutableArray new];
	id<MTLBuffer> b = [PsmTest::Device() newBufferWithLength:size options:MTLResourceStorageModeShared];
	[keep addObject:b];
	return {b, 0, b.gpuAddress, b.contents};
}
UploadRef Upload(const void* data, uint64_t size, uint64_t align) {
	auto ref = Alloc(size, align);
	std::memcpy(ref.cpu, data, size);
	return ref;
}
void MarkGpuWritten(uint64_t address, uint64_t size) {
	g_writes.push_back({address, address + size, Sync::CurrentTick()});
}
uint64_t GpuWriteTick(uint64_t address, uint64_t size) noexcept {
	uint64_t tick = 0;
	for (const auto& w: g_writes) {
		if (w.begin < address + size && address < w.end && w.tick > Sync::KnownGpuTick()) {
			tick = std::max(tick, w.tick);
		}
	}
	return tick;
}
bool IsGpuWritten(uint64_t address, uint64_t size) noexcept {
	return GpuWriteTick(address, size) != 0;
}
int WriteNoteOnce() noexcept {
	return g_note_once;
}
bool ResolveLaps() noexcept {
	return false;
}
uint64_t BeginWriteNote() noexcept {
	static uint64_t serial = 0;
	return ++serial;
}
bool VersionsReadSince(uint64_t, uint64_t, uint64_t) noexcept {
	return std::exchange(g_versions_read, false);
}
void CountResolve(ResolveCount what, uint64_t value) noexcept {
	g_counts[size_t(what)] += value;
}
} // namespace Memory

namespace Guard {
ErrorVerdict OnError(id<MTLCommandBuffer>, const char*) { return ErrorVerdict::NotGuarded; }
bool         Injected(id<MTLCommandBuffer>) noexcept { return false; }
} // namespace Guard

} // namespace Libs::Graphics::Psm

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;

namespace {

uint32_t* Word(uint64_t offset) {
	return reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(g_memory.contents) + offset);
}

bool Start(const char* concurrent = "0") {
	if (PsmTest::Device() == nil) {
		return false;
	}
	if (g_memory == nil) {
		g_memory = [PsmTest::Device() newBufferWithLength:Bytes
		                                          options:MTLResourceStorageModeShared |
		                                                  MTLResourceHazardTrackingModeUntracked];
		Guest::g_bias = reinterpret_cast<uint64_t>(g_memory.contents) - Base;
	}
	setenv("NPS5_PSM_CONCURRENT", concurrent, 1);
	Sync::Initialize();
	g_writes.clear();
	return true;
}

// Writes `value` to guest offset `offset` after enough work to still run when the CPU looks.
void SlowStore(uint64_t offset, uint32_t value) {
	static NSString* source =
	    @"#include <metal_stdlib>\nusing namespace metal;\n"
	     "kernel void slow(device atomic_uint* d [[buffer(0)]], constant uint& v [[buffer(1)]],\n"
	     "                 uint i [[thread_position_in_grid]]) {\n"
	     "  uint x = i;\n"
	     "  for (uint k = 0; k < 4000; k++) x = x * 1664525u + 1013904223u;\n"
	     "  atomic_store_explicit(d, x == 0x12345u ? v + 1u : v, memory_order_relaxed);\n}\n";
	id<MTLComputePipelineState> p = Compute::BuiltinPipeline("slow", source, @"slow");
	id<MTLComputeCommandEncoder> e = ComputeEncoder();
	Sync::BeginDispatchRanges();
	Sync::NoteGpuWrite(Base + offset, 4);
	Sync::BeforeDispatch(e, false);
	[e setComputePipelineState:p];
	[e setBuffer:g_memory offset:offset atIndex:0];
	[e setBytes:&value length:4 atIndex:1];
	[e dispatchThreads:MTLSizeMake(200000, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

} // namespace

PSM_TEST(label_is_written_after_the_gpu_work) {
	if (!Start()) return;
	*Word(0)  = 0;
	*Word(64) = 0;
	SlowStore(0, 77);
	const auto            tick = Sync::CurrentTick();
	std::atomic<uint32_t> seen {0};
	std::atomic<bool>     ran {false}, on_runner {false};
	Sync::DeferPriorityOperation(
	    [&] {
		    seen      = *Word(0);
		    on_runner = Sync::InDeferredOperation();
		    ran       = true;
	    },
	    Sync::OpKind::EopInterrupt);
	PSM_CHECK(Sync::CurrentTickHasPriorityWork());
	usleep(20000);
	PSM_CHECK(!ran); // nothing was committed: the label may not be written
	PSM_EQ(Sync::Flush(Sync::FlushCause::Eop), tick);
	PSM_EQ(Sync::CurrentTick(), tick + 1);
	PSM_CHECK(!Sync::CurrentTickHasPriorityWork());
	Sync::WaitPriorityOperations(tick);
	PSM_CHECK(ran);
	PSM_CHECK(on_runner);
	PSM_EQ(seen.load(), 77u);
	PSM_CHECK(Sync::IsFree(tick));
}

PSM_TEST(operations_run_in_order_across_ticks) {
	if (!Start()) return;
	std::mutex       mutex;
	std::vector<int> order;
	int              hooks = 0;
	Sync::SetProgressHook([](void* c) { ++*static_cast<int*>(c); }, &hooks);
	for (int i = 0; i < 12; i++) {
		if (i % 3 == 0) SlowStore(0, static_cast<uint32_t>(i));
		Sync::DeferPriorityOperation([&, i] {
			std::lock_guard lock(mutex);
			order.push_back(i);
		});
		if (i % 2 == 1) (void)Sync::Flush(Sync::FlushCause::SliceEnd);
	}
	Sync::DrainPriorityOperations();
	Sync::SetProgressHook(nullptr, nullptr);
	PSM_EQ(order.size(), size_t {12});
	for (size_t i = 0; i < order.size(); i++) PSM_EQ(order[i], static_cast<int>(i));
	PSM_EQ(hooks, 12);
}

// The draw stage commits in the middle of draw 3: what was deferred behind draw 3 (a label) waits for
// the tick that holds the rest of the draw, what was deferred before it does not.
static uint64_t g_queued = 0, g_recording = UINT64_MAX;
PSM_TEST(operations_behind_a_queued_draw_wait_for_all_of_it) {
	if (!Start()) return;
	Sync::WaitIdle();
	Sync::SetDrawOrder([] { return g_queued; }, [] { return g_recording; });
	std::atomic<bool> before {false}, behind {false}, plain {false};
	g_queued = 2;
	Sync::DeferPriorityOperation([&] { before = true; });
	g_queued = 3;
	Sync::DeferPriorityOperation([&] { behind = true; });
	g_recording     = 3;
	const auto tick = Sync::CurrentTick();
	PSM_EQ(Sync::Flush(Sync::FlushCause::Wait, true), tick);
	PSM_CHECK(Sync::CurrentTickHasPriorityWork()); // the moved one
	Sync::Wait(tick, Sync::WaitReason::Tick);
	for (int i = 0; i < 200 && !before; i++) usleep(1000);
	PSM_CHECK(before);
	usleep(20000);
	PSM_CHECK(!behind);
	// The rest of the draw; nothing is under way at this commit, so nothing moves.
	g_recording = UINT64_MAX;
	SlowStore(0, 5);
	Sync::DeferPriorityOperation([&] { plain = true; });
	PSM_EQ(Sync::Flush(Sync::FlushCause::Eop), tick + 1);
	PSM_CHECK(!Sync::CurrentTickHasPriorityWork());
	Sync::DrainPriorityOperations();
	PSM_CHECK(behind);
	PSM_CHECK(plain);
	Sync::SetDrawOrder(nullptr, nullptr);
}

static uint64_t g_asked = 0;
PSM_TEST(cpu_reads_ask_for_queued_writes_first) {
	if (!Start()) return;
	Sync::WaitIdle();
	PSM_CHECK(!Sync::OnCpuRead(Base + 64, 4));
	PSM_EQ(g_asked, uint64_t {0});
	// Recording the queued draws notes what they write: the read then waits for it.
	Sync::SetQueuedWrites([](uint64_t address, uint64_t size) {
		g_asked++;
		if (address < Base + 128 && Base < address + size) {
			Sync::SetQueuedWrites(nullptr);
			SlowStore(0, 91);
			Sync::NoteGpuWrite(Base, 128);
		}
	});
	PSM_CHECK(!Sync::OnCpuRead(Base + 4096, 4)); // another range
	PSM_CHECK(!Sync::GpuWritePending(Base + 4096, 4));
	PSM_EQ(g_asked, uint64_t {2});
	PSM_CHECK(Sync::OnCpuRead(Base + 64, 16)); // (a small read would make the word a polled label)
	PSM_EQ(g_asked, uint64_t {3});
	PSM_EQ(*Word(0), 91u);
}

PSM_TEST(empty_tick_still_completes_its_operation) {
	if (!Start()) return;
	std::atomic<bool> ran {false};
	Sync::DeferPriorityOperation([&] { ran = true; });
	(void)Sync::Flush(Sync::FlushCause::SliceEnd);
	Sync::DrainPriorityOperations();
	PSM_CHECK(ran);
	const auto tick = Sync::CurrentTick();
	(void)Sync::Flush(Sync::FlushCause::SliceEnd); // nothing to do: no commit
	PSM_EQ(Sync::CurrentTick(), tick);
}

PSM_TEST(pending_operations_wait_for_their_tick) {
	if (!Start()) return;
	bool ran = false;
	SlowStore(0, 5);
	Sync::DeferOperation([&] { ran = true; });
	Sync::PopReadyOperations();
	PSM_CHECK(!ran);
	Sync::WaitIdle();
	PSM_CHECK(ran);
}

PSM_TEST(cpu_read_waits_only_for_gpu_writes) {
	if (!Start()) return;
	Sync::WaitIdle();
	*Word(256) = 1;
	const auto before = Sync::GetStats();
	PSM_CHECK(!Sync::OnCpuRead(Base + 256, 4));
	SlowStore(256, 99);
	PSM_CHECK(Sync::GpuWritePending(Base + 256, 4));
	PSM_CHECK(!Sync::OnCpuRead(Base + 4096, 4)); // other bytes: no wait
	PSM_CHECK(Sync::OnCpuRead(Base + 256, 4));
	PSM_EQ(*Word(256), 99u);
	PSM_CHECK(!Sync::OnCpuRead(Base + 256, 4));
	const auto after = Sync::GetStats();
	const auto r     = static_cast<int>(Sync::WaitReason::CpuRead);
	PSM_EQ(after.waits[r] - before.waits[r], uint64_t {1});
}

static void DmaOrder() {
	// Idle: on the CPU, at once.
	Sync::WaitIdle();
	const auto s0 = Sync::GetStats();
	Sync::FillBuffer(Base + 1024, 256, 0x11111111u, false);
	PSM_EQ(*Word(1024 + 252), 0x11111111u);
	Sync::CopyBuffer(Base + 2048, Base + 1024, 256, false, false);
	PSM_EQ(*Word(2048 + 252), 0x11111111u);
	const auto s1 = Sync::GetStats();
	PSM_EQ(s1.fills_cpu - s0.fills_cpu, uint64_t {1});
	PSM_EQ(s1.copies_cpu - s0.copies_cpu, uint64_t {1});
	// Behind a pending GPU store: on the GPU timeline, in order.
	SlowStore(1024, 0xaaaa);
	Sync::CopyBuffer(Base + 4096, Base + 1024, 16, false, false);   // the store's result
	Sync::FillBuffer(Base + 1024, 16, 0xbbbb, false);               // then new bytes
	Sync::CopyBuffer(Base + 8192, Base + 1024, 16, false, false);   // and those
	const uint32_t value = 0xcccc;
	PSM_CHECK(Sync::TryWriteDataGpu(Base + 1024, &value, 4));
	Sync::CopyBuffer(Base + 8192 + 16, Base + 1024, 16, false, false);
	(void)BlitEncoder();                                            // another encoder type
	Sync::CopyBuffer(Base + 8192 + 32, Base + 8192 + 16, 16, false, false);
	const auto s2 = Sync::GetStats();
	PSM_EQ(s2.copies_gpu - s1.copies_gpu, uint64_t {4});
	PSM_EQ(s2.fills_gpu - s1.fills_gpu, uint64_t {1});
	PSM_EQ(s2.writes_gpu - s1.writes_gpu, uint64_t {1});
	Sync::WaitIdle();
	PSM_EQ(*Word(4096), 0xaaaau);
	PSM_EQ(*Word(8192), 0xbbbbu);
	PSM_EQ(*Word(8192 + 16), 0xccccu);
	PSM_EQ(*Word(8192 + 20), 0xbbbbu);
	PSM_EQ(*Word(8192 + 32), 0xccccu);
	PSM_EQ(*Word(1024), 0xccccu);
	PSM_CHECK(!Sync::TryWriteDataGpu(Base + 1024, &value, 4)); // idle: the caller writes
}

PSM_TEST(dma_and_write_data_keep_order) {
	if (!Start()) return;
	DmaOrder();
}

PSM_TEST(draw_reads_keep_their_bytes_from_a_later_fill) {
	if (!Start()) return;
	Sync::WaitIdle();
	*Word(1u << 20u) = 42;
	Sync::NoteGpuRead(Base + (1u << 20u), 256); // a recorded draw's constants
	(void)CommandBuffer();
	const auto s0 = Sync::GetStats();
	Sync::FillBuffer(Base + (1u << 20u), 256, 43, false);
	PSM_EQ(*Word(1u << 20u), 42u); // not overwritten under the draw
	PSM_EQ(Sync::GetStats().fills_gpu - s0.fills_gpu, uint64_t {1});
	const uint32_t label = 1;
	// Label-sized: behind recorded work only in a 16 KiB page that work reads, else the CPU's.
	PSM_CHECK(Sync::TryWriteDataGpu(Base + (1u << 20u) + 1024, &label, 4));
	PSM_CHECK(!Sync::TryWriteDataGpu(Base + (1u << 20u) + 65536, &label, 4));
	Sync::WaitIdle();
	PSM_EQ(*Word(1u << 20u), 43u);
	PSM_EQ(*Word((1u << 20u) + 1024), 1u);
}

PSM_TEST(reads_behind_pointer_stores_are_counted) {
	if (!Start()) return;
	Sync::WaitIdle();
	const auto s0 = Sync::GetStats();
	PSM_CHECK(!Sync::OnCpuRead(Base + 64, 4)); // nothing in flight
	PSM_EQ(Sync::GetStats().ptr_reads, s0.ptr_reads);
	(void)CommandBuffer();
	Sync::NotePointerWrites();
	PSM_CHECK(!Sync::OnCpuRead(Base + 64, 4)); // NPS5_PSM_PTR_WAIT is off: counted, not waited for
	PSM_CHECK(!Sync::GpuWritePending(Base + 4096, 4));
	const auto s1 = Sync::GetStats();
	PSM_EQ(s1.ptr_reads - s0.ptr_reads, uint64_t {2});
	PSM_EQ(s1.ptr_ticks - s0.ptr_ticks, uint64_t {1}); // one wait would have served both
	Sync::WaitIdle();
	PSM_CHECK(!Sync::OnCpuRead(Base + 64, 4));
	PSM_EQ(Sync::GetStats().ptr_reads, s1.ptr_reads);
}

PSM_TEST(gds_fill_copy_read) {
	if (!Start()) return;
	Sync::FillBuffer(16, 64, 0x01020304u, true);
	uint32_t words[4] = {};
	Sync::ReadGds(words, 4, 4);
	for (const auto w: words) PSM_EQ(w, 0x01020304u);
	Sync::CopyBuffer(Base, 16, 64, false, true);
	PSM_EQ(*Word(60), 0x01020304u);
	// A recorded shader uses GDS: the fill is ordered behind it, and a CP read waits.
	(void)CommandBuffer();
	Sync::NoteGdsUse();
	Sync::FillBuffer(16, 64, 0x99u, true);
	PSM_EQ(*reinterpret_cast<uint32_t*>(Sync::GdsData() + 16), 0x01020304u);
	Sync::ReadGds(words, 4, 4);
	PSM_EQ(words[0], 0x99u);
	Sync::FillBuffer(Sync::GdsBytes - 4, 64, 0, true); // out of range: ignored
}

PSM_TEST(concurrent_encoder_barriers_only_on_hazards) {
	Sync::Shutdown();
	if (!Start("1")) return;
	PSM_CHECK(Sync::ConcurrentCompute());
	const auto s0 = Sync::GetStats();
	auto       e  = ComputeEncoder();
	const auto Dispatch = [&](uint64_t read, uint64_t write) {
		Sync::BeginDispatchRanges();
		Sync::NoteGpuRead(Base + read, 256);
		Sync::NoteGpuWrite(Base + write, 256);
		Sync::BeforeDispatch(e, false);
	};
	Dispatch(0, 4096);     // first
	Dispatch(0, 8192);     // same source, other destination: none
	Dispatch(1024, 12288); // disjoint: none
	PSM_EQ(Sync::GetStats().memory_barriers - s0.memory_barriers, uint64_t {0});
	Dispatch(4096, 16384); // read after write
	PSM_EQ(Sync::GetStats().memory_barriers - s0.memory_barriers, uint64_t {1});
	Dispatch(20480, 4096); // write after read
	PSM_EQ(Sync::GetStats().memory_barriers - s0.memory_barriers, uint64_t {2});
	Dispatch(24576, 4096); // write after write
	PSM_EQ(Sync::GetStats().memory_barriers - s0.memory_barriers, uint64_t {3});
	Sync::BeforeDispatch(e, true); // unknown ranges
	PSM_EQ(Sync::GetStats().memory_barriers - s0.memory_barriers, uint64_t {4});
	DmaOrder();
	Sync::Shutdown();
	(void)Start("0");
}

PSM_TEST(barrier_splits_only_storing_passes) {
	if (!Start()) return;
	const auto s0 = Sync::GetStats();
	Sync::Barrier(Sync::BarrierKind::GfxEop);
	Sync::Barrier(Sync::BarrierKind::ComputeRelease);
	auto s1 = Sync::GetStats();
	PSM_EQ(s1.encoder_splits - s0.encoder_splits, uint64_t {0});
	PSM_EQ(s1.barriers[0] - s0.barriers[0], uint64_t {1});
	char text[512];
	PSM_CHECK(Sync::FormatStats(text, sizeof(text)) > 0);
	std::printf("     %s\n", text);
}

static void BeginPass() {
	EndEncoders();
	static id<MTLTexture> target = nil;
	if (target == nil) {
		auto* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
		                                                            width:16
		                                                           height:16
		                                                        mipmapped:NO];
		d.usage = MTLTextureUsageRenderTarget;
		target  = [PsmTest::Device() newTextureWithDescriptor:d];
	}
	auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture     = target;
	pass.colorAttachments[0].loadAction  = MTLLoadActionClear;
	pass.colorAttachments[0].storeAction = MTLStoreActionStore;
	g_render = [CommandBuffer() renderCommandEncoderWithDescriptor:pass];
	Sync::OnRenderEncoderBegin(g_render);
}

PSM_TEST(label_fills_do_not_cut_a_pass) {
	if (!Start()) return;
	Sync::WaitIdle();
	*Word(64) = 1;
	// Held while the pass is open, written at the commit.
	BeginPass();
	Sync::FillBuffer(Base + 64, 4, 2, false);
	PSM_CHECK(g_render != nil);
	PSM_EQ(*Word(64), 1u);
	PSM_CHECK(Sync::GpuWritePending(Base + 64, 4));
	// The command processor reads it: committed and waited for.
	PSM_CHECK(Sync::OnCpuRead(Base + 64, 4));
	PSM_EQ(*Word(64), 2u);
	// From now on it is a known label: on the CPU at once, the pass stays open.
	BeginPass();
	Sync::FillBuffer(Base + 64, 4, 3, false);
	PSM_EQ(*Word(64), 3u);
	PSM_CHECK(g_render != nil);
	// A later draw that reads a held fill's bytes gets it first.
	Sync::FillBuffer(Base + 512, 4, 7, false);
	PSM_CHECK(g_render != nil);
	Sync::NoteGpuRead(Base + 512, 256);
	PSM_CHECK(g_render == nil);
	Sync::WaitIdle();
	PSM_EQ(*Word(512), 7u);
	// Larger fills are data: at once, in order.
	BeginPass();
	Sync::FillBuffer(Base + 1024, 64, 9, false);
	PSM_CHECK(g_render == nil);
	Sync::WaitIdle();
	PSM_EQ(*Word(1024 + 60), 9u);
}

// NPS5_PSM_WRITE_NOTE_ONCE: a range written again in the same tick and encoder is noted once, unless
// page versions were read or surfaces changed in between; =2 notes it all the same and checks it.
PSM_TEST(write_notes_once_per_tick_and_encoder) {
	if (!Start()) {
		return;
	}
	using RC = Memory::ResolveCount;
	const auto notes = [](int once, auto&& between) {
		g_note_once = once;
		g_writes.clear();
		g_memory_notes = 0;
		(void)ComputeEncoder();
		Sync::NoteGpuWrite(Base + 4096, 8192);
		between();
		Sync::NoteGpuWrite(Base + 4096, 8192);
		const int marked = int(g_writes.size());
		PSM_CHECK(g_memory_notes == marked);
		(void)Commit("test");
		return marked;
	};
	const auto nothing = [] {};
	PSM_CHECK(notes(0, nothing) == 2); // off: as before
	PSM_CHECK(notes(1, nothing) == 1); // on: the repeat is left out
	PSM_CHECK(g_counts[size_t(RC::NoteRepeats)] == 1);
	// Negative controls: each of these makes the repeat count again.
	PSM_CHECK(notes(1, [] { g_versions_read = true; }) == 2);           // a version reader in between
	PSM_CHECK(notes(1, [] { g_surface_epoch++; }) == 2);                // a surface changed
	PSM_CHECK(notes(1, [] { (void)Commit("tick"); (void)ComputeEncoder(); }) == 2); // another tick
	PSM_CHECK(notes(1, [] { EndEncoders(); (void)ComputeEncoder(); }) == 2);        // another encoder
	// Another range (same base, smaller) is noted: only equal ranges are repeats.
	g_note_once = 1;
	g_writes.clear();
	(void)ComputeEncoder();
	Sync::NoteGpuWrite(Base + 4096, 8192);
	Sync::NoteGpuWrite(Base + 4096, 4096);
	Sync::NoteGpuWrite(Base + 8192, 8192);
	PSM_CHECK(g_writes.size() == 3);
	(void)Commit("ranges");
	// The first note of a tick is never left out: the same range in the next tick counts.
	g_note_once = 1;
	g_writes.clear();
	(void)ComputeEncoder();
	Sync::NoteGpuWrite(Base, 256);
	(void)Commit("a");
	(void)ComputeEncoder();
	Sync::NoteGpuWrite(Base, 256);
	PSM_CHECK(g_writes.size() == 2 && g_writes[0].tick != g_writes[1].tick);
	(void)Commit("b");
	// Shadow: noted twice, checked, nothing wrong; then a NoteMemoryWritten that changes something is caught.
	const auto shadow = g_counts[size_t(RC::NoteShadow)];
	PSM_CHECK(notes(2, nothing) == 2);
	PSM_CHECK(g_counts[size_t(RC::NoteShadow)] == shadow + 1 && g_counts[size_t(RC::NoteWrong)] == 0);
	g_notes_change = true;
	PSM_CHECK(notes(2, nothing) == 2);
	g_notes_change = false;
	PSM_CHECK(g_counts[size_t(RC::NoteWrong)] == 1);
	g_note_once = 0;
}

// rayflick6 12-13: a frame dump's pass in a command buffer of its own after the frame (psm_device DumpFrame) reads a
// display buffer that a kernel wrote without Metal tracking it (an argument-table storage image; here an untracked
// texture). Ordered (psmsync's fences), it reads what the kernel wrote, every time. The negative control, the same
// pass unordered (as before 12-13), may run before the kernel's write lands and read the old picture: reported, not
// required (a race), but where it shows it shows the A-B-A "repeated frames" of all-frame captures.
namespace {
uint32_t DumpAfterSlowKernel(bool ordered, FrameGate* gate = nullptr, bool fenced_kernel = true) {
	id<MTLDevice> device = PsmTest::Device();
	auto* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:64 height:64 mipmapped:NO];
	td.usage       = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
	td.storageMode = MTLStorageModeShared;
	td.hazardTrackingMode = MTLHazardTrackingModeUntracked; // as a write through an argument table
	id<MTLTexture> picture = [device newTextureWithDescriptor:td];
	std::vector<uint32_t> old(64 * 64, 0xff0000ffu); // red (RGBA8: r in the low byte)
	[picture replaceRegion:MTLRegionMake2D(0, 0, 64, 64) mipmapLevel:0 withBytes:old.data() bytesPerRow:64 * 4];
	static NSString* source =
	    @"#include <metal_stdlib>\nusing namespace metal;\n"
	     "kernel void slow_picture(texture2d<float, access::write> t [[texture(0)]], uint2 i [[thread_position_in_grid]]) {\n"
	     "  uint x = i.x * 977u + i.y;\n"
	     "  for (uint k = 0; k < 20000; k++) x = x * 1664525u + 1013904223u;\n"
	     "  if (i.x < 64u && i.y < 64u) t.write(x == 0x12345u ? float4(0, 0, 1, 1) : float4(0, 1, 0, 1), i);\n}\n";
	id<MTLComputePipelineState> kernel = Compute::BuiltinPipeline("slow_picture", source, @"slow_picture");
	PSM_CHECK(kernel != nil);
	if (fenced_kernel) {
		id<MTLComputeCommandEncoder> e = ComputeEncoder();
		Sync::BeginDispatchRanges();
		Sync::BeforeDispatch(e, false);
		[e setComputePipelineState:kernel];
		[e setTexture:picture atIndex:0];
		[e dispatchThreads:MTLSizeMake(64 * 16, 64 * 16, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
	} else { // a write the fence chain does not see (what the present raced in Rayman)
		EndEncoders();
		id<MTLComputeCommandEncoder> e = [CommandBuffer() computeCommandEncoder];
		[e setComputePipelineState:kernel];
		[e setTexture:picture atIndex:0];
		[e dispatchThreads:MTLSizeMake(64 * 16, 64 * 16, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
		[e endEncoding];
	}
	if (gate != nullptr) {
		gate->FrameEnd(CommandBuffer());
	}
	(void)Commit("frame");
	static id<MTLRenderPipelineState> show = [] {
		NSError*       error = nil;
		id<MTLLibrary> lib   = [PsmTest::Device() newLibraryWithSource:@(PresentShaderSource) options:nil error:&error];
		auto*          desc  = [MTLRenderPipelineDescriptor new];
		desc.vertexFunction                  = [lib newFunctionWithName:@"psm_present_vs"];
		desc.fragmentFunction                = [lib newFunctionWithName:@"psm_present_fs"];
		desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
		return [PsmTest::Device() newRenderPipelineStateWithDescriptor:desc error:&error];
	}();
	PSM_CHECK(show != nil);
	id<MTLSamplerState>  sampler = [device newSamplerStateWithDescriptor:[MTLSamplerDescriptor new]];
	id<MTLCommandBuffer> cb      = [PsmTest::Queue() commandBuffer]; // the dump's own, as DumpFrame's
	if (gate != nullptr) {
		gate->PresentStart(cb);
	}
	id<MTLTexture>       small   = EncodeDumpCopy(device, cb, picture, 8, 8, show, sampler, ordered);
	PSM_CHECK(small != nil);
	[cb commit];
	[cb waitUntilCompleted];
	uint32_t bgra = 0;
	[small getBytes:&bgra bytesPerRow:8 * 4 fromRegion:MTLRegionMake2D(4, 4, 1, 1) mipmapLevel:0];
	Sync::WaitIdle();
	return bgra & 0x00ffffffu; // B G R
}
} // namespace

PSM_TEST(a_frame_dump_reads_what_the_frame_wrote) {
	if (!Start()) return;
	constexpr uint32_t Green = 0x0000ff00u, Red = 0x00ff0000u; // BGRA8 in memory: b, g, r
	int ordered_new = 0, unordered_old = 0, unordered_new = 0;
	for (int i = 0; i < 6; i++) {
		ordered_new += DumpAfterSlowKernel(true) == Green ? 1 : 0;
		const auto u = DumpAfterSlowKernel(false);
		unordered_old += u == Red ? 1 : 0;
		unordered_new += u == Green ? 1 : 0;
	}
	PSM_EQ(ordered_new, 6);
	std::printf("     negative control (unordered dump): %d of 6 read the old picture, %d the new one%s\n", unordered_old,
	            unordered_new, unordered_old == 0 ? " (no race this time: inconclusive)" : "");
	PSM_EQ(unordered_old + unordered_new, 6); // nothing else than one of the two pictures
}

// rayflick6 12-13: NPS5_PSM_PRESENT_AFTER_FRAME (psm_present_order.h). The present's command buffer waits on the GPU for
// the frame's last one, so it shows a write that no fence orders (here: a kernel in an encoder without the psmsync
// hooks). Negative controls: without the gate (reported: a race), and a gate that is off (nil device) does nothing.
PSM_TEST(a_present_after_the_frame_shows_what_the_frame_wrote) {
	if (!Start()) return;
	constexpr uint32_t Green = 0x0000ff00u, Red = 0x00ff0000u;
	FrameGate gate(PsmTest::Device());
	PSM_CHECK(gate.On());
	int gated_new = 0, bare_old = 0, bare_new = 0;
	for (int i = 0; i < 6; i++) {
		gated_new += DumpAfterSlowKernel(false, &gate, false) == Green ? 1 : 0;
		const auto u = DumpAfterSlowKernel(false, nullptr, false);
		bare_old += u == Red ? 1 : 0;
		bare_new += u == Green ? 1 : 0;
	}
	PSM_EQ(gated_new, 6);
	PSM_EQ(gate.Value(), uint64_t {6});
	std::printf("     negative control (no gate, unfenced kernel): %d of 6 showed the old picture, %d the new one%s\n", bare_old,
	            bare_new, bare_old == 0 ? " (no race this time: inconclusive)" : "");
	PSM_EQ(bare_old + bare_new, 6);
	FrameGate off(nil);
	PSM_CHECK(!off.On());
	off.FrameEnd(CommandBuffer()); // nothing encoded
	off.PresentStart(CommandBuffer());
	PSM_EQ(off.Value(), uint64_t {0});
	(void)Commit("off");
	Sync::WaitIdle();
}

// KEEL_STALL_WATCH: every wait of psm_sync takes its registry slot and leaves it on every path (an early return on a completed
// tick, a real wait, the runner's operations, a priority-operation wait, an injected end-of-pipe hold that ends at shutdown).
static size_t Registered() {
	Keel::Stall::WaitView v[Keel::Stall::kSlots];
	return Keel::Stall::Snapshot(v, Keel::Stall::kSlots, Keel::Stall::NowNs());
}
PSM_TEST(stall_scopes_are_left_on_every_path) {
	if (!Start()) return;
	Keel::Stall::g_level.store(1);
	const auto taken = Keel::Stall::g_registry.taken.load();
	Sync::WaitIdle();
	Sync::Wait(1, Sync::WaitReason::Tick); // long complete: returns before any slot
	PSM_EQ(Registered(), size_t {0});
	SlowStore(0, 5);
	std::atomic<int> ran {0};
	std::atomic<size_t> during {0};
	Sync::DeferPriorityOperation([&] {
		during = Registered(); // the runner's own slot is taken while it runs this
		ran++;
	});
	const auto tick = Sync::Flush(Sync::FlushCause::SliceEnd);
	Sync::Wait(tick, Sync::WaitReason::Tick);
	Sync::WaitPriorityOperations(tick);
	PSM_EQ(ran.load(), 1);
	PSM_CHECK(during.load() >= 1);
	PSM_CHECK(Keel::Stall::g_registry.taken.load() > taken);
	PSM_EQ(Registered(), size_t {0});
	// an injected hold in an interrupt operation: the runner's slot ages; it ends when the supervisor stops (shutdown)
	std::atomic<uint64_t> flips {0};
	Keel::Stall::Inject::SetFlipCounter(&flips);
	Keel::Stall::Inject::Arm(Keel::Stall::Inject::Parse("eop:0", "1"));
	Sync::DeferPriorityOperation([&] { ran++; }, Sync::OpKind::EopInterrupt);
	const auto held = Sync::Flush(Sync::FlushCause::SliceEnd);
	bool       seen = false;
	for (int i = 0; i < 200 && !seen; i++) {
		Keel::Stall::WaitView v[Keel::Stall::kSlots];
		const size_t          n = Keel::Stall::Snapshot(v, Keel::Stall::kSlots, Keel::Stall::NowNs());
		for (size_t k = 0; k < n; k++) seen |= v[k].site == Keel::Stall::Site::Priority && v[k].a == held && v[k].age_ms >= 100;
		usleep(10'000);
	}
	PSM_CHECK(seen);
	PSM_EQ(ran.load(), 1); // held
	Keel::Stall::g_stopping.store(true);
	Sync::WaitPriorityOperations(held);
	PSM_EQ(ran.load(), 2);
	PSM_EQ(Registered(), size_t {0});
	Keel::Stall::g_stopping.store(false);
	Keel::Stall::Inject::Arm({});
	Keel::Stall::Inject::SetFlipCounter(nullptr);
	Keel::Stall::g_level.store(0);
}

PSM_TEST(shutdown_runs_everything) {
	if (!Start()) return;
	std::atomic<int> ran {0};
	SlowStore(0, 1);
	Sync::DeferPriorityOperation([&] { ran++; });
	Sync::DeferOperation([&] { ran++; });
	Sync::Shutdown();
	PSM_EQ(ran.load(), 2);
	PSM_EQ(Sync::Backlog(), uint64_t {0});
	PSM_EQ(Sync::GetStats().cb_errors, uint64_t {0});
}

PSM_TEST_MAIN()
