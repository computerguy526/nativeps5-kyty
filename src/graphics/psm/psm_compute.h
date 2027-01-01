#ifndef KYTY_GRAPHICS_PSM_COMPUTE_H_
#define KYTY_GRAPHICS_PSM_COMPUTE_H_

// psm: compute dispatches (DISPATCH_DIRECT / DISPATCH_INDIRECT of the graphics and async compute
// queues) and compute pipelines of the direct Metal renderer.

#include "graphics/psm/psm_indirect_threads.h"

#include <cstdint>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::HW {
class Context;
class Shader;
} // namespace Libs::Graphics::HW

namespace Libs::Graphics::ShaderRecompiler::IR {
struct CompiledShaderInfo;
struct ResourceSnapshot;
} // namespace Libs::Graphics::ShaderRecompiler::IR

namespace Libs::Graphics::Psm {
struct ShaderModule;
}

namespace Libs::Graphics::Psm::Compute {

struct DispatchArgs {
	uint32_t groups[3] = {1, 1, 1}; // or threads, with mode's USE_THREAD_DIMENSIONS (bit 5)
	uint32_t mode      = 0;         // COMPUTE_DISPATCH_INITIATOR
	uint64_t indirect  = 0;         // guest address of {x, y, z}; 0: direct
	bool     async     = false;     // an async compute queue
	uint64_t submit_id = 0;
};

// GPU thread. Ends any render/blit encoder. The kernel is built on the pool (psm_jobs.h); until it is
// built the dispatch waits. NPS5_PSM_COMPUTE_SKIP=1: it is left out of a frame when all it writes are
// large pictures that are made anew every frame (KernelBudget), after NPS5_PSM_COMPUTE_BUDGET_MS of
// waiting in that frame. RenderExecutor::DispatchDirect/DispatchIndirect call it.
void Dispatch(HW::Context& registers, HW::Shader& shaders, const DispatchArgs& args);

// Guest group counts above this in any axis are refused (a garbage indirect count can hang the
// GPU); NPS5_PSM_MAX_GROUPS overrides.
// (Linear fills of a 4K surface are 130,560 groups of 64 in X.)
// 2^22: no looser than KosmicKrisp's clamp (4,194,304).
inline constexpr uint32_t DefaultMaxGroups = 1u << 22u;
// Groups of one dispatch (all axes) above this are refused too; NPS5_PSM_MAX_TOTAL_GROUPS overrides.
inline constexpr uint64_t DefaultMaxTotalGroups = uint64_t {1} << 22u;
// Total threads of one dispatch above this are refused (2^28: a 4K surface is 2^23); NPS5_PSM_MAX_THREADS overrides.
inline constexpr uint64_t DefaultMaxThreads = uint64_t {1} << 28u;

// Whether a dispatch of these group counts is small enough to run: every axis and the product of the three within
// max_axis / max_groups, and the threads within max_threads (pure; psm_compute.mm gives it its limits).
[[nodiscard]] inline bool DispatchPlausible(const uint32_t groups[3], uint64_t threads_per_group, uint32_t max_axis,
                                            uint64_t max_groups, uint64_t max_threads) {
	if (groups[0] > max_axis || groups[1] > max_axis || groups[2] > max_axis) {
		return false;
	}
	const uint64_t total = uint64_t {groups[0]} * groups[1] * groups[2];
	const uint64_t per   = threads_per_group > 1u ? threads_per_group : 1u;
	return total <= max_groups && total <= max_threads / per;
}

// ShaderFlagDispatchBudget (NPS5_PSM_SHADER_OPT bit 262144): the most loop iterations one thread of a dispatch may run, so that
// threads x iterations x words of the program's largest loop stays within `work`. The simple-loop rate measured on b1 (M6,
// 12 cores): 3.25e11 thread-iterations a second of a loop of about 45 words = 1.5e13 words a second; 2^43 words is 0.6 s at
// that rate, 1.2 s on a GPU half as fast (an estimate for the M4 Pro: the system killed one dispatch about 1 s in). A loop
// that waits on memory or atomics takes several times longer for the same words: this is a bound on loops of the plain kind,
// and by itself it does NOT keep every job on an M4 under 1 s.
// 2^41 would cut real work (full-screen dispatches of kernels with a large loop that hardly runs); whether 2^43 does is what
// NPS5_PSM_LOOP_COUNT=1 counts (psm_loops.h), and how far it can come down.
// NPS5_PSM_DISPATCH_WORK overrides (in 2^20 words).
inline constexpr uint64_t DefaultDispatchWork = uint64_t {1} << 43u;
inline constexpr uint32_t UnboundedLoops      = 0xffffffffu;
[[nodiscard]] inline uint32_t DispatchLoopBudget(uint64_t groups, uint64_t threads_per_group, uint32_t words, uint64_t work) {
	if (words == 0) {
		return UnboundedLoops;
	}
	const uint64_t threads = (groups > 0 ? groups : 1u) * (threads_per_group > 0 ? threads_per_group : 1u);
	const uint64_t each    = work / (threads * words); // (threads x words cannot wrap: groups are under 2^22, words under 2^32)
	return each >= UnboundedLoops ? UnboundedLoops : each == 0 ? 1u : static_cast<uint32_t>(each);
}
// A budget above the converter's own constant (262,144) changes nothing.
inline constexpr uint32_t SharedLoopBudget = 262144;

struct Stats {
	uint64_t dispatches = 0, indirect = 0, skipped_zero = 0, refused = 0, no_program = 0,
	         no_pipeline = 0, pipelines_built = 0, surface_fills = 0;
	uint64_t budget_cut = 0, gpu_budget_cut = 0; // dispatches whose loop budget the work ceiling cut below 262,144 (CPU / GPU-read counts)
	uint64_t gpu_refused = 0; // indirect counts the GPU-side guard zeroed (read back late, a few frames behind)
	uint64_t gpu_threads = 0; // indirect dispatches of GPU-written thread counts converted on the GPU (NPS5_PSM_INDIRECT_THREADS)
	uint64_t left_out = 0, wait_ns = 0; // dispatches whose kernel was not built yet; waited for those
};
[[nodiscard]] Stats GetStats() noexcept;
// With NPS5_PSM_LOOP_COUNT=1: whether any bound on loops was reached, since the start (psm_loops.h). Else none.
[[nodiscard]] std::vector<std::string> LoopReport(size_t most_kernels);

void Shutdown();

// Asked before each dispatch is recorded (psm_upscale.h); true: it is not. Null: none.
using DispatchHook = bool (*)(const ShaderRecompiler::IR::CompiledShaderInfo&  info,
                              const ShaderRecompiler::IR::ResourceSnapshot& resources);
void SetDispatchHook(DispatchHook hook);

// Builds and keeps the pipeline of a kernel a dispatch will ask for (psm_cache_prepare.h). Any thread.
bool PrepareKernel(const ShaderModule& module);
// Builds one that a dispatch may ask for, for Metal's cache on disk only: it costs no memory.
bool WarmKernel(const ShaderModule& module);

// With NPS5_PSM_COMPUTE_SKIP=1: a draw renders into the memory at `address` (KernelBudget). The thread
// that records draws.
[[nodiscard]] bool SkipsDispatches() noexcept;
void               NoteDrawTarget(uint64_t address);

#ifdef __OBJC__
// Encodes a driver kernel (fills, copies, detiling helpers share it): the cached pipeline of a
// function of psm's own built-in library source. `key` must be a static string.
id<MTLComputePipelineState> BuiltinPipeline(const char* key, NSString* source, NSString* function);
#endif
// meshnow K5: the driver kernels a mode needs are built at start (MarkBuiltinsReady after them); one of those built later
// (at its first use, on the GPU thread: an 818-ms frame in the psm8 playtest) counts as a lazy build. Keys that are
// expected at start: ExpectBuiltin before MarkBuiltinsReady.
void     ExpectBuiltin(const char* key);
void     MarkBuiltinsReady();
uint64_t LazyBuiltinBuilds();

} // namespace Libs::Graphics::Psm::Compute

#endif // KYTY_GRAPHICS_PSM_COMPUTE_H_
