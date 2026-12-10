#ifndef KYTY_GRAPHICS_PSM_COMPUTE_H_
#define KYTY_GRAPHICS_PSM_COMPUTE_H_

// psm: compute dispatches (DISPATCH_DIRECT / DISPATCH_INDIRECT of the graphics and async compute
// queues) and compute pipelines of the direct Metal renderer.

#include <cstdint>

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

// GPU thread. Ends any render/blit encoder. Waits for the pipeline's first compile (compute is
// never skipped for a pending compile). RenderExecutor::DispatchDirect/DispatchIndirect call it.
void Dispatch(HW::Context& registers, HW::Shader& shaders, const DispatchArgs& args);

// Guest group counts above this in any axis are refused (a garbage indirect count can hang the
// GPU); NPS5_PSM_MAX_GROUPS overrides.
// (Linear fills of a 4K surface are 130,560 groups of 64 in X.)
inline constexpr uint32_t DefaultMaxGroups = 1u << 23u;
// Total threads of one dispatch above this are refused (2^28: a 4K surface is 2^23).
inline constexpr uint64_t DefaultMaxThreads = uint64_t {1} << 28u;

struct Stats {
	uint64_t dispatches = 0, indirect = 0, skipped_zero = 0, refused = 0, no_program = 0,
	         no_pipeline = 0, pipelines_built = 0, surface_fills = 0;
};
[[nodiscard]] Stats GetStats() noexcept;

void Shutdown();

// Asked before each dispatch is recorded (psm_upscale.h); true: it is not. Null: none.
using DispatchHook = bool (*)(const ShaderRecompiler::IR::CompiledShaderInfo&  info,
                              const ShaderRecompiler::IR::ResourceSnapshot& resources);
void SetDispatchHook(DispatchHook hook);

// Builds and keeps the pipeline of a kernel a dispatch will ask for (psm_cache_prepare.h). Any thread.
bool PrepareKernel(const ShaderModule& module);

#ifdef __OBJC__
// Encodes a driver kernel (fills, copies, detiling helpers share it): the cached pipeline of a
// function of psm's own built-in library source. `key` must be a static string.
id<MTLComputePipelineState> BuiltinPipeline(const char* key, NSString* source, NSString* function);
#endif

} // namespace Libs::Graphics::Psm::Compute

#endif // KYTY_GRAPHICS_PSM_COMPUTE_H_
