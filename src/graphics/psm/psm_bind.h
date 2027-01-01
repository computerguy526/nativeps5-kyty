#ifndef KYTY_GRAPHICS_PSM_BIND_H_
#define KYTY_GRAPHICS_PSM_BIND_H_

// psm: binds one shader stage's resources (V#, T#, S#, flattened SRT, shader data, GDS, BDA
// tables) for draws and dispatches. Two steps, so that everything that may end a render pass or
// record an upload happens before the draw's encoder is opened:
//
//   StageBindings vs, ps;                              // reuse the objects
//   if (!ResolveStage(vs_input.stage, *vs_module, vs)) skip the draw;
//   if (!ResolveStage(ps_input.stage, *ps_module, ps)) skip the draw;
//   ... open / continue the pass ...
//   ApplyStage(encoder, EncoderStage::Vertex, vs);     // [[buffer(0)]]
//   ApplyStage(encoder, EncoderStage::Fragment, ps);
//   uint32_t push[32] = {};                            // one block for the whole draw
//   PackPush(vs, push); PackPush(ps, push);            // each stage writes its own dwords
//   [encoder setVertexBytes:push length:128 atIndex:PushBufferIndex]; ...
//
// Recording thread. A StageBindings is valid for the tick it was resolved in (no commit between
// ResolveStage and ApplyStage).

#include "graphics/psm/psm_order.h"
#include "graphics/psm/psm_shader.h"
#include "graphics/shader/shader.h"

#include <cstdint>
#include <utility>
#include <span>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::Psm {

enum class EncoderStage : uint8_t { Compute, Vertex, Fragment, Object, Mesh };

class BindlessTable; // psm_bindless.h
struct TextureRef;   // psm_texture.h

struct StageBindings {
	const ShaderModule* module = nullptr;
	// The stage's shader data dwords at push_start (PushData::NoStart: in the argument buffer).
	uint32_t              push_start = UINT32_MAX;
	std::vector<uint32_t> shader_data;
	// What the stage touches (psm_sync hazards).
	bool writes_memory = false; // buffer or image stores/atomics
	bool reads_images  = false; // images the GPU writes (targets, storage images)
	uint64_t images_mark = 0;   // the newest of those writes (Sync::VertexSamples)
	bool     has_images  = false; // any
	// A vertex stage: the newest encoders that wrote what it reads (Sync::WriteMark) through its bindings.
	Mark memory_mark;
	bool reads_pointers = false; // guest memory through computed addresses, too
	bool writes_images  = false;
	bool unknown_access = false; // device-address (BDA) loads/stores: any range
	bool shares_memory  = false; // GDS, or LDS in a device buffer: with other dispatches
	bool counts_levels  = false; // into the mip statistics of this point of the stream (psm_lodstats.h)
	uint32_t null_buffers = 0, unsupported = 0;
	uint64_t tick = 0; // the tick the bindings are valid for (Sync::CurrentTick() when resolved)
#ifdef __OBJC__
	__unsafe_unretained id<MTLBuffer> args = nil; // psmmem upload ring
	uint64_t                          args_offset = 0;
	// Images the GPU may write that the stage reads/writes (Sync::TrackImages only).
	std::vector<std::pair<id<MTLTexture>, MTLResourceUsage>> gpu_images;
	const BindlessTable* bindless = nullptr; // the stage samples bindless images (set 1)
#endif
};

// Dispatch-only inputs of ResolveStage.
struct DispatchBind {
	uint32_t threads[3] = {}; // the thread extents (dispatch_thread_dword)
	uint32_t groups[3]  = {}; // 0: an indirect dispatch
	bool     fill = false;    // every dword it writes is fill_word
	uint32_t fill_word  = 0;
	uint32_t lds_dwords = 0;  // ShaderComputeInputInfo::lds_size_dwords (LDS in a device buffer)
	// KYTY_CALL_TARGET_SLOTS: the expansion's call-target dwords (BindingLayout::call_target_dword).
	std::span<const uint32_t> call_targets;
};

// Resolves every binding of the stage and fills its argument block. False: the stage cannot run
// (counted with Unsupported()).
bool ResolveStage(const ShaderStageRuntime& stage, const ShaderModule& module, StageBindings& out,
                  const DispatchBind* dispatch = nullptr);
// Writes the stage's shader data into the draw's shared push-constant block.
void PackPush(const StageBindings& bindings, uint32_t push[32]);

struct BindStats {
	uint64_t stages = 0, buffers = 0, images = 0, samplers = 0, null_buffers = 0, arg_bytes = 0,
	         resolve_ns = 0;
	// Written buffers: with a proven range / taken whole (and those bytes).
	uint64_t narrowed = 0, whole_writes = 0, whole_write_bytes = 0;
	// NPS5_PSM_BIND_MEMO: stages with images asked / bound as before / (mode 2) bound otherwise.
	uint64_t memo_asked = 0, memo_hits = 0, memo_wrong = 0;
	// NPS5_PSM_BIND_PLAN (psm_bindplan.h), draw stages with images: asked, key found, plan held,
	// (=2) compared / differed with the registry unmoved (wrong) / moved meanwhile (raced), recorded,
	// not recorded (an image not plannable / the registry moved while resolving), counting stages
	// asked; ns: images + samplers resolved the ordinary way, the plan's own lookup, and (=2) the
	// ordinary image ns of the stages a plan held for; BIND_MEMO's stamp rule would have held.
	uint64_t plan_asked = 0, plan_found = 0, plan_held = 0, plan_compared = 0, plan_wrong = 0,
	         plan_raced = 0, plan_recorded = 0, plan_unstable = 0, plan_moved = 0, plan_counting = 0,
	         plan_memo_rule = 0;
	uint64_t plan_image_ns = 0, plan_cost_ns = 0, plan_held_image_ns = 0;
	// Bindless stages and their BindlessTable::Prepare time (part of resolve_ns).
	uint64_t bindless_stages = 0, bindless_ns = 0;
};
[[nodiscard]] BindStats GetBindStats() noexcept;
// The "bind plan" line (NPS5_PSM_BIND_PLAN != 0) since the last call; 0: nothing to print.
int FormatBindPlanStats(char* out, int size, uint32_t frames);
// NPS5_PSM_BINDLESS=1: shaders may sample bindless images (off by default; read once).
[[nodiscard]] bool BindlessEnabled() noexcept;

// Asked for each image of a draw's stage (psm_upscale.h); true: `ref` is bound instead. Null: none.
using ImageHook = bool (*)(const ShaderRecompiler::IR::CompiledShaderInfo& info, uint32_t image,
                           TextureRef& ref);
void SetImageHook(ImageHook hook);

#ifdef __OBJC__
// Sets the argument buffer at [[buffer(0)]] of `stage` on a compute/render encoder.
void ApplyStage(id<MTLCommandEncoder> encoder, EncoderStage stage, const StageBindings& bindings);
#endif

} // namespace Libs::Graphics::Psm

#endif // KYTY_GRAPHICS_PSM_BIND_H_
