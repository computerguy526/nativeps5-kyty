#ifndef KYTY_GRAPHICS_PSM_UPSCALE_H_
#define KYTY_GRAPHICS_PSM_UPSCALE_H_

// psm: MetalFX in a title, behind the words of the Vulkan renderer (host_gpu/renderer/metalfx.h,
// metalfxUe.h, sharpenLogic.h); all off without them.
//
//   KYTY_METALFX=temporal + KYTY_METALFX_UE=fsr3 | fsr30 (+ _UE_ROLES, _UE_SKIP, _MAX_IN_W, _MV_SIGN,
//       _JITTER_SIGN[_Y], _DEPTH_REVERSED, _AUTO_EXPOSURE): MetalFX temporal in place of the title's
//       FSR3 (before its post-processing and HUD, which stay native).
//   KYTY_SHARPEN=cas[:<strength>]: sharpens what that wrote.
//   KYTY_METALFX=spatial|temporal + KYTY_METALFX_PASS=<hash>:input[:<image>]: the spatial scaler
//       takes a draw's scene image to the size of its target.
//
// Not here: KYTY_METALFX_PASS of the other forms, _COMPUTE_PASS, _REACTIVE*, _FG*, _JITTER, _CYCLE, _FIND, and
// KYTY_SHARPEN on a title's own upscale pass.
//
// Recording thread.

#include "graphics/psm/psm_texture.h"

#include <cstdint>

namespace Libs::Graphics::ShaderRecompiler::IR {
struct CompiledShaderInfo;
struct ResourceSnapshot;
} // namespace Libs::Graphics::ShaderRecompiler::IR

namespace Libs::Graphics::Psm {
struct PassInfo;
}

namespace Libs::Graphics::Psm::Upscale {

// Reads the words and, when one is set, hooks the dispatches (psm_compute.h SetDispatchHook) and
// the image bindings of draws (psm_bind.h SetImageHook).
void Init();

// psm_draw, before it resolves the pixel stage's resources (they read what this made).
[[nodiscard]] bool DrawActive() noexcept;
void               BeforeDraw(const ShaderRecompiler::IR::CompiledShaderInfo& pixel,
                              const ShaderRecompiler::IR::ResourceSnapshot& resources, const PassInfo& pass);

// "metalfx <n> evals ..." per interval; 0: nothing to say.
int FormatStats(char* out, int size);

} // namespace Libs::Graphics::Psm::Upscale

#endif // KYTY_GRAPHICS_PSM_UPSCALE_H_
