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
//   KYTY_SHARPEN=cas[:<strength>] without KYTY_METALFX: sharpens what a title's own temporal upscale
//       pass drew (before its post-processing and HUD). The pass: the ones metalfx.cpp knows, or
//       KYTY_METALFX_PASS=<hash>[:1019|:1007].
//   KYTY_METALFX=spatial|temporal: MetalFX in place of that pass's draw (layout 1019).
//
//   NPS5_PSM_METALFX_4K=1|2, with it: its picture at the screen's size (psm_upscale_logic.h FullMode).
//   NPS5_PSM_METALFX_JITTER=1, with temporal: the scene is drawn a part of a pixel aside (SceneJitter).
//
// Not here: KYTY_METALFX_PASS of the other forms, _COMPUTE_PASS, _REACTIVE*, _FG*, _JITTER, _CYCLE, _FIND, and
// KYTY_METALFX on a pass of layout 1007.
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
// After each frame: the mode the menu asked for meanwhile (MetalFx::SetUpscaleMode).
void FrameEnd();

// psm_draw, before it resolves the pixel stage's resources (they read what this made).
[[nodiscard]] bool DrawActive() noexcept;
// True: the draw has been made another way, it is not encoded.
[[nodiscard]] bool BeforeDraw(const ShaderRecompiler::IR::CompiledShaderInfo& pixel,
                              const ShaderRecompiler::IR::ResourceSnapshot& resources, const PassInfo& pass);
// After a draw BeforeDraw let through was encoded (ends the pass when it has something to add).
void AfterDraw();

// What a draw with a depth buffer of w x h is moved by this frame, in pixels, to the right and down. False: not at all.
[[nodiscard]] bool SceneMove(uint32_t w, uint32_t h, float (&move)[2]) noexcept;

// How many pictures NPS5_PSM_METALFX_4K has made (tests).
[[nodiscard]] uint64_t CountFull() noexcept;

#ifdef __OBJC__
// NPS5_PSM_PRESENT_MFX (psm_present_scale.h): `picture` made w x h by MetalFX spatial, encoded into the current command
// buffer (no encoder open). `picture` itself when the word is off, the sizes are no enlargement or MetalFX refuses.
[[nodiscard]] id<MTLTexture> ForPresent(id<MTLTexture> picture, uint32_t w, uint32_t h);
#endif

// "metalfx <n> evals ..." per interval; 0: nothing to say.
int FormatStats(char* out, int size);

} // namespace Libs::Graphics::Psm::Upscale

#endif // KYTY_GRAPHICS_PSM_UPSCALE_H_
