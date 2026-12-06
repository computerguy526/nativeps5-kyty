#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHARPEN_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHARPEN_H_

// nps5 v149sharp: KYTY_SHARPEN=cas[:<strength>] (default off), the contrast-adaptive sharpen of the
// output of a title's own temporal upscale pass. What it does and why: sharpenLogic.h. Where:
// RenderExecutor::TryMetalFxUpscale notes the pass draw, FinishMetalFx records the sharpen right
// after it (metalfx.cpp). The compute pipeline (gpu_cas_sharpen.comp) is built at start-up
// (RenderContext, Prepare below), never in play, so a prepared cache holds it and it compiles
// nothing live; the build counts on the opening card. Recording: the output is copied into a
// scratch image of its size (kept until exit, one per size), the kernel reads the copy and writes
// the output (RGBA16F storage view). One "Sharpen 10s:" console line every 10 s: pass draws,
// sharpened, skipped by reason.
#include "graphics/host_gpu/renderer/sharpenLogic.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>

namespace Libs::Graphics {
struct GraphicContext;
class Image;
} // namespace Libs::Graphics

namespace Libs::Graphics::Sharpen {

// The KYTY_SHARPEN setting (read once).
[[nodiscard]] const Config& Setting();
[[nodiscard]] inline bool   Enabled() {
	return Setting().on;
}

// Start-up: builds the pipeline when KYTY_SHARPEN is on, and in every cache prepare run (logged;
// BuildAtStartup). Without KYTY_SHARPEN the sharpen stays off.
void Prepare(GraphicContext& graphics);

// A pass draw whose output the sharpen takes (counted for the summary line).
void NotePassDraw();
// A pass draw left alone (counted by reason).
void NoteSkip(Skip reason);

// Records the sharpen of `output` through the native command buffer `cmd` (outside rendering, the
// caller's recorder drained; the caller forgets its bound state afterwards). Skip::None = recorded
// (the output was written: the caller commits the GPU write).
[[nodiscard]] Skip Record(GraphicContext& graphics, vk::CommandBuffer cmd, Image& output,
                          uint64_t shader_hash);

} // namespace Libs::Graphics::Sharpen

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHARPEN_H_
