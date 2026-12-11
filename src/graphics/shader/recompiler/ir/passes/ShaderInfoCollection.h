#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SHADERINFOCOLLECTION_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SHADERINFOCOLLECTION_H_

#include "graphics/shader/recompiler/ir/ShaderIR.h"

namespace Libs::Graphics::ShaderRecompiler::IR {

// Completes the immutable shader interface after resource tracking. On failure Program::info and
// all completion state remain unchanged.
void CollectShaderInfo(Program& program, ShaderStageInputInfo input_info);

// The highest pixel input a pixel program reads at or past `input_num` (GetAttribute,
// GetAttributeF16, GetInterpolationParameter, GetParameterField), or UINT32_MAX when it reads none.
// The count is the draw's (SPI_PS_IN_CONTROL.NUM_INTERP), not the program's: CollectShaderInfo
// stops the emulator on such a read, the translator refuses the program instead (its draws are
// skipped).
[[nodiscard]] uint32_t PixelInputPastCount(const Program& program, uint32_t input_num);

} // namespace Libs::Graphics::ShaderRecompiler::IR

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SHADERINFOCOLLECTION_H_ */
