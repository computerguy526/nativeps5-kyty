#ifndef EMULATOR_SRC_GRAPHICS_SHADER_RECTLISTSHADER_H_
#define EMULATOR_SRC_GRAPHICS_SHADER_RECTLISTSHADER_H_

#include <cstdint>
#include <vector>

namespace Libs::Graphics {

struct ShaderPixelInputInfo;
struct ShaderVertexInputInfo;

struct RectListShaders {
	std::vector<uint32_t> control;
	std::vector<uint32_t> evaluation;
};

// What the generated stages depend on: the pixel shader parameters the vertex shader exports (its
// location), where the pixel shader reads them, and whether they are flat. Two draws with equal
// parameters get identical SPIR-V, so the list keeps these instead of code (generatedStage.h).
struct RectListParameter {
	uint32_t input_location                             = 0;
	uint32_t output_location                            = 0;
	bool     flat                                       = false;
	bool     operator==(const RectListParameter&) const = default;
};

[[nodiscard]] std::vector<RectListParameter>
RectListParameters(const ShaderVertexInputInfo& vertex_info,
                   const ShaderPixelInputInfo*  pixel_info);
RectListShaders BuildRectListShaders(const std::vector<RectListParameter>& parameters);
RectListShaders BuildRectListShaders(const ShaderVertexInputInfo& vertex_info,
                                     const ShaderPixelInputInfo*  pixel_info);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_SHADER_RECTLISTSHADER_H_
