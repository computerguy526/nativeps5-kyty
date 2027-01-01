#ifndef KYTY_GRAPHICS_PSM_PSM_DEPTH_EXPORT_H_
#define KYTY_GRAPHICS_PSM_PSM_DEPTH_EXPORT_H_

// NPS5_PSM_DROP_DEPTH_EXPORT=1 (default off): a pixel program that exports depth, drawn into a pass without a depth target, uses
// its ShaderFlagNoDepthExport variant (psm_spirv.h: FragDepth masked). On the guest's GPU the Z export goes nowhere then; Metal
// refuses the pipeline instead ("depthAttachmentPixelFormat is not valid and shader writes to depth") and the draw is lost.
// Pure; tests: tests/psm/psm_depth_export_test.cpp.

#include <cstdint>

namespace Libs::Graphics::Psm::DepthExport {

[[nodiscard]] constexpr bool ParseOn(const char* value) {
	return value != nullptr && value[0] == '1';
}

// Whether a draw takes the variant without the depth export.
[[nodiscard]] constexpr bool Drop(bool word, bool writes_depth, bool pass_has_depth_target) {
	return word && writes_depth && !pass_has_depth_target;
}

// A pipeline key's depth attachment format (MTLPixelFormatInvalid = 0: the pass has no depth target).
[[nodiscard]] constexpr bool KeyHasDepth(uint32_t depth_format) {
	return depth_format != 0;
}

} // namespace Libs::Graphics::Psm::DepthExport

#endif // KYTY_GRAPHICS_PSM_PSM_DEPTH_EXPORT_H_
