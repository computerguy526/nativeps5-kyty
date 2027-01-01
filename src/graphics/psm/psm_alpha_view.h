#ifndef KYTY_GRAPHICS_PSM_PSM_ALPHA_VIEW_H_
#define KYTY_GRAPHICS_PSM_PSM_ALPHA_VIEW_H_

// KYTY_ALPHA_VIEW_READS_RED=1 (default off; same word as the Kyty fork's 405fd020b, Crispy81 "Read one-channel textures through
// alpha-only views"): an 8-bit one-channel texture (Metal R8Unorm) whose descriptor selects alpha for every component reads its
// only channel. The host returns 1 for the missing alpha, so a glyph atlas viewed that way drew a solid box per letter (TLOU Part
// II menu shadow; Wolverine PPSA03671 capitals, AnyPS5 #26043). Pure; tests: tests/psm/psm_alpha_view_test.cpp.

#include <cstdint>

namespace Libs::Graphics::Psm::AlphaView {

constexpr uint32_t MetalR8Unorm = 10;                       // MTLPixelFormatR8Unorm
constexpr uint32_t AllAlpha     = 7u | 7u << 3u | 7u << 6u | 7u << 9u; // DST_SEL_X..W = W,W,W,W
constexpr uint32_t AllRed       = 4u | 4u << 3u | 4u << 6u | 4u << 9u; // X,X,X,X

[[nodiscard]] constexpr bool ParseOn(const char* value) {
	return value != nullptr && value[0] == '1';
}

// The DST_SEL a sampled view uses.
[[nodiscard]] constexpr uint32_t DstSel(uint32_t dst_sel, uint32_t pixel_format, bool storage, bool word) {
	return word && !storage && pixel_format == MetalR8Unorm && (dst_sel & 0xfffu) == AllAlpha ? AllRed : dst_sel;
}

} // namespace Libs::Graphics::Psm::AlphaView

#endif // KYTY_GRAPHICS_PSM_PSM_ALPHA_VIEW_H_
