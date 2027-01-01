#ifndef KYTY_GRAPHICS_PSM_PSM_PRESENT_SCALE_H_
#define KYTY_GRAPHICS_PSM_PSM_PRESENT_SCALE_H_

// psm: NPS5_PSM_PRESENT_MFX (off). The display buffer is shown in the window larger than it is (a title that renders a
// small display buffer, for example after KYTY_GPU_OUTPUT_STATUS=1080p, in a big or full-screen window): MetalFX spatial
// makes it the shown size first, and the present pass then draws that 1:1 instead of stretching it bilinearly.
// No GPU in here: the choice only (psm_device.mm PresentTexture does the work).

#include <cstdint>
#include <cstring>

namespace Libs::Graphics::Psm::PresentScale {

enum class Mode : uint8_t { Off, Spatial };

// "1" / "spatial": Spatial. Anything else (unset, "0", "", other words): Off.
[[nodiscard]] inline Mode Parse(const char* word) {
	if (word == nullptr) {
		return Mode::Off;
	}
	return std::strcmp(word, "1") == 0 || std::strcmp(word, "spatial") == 0 ? Mode::Spatial : Mode::Off;
}

// MetalFX spatial up to 3x per side here (the scaler's quality falls off beyond; a 720p buffer in a 4K window is 3x).
inline constexpr uint32_t MostScale = 3;
inline constexpr uint32_t MostSide  = 16384;

// pic: the display buffer; shown: the rectangle it is drawn into. True: scale it to shown_w x shown_h first.
// Only a real enlargement on both sides (a buffer shown at its size or smaller keeps the plain present).
[[nodiscard]] inline bool Wanted(Mode mode, uint32_t pic_w, uint32_t pic_h, uint32_t shown_w, uint32_t shown_h) {
	if (mode == Mode::Off || pic_w == 0 || pic_h == 0 || shown_w > MostSide || shown_h > MostSide) {
		return false;
	}
	if (shown_w <= pic_w || shown_h <= pic_h) {
		return false;
	}
	return shown_w <= pic_w * MostScale && shown_h <= pic_h * MostScale;
}

} // namespace Libs::Graphics::Psm::PresentScale

#endif // KYTY_GRAPHICS_PSM_PSM_PRESENT_SCALE_H_
