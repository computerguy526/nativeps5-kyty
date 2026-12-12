#ifndef KYTY_GRAPHICS_PSM_COVER_H_
#define KYTY_GRAPHICS_PSM_COVER_H_

// psm_texture: whether a buffer write is a write of one image's memory. All of it (its last sixteenth may be padding that
// the writer leaves out) and no more than about it: the binding of a larger buffer that only contains the image (a frame
// heap, a buffer the game clears whole) says nothing about the image. NPS5_PSM_COVER_SLACK=<permille> (1000): how much
// larger than the image the write may be, plus 64 KiB. Pure: tests/psm/psm_cover_test.cpp.

#include <cstdint>

namespace Libs::Graphics::Psm::Cover {

[[nodiscard]] constexpr bool SizeFits(uint64_t size, uint64_t bytes, uint32_t slack_permille) {
	return size + bytes / 16u >= bytes && size <= bytes + bytes * slack_permille / 1000u + 65536u;
}

[[nodiscard]] constexpr bool Covers(uint64_t address, uint64_t size, uint64_t base, uint64_t bytes, uint32_t slack_permille) {
	return bytes != 0 && address <= base && address + size >= base + bytes - bytes / 16u && SizeFits(size, bytes, slack_permille);
}

} // namespace Libs::Graphics::Psm::Cover

#endif // KYTY_GRAPHICS_PSM_COVER_H_
