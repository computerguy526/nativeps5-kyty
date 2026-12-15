#ifndef KYTY_GRAPHICS_PSM_PSM_HOLD_LOGIC_H_
#define KYTY_GRAPHICS_PSM_PSM_HOLD_LOGIC_H_

// psm: the decisions of NPS5_PSM_HOLD_ACROSS (psm_sync.h) apart from Metal, so that op streams can test them. R has
// begin/end, I has image: the ranges and images the held dispatches use (State::held_ranges, held_images).

#include <algorithm>
#include <cstdint>
#include <vector>

namespace Libs::Graphics::Psm::HoldLogic {

// How many dispatches may be held at once: 16 inside a pass; with HOLD_ACROSS=n the larger of the two.
[[nodiscard]] constexpr size_t Cap(uint32_t across) noexcept {
	return std::max<size_t>(16, across);
}

// Whether a pass that attaches `image`, which lives at [address, address + bytes) of the guest's memory, may begin
// with the dispatches still held: no held one reads or writes that image, nor any of those bytes. A size that is not
// known (0) is a doubt: not clear.
template <typename R, typename I>
[[nodiscard]] bool ClearOfAttachment(const std::vector<R>& ranges, const std::vector<I>& images, const void* image,
                                     uint64_t address, uint64_t bytes) noexcept {
	if (std::ranges::any_of(images, [&](const I& i) { return i.image == image; })) {
		return false;
	}
	return bytes != 0 && !std::ranges::any_of(ranges, [&](const R& r) { return address < r.end && r.begin < address + bytes; });
}

} // namespace Libs::Graphics::Psm::HoldLogic

#endif
