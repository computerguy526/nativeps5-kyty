#ifndef KYTY_GRAPHICS_PSM_PSM_HOLD_LOGIC_H_
#define KYTY_GRAPHICS_PSM_PSM_HOLD_LOGIC_H_

// psm: the decisions of NPS5_PSM_HOLD_ACROSS (psm_sync.h) apart from Metal, so that op streams can test them. R has
// begin/end, I has image: the ranges and images the held dispatches use (State::held_ranges, held_images).

#include <algorithm>
#include <cstdint>
#include <cstring>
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

// NPS5_PSM_WD_HOLD (off): a WRITE_DATA of one to four dwords on the GPU timeline, while a render pass is open, is queued like a
// label-sized fill (psm_sync.mm small_fills): the next compute encoder or the commit writes it, so that it does not cut the
// pass. At most Queued of them wait.
inline constexpr size_t   Queued   = 1024;
inline constexpr uint64_t MaxBytes = 16; // (a query's counter pair is 16 bytes)

[[nodiscard]] constexpr bool MayQueueWrite(bool word, bool pass_open, uint64_t bytes, size_t queued) noexcept {
	return word && pass_open && bytes != 0 && bytes <= MaxBytes && (bytes & 3u) == 0 && queued + bytes / 4u <= Queued;
}

// The dwords of such a write, one fill each (a fill writes one value): how many (1 to 4), values to `out`.
[[nodiscard]] inline size_t SplitWrite(const void* data, uint64_t bytes, uint32_t out[4]) noexcept {
	const size_t n = static_cast<size_t>(bytes / 4u);
	for (size_t i = 0; i < n && i < 4; i++) {
		std::memcpy(&out[i], static_cast<const uint8_t*>(data) + i * 4u, 4);
	}
	return n;
}

} // namespace Libs::Graphics::Psm::HoldLogic

#endif
