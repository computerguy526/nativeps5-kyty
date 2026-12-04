#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_FLIGHTRECDRAWPACK_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_FLIGHTRECDRAWPACK_H_

// KYTY_FLIGHTREC EvDraw / EvDispatch a2 word (pure; tests/FlightRecDrawPackTests.cpp):
//   bits 32..63 index of the draw in its flip, bit 31 keyed, bits 8..30 the draw's index (vertex)
//   count saturated at 0x7fffff (0 = dispatch, indirect or unknown), bits 0..7 the stage count.
// Readers that only take a2 >> 32, bit 31 and a2 & 0xff see the same values as before the count.

#include <algorithm>
#include <cstdint>

namespace Libs::Graphics::FlightRecDraw {

inline constexpr uint64_t kCountMax = 0x7fffffu;

[[nodiscard]] constexpr uint64_t PackA2(uint64_t index, bool keyed, uint64_t index_count,
                                        uint64_t stages) noexcept {
	return (index << 32u) | (keyed ? 1ull << 31u : 0) | (std::min(index_count, kCountMax) << 8u) |
	       (stages & 0xffu);
}
[[nodiscard]] constexpr uint32_t A2Count(uint64_t a2) noexcept {
	return static_cast<uint32_t>((a2 >> 8u) & kCountMax);
}

} // namespace Libs::Graphics::FlightRecDraw

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_FLIGHTRECDRAWPACK_H_ */
