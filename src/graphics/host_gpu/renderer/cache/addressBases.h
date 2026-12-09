#pragma once

// KYTY_BACK_ADDRESS_BASES=1 (renderCompute.cpp, default off; upstream c174ade18): a compute
// shader's global (device-address) loads read a guest page that no cached buffer covers as zero
// and only record the fault, so the pages after each base the shader reads from its flattened SRT
// (ShaderInfo::address_bases: the SRT dword slots of the low and high half) get a buffer before
// the dispatch. A table the game writes once into a fresh slot of a constant ring and reads in the
// next dispatch is read before any fault could have cached it (PPSA34056: the colour
// grading LUT builder reads its per-segment grading parameters through such a pointer at boot;
// with zeros the 64^3 LUT it bakes is black outside one luma band: the grey wash with black
// blotches of every non-first level).
//
// The decision which addresses to back is pure (CPU-tested: tests/AddressBasesTests.cpp); the
// renderer checks each is mapped and asks the buffer cache for a buffer holding it.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace Libs::Graphics::AddressBases {

// Pages backed after each base: the base's own page and the two after it (upstream: 32 KiB past
// the base with 16 KiB pages).
constexpr uint32_t PagesPerBase = 3;

// The addresses to back: base + k x page_size (k < pages) for every base whose two slots are
// inside the flattened SRT; bases of 0 (an unset pointer) and repeated bases are skipped, and the
// address stays inside 40 bits (the guest space).
[[nodiscard]] inline std::vector<uint64_t> Addresses(std::span<const uint32_t>                flat,
                                                     std::span<const std::array<uint32_t, 2>> bases,
                                                     uint64_t page_size,
                                                     uint32_t pages = PagesPerBase) {
	std::vector<uint64_t> out;
	std::vector<uint64_t> seen;
	constexpr uint64_t    GuestLimit = uint64_t {1} << 40u;
	for (const auto& [low, high]: bases) {
		if (low >= flat.size() || high >= flat.size()) continue;
		const uint64_t base = uint64_t {flat[low]} | (uint64_t {flat[high]} << 32u);
		if (base == 0 || base >= GuestLimit) continue;
		bool repeated = false;
		for (const auto s: seen)
			repeated |= s == base;
		if (repeated) continue;
		seen.push_back(base);
		for (uint32_t k = 0; k < pages; k++) {
			const uint64_t address = base + uint64_t {k} * page_size;
			if (address >= GuestLimit || address < base) break;
			out.push_back(address);
		}
	}
	return out;
}

} // namespace Libs::Graphics::AddressBases
