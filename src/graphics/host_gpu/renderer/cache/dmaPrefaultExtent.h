#pragma once

// KYTY_DMA_PREFAULT_EXTENT_KB=<n> (default 0 = off): before a shader that reads guest memory
// through its page table (DMA) runs, a user-data pointer that is a table base (64 KiB aligned, in a
// GPU mapping) makes the contiguous GPU-mapped extent behind it resident, up to n KiB
// (BufferCache::MakeResident).
//
// A DMA read of a 16 KiB page no cached buffer covers reads zero and only records the fault; the
// buffer exists from the next submission on. KYTY_DMA_PREFAULT_KB covers the first KiB at every
// pointer, enough for per-draw constants, not for a table the shader indexes deep into. PPSA34056
// (PPSA34056): a compute pass reads a 1 MiB table through its base pointer; the title maps the
// table's 64 KiB pages long before gameplay but the GPU first reads some of them minutes later, one
// page at a time: each first read gave zeros for one frame (the hero's triangles thrown across the
// view, the zeroed depth then culled the scene behind for the next frame). The base pointer was the
// start of the first 64 KiB mapping of the run; the extent is the rest of the base's mapping plus
// every following mapping that starts where the previous one ends. Only committed, GPU-mapped pages
// are made resident, so the cost is page-table lookups for pages that already have a buffer and one
// buffer per page that has none; the extent walk is memoised per base until a mapping changes.
//
// The decisions are pure (CPU-tested: tests/DmaPrefaultExtentTests.cpp).

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics::DmaPrefaultExtent {

constexpr uint64_t MaxKb = 64u * 1024u; // 64 MiB

// "<n>" in KiB (decimal), clamped to MaxKb; anything else (or unset, or 0) is off. Returns bytes.
[[nodiscard]] constexpr uint64_t ParseBytes(const char* value) {
	if (value == nullptr || *value == '\0') {
		return 0;
	}
	uint64_t kb = 0;
	for (const char* p = value; *p != '\0'; p++) {
		if (*p < '0' || *p > '9') {
			return 0;
		}
		kb = kb * 10u + static_cast<uint64_t>(*p - '0');
		if (kb > MaxKb) {
			kb = MaxKb;
		}
	}
	return kb << 10u;
}

// `query(addr, &start, &size)`: the GPU-mapped range holding addr (false: none / not GPU-mapped).
// A table base is 64 KiB aligned (BaseAlign) and inside a GPU mapping (direct-memory mappings do
// not merge, so it is usually that mapping's start). The contiguous GPU-mapped extent from `base`:
// the rest of its mapping plus every following mapping that starts where the previous one ends, at
// most `cap` bytes; 0 when base is not such a base.
constexpr uint64_t BaseAlign = 0x10000;

template <typename Query>
[[nodiscard]] uint64_t Extent(uint64_t base, uint64_t cap, Query&& query) {
	if (base == 0 || cap == 0 || (base & (BaseAlign - 1u)) != 0) {
		return 0;
	}
	uint64_t start = 0;
	uint64_t size  = 0;
	if (!query(base, &start, &size) || size == 0 || start > base || base - start >= size) {
		return 0;
	}
	uint64_t extent = start + size - base;
	while (extent < cap) {
		const uint64_t next = base + extent;
		if (next < base) {
			break; // wrapped
		}
		if (!query(next, &start, &size) || start != next || size == 0) {
			break;
		}
		extent += size;
	}
	return extent < cap ? extent : cap;
}

// The extents walked, per base, valid while the mapping generation is unchanged.
class Memo {
public:
	static constexpr size_t Slots = 64;
	[[nodiscard]] bool      Find(uint64_t base, uint64_t generation, uint64_t* extent) const {
		const auto& e = m_slots[Slot(base)];
		if (e.base == base && e.generation == generation && e.valid) {
			*extent = e.extent;
			return true;
		}
		return false;
	}
	void Store(uint64_t base, uint64_t generation, uint64_t extent) {
		m_slots[Slot(base)] = {base, generation, extent, true};
	}

private:
	struct Entry {
		uint64_t base       = 0;
		uint64_t generation = 0;
		uint64_t extent     = 0;
		bool     valid      = false;
	};
	[[nodiscard]] static size_t Slot(uint64_t base) {
		return static_cast<size_t>((base >> 16u) ^ (base >> 28u)) % Slots;
	}
	std::array<Entry, Slots> m_slots {};
};

} // namespace Libs::Graphics::DmaPrefaultExtent
