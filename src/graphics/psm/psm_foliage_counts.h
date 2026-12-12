#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_FOLIAGE_COUNTS_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_FOLIAGE_COUNTS_H_

// psmetal: does the foliage lever fire on psm's draws? Counted where ApplyFoliage gives a vertex
// program its effect (psm_foliage.h): vertex draws looked at, draws with an effect, draws whose
// feedback store is left out (fast >= 1), draws with pinned words (still), draws with export aliases
// (fast 2). Printed with the perf line ("[psm] foliage: ...", per frame). Pure: tests/PsmFoliageCountsTests.cpp.

#include <atomic>
#include <cstdint>

namespace Libs::Graphics::Psm::FoliageCounts {

inline constexpr uint32_t kOpNoStore = 1u; // FoliageLever::kOpNoStore
inline constexpr uint32_t kOpAlias   = 2u; // FoliageLever::kOpAlias

struct Snapshot {
	uint64_t looked = 0, effect = 0, nostore = 0, pinned = 0, alias = 0;
};

struct Counters {
	std::atomic<uint64_t> looked {0}, effect {0}, nostore {0}, pinned {0}, alias {0};

	// One vertex draw the lever looked at; ops / pin count of the effect it got (0 / 0: none).
	void Note(uint32_t ops, uint32_t pins) {
		looked.fetch_add(1, std::memory_order_relaxed);
		if (ops == 0 && pins == 0) {
			return;
		}
		effect.fetch_add(1, std::memory_order_relaxed);
		if ((ops & kOpNoStore) != 0) nostore.fetch_add(1, std::memory_order_relaxed);
		if ((ops & kOpAlias) != 0) alias.fetch_add(1, std::memory_order_relaxed);
		if (pins != 0) pinned.fetch_add(1, std::memory_order_relaxed);
	}
	// The counts since the last Take, zeroed.
	Snapshot Take() {
		return {looked.exchange(0), effect.exchange(0), nostore.exchange(0), pinned.exchange(0),
		        alias.exchange(0)};
	}
};

inline Counters& The() {
	static Counters c;
	return c;
}

} // namespace Libs::Graphics::Psm::FoliageCounts

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_FOLIAGE_COUNTS_H_
