// NPS5_PSM_HTILE_EXPAND (psm_htile_expand.h): the HTILE words the depth block would leave, for kernels that read them.
// Synthetic frame in the shape of SAROS's: the game clears a depth target's HTILE (a fill), a depth pre-pass draws
// into the target, then a depth-export kernel binds the HTILE. No GPU.
#include "graphics/psm/psm_htile_expand.h"
#include "psm_test.h"

#include <vector>

using Libs::Graphics::Psm::HtileExpand::ExpandedWord;
using Libs::Graphics::Psm::HtileExpand::Fill;
using Libs::Graphics::Psm::HtileExpand::Tracker;

namespace {
constexpr uint64_t Htile = 0x31d9160000ull; // made-up layout: depth 0x31d8cb0000 + 0x4b0000
constexpr uint64_t Size  = 0x20000;

std::vector<Fill> TakeAll(Tracker& t, uint64_t address, uint64_t size) {
	std::vector<Fill> fills;
	t.Take(address, size, [&](const Fill& f) { fills.push_back(f); });
	return fills;
}
} // namespace

// Radv's expanded words: zmask 15 and the full range; with stencil also SMem 3 and SR0/SR1 "unknown".
PSM_TEST(expanded_words_are_radvs) {
	PSM_CHECK(ExpandedWord(false) == 0xfffc000fu);
	PSM_CHECK(ExpandedWord(true) == 0xfffff3ffu);
	PSM_CHECK((ExpandedWord(false) & 0xfu) == 0xfu); // zmask: not "cleared"
	PSM_CHECK((ExpandedWord(true) & 0xfu) == 0xfu);
	PSM_CHECK(((ExpandedWord(true) >> 8u) & 3u) == 3u); // SMem: stencil expanded
}

// The fault's frame: clear, pre-pass, export kernel. The kernel's binding gets one fill of the whole HTILE.
PSM_TEST(prepass_then_kernel_gets_one_fill) {
	Tracker t;
	t.Written(Htile, Size); // the game's clear fill (nothing drawn yet: no effect)
	PSM_CHECK(!t.AnyPending());
	t.Drawn(Htile, Size, true); // pre-pass draws (several)
	t.Drawn(Htile, Size, true);
	PSM_CHECK(t.AnyPending());
	const auto fills = TakeAll(t, Htile, Size);
	PSM_CHECK(fills.size() == 1);
	PSM_CHECK(fills[0].address == Htile && fills[0].size == Size && fills[0].word == 0xfffff3ffu);
	PSM_CHECK(!t.AnyPending());
	PSM_CHECK(TakeAll(t, Htile, Size).empty()); // a second reader: already expanded
}

// The game's own write after the draws (its clear for the next frame, a copy) wins: no fill over it.
PSM_TEST(game_write_after_draws_cancels) {
	Tracker t;
	t.Drawn(Htile, Size, false);
	t.Written(Htile + 0x100, 4); // any overlap
	PSM_CHECK(!t.AnyPending());
	PSM_CHECK(TakeAll(t, Htile, Size).empty());
	t.Drawn(Htile, Size, false); // drawn again: pending again
	const auto fills = TakeAll(t, Htile, Size);
	PSM_CHECK(fills.size() == 1 && fills[0].word == 0xfffc000fu);
}

// Only bindings that overlap the HTILE take it; a big heap binding over it does too.
PSM_TEST(only_overlapping_bindings) {
	Tracker t;
	t.Drawn(Htile, Size, true);
	PSM_CHECK(TakeAll(t, Htile + Size, 0x1000).empty());     // just after
	PSM_CHECK(TakeAll(t, Htile - 0x1000, 0x1000).empty());   // just before
	PSM_CHECK(TakeAll(t, Htile, 0).empty());                 // empty binding
	PSM_CHECK(t.Pending(Htile));
	PSM_CHECK(TakeAll(t, Htile - 0x100000, 0x200000).size() == 1); // a heap that holds it
}

// Two targets: each its own word and its own state.
PSM_TEST(two_targets_apart) {
	Tracker           t;
	constexpr uint64_t Other = Htile + 0x1000000;
	t.Drawn(Htile, Size, true);
	t.Drawn(Other, 0x8000, false);
	t.Written(Other, 0x8000);
	PSM_CHECK(t.Pending(Htile) && !t.Pending(Other));
	auto fills = TakeAll(t, Htile, 0x2000000);
	PSM_CHECK(fills.size() == 1 && fills[0].address == Htile);
	t.Drawn(Other, 0x8000, false);
	fills = TakeAll(t, Htile, 0x2000000);
	PSM_CHECK(fills.size() == 1 && fills[0].address == Other && fills[0].word == 0xfffc000fu);
}

// Nonsense ranges are ignored; the table does not grow without end.
PSM_TEST(bad_ranges_and_bound) {
	Tracker t;
	t.Drawn(0, Size, true);
	t.Drawn(Htile, 0, true);
	t.Drawn(Htile, 6, true); // not whole dwords
	PSM_CHECK(!t.AnyPending());
	for (uint64_t i = 0; i < Tracker::MaxRanges + 10; i++) {
		t.Drawn(0x100000000ull + i * 0x100000, 0x1000, false);
	}
	PSM_CHECK(t.AnyPending());
	PSM_CHECK(TakeAll(t, 0, UINT64_MAX).size() <= Tracker::MaxRanges);
	PSM_CHECK(!t.AnyPending());
}

PSM_TEST_MAIN()
