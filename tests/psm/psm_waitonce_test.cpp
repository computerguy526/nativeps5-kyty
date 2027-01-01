// NPS5_PSM_WAIT_ONCE (psm_waitonce.h): a draw waits for a stuck build past the cap once, not once per draw.
#include "graphics/psm/psm_waitonce.h"
#include "psm_test.h"

namespace WO = Libs::Graphics::Psm::WaitOnce;

PSM_TEST(word_parses) {
	PSM_CHECK(WO::ParseOn("1"));
	PSM_CHECK(!WO::ParseOn("0"));
	PSM_CHECK(!WO::ParseOn(""));
	PSM_CHECK(!WO::ParseOn(nullptr));
}

PSM_TEST(word_off_keeps_every_wait) {
	// negative control: without the word a module that ran out is waited for again
	for (const int64_t w: {int64_t {-1}, int64_t {0}, int64_t {6'000'000}}) {
		PSM_CHECK(WO::WaitNs(false, true, w) == w);
		PSM_CHECK(WO::WaitNs(false, false, w) == w);
	}
}

PSM_TEST(word_on_skips_only_modules_that_ran_out) {
	PSM_CHECK(WO::WaitNs(true, false, -1) == -1);
	PSM_CHECK(WO::WaitNs(true, false, 6'000'000) == 6'000'000);
	PSM_CHECK(WO::WaitNs(true, true, -1) == 0);
	PSM_CHECK(WO::WaitNs(true, true, 6'000'000) == 0);
	PSM_CHECK(WO::WaitNs(true, true, 0) == 0);
}

PSM_TEST(ran_out_needs_a_full_wait_on_a_pending_module) {
	const uint64_t cap = 30'000'000'000ull;
	PSM_CHECK(WO::RanOut(-1, cap, cap, true));
	PSM_CHECK(WO::RanOut(-1, cap + 5, cap, true));
	PSM_CHECK(!WO::RanOut(-1, cap - 1, cap, true));  // built or budget spent before the cap: not marked
	PSM_CHECK(!WO::RanOut(-1, cap + 5, cap, false)); // built at the last moment
	PSM_CHECK(!WO::RanOut(0, cap + 5, cap, true));   // never asked to wait
	PSM_CHECK(WO::RanOut(4'000'000, 4'000'000, 4'000'000, true)); // a budget wait that ran out marks it too
}

PSM_TEST(sequence_of_draws) {
	// one module stuck for 3 caps; 5 draws each asking to wait until built: off waits 5 caps, on waits 1
	const uint64_t cap = 30;
	for (const bool on: {false, true}) {
		bool     marked = false;
		uint64_t total  = 0;
		for (int draw = 0; draw < 5; draw++) {
			const int64_t w = WO::WaitNs(on, marked, -1);
			const uint64_t waited = w == 0 ? 0 : cap;
			total += waited;
			if (WO::RanOut(w, waited, cap, true)) marked = true;
		}
		PSM_CHECK(total == (on ? cap : 5 * cap));
	}
}

PSM_TEST_MAIN()
