// The stage tracker and the loader watch of the first draw's wait (psm_prepare_stage.h): synthetic times, no Metal.
#include "graphics/psm/psm_prepare_stage.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm::Cache::Stage;

PSM_TEST(a_stage_names_itself_when_it_ends_and_when_it_lasts) {
	Tracker t("loader");
	PSM_CHECK(t.Enter("list-load", 1000).empty()); // nothing ended
	PSM_CHECK(t.Beat(3000, 5000).empty());          // 2 s: too early
	const auto beat = t.Beat(6000, 5000);
	PSM_CHECK(beat == "loader stage list-load: still in it after 5000 ms");
	PSM_CHECK(t.Beat(8000, 5000).empty());          // the next line 5 s after the last one
	PSM_CHECK(!t.Beat(11000, 5000).empty());
	PSM_CHECK(t.Beat(99000, 0).empty());            // off
	const auto done = t.Enter("list-items", 12000);
	PSM_CHECK(done == "loader stage list-load done in 11000 ms");
	PSM_CHECK(t.Name() == "list-items");
	PSM_CHECK(t.Leave(12500) == "loader stage list-items done in 500 ms");
	PSM_CHECK(t.Name().empty() && t.Leave(13000).empty() && t.Beat(99999, 1000).empty());
}

PSM_TEST(the_stall_limit_word) {
	PSM_CHECK(StallLimitMs(nullptr) == 30000);
	PSM_CHECK(StallLimitMs("") == 30000);
	PSM_CHECK(StallLimitMs("45") == 45000);
	PSM_CHECK(StallLimitMs("0") == 0);
	PSM_CHECK(StallLimitMs("x") == 30000);
	PSM_CHECK(StallLimitMs("-3") == 30000);
}

PSM_TEST(the_token_is_given_up_only_when_nothing_progresses) {
	LoaderWatch w;
	const uint64_t limit = 30000;
	PSM_CHECK(!w.Stalled(0, 5, true, limit));        // first sight
	PSM_CHECK(!w.Stalled(29000, 5, true, limit));
	PSM_CHECK(w.Stalled(30000, 5, true, limit));     // 30 s without change: give it up
	// progress (a program translated) restarts the time: a slow first start that works is never cut
	LoaderWatch slow;
	for (uint64_t now = 0, sig = 1; now < 300000; now += 10000, sig++) {
		PSM_CHECK(!slow.Stalled(now, sig, true, limit));
	}
	// other work outstanding (builds the first draw waits for): never
	LoaderWatch busy;
	for (uint64_t now = 0; now < 300000; now += 10000) {
		PSM_CHECK(!busy.Stalled(now, 7, false, limit));
	}
	// the only-token time counts from when it became the only thing
	LoaderWatch late;
	PSM_CHECK(!late.Stalled(0, 9, false, limit));
	PSM_CHECK(!late.Stalled(100000, 9, true, limit));
	PSM_CHECK(!late.Stalled(120000, 9, true, limit));
	PSM_CHECK(late.Stalled(130000, 9, true, limit));
	// 0: off
	LoaderWatch off;
	PSM_CHECK(!off.Stalled(0, 1, true, 0) && !off.Stalled(9999999, 1, true, 0));
	// Reset starts again
	w.Reset();
	PSM_CHECK(!w.Stalled(31000, 5, true, limit));
}

PSM_TEST_MAIN()
