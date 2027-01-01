// psm_bindless_publish: when the residency sets are committed before a translation word names a texture
// (NPS5_PSM_BINDLESS_RESIDENT_FIRST). Synthetic ticks; the real-device case is psm_bindless_test's publish_in_flight.
#include "graphics/psm/psm_bindless_publish.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm::BindlessPublish;

PSM_TEST(parse) {
	// On by default (wolvperf16): only "0" turns it off.
	PSM_CHECK(ParseMode(nullptr) == Mode::ResidentFirst);
	PSM_CHECK(ParseMode("") == Mode::ResidentFirst);
	PSM_CHECK(ParseMode("x") == Mode::ResidentFirst);
	PSM_CHECK(ParseMode("1") == Mode::ResidentFirst);
	PSM_CHECK(ParseMode("3") == Mode::CopyFirst); // wolvcp2
	PSM_CHECK(ParseMode("4") == Mode::ResidentFirst);
	PSM_CHECK(ParseMode("0") == Mode::Count);
	PSM_CHECK(ParseMode("2") == Mode::PerWord);
	PSM_CHECK(Batched(Mode::ResidentFirst) && Batched(Mode::CopyFirst) && !Batched(Mode::PerWord) && !Batched(Mode::Count));
}

PSM_TEST(in_flight) {
	PSM_CHECK(!InFlight(1, 0)); // the first tick: nothing committed
	PSM_CHECK(!InFlight(10, 9)); // every committed tick completed (completion labels, SERIAL, LEAD_MAX=1)
	PSM_CHECK(InFlight(10, 8)); // tick 9 may still run
	PSM_CHECK(InFlight(10, 0));
	PSM_CHECK(!InFlight(10, 10) && !InFlight(10, 12)); // (a completion word ahead of the recorder's)
}

PSM_TEST(decide) {
	for (const auto mode: {Mode::Count, Mode::ResidentFirst, Mode::PerWord}) {
		// Null and pending words, a clean set, or an idle GPU: nothing to do in either mode.
		PSM_CHECK(Decide(mode, false, true, 10, 5) == Verdict::Safe);
		PSM_CHECK(Decide(mode, true, false, 10, 5) == Verdict::Safe);
		PSM_CHECK(Decide(mode, true, true, 10, 9) == Verdict::Safe);
		PSM_CHECK(Decide(mode, true, true, 1, 0) == Verdict::Safe);
	}
	PSM_CHECK(Decide(Mode::Count, true, true, 10, 8) == Verdict::Hazard);
	PSM_CHECK(Decide(Mode::ResidentFirst, true, true, 10, 8) == Verdict::Commit);
	PSM_CHECK(Decide(Mode::ResidentFirst, true, true, 1000, 0) == Verdict::Commit);
	PSM_CHECK(Decide(Mode::PerWord, true, true, 10, 8) == Verdict::Commit);
}

// wolvcp2: the copy is taken only in mode 3, for a word that needed the commit, of a plain heap, while an older tick
// that read the region is not known complete (it may be running: wcprun_b3 tick 47745).
PSM_TEST(copy_first) {
	PSM_CHECK(CopyFirst(Mode::CopyFirst, true, false, 47745, 47744)); // the b3 case: recording 47746, 47745 running
	PSM_CHECK(!CopyFirst(Mode::CopyFirst, true, false, 47744, 47744)); // its readers are done: in place
	PSM_CHECK(!CopyFirst(Mode::CopyFirst, true, false, 0, 47744));     // no older reader (a fresh copy: this tick only)
	PSM_CHECK(!CopyFirst(Mode::CopyFirst, false, false, 47745, 47744)); // already resident: in place
	PSM_CHECK(!CopyFirst(Mode::CopyFirst, true, true, 47745, 47744));  // runtime heaps keep their region
	for (const auto mode: {Mode::Count, Mode::ResidentFirst, Mode::PerWord}) {
		PSM_CHECK(!CopyFirst(mode, true, false, 47745, 47744)); // modes 0-2: unchanged (in place)
	}
	// Decide is the same for mode 3 as for mode 1 (one commit per Prepare).
	PSM_CHECK(Decide(Mode::CopyFirst, true, true, 10, 8) == Verdict::Commit);
	PSM_CHECK(Decide(Mode::CopyFirst, true, true, 10, 9) == Verdict::Safe);
}

PSM_TEST_MAIN()
