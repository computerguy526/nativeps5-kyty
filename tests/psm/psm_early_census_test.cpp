// psm_early_census.h: which draws could take early tests (NPS5_PSM_EARLY_CENSUS).
#include "graphics/psm/psm_early_census.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm::EarlyCensus;

static Draw Base() {
	Draw d;
	d.has_pixel = d.depth_bound = d.uses_bindless = d.has_discard = true;
	return d;
}

PSM_TEST(classification_in_order) {
	Draw d = Base();
	PSM_CHECK(Classify(d) == Class::Eligible);
	d.has_pixel = false;
	PSM_CHECK(Classify(d) == Class::NoPixel);
	d = Base(); d.depth_bound = false;
	PSM_CHECK(Classify(d) == Class::NoDepth);
	d = Base(); d.early_tests = true; d.depth_write = true;
	PSM_CHECK(Classify(d) == Class::GuestEarly);
	d = Base(); d.uses_bindless = false;
	PSM_CHECK(Classify(d) == Class::NoFeedback);
	d = Base(); d.has_discard = false; d.depth_write = true;
	PSM_CHECK(Classify(d) == Class::NoKill);
}

PSM_TEST(a_kill_program_stays_late_when_the_draw_writes_or_covers) {
	Draw d = Base(); d.depth_write = true;
	PSM_CHECK(Classify(d) == Class::KillDepthWrite);
	d = Base(); d.stencil_write = true;
	PSM_CHECK(Classify(d) == Class::KillStencilWrite);
	d = Base(); d.alpha_to_coverage = true;
	PSM_CHECK(Classify(d) == Class::KillCoverage);
	d = Base(); d.writes_depth_export = true; d.depth_write = true;
	PSM_CHECK(Classify(d) == Class::KillDepthExport);
	d = Base(); d.depth_write = false; d.stencil_write = false;
	PSM_CHECK(Classify(d) == Class::Eligible);
}

// NPS5_PSM_FEEDBACK_EARLY=2's per-draw rule: exactly the census's eligible class, and nothing that clears in the draw or counts samples.
PSM_TEST(kill_early_rule) {
	Draw d = Base();
	PSM_CHECK(TakesKillEarly(d));
	d.depth_write = true;
	PSM_CHECK(!TakesKillEarly(d)); // a depth write follows the discard
	d = Base(); d.stencil_write = true;
	PSM_CHECK(!TakesKillEarly(d)); // the prepass form
	d = Base(); d.writes_depth_export = true;
	PSM_CHECK(!TakesKillEarly(d)); // the shadow atlas form
	d = Base(); d.alpha_to_coverage = true;
	PSM_CHECK(!TakesKillEarly(d));
	d = Base(); d.clear_in_draw = true;
	PSM_CHECK(!TakesKillEarly(d));
	d = Base(); d.gpu_occlusion_counter = true;
	PSM_CHECK(!TakesKillEarly(d)); // an occlusion query on the GPU would count discarded fragments
	d = Base(); d.has_discard = false;
	PSM_CHECK(!TakesKillEarly(d)); // =1's form
	d = Base(); d.uses_bindless = false;
	PSM_CHECK(!TakesKillEarly(d)); // no store of ours
	d = Base(); d.early_tests = true;
	PSM_CHECK(!TakesKillEarly(d)); // already early (the variant itself)
	d = Base(); d.depth_bound = false;
	PSM_CHECK(!TakesKillEarly(d));
	d = Base(); d.has_pixel = false;
	PSM_CHECK(!TakesKillEarly(d));
	// Every combination of the three write states: early only with none of them.
	for (int m = 0; m < 8; m++) {
		d = Base();
		d.depth_write = (m & 1) != 0, d.stencil_write = (m & 2) != 0, d.writes_depth_export = (m & 4) != 0;
		PSM_CHECK(TakesKillEarly(d) == (m == 0));
	}
}

PSM_TEST(applied_counters) {
	Applied a;
	a.Note(Took::Early);
	a.Note(Took::Early);
	a.Note(Took::Pending);
	a.Note(Took::Kept);
	PSM_CHECK(a.Take(2.0) == "early 1.0, pending 0.5, turn-off 0.0, kept 0.5");
	PSM_CHECK(a.Take(1.0) == "early 0.0, pending 0.0, turn-off 0.0, kept 0.0");
}

PSM_TEST(counters_report_per_frame_and_reset) {
	Counters c;
	for (int i = 0; i < 6; i++) c.Note(Class::Eligible);
	c.Note(Class::KillDepthWrite);
	c.Note(Class::KillDepthWrite);
	const auto s = c.Take(2.0);
	PSM_CHECK(s == "kill-depth-write 1.0, eligible 3.0");
	PSM_CHECK(c.Take(1.0).empty());
	PSM_CHECK(std::string(Name(Class::Count)) == "?");
}

PSM_TEST_MAIN()
