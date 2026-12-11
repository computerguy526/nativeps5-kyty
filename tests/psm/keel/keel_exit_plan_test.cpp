// SPDX-License-Identifier: GPL-2.0-only
// Who writes the exit-reason file at each KEEL_DIAG mode (keel/front_exit.h). No GPU.
#include "keel/front_exit.h"
#include "psm_test.h"

PSM_TEST(mode_0_is_kytys_writer_only) {
	const auto p = Keel::Front::PlanExit(0);
	PSM_CHECK(!p.keel_says && p.kyty_says_first && !p.kyty_says_if_keel_failed && !p.pass_kyty_line);
}
PSM_TEST(mode_1_keel_writes_kyty_is_the_fallback) {
	const auto p = Keel::Front::PlanExit(1);
	PSM_CHECK(p.keel_says && !p.kyty_says_first && p.kyty_says_if_keel_failed && !p.pass_kyty_line);
}
PSM_TEST(mode_2_kyty_writes_and_keel_compares) {
	const auto p = Keel::Front::PlanExit(2);
	PSM_CHECK(p.keel_says && p.pass_kyty_line && p.kyty_says_first && !p.kyty_says_if_keel_failed);
}
PSM_TEST(an_unknown_mode_is_mode_0) {
	for (int mode : {-1, 3, 99}) {
		const auto p = Keel::Front::PlanExit(mode);
		PSM_CHECK(!p.keel_says && p.kyty_says_first);
	}
}
PSM_TEST(exactly_one_writer_acts_first_in_every_mode) {
	for (int mode = 0; mode <= 2; mode++) {
		const auto p = Keel::Front::PlanExit(mode);
		PSM_CHECK(p.kyty_says_first || p.keel_says); // someone always writes
		PSM_CHECK(!(p.kyty_says_first && p.kyty_says_if_keel_failed)); // never twice from Kyty
	}
}
PSM_TEST_MAIN()
