// SPDX-License-Identifier: GPL-2.0-only
// KEEL_GMEM word parsing (keel/front_gmem.h). No GPU.
#include "keel/front_gmem.h"
#include "psm_test.h"

using Keel::Front::GmemMode;

PSM_TEST(modes_0_1_2) {
	PSM_EQ(GmemMode("0"), 0); PSM_EQ(GmemMode("1"), 1); PSM_EQ(GmemMode("2"), 2);
}
PSM_TEST(anything_else_is_off) {
	for (const char* v : {static_cast<const char*>(nullptr), "", "3", "12", "on", "-1", " 1", "1 ", "true"}) PSM_EQ(GmemMode(v), 0);
}
PSM_TEST_MAIN()
