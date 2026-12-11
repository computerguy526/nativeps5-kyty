// psm_writelog.h: the range of NPS5_PSM_WRITE_LOG and what is in it.
#include "graphics/psm/psm_writelog.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm::WriteLog;

PSM_TEST(a_range_is_two_addresses) {
	const auto r = Parse("3000000000-3002000000");
	PSM_CHECK(r.On() && r.lo == 0x3000000000ull && r.hi == 0x3002000000ull);
	PSM_CHECK(Parse("0x10-0x20").lo == 0x10 && Parse("0x10-0x20").hi == 0x20);
	for (const char* bad: {"", "30", "30-", "-30", "30-20", "30-30", "30-40x", "x-40", "30 40"}) PSM_CHECK(!Parse(bad).On());
	PSM_CHECK(!Parse(nullptr).On());
}

PSM_TEST(what_overlaps_it_is_in_it) {
	const Range r {0x1000, 0x2000};
	PSM_CHECK(r.Hits(0x1000, 1) && r.Hits(0x1fff, 1) && r.Hits(0xfff, 2) && r.Hits(0, 0x10000) && r.Hits(0, UINT64_MAX));
	PSM_CHECK(!r.Hits(0xfff, 1) && !r.Hits(0x2000, 16) && !r.Hits(0x1800, 0) && !r.Hits(0, 0x1000));
	PSM_CHECK(!r.Hits(UINT64_MAX - 1, UINT64_MAX)); // (the end runs over: it starts behind the range)
	PSM_CHECK(!Range {}.Hits(0, UINT64_MAX));
}

PSM_TEST_MAIN()
