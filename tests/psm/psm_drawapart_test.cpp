// psm_drawapart: parsing and selection of NPS5_PSM_DRAW_APART, and the one-draw-per-encoder tracker. Synthetic values.
#include "graphics/psm/psm_drawapart.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm;

PSM_TEST(off) {
	const auto d = DrawApart::Parse(nullptr, nullptr);
	PSM_CHECK(!d.On());
	PSM_CHECK(!d.Wants(2710, 55));
	PSM_CHECK(!DrawApart::Parse("", "55").On());
	PSM_CHECK(!DrawApart::Parse("x", nullptr).On());
}

PSM_TEST(ranges_and_format) {
	const auto d = DrawApart::Parse("2700-2760, 3600-3640,4000", "55");
	PSM_CHECK(d.On());
	PSM_CHECK(d.frames.size() == 3);
	PSM_CHECK(d.Wants(2700, 55));
	PSM_CHECK(d.Wants(2760, 55));
	PSM_CHECK(!d.Wants(2761, 55));
	PSM_CHECK(d.Wants(3612, 55));
	PSM_CHECK(d.Wants(4000, 55));
	PSM_CHECK(!d.Wants(4001, 55));
	PSM_CHECK(!d.Wants(2710, 92)); // another format
	const auto any = DrawApart::Parse("10-20", nullptr);
	PSM_CHECK(any.Wants(15, 92) && any.Wants(15, 0));
	PSM_CHECK(DrawApart::Parse("20-10", nullptr).frames.empty()); // reversed: ignored
	PSM_CHECK(DrawApart::Parse("1-2", "-3").format == 0);
}

PSM_TEST(track) {
	DrawApartTrack t;
	PSM_CHECK(!t.Before(7)); // nothing drawn yet
	t.After(7);
	PSM_CHECK(t.Before(7));  // a second draw in encoder 7: split
	PSM_CHECK(!t.Before(8)); // a new encoder
	t.After(8);
	PSM_CHECK(t.Before(8));
	PSM_CHECK(!t.Before(9));
}

PSM_TEST_MAIN()
