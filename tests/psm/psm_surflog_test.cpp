// psm_surflog.h: the frames and the memory NPS5_PSM_SURF_LOG logs.
#include "graphics/psm/psm_surflog.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm::SurfLog;

PSM_TEST(off_without_a_time_or_a_range) {
	Window w;
	w.Init("1000-2000", nullptr, 4);
	w.Frame(1, 0.0);
	PSM_CHECK(!w.On() && !w.Active() && !w.Hits(0x1000, 4));
	w.Init(nullptr, "0", 4);
	w.Frame(1, 0.0);
	PSM_CHECK(!w.On() && !w.Hits(0x1000, 4));
	w.Init("2000-1000", "0", 4);
	PSM_CHECK(!w.On());
}

PSM_TEST(n_frames_from_each_time_on) {
	Window w;
	w.Init("1000-2000", "10,20", 3);
	PSM_CHECK(w.On());
	int    active = 0;
	double first  = -1;
	for (uint64_t f = 1; f <= 300; f++) {
		const double now = 100.0 + f * 0.1; // 10 frames a second from 100.1 on
		w.Frame(f, now);
		if (w.Active()) {
			active++;
			if (first < 0) first = now - 100.1;
		}
	}
	PSM_EQ(active, 6);
	PSM_NEAR(first, 10.0, 0.11);
}

PSM_TEST(only_what_overlaps_the_range_while_active) {
	Window w;
	w.Init("408c7e0000-408cd20000", "0", 2);
	w.Frame(1, 5.0);
	PSM_CHECK(w.Hits(0x408c950000ull, 0x470000) && w.Hits(0x408c700000ull, 0x100000));
	PSM_CHECK(!w.Hits(0x408cd20000ull, 0x1000) && !w.Hits(0x408c700000ull, 0xe0000));
	w.Frame(2, 5.1);
	PSM_CHECK(w.Active());
	w.Frame(3, 5.2);
	PSM_CHECK(!w.Active() && !w.Hits(0x408c950000ull, 0x470000));
}

PSM_TEST(frames_are_capped) {
	Window w;
	w.Init("0-10", "0", 1000);
	int n = 0;
	for (uint64_t f = 1; f <= 200; f++) {
		w.Frame(f, f * 0.01);
		n += w.Active() ? 1 : 0;
	}
	PSM_EQ(n, 64);
}

PSM_TEST(at_dump_follows_the_saved_frames) {
	Window w;
	w.Init("1000-2000", "dump", 2);
	PSM_CHECK(w.On());
	w.Frame(1, 0.0);
	PSM_CHECK(!w.Active());
	w.Dumped(); // frame 1 saved
	w.Frame(2, 0.1);
	PSM_CHECK(w.Active() && w.Hits(0x1000, 4));
	w.Dumped(); // a burst: frame 2 saved too
	w.Frame(3, 0.2);
	PSM_CHECK(w.Active());
	w.Frame(4, 0.3);
	PSM_CHECK(w.Active());
	w.Frame(5, 0.4);
	PSM_CHECK(!w.Active());
	Window t; // a time list ignores dumps
	t.Init("1000-2000", "100", 2);
	t.Dumped();
	t.Frame(1, 0.0);
	PSM_CHECK(!t.Active());
}

PSM_TEST_MAIN()
