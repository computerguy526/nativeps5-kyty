// psm_laps.h: the per-lap CPU profile of the dispatch path.
#include "graphics/psm/psm_laps.h"
#include "psm_test.h"

using Libs::Graphics::Psm::Laps;

PSM_TEST(laps_split_time_between_marks_and_average_per_operation) {
	Laps<3>                  l;
	static const char* const names[3] = {"a", "b", "c"};
	for (int i = 0; i < 2; i++) {
		l.Begin(1000);
		l.Mark(0, 1100); // a 100
		l.Mark(2, 1400); // c 300 (b skipped: an early return)
		l.End(1, 1450);  // b 50
	}
	PSM_CHECK(l.ns[0] == 200 && l.ns[1] == 100 && l.ns[2] == 600 && l.count == 2);
	PSM_CHECK(l.Line(names) == " a 100 b 50 c 300 | all 450");
	PSM_CHECK(l.count == 0 && l.ns[2] == 0);
}

PSM_TEST(marks_outside_an_operation_count_nothing) {
	Laps<2> l;
	l.Mark(0, 500); // negative control: never begun
	PSM_CHECK(l.ns[0] == 0);
	l.Begin(10);
	l.End(0, 20);
	l.Mark(1, 90); // after End
	PSM_CHECK(l.ns[0] == 10 && l.ns[1] == 0);
	l.Mark(7, 100); // out of range: ignored
	PSM_CHECK(l.ns[0] == 10);
}

PSM_TEST_MAIN()
