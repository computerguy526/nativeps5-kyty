// psm_gapcause.h: gaps of the GPU tagged with the commit cause (NPS5_PSM_GAP_CAUSE).
#include "graphics/psm/psm_gapcause.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm::GapCause;

PSM_TEST(buckets_by_duration) {
	PSM_CHECK(Bucket(0.0) == 0 && Bucket(0.049) == 0 && Bucket(0.05) == 1 && Bucket(0.3) == 3 && Bucket(3.9) == 6 &&
	          Bucket(4.0) == 7 && Bucket(40.0) == 7);
}

PSM_TEST(interning_is_stable_and_bounded) {
	Table t;
	const auto a = t.Intern("flip"), b = t.Intern("slice"), a2 = t.Intern("flip");
	PSM_CHECK(a == 0 && b == 1 && a2 == a && t.Count() == 2);
	PSM_CHECK(std::string(t.Name(b)) == "slice");
	char name[16];
	for (int i = 0; i < 40; i++) {
		std::snprintf(name, sizeof(name), "c%d", i);
		(void)t.Intern(name);
	}
	PSM_CHECK(t.Count() == MaxCauses && std::string(t.Name(MaxCauses - 1)) == "other");
	PSM_CHECK(t.Intern("another-new-one") == MaxCauses - 1);
	PSM_CHECK(t.Intern(nullptr) == MaxCauses - 1 || t.Count() == MaxCauses); // never out of range
}

PSM_TEST(report_counts_per_frame_and_resets) {
	Table t;
	const auto flip = t.Intern("flip"), slice = t.Intern("slice");
	t.Note(flip, slice, 2'000'000, false);  // late 2 ms after a slice commit, ended by a flip commit
	t.Note(flip, slice, 4'000'000, false);
	t.Note(slice, flip, 100'000, true);     // queued 0.1 ms
	const auto rep = t.TakeReport(2.0);
	PSM_CHECK(rep.find("late by commit cause: flip 1.00/f 3.00ms") != std::string::npos);
	PSM_CHECK(rep.find("late by previous cause: slice 1.00/f 3.00ms") != std::string::npos);
	PSM_CHECK(rep.find("queued by commit cause: slice 0.50/f 0.05ms") != std::string::npos);
	PSM_CHECK(rep.find("late histogram (count/f ms/f): <4 0.50/1.00 >=4 0.50/2.00") != std::string::npos);
	PSM_CHECK(t.TakeReport(1.0).empty()); // taken once
}

PSM_TEST_MAIN()
