// Which frames are saved as pictures (psm_dump_times.h), CPU only.

#include "graphics/psm/psm_dump_times.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm;

namespace {

// The frames saved of `frames` frames, 20 ms apart, on a clock that starts anywhere.
std::vector<uint64_t> Saved(const char* at, int burst, int every, uint64_t frames) {
	DumpTimes             times;
	std::vector<uint64_t> saved;
	times.Init(at, burst, every);
	for (uint64_t k = 1; k <= frames; k++) {
		if (times.Due(k, 1234.5 + static_cast<double>(k) * 0.020)) saved.push_back(k);
	}
	return saved;
}

} // namespace

PSM_TEST(every_nth_frame_without_a_list) {
	for (const char* at: {static_cast<const char*>(nullptr), "", "x", "-1"}) {
		const auto saved = Saved(at, 20, 700, 2100);
		PSM_CHECK((saved == std::vector<uint64_t> {700, 1400, 2100}));
	}
	PSM_EQ(Saved(nullptr, 20, 0, 5).size(), 5u); // 0: each one
}

PSM_TEST(frames_one_after_the_other_at_each_time) {
	const auto saved = Saved("2.01,1.01", 3, 1, 200); // frame 1 is second 0; not in order
	PSM_CHECK((saved == std::vector<uint64_t> {52, 53, 54, 102, 103, 104}));
}

PSM_TEST(a_time_within_the_frames_of_the_one_before_comes_after_them) {
	const auto saved = Saved("1.01,1.03", 3, 1, 200);
	PSM_CHECK((saved == std::vector<uint64_t> {52, 53, 54, 55, 56, 57}));
}

PSM_TEST(a_list_ends_at_what_is_no_number) {
	const auto saved = Saved("1.01,abc,2.01", 1, 1, 200);
	PSM_CHECK((saved == std::vector<uint64_t> {52}));
}

PSM_TEST(nothing_before_the_first_and_after_the_last_time) {
	PSM_CHECK(Saved("100", 20, 1, 200).empty());
	const auto saved = Saved("0", 2, 1, 200);
	PSM_CHECK((saved == std::vector<uint64_t> {1, 2}));
}

PSM_TEST(a_trigger_saves_the_next_frames_besides_the_rule) {
	DumpTimes             times;
	std::vector<uint64_t> saved;
	times.Init(nullptr, 20, 100);
	for (uint64_t k = 1; k <= 300; k++) {
		if (k == 150) times.Arm(3);
		if (k == 151) times.Arm(1); // a second trigger inside the first one's frames adds none
		if (times.Due(k, static_cast<double>(k) * 0.020)) saved.push_back(k);
	}
	PSM_CHECK((saved == std::vector<uint64_t> {100, 150, 151, 152, 200, 300}));
	DumpTimes listed;
	listed.Init("100", 2, 1);
	listed.Arm(0); // at least one
	PSM_CHECK(listed.Due(1, 0.0));
	PSM_CHECK(!listed.Due(2, 0.02));
}

PSM_TEST_MAIN()
