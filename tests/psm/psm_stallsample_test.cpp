// psm_stallsample.h: the counting and the line.
#include "graphics/psm/psm_stallsample.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm::StallSample;

PSM_TEST(overdue_is_half_the_threshold) {
	PSM_CHECK(!Overdue(1'000'000'000, 0, 100));          // no frame yet
	PSM_CHECK(!Overdue(1'000'000'000, 960'000'000, 100)); // 40 ms
	PSM_CHECK(Overdue(1'000'000'000, 950'000'000, 100));  // 50 ms
	PSM_CHECK(!Overdue(1'000'000'000, 900'000'000, 0));   // off
	PSM_CHECK(!Overdue(100, 200, 100));                   // clock went back
}

PSM_TEST(counts_the_top_and_clears) {
	Counts c;
	PSM_CHECK(c.Take().empty());
	for (int i = 0; i < 5; i++) c.Add({"psm draws", "libsystem`memmove+84", "win 0x1000+64MB"});
	for (int i = 0; i < 2; i++) c.Add({"tbb", "kyty`Walk+4", ""});
	c.Add({"cp", "kyty`Parse+8", "guest 0x2000 (no window)"});
	PSM_CHECK(c.Total() == 8);
	const std::string line = c.Take(2);
	PSM_CHECK(line.find("8 samples:") == 0);
	PSM_CHECK(line.find("5x psm draws at libsystem`memmove+84 on win 0x1000+64MB") != std::string::npos);
	PSM_CHECK(line.find("2x tbb at kyty`Walk+4") != std::string::npos);
	PSM_CHECK(line.find("tbb at kyty`Walk+4 on") == std::string::npos); // no memory: no "on"
	PSM_CHECK(line.find("Parse") == std::string::npos);                 // only the top 2
	PSM_CHECK(c.Total() == 0 && c.Take().empty());
}
PSM_TEST(stack_text_folds_repeats_and_caps) {
	PSM_CHECK(JoinStack({}) .empty());
	PSM_CHECK(JoinStack({"a", "b", "b", "c"}) == "a < b < c");
	PSM_CHECK(JoinStack({"a", "b", "c", "d"}, 2) == "a < b");
}

PSM_TEST(waiting_threads_sampled_are_the_frames_own) {
	PSM_CHECK(StackThread("psm draws", false) && StackThread("kyty:Thread_Gpu", false) && StackThread("", true));
	PSM_CHECK(!StackThread("tbb_thead", false) && !StackThread("", false));
}
PSM_TEST_MAIN()
