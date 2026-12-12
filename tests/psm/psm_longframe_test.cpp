// psm_longframe.h: which counters a long frame is charged to.
#include "graphics/psm/psm_longframe.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm::LongFrame;

PSM_TEST(off_says_nothing) {
	Tracker t(0);
	PSM_CHECK(!t.On());
	PSM_CHECK(t.Observe(1, 1, {{"a", 5}}).empty());
	PSM_CHECK(t.Observe(900'000'000, 2, {{"a", 800'000'000}}).empty());
}

PSM_TEST(short_frames_are_quiet) {
	Tracker t(100);
	PSM_CHECK(t.Observe(1'000'000'000, 1, {{"a", 0}}).empty()); // the first sets the baseline
	PSM_CHECK(t.Observe(1'033'000'000, 2, {{"a", 30'000'000}}).empty());
	PSM_CHECK(t.Observe(1'180'000'000, 3, {{"a", 31'000'000}}).empty() == false); // 147 ms
}

PSM_TEST(long_frame_names_the_growing_counters_biggest_first) {
	Tracker t(100);
	(void)t.Observe(1'000'000'000, 1, {{"window make", 10}, {"cpuread", 20}, {"gpu", 30}, {"idle", 40}});
	const std::string line = t.Observe(1'340'000'000, 2,
	                                   {{"window make", 10 + 160'000'000}, {"cpuread", 20 + 3'000'000},
	                                    {"gpu", 30 + 200'000}, {"idle", 40 + 90'000'000}});
	PSM_CHECK(line.find("long frame 2: 340.0 ms") != std::string::npos);
	const auto w = line.find("window make 160.0 ms"), i = line.find("idle 90.0 ms"), c = line.find("cpuread 3.0 ms");
	PSM_CHECK(w != std::string::npos && i != std::string::npos && c != std::string::npos);
	PSM_CHECK(w < i && i < c);
	PSM_CHECK(line.find("gpu") == std::string::npos); // 0.2 ms: left out
	// The next quiet frame says nothing, and the baseline moved on.
	PSM_CHECK(t.Observe(1'373'000'000, 3, {{"window make", 160'000'010}, {"cpuread", 3'000'020},
	                                    {"gpu", 230'030}, {"idle", 90'000'040}}).empty());
}

PSM_TEST(nothing_grew_is_said) {
	Tracker t(50);
	(void)t.Observe(10, 1, {{"a", 0}});
	const std::string line = t.Observe(200'000'010, 2, {{"a", 100}});
	PSM_CHECK(line.find("no counter grew") != std::string::npos);
}

PSM_TEST(a_new_counter_counts_whole) {
	Tracker t(50);
	(void)t.Observe(10, 1, {{"a", 0}});
	const std::string line = t.Observe(200'000'010, 2, {{"a", 0}, {"thread 7", 40'000'000}}, "faults 12");
	PSM_CHECK(line.find("thread 7 40.0 ms") != std::string::npos);
	PSM_CHECK(line.find("| faults 12") != std::string::npos);
}

PSM_TEST(a_vanished_counter_is_harmless) {
	Tracker t(50);
	(void)t.Observe(10, 1, {{"a", 5}, {"gone", 9}});
	const std::string line = t.Observe(200'000'010, 2, {{"a", 5'000'005}});
	PSM_CHECK(line.find("a 5.0 ms") != std::string::npos);
}

PSM_TEST(at_most_ten) {
	Tracker t(10);
	std::vector<Counter> c;
	for (int i = 0; i < 12; i++) c.push_back({"x" + std::to_string(i), 0});
	(void)t.Observe(1, 1, c);
	for (auto& k: c) k.total_ns = 5'000'000;
	const std::string line = t.Observe(100'000'001, 2, c);
	size_t n = 0;
	for (size_t p = line.find("5.0 ms"); p != std::string::npos; p = line.find("5.0 ms", p + 1)) n++;
	PSM_CHECK(n == 10);
}

PSM_TEST_MAIN()
