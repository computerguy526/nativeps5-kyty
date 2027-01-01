// The prepare's thread count (psm_prepare_tune.h): the start per machine, the hill-climb on synthetic throughput curves, what a
// machine remembers. No GPU.
#include "graphics/psm/psm_prepare_tune.h"
#include "psm_test.h"

#include <cmath>
#include <functional>

using namespace Libs::Graphics::Psm::Prepare;

namespace {
// Runs a tuner against throughput(count) items/s for `seconds`, one feed every 0.5 s; returns the final count it ran with.
uint32_t Climb(PrepareTuner& tuner, const std::function<double(uint32_t)>& throughput, double seconds, double wobble = 0.0) {
	double   t = 0, items = 0;
	uint32_t count = tuner.Count();
	uint32_t step  = 0;
	for (; t < seconds; t += 0.5, ++step) {
		const double noise = wobble * std::sin(step * 1.7); // (a steady-looking ripple of the item mix)
		items += throughput(count) * (1.0 + noise) * 0.5;
		count = tuner.Feed(static_cast<uint64_t>(items), t);
	}
	return count;
}
} // namespace

PSM_TEST(start_threads_per_machine) {
	// {cores, Metal at once, start}: 80 % of the cores, or Metal's count when that is more, at most the cores.
	const uint32_t expected[][3] {{14, 14, 14}, {12, 6, 9}, {10, 10, 10}, {8, 4, 6}, {16, 8, 12}, {24, 24, 24}, {4, 4, 4}, {4, 2, 3},
	                              {2, 2, 2},    {1, 1, 2},  {0, 8, 2},   {12, 40, 12}};
	for (const auto& e: expected) {
		PSM_CHECK(StartThreads(e[0], e[1]) == e[2]);
	}
	PSM_CHECK(!ThreadsWord(nullptr) && !ThreadsWord(""));
	PSM_CHECK(ThreadsWord("6") == 6u && ThreadsWord("1") == 2u && ThreadsWord("1000") == 256u);
}

PSM_TEST(slice_word_parses_and_picks_every_nth) {
	PSM_CHECK(!SliceWord(nullptr).Active() && !SliceWord("").Active() && !SliceWord("0/1").Active() && !SliceWord("2/2").Active());
	PSM_CHECK(!SliceWord("x/4").Active() && !SliceWord("1/").Active() && !SliceWord("1/65").Active() && !SliceWord("1/4x").Active());
	const auto s = SliceWord("1/4");
	PSM_CHECK(s.Active() && s.index == 1 && s.count == 4);
	uint32_t mine[4] = {0, 0, 0, 0};
	for (uint32_t i = 0; i < 4; ++i) {
		const Slice part {i, 4};
		for (uint64_t n = 0; n < 1000; ++n) {
			mine[i] += part.Mine(n) ? 1u : 0u;
		}
	}
	PSM_CHECK(mine[0] == 250 && mine[1] == 250 && mine[2] == 250 && mine[3] == 250); // each item in exactly one slice
	PSM_CHECK(Slice {}.Mine(7)); // no slice: everything
}

PSM_TEST(climb_finds_a_peak_at_6) {
	const auto curve = [](uint32_t n) { return 100.0 - 6.0 * std::abs(static_cast<double>(n) - 6.0); }; // best at 6
	PrepareTuner tuner(9, 2, 12);
	const auto   last = Climb(tuner, curve, 200);
	PSM_CHECK(tuner.Best() >= 5 && tuner.Best() <= 7);
	PSM_CHECK(last >= 5 && last <= 9);
}

PSM_TEST(climb_finds_a_peak_at_the_top) {
	const auto curve = [](uint32_t n) { return 20.0 * n; }; // more is better up to the cores
	PrepareTuner tuner(11, 2, 14);
	Climb(tuner, curve, 200);
	PSM_CHECK(tuner.Best() == 14);
	PrepareTuner on_top(14, 2, 14); // starting there: stays
	Climb(on_top, curve, 100);
	PSM_CHECK(on_top.Best() == 14);
}

PSM_TEST(climb_on_a_flat_curve_stays) {
	PrepareTuner tuner(9, 2, 12);
	Climb(tuner, [](uint32_t) { return 80.0; }, 200);
	PSM_CHECK(tuner.Best() == 9);
	PrepareTuner noisy(9, 2, 12); // a ripple under the 5 % bar moves nothing
	Climb(noisy, [](uint32_t) { return 80.0; }, 200, 0.02);
	PSM_CHECK(noisy.Best() == 9);
}

PSM_TEST(climb_survives_drift_and_stays_in_bounds) {
	// The items get cheaper while it runs (rate climbs by itself): not taken for a better count on a flat curve.
	double       drift = 1.0;
	PrepareTuner tuner(6, 2, 8);
	double       t = 0, items = 0;
	uint32_t     count = tuner.Count();
	for (; t < 240; t += 0.5, drift *= 1.004) {
		items += 80.0 * drift * 0.5;
		count = tuner.Feed(static_cast<uint64_t>(items), t);
		PSM_CHECK(count >= 2 && count <= 8);
	}
	PSM_CHECK(tuner.Best() >= 5 && tuner.Best() <= 7);
}

PSM_TEST(climb_waits_for_items_or_time) {
	PrepareTuner tuner(8, 2, 12);
	PSM_CHECK(tuner.Feed(0, 0.0) == 8);
	PSM_CHECK(tuner.Feed(10, 2.0) == 8);     // too early
	PSM_CHECK(tuner.Feed(60, 3.1) == 9);     // 3 s and 50 items: the base window is done, the first trial is next
	PSM_CHECK(tuner.Feed(70, 8.0) == 9);     // 4.9 s, 10 items: not yet
	PSM_CHECK(tuner.Feed(71, 9.2) == 8);     // 6 s with one item: the trial window ends, back to the base
}

PSM_TEST(machine_memory) {
	const auto key = MachineKey("Mac 16,7", 14, 14, 27);
	PSM_CHECK(key == "Mac_16,7|14|14|27");
	PSM_CHECK(!ParseLearned("", key));
	auto text = StoreLearned("", key, 12);
	PSM_CHECK(ParseLearned(text, key) == 12u);
	text = StoreLearned(text, MachineKey("Mac 15,3", 12, 6, 26), 9);
	text = StoreLearned(text, key, 13); // replaced, the other one stays
	PSM_CHECK(ParseLearned(text, key) == 13u && ParseLearned(text, MachineKey("Mac 15,3", 12, 6, 26)) == 9u);
	PSM_CHECK(!ParseLearned(text, MachineKey("Mac 16,7", 14, 14, 28))); // another macOS: asks again
	// Corrupt: nothing usable, never a crash, and the file is rewritten whole.
	PSM_CHECK(!ParseLearned("garbage\n\n==\n=5\nkey=abc\n" + key + "=x1\n", key));
	PSM_CHECK(!ParseLearned(key + "=0\n", key) && !ParseLearned(key + "=100000\n", key) && !ParseLearned(key + "=\n", key));
	const auto fixed = StoreLearned("garbage\n=\n" + key + "=zz\n", key, 7);
	PSM_CHECK(fixed == key + "=7\n");
}

PSM_TEST(machine_memory_file) {
	const auto dir  = std::filesystem::temp_directory_path() / "psm_prepare_tune_test";
	std::filesystem::remove_all(dir);
	std::filesystem::create_directories(dir);
	const auto file = dir / "psm.prepare_threads";
	const auto key  = MachineKey("Mac 16,7", 14, 14, 27);
	PSM_CHECK(!LoadLearned(file, key)); // missing
	SaveLearned(file, key, 11);
	PSM_CHECK(LoadLearned(file, key) == 11u);
	SaveLearned(file, key, 14);
	PSM_CHECK(LoadLearned(file, key) == 14u);
	std::ofstream(file, std::ios::trunc) << "\x01\x02 not a table \xff";
	PSM_CHECK(!LoadLearned(file, key));
	SaveLearned(file, key, 12); // over the corrupt file
	PSM_CHECK(LoadLearned(file, key) == 12u);
	SaveLearned(dir / "no_such_dir" / "x", key, 3); // cannot write: silent
	std::filesystem::remove_all(dir);
}

PSM_TEST_MAIN()
