// psm_pacing.h with a made-up clock: the words, and what "not sooner than an interval after the last
// one" does to frames that are early, late and in between on a 60 and a 120 Hz screen.
#include "graphics/psm/psm_pacing.h"
#include "psm_test.h"

#include <cmath>
#include <vector>

using namespace Libs::Graphics::Psm::Pacing;

namespace {

// The screen: a frame ready at `ready` is shown at the first refresh that is no sooner than its
// ready time and (min > 0) than `min` after the last one was shown. A game with three drawables:
// it may be that many frames ahead of the screen.
struct Screen {
	double hz, min;
	std::vector<double> shown;
	double Show(double ready) {
		double at = ready;
		if (min > 0.0 && !shown.empty()) {
			at = std::max(at, shown.back() + min);
		}
		double tick = std::ceil(at * hz - 1e-6) / hz;
		if (!shown.empty() && tick <= shown.back()) {
			tick = shown.back() + 1.0 / hz; // one frame a refresh
		}
		shown.push_back(tick);
		return tick;
	}
};

double Spread(const std::vector<double>& t) {
	ShownStats s;
	for (const double x: t) {
		s.Add(x + 1.0, 0.0);
	}
	char line[256];
	s.Take(line, sizeof(line));
	return s.spread_ms;
}

// Ready times of a game throttled to `interval` whose work swings by +-swing (a fixed pattern).
std::vector<double> Ready(double interval, double swing, int n) {
	std::vector<double> t;
	const double wave[8] = {0.0, 0.9, -0.7, 0.4, -1.0, 1.0, -0.3, 0.6};
	for (int i = 0; i < n; i++) {
		t.push_back((i + 1) * interval + swing * wave[i % 8]);
	}
	return t;
}

} // namespace

PSM_TEST(words_in_the_front_ends_order) {
	PSM_CHECK(IntervalOf({}) == 0.0);
	PSM_NEAR(IntervalOf({.pacer = 30}), 1.0 / 30.0, 1e-9);
	PSM_NEAR(IntervalOf({.pacer = 60}), 1.0 / 60.0, 1e-9);
	PSM_CHECK(IntervalOf({.pacer = 1}) == 0.0); // auto is chosen in the front end
	PSM_NEAR(IntervalOf({.limit_milli = 37500, .pacer = 30}), 1000.0 / 37500.0, 1e-9);
	PSM_NEAR(IntervalOf({.limit_milli = -1, .auto_milli = 40000}), 0.025, 1e-9);
	PSM_CHECK(IntervalOf({.limit_milli = -1, .pacer = 30}) == 0.0); // auto, no cap: it wins
	PSM_NEAR(IntervalOf({.limit = 20}), 0.05, 1e-9);
}

PSM_TEST(minimum_is_a_bit_less_than_the_interval) {
	PSM_CHECK(MinimumDuration(0.0, 60.0) == 0.0);
	for (const double hz: {0.0, 60.0, 75.0, 120.0}) {
		for (const double fps: {30.0, 60.0}) {
			const double m = MinimumDuration(1.0 / fps, hz);
			PSM_CHECK(m < 1.0 / fps && m > 0.75 / fps);
		}
	}
	// 30 on 60 Hz is two refreshes, never one and never three.
	const double m = MinimumDuration(1.0 / 30.0, 60.0);
	PSM_CHECK(m > 1.0 / 60.0 + 0.001 && m < 2.0 / 60.0 - 0.001);
}

PSM_TEST(a_steady_interval_out_of_an_uneven_game) {
	for (const double hz: {60.0, 120.0}) {
		const auto ready = Ready(1.0 / 30.0, 0.006, 400);
		Screen paced {hz, MinimumDuration(1.0 / 30.0, hz), {}}, plain {hz, 0.0, {}};
		for (const double t: ready) {
			paced.Show(t);
			plain.Show(t);
		}
		PSM_CHECK(Spread(paced.shown) <= Spread(plain.shown));
		if (hz == 120.0) { // at 60 Hz the refresh itself evens a 6 ms swing out
			PSM_CHECK(Spread(plain.shown) > 3.0);
		}
		// No frame is shown sooner than an interval after the last (within the margin).
		for (size_t i = 1; i < paced.shown.size(); i++) {
			PSM_CHECK(paced.shown[i] - paced.shown[i - 1] > 1.0 / 30.0 - 0.0041);
		}
	}
}

PSM_TEST(a_late_frame_is_never_held) {
	// 24 fps work under a 30 fps interval: each frame is late, so each is shown as without pacing.
	for (const double hz: {60.0, 120.0}) {
		Screen paced {hz, MinimumDuration(1.0 / 30.0, hz), {}}, plain {hz, 0.0, {}};
		for (int i = 1; i <= 300; i++) {
			const double t = i / 24.0;
			PSM_NEAR(paced.Show(t), plain.Show(t), 1e-9);
		}
	}
}

PSM_TEST(one_hitch_does_not_slow_the_frames_after_it) {
	// 60 fps, one frame 80 ms late: the rest comes back to 60 at once (no 25-40 fps lock).
	const double hz = 60.0, min = MinimumDuration(1.0 / 60.0, hz);
	Screen       screen {hz, min, {}};
	double       t = 0.0;
	for (int i = 0; i < 300; i++) {
		t += 1.0 / 60.0;
		if (i == 100) {
			t += 0.080;
		}
		// The game runs on when its drawable is free: at most 3 frames ahead of the screen.
		const size_t n = screen.shown.size();
		if (n >= 3) {
			t = std::max(t, screen.shown[n - 3]);
		}
		const double shown = screen.Show(t);
		PSM_CHECK(shown - t <= 3.0 / 60.0 + 1e-6);
	}
	const auto&  s     = screen.shown;
	const double after = s[299] - s[110];
	PSM_NEAR(after, 189.0 / 60.0, 0.04);
}

PSM_TEST(a_frame_waits_one_interval_at_most) {
	// Two frames ready at once: the second waits one interval, not more.
	Screen       screen {120.0, MinimumDuration(1.0 / 30.0, 120.0), {}};
	const double a = screen.Show(1.0), b = screen.Show(1.0005);
	PSM_CHECK(b - a <= 1.0 / 30.0 + 1e-6 && b - a >= 1.0 / 30.0 - 0.0084);
}

// Frames that are done at `ready`, on a screen of `hz` (0: one that shows a frame at any time), with the frames' own
// rhythm or without. What is known when a frame is presented: frames done two before it, shown three before it.
static std::vector<double> OwnRhythm(const std::vector<double>& ready, double hz, bool on) {
	Rhythm              rhythm;
	std::vector<double> shown;
	for (size_t i = 0; i < ready.size(); i++) {
		if (i >= 2) {
			rhythm.Done(ready[i - 2]);
		}
		if (i >= 3) {
			rhythm.Shown(ready[i - 3], shown[i - 3]);
		}
		Screen screen {hz > 0.0 ? hz : 1e6, on ? rhythm.Duration(hz > 0.0 ? hz : 120.0, hz <= 0.0) : 0.0, {}};
		if (!shown.empty()) {
			screen.shown.push_back(shown.back());
		}
		shown.push_back(screen.Show(ready[i]));
	}
	return shown;
}
static double Step(const std::vector<double>& t) {
	double sum = 0.0;
	for (size_t i = 2; i < t.size(); i++) {
		sum += std::fabs((t[i] - t[i - 1]) - (t[i - 1] - t[i - 2]));
	}
	return 1000.0 * sum / static_cast<double>(t.size() - 2);
}
static std::vector<double> Every(const std::vector<double>& gaps, int n) {
	std::vector<double> t;
	double              at = 1.0;
	for (int i = 0; i < n; i++) {
		t.push_back(at += gaps[static_cast<size_t>(i) % gaps.size()] / 1000.0);
	}
	return t;
}

PSM_TEST(own_rhythm_evens_frames_that_take_turns) {
	const auto ready = Every({33.6, 38.8}, 300);
	const auto plain = OwnRhythm(ready, 0.0, false), paced = OwnRhythm(ready, 0.0, true);
	PSM_CHECK(Step(plain) > 5.0 && Step(paced) < 2.0);
	for (size_t i = 0; i < ready.size(); i++) {
		PSM_CHECK(paced[i] - ready[i] < 0.004);
	}
	PSM_NEAR(paced.back(), ready.back(), 0.004); // and none was lost
}

PSM_TEST(own_rhythm_on_screens_with_a_refresh) {
	for (const double hz: {60.0, 120.0}) {
		for (const auto& gaps: {std::vector<double> {25.7, 24.8, 30.3, 16.7, 34.8, 25.8, 34.3, 18.7}, std::vector<double> {33.6, 38.8},
		                        std::vector<double> {16.0, 17.5}, std::vector<double> {36.2}, std::vector<double> {70.7, 0.5}}) {
			const auto   ready = Every(gaps, 400);
			const auto   plain = OwnRhythm(ready, hz, false), paced = OwnRhythm(ready, hz, true);
			double       worst = 0.0;
			for (size_t i = 0; i < ready.size(); i++) {
				worst = std::max(worst, paced[i] - ready[i]);
			}
			// Never slower than without, never far behind, and not less even.
			PSM_NEAR(paced.back(), plain.back(), gaps.back() < 1.0 ? 0.045 : 2.5 / hz); // (the second of a pair waits)
			PSM_CHECK(worst < 0.050);
			PSM_CHECK(Step(paced) <= Step(plain) + 0.5);
		}
	}
	const auto ready = Every({25.7, 24.8, 30.3, 16.7, 34.8, 25.8, 34.3, 18.7}, 400);
	PSM_CHECK(Step(OwnRhythm(ready, 120.0, true)) < 0.7 * Step(OwnRhythm(ready, 120.0, false)));
}

PSM_TEST(own_rhythm_lets_a_game_speed_up) {
	for (const double hz: {0.0, 60.0, 120.0}) {
		auto ready = Every({40.0}, 60);
		for (int i = 0; i < 60; i++) {
			ready.push_back(ready.back() + 0.025);
		}
		const auto paced = OwnRhythm(ready, hz, true);
		for (size_t i = 80; i < ready.size(); i++) {
			PSM_CHECK(paced[i] - ready[i] < 0.035); // caught up
		}
	}
}

PSM_TEST(own_rhythm_waits_for_enough_frames) {
	Rhythm r;
	PSM_CHECK(r.Duration(60.0, true) == 0.0);
	for (int i = 0; i < 8; i++) {
		r.Done(1.0 + 0.03 * i);
		PSM_CHECK(r.Duration(60.0, true) == 0.0);
	}
	r.Done(1.0 + 0.03 * 8);
	PSM_NEAR(r.Duration(60.0, true), 0.03 * 0.98, 1e-9);
	PSM_NEAR(r.Duration(60.0, false), MinimumDuration(1.0 / 60.0, 60.0), 1e-9);
	r.Shown(2.0, 2.05); // far behind
	PSM_CHECK(r.Duration(60.0, true) == 0.0);
	r.Shown(2.0, 2.004);
	PSM_CHECK(r.Duration(60.0, true) > 0.0);
	for (int i = 0; i < 9; i++) {
		r.Done(3.0 + 0.5 * i); // a loading screen
	}
	PSM_CHECK(r.Duration(60.0, true) == 0.0);
}

PSM_TEST(statistics) {
	ShownStats s;
	for (int i = 0; i < 101; i++) {
		s.Add(10.0 + i / 30.0, 1.0 / 30.0);
	}
	s.Add(0.0, 1.0 / 30.0);                     // never shown
	s.Add(10.0 + 100 / 30.0 + 0.1, 1.0 / 30.0); // late
	s.Add(99.0, 1.0 / 30.0);                    // after a pause: no gap
	PSM_CHECK(s.Due(101) && !s.Due(102));
	PSM_CHECK(s.late == 1 && s.dropped == 1);
	char line[256];
	PSM_CHECK(s.Take(line, sizeof(line)) > 0);
	PSM_CHECK(std::strstr(line, "shown 101: p50 33.3") != nullptr);
	PSM_CHECK(!s.Due(1));
}

PSM_TEST_MAIN()
