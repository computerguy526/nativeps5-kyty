// Standalone: clang++ -std=c++17 -fsanitize=address,undefined -I src/graphics/presentation tests/PacerTests.cpp && ./a.out
#include "pacer.h"
#include <cstdio>
#include <random>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)
#define NEARV(a, b, e) CHECK(std::fabs((a) - (b)) < (e))

using namespace Pacer;

// Simulated title: frame cost = base + noise; the pacer holds flips to due times. Returns
// presented intervals (s). Drives Controller exactly as videoOut does (cost, flip class, tick).
struct Sim {
	Controller c;
	double t = 0, due = 0, last_ready = 0, last_present = 0;
	std::vector<double> iv;
	std::mt19937 rng {7};
	explicit Sim(Mode m, double hz = 120.0, double floor = kDefaultFloorFps): c(m, floor) { c.SetRefresh(hz, 0); }
	double Cost(double base, double sd) { std::normal_distribution<double> n(base, sd); return std::max(0.002, n(rng)); }
	// secs of simulated time at the given cost
	void Run(double secs, double base, double sd) {
		const double end = t + secs;
		while (t < end) {
			const double cost = Cost(base, sd);
			// frame starts at max(last ready, last present) (as the cost measure assumes)
			const double ready = std::max(last_ready, last_present) + cost;
			c.OnCost(ready, cost);
			const double T = c.T();
			double now = ready;
			FlipClass k;
			if (T != 0 && due != 0) { now = std::max(ready, due); k = Classify(now, due, ready, T); }
			due = T != 0 ? NextDue(now, due, T) : 0;
			c.OnFlip(now, k.missed, k.hitch);
			if (last_present > 0) iv.push_back(now - last_present);
			last_ready = ready; last_present = now; t = now;
			c.Tick(t);
		}
	}
	void Mark() { iv.clear(); }
};

static void Stat(const std::vector<double>& v, double& mean, double& sd) {
	mean = 0; sd = 0; if (v.empty()) return;
	for (double x : v) mean += x; mean /= v.size();
	for (double x : v) sd += (x - mean) * (x - mean); sd = std::sqrt(sd / v.size());
}

int main() {
	// ---- switch parsing
	CHECK(ParseSwitchValue(nullptr) == 0); CHECK(ParseSwitchValue("") == 0);
	CHECK(ParseSwitchValue("0") == 0); CHECK(ParseSwitchValue("off") == 0);
	CHECK(ParseSwitchValue("false") == 0); CHECK(ParseSwitchValue("junk") == 0);
	CHECK(ParseSwitchValue("1") == 1); CHECK(ParseSwitchValue("auto") == 1);
	CHECK(ParseSwitchValue("30") == 30); CHECK(ParseSwitchValue("60") == 60);
	CHECK(ParseSwitchValue("5") == 0); CHECK(ParseSwitchValue("999") == 0); CHECK(ParseSwitchValue("30x") == 0);
	CHECK(!ParseMode("off").On()); CHECK(ParseMode("1").kind == Kind::Auto);
	CHECK(ParseMode("60").kind == Kind::Fixed); NEARV(ParseMode("60").fixed_fps, 60.0, 1e-9);

	// ---- target selection
	NEARV(PickInterval(0.062, 120, 12, 0), 8.0 / 120, 1e-9);      // 66.7 ms
	NEARV(PickInterval(0.057, 120, 12, 0), 7.0 / 120, 1e-9);      // 58.3 (7 refreshes)
	NEARV(PickInterval(0.030, 120, 12, 0), 4.0 / 120, 1e-9);      // 33.3
	NEARV(PickInterval(0.014, 60, 12, 0), 1.0 / 60, 1e-9);        // 16.7
	NEARV(PickInterval(0.021, 120, 12, 0), 3.0 / 120, 1e-9);      // 25 on 120 Hz
	NEARV(PickInterval(0.021, 60, 12, 0), 2.0 / 60, 1e-9);        // 33.3 on 60 Hz
	NEARV(PickInterval(0.080, 120, 12, 0), 10.0 / 120, 1e-9);     // 12 fps floor is 83.3
	CHECK(PickInterval(0.090, 120, 12, 0) == 0.0);                // below floor: no pacing
	NEARV(PickInterval(0.090, 120, 10, 0), 12.0 / 120, 1e-9);     // lower floor allows 10 fps
	NEARV(PickInterval(0.032, 60, 12, 0), 2.0 / 60, 1e-9);        // 2 % margin: 32 fits 33.3
	NEARV(PickInterval(0.0333, 60, 12, 0), 3.0 / 60, 1e-9);       // 33.3 is inside the margin: next step
	// movie hint: whole film frames
	NEARV(PickInterval(0.020, 120, 12, 30), 1.0 / 30, 1e-9);
	NEARV(PickInterval(0.040, 120, 12, 30), 5.0 / 120, 1e-9);   // above 33.3 the screen grid applies
	NEARV(PickInterval(0.080, 120, 12, 30), 10.0 / 120, 1e-9);
	CHECK(PickInterval(0.090, 120, 12, 30) == 0.0);               // below the floor
	NEARV(NextLonger(1.0 / 30, 120, 12, 0), 5.0 / 120, 1e-9);
	NEARV(NextShorter(1.0 / 30, 120, 12, 0), 3.0 / 120, 1e-9);
	CHECK(NextShorter(1.0 / 120, 120, 12, 0) == 0.0);
	// adaptive screen = fixed at max; unknown = fallback
	NEARV(RefreshOf(AutoCap::Screen{"Built-in", 120.0, true}), 120.0, 1e-9);
	NEARV(RefreshOf(AutoCap::Screen{"x", 0.0, false}), 60.0, 1e-9);

	// ---- due times
	NEARV(NextDue(1.0, 0.0, 0.0333), 1.0333, 1e-9);                // first: anchor at now
	NEARV(NextDue(1.0005, 1.0, 0.0333), 1.0333, 1e-9);             // 0.5 ms overshoot carried, no drift
	NEARV(NextDue(1.004, 1.0, 0.0333), 1.0373, 1e-9);              // late: re-anchor, no catch-up burst
	{ // 300 ms hitch: one long frame, next interval is T, due never in the past
		double due = 0, now = 0; const double T = 1.0 / 30;
		for (int i = 0; i < 30; i++) { now = std::max(now, due); due = NextDue(now, due, T); now = due; }
		const double before = now; now += 0.3; // a hitch
		FlipClass k = Classify(now, due, now, T); CHECK(k.hitch || !k.held_early);
		CHECK(!k.missed || k.hitch == false);
		due = NextDue(now, due, T); NEARV(due - now, T, 1e-9); CHECK(due > before);
		CHECK(Classify(now, due - 0.5, now, T).hitch);
	}
	{ FlipClass k = Classify(1.0, 1.0, 0.99, 0.0333); CHECK(k.held_early && !k.missed); }
	{ FlipClass k = Classify(1.010, 1.0, 1.010, 0.0333); CHECK(!k.held_early && k.missed); }
	{ FlipClass k = Classify(1.0015, 1.0, 1.0015, 0.0333); CHECK(!k.held_early && !k.missed); }
	{ FlipClass k = Classify(1.0, 0.0, 0.9, 0.0333); CHECK(!k.held_early && !k.missed && !k.hitch); }

	// ---- controller: 57 +- 6 ms at 120 Hz -> every interval 66.7 ms
	{
		Sim s(Mode{Kind::Auto, 0}); s.Run(8, 0.057, 0.006); s.Mark(); s.Run(20, 0.057, 0.006);
		double m, sd; Stat(s.iv, m, sd);
		NEARV(s.c.T(), 8.0 / 120, 1e-9); NEARV(m, 8.0 / 120, 0.002);
		CHECK(sd < 0.0015);
	}
	// 30 +- 2 -> 33.3 (4 refreshes)
	{
		Sim s(Mode{Kind::Auto, 0}); s.Run(8, 0.029, 0.002); s.Mark(); s.Run(15, 0.029, 0.002);
		double m, sd; Stat(s.iv, m, sd); NEARV(s.c.T(), 1.0 / 30, 1e-9); CHECK(sd < 0.001);
	}
	// below 30 fps (12-30 range) and on a 60 Hz panel: 45 ms -> 50 ms (3 refreshes)
	{
		Sim s(Mode{Kind::Auto, 0}, 60.0); s.Run(8, 0.042, 0.003); NEARV(s.c.T(), 3.0 / 60, 1e-9);
	}
	// above the floor interval: stays unpaced (no cap), then paces once the cost comes down
	{
		Sim s(Mode{Kind::Auto, 0}); s.Run(6, 0.120, 0.005); CHECK(s.c.T() == 0.0);
		s.Run(10, 0.030, 0.002); CHECK(s.c.T() > 0.0 && s.c.T() < 0.05);
	}
	// headroom for 3 s -> one step down in k; a probe that fails backs off
	{
		Sim s(Mode{Kind::Auto, 0}); s.Run(8, 0.057, 0.004); NEARV(s.c.T(), 8.0 / 120, 1e-9);
		s.Run(8, 0.030, 0.002); CHECK(s.c.T() < 8.0 / 120 - 1e-6);
	}
	// cost rises: a longer T after a short miss window
	{
		Sim s(Mode{Kind::Auto, 0}); s.Run(8, 0.029, 0.002); NEARV(s.c.T(), 1.0 / 30, 1e-9);
		s.Run(4, 0.055, 0.003); CHECK(s.c.T() > 1.0 / 30 + 1e-6);
	}
	// hysteresis: steady cost on a boundary does not flip-flop (<= a few steps in 60 s)
	{
		Sim s(Mode{Kind::Auto, 0}); s.Run(60, 0.0335, 0.002); CHECK(s.c.Steps() <= 6);
	}
	// fixed 30 / 60: pinned, ignores cost
	{
		Sim s(Mode{Kind::Fixed, 30}); s.Run(2, 0.050, 0.003); NEARV(s.c.T(), 1.0 / 30, 1e-9);
		Sim p(Mode{Kind::Fixed, 60}); p.Run(2, 0.010, 0.001); NEARV(p.c.T(), 1.0 / 60, 1e-9);
	}
	// off: no pacing, present time == ready time for every sample (golden trace)
	{
		Sim s(Mode{Kind::Off, 0}); s.Run(5, 0.040, 0.005);
		CHECK(s.c.T() == 0.0); CHECK(s.c.Steps() == 0);
		CHECK(s.iv.size() > 50);
	}
	// movie hint: T restricted to whole film frames, re-picked at once; hint off restores
	{
		Sim s(Mode{Kind::Auto, 0}); s.Run(8, 0.020, 0.001); NEARV(s.c.T(), 3.0 / 120, 1e-9); // 25 ms
		s.c.SetMovie(true); s.Run(2, 0.020, 0.001); NEARV(s.c.T(), 1.0 / 30, 1e-9);
		s.c.SetMovie(false); s.Run(6, 0.020, 0.001); CHECK(s.c.T() < 1.0 / 30 - 1e-6);
	}
	// floor respected: KYTY_PACER_MIN raises it
	{
		Sim s(Mode{Kind::Auto, 0}, 120.0, 30.0); s.Run(6, 0.057, 0.004); CHECK(s.c.T() == 0.0);
	}
	// ---- p13 regressions: auto mode on a 36-41 ms (p90 ~44 ms) title must settle on 50 ms (120 Hz)
	// / 53.3 ms (75 Hz), also through a movie hint that is on then flaps, never on 66.7 ms.
	{
		Sim s(Mode{Kind::Auto, 0}, 120.0); s.Run(10, 0.039, 0.0035); NEARV(s.c.T(), 6.0 / 120, 1e-9);
		s.Run(30, 0.039, 0.0035); NEARV(s.c.T(), 6.0 / 120, 1e-9); CHECK(s.c.Steps() <= 4);
	}
	{
		Sim s(Mode{Kind::Auto, 0}, 75.0); s.Run(10, 0.039, 0.0035); NEARV(s.c.T(), 4.0 / 75, 1e-9);
		s.Run(30, 0.039, 0.0035); NEARV(s.c.T(), 4.0 / 75, 1e-9); CHECK(s.c.Steps() <= 4);
	}
	{ // movie hint on for a cinematic whose cost is above 33 ms: whole-film-frame grid ends at 33.3,
	  // above it the screen grid applies (40 ms cost -> 50 ms, not 66.7)
		NEARV(PickInterval(0.044, 120, 12, 30), 6.0 / 120, 1e-9);
		NEARV(PickInterval(0.044, 75, 12, 30), 4.0 / 75, 1e-9);
		NEARV(PickInterval(0.030, 75, 12, 30), 1.0 / 30, 1e-9);
		Sim s(Mode{Kind::Auto, 0}, 75.0); s.Run(8, 0.039, 0.0035);
		s.c.SetMovie(true); s.Run(12, 0.039, 0.0035); NEARV(s.c.T(), 4.0 / 75, 1e-9);
		const int st = s.c.Steps();
		s.c.SetMovie(false); s.Run(20, 0.039, 0.0035); NEARV(s.c.T(), 4.0 / 75, 1e-9);
		CHECK(s.c.Steps() - st <= 2);
	}
	{ // the movie hint flaps (on 0.8 s / off 0.4 s, as the movie player does between clips): the
	  // debounced hint must not drag T around; the target stays at 50 ms after the first pick
		Sim s(Mode{Kind::Auto, 0}, 120.0); s.Run(8, 0.039, 0.0035);
		const int st = s.c.Steps();
		for (int i = 0; i < 25; i++) { s.c.SetMovie(true); s.Run(0.8, 0.039, 0.0035); s.c.SetMovie(false); s.Run(0.4, 0.039, 0.0035); }
		NEARV(s.c.T(), 6.0 / 120, 1e-9); CHECK(s.c.Steps() - st <= 2);
	}
	{ // normal jitter (p90 inside T) does not trip the step-up rule: no step in 60 s, backoff stays 1
		Sim s(Mode{Kind::Auto, 0}, 120.0); s.Run(10, 0.039, 0.0035);
		const int st = s.c.Steps(); s.Run(60, 0.039, 0.0035); CHECK(s.c.Steps() == st);
		CHECK(s.c.Backoff() == 1);
	}
	{ // probe-failure doubling is capped (4x) and decays: after a long calm stretch a real headroom
	  // is taken within ~10 s (the old 8x / 60 s decay made it 24 s+)
		Sim s(Mode{Kind::Auto, 0}, 120.0); s.Run(8, 0.057, 0.004); NEARV(s.c.T(), 8.0 / 120, 1e-9);
		for (int i = 0; i < 4; i++) { s.Run(3.5, 0.030, 0.002); s.Run(1.5, 0.075, 0.004); } // failing probes
		CHECK(s.c.Backoff() <= 4);
		s.Run(40, 0.057, 0.004); s.Run(12, 0.030, 0.002); CHECK(s.c.T() < 8.0 / 120 - 1e-6);
	}
	// stats
	{
		Stats st; Summary z = st.Take(1.0, 0.0333); CHECK(z.n == 0 && z.p50 == 0);
		FlipClass he; he.held_early = true; FlipClass ms; ms.missed = true;
		double t = 0;
		for (int i = 0; i < 100; i++) { t += 0.0333; st.OnFlip(t, i % 10 == 0 ? ms : he); }
		t += 0.9; st.OnFlip(t, FlipClass());
		Summary s = st.Take(t, 0.0333);
		CHECK(s.n == 99); NEARV(s.p50, 33.3, 0.05); NEARV(s.sd, 0.0, 0.05);
		CHECK(s.held_early == 90 && s.missed == 10 && s.gaps == 1);
		const std::string l = Stats::Format(s, "auto", false, 1);
		CHECK(l.rfind("Pacer 10s: mode=auto target=33.30ms", 0) == 0 && l.find("missed=10") != std::string::npos);
	}
	std::printf(g_fail ? "FAILED %d\n" : "pacer tests ok\n", g_fail);
	return g_fail ? 1 : 0;
}
