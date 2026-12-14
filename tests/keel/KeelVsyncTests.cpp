// Keel vsync grid (src/keel/host/vsync.h) on synthetic display-link timestamps, and a small compositor model comparing the grid
// policy with "afterMinimumDuration" (what psm does today).
#include "keel/host/vsync.h"
#include "graphics/psm/psm_pacing.h"

#include <cmath>
#include <cstdio>
#include <random>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)
#define NEARV(a, b, e) CHECK(std::fabs((a) - (b)) < (e))
using namespace Keel::Host;

static void Feed(VsyncGrid& g, double t0, double P, int n, double jitter = 0.0, unsigned seed = 1, int drop_every = 0) {
	std::mt19937 r(seed); std::uniform_real_distribution<double> u(-jitter, jitter);
	for (int i = 0; i < n; i++) {
		if (drop_every && i % drop_every == drop_every - 1) continue; // a callback that never came
		g.Feed(t0 + i * P + u(r), t0 + (i + 1) * P, P);
	}
}

int main() {
	// ---- period estimate: clean, jittered, with missed callbacks
	{
		VsyncGrid g; Feed(g, 100.0, 1.0 / 60.0, 40);
		NEARV(g.Period(), 1.0 / 60.0, 1e-9);
		CHECK(g.Ready(100.0 + 39.0 / 60.0 + 0.01));
		VsyncGrid j; Feed(j, 100.0, 1.0 / 60.0, 60, 0.0004, 3);
		NEARV(j.Period(), 1.0 / 60.0, 3e-4);
		VsyncGrid d; Feed(d, 100.0, 1.0 / 60.0, 60, 0.0, 1, 5);   // every 5th callback missing
		NEARV(d.Period(), 1.0 / 60.0, 1e-6);
	}
	// ---- not ready: too few samples, stale, adaptive, nothing fed
	{
		VsyncGrid g; CHECK(!g.Ready(0) && g.PresentTime(1.0, 0.0, 0.0) == 0.0);
		Feed(g, 100.0, 1.0 / 60.0, 5); CHECK(!g.Ready(100.1));
		Feed(g, 100.0 + 5.0 / 60.0, 1.0 / 60.0, 30); // continues
		const double end = 100.0 + 35.0 / 60.0;
		CHECK(g.Ready(end));
		CHECK(!g.Ready(end + 2.0));                      // stale: window hidden or link paused
		g.SetAdaptive(true); CHECK(!g.Ready(end) && g.PresentTime(end, 0.0, 0.03) == 0.0);
	}
	// ---- rate change: 60 -> 120 resets and re-learns
	{
		VsyncGrid g; Feed(g, 100.0, 1.0 / 60.0, 30);
		const double t = 100.0 + 30.0 / 60.0;
		Feed(g, t, 1.0 / 120.0, 30);
		NEARV(g.Period(), 1.0 / 120.0, 1e-6);
	}
	// ---- repeated or backwards timestamps are ignored
	{
		VsyncGrid g; Feed(g, 100.0, 1.0 / 60.0, 20);
		const double p = g.Period();
		g.Feed(100.0, 0, 0); g.Feed(50.0, 0, 0); g.Feed(0.0, 0, 0);
		NEARV(g.Period(), p, 1e-12);
	}
	// ---- present time: lands one lead before a refresh slot, never in the past of "now + lead", late frames are not held
	{
		const double P = 1.0 / 60.0;
		VsyncGrid g; Feed(g, 100.0, P, 40);
		const double last = 100.0 + 39 * P, lead = 0.004;
		const double now  = last + 0.3 * P;
		const double t    = g.PresentTime(now, 0.0, 0.0);              // no interval: the next refresh a present can still make
		CHECK(t + lead >= now);                                        // the slot is not in the past (t itself may be: present at once)
		{ const double f = std::fmod(t + lead - last, P); CHECK(std::min(f, P - f) < 1e-6); } // on the grid minus the lead
		CHECK(t + lead - now <= P + 0.001 + 1e-9);                     // at most one refresh away
		// interval 33.3 ms with the last frame shown at slot `last`: want last + 2 slots
		const double t2 = g.PresentTime(last + 0.2 * P, last, 2 * P);
		NEARV(t2 + lead, last + 2 * P, 1e-6);
		// the same frame, but late (done after that slot's lead): shown at the next refresh, no extra hold
		const double late_now = last + 2 * P + 0.1 * P;
		const double t3 = g.PresentTime(late_now, last, 2 * P);
		CHECK(t3 + lead - late_now <= P + 0.001 + 1e-9 && t3 + lead >= late_now);
		// interval 26.5 ms on 60 Hz: whole refreshes that fit = 1 (no hold; a 2-refresh hold would be a lower rate than the game's)
		const double t4 = g.PresentTime(last + 0.2 * P, last, 0.0265);
		NEARV(t4 + lead, last + P, 1e-6);
		// a hold never exceeds the interval
		for (double iv : {0.0, 0.017, 0.025, 0.0333, 0.05, 0.1}) for (double dn : {0.01, 0.2, 0.9, 1.5}) {
			const double x = g.PresentTime(last + dn * P, last, iv);
			CHECK(x + lead - (last + dn * P) <= std::max(iv, P) + 0.001 + 1e-9);
		}
	}
	// ---- compositor model: a title of cost c +- noise at 60 Hz, interval 33.3 ms. Policy A: afterMinimumDuration(33.3 - 4 ms) after
	//      the previous shown time; policy B: the grid. B is never less even than A, and exactly one refresh pattern.
	{
		const double P = 1.0 / 60.0;
		auto run = [&](bool grid, unsigned seed, double cost, double sd, double* step_out) {
			std::mt19937 r(seed); std::normal_distribution<double> n(cost, sd);
			VsyncGrid g; double t = 200.0, last_shown = 0.0, prev = 0.0;
			std::vector<double> iv;
			// vsync feed runs in the background of the model: feed all refreshes up to `t` on demand
			double fed = 200.0; int idx = 0;
			auto feed_to = [&](double upto) { while (fed <= upto) { g.Feed(fed, fed + P, P); fed = 200.0 + (++idx) * P; } };
			double ready = t;
			for (int i = 0; i < 1500; i++) {
				ready += std::max(0.004, n(r));
				feed_to(ready);
				double present_at; // when the compositor may show it
				if (grid) { const double x = g.PresentTime(ready, last_shown, 2 * P); present_at = x > 0.0 ? x : ready; }
				else { present_at = std::max(ready, last_shown > 0.0 ? last_shown + Libs::Graphics::Psm::Pacing::MinimumDuration(2 * P, 60.0) : ready); }
				const double shown = 200.0 + std::ceil((present_at - 200.0) / P - 1e-9) * P; // first refresh at/after present_at
				if (prev > 0.0 && i > 60) iv.push_back(shown - prev);
				prev = shown; last_shown = shown;
				ready = std::max(ready, shown - 0.5 * P); // back-pressure: the next frame cannot start long before this one shows
			}
			double m = 0, st = 0; for (double x : iv) m += x; m /= iv.size();
			for (size_t k = 1; k < iv.size(); k++) st += std::fabs(iv[k] - iv[k - 1]);
			*step_out = st / (iv.size() - 1);
			return m;
		};
		for (double cost : {0.020, 0.026, 0.031}) {
			double sa = 0, sb = 0;
			const double ma = run(false, 5, cost, 0.0025, &sa), mb = run(true, 5, cost, 0.0025, &sb);
			CHECK(mb <= ma + 0.0005);          // equal or better mean
			std::printf("  cost %.0f ms: mean A %.2f B %.2f ms, step A %.2f B %.2f ms\n", cost * 1000, ma * 1000, mb * 1000, sa * 1000, sb * 1000);
			CHECK(sb <= sa + 1e-4);            // never less steady
			CHECK(mb >= 2 * P - 1e-6);         // never faster than the interval it holds
		}
	}
	std::printf(g_fail == 0 ? "KeelVsyncTests: ok\n" : "KeelVsyncTests: %d FAILED\n", g_fail);
	return g_fail == 0 ? 0 : 1;
}
