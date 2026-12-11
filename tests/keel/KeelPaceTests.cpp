// Keel present pacing plan (src/keel/host/pace.h): precedence of the words, the auto pacer's T reaching the screen, rhythm, invariants.
#include "keel/host/pace.h"

#include <cmath>
#include <cstdio>
#include <cstring>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)
#define NEARV(a, b, e) CHECK(std::fabs((a) - (b)) < (e))

using namespace Keel::Host;

static PaceInputs In(int64_t limit_milli, int64_t pacer, int64_t limit, double hz = 120.0) {
	PaceInputs in;
	in.words.limit_milli = limit_milli;
	in.words.pacer       = pacer;
	in.words.limit       = limit;
	in.refresh_hz        = hz;
	return in;
}

// Feeds a steady title (cost c s) to the plan for secs of simulated time and ticks every frame.
static PacePlan Run(PresentPlan& p, const PaceInputs& in, double& t, double secs, double cost) {
	PacePlan plan;
	const double end = t + secs;
	while (t < end) {
		t += cost;
		p.OnCost(t, cost);
		p.OnDone(t);
		plan = p.Tick(t, in);
	}
	return plan;
}

int main() {
	// ---- precedence of the numeric words (videoOut order: limit_milli, pacer fps, limit)
	{
		PresentPlan p;
		auto a = p.Tick(1.0, In(30000, 60, 20));
		CHECK(a.source == PaceSource::LimitMilli);
		NEARV(a.throttle_s, 1.0 / 30.0, 1e-9);
		a = p.Tick(1.1, In(0, 60, 20));
		CHECK(a.source == PaceSource::PacerFixed);
		NEARV(a.throttle_s, 1.0 / 60.0, 1e-9);
		a = p.Tick(1.2, In(0, 0, 20));
		CHECK(a.source == PaceSource::Limit);
		NEARV(a.throttle_s, 1.0 / 20.0, 1e-9);
		a = p.Tick(1.3, In(0, 0, 0));
		CHECK(a.source == PaceSource::None);
		CHECK(a.throttle_s == 0.0 && a.min_duration_s == 0.0 && a.drawables == 2); // I3: unpaced = immediate, two drawables
	}
	// ---- I2: min duration = interval minus min(0.25 refresh, 4 ms); never above the interval (I1: no hold beyond one interval)
	{
		PresentPlan p;
		const auto a = p.Tick(1.0, In(30000, 0, 0, 120.0));
		NEARV(a.min_duration_s, 1.0 / 30.0 - std::min(0.25 / 120.0, 0.004), 1e-9);
		CHECK(a.min_duration_s < a.throttle_s);
		CHECK(a.drawables == 3);
		const auto b = p.Tick(1.1, In(30000, 0, 0, 60.0));
		NEARV(b.min_duration_s, 1.0 / 30.0 - std::min(0.25 / 60.0, 0.004), 1e-9);
	}
	// ---- the missing link: KYTY_PACER=1 picks T, and the SAME T (less the margin) is the screen's minimum duration
	{
		PresentPlan p;
		const auto in = In(0, 1, 0, 120.0);
		double t = 0.0;
		PacePlan plan = Run(p, in, t, 6.0, 0.022); // 45 fps title on a 120 Hz screen: T = 25 ms (3 refreshes)
		CHECK(plan.source == PaceSource::PacerAuto);
		CHECK(plan.throttle_s > 0.0);
		NEARV(plan.throttle_s, 0.025, 0.0005);
		NEARV(plan.min_duration_s, Libs::Graphics::Psm::Pacing::MinimumDuration(plan.throttle_s, 120.0), 1e-12);
		CHECK(plan.drawables == 3);
		CHECK(p.Controller().T() == plan.throttle_s);
	}
	// ---- auto pacer: a title that is too slow to pace (above the floor interval) stays unpaced
	{
		PresentPlan p;
		double t = 0.0;
		const auto plan = Run(p, In(0, 1, 0, 60.0), t, 8.0, 0.2); // 5 fps < 12 fps floor
		CHECK(plan.throttle_s == 0.0 && plan.min_duration_s == 0.0 && plan.drawables == 2);
	}
	// ---- a numeric word beats the auto pacer (rule 1 before rule 2)
	{
		PresentPlan p;
		double t = 0.0;
		(void)Run(p, In(0, 1, 0), t, 4.0, 0.022);
		const auto plan = p.Tick(t + 0.01, In(30000, 1, 0));
		CHECK(plan.source == PaceSource::LimitMilli);
	}
	// ---- rhythm (rule 3): steady 33.3 ms frames on a 60 Hz screen give two refreshes, a loading screen gives none (I4)
	{
		PresentPlan p;
		auto in      = In(0, 0, 0, 60.0);
		in.rhythm_on = true;
		double t = 0.0;
		for (int i = 0; i < 12; i++) { t += 1.0 / 30.0; p.OnDone(t); }
		auto plan = p.Tick(t, in);
		CHECK(plan.source == PaceSource::Rhythm);
		CHECK(plan.min_duration_s > 0.028 && plan.min_duration_s < 1.0 / 30.0); // two refreshes less the margin
		CHECK(plan.throttle_s == 0.0); // the guest is not throttled by rhythm
		CHECK(plan.drawables == 3);
		for (int i = 0; i < 12; i++) { t += 0.4; p.OnDone(t); }
		plan = p.Tick(t, in);
		CHECK(plan.min_duration_s == 0.0 && plan.source == PaceSource::None && plan.drawables == 2);
		// rhythm off: nothing, whatever the frames did
		auto off = In(0, 0, 0, 60.0);
		for (int i = 0; i < 12; i++) { t += 1.0 / 30.0; p.OnDone(t); }
		CHECK(p.Tick(t, off).min_duration_s == 0.0);
	}
	// ---- adaptive screen: spacing x0.98 of the frames' own, any value
	{
		PresentPlan p;
		auto in      = In(0, 0, 0, 120.0);
		in.rhythm_on = true;
		in.adaptive  = true;
		double t = 0.0;
		for (int i = 0; i < 12; i++) { t += 0.037; p.OnDone(t); }
		const auto plan = p.Tick(t, in);
		NEARV(plan.min_duration_s, 0.037 * 0.98, 1e-6);
	}
	// ---- Changed(): only when the plan moves; the log line
	{
		PresentPlan p;
		(void)p.Tick(1.0, In(30000, 0, 0));
		CHECK(p.Changed());
		(void)p.Tick(1.1, In(30000, 0, 0));
		CHECK(!p.Changed());
		(void)p.Tick(1.2, In(60000, 0, 0));
		CHECK(p.Changed());
		char b[128];
		PresentPlan::Format(b, sizeof b, p.Last());
		CHECK(std::strstr(b, "[keel-pace] source=limit_milli interval=16.67ms") == b);
		CHECK(std::strstr(b, "drawables=3") != nullptr);
	}
	// ---- a live word change resets the auto controller (fixed fps then back to auto starts unpaced)
	{
		PresentPlan p;
		double t = 0.0;
		(void)Run(p, In(0, 1, 0), t, 4.0, 0.022);
		const auto fixed = p.Tick(t, In(0, 60, 0));
		CHECK(fixed.source == PaceSource::PacerFixed);
		const auto autoagain = p.Tick(t + 0.01, In(0, 1, 0));
		CHECK(autoagain.source == PaceSource::None); // controller reset: no samples yet
	}

	// ---- fuzz: random words, screens and costs; the invariants hold on every tick
	{
		PresentPlan p; unsigned x = 777;
		auto rnd = [&] { x = x * 1664525u + 1013904223u; return x >> 8; };
		double t = 0.0;
		for (int i = 0; i < 30000; i++) {
			PaceInputs in;
			const int64_t pick[] = {0, 0, 0, 1, 30, 60, 144};
			in.words.pacer       = pick[rnd() % 7];
			in.words.limit_milli = (rnd() % 5 == 0) ? 30000 : ((rnd() % 9 == 0) ? -1 : 0);
			in.words.auto_milli  = rnd() % 2 ? 30000 : 0;
			in.words.limit       = (rnd() % 6 == 0) ? 24 : 0;
			const double hzs[] = {0.0, 30.0, 60.0, 120.0, 144.0};
			in.refresh_hz = hzs[rnd() % 5]; in.adaptive = rnd() & 1; in.rhythm_on = rnd() & 1;
			const double cost = 0.004 + (rnd() % 60) / 1000.0;
			t += cost; p.OnCost(t, cost); p.OnDone(t);
			const auto plan = p.Tick(t, in);
			CHECK(std::isfinite(plan.throttle_s) && std::isfinite(plan.min_duration_s));
			CHECK(plan.drawables == 2 || plan.drawables == 3);
			CHECK((plan.drawables == 3) == (plan.min_duration_s > 0.0));      // paced <=> three drawables (I3)
			CHECK(plan.min_duration_s >= 0.0);
			if (plan.throttle_s > 0.0) CHECK(plan.min_duration_s < plan.throttle_s); // I1/I2: never a hold beyond the interval
			if (plan.source == PaceSource::None) CHECK(plan.min_duration_s == 0.0 && plan.throttle_s == 0.0);
			if (plan.source == PaceSource::Rhythm) CHECK(plan.throttle_s == 0.0 && plan.min_duration_s < 0.15);
		}
	}
	// ---- I1 in a simulation: a title that gets slower never has its late frame held by min_duration (it counts from the shown time)
	{
		// min_duration < interval for every candidate interval of every refresh: a frame that finished late is shown at once
		for (double hz : {24.0, 30.0, 48.0, 60.0, 90.0, 120.0, 144.0})
			for (double fps : {12.0, 15.0, 20.0, 24.0, 30.0, 40.0, 48.0, 60.0, 72.0, 120.0}) {
				const double iv = 1.0 / fps;
				const double md = Libs::Graphics::Psm::Pacing::MinimumDuration(iv, hz);
				CHECK(md > 0.0 && md < iv && iv - md <= 0.004 + 1e-12);
			}
	}
	// ---- the auto pacer steps up its interval when the title slows down, and the screen side follows the same value
	{
		PresentPlan p; double t = 0.0;
		const auto in = In(0, 1, 0, 120.0);
		auto a = Run(p, in, t, 6.0, 0.012);
		const double fast = a.throttle_s;
		auto b = Run(p, in, t, 10.0, 0.040);
		CHECK(fast > 0.0 && b.throttle_s > fast);
		NEARV(b.min_duration_s, Libs::Graphics::Psm::Pacing::MinimumDuration(b.throttle_s, 120.0), 1e-12);
	}
	// ---- movie hint moves the auto target onto the film grid (33.3 ms for a 30 fps film) on a 60 Hz screen
	{
		PresentPlan p; double t = 0.0;
		const auto in = In(0, 1, 0, 60.0);
		(void)Run(p, in, t, 3.0, 0.010);
		p.SetMovie(true);
		const auto a = Run(p, in, t, 4.0, 0.010);
		CHECK(a.throttle_s > 0.0);
	}
	// ---- TickAndPublish makes the plan the one the renderer reads
	{
		PresentPlan p;
		(void)p.TickAndPublish(1.0, In(30000, 0, 0, 120.0));
		const auto c = CurrentPlan();
		NEARV(c.throttle_s, 1.0 / 30.0, 1e-9);
		CHECK(c.drawables == 3 && c.min_duration_s > 0.0 && c.min_duration_s < c.throttle_s);
		(void)p.TickAndPublish(1.1, In(0, 0, 0));
		CHECK(CurrentPlan().drawables == 2 && CurrentPlan().min_duration_s == 0.0);
	}
	// ---- the front end's auto interval drives rule 2 (one estimator: PresentPlan has none of its own when given one)
	{
		PresentPlan p;
		auto in = In(0, 1, 0, 120.0);
		in.auto_interval_s = 1.0 / 30.0;
		auto a = p.TickAndPublish(1.0, in);
		CHECK(a.source == PaceSource::PacerAuto);
		NEARV(a.throttle_s, 1.0 / 30.0, 1e-9);
		NEARV(a.min_duration_s, Libs::Graphics::Psm::Pacing::MinimumDuration(1.0 / 30.0, 120.0), 1e-12);
		CHECK(CurrentPlan().drawables == 3);
		in.auto_interval_s = 0.0;                       // the pacer went unpaced
		a = p.TickAndPublish(2.0, in);
		CHECK(a.source == PaceSource::None && a.throttle_s == 0.0 && CurrentPlan().drawables == 2);
		in.auto_interval_s = 0.025;                     // but KYTY_PACER is off (word 0): the front end's number is ignored
		in.words.pacer = 0;
		a = p.TickAndPublish(3.0, in);
		CHECK(a.source == PaceSource::None);
		in.words.pacer = 1; in.words.limit_milli = 30000; // a numeric word still beats it
		a = p.TickAndPublish(4.0, in);
		CHECK(a.source == PaceSource::LimitMilli && std::fabs(a.throttle_s - 1.0 / 30.0) < 1e-9);
		// the cell between the front end and the renderer
		SetAutoPacerInterval(0.0333);
		CHECK(AutoPacerInterval() == 0.0333);
		SetAutoPacerInterval(0.0);
	}
	std::printf(g_fail == 0 ? "KeelPaceTests: ok\n" : "KeelPaceTests: %d FAILED\n", g_fail);
	return g_fail == 0 ? 0 : 1;
}
