// KEEL_PACE=adaptive rate request (src/keel/host/rate.h): range from the interval, debounce and hold, release, panel limits.
#include "graphics/psm/psm_pacing.h"
#include "keel/host/rate.h"

#include <cstdio>
#include <random>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)
#define NEARV(a, b, e) CHECK(std::fabs((a) - (b)) < (e))
using namespace Keel::Host;

int main() {
	const PanelRange pro {24.0, 120.0}, fixed {60.0, 60.0};
	// ---- range from the interval
	{
		auto r = PickRange(1.0 / 30.0, pro);  CHECK(r.set); NEARV(r.preferred, 30.0f, 0.01); CHECK(r.min == r.max && r.max == r.preferred);
		r = PickRange(0.025, pro);            NEARV(r.preferred, 40.0f, 0.01);
		r = PickRange(1.0 / 120.0, pro);      NEARV(r.preferred, 120.0f, 0.01);
		r = PickRange(1.0 / 240.0, pro);      NEARV(r.preferred, 120.0f, 0.01);   // above the panel: its top
		r = PickRange(1.0 / 20.0, pro);       NEARV(r.preferred, 40.0f, 0.01);    // 20 fps: the panel cannot go that low, 2 x 20
		r = PickRange(1.0 / 15.0, pro);       NEARV(r.preferred, 30.0f, 0.01);
		r = PickRange(1.0 / 10.0, pro);       NEARV(r.preferred, 30.0f, 0.01);    // 3 x 10
		CHECK(!PickRange(0.0, pro).set && !PickRange(-1.0, pro).set);             // no interval: no request
		CHECK(!PickRange(1.0 / 30.0, fixed).set);                                // a fixed panel: nothing to ask for
		CHECK(!PickRange(1.0 / 30.0, {0.0, 0.0}).set);
	}
	// ---- controller: first request after the debounce, none before
	{
		RateController c;
		CHECK(!c.Tick(10.0, 1.0 / 30.0, pro));
		CHECK(!c.Tick(10.3, 1.0 / 30.0, pro));
		CHECK(c.Tick(10.6, 1.0 / 30.0, pro));
		CHECK(c.Current().set && std::fabs(c.Current().preferred - 30.0f) < 0.01f && c.Changes() == 1);
		CHECK(!c.Tick(11.0, 1.0 / 30.0, pro));                                   // steady: no further change
	}
	// ---- hold: a new interval right after a change waits for the hold; the change then lands
	{
		RateController c;
		(void)c.Tick(0.0, 1.0 / 30.0, pro); CHECK(c.Tick(0.6, 1.0 / 30.0, pro));
		CHECK(!c.Tick(1.0, 0.025, pro)); CHECK(!c.Tick(1.7, 0.025, pro));        // debounced but inside the hold (0.6 + 2.0)
		CHECK(c.Tick(2.7, 0.025, pro));
		NEARV(c.Current().preferred, 40.0f, 0.01);
	}
	// ---- flapping interval (alternating every 100 ms) never gets a change after the first
	{
		RateController c;
		(void)c.Tick(0.0, 1.0 / 30.0, pro); (void)c.Tick(0.6, 1.0 / 30.0, pro);
		const int base = c.Changes();
		for (int i = 0; i < 300; i++) (void)c.Tick(1.0 + i * 0.1, (i & 1) ? 0.025 : 1.0 / 30.0, pro);
		CHECK(c.Changes() == base);
	}
	// ---- noise in the interval around one value (+-0.3 fps jitter) does not change the request
	{
		RateController c; std::mt19937 r(3); std::uniform_real_distribution<double> u(-0.1, 0.1);
		for (int i = 0; i < 600; i++) (void)c.Tick(i * 0.05, 1.0 / (40.0 + u(r)), pro);
		CHECK(c.Changes() == 1);
	}
	// ---- release: pacing off for 2 s gives the request back; a short gap does not
	{
		RateController c;
		(void)c.Tick(0.0, 0.025, pro); CHECK(c.Tick(0.6, 0.025, pro));
		CHECK(!c.Tick(3.0, 0.0, pro)); CHECK(!c.Tick(4.0, 0.0, pro));           // under the release time
		CHECK(c.Tick(5.2, 0.0, pro)); CHECK(!c.Current().set);
		RateController d;
		(void)d.Tick(0.0, 0.025, pro); (void)d.Tick(0.6, 0.025, pro);
		CHECK(!d.Tick(3.0, 0.0, pro)); CHECK(!d.Tick(3.5, 0.025, pro));          // back before the release: stays
		CHECK(d.Current().set && d.Changes() == 1);
	}
	// ---- a panel change (external display, fixed) releases the request
	{
		RateController c;
		(void)c.Tick(0.0, 0.025, pro); (void)c.Tick(0.6, 0.025, pro);
		(void)c.Tick(3.0, 0.025, fixed);
		CHECK(c.Tick(5.1, 0.025, fixed) && !c.Current().set);
	}
	// ---- the auto pacer's interval never reaches the panel request: the interval psm sees (psm_pacing.h IntervalOf, what Present
	//      hands to LinkClock::SetInterval) is the NUMERIC words only. KYTY_PACER=1 (auto) gives none, whatever the front end chose
	//      (laptop pair keelpm 2026-12-11: letting it through made the pacer step its interval up in a loop).
	{
		using Libs::Graphics::Psm::Pacing::IntervalOf;
		using Libs::Graphics::Psm::Pacing::Words;
		for (int64_t autom : {0, 25000, 30000, 40000}) for (int64_t lim : {0, 20, 24}) {
			Words w; w.pacer = 1; w.limit_milli = 0; w.auto_milli = static_cast<uint32_t>(autom); w.limit = lim == 0 ? 0 : 0;
			CHECK(IntervalOf(w) == 0.0);                         // auto pacer: no interval on this side
			RateController c;
			for (int i = 0; i < 200; i++) (void)c.Tick(i * 0.1, IntervalOf(w), pro);
			CHECK(c.Changes() == 0 && !c.Current().set);        // so no request to the panel
		}
		Words n; n.pacer = 0; n.limit_milli = 30000;             // a pinned numeric interval does reach it
		RateController c2;
		(void)c2.Tick(0.0, IntervalOf(n), pro); CHECK(c2.Tick(0.6, IntervalOf(n), pro) && std::fabs(c2.Current().preferred - 30.0f) < 0.01f);
		Words f; f.pacer = 30;                                   // KYTY_PACER=30 is numeric too
		CHECK(std::fabs(IntervalOf(f) - 1.0 / 30.0) < 1e-9);
	}
	std::printf(g_fail == 0 ? "KeelRateTests: ok\n" : "KeelRateTests: %d FAILED\n", g_fail);
	return g_fail == 0 ? 0 : 1;
}
