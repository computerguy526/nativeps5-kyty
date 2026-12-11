// KEEL_PACE=link (link.h): switch parsing, fallback when the grid is not ready, thread-safe feed/ask on synthetic link timestamps.
#include "keel/host/link.h"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <thread>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)
using namespace Keel::Host;

int main() {
	CHECK(!ParseLink(nullptr) && !ParseLink("") && !ParseLink("1") && !ParseLink("Link") && ParseLink("link"));
	CHECK(ParsePaceMode("adaptive") == PaceMode::Adaptive && ParsePaceMode("link") == PaceMode::Link && ParsePaceMode("x") == PaceMode::Off && ParsePaceMode(nullptr) == PaceMode::Off);
	CHECK(!LinkEnabled() && !AdaptiveEnabled()); // KEEL_HOST unset: off whatever KEEL_PACE says
	auto& c = LinkClock::Get();
	// not ready: fallback (0) and counted
	CHECK(c.PresentTime(10.0, 0.0, 0.033) == 0.0 && c.Fallbacks() == 1 && c.Used() == 0);
	const double P = 1.0 / 60.0;
	for (int i = 0; i < 30; i++) c.Feed(100.0 + i * P, 100.0 + (i + 1) * P, P);
	CHECK(c.Feeds() == 30 && std::fabs(c.Period() - P) < 1e-9);
	const double now = 100.0 + 29 * P + 0.3 * P;
	const double t   = c.PresentTime(now, 100.0 + 29 * P, 2 * P);
	CHECK(t > 0.0 && c.Used() == 1);
	CHECK(std::fabs((t + 0.004) - (100.0 + 31 * P)) < 1e-6); // two refreshes after the last shown one
	// stale (no callbacks for 2 s): fallback again, the link restarting recovers
	CHECK(c.PresentTime(now + 2.0, 0.0, 0.0) == 0.0);
	for (int i = 0; i < 12; i++) c.Feed(now + 2.0 + i * P, 0, P);
	CHECK(c.PresentTime(now + 2.0 + 11 * P + 0.001, 0.0, 0.0) > 0.0);
	// adaptive screen: always the other path
	c.SetAdaptive(true);
	CHECK(c.PresentTime(now + 2.0 + 11 * P + 0.001, 0.0, 0.0) == 0.0);
	c.SetAdaptive(false);
	// a feeder thread (the main thread's link) and askers (the present thread) at once: no crash, answers sane
	c.Reset();
	std::atomic<bool> stop {false};
	std::atomic<int> bad {0};
	std::thread feeder([&] { for (int i = 0; i < 20000 && !stop; i++) c.Feed(1000.0 + i * P, 0, P); });
	std::thread asker([&] { for (int i = 0; i < 20000; i++) { const double now2 = 1000.0 + (i % 5000) * P + 0.002; const double x = c.PresentTime(now2, 0.0, 0.0); if (x != 0.0 && (x + 0.004 < now2 - 1e-9 || x + 0.004 > now2 + P + 0.002)) bad++; } });
	asker.join(); stop = true; feeder.join();
	CHECK(bad == 0);
	// adaptive control through the clock: an interval and a panel give one request after the debounce
	c.Reset();
	c.SetPanel({24.0, 120.0});
	FrameRange fr;
	c.SetInterval(1.0 / 30.0);
	CHECK(!c.Control(1.0, &fr));
	CHECK(c.Control(1.6, &fr) && fr.set && std::fabs(fr.preferred - 30.0f) < 0.01f);
	CHECK(!c.Control(2.0, &fr));
	std::printf(g_fail == 0 ? "KeelLinkTests: ok\n" : "KeelLinkTests: %d FAILED\n", g_fail);
	return g_fail == 0 ? 0 : 1;
}
