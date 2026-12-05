// Level release (hybrid/levelRelease.h): synthetic phase / footprint series, no GPU.
// Series after the hero_ape_escape exit-86 playtest (work/research/f50mem-2026-12-05.md).
#include "hybrid/levelRelease.h"

#include <cstdint>
#include <cstdio>

namespace {

using namespace Hybrid;

int g_failures = 0;
void Expect(bool condition, const char* what) {
	if (!condition) {
		std::printf("LevelReleaseTests: failed: %s\n", what);
		g_failures++;
	}
}

LevelReleaseConfig On() {
	LevelReleaseConfig c;
	c.enabled   = true;
	c.limit_mib = 18944;
	return c;
}

using A = LevelRelease::Action;

// Runs samples every 250 ms for ms; returns the first non-None action (None when none).
A Run(LevelRelease& r, uint64_t& now, int phase, uint64_t mib, uint64_t ms, int* begins = nullptr, int* ends = nullptr) {
	A first = A::None;
	for (uint64_t t = 0; t < ms; t += 250) {
		now += 250;
		const A a = r.Step(phase, mib, now);
		if (a != A::None && first == A::None) first = a;
		if (begins != nullptr && a == A::Begin) (*begins)++;
		if (ends != nullptr && a == A::End) (*ends)++;
	}
	return first;
}

void TestOffAndUnseeded() {
	LevelRelease off(LevelReleaseConfig {});
	Expect(!off.Usable() && off.FactorPermille() == 1000, "default off: factor 1000");
	uint64_t now = 0;
	Expect(Run(off, now, 3, 17000, 20000) == A::None, "off: no action");
	LevelRelease r(On());
	Expect(Run(r, now, -1, 17000, 20000) == A::None, "phase counter missing: never acts");
	Expect(Run(r, now, 5, 17000, 20000) == A::None, "boot phase only seeds: no boundary");
	Expect(!r.Active() && r.Windows() == 0, "no window yet");
}

void TestBoundaryOpensOneWindow() {
	LevelRelease r(On());
	uint64_t     now = 0;
	Run(r, now, 7, 15423, 5000); // mana tree plateau (released mark 15423)
	int b = 0, e = 0;
	Run(r, now, 8, 16414, 2500, &b, &e);
	Expect(b == 0 && !r.Active(), "inside the grace window: nothing yet");
	Run(r, now, 8, 16414, 1000, &b, &e);
	Expect(b == 1 && r.Active() && r.FactorPermille() == 500, "after the grace: one window, factor 50 %");
	Run(r, now, 8, 16414, 7000, &b, &e);
	Expect(e == 1 && !r.Active() && r.FactorPermille() == 1000, "window ends, factor back");
	Run(r, now, 8, 16414, 20000, &b, &e);
	Expect(b == 1 && r.Windows() == 1, "no second window without a new boundary");
}

void TestHopChainWaitsForTheLastScene() {
	// underwater_aerial_garden -> booster_construction -> hero_ape_escape within 6 s
	LevelRelease r(On());
	uint64_t     now = 0;
	int          b = 0, e = 0;
	Run(r, now, 20, 15423, 3000, &b, &e);
	Run(r, now, 21, 17279, 2000, &b, &e);
	Run(r, now, 22, 17279, 2000, &b, &e);
	Run(r, now, 23, 17279, 2000, &b, &e);
	Expect(b == 0, "hops 2 s apart: the grace restarts at each, no window yet");
	Run(r, now, 23, 17279, 1500, &b, &e);
	Expect(b == 1 && r.Windows() == 1, "one window after the last scene");
}

void TestNewBoundaryEndsTheWindow() {
	LevelRelease r(On());
	uint64_t     now = 0;
	int          b = 0, e = 0;
	Run(r, now, 1, 16000, 1000, &b, &e);
	Run(r, now, 2, 16000, 3250, &b, &e);
	Expect(r.Active(), "window open");
	Run(r, now, 3, 16000, 250, &b, &e);
	Expect(!r.Active() && e == 1, "a new level opened inside the window: it ends");
}

void TestSmallFootprintSkipsTheWindow() {
	LevelRelease r(On());
	uint64_t     now = 0;
	int          b = 0, e = 0;
	Run(r, now, 1, 4000, 1000, &b, &e);
	Run(r, now, 2, 4000, 10000, &b, &e); // title -> worldmap: far below 60 % of the limit
	Expect(b == 0 && r.Windows() == 0, "below min_pct of the limit: no window, nothing retired");
	Expect(r.MinMib() == 11366, "min mark is 60 % of 18944");
}

void TestCombinedBudget() {
	Expect(CombinedBudgetPermille(600, 500) == 500, "lower factor wins");
	Expect(CombinedBudgetPermille(1000, 1000) == 1000, "both off: unchanged");
	Expect(CombinedBudgetPermille(600, 1000) == 600, "governor alone");
}

} // namespace

int main() {
	TestOffAndUnseeded();
	TestBoundaryOpensOneWindow();
	TestHopChainWaitsForTheLastScene();
	TestNewBoundaryEndsTheWindow();
	TestSmallFootprintSkipsTheWindow();
	TestCombinedBudget();
	if (g_failures == 0) {
		std::printf("LevelReleaseTests: ok\n");
	}
	return g_failures == 0 ? 0 : 1;
}
