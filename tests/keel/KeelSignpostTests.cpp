// Keel signposts (signpost.h): gating word, macros compile and run on and off, cost when off.
#include "keel/host/signpost.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)
using namespace Keel::Host::Signpost;

static volatile int sink;
static void Work() { KEEL_SIGNPOST_INTERVAL(sp, "work"); sink = sink + 1; }

int main() {
	CHECK(!ParseEnabled(nullptr) && !ParseEnabled("") && !ParseEnabled("0") && !ParseEnabled("11") && !ParseEnabled("on") && ParseEnabled("1"));
	// off (the default): a million intervals cost next to nothing
	CHECK(!Enabled());
	const auto t0 = std::chrono::steady_clock::now();
	for (int i = 0; i < 1'000'000; i++) Work();
	const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / 1e6;
	std::printf("  off: %.1f ns per interval\n", ns);
	CHECK(ns < 50.0);
	KEEL_SIGNPOST_EVENT("event");
	std::printf(g_fail == 0 ? "KeelSignpostTests: ok\n" : "KeelSignpostTests: %d FAILED\n", g_fail);
	return g_fail == 0 ? 0 : 1;
}
