// nps5 ryflick3: KYTY_STENCIL_WRITE_PARTIAL decisions (graphics/host_gpu/renderer/cache/stencilWritePartial.h): which GPU buffer
// writes into a stencil plane record are tracked, and when its refresh may rebuild only the written ranges. Header only,
// synthetic facts.
//   clang++ -std=c++20 -O2 -Isrc tests/StencilWritePartialTests.cpp -o <out> && <out>
#include "graphics/host_gpu/renderer/cache/stencilWritePartial.h"

#include <cstdio>

using namespace Libs::Graphics::StencilWritePartial;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                   \
	do {                                                                                           \
		g_checks++;                                                                                \
		if (!(c)) {                                                                                \
			g_failed++;                                                                            \
			std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                              \
		}                                                                                          \
	} while (0)

// A held, refreshed, single-sampled, resident plane record with the switch on: the case the switch is for.
static Facts Held() {
	Facts f;
	f.gate = f.record = f.depth_alive = f.holder = f.registered = f.resident = f.single_sample = f.uploaded = true;
	return f;
}

int main() {
	CHECK(ParseSwitch("1") && !ParseSwitch(nullptr) && !ParseSwitch("") && !ParseSwitch("0") && !ParseSwitch("on"));
	// the switch case
	CHECK(TrackEligible(Held()));
	// each condition alone turns it off (the whole rebuild as before)
	{
		auto f = Held(); f.gate = false; CHECK(!TrackEligible(f));          // switch off: unchanged behaviour
	}
	{
		auto f = Held(); f.record = false; CHECK(!TrackEligible(f));        // colour/depth images keep their path
	}
	{
		auto f = Held(); f.depth_alive = false; CHECK(!TrackEligible(f));
	}
	{
		auto f = Held(); f.holder = false; CHECK(!TrackEligible(f));        // the aspect holds another plane
	}
	{
		auto f = Held(); f.plane_swaps = true; CHECK(!TrackEligible(f));    // KYTY_PRESERVE_STENCIL swaps planes
	}
	{
		auto f = Held(); f.registered = false; CHECK(!TrackEligible(f));
	}
	{
		auto f = Held(); f.resident = false; CHECK(!TrackEligible(f));
	}
	{
		auto f = Held(); f.single_sample = false; CHECK(!TrackEligible(f));
	}
	{
		auto f = Held(); f.cpu_dirty = true; CHECK(!TrackEligible(f));      // a CPU write: guest bytes everywhere
	}
	{
		auto f = Held(); f.self_written = true; CHECK(!TrackEligible(f));   // written through the record itself
	}
	{
		auto f = Held(); f.uploaded = false; CHECK(!TrackEligible(f));      // the first refresh is whole
	}
	// the refresh: needs the write(s) still tracked and at least one range
	CHECK(PartialRefresh(Held(), true, true, true));
	CHECK(!PartialRefresh(Held(), false, true, true)); // nothing to refresh from a GPU write
	CHECK(!PartialRefresh(Held(), true, false, true)); // tracking ended (overflow / untracked write)
	CHECK(!PartialRefresh(Held(), true, true, false)); // no range recorded
	{
		auto f = Held(); f.holder = false;               // another plane was bound since the write
		CHECK(!PartialRefresh(f, true, true, true));
	}
	{
		auto f = Held(); f.cpu_dirty = true;             // a CPU write after the GPU write
		CHECK(!PartialRefresh(f, true, true, true));
	}
	std::printf("stencil_write_partial_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
