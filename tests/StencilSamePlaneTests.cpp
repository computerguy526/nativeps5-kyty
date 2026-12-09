// nps5 ryflick4: KYTY_STENCIL_SAME_PLANE decisions (graphics/host_gpu/renderer/cache/stencilSamePlane.h): when the
// refresh of a stencil record that its depth image does not hold goes to the holder, and which records take a stencil
// clear from a fill. Header only, synthetic facts.
//   clang++ -std=c++20 -O2 -Isrc tests/StencilSamePlaneTests.cpp -o <out> && <out>
#include "graphics/host_gpu/renderer/cache/stencilSamePlane.h"

#include <cstdio>

using namespace Libs::Graphics::StencilSamePlane;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                   \
	do {                                                                                           \
		g_checks++;                                                                                \
		if (!(c)) {                                                                                \
			g_failed++;                                                                            \
			std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                              \
		}                                                                                          \
	} while (0)

// A 1440x810 plane (one layer, one level) at a made-up address.
static constexpr Plane kPlane {0x7000000000ull, 0x180000, 0, 1, 1};

// The case the switch is for: a second record of the same plane, its depth image holding the first one.
static Facts Duplicate() {
	Facts f;
	f.gate = f.record = f.holder_other = f.holder_record = true;
	f.plane = f.holder_plane = kPlane;
	return f;
}

int main() {
	CHECK(ParseSwitch("1") && !ParseSwitch(nullptr) && !ParseSwitch("") && !ParseSwitch("0") && !ParseSwitch("on"));
	CHECK(kPlane == kPlane);
	// forward: the duplicate's refresh goes to the holder
	CHECK(Forward(Duplicate()));
	{
		auto f = Duplicate();
		f.gate = false; // switch off: old behaviour
		CHECK(!Forward(f));
	}
	{
		auto f = Duplicate();
		f.record = false; // not a stencil record (a colour or depth image)
		CHECK(!Forward(f));
	}
	{
		auto f = Duplicate();
		f.holder_other = false; // the record is the holder itself (or no live holder): its own refresh
		CHECK(!Forward(f));
	}
	{
		auto f = Duplicate();
		f.holder_record = false; // the holder is not a record of this depth image (reparented)
		CHECK(!Forward(f));
	}
	// another plane of the same depth image (another range, other layers, other levels): its own bytes
	{
		auto f = Duplicate();
		f.holder_plane.address += 0x180000;
		CHECK(!Forward(f));
		f = Duplicate();
		f.holder_plane.size = 0x300000; // the holder spans two layers
		CHECK(!Forward(f));
		f = Duplicate();
		f.holder_plane.base_layer = 1;
		CHECK(!Forward(f));
		f = Duplicate();
		f.holder_plane.layer_count = 2;
		CHECK(!Forward(f));
		f = Duplicate();
		f.holder_plane.level_count = 2;
		CHECK(!Forward(f));
		f = Duplicate();
		f.plane.size = f.holder_plane.size = 0; // empty range
		CHECK(!Forward(f));
	}
	// CPU writes: forwarded when the holder carries the same mark, not when only the duplicate has it
	{
		auto f      = Duplicate();
		f.cpu_dirty = true;
		CHECK(!Forward(f));
		f.holder_cpu_dirty = true;
		CHECK(Forward(f));
		f           = Duplicate();
		f.holder_cpu_dirty = true; // the holder's refresh uploads it; the duplicate has nothing of its own
		CHECK(Forward(f));
	}
	// fill: every record of the cleared depth image with exactly the filled range and subresources takes the clear
	CHECK(TakesFill(true, true, kPlane, kPlane));
	CHECK(!TakesFill(false, true, kPlane, kPlane)); // switch off
	CHECK(!TakesFill(true, false, kPlane, kPlane)); // a record of another depth image
	{
		Plane other = kPlane;
		other.address += 0x100000; // overlaps the fill, not equal
		CHECK(!TakesFill(true, true, other, kPlane));
		other      = kPlane;
		other.size = 0x100000; // part of it
		CHECK(!TakesFill(true, true, other, kPlane));
		other            = kPlane;
		other.base_layer = 2; // the same bytes named as another layer
		CHECK(!TakesFill(true, true, other, kPlane));
		other      = kPlane;
		other.size = 0;
		Plane fill = other;
		CHECK(!TakesFill(true, true, other, fill)); // empty
	}
	std::printf("stencil_same_plane_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
