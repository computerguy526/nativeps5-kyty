// Unit tests for psm_mesh_bypass.h (NPS5_PSM_MESH_BYPASS).

#include "graphics/psm/psm_mesh_bypass.h"

#include <cstdio>
#include <cstdlib>

namespace {

using namespace Libs::Graphics::Psm;

int g_failed = 0;

#define CHECK(expr)                                                                                  \
	do {                                                                                             \
		if (!(expr)) {                                                                               \
			std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);                     \
			g_failed++;                                                                              \
		}                                                                                            \
	} while (0)

MeshBypassInfo DissolveSample() {
	MeshBypassInfo info;
	info.dissolve_on   = true;
	info.vertex_hash   = 0x4e555b0ebf3b53f8ull;
	info.dissolve_hash = 0x4e555b0ebf3b53f8ull;
	info.point_list    = true;
	info.blend_enable  = true;
	info.blend_bypass  = false;
	info.color_mask    = 1u;
	info.layers        = 1u;
	info.depth_bound   = true;
	info.depth_clear   = false;
	info.stencil_clear = false;
	info.stencil_write = false;
	return info;
}

void TestParse() {
	// Default off for null, empty, 0, invalid, or out-of-range values.
	CHECK(ParseMeshBypass(nullptr) == MeshBypassMode::Off);
	CHECK(ParseMeshBypass("") == MeshBypassMode::Off);
	CHECK(ParseMeshBypass("0") == MeshBypassMode::Off);
	CHECK(ParseMeshBypass("off") == MeshBypassMode::Off);
	CHECK(ParseMeshBypass("-1") == MeshBypassMode::Off);
	CHECK(ParseMeshBypass("4") == MeshBypassMode::Off);
	CHECK(ParseMeshBypass("1x") == MeshBypassMode::Off);
	CHECK(ParseMeshBypass(" 1") == MeshBypassMode::Dissolve); // strtoll skips leading space
	CHECK(ParseMeshBypass("junk") == MeshBypassMode::Off);

	// Valid numeric and named modes.
	CHECK(ParseMeshBypass("1") == MeshBypassMode::Dissolve);
	CHECK(ParseMeshBypass("dissolve") == MeshBypassMode::Dissolve);
	CHECK(ParseMeshBypass("2") == MeshBypassMode::Demand);
	CHECK(ParseMeshBypass("demand") == MeshBypassMode::Demand);
	CHECK(ParseMeshBypass("3") == MeshBypassMode::BlendedPoints);
	CHECK(ParseMeshBypass("points") == MeshBypassMode::BlendedPoints);
}

void TestMatchOff() {
	const auto sample = DissolveSample();
	CHECK(!MeshBypassMatches(MeshBypassMode::Off, sample));
}

void TestMatchDissolveAndDemand() {
	for (const auto mode: {MeshBypassMode::Dissolve, MeshBypassMode::Demand}) {
		const auto base = DissolveSample();
		CHECK(MeshBypassMatches(mode, base));

		// Requires Dissolve governor enabled.
		{
			auto s        = base;
			s.dissolve_on = false;
			CHECK(!MeshBypassMatches(mode, s));
		}
		// Requires exact Dissolve::Vertex hash match.
		{
			auto s        = base;
			s.vertex_hash = 0x123456789abcdef0ull;
			CHECK(!MeshBypassMatches(mode, s));
		}
		// Requires point list.
		{
			auto s       = base;
			s.point_list = false;
			CHECK(!MeshBypassMatches(mode, s));
		}
		// Requires blending enabled and not bypassed.
		{
			auto s         = base;
			s.blend_enable = false;
			CHECK(!MeshBypassMatches(mode, s));
		}
		{
			auto s         = base;
			s.blend_bypass = true;
			CHECK(!MeshBypassMatches(mode, s));
		}
		// Requires single color target, single layer, depth bound, no clears/stencil write.
		{
			auto s       = base;
			s.color_mask = 3u;
			CHECK(!MeshBypassMatches(mode, s));
		}
		{
			auto s   = base;
			s.layers = 2u;
			CHECK(!MeshBypassMatches(mode, s));
		}
		{
			auto s        = base;
			s.depth_bound = false;
			CHECK(!MeshBypassMatches(mode, s));
		}
		{
			auto s        = base;
			s.depth_clear = true;
			CHECK(!MeshBypassMatches(mode, s));
		}
		{
			auto s          = base;
			s.stencil_clear = true;
			CHECK(!MeshBypassMatches(mode, s));
		}
		{
			auto s          = base;
			s.stencil_write = true;
			CHECK(!MeshBypassMatches(mode, s));
		}
	}
}

void TestMatchBlendedPoints() {
	auto s        = DissolveSample();
	s.dissolve_on = false;
	s.vertex_hash = 0xdeadbeefull;
	s.color_mask  = 3u;
	s.depth_bound = false;
	CHECK(MeshBypassMatches(MeshBypassMode::BlendedPoints, s));

	s.point_list = false;
	CHECK(!MeshBypassMatches(MeshBypassMode::BlendedPoints, s));

	s.point_list   = true;
	s.blend_enable = false;
	CHECK(!MeshBypassMatches(MeshBypassMode::BlendedPoints, s));

	s.blend_enable = true;
	s.blend_bypass = true;
	CHECK(!MeshBypassMatches(MeshBypassMode::BlendedPoints, s));
}

void TestDemandGate() {
	MeshDissolveGate gate(10);
	CHECK(!gate.ShouldBypass(0));
	CHECK(!gate.ShouldBypass(100));
	CHECK(gate.Triggers() == 0);

	// Empty GPU conversions never trigger bypass (zero CPU readbacks on quiet frames).
	gate.NoteGpuResult(0, 0, 100);
	gate.NoteGpuResult(0, 16894, 101);
	gate.NoteGpuResult(16, 0, 102);
	CHECK(!gate.ShouldBypass(102));
	CHECK(gate.Triggers() == 0);

	// First non-empty GPU conversion triggers bypass for hold_frames (10 frames: [103, 113)).
	gate.NoteGpuResult(1, 16894, 103);
	CHECK(gate.Triggers() == 1);
	CHECK(gate.BypassUntil() == 113);
	CHECK(gate.ShouldBypass(103));
	CHECK(gate.ShouldBypass(112));
	CHECK(!gate.ShouldBypass(113));

	// Second non-empty GPU conversion while already bypassing extends hold without double-counting trigger.
	gate.NoteGpuResult(1, 20000, 108);
	CHECK(gate.Triggers() == 1);
	CHECK(gate.BypassUntil() == 118);

	// Direct dissolve draw on the CPU path keeps extending hold while debris is still glowing.
	gate.NoteDirectDissolve(115);
	CHECK(gate.BypassUntil() == 125);
	CHECK(gate.ShouldBypass(124));
	CHECK(!gate.ShouldBypass(125));

	// After debris finishes and hold expires, returns to GPU; a later debris burst triggers again.
	gate.NoteGpuResult(0, 0, 130);
	CHECK(!gate.ShouldBypass(130));
	gate.NoteGpuResult(1, 8000, 200);
	CHECK(gate.Triggers() == 2);
	CHECK(gate.ShouldBypass(200));
	CHECK(!gate.ShouldBypass(210));
}

void TestDemandGateZeroHoldClamps() {
	MeshDissolveGate gate(0);
	gate.NoteGpuResult(1, 100, 50);
	CHECK(gate.ShouldBypass(50));
	CHECK(!gate.ShouldBypass(51));
}

} // namespace

int main() {
	TestParse();
	TestMatchOff();
	TestMatchDissolveAndDemand();
	TestMatchBlendedPoints();
	TestDemandGate();
	TestDemandGateZeroHoldClamps();
	if (g_failed != 0) {
		std::fprintf(stderr, "psm_mesh_bypass_test: %d failures\n", g_failed);
		return 1;
	}
	std::printf("psm_mesh_bypass_test: all tests passed\n");
	return 0;
}
