// nps5 rydust: unit tests of KYTY_PS_INPUT_STANDIN (renderer/metaReadState.h ParsePsInputStandIn /
// PlanPsStandIns; descriptors.cpp RenderExecutor::ApplyPsStandIns) on synthetic data, no GPU.
// CMake target: ps_input_fill_tests.
//
//  1. The list parser: the KYTY_CS_INPUT_FILL item syntax (words, layer range, gate), malformed
//     items, the 32-entry cap (the compute lists keep their 16).
//  2. The plan: which entries act on a draw's pixel program (program, slot in range of the
//     program's and the bound images, read-only slot, gate, placeholder address with
//     KYTY_PS_INPUT_STANDIN_ONLY), one entry per slot (first wins).
//  3. A model of the substitution over a frame: listed bindings read the stand-in, every other
//     binding (other slots, other programs, and the same guest image bound elsewhere) keeps the
//     image its T# names; closing the gate restores the T#'s image.
//  4. Why it is needed: a CPU model of an L1 SH lighting read as the listed programs do it
//     (direction = L1 * rsqrt(|L1|^2)): an all-zero placeholder texel gives NaN; a stand-in texel
//     with a small L1 and a positive L0 (unorm words) gives a finite, positive, nearly isotropic
//     result; an irradiance read (RGB used as is) gives zero for the placeholder.
#include "graphics/host_gpu/renderer/metaReadState.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace Libs::Graphics;
using MetaReadState::InputFillEntry;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                      \
	do {                                                              \
		g_checks++;                                                   \
		if (!(c)) {                                                   \
			g_failed++;                                               \
			std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c); \
		}                                                             \
	} while (0)

namespace {

// Synthetic program hashes and words (no title's).
constexpr uint64_t kPsA = 0x1111222233334444ull;
constexpr uint64_t kPsB = 0x00000000000000b7ull;

void ParseChecks() {
	CHECK(MetaReadState::ParsePsInputStandIn(nullptr).empty());
	CHECK(MetaReadState::ParsePsInputStandIn("").empty());
	{
		const auto list = MetaReadState::ParsePsInputStandIn("1111222233334444:8:3f000000:3f000000");
		CHECK(list.size() == 1);
		CHECK(list[0].hash == kPsA && list[0].slot == 8);
		CHECK(list[0].words[0] == 0x3f000000u && list[0].words[1] == 0x3f000000u &&
		      list[0].words[2] == 0 && list[0].words[3] == 0);
		CHECK(list[0].gate.empty());
	}
	{
		// Gate, a layer range (accepted, ignored by the stand-in), a malformed item (no words)
		// between two good ones is skipped.
		const auto list = MetaReadState::ParsePsInputStandIn(
		    "b7:4:1:2:3:4/8-15@g1, 1111222233334444:4 ,1111222233334444:10:3f800000@g2");
		CHECK(list.size() == 2);
		CHECK(list[0].hash == kPsB && list[0].slot == 4 && list[0].words[3] == 4u &&
		      list[0].gate == "g1");
		CHECK(list[1].hash == kPsA && list[1].slot == 10 && list[1].words[0] == 0x3f800000u &&
		      list[1].gate == "g2");
	}
	// Bad gate name, zero hash, bad hex, too many words: refused.
	CHECK(MetaReadState::ParsePsInputStandIn("b7:5:1@a/b").empty());
	CHECK(MetaReadState::ParsePsInputStandIn("0:5:1").empty());
	CHECK(MetaReadState::ParsePsInputStandIn("b7:5:xyz").empty());
	CHECK(MetaReadState::ParsePsInputStandIn("b7:5:1:2:3:4:5").empty());
	// Caps: 40 valid items -> 32 pixel entries, 16 compute entries (unchanged).
	std::string many;
	for (int i = 1; i <= 40; i++) {
		char item[48];
		std::snprintf(item, sizeof(item), "%s%x:4:3c00", i == 1 ? "" : ",", i);
		many += item;
	}
	CHECK(MetaReadState::ParsePsInputStandIn(many.c_str()).size() == 32);
	CHECK(MetaReadState::ParseInputFill(many.c_str()).size() == 16);
	const auto report =
	    MetaReadState::ReportList(many.c_str(), 32, MetaReadState::ParsePsInputStandIn);
	CHECK(report.items == 40 && report.kept == 32 && report.over_cap == 8 && report.refused == 0);
}

std::vector<size_t> Plan(const std::vector<InputFillEntry>& list, uint64_t ps, size_t images,
                         size_t bound, uint32_t written_mask, bool gate_open, uint64_t only = 0,
                         const std::vector<uint64_t>* bases = nullptr) {
	return MetaReadState::PlanPsStandIns(
	    list, ps, images, bound, [&](uint32_t slot) { return ((written_mask >> slot) & 1u) != 0; },
	    [&](const std::string&) { return gate_open; }, only,
	    [&](uint32_t slot) { return bases != nullptr ? (*bases)[slot] : uint64_t {0}; });
}

void PlanChecks() {
	const auto list = MetaReadState::ParsePsInputStandIn(
	    "1111222233334444:8:1,1111222233334444:4:2,b7:4:3,1111222233334444:8:9,"
	    "1111222233334444:2:5@g");
	CHECK(list.size() == 5);
	// Program A, 9 images: slots 8 and 4 (list order), the second slot-8 entry loses, slot 2 gated.
	{
		const auto p = Plan(list, kPsA, 9, 9, 0, false);
		CHECK(p.size() == 2 && p[0] == 0 && p[1] == 1);
		const auto q = Plan(list, kPsA, 9, 9, 0, true);
		CHECK(q.size() == 3 && q[2] == 4);
	}
	// Slot out of range of the program or of the bound images.
	CHECK(Plan(list, kPsA, 8, 9, 0, false).size() == 1);
	CHECK(Plan(list, kPsA, 9, 5, 0, false).size() == 1);
	// A written slot never takes a stand-in.
	{
		const auto p = Plan(list, kPsA, 9, 9, 1u << 8, false);
		CHECK(p.size() == 1 && p[0] == 1);
	}
	// KYTY_PS_INPUT_STANDIN_ONLY: only slots whose T# base is the placeholder.
	{
		std::vector<uint64_t> bases(9, 0x4000cc0000ull);
		bases[4] = 0x4000aa0000ull; // the placeholder at slot 4, a real image at slot 8
		const auto p = Plan(list, kPsA, 9, 9, 0, false, 0x4000aa0000ull, &bases);
		CHECK(p.size() == 1 && p[0] == 1);
		bases[8] = 0x4000aa0000ull;
		CHECK(Plan(list, kPsA, 9, 9, 0, false, 0x4000aa0000ull, &bases).size() == 2);
		CHECK(Plan(list, kPsA, 9, 9, 0, false, 0x4000dd0000ull, &bases).empty());
	}
	// Other programs: only their own entries.
	{
		const auto p = Plan(list, kPsB, 9, 9, 0, false);
		CHECK(p.size() == 1 && p[0] == 2);
		CHECK(Plan(list, 0x99ull, 9, 9, 0, true).empty());
	}
}

// Substitution model: a draw binds guest images (by address) per slot; a planned slot reads the
// stand-in (one per words), every other binding reads what its T# names.
struct Draw {
	uint64_t              ps = 0;
	std::vector<uint64_t> slots; // guest image per slot
};
constexpr uint64_t kBlack3d = 0x4000aa0000ull; // synthetic "black default texture" address
constexpr uint64_t kFog     = 0x4000bb0000ull;

std::vector<uint64_t> Bound(const std::vector<InputFillEntry>& list, const Draw& d, bool gate_open) {
	std::vector<uint64_t> out = d.slots;
	for (const size_t i: Plan(list, d.ps, d.slots.size(), d.slots.size(), 0, gate_open)) {
		out[list[i].slot] = 0xfeed0000ull | list[i].words[0]; // stand-in "id" from the words
	}
	return out;
}

void ModelChecks() {
	const auto list = MetaReadState::ParsePsInputStandIn("1111222233334444:2:3f000000@on");
	CHECK(list.size() == 1);
	const Draw lit {kPsA, {kFog, kFog, kBlack3d}};
	const Draw other {kPsB, {kBlack3d, kFog, kBlack3d}}; // same placeholder, other program
	const auto a = Bound(list, lit, true);
	CHECK(a[2] == (0xfeed0000ull | 0x3f000000u) && a[0] == kFog && a[1] == kFog);
	const auto b = Bound(list, other, true);
	CHECK(b == other.slots); // the guest image and its other readers are untouched
	const auto c = Bound(list, lit, false);
	CHECK(c == lit.slots); // gate closed: the T#'s image again
}

float Unorm8(uint32_t word_bits) {
	// A unorm8 channel cleared from float bits: round(clamp(f) * 255) / 255.
	float f = 0.0f;
	std::memcpy(&f, &word_bits, sizeof(f));
	f = f < 0.0f ? 0.0f : (f > 1.0f ? 1.0f : f);
	return std::round(f * 255.0f) / 255.0f;
}

// One colour channel of an L1 SH read as the sixpoint-light programs do it: the L1 direction is
// normalised with rsqrt(|L1|^2) (no guard), irradiance toward n = L0 * pi/4 + |L1| * dot(dir, n) *
// pi/3 (a model of the shape; the constants are the programs' pi/4 and pi/3).
float ShChannel(const float (&t)[4], const float (&n)[3]) {
	const float len2 = t[0] * t[0] + t[1] * t[1] + t[2] * t[2];
	const float inv  = 1.0f / std::sqrt(len2); // rsqrt: +inf at zero
	const float dir[3] {t[0] * inv, t[1] * inv, t[2] * inv};
	const float len = std::sqrt(len2);
	return 0.785398185f * t[3] +
	       1.04719758f * len * (dir[0] * n[0] + dir[1] * n[1] + dir[2] * n[2]);
}

void ShModelChecks() {
	const float up[3] {0, 1, 0}, side[3] {1, 0, 0}, down[3] {0, -1, 0};
	// The placeholder reads zero: NaN for every normal (SH read), zero ambient (irradiance read).
	const float zero[4] {0, 0, 0, 0};
	CHECK(std::isnan(ShChannel(zero, up)) && std::isnan(ShChannel(zero, side)));
	// Stand-in words for a unorm8 texel: L1 = (0, 1/255, 0), L0 = 0.5.
	const float t[4] {Unorm8(0x00000000u), Unorm8(0x3b808081u), Unorm8(0x00000000u),
	                  Unorm8(0x3f000000u)};
	CHECK(t[1] > 0.0f && t[1] < 0.01f && std::fabs(t[3] - 128.0f / 255.0f) < 1e-6f);
	const float a = ShChannel(t, up), b = ShChannel(t, side), c = ShChannel(t, down);
	CHECK(std::isfinite(a) && std::isfinite(b) && std::isfinite(c));
	CHECK(a > 0.0f && b > 0.0f && c > 0.0f);
	CHECK(std::fabs(a - c) / b < 0.03f); // within 3 % between up and down
	// Irradiance read (RGB as is): grey words give that grey.
	CHECK(std::fabs(Unorm8(0x3e800000u) - 64.0f / 255.0f) < 1e-6f);
}

// revB: KYTY_PS_INPUT_STANDIN_ONLY fails closed. Unset / empty: no filter (0); a hex address with or
// without 0x: that address; junk, trailing characters, a sign or 0: an address no T# base has, so
// the plan takes no entry (before, strtoull gave 0 = no filter = every listed binding replaced).
void OnlyParseChecks() {
	CHECK(MetaReadState::ParsePsStandInOnly(nullptr) == 0);
	CHECK(MetaReadState::ParsePsStandInOnly("") == 0);
	CHECK(MetaReadState::ParsePsStandInOnly("0x4000aa0000") == 0x4000aa0000ull);
	CHECK(MetaReadState::ParsePsStandInOnly("4000AA0000") == 0x4000aa0000ull);
	for (const char* bad: {"zz", "x4000aa0000", "0x4000aa0000 ", "4000aa0000,", "0", "0x0", "-1", "g1"}) {
		CHECK(MetaReadState::ParsePsStandInOnly(bad) == MetaReadState::PsStandInOnlyNone);
	}
	const auto            list = MetaReadState::ParsePsInputStandIn("1111222233334444:4:2,1111222233334444:8:9");
	std::vector<uint64_t> bases(9, 0x4000aa0000ull);
	CHECK(Plan(list, kPsA, 9, 9, 0, false, MetaReadState::ParsePsStandInOnly("junk"), &bases).empty());
	CHECK(Plan(list, kPsA, 9, 9, 0, false, MetaReadState::ParsePsStandInOnly("0x4000aa0000"), &bases).size() == 2);
	CHECK(Plan(list, kPsA, 9, 9, 0, false, MetaReadState::ParsePsStandInOnly(nullptr), &bases).size() == 2);
}

// revB: the stand-in's shape. A 1-level, 1-layer, 1-sample image stands for a binding only when the
// view fits it: never a cube view, a multisampled binding or Dynamic mips of more than one level;
// the binding's view is cut to the stand-in's only level and layer, with no minimum LOD (the T#'s
// levels / layers / min LOD would make Image::FindView exit on a 1x1 image).
struct FakeView {
	uint32_t base_level = 3, level_count = 9, base_layer = 2, layer_count = 6, min_lod = 0x180;
	uint32_t type = 7, format = 37; // untouched
};
void ShapeChecks() {
	using MetaReadState::PsStandInShape;
	CHECK(MetaReadState::PsStandInShapeFits(PsStandInShape {}));
	CHECK(MetaReadState::PsStandInShapeFits(PsStandInShape {false, 1, 1}));
	CHECK(MetaReadState::PsStandInShapeFits(PsStandInShape {false, 0, 0}));
	CHECK(!MetaReadState::PsStandInShapeFits(PsStandInShape {true, 1, 0}));
	CHECK(!MetaReadState::PsStandInShapeFits(PsStandInShape {false, 4, 0}));
	CHECK(!MetaReadState::PsStandInShapeFits(PsStandInShape {false, 1, 2}));
	FakeView view;
	MetaReadState::PsStandInView(view);
	CHECK(view.base_level == 0 && view.level_count == 1 && view.base_layer == 0 && view.layer_count == 1 &&
	      view.min_lod == 0);
	CHECK(view.type == 7 && view.format == 37);
}

} // namespace

int main() {
	ParseChecks();
	PlanChecks();
	ModelChecks();
	ShModelChecks();
	OnlyParseChecks();
	ShapeChecks();
	std::printf("ps_input_fill_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
