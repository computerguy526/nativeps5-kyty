// nps5 rylight5: unit tests of KYTY_HTILE_SLICE_CLEAR (TextureCache::ClearMetaRange's decisions,
// renderer/cache/htileSliceClear.h) on synthetic data, no GPU. CMake target:
// htile_slice_clear_tests.
//
//  1. The switch parser and the per-layer HTILE size learnt from a binding.
//  2. AtBase / Inside decisions: whole layers only, inside the HTILE only.
//  3. ClearRange over a map of entries (the function TextureCache runs under its lock): a model of a
//     layered shadow array whose layers are cleared one at a time by a fill of that layer's HTILE
//     bytes and then drawn (a draw into a layer takes its clear state). Mutants: "a fill inside the
//     HTILE is not seen" (the behaviour with the switch off) and "a clear at the base clears every
//     layer" must both be caught.
#include "graphics/host_gpu/renderer/cache/htileSliceClear.h"

#include <bitset>
#include <cstdint>
#include <cstdio>
#include <map>

using namespace Libs::Graphics;
using HtileSliceClear::AtBase;
using HtileSliceClear::ClearRange;
using HtileSliceClear::Inside;
using HtileSliceClear::Kind;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                          \
	do {                                                                  \
		g_checks++;                                                       \
		if (!(c)) {                                                       \
			g_failed++;                                                   \
			std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);     \
		}                                                                 \
	} while (0)

namespace {

// Synthetic layout (no title's): an 8-layer array, 0x10000 HTILE bytes per layer, and neighbours.
constexpr uint64_t kBase   = 0x5000000000ull;
constexpr uint64_t kSlice  = 0x10000ull;
constexpr uint32_t kLayers = 8;
constexpr uint64_t kCmask  = kBase + 0x200000ull; // a colour metadata entry above
constexpr uint64_t kSingle = kBase - 0x40000ull;  // a single-layer HTILE below
constexpr uint64_t kUnknown = kBase + 0x400000ull; // a layered HTILE never bound with all layers

enum class Type : uint8_t { CMask, FMask, HTile };
struct Meta {
	Type              type       = Type::HTile;
	std::bitset<8192> clear_mask;
	uint64_t          slice_size = 0;
	uint32_t          layers     = 0;
};
using Metas = std::map<uint64_t, Meta>;

const auto kIsHtile = [](const Meta& m) { return m.type == Type::HTile; };

Metas Scene() {
	Metas m;
	m[kBase]    = {Type::HTile, {}, kSlice, kLayers};
	m[kCmask]   = {Type::CMask, {}, 0, 0};
	m[kSingle]  = {Type::HTile, {}, 0, 0};
	m[kUnknown] = {Type::HTile, {}, 0, 0};
	return m;
}

uint32_t Low(const Meta& m) {
	uint32_t bits = 0;
	for (uint32_t i = 0; i < 32; i++) {
		bits |= m.clear_mask.test(i) ? 1u << i : 0u;
	}
	return bits;
}

void SwitchChecks() {
	using HtileSliceClear::Enabled;
	using HtileSliceClear::SliceSizeFromBinding;
	CHECK(!Enabled(nullptr));
	CHECK(!Enabled(""));
	CHECK(!Enabled("0"));
	CHECK(!Enabled("on"));
	CHECK(Enabled("1"));
	// Per-layer size: only from a binding of all the image's layers at its address.
	CHECK(SliceSizeFromBinding(8, 8, true, 0x80000) == 0x10000);
	CHECK(SliceSizeFromBinding(4, 4, true, 0x40000) == 0x10000);
	CHECK(SliceSizeFromBinding(1, 1, true, 0x10000) == 0);  // not layered
	CHECK(SliceSizeFromBinding(1, 8, true, 0x10000) == 0);  // one slice of the array bound
	CHECK(SliceSizeFromBinding(8, 8, false, 0x80000) == 0); // another image's address
	CHECK(SliceSizeFromBinding(8, 8, true, 0x80004) == 0);  // not a multiple
	CHECK(SliceSizeFromBinding(8, 8, true, 0) == 0);
	CHECK(SliceSizeFromBinding(0, 0, true, 0x80000) == 0);
}

void DecisionChecks() {
	// At the base.
	{
		const auto d = AtBase(true, kSlice, kLayers, kSlice);
		CHECK(d.kind == Kind::Layers && d.first == 0 && d.count == 1 && d.at_base);
	}
	{
		const auto d = AtBase(true, kSlice, kLayers, 3 * kSlice);
		CHECK(d.kind == Kind::Layers && d.first == 0 && d.count == 3 && d.at_base);
	}
	CHECK(AtBase(true, kSlice, kLayers, kLayers * kSlice).kind == Kind::All);      // whole HTILE
	CHECK(AtBase(true, kSlice, kLayers, 2 * kLayers * kSlice).kind == Kind::All);  // larger
	CHECK(AtBase(true, kSlice, kLayers, kSlice / 2).kind == Kind::All);            // part of a layer
	CHECK(AtBase(true, kSlice, kLayers, 0).kind == Kind::All);                     // size not known
	CHECK(AtBase(true, 0, 0, kSlice).kind == Kind::All);                           // layers not known
	CHECK(AtBase(true, kSlice, 1, kSlice).kind == Kind::All);                      // single layer
	CHECK(AtBase(false, kSlice, kLayers, kSlice).kind == Kind::All);               // CMASK entry
	CHECK(AtBase(false, kSlice, kLayers, kSlice).at_base);
	// Inside.
	{
		const auto d = Inside(true, kSlice, kLayers, 6 * kSlice, kSlice);
		CHECK(d.kind == Kind::Layers && d.first == 6 && d.count == 1 && !d.at_base);
	}
	{
		const auto d = Inside(true, kSlice, kLayers, 5 * kSlice, 3 * kSlice); // up to the end
		CHECK(d.kind == Kind::Layers && d.first == 5 && d.count == 3);
	}
	CHECK(Inside(true, kSlice, kLayers, 5 * kSlice, 4 * kSlice).kind == Kind::None);  // past the end
	CHECK(Inside(true, kSlice, kLayers, kLayers * kSlice, kSlice).kind == Kind::None); // after it
	CHECK(Inside(true, kSlice, kLayers, 6 * kSlice + 16, kSlice).kind == Kind::None);  // off boundary
	CHECK(Inside(true, kSlice, kLayers, 6 * kSlice, kSlice - 16).kind == Kind::None);  // part of a layer
	CHECK(Inside(true, kSlice, kLayers, 6 * kSlice, 0).kind == Kind::None);
	CHECK(Inside(true, kSlice, kLayers, 0, kSlice).kind == Kind::None);       // base is AtBase's
	CHECK(Inside(true, 0, kLayers, 6 * kSlice, kSlice).kind == Kind::None);   // layer size not known
	CHECK(Inside(true, kSlice, 1, 0x1000, kSlice).kind == Kind::None);        // single layer
	CHECK(Inside(false, kSlice, kLayers, 6 * kSlice, kSlice).kind == Kind::None); // not an HTILE
}

void MapChecks() {
	// A fill of layer 6's HTILE bytes: layer 6 only, not consumed.
	{
		auto       m = Scene();
		const auto o = ClearRange(m, kBase + 6 * kSlice, kSlice, kIsHtile);
		CHECK(o.decision.kind == Kind::Layers && !o.decision.at_base && o.base == kBase &&
		      o.layers == kLayers);
		CHECK(Low(m[kBase]) == 1u << 6);
		CHECK(m[kCmask].clear_mask.none() && m[kSingle].clear_mask.none());
	}
	// Layers 2..4 in one fill.
	{
		auto       m = Scene();
		const auto o = ClearRange(m, kBase + 2 * kSlice, 3 * kSlice, kIsHtile);
		CHECK(o.decision.first == 2 && o.decision.count == 3);
		CHECK(Low(m[kBase]) == 0x1cu && m[kBase].clear_mask.count() == 3);
	}
	// At the base: one layer's bytes = layer 0 only; the whole HTILE = every layer; consumed.
	{
		auto       m = Scene();
		const auto o = ClearRange(m, kBase, kSlice, kIsHtile);
		CHECK(o.decision.at_base && o.decision.kind == Kind::Layers);
		CHECK(Low(m[kBase]) == 1u && m[kBase].clear_mask.count() == 1);
		const auto all = ClearRange(m, kBase, kLayers * kSlice, kIsHtile);
		CHECK(all.decision.at_base && all.decision.kind == Kind::All);
		CHECK(m[kBase].clear_mask.all());
	}
	// Entries with no layer size: the base clears everything (ClearMeta), inside is no clear.
	{
		auto m = Scene();
		CHECK(ClearRange(m, kUnknown, kSlice, kIsHtile).decision.kind == Kind::All);
		CHECK(m[kUnknown].clear_mask.all());
		CHECK(ClearRange(m, kSingle + 0x1000, 0x1000, kIsHtile).decision.kind == Kind::None);
		CHECK(m[kSingle].clear_mask.none());
		CHECK(ClearRange(m, kCmask, 0x4000, kIsHtile).decision.kind == Kind::All); // colour metadata
		CHECK(m[kCmask].clear_mask.all());
		CHECK(ClearRange(m, kCmask + 0x1000, 0x1000, kIsHtile).decision.kind == Kind::None);
	}
	// No entry below, between entries, after the HTILE's end, off a boundary: nothing changes.
	{
		auto m = Scene();
		CHECK(ClearRange(m, kSingle - 0x1000, kSlice, kIsHtile).decision.kind == Kind::None);
		CHECK(ClearRange(m, kBase + kLayers * kSlice, kSlice, kIsHtile).decision.kind == Kind::None);
		CHECK(ClearRange(m, kBase + 6 * kSlice + 4, kSlice, kIsHtile).decision.kind == Kind::None);
		CHECK(ClearRange(m, kBase + 7 * kSlice, 2 * kSlice, kIsHtile).decision.kind == Kind::None);
		for (const auto& [address, meta] : m) {
			(void)address;
			CHECK(meta.clear_mask.none());
		}
		Metas empty;
		CHECK(ClearRange(empty, kBase, kSlice, kIsHtile).decision.kind == Kind::None);
	}
	// A layer index past the mask is not set (and nothing is written out of bounds).
	{
		Metas m;
		m[kBase] = {Type::HTile, {}, 16, 16384};
		const auto o = ClearRange(m, kBase + 16 * 8190, 16 * 4, kIsHtile);
		CHECK(o.decision.kind == Kind::Layers && o.decision.first == 8190 && o.decision.count == 4);
		CHECK(m[kBase].clear_mask.count() == 2 && m[kBase].clear_mask.test(8191));
	}
}

// The shadow-array model: per update the game fills the HTILE bytes of the layers it refreshes and
// draws into them with no clear draw; a draw into a layer whose clear bit is set starts from the
// clear value (and takes the bit), otherwise it keeps what the layer held (depth test GEQUAL:
// the layer keeps the maximum). `rule` 0 = ClearRange, 1 = mutant "inside fills are not seen",
// 2 = mutant "a fill at the base clears every layer".
struct Shadow {
	Metas    metas = Scene();
	uint32_t depth[kLayers] {};
	int      rule = 0;

	void Fill(uint64_t address, uint64_t size) {
		if (rule == 1) {
			if (const auto f = metas.find(address); f != metas.end()) {
				f->second.clear_mask.set();
			}
			return;
		}
		if (rule == 2 && metas.find(address) != metas.end()) {
			metas[address].clear_mask.set();
			return;
		}
		(void)ClearRange(metas, address, size, kIsHtile);
	}
	void Draw(uint32_t layer, uint32_t value) {
		auto& meta = metas[kBase];
		if (meta.clear_mask.test(layer)) {
			depth[layer] = 0;
			meta.clear_mask.reset(layer);
		}
		depth[layer] = depth[layer] > value ? depth[layer] : value;
	}
};

void ShadowChecks(int rule, bool expect_right) {
	Shadow s;
	s.rule = rule;
	// Every layer drawn once with a near caster.
	for (uint32_t l = 0; l < kLayers; l++) {
		s.Draw(l, 90);
	}
	// Layers 0 and 6 are refreshed (fill + draw) with a caster that moved away; the others are not
	// touched and must keep their contents.
	s.Fill(kBase, kSlice);
	s.Draw(0, 40);
	s.Fill(kBase + 6 * kSlice, kSlice);
	s.Draw(6, 30);
	// Layer 3 is drawn without a fill: it accumulates.
	s.Draw(3, 20);
	bool right = s.depth[0] == 40 && s.depth[6] == 30 && s.depth[3] == 90;
	for (const uint32_t l : {1u, 2u, 4u, 5u, 7u}) {
		right = right && s.depth[l] == 90;
	}
	// A later draw into an untouched layer must not find a stale clear bit.
	s.Draw(5, 10);
	right = right && s.depth[5] == 90;
	CHECK(right == expect_right);
}

} // namespace

int main() {
	SwitchChecks();
	DecisionChecks();
	MapChecks();
	ShadowChecks(0, true);
	ShadowChecks(1, false); // mutant: the layer-6 fill is not seen (switch off)
	ShadowChecks(2, false); // mutant: the base fill clears all layers
	std::printf("htile_slice_clear_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
