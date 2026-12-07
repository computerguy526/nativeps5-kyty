// nps5 layerclr: unit tests of KYTY_CMASK_FILL_CLEAR (TextureCache::MaterializeCmaskClear's aliased
// slice decision, BufferCache::TakeKnownFill, UpdateComputeMetaClears' kept fill;
// renderer/cache/cmaskFillClear.h) on synthetic data, no GPU. CMake target: cmask_fill_clear_tests.
//
//  1. The switch parser, the outcome per covering word, the take rule, the registry / keep rules
//     and the slice byte ranges of layered targets.
//  2. FillTable (the model of BufferCache's recorded fills): cover, partial, mixed, split by a
//     write, the 64-entry cap, take.
//  3. A frame model: a half-resolution colour layer whose CMASK lies inside another image's memory
//     (aliased) and whose host image starts with foreign texels (an older surface of the same
//     memory). Each frame the game fills the layer's CMASK with the cleared word, draws sprites in
//     two draws (two binds), and a composite reads the layer. Right = the layer holds exactly the
//     clear colour plus the sprites of this frame, in every frame. Partial fills, other words and a
//     write between fill and bind must not clear. Mutants: switch off, no consumption, partial
//     fills accepted, word ignored, write not seen; each must be caught.
#include "graphics/host_gpu/renderer/cache/cmaskFillClear.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string_view>

using namespace Libs::Graphics;
using CmaskFillClear::AliasedSlice;
using CmaskFillClear::FillTable;
using CmaskFillClear::Outcome;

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

// Synthetic layout (no title's): a layer's CMASK of 0x1000 bytes and its neighbourhood.
constexpr uint64_t kCmask     = 0x6000400000ull;
constexpr uint64_t kCmaskSize = 0x1000ull;

void SwitchChecks() {
	using CmaskFillClear::Enabled;
	CHECK(!Enabled(nullptr));
	CHECK(!Enabled(""));
	CHECK(!Enabled("0"));
	CHECK(!Enabled("on"));
	CHECK(!Enabled("yes"));
	CHECK(Enabled("1"));
}

void DecisionChecks() {
	using CmaskFillClear::ClearedWord;
	using CmaskFillClear::Name;
	using CmaskFillClear::Takes;
	CHECK(ClearedWord == 0u);
	// Switch off: whatever was filled, the slice stays refused.
	CHECK(AliasedSlice(false, std::nullopt) == Outcome::Refused);
	CHECK(AliasedSlice(false, 0u) == Outcome::Refused);
	CHECK(AliasedSlice(false, 0xffffffffu) == Outcome::Refused);
	// Switch on.
	CHECK(AliasedSlice(true, std::nullopt) == Outcome::NoFill);
	CHECK(AliasedSlice(true, 0u) == Outcome::Clear);
	CHECK(AliasedSlice(true, 0xffffffffu) == Outcome::NotCleared);
	CHECK(AliasedSlice(true, 0x11111111u) == Outcome::NotCleared);
	CHECK(AliasedSlice(true, 0x00000001u) == Outcome::NotCleared);
	CHECK(AliasedSlice(true, 0xf0000000u) == Outcome::NotCleared);
	// Take only the wanted word over the whole range.
	CHECK(Takes(0u, 0u));
	CHECK(!Takes(std::nullopt, 0u));
	CHECK(!Takes(0xffffffffu, 0u));
	CHECK(Takes(0xffffffffu, 0xffffffffu));
	// Names (log lines).
	CHECK(std::string_view(Name(Outcome::Clear)) == "clear");
	CHECK(std::string_view(Name(Outcome::NoFill)) == "no-fill");
	CHECK(std::string_view(Name(Outcome::NotCleared)) == "not-cleared");
	CHECK(std::string_view(Name(Outcome::Refused)) == "refused");
	// MetadataNoop: provable only without the switch.
	CHECK(CmaskFillClear::AliasedSliceProvable(false));
	CHECK(!CmaskFillClear::AliasedSliceProvable(true));
	// Colour metadata registry and the kept fill dispatch: KYTY_CMASK_MSAA or this switch.
	using CmaskFillClear::KeepsFillDispatch;
	using CmaskFillClear::RegistersColorMeta;
	CHECK(!RegistersColorMeta(false, false, true));
	CHECK(RegistersColorMeta(true, false, true));
	CHECK(RegistersColorMeta(false, true, true));
	CHECK(!RegistersColorMeta(false, true, false));
	CHECK(!KeepsFillDispatch(false, false, true, true));
	CHECK(KeepsFillDispatch(true, false, true, true));
	CHECK(KeepsFillDispatch(false, true, true, true));
	CHECK(!KeepsFillDispatch(false, true, false, true)); // no clear recorded: runs anyway
	CHECK(!KeepsFillDispatch(false, true, true, false)); // a plain HTILE clear stays consumed
	// Slice bytes of a layered CMASK.
	using CmaskFillClear::Slice;
	const auto s0 = Slice(kCmask, 4 * kCmaskSize, 4, 0, 0);
	CHECK(s0.address == kCmask && s0.size == kCmaskSize);
	const auto s3 = Slice(kCmask, 4 * kCmaskSize, 4, 1, 2);
	CHECK(s3.address == kCmask + 3 * kCmaskSize && s3.size == kCmaskSize);
	CHECK(Slice(kCmask, 4 * kCmaskSize, 4, 2, 2).size == 0); // past the last layer
	CHECK(Slice(kCmask, 3 * kCmaskSize + 2, 4, 0, 0).size == 0); // does not divide
	CHECK(Slice(kCmask, kCmaskSize, 0, 0, 0).size == 0);
	const auto single = Slice(kCmask, kCmaskSize, 1, 0, 0);
	CHECK(single.address == kCmask && single.size == kCmaskSize);
}

void TableChecks() {
	FillTable t;
	CHECK(!t.Covering(kCmask, kCmaskSize));
	// One exact fill.
	t.Record(kCmask, kCmaskSize, 0);
	CHECK(t.Covering(kCmask, kCmaskSize) == 0u);
	// A larger fill around it covers it too.
	FillTable big;
	big.Record(kCmask - 0x10000, 0x40000, 0);
	CHECK(big.Covering(kCmask, kCmaskSize) == 0u);
	// Partial: only half of the CMASK.
	FillTable half;
	half.Record(kCmask, kCmaskSize / 2, 0);
	CHECK(!half.Covering(kCmask, kCmaskSize));
	CHECK(half.Covering(kCmask, kCmaskSize / 2) == 0u);
	// Two adjacent halves with the same word cover it; with different words they do not.
	FillTable two;
	two.Record(kCmask, kCmaskSize / 2, 0);
	two.Record(kCmask + kCmaskSize / 2, kCmaskSize / 2, 0);
	CHECK(two.Covering(kCmask, kCmaskSize) == 0u);
	FillTable mixed;
	mixed.Record(kCmask, kCmaskSize / 2, 0);
	mixed.Record(kCmask + kCmaskSize / 2, kCmaskSize / 2, 0xffffffffu);
	CHECK(!mixed.Covering(kCmask, kCmaskSize));
	// A later fill with another word replaces the overlapped part.
	FillTable over;
	over.Record(kCmask, kCmaskSize, 0);
	over.Record(kCmask + 0x100, 0x100, 0xffffffffu);
	CHECK(!over.Covering(kCmask, kCmaskSize));
	over.Record(kCmask, kCmaskSize, 0);
	CHECK(over.Covering(kCmask, kCmaskSize) == 0u);
	// A write inside splits the fill: not covered any more, the outside parts stay.
	FillTable split;
	split.Record(kCmask, kCmaskSize, 0);
	split.Forget(kCmask + 0x200, 4);
	CHECK(!split.Covering(kCmask, kCmaskSize));
	CHECK(split.Covering(kCmask, 0x200) == 0u);
	CHECK(split.Covering(kCmask + 0x204, kCmaskSize - 0x204) == 0u);
	// The cap: the oldest of 65 fills is dropped.
	FillTable cap;
	cap.Record(kCmask, kCmaskSize, 0);
	for (uint64_t i = 1; i <= 64; i++) {
		cap.Record(kCmask + i * 0x10000, 0x100, 0);
	}
	CHECK(cap.fills.size() == 64);
	CHECK(!cap.Covering(kCmask, kCmaskSize));
	// Take: the wanted word over all of the range is forgotten, anything else stays.
	FillTable take;
	take.Record(kCmask - 0x1000, 0x3000, 0);
	CHECK(take.Take(kCmask, kCmaskSize, 0) == 0u);
	CHECK(!take.Covering(kCmask, kCmaskSize));
	CHECK(take.Covering(kCmask - 0x1000, 0x1000) == 0u); // the rest of the fill stays
	CHECK(take.Covering(kCmask + kCmaskSize, 0x1000) == 0u);
	CHECK(!take.Take(kCmask, kCmaskSize, 0)); // consumed
	FillTable keep;
	keep.Record(kCmask, kCmaskSize, 0xffffffffu);
	CHECK(keep.Take(kCmask, kCmaskSize, 0) == 0xffffffffu);
	CHECK(keep.Covering(kCmask, kCmaskSize) == 0xffffffffu); // not taken
	CHECK(!keep.Take(kCmask, 0, 0));
}

// The frame model. Texel values: 0 = the clear colour, 7 = a sprite texel, 0x55 = a foreign texel
// (the older surface of the same memory, what the host image holds when never cleared).
constexpr uint32_t kTexels  = 64;
constexpr uint8_t  kClear   = 0;
constexpr uint8_t  kSprite  = 7;
constexpr uint8_t  kForeign = 0x55;

struct Rules {
	bool enabled         = true;
	bool consume         = true;  // mutant false: TakeKnownFill never forgets
	bool accept_partial  = false; // mutant true: any overlapping fill counts
	bool ignore_word     = false; // mutant true: every word counts as cleared
	bool see_writes      = true;  // mutant false: a write between fill and bind is not seen
};

struct Layer {
	Rules                         rules;
	FillTable                     fills;
	std::array<uint8_t, kTexels>  image {};
	uint32_t                      clears = 0;

	Layer() { image.fill(kForeign); }

	// The game's CMASK fill (a uniform-fill dispatch, recorded as a known fill).
	void Fill(uint64_t address, uint64_t size, uint32_t word) { fills.Record(address, size, word); }
	// Another write over the CMASK bytes (a CP write, a buffer copy): the buffer cache forgets.
	void Write(uint64_t address, uint64_t size) {
		if (rules.see_writes) {
			fills.Forget(address, size);
		}
	}
	// The render-target bind of the layer (its CMASK bytes are aliased): the decision of
	// MaterializeCmaskClear with the switch.
	Outcome Bind() {
		std::optional<uint32_t> covering = fills.Covering(kCmask, kCmaskSize);
		if (rules.accept_partial && !covering) {
			for (const auto& f: fills.fills) {
				if (f.address < kCmask + kCmaskSize && kCmask < f.address + f.size) {
					covering = f.value;
				}
			}
		}
		if (rules.ignore_word && covering) {
			covering = CmaskFillClear::ClearedWord;
		}
		const auto outcome = AliasedSlice(rules.enabled, covering);
		if (outcome == Outcome::Clear) {
			image.fill(kClear);
			clears++;
			if (rules.consume) {
				(void)fills.Take(kCmask, kCmaskSize, CmaskFillClear::ClearedWord);
			}
		}
		return outcome;
	}
	void Draw(uint32_t first, uint32_t count) {
		for (uint32_t i = first; i < first + count && i < kTexels; i++) {
			image[i] = kSprite;
		}
	}
	// What the composite shows: exactly the clear colour plus this frame's sprites.
	[[nodiscard]] bool Right(uint32_t first_a, uint32_t count_a, uint32_t first_b,
	                         uint32_t count_b) const {
		for (uint32_t i = 0; i < kTexels; i++) {
			const bool sprite = (i >= first_a && i < first_a + count_a) ||
			                    (i >= first_b && i < first_b + count_b);
			if (image[i] != (sprite ? kSprite : kClear)) {
				return false;
			}
		}
		return true;
	}
};

// One frame: fill (if any), two sprite draws (two binds), composite check.
bool Frame(Layer& layer, bool fill, uint32_t a, uint32_t b) {
	if (fill) {
		layer.Fill(kCmask, kCmaskSize, CmaskFillClear::ClearedWord);
	}
	(void)layer.Bind();
	layer.Draw(a, 4);
	(void)layer.Bind();
	layer.Draw(b, 4);
	return layer.Right(a, 4, b, 4);
}

// The game's frames: every frame a full cleared fill, sprites moving.
bool GameFrames(const Rules& rules) {
	Layer layer;
	layer.rules = rules;
	bool right  = true;
	for (uint32_t frame = 0; frame < 6; frame++) {
		right = Frame(layer, true, (frame * 5) % 40, 40 + frame % 8) && right;
	}
	return right && layer.clears == 6;
}

// Sequences that must NOT clear.
bool NoClearSequences(const Rules& rules) {
	bool ok = true;
	{
		// Half of the CMASK filled: the other tiles keep their state, no whole-slice clear.
		Layer l;
		l.rules = rules;
		l.Fill(kCmask, kCmaskSize / 2, 0);
		ok = ok && l.Bind() != Outcome::Clear && l.image[0] == kForeign;
	}
	{
		// Filled with the expanded word: nothing to clear.
		Layer l;
		l.rules = rules;
		l.Fill(kCmask, kCmaskSize, 0xffffffffu);
		ok = ok && l.Bind() == Outcome::NotCleared && l.image[0] == kForeign;
	}
	{
		// Filled, then something else wrote part of the CMASK before the bind.
		Layer l;
		l.rules = rules;
		l.Fill(kCmask, kCmaskSize, 0);
		l.Write(kCmask + 0x800, 0x10);
		ok = ok && l.Bind() == Outcome::NoFill && l.image[0] == kForeign;
	}
	{
		// A frame that does not fill keeps last frame's picture (the game's own choice).
		Layer l;
		l.rules = rules;
		ok = ok && Frame(l, true, 0, 10);
		(void)l.Bind();
		ok = ok && l.image[0] == kSprite && l.image[10] == kSprite && l.clears == 1;
	}
	{
		// A fill elsewhere (another target's CMASK) does not clear this one.
		Layer l;
		l.rules = rules;
		l.Fill(kCmask + 0x10000, kCmaskSize, 0);
		ok = ok && l.Bind() == Outcome::NoFill && l.image[0] == kForeign;
	}
	return ok;
}

void ModelChecks() {
	const Rules right {};
	CHECK(GameFrames(right));
	CHECK(NoClearSequences(right));

	Rules off = right;
	off.enabled = false;
	CHECK(!GameFrames(off)); // mutant: switch off = the foreign texels stay (the bug)

	Rules no_consume = right;
	no_consume.consume = false;
	CHECK(!GameFrames(no_consume)); // mutant: the second bind wipes the first draw

	Rules partial = right;
	partial.accept_partial = true;
	CHECK(GameFrames(partial));
	CHECK(!NoClearSequences(partial)); // mutant: a half fill clears the whole slice

	Rules word = right;
	word.ignore_word = true;
	CHECK(GameFrames(word));
	CHECK(!NoClearSequences(word)); // mutant: the expanded word clears

	Rules blind = right;
	blind.see_writes = false;
	CHECK(GameFrames(blind));
	CHECK(!NoClearSequences(blind)); // mutant: a write between fill and bind is not seen
}

} // namespace

int main() {
	SwitchChecks();
	DecisionChecks();
	TableChecks();
	ModelChecks();
	std::printf("cmask_fill_clear_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
