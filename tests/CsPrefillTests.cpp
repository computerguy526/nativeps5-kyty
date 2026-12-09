// nps5 rylight: unit tests of KYTY_CS_PREFILL (renderer/metaReadState.h) on synthetic data, no
// GPU. CMake target: cs_prefill_tests.
//
//  1. The list parser: items, duplicates, bad hex, empty = off.
//  1b. Stage 1b: which listed bindings are substituted, and a model of the substitution (the bound
//     descriptor moves to the word's scratch buffer with its range and adjustment kept): every
//     in-range read returns the word, and no image over the range changes state, no guest byte
//     changes and no known fill is recorded. Mutant: stage 1's guest fill must be caught.
//  KYTY_CS_INPUT_ZERO parser and decision model.
//  KYTY_ALIAS_WRITE_SUPERSEDES / KYTY_META_DROP_COVERED decisions, and a model of the scene-colour
//     alias pair (storage record written by lighting, target record with pending buffer bytes).
#include "graphics/host_gpu/renderer/metaReadState.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

using namespace Libs::Graphics;
using MetaReadState::PrefillList;
using MetaReadState::PrefillSkip;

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

// Synthetic shader hashes and words (no title's).
constexpr uint64_t kHashA = 0x1234abcd5678ef01ull;
constexpr uint64_t kHashB = 0x00000000000000b2ull;

void ParseChecks() {
	// Off.
	CHECK(!PrefillList::Parse(nullptr).Active());
	CHECK(!PrefillList::Parse("").Active());
	CHECK(!PrefillList::Parse("0").Active());
	CHECK(!PrefillList::Parse("  ").Active());
	CHECK(PrefillList::Parse("0").rejected == 0);

	// One item.
	{
		const auto list = PrefillList::Parse("1234abcd5678ef01:0:fffc000f");
		CHECK(list.Active() && list.entries.size() == 1 && list.rejected == 0);
		CHECK(list.entries[0].hash == kHashA && list.entries[0].buffer == 0 &&
		      list.entries[0].word == 0xfffc000fu);
		CHECK(list.Lists(kHashA) && !list.Lists(kHashB));
		CHECK(list.Find(kHashA, 0) != nullptr && list.Find(kHashA, 1) == nullptr);
	}
	// Two items, 0x prefixes, upper case, spaces, a short hash, an empty item and a trailing comma.
	{
		const auto list = PrefillList::Parse(" 0x1234ABCD5678EF01 : 3 : 0xFFFFFFFF ,, b2:12:0 ,");
		CHECK(list.entries.size() == 2 && list.rejected == 0);
		CHECK(list.entries[0].hash == kHashA && list.entries[0].buffer == 3 &&
		      list.entries[0].word == 0xffffffffu);
		CHECK(list.entries[1].hash == kHashB && list.entries[1].buffer == 12 &&
		      list.entries[1].word == 0u);
		CHECK(list.Find(kHashB, 12)->word == 0u);
	}
	// Duplicates: the same (hash, index) twice keeps the first; another index of the same
	// program is a second entry.
	{
		const auto list = PrefillList::Parse("b2:0:11111111,b2:0:22222222,b2:1:33333333");
		CHECK(list.entries.size() == 2 && list.rejected == 1);
		CHECK(list.Find(kHashB, 0)->word == 0x11111111u);
		CHECK(list.Find(kHashB, 1)->word == 0x33333333u);
	}
	// Bad items are rejected one by one; the good ones stay.
	const char* bad[] = {
	    "12g4:0:1",              // bad hex in the hash
	    "b2:0:fffffffff",        // word of 9 digits
	    "b2:0:fffz",             // bad hex in the word
	    "11112222333344445:0:1", // hash of 17 digits
	    "0:0:1",                 // hash 0
	    "b2::1",                 // empty index
	    ":0:1",                  // empty hash
	    "b2:0:",                 // empty word
	    "b2:0",                  // two fields
	    "b2:0:1:2:3",            // five fields (the fourth is the byte size, nps5 rylight5)
	    "b2:0:1:0",              // size 0
	    "b2:1024:1",             // index too large
	    "b2:x:1",                // index not decimal
	    "b2:-1:1",               // negative index
	    "0x:0:1",                // prefix only
	};
	for (const char* item: bad) {
		const auto list = PrefillList::Parse(item);
		CHECK(!list.Active() && list.rejected == 1);
	}
	{
		const auto list = PrefillList::Parse("12g4:0:1,b2:2:ffff0000,b2:0:fffffffff");
		CHECK(list.entries.size() == 1 && list.rejected == 2);
		CHECK(list.Find(kHashB, 2) != nullptr && list.Find(kHashB, 2)->word == 0xffff0000u);
	}
	// The largest values.
	{
		const auto list = PrefillList::Parse("ffffffffffffffff:1023:ffffffff");
		CHECK(list.entries.size() == 1 && list.entries[0].hash == UINT64_MAX &&
		      list.entries[0].buffer == 1023 && list.entries[0].word == UINT32_MAX);
	}
}

void DecisionChecks() {
	using MetaReadState::PrefillDecision;
	CHECK(PrefillDecision(true, false, 0x12000) == PrefillSkip::None);
	// The program writes or uses atomics on it: its own data, never substituted.
	CHECK(PrefillDecision(true, true, 0x1000) == PrefillSkip::Written);
	CHECK(PrefillDecision(false, true, 0x1000) == PrefillSkip::Written);
	CHECK(PrefillDecision(false, false, 0x1000) == PrefillSkip::NotRead);
	CHECK(PrefillDecision(true, false, 0) == PrefillSkip::Unbound);
	// nps5 rylight5: an item with a byte size serves that range only.
	CHECK(PrefillDecision(true, false, 0x4000, 0x4000) == PrefillSkip::None);
	CHECK(PrefillDecision(true, false, 0x1000, 0x4000) == PrefillSkip::OtherSize);
	CHECK(PrefillDecision(true, false, 0x4000, 0) == PrefillSkip::None);
	CHECK(PrefillDecision(true, true, 0x1000, 0x4000) == PrefillSkip::Written);
	CHECK(PrefillDecision(false, false, 0x1000, 0x4000) == PrefillSkip::NotRead);
	CHECK(PrefillDecision(true, false, 0, 0x4000) == PrefillSkip::Unbound);
	CHECK(std::string_view(MetaReadState::SkipName(PrefillSkip::OtherSize)) == "other-size");
	{
		// Parser: hash:index:word:size; size is hex, nonzero; a fifth field or a bad size rejects.
		const auto list = PrefillList::Parse("1234abcd5678ef01:0:ffffffff:4000,b2:1:0f");
		CHECK(list.entries.size() == 2 && list.rejected == 0);
		CHECK(list.entries[0].word == 0xffffffffu && list.entries[0].size == 0x4000);
		CHECK(list.entries[1].word == 0x0fu && list.entries[1].size == 0);
		CHECK(PrefillList::Parse("b2:0:ff:0").rejected == 1);
		CHECK(PrefillList::Parse("b2:0:ff:").rejected == 1);
		CHECK(PrefillList::Parse("b2:0:ff:zz").rejected == 1);
		CHECK(PrefillList::Parse("b2:0:ff:1000:2").rejected == 1);
		CHECK(PrefillList::Parse("b2:0::1000").rejected == 1);
		const auto spaced = PrefillList::Parse(" b2 : 0 : ff : 0x1000 ");
		CHECK(spaced.entries.size() == 1 && spaced.entries[0].size == 0x1000 &&
		      spaced.entries[0].word == 0xffu);
		// nps5 rylight6: one item per (binding, byte range). Two sized items with different sizes
		// both stay; the same size twice, or an unsized item next to any other, is rejected (the
		// first one stays).
		const auto two = PrefillList::Parse("b2:0:ffffffff:4000,b2:0:0:1000");
		CHECK(two.entries.size() == 2 && two.rejected == 0);
		CHECK(two.entries[0].size == 0x4000 && two.entries[0].word == 0xffffffffu);
		CHECK(two.entries[1].size == 0x1000 && two.entries[1].word == 0u);
		CHECK(two.Conflicts(0xb2, 0, 0x4000) && two.Conflicts(0xb2, 0, 0x1000));
		CHECK(two.Conflicts(0xb2, 0, 0) && !two.Conflicts(0xb2, 0, 0x2000));
		CHECK(!two.Conflicts(0xb2, 1, 0x4000) && !two.Conflicts(0xb3, 0, 0x4000));
		// Each item decides on its own range: exactly one of the two serves a binding.
		CHECK(PrefillDecision(true, false, 0x4000, two.entries[0].size) == PrefillSkip::None);
		CHECK(PrefillDecision(true, false, 0x4000, two.entries[1].size) == PrefillSkip::OtherSize);
		CHECK(PrefillDecision(true, false, 0x1000, two.entries[0].size) == PrefillSkip::OtherSize);
		CHECK(PrefillDecision(true, false, 0x1000, two.entries[1].size) == PrefillSkip::None);
		CHECK(PrefillDecision(true, false, 0x2000, two.entries[0].size) == PrefillSkip::OtherSize);
		CHECK(PrefillDecision(true, false, 0x2000, two.entries[1].size) == PrefillSkip::OtherSize);
		const auto same = PrefillList::Parse("b2:0:ff:1000,b2:0:0f:1000");
		CHECK(same.entries.size() == 1 && same.rejected == 1 && same.entries[0].word == 0xffu);
		const auto any_first = PrefillList::Parse("b2:0:ff,b2:0:0f:1000");
		CHECK(any_first.entries.size() == 1 && any_first.rejected == 1 &&
		      any_first.entries[0].size == 0);
		const auto any_second = PrefillList::Parse("b2:0:ff:1000,b2:0:0f");
		CHECK(any_second.entries.size() == 1 && any_second.rejected == 1 &&
		      any_second.entries[0].size == 0x1000);
	}
	CHECK(PrefillDecision(true, false, MetaReadState::MaxPrefillBytes) == PrefillSkip::None);
	CHECK(PrefillDecision(true, false, MetaReadState::MaxPrefillBytes + 4) ==
	      PrefillSkip::TooLarge);
	for (auto skip: {PrefillSkip::None, PrefillSkip::Written, PrefillSkip::NotRead,
	                 PrefillSkip::Unbound, PrefillSkip::TooLarge}) {
		CHECK(MetaReadState::SkipName(skip)[0] != '?');
	}
	// Scratch sizes: whole 64 KiB granules.
	CHECK(MetaReadState::ScratchBytes(0) == 0x10000);
	CHECK(MetaReadState::ScratchBytes(1) == 0x10000);
	CHECK(MetaReadState::ScratchBytes(0x10000) == 0x10000);
	CHECK(MetaReadState::ScratchBytes(0x10004) == 0x20000);
}

// ---- Stage 1b model: the substitution touches nothing but the descriptor ----

// The renderer's descriptor (vk::DescriptorBufferInfo's fields).
struct Descriptor {
	uint64_t buffer = 0;
	uint64_t offset = 0;
	uint64_t range  = 0;
};

// Guest memory, one host cache buffer over it, the images over the range and the known fills:
// the state a guest-memory fill changed (stage 1) and the substitution must not.
struct CacheModel {
	static constexpr uint64_t kGuestBase  = 0x408a0c0000ull; // synthetic transient address
	static constexpr uint64_t kCacheBuf   = 0x1111;          // host handle of the cache buffer
	static constexpr uint64_t kCacheOff   = 0x30000;         // its offset of kGuestBase
	static constexpr uint64_t kScratchBuf = 0x2222;
	struct ImageState {
		uint64_t address = 0, size = 0;
		bool     gpu_modified = false, buffer_modified = false;
		bool operator==(const ImageState&) const = default;
	};
	std::vector<uint32_t>   guest = std::vector<uint32_t>(0x8000, 0xdeadbeefu); // 128 KiB
	std::vector<ImageState> images {{kGuestBase, 0x20000, true, false},  // R32UI alias record
	                                {kGuestBase, 0x20000, true, false}}; // B10G11R11 record
	std::vector<std::pair<uint64_t, uint32_t>> known_fills;
	std::vector<uint32_t>                      scratch;

	// Stage 1 (the mutant): FillBufferKeepMeta(keep_images = false) of the guest range.
	void GuestFill(uint64_t size, uint32_t word) {
		for (auto& image: images) {
			if (image.address < kGuestBase + size && kGuestBase < image.address + image.size) {
				image.buffer_modified = true; // InvalidateMemoryFromGPU: takes the buffer bytes
			}
		}
		std::fill(guest.begin(), guest.begin() + static_cast<std::ptrdiff_t>(size / 4u), word);
		known_fills.emplace_back(kGuestBase, word);
	}
	// A shader read through the bound descriptor at byte `at` of the binding (adjustment
	// included); the cache buffer holds the guest bytes.
	[[nodiscard]] uint32_t Read(const Descriptor& d, uint64_t at) const {
		if (at + 4u > d.range) {
			return 0; // robust access
		}
		if (d.buffer == kScratchBuf) {
			return scratch[(d.offset + at) / 4u];
		}
		const auto guest_offset = d.offset + at - kCacheOff;
		return guest[guest_offset / 4u];
	}
};

void SubstitutionChecks() {
	constexpr uint32_t word       = 0xfffc000fu;
	constexpr uint64_t adjustment = 0x40; // guest base minus the aligned descriptor offset
	constexpr uint64_t size       = 0x11ff0;
	// Stage 1b.
	{
		CacheModel model;
		const auto before_images = model.images;
		const auto before_guest  = model.guest;
		Descriptor bound {CacheModel::kCacheBuf, CacheModel::kCacheOff - adjustment,
		                  size + adjustment};
		CHECK(model.Read(bound, adjustment) == 0xdeadbeefu); // the guest bytes before
		const auto bytes = MetaReadState::ScratchBytes(bound.range);
		model.scratch.assign(bytes / 4u, word);
		CHECK(MetaReadState::PrefillDecision(true, false, bound.range) == PrefillSkip::None);
		CHECK(MetaReadState::SubstituteBinding(bound, CacheModel::kScratchBuf, bytes));
		CHECK(bound.buffer == CacheModel::kScratchBuf && bound.offset == 0 &&
		      bound.range == size + adjustment); // the range is kept
		// Every in-range read returns the word; reads past the range stay robust.
		bool all = true;
		for (uint64_t at = adjustment; at + 4u <= bound.range; at += 4u) {
			all &= model.Read(bound, at) == word;
		}
		CHECK(all);
		CHECK(model.Read(bound, bound.range) == 0);
		// Nothing else changed: images, guest bytes, known fills.
		CHECK(model.images == before_images);
		CHECK(model.guest == before_guest);
		CHECK(model.known_fills.empty());
	}
	// A scratch smaller than the range is refused (the descriptor is left as it was).
	{
		Descriptor bound {CacheModel::kCacheBuf, 0x1000, 0x20004};
		const auto copy = bound;
		CHECK(!MetaReadState::SubstituteBinding(bound, CacheModel::kScratchBuf, 0x20000));
		CHECK(bound.buffer == copy.buffer && bound.offset == copy.offset &&
		      bound.range == copy.range);
		Descriptor none {CacheModel::kCacheBuf, 0, 0};
		CHECK(!MetaReadState::SubstituteBinding(none, CacheModel::kScratchBuf, 0x10000));
	}
	// Mutant: stage 1's guest fill changes the images' state and records a known fill (what the
	// check above must catch).
	{
		CacheModel model;
		const auto before_images = model.images;
		model.GuestFill(size, word);
		CHECK(!(model.images == before_images));
		CHECK(!model.known_fills.empty());
	}
}

// ---- KYTY_ALIAS_WRITE_SUPERSEDES and KYTY_META_DROP_COVERED decisions ----

void AliasRuleChecks() {
	using MetaReadState::AliasRecord;
	using MetaReadState::AliasWriteSupersedes;
	const AliasRecord live {true, false, true, true, true, true};
	CHECK(AliasWriteSupersedes(live));
	auto off = [&](auto field) {
		auto record = live;
		field(record);
		return AliasWriteSupersedes(record);
	};
	CHECK(!off([](AliasRecord& r) { r.registered = false; }));
	CHECK(!off([](AliasRecord& r) { r.depth = true; }));
	CHECK(!off([](AliasRecord& r) { r.buffer_modified = false; })); // nothing pending: untouched
	CHECK(!off([](AliasRecord& r) { r.same_range = false; }));      // a partly overlapping image
	CHECK(!off([](AliasRecord& r) { r.same_grid = false; }));       // another texel grid
	CHECK(!off([](AliasRecord& r) { r.same_samples = false; }));

	using MetaReadState::MetaKeyStale;
	CHECK(!MetaKeyStale(false, false, 0, 100)); // only HTILE keys
	CHECK(MetaKeyStale(true, false, 99, 100));  // the depth target is gone
	CHECK(!MetaKeyStale(true, true, 100, 100)); // used in this frame
	CHECK(!MetaKeyStale(true, true, 99, 100));  // used in the last frame: its clear may come first
	CHECK(MetaKeyStale(true, true, 98, 100));
	CHECK(!MetaKeyStale(true, true, 0, 1));
}

// Model of the scene-colour alias pair: a storage record A (written by tiled lighting) and a
// target record B over the same texels. A buffer write over the range marks both as taking the
// buffer bytes; A is refreshed and rewritten; B's next bind either uploads the buffer bytes (old
// rule) or, superseded, takes A's contents through the alias sync.
struct AliasPairModel {
	static constexpr uint32_t kTexels = 64;
	struct Record {
		std::vector<uint32_t> texels = std::vector<uint32_t>(kTexels, 0x5c5c5c5cu); // last frame
		bool                  buffer_modified = false;
		bool                  owner           = false;
	};
	std::vector<uint32_t> buffer = std::vector<uint32_t>(kTexels, 0x5c5c5c5cu);
	Record                a, b;
	bool                  supersede = false;

	void BufferWrite(uint32_t word) { // a fill over the range (InvalidateMemoryFromGPU)
		std::fill(buffer.begin(), buffer.end(), word);
		a.buffer_modified = b.buffer_modified = true;
	}
	void Refresh(Record& r) const {
		if (r.buffer_modified) {
			r.texels          = buffer;
			r.buffer_modified = false;
		}
	}
	// A's bind for a storage write, then the lighting writes the tiles of the lists.
	void WriteA(uint32_t first, uint32_t count, uint32_t lit) {
		Refresh(a);
		for (uint32_t i = first; i < first + count; i++) {
			a.texels[i] = lit;
		}
		a.owner = true;
		b.owner = false;
		if (supersede && MetaReadState::AliasWriteSupersedes({true, false, b.buffer_modified, true,
		                                                      true, true})) {
			b.buffer_modified = false;
		}
	}
	// B's bind as a target: the alias sync from the owner (lookup), then the refresh.
	void BindB() {
		if (!b.buffer_modified && a.owner) {
			b.texels = a.texels; // SyncAliasFromOwner: copy of the owner's contents
			b.owner  = true;
		}
		Refresh(b);
	}
};

void AliasPairChecks() {
	constexpr uint32_t fill = 0xffffffffu, lit = 0x01234567u;
	// The old rule: B uploads the buffer bytes over the lighting.
	{
		AliasPairModel m;
		m.BufferWrite(fill);
		m.WriteA(0, AliasPairModel::kTexels, lit);
		m.BindB();
		CHECK(m.b.texels[10] == fill); // the saturated block
	}
	// KYTY_ALIAS_WRITE_SUPERSEDES: B takes A's contents.
	{
		AliasPairModel m;
		m.supersede = true;
		m.BufferWrite(fill);
		m.WriteA(0, AliasPairModel::kTexels, lit);
		m.BindB();
		bool all = true;
		for (const auto texel: m.b.texels) {
			all &= texel == lit;
		}
		CHECK(all);
	}
	// Lighting that skips tiles leaves A's refreshed bytes there, with or without the rule: only
	// a source that writes no guest bytes (stage 1b) keeps fill bytes out of those tiles.
	{
		AliasPairModel m;
		m.supersede = true;
		m.BufferWrite(fill);
		m.WriteA(0, 32, lit);
		m.BindB();
		CHECK(m.b.texels[0] == lit && m.b.texels[40] == fill);
		AliasPairModel clean; // no guest fill (stage 1b)
		clean.supersede = true;
		clean.WriteA(0, 32, lit);
		clean.BindB();
		CHECK(clean.b.texels[0] == lit && clean.b.texels[40] == 0x5c5c5c5cu);
	}
}

// KYTY_CS_INPUT_ZERO: parser and decision model.
struct ZeroProgram {
	uint64_t          hash;
	std::vector<bool> written; // per image slot
	std::vector<bool> bound;   // per image slot: a non-null descriptor
};

// Model of the dispatch path: returns the slots cleared for one dispatch. Only direct
// dispatches call it (DispatchDirectOne); an empty list is a no-op.
std::vector<uint32_t> ZeroModel(std::vector<MetaReadState::InputZeroEntry>& list,
                                const ZeroProgram& p, bool direct) {
	std::vector<uint32_t> cleared;
	if (!direct || list.empty()) {
		return cleared;
	}
	for (auto& e: list) {
		const bool w = e.slot < p.written.size() && p.written[e.slot];
		if (!MetaReadState::InputZeroApplies(e, p.hash, p.written.size(), p.bound.size(), w)) {
			continue;
		}
		if (!p.bound[e.slot]) {
			continue; // null descriptor
		}
		e.count++;
		cleared.push_back(e.slot);
	}
	return cleared;
}

void InputZeroChecks() {
	using MetaReadState::ParseInputZero;
	// Parser: off / valid / invalid.
	CHECK(ParseInputZero(nullptr).empty());
	CHECK(ParseInputZero("").empty());
	{
		const auto l = ParseInputZero("1234abcd5678ef01:2");
		CHECK(l.size() == 1 && l[0].hash == kHashA && l[0].slot == 2 && l[0].count == 0);
	}
	{
		const auto l = ParseInputZero(" 0x1234abcd5678ef01 : 3 , b2:0 ");
		CHECK(l.size() == 2 && l[0].slot == 3 && l[1].hash == kHashB && l[1].slot == 0);
	}
	CHECK(ParseInputZero("zz:1").empty());
	CHECK(ParseInputZero("1234abcd5678ef01").empty());   // no slot
	CHECK(ParseInputZero("1234abcd5678ef01:x").empty()); // bad slot
	CHECK(ParseInputZero("0:1").empty());                // zero hash
	CHECK(ParseInputZero("12345678901234567:1").empty()); // 17 digits
	{
		// Invalid items are skipped, valid ones kept.
		const auto l = ParseInputZero("bad,b2:1,,1234abcd5678ef01:4");
		CHECK(l.size() == 2 && l[0].hash == kHashB && l[1].slot == 4);
	}
	{
		// At most 8 entries.
		const auto l = ParseInputZero("1:0,2:0,3:0,4:0,5:0,6:0,7:0,8:0,9:0,a:0");
		CHECK(l.size() == 8 && l[7].hash == 8);
	}
	// Decisions.
	const ZeroProgram p {kHashA, {false, true, false}, {true, true, true}};
	{
		auto l = ParseInputZero("1234abcd5678ef01:2");
		CHECK(ZeroModel(l, p, true) == std::vector<uint32_t> {2});
		CHECK(l[0].count == 1);
		CHECK(ZeroModel(l, p, false).empty()); // indirect dispatch: untouched
		CHECK(l[0].count == 1);
	}
	{
		auto l = ParseInputZero("1234abcd5678ef01:1"); // written slot: never cleared
		CHECK(ZeroModel(l, p, true).empty());
	}
	{
		auto l = ParseInputZero("1234abcd5678ef01:7"); // slot out of range
		CHECK(ZeroModel(l, p, true).empty());
	}
	{
		auto l = ParseInputZero("b2:0"); // other program
		CHECK(ZeroModel(l, p, true).empty());
	}
	{
		auto l = ParseInputZero("1234abcd5678ef01:0,1234abcd5678ef01:2,b2:2");
		CHECK(ZeroModel(l, p, true) == (std::vector<uint32_t> {0, 2})); // only listed + read-only
	}
	{
		const ZeroProgram nullin {kHashA, {false}, {false}}; // null descriptor
		auto l = ParseInputZero("1234abcd5678ef01:0");
		CHECK(ZeroModel(l, nullin, true).empty());
	}
	{
		std::vector<MetaReadState::InputZeroEntry> off; // switch unset: no-op
		CHECK(ZeroModel(off, p, true).empty());
	}
}

// nps5 rylight8 KYTY_CS_INPUT_FILL: parser and decision (gate) model.
void InputFillChecks() {
	using MetaReadState::InputFillApplies;
	using MetaReadState::ParseInputFill;
	CHECK(ParseInputFill(nullptr).empty());
	CHECK(ParseInputFill("").empty());
	{
		const auto l = ParseInputFill("1234abcd5678ef01:13:3c00:80000000");
		CHECK(l.size() == 1 && l[0].hash == kHashA && l[0].slot == 13);
		CHECK(l[0].words[0] == 0x3c00u && l[0].words[1] == 0x80000000u && l[0].words[2] == 0 &&
		      l[0].words[3] == 0 && l[0].gate.empty() && l[0].count == 0);
	}
	{
		const auto l = ParseInputFill(" 0x1234abcd5678ef01 : 5 : 0x3f800000 : 1 : 2 : 3 @ sun , b2:0:ff@gi_1");
		CHECK(l.size() == 2);
		CHECK(l[0].slot == 5 && l[0].words[0] == 0x3f800000u && l[0].words[1] == 1 &&
		      l[0].words[2] == 2 && l[0].words[3] == 3 && l[0].gate == "sun");
		CHECK(l[1].hash == kHashB && l[1].slot == 0 && l[1].words[0] == 0xffu && l[1].gate == "gi_1");
	}
	CHECK(ParseInputFill("1234abcd5678ef01:2").empty());             // no word
	CHECK(ParseInputFill("1234abcd5678ef01:2:1:2:3:4:5").empty());   // five words
	CHECK(ParseInputFill("1234abcd5678ef01:2:123456789").empty());   // 9 hex digits
	CHECK(ParseInputFill("1234abcd5678ef01:x:1").empty());           // bad slot
	CHECK(ParseInputFill("0:1:1").empty());                          // zero hash
	CHECK(ParseInputFill("1234abcd5678ef01:1:zz").empty());          // bad word
	CHECK(ParseInputFill("1234abcd5678ef01:1:1@").empty());          // empty gate
	CHECK(ParseInputFill("1234abcd5678ef01:1:1@../x").empty());      // path in gate
	CHECK(ParseInputFill("1234abcd5678ef01:1:1@a/b").empty());
	{
		// Invalid items are skipped, valid ones kept; at most 16 entries.
		const auto l = ParseInputFill("bad,b2:1:7,,1234abcd5678ef01:4:9@g");
		CHECK(l.size() == 2 && l[0].hash == kHashB && l[0].words[0] == 7 && l[1].gate == "g");
		std::string many;
		for (int i = 1; i <= 20; i++) {
			many += (i > 1 ? "," : "") + std::to_string(i) + ":0:1";
		}
		const auto m = ParseInputFill(many.c_str());
		CHECK(m.size() == 16 && m[15].hash == 0x16);
	}
	// Decisions: program, slot range, written slot, gate.
	{
		const auto l = ParseInputFill("1234abcd5678ef01:2:1,1234abcd5678ef01:1:1,1234abcd5678ef01:9:1,b2:2:1,1234abcd5678ef01:0:1@gi");
		const std::vector<bool> written {false, true, false};
		auto applies = [&](const MetaReadState::InputFillEntry& e, bool gate_open) {
			const bool w = e.slot < written.size() && written[e.slot];
			return InputFillApplies(e, kHashA, written.size(), written.size(), w, gate_open);
		};
		CHECK(applies(l[0], false));  // ungated, read-only slot
		CHECK(!applies(l[1], true));  // written slot: never
		CHECK(!applies(l[2], true));  // slot out of range
		CHECK(!applies(l[3], true));  // other program
		CHECK(!applies(l[4], false)); // gate closed
		CHECK(applies(l[4], true));   // gate open
		CHECK(!InputFillApplies(l[0], kHashA, 3, 2, false, true)); // fewer bound descriptors
	}
}

// nps5 ryfog3 KYTY_CS_INPUT_FILL /<first>[-<last>]: layer / volume-slice range of an entry.
void InputFillRangeChecks() {
	using MetaReadState::InputFillLayers;
	using MetaReadState::ParseInputFill;
	{
		// No range: whole image (unchanged rylight8 behaviour), for volumes and arrays alike.
		const auto l = ParseInputFill("1234abcd5678ef01:0:1:2:3:4");
		CHECK(l.size() == 1 && l[0].first_layer == 0 && l[0].last_layer == UINT32_MAX);
		const auto s = InputFillLayers(l[0], 64);
		CHECK(s.base == 0 && s.count == 64);
		const auto one = InputFillLayers(l[0], 1);
		CHECK(one.base == 0 && one.count == 1);
		CHECK(InputFillLayers(l[0], 0).count == 0);
	}
	{
		// first-last, first only (to the end), with a gate after the range, spaces tolerated.
		const auto l = ParseInputFill(
		    "1234abcd5678ef01:0:38a46aae:3992ccf7:3965024e:3ca3d70a/24-63@pB, b2:1:7 / 16 ,b2:1:7/8-8");
		CHECK(l.size() == 3);
		CHECK(l[0].first_layer == 24 && l[0].last_layer == 63 && l[0].gate == "pB" &&
		      l[0].words[0] == 0x38a46aaeu && l[0].words[3] == 0x3ca3d70au);
		CHECK(l[1].first_layer == 16 && l[1].last_layer == UINT32_MAX && l[1].gate.empty() &&
		      l[1].words[0] == 7);
		CHECK(l[2].first_layer == 8 && l[2].last_layer == 8);
		const auto a = InputFillLayers(l[0], 64);
		CHECK(a.base == 24 && a.count == 40);
		const auto b = InputFillLayers(l[1], 64);
		CHECK(b.base == 16 && b.count == 48);
		const auto c = InputFillLayers(l[2], 64);
		CHECK(c.base == 8 && c.count == 1);
		// Clamped to smaller images; a range past the image clears nothing.
		const auto d = InputFillLayers(l[0], 32);
		CHECK(d.base == 24 && d.count == 8);
		CHECK(InputFillLayers(l[0], 24).count == 0);
		CHECK(InputFillLayers(l[2], 8).count == 0);
		const auto e = InputFillLayers(l[2], 9);
		CHECK(e.base == 8 && e.count == 1);
	}
	// Malformed ranges reject the item (others kept).
	CHECK(ParseInputFill("1234abcd5678ef01:0:1/").empty());       // empty range
	CHECK(ParseInputFill("1234abcd5678ef01:0:1/-4").empty());     // no first
	CHECK(ParseInputFill("1234abcd5678ef01:0:1/4-").empty());     // empty last
	CHECK(ParseInputFill("1234abcd5678ef01:0:1/9-3").empty());    // last < first
	CHECK(ParseInputFill("1234abcd5678ef01:0:1/x").empty());      // not decimal
	CHECK(ParseInputFill("1234abcd5678ef01:0:1/2048").empty());   // above the index cap
	CHECK(ParseInputFill("1234abcd5678ef01:0:1/1-2-3").empty());  // two dashes
	CHECK(ParseInputFill("1234abcd5678ef01:0:1@a/b").empty());    // a slash in the gate is a path
	{
		const auto l = ParseInputFill("1234abcd5678ef01:0:1/9-3,b2:0:5/2");
		CHECK(l.size() == 1 && l[0].hash == kHashB && l[0].first_layer == 2);
	}
	{
		// List order is kept: a whole-volume entry then a ranged one (the near slices stay at the
		// first entry's words, the ranged slices get the second's).
		const auto l = ParseInputFill("1234abcd5678ef01:0:0,1234abcd5678ef01:0:3f800000/20");
		CHECK(l.size() == 2 && l[0].first_layer == 0 && l[1].first_layer == 20);
		const auto whole = InputFillLayers(l[0], 64);
		const auto far   = InputFillLayers(l[1], 64);
		CHECK(whole.base == 0 && whole.count == 64 && far.base == 20 && far.count == 44);
	}
}

// nps5 rycs KYTY_CS_SKIP_FILL (same syntax as KYTY_CS_INPUT_FILL): decision, all-or-nothing plan,
// and the KYTY_CS_INPUT_FILL_AFTER_SKIP marks.
void SkipFillChecks() {
	using MetaReadState::ParseInputFill;
	using MetaReadState::PlanSkipFill;
	using MetaReadState::SkipFillApplies;
	CHECK(ParseInputFill(nullptr).empty()); // switch unset: no entries, nothing skipped
	{
		const auto l = ParseInputFill("1234abcd5678ef01:6:4a00:80000000");
		CHECK(l.size() == 1 && l[0].slot == 6 && l[0].words[0] == 0x4a00u && l[0].words[1] == 0x80000000u);
		// Only WRITTEN slots (the opposite of an input fill), in range, of the named program.
		CHECK(SkipFillApplies(l[0], kHashA, 8, 8, true, false));
		CHECK(!SkipFillApplies(l[0], kHashA, 8, 8, false, true)); // read-only slot: never
		CHECK(!SkipFillApplies(l[0], kHashB, 8, 8, true, true));  // other program
		CHECK(!SkipFillApplies(l[0], kHashA, 6, 8, true, true));  // slot out of the program's range
		CHECK(!SkipFillApplies(l[0], kHashA, 8, 6, true, true));  // fewer bound descriptors
	}
	const std::vector<bool> written {false, false, false, false, true, true, true, false};
	auto w      = [&](uint32_t slot) { return slot < written.size() && written[slot]; };
	auto open   = [](const std::string&) { return true; };
	auto closed = [](const std::string&) { return false; };
	{
		// One entry naming a written slot: skip, clear that entry.
		const auto l = ParseInputFill("b2:1:1,1234abcd5678ef01:6:4a00:80000000");
		const auto p = PlanSkipFill(l, kHashA, written.size(), written.size(), w, open);
		CHECK(p.size() == 1 && p[0] == 1);
		CHECK(PlanSkipFill(l, 0x77, written.size(), written.size(), w, open).empty()); // unlisted program
	}
	{
		// Two outputs of one program: both cleared; one of them read-only -> the program runs.
		const auto both = ParseInputFill("1234abcd5678ef01:5:0,1234abcd5678ef01:6:4a00:80000000");
		const auto pb   = PlanSkipFill(both, kHashA, written.size(), written.size(), w, open);
		CHECK(pb.size() == 2 && pb[0] == 0 && pb[1] == 1);
		const auto bad = ParseInputFill("1234abcd5678ef01:6:4a00,1234abcd5678ef01:7:1");
		CHECK(PlanSkipFill(bad, kHashA, written.size(), written.size(), w, open).empty());
		const auto range = ParseInputFill("1234abcd5678ef01:6:4a00,1234abcd5678ef01:9:1");
		CHECK(PlanSkipFill(range, kHashA, written.size(), written.size(), w, open).empty());
	}
	{
		// Gates: a closed gate on any entry of the program keeps the dispatch.
		const auto g = ParseInputFill("1234abcd5678ef01:6:4a00@gi");
		CHECK(PlanSkipFill(g, kHashA, written.size(), written.size(), w, closed).empty());
		CHECK(PlanSkipFill(g, kHashA, written.size(), written.size(), w, open).size() == 1);
	}
	{
		// AFTER_SKIP marks: same frame + same image + same words only.
		MetaReadState::SkipFillMarks m;
		const uint32_t gi[4] {0x4a00u, 0x80000000u, 0, 0};
		const uint32_t other[4] {0x3c00u, 0x80000000u, 0, 0};
		CHECK(!m.Covers(10, 0x100000007ull, gi)); // nothing noted
		m.Note(10, 0x100000007ull, gi);
		CHECK(m.Covers(10, 0x100000007ull, gi));
		CHECK(!m.Covers(10, 0x100000007ull, other)); // other words: fill again
		CHECK(!m.Covers(10, 0x200000007ull, gi));    // same index, new generation (re-created image)
		CHECK(!m.Covers(11, 0x100000007ull, gi));    // next frame without the producer: fill again
		m.Note(11, 0x100000008ull, gi);              // a new frame drops the old marks
		CHECK(!m.Covers(11, 0x100000007ull, gi) && m.Covers(11, 0x100000008ull, gi));
		m.Note(11, 0x100000008ull, other);           // re-noted with other words: replaced
		CHECK(m.Covers(11, 0x100000008ull, other) && !m.Covers(11, 0x100000008ull, gi) && m.marks.size() == 1);
		for (uint64_t i = 0; i < 100; i++) {
			m.Note(11, 0x300000000ull + i, gi);
		}
		CHECK(m.marks.size() == 64); // bounded
	}
}

// nps5 ryfog KYTY_CS_INPUT_FILL_UNLESS_WRITTEN: parser, and the guard over synthetic dispatch
// sequences (made-up hashes and addresses): written by another program this frame -> the entry
// yields; written last frame only -> it acts; switch off / paused -> it always acts; the reader's
// own write does not count; ping-pong images; the BY writer filter.
void UnlessWrittenChecks() {
	using MetaReadState::CsWriteMarks;
	using MetaReadState::FillYieldsTo;
	using MetaReadState::NoteCsWrite;
	using MetaReadState::ParseUnlessWritten;
	constexpr uint64_t kReader = 0x00000000000e2e01ull; // the pass with the stand-in fill
	constexpr uint64_t kInject = 0x0000000000f13a01ull; // the real producer
	constexpr uint64_t kOther  = 0x00000000000c1e01ull; // an unrelated writer
	constexpr uint64_t kVol    = 0x40000000ull;
	constexpr uint64_t kVolB   = 0x40100000ull;

	// parser
	CHECK(!ParseUnlessWritten(nullptr, nullptr).Enabled());
	CHECK(!ParseUnlessWritten("", "").Enabled());
	CHECK(!ParseUnlessWritten("0", nullptr).Enabled());
	{
		const auto all = ParseUnlessWritten("1", nullptr);
		CHECK(all.Enabled() && all.all && all.Guards(kReader) && all.Guards(kHashA) && all.Counts(kOther));
	}
	{
		const auto some = ParseUnlessWritten(" e2e01 , zz, b2 ", "f13a01");
		CHECK(some.Enabled() && !some.all && some.readers.size() == 2 && some.Guards(kReader) &&
		      some.Guards(kHashB) && !some.Guards(kInject));
		CHECK(some.writers.size() == 1 && some.Counts(kInject) && !some.Counts(kOther));
	}
	CHECK(!ParseUnlessWritten("zz", nullptr).Enabled()); // only bad items: off

	const auto on  = ParseUnlessWritten("1", nullptr);
	const auto off = ParseUnlessWritten(nullptr, nullptr);

	// written this frame by the producer -> yields to it
	{
		CsWriteMarks m;
		NoteCsWrite(on, m, 5, kInject, kVol);
		CHECK(FillYieldsTo(on, m, false, kReader, kVol, 5) == kInject);
		CHECK(FillYieldsTo(on, m, true, kReader, kVol, 5) == 0);  // paused: acts as before
		CHECK(FillYieldsTo(off, m, false, kReader, kVol, 5) == 0); // switch off: acts
		CHECK(FillYieldsTo(on, m, false, kReader, kVolB, 5) == 0); // another image: acts
		// next frame without the producer: acts (the marks are of the last frame)
		CHECK(FillYieldsTo(on, m, false, kReader, kVol, 6) == 0);
		NoteCsWrite(on, m, 6, kOther, kVolB); // a write in frame 6 drops frame 5's marks
		CHECK(FillYieldsTo(on, m, false, kReader, kVol, 6) == 0 && m.marks.size() == 1);
	}
	// switch off: nothing is noted
	{
		CsWriteMarks m;
		NoteCsWrite(off, m, 5, kInject, kVol);
		CHECK(m.marks.empty());
	}
	// the reader's own write does not count; its write plus another writer's does
	{
		CsWriteMarks m;
		NoteCsWrite(on, m, 7, kReader, kVol);
		CHECK(FillYieldsTo(on, m, false, kReader, kVol, 7) == 0);
		NoteCsWrite(on, m, 7, kReader, kVol); // same writer again: no second writer
		CHECK(FillYieldsTo(on, m, false, kReader, kVol, 7) == 0);
		NoteCsWrite(on, m, 7, kInject, kVol);
		CHECK(FillYieldsTo(on, m, false, kReader, kVol, 7) == kInject);
		// and for a different reader the first writer is the other program
		CHECK(FillYieldsTo(on, m, false, kHashB, kVol, 7) == kReader);
	}
	// ping-pong: the producer writes A in even frames and B in odd frames; the reader reads the
	// image written this frame -> yields every frame; reading last frame's image -> acts
	{
		CsWriteMarks m;
		int          yields = 0, acts = 0;
		for (uint64_t f = 10; f < 20; f++) {
			const uint64_t cur  = (f % 2) ? kVolB : kVol;
			const uint64_t prev = (f % 2) ? kVol : kVolB;
			NoteCsWrite(on, m, f, kInject, cur);
			(FillYieldsTo(on, m, false, kReader, cur, f) != 0 ? yields : acts)++;
			(FillYieldsTo(on, m, false, kReader, prev, f) != 0 ? yields : acts)++;
		}
		CHECK(yields == 10 && acts == 10);
	}
	// a level without the producer (some frames only): the fill acts exactly in those frames
	{
		CsWriteMarks m;
		int          filled = 0;
		for (uint64_t f = 100; f < 110; f++) {
			NoteCsWrite(on, m, f, kOther, kVolB); // other traffic every frame
			if (f < 105) NoteCsWrite(on, m, f, kInject, kVol);
			if (FillYieldsTo(on, m, false, kReader, kVol, f) == 0) filled++;
		}
		CHECK(filled == 5);
	}
	// BY filter: only the listed writer counts
	{
		const auto by = ParseUnlessWritten("1", "f13a01");
		CsWriteMarks m;
		NoteCsWrite(by, m, 3, kOther, kVol);
		CHECK(FillYieldsTo(by, m, false, kReader, kVol, 3) == 0);
		NoteCsWrite(by, m, 3, kInject, kVol);
		CHECK(FillYieldsTo(by, m, false, kReader, kVol, 3) == kInject);
	}
	// readers not listed are not guarded
	{
		const auto some = ParseUnlessWritten("b2", nullptr);
		CsWriteMarks m;
		NoteCsWrite(some, m, 4, kInject, kVol);
		CHECK(FillYieldsTo(some, m, false, kReader, kVol, 4) == 0);
		CHECK(FillYieldsTo(some, m, false, kHashB, kVol, 4) == kInject);
	}
	// _HOLD: once the producer was seen the entry keeps yielding for `hold` frames, also in frames
	// whose read image the producer did not write (another transient copy); hold 0 = per frame
	{
		using MetaReadState::FillHoldYield;
		uint64_t last = UINT64_MAX;
		CHECK(!FillHoldYield(0, 10, 600, last));        // never seen: acts
		CHECK(FillHoldYield(kInject, 11, 600, last) && last == 11);
		CHECK(FillHoldYield(0, 12, 600, last) && last == 11); // held
		CHECK(FillHoldYield(0, 611, 600, last));        // 600 frames after: still held
		CHECK(!FillHoldYield(0, 612, 600, last));       // 601: acts again (a level without it)
		CHECK(FillHoldYield(kInject, 700, 600, last) && last == 700);
		uint64_t l0 = UINT64_MAX;
		CHECK(FillHoldYield(kInject, 5, 0, l0) && !FillHoldYield(0, 6, 0, l0)); // hold 0 = per frame
		// a frame counter that went backwards (new run state): not held
		uint64_t lb = 50;
		CHECK(!FillHoldYield(0, 40, 600, lb));
		// model: producer writes the read image in 9 of 10 frames, another transient copy in the
		// 10th: per frame = 1 fill frame in 10 (a flash), hold = none
		CsWriteMarks m;
		uint64_t     lp = UINT64_MAX, lh = UINT64_MAX;
		int          fill_per_frame = 0, fill_hold = 0;
		for (uint64_t f = 200; f < 300; f++) {
			const uint64_t img = (f % 10 == 9) ? kVolB : kVol;
			NoteCsWrite(on, m, f, kInject, img);
			const uint64_t w = FillYieldsTo(on, m, false, kReader, kVol, f); // the reader reads kVol
			fill_per_frame += FillHoldYield(w, f, 0, lp) ? 0 : 1;
			fill_hold += FillHoldYield(w, f, 600, lh) ? 0 : 1;
		}
		CHECK(fill_per_frame == 10 && fill_hold == 0);
	}
	// address 0 / writer 0 are never noted; the table is bounded
	{
		CsWriteMarks m;
		NoteCsWrite(on, m, 1, kInject, 0);
		NoteCsWrite(on, m, 1, 0, kVol);
		CHECK(m.marks.empty() && FillYieldsTo(on, m, false, kReader, 0, 1) == 0);
		for (uint64_t i = 0; i < CsWriteMarks::kMaxMarks + 10; i++) {
			NoteCsWrite(on, m, 1, kInject, 0x50000000ull + i * 0x100ull);
		}
		CHECK(m.marks.size() == CsWriteMarks::kMaxMarks);
	}
}

} // namespace

// nps5 rayreview: ReportList / FormatListReport (the start-up line of KYTY_CS_INPUT_ZERO / _FILL / KYTY_CS_SKIP_FILL).
void ListReportChecks() {
	using MetaReadState::FormatListReport;
	using MetaReadState::ParseInputFill;
	using MetaReadState::ParseInputZero;
	using MetaReadState::ReportList;
	// a rig-shaped fill list: four plain entries, a ranged one, a zero entry and a ranged entry on one program
	const char* rig = "2e55ee1d616fab97:9:4a00:80000000,61a61b1015daf34b:13:4a00:80000000,"
	                  "a611ec53bad34a00:8:4a00:80000000,4360d3c46a990139:11:4a00:80000000,"
	                  "e2e5d3d7510d7bc4:0:390cedba:39fba882:39c44b1e:3cf5c28f/24,"
	                  "b48ff38a1ed5b1c3:0:0:0:0:0,b48ff38a1ed5b1c3:0:390cedba:39fba882:39c44b1e:3cf5c28f/24";
	auto r = ReportList(rig, 16, ParseInputFill);
	CHECK(r.items == 7 && r.kept == 7 && r.refused == 0 && r.over_cap == 0 && r.Clean());
	CHECK(r.kept == ParseInputFill(rig).size());
	CHECK(FormatListReport("KYTY_CS_INPUT_FILL", r, 16) == "KYTY_CS_INPUT_FILL: 7 entries kept of 7 items");
	// one hash digit wrong ('z'), one entry without words: both refused, the first one quoted
	const char* typo = "2e55ee1d616fab9z:9:4a00:80000000,61a61b1015daf34b:13,a611ec53bad34a00:8:4a00:80000000";
	r = ReportList(typo, 16, ParseInputFill);
	CHECK(r.items == 3 && r.kept == 1 && r.refused == 2 && !r.Clean());
	CHECK(r.first_refused == "2e55ee1d616fab9z:9:4a00:80000000");
	CHECK(r.kept == ParseInputFill(typo).size());
	const auto line = FormatListReport("KYTY_CS_INPUT_FILL", r, 16);
	CHECK(line.find("WARNING: 2 refused") != std::string::npos && line.find("'2e55ee1d616fab9z") != std::string::npos);
	// a bad layer range, a bad gate, a zero hash, a range with last < first: refused
	const char* bad = "e2e5d3d7510d7bc4:0:1/x,e2e5d3d7510d7bc4:0:1@a/b,0000000000000000:0:1,e2e5d3d7510d7bc4:0:1/9-3";
	r = ReportList(bad, 16, ParseInputFill);
	CHECK(r.items == 4 && r.refused == 4 && r.kept == 0 && ParseInputFill(bad).empty());
	// past the cap: 18 valid entries, 16 kept (the parser's own cap), 2 reported
	std::string many;
	for (int i = 0; i < 18; i++) {
		char item[64];
		std::snprintf(item, sizeof(item), "%s%016x:%d:3f800000", i ? "," : "", static_cast<unsigned>(0x1000 + i), i);
		many += item;
	}
	r = ReportList(many.c_str(), 16, ParseInputFill);
	CHECK(r.items == 18 && r.kept == 16 && r.over_cap == 2 && r.refused == 0);
	CHECK(r.kept == ParseInputFill(many.c_str()).size());
	CHECK(FormatListReport("KYTY_CS_SKIP_FILL", r, 16).find("2 past the 16-entry cap") != std::string::npos);
	// refused items do not count towards the cap (the parser caps kept entries only)
	r = ReportList(("zz," + many).c_str(), 16, ParseInputFill);
	CHECK(r.items == 19 && r.refused == 1 && r.kept == 16 && r.over_cap == 2);
	CHECK(r.kept == ParseInputFill(("zz," + many).c_str()).size());
	// empty items between commas and blanks are not items; nullptr and "" report nothing
	r = ReportList(" , 2e55ee1d616fab97:9:4a00 ,, ", 16, ParseInputFill);
	CHECK(r.items == 1 && r.kept == 1 && r.Clean());
	CHECK(ReportList(nullptr, 16, ParseInputFill).items == 0 && ReportList("", 16, ParseInputFill).items == 0);
	// the zero list: cap 8, items hash:slot
	std::string zeros;
	for (int i = 0; i < 9; i++) {
		char item[48];
		std::snprintf(item, sizeof(item), "%s%016x:%d", i ? "," : "", static_cast<unsigned>(0x2000 + i), i);
		zeros += item;
	}
	r = ReportList(zeros.c_str(), 8, ParseInputZero);
	CHECK(r.items == 9 && r.kept == 8 && r.over_cap == 1 && r.kept == ParseInputZero(zeros.c_str()).size());
	r = ReportList("e2e5d3d7510d7bc4:0,e2e5d3d7510d7bc4,:3", 8, ParseInputZero);
	CHECK(r.items == 3 && r.kept == 1 && r.refused == 2 && r.first_refused == "e2e5d3d7510d7bc4");
	// property: kept always equals what the parser keeps (a fixed pseudo-random mix of good and bad items)
	uint32_t seed = 12345u;
	bool     same = true;
	for (int round = 0; round < 200; round++) {
		std::string text;
		const int   n = static_cast<int>(seed % 24u);
		for (int i = 0; i < n; i++) {
			seed = seed * 1103515245u + 12345u;
			char item[80];
			switch ((seed >> 16u) % 5u) {
				case 0: std::snprintf(item, sizeof(item), "%016x:%u:%x", 0x100u + (seed & 0xffu), seed % 4u, seed); break;
				case 1: std::snprintf(item, sizeof(item), "%016x:%u", 0x100u + (seed & 0xffu), seed % 4u); break;
				case 2: std::snprintf(item, sizeof(item), "%016x:%u:1:2:3:4:5", 0x100u + (seed & 0xffu), seed % 4u); break;
				case 3: std::snprintf(item, sizeof(item), "%016x:%u:1/%u", 0x100u + (seed & 0xffu), seed % 4u, seed % 40u); break;
				default: std::snprintf(item, sizeof(item), " "); break;
			}
			text += (i ? "," : "") + std::string(item);
		}
		const auto rf = ReportList(text.c_str(), 16, ParseInputFill);
		const auto rz = ReportList(text.c_str(), 8, ParseInputZero);
		same = same && rf.kept == ParseInputFill(text.c_str()).size() && rz.kept == ParseInputZero(text.c_str()).size() &&
		       rf.kept + rf.refused + rf.over_cap == rf.items && rz.kept + rz.refused + rz.over_cap == rz.items;
		seed = seed * 1103515245u + 12345u;
	}
	CHECK(same);
}

// rayreview 12-09: the _HOLD value parser (strict decimal, capped; everything else = 0 = per frame).
void HoldParseChecks() {
	using MetaReadState::ParseHoldFrames;
	CHECK(ParseHoldFrames(nullptr) == 0 && ParseHoldFrames("") == 0 && ParseHoldFrames("0") == 0);
	CHECK(ParseHoldFrames("8") == 8 && ParseHoldFrames("120") == 120 && ParseHoldFrames("00012") == 12);
	CHECK(ParseHoldFrames("100000") == MetaReadState::kMaxHoldFrames && ParseHoldFrames("100001") == 0);
	CHECK(ParseHoldFrames("-1") == 0 && ParseHoldFrames("+5") == 0 && ParseHoldFrames("5f") == 0);
	CHECK(ParseHoldFrames("0x10") == 0 && ParseHoldFrames(" 5") == 0 && ParseHoldFrames("99999999999999999999") == 0);
	// a parsed hold drives FillHoldYield as before: yield for exactly `hold` frames after a counting write
	uint64_t last = UINT64_MAX;
	const uint32_t hold = ParseHoldFrames("2");
	CHECK(MetaReadState::FillHoldYield(0xabc, 10, hold, last) && last == 10);
	CHECK(MetaReadState::FillHoldYield(0, 12, hold, last) && !MetaReadState::FillHoldYield(0, 13, hold, last));
}

int main() {
	ParseChecks();
	DecisionChecks();
	SubstitutionChecks();
	AliasRuleChecks();
	AliasPairChecks();
	InputZeroChecks();
	InputFillChecks();
	InputFillRangeChecks();
	SkipFillChecks();
	ListReportChecks();
	UnlessWrittenChecks();
	HoldParseChecks();
	std::printf("cs_prefill_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
