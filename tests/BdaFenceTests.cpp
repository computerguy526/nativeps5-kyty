// KYTY_BDA_FENCE (nps5 ryfence, rysettle design E): the host half (renderer/cache/bdaFence.h) and the
// static-info encoding (recompiler/ir/BdaFenceInfo.h) on synthetic data: V# extents under the
// emitter's OOB_SELECT rules (with a property test against a model of the emitter's bounds check),
// witness building, the certificate, the fence and the miss check, and an end-to-end model of a
// table-selecting program over 2,000 seeded schedules. Mutants: an extent rule that treats
// OOB_SELECT 1/2 as bounded, a certificate that skips the value compare, a context compare that
// ignores bindings. No GPU, no game data.
#include "graphics/host_gpu/renderer/cache/bdaFence.h"
#include "graphics/host_gpu/renderer/cache/bdaFenceExact.h"

#include <cstdio>
#include <map>
#include <random>
#include <string>

namespace {

using namespace Libs::Graphics::BdaFence;
namespace IRF = Libs::Graphics::ShaderRecompiler::IR::BdaFence;

int g_checks   = 0;
int g_failures = 0;

void Check(bool condition, const std::string& what) {
	g_checks++;
	if (!condition) {
		g_failures++;
		std::printf("FAIL: %s\n", what.c_str());
	}
}

std::array<uint32_t, 4> MakeVsharp(uint64_t base, uint32_t stride, uint32_t records, uint32_t mode, uint32_t format = 4,
                                   bool add_tid = false, bool swizzle = false) {
	return {static_cast<uint32_t>(base), static_cast<uint32_t>((base >> 32u) & 0xffffu) | (stride << 16u) | (swizzle ? 1u << 31u : 0u),
	        records, (format << 12u) | (add_tid ? 1u << 23u : 0u) | (mode << 28u)};
}

// The emitter's element access (spirvEmitterMemory.cpp IndirectBufferElementFromWords, no swizzle):
// whether a dword store at (index, offset, soffset) lands, and where.
bool ModelStore(const std::array<uint32_t, 4>& w, uint32_t index, uint32_t offset, uint32_t soffset, uint32_t payload,
                uint64_t& address) {
	const uint32_t stride  = (w[1] >> 16u) & 0x3fffu;
	const uint32_t records = w[2];
	const uint32_t format  = (w[3] >> 12u) & 0x7fu;
	const uint32_t mode    = (w[3] >> 28u) & 3u;
	const bool     add_tid = ((w[3] >> 23u) & 1u) != 0;
	(void)add_tid;
	const auto has_data = [&](uint32_t o, uint32_t size) { return size >= payload && o <= size - payload; };
	bool in_bounds = false;
	if (mode == 0u) in_bounds = index < records && offset < stride;
	else if (mode == 1u) in_bounds = index < records;
	else if (mode == 2u) in_bounds = records != 0;
	else in_bounds = soffset <= records && has_data(offset, records - soffset);
	in_bounds = in_bounds && format != 0;
	const uint32_t byte = index * stride + offset + soffset; // 32-bit wrap as the emitter
	address             = (VsharpBase(w) + byte) & ~uint64_t {3};
	return in_bounds;
}

void TestExtentRules() {
	const SourceFacts raw {};
	auto e = VsharpExtent(MakeVsharp(0x4000100000, 0, 0x2000, 3), raw);
	Check(e.ok && e.begin == 0x4000100000 && e.end == 0x4000102003, "raw V#: [base, base + records + 3)");
	e = VsharpExtent(MakeVsharp(0x4000100000, 16, 0x100, 3, 4, true), raw);
	Check(e.ok && e.end == 0x4000100000 + 63u * 16u + 0x100 + 3, "raw V# with ADD_TID: 63 strides more");
	e = VsharpExtent(MakeVsharp(0x4000100000, 16, 0x100, 3), {.index_dynamic = true});
	Check(!e.ok, "raw V#, dynamic index with a stride: not bounded");
	e = VsharpExtent(MakeVsharp(0x4000100000, 0, 0x100, 3), {.index_dynamic = true});
	Check(e.ok, "raw V#, dynamic index without a stride: bounded");
	e = VsharpExtent(MakeVsharp(0x4000100000, 32, 10, 0), {.soffset_max = 8});
	Check(e.ok && e.end == 0x4000100000 + 32u * 10u + 8u + 4u, "structured V#: records * stride + soffset + payload");
	e = VsharpExtent(MakeVsharp(0x4000100000, 32, 10, 0), {.soffset_unknown = true});
	Check(!e.ok, "structured V#, unknown SOFFSET: not bounded");
	Check(!VsharpExtent(MakeVsharp(0x4000100000, 32, 10, 1), raw).ok, "OOB_SELECT 1: not bounded");
	Check(!VsharpExtent(MakeVsharp(0x4000100000, 32, 10, 2), raw).ok, "OOB_SELECT 2: not bounded (mutant: bounded)");
	Check(!VsharpExtent(MakeVsharp(0x4000100000, 32, 10, 3, 4, false, true), raw).ok, "swizzled V#: not bounded");
	e = VsharpExtent(MakeVsharp(0x4000100000, 32, 10, 1, 0), raw);
	Check(e.ok && e.begin == e.end, "FORMAT 0: nothing lands (any mode)");
	Check(!VsharpExtent(MakeVsharp(0x4000100000, 0x3fff, 0xfffff000u, 3, 4, true), raw).ok, "32-bit wrap: not bounded");
	e = VsharpExtent(MakeVsharp(0x4000100000, 0, 0, 3), raw);
	Check(e.ok && e.begin == e.end, "raw V# with 0 records: nothing lands");
}

// Mutant: the design's first rule ("modes 0/1 checked, extent records * stride") applied to a raw
// OFFEN store in mode 1: the model's stores escape it.
void TestModeOneMutant() {
	std::mt19937_64 rng(7);
	uint32_t escaped = 0;
	for (int i = 0; i < 2000; i++) {
		const auto w = MakeVsharp(0x4000000000ull + (rng() & 0xfffff000u), 0, 0x400, 1);
		uint64_t   address = 0;
		if (ModelStore(w, 0, static_cast<uint32_t>(rng() & 0xffffu), 0, 4, address)) {
			const uint64_t mutant_end = VsharpBase(w) + 0x400; // records * max(stride, 1)
			escaped += address >= mutant_end ? 1u : 0u;
		}
	}
	Check(escaped > 0, "mode-1 mutant (bounded as records): model stores escape it (caught)");
}

// Property: random V#s (bounded modes) and random stores of the model never land outside the extent,
// including first touches of pages nothing touched before.
void TestExtentProperty() {
	std::mt19937_64 rng(1234);
	uint64_t        stores = 0, outside = 0, bounded = 0;
	for (int i = 0; i < 20000; i++) {
		const uint32_t mode    = (rng() & 1u) ? 3u : 0u;
		const uint32_t stride  = (rng() % 3u == 0) ? 0u : static_cast<uint32_t>(rng() % 256u) * 4u;
		const uint32_t records = static_cast<uint32_t>(rng() % 0x40000u);
		const bool     add_tid = rng() % 4u == 0;
		const auto     w = MakeVsharp(0x4000000000ull + ((rng() & 0xffffffu) << 4u), stride, records, mode, 4, add_tid);
		SourceFacts    f;
		f.index_dynamic   = rng() % 3u == 0;
		f.soffset_unknown = mode == 0u && rng() % 5u == 0;
		f.soffset_max     = f.soffset_unknown ? 0u : static_cast<uint32_t>(rng() % 64u) * 4u;
		f.payload         = rng() % 4u == 0 ? 8u : 4u;
		const auto e = VsharpExtent(w, f);
		if (!e.ok) continue;
		bounded++;
		for (int k = 0; k < 64; k++) {
			uint32_t index = f.index_dynamic ? static_cast<uint32_t>(rng() % (records + 2u)) : 0u;
			if (add_tid) index += static_cast<uint32_t>(rng() % 64u);
			const uint32_t soffset = f.soffset_unknown ? static_cast<uint32_t>(rng()) : f.soffset_max == 0 ? 0u : static_cast<uint32_t>(rng() % (f.soffset_max + 1u));
			const uint32_t offset  = static_cast<uint32_t>(rng() % (2u * records + 64u));
			uint64_t       address = 0;
			if (!ModelStore(w, index, offset, soffset, f.payload, address)) continue;
			stores++;
			if (address < e.begin || address + 4u > e.end) outside++;
		}
	}
	Check(bounded > 5000 && stores > 50000, "extent property: enough bounded V#s and landed stores");
	Check(outside == 0, "extent property: no landed store outside the extent (" + std::to_string(outside) + ")");
}

Info TableInfo() {
	Info info;
	info.eligible       = true;
	info.user_data_mask = (1u << 4) | (1u << 5);
	info.builtins       = true;
	info.sources        = {SourceFacts {}};
	info.site_bindings  = {0, UINT32_MAX}; // site 0: job word (binding 0), site 1: table word (address)
	info.srt_flat       = {15};
	return info;
}

void TestInfoEncoding() {
	auto info = TableInfo();
	info.sources.push_back({.index_dynamic = true, .soffset_unknown = true, .soffset_max = 12, .payload = 8});
	info.why = 0;
	const auto words = IRF::Encode(info);
	Info back;
	Check(IRF::Decode(words, back) && back == info, "info: encode/decode round trip");
	auto bad = words;
	bad.pop_back();
	Check(!IRF::Decode(bad, back), "info: truncated words rejected");
	bad = words;
	bad[0] ^= 1u;
	Check(!IRF::Decode(bad, back), "info: wrong magic rejected");
	Check(!IRF::Decode({}, back), "info: empty rejected");
}

Context TableContext(uint32_t ud4 = 0x1000, uint64_t job_base = 0x4100000000ull, std::array<uint32_t, 3> groups = {16, 9, 1}) {
	Context ctx;
	ctx.user_data    = {{4, ud4}, {5, 0x40}};
	ctx.srt          = {7};
	ctx.groups       = groups;
	ctx.groups_known = true;
	ctx.bindings     = {{0, MakeVsharp(job_base, 0, 0x1000, 3)}};
	return ctx;
}

void TestMakeContext() {
	const auto info = TableInfo();
	std::vector<uint32_t> ud(16, 0);
	ud[4] = 0x1000;
	ud[5] = 0x40;
	ud[6] = 0xdead; // not in the slice
	std::vector<uint32_t> flat(32, 0);
	flat[15] = 7;
	const auto binding = [](uint32_t b, std::array<uint32_t, 4>& w) {
		if (b != 0) return false;
		w = MakeVsharp(0x4100000000ull, 0, 0x1000, 3);
		return true;
	};
	auto ctx = MakeContext(info, ud, flat, {16, 9, 1}, true, binding, [](uint32_t) { return false; });
	Check(!ctx.incomplete && ctx == TableContext(), "context: slice registers, SRT word, groups, binding");
	ud[6] = 0xbeef;
	Check(MakeContext(info, ud, flat, {16, 9, 1}, true, binding, [](uint32_t) { return false; }) == ctx,
	      "context: a register outside the slice does not matter");
	ctx = MakeContext(info, ud, flat, {16, 9, 1}, true, binding, [](uint32_t o) { return o == 15; });
	Check(ctx.incomplete, "context: a GPU-filled SRT word makes it incomplete");
	ctx = MakeContext(info, ud, flat, {0, 0, 0}, false, binding, [](uint32_t) { return false; });
	Check(ctx.incomplete, "context: unknown dispatch size (indirect) makes it incomplete");
}

std::vector<Entry> TableEntries(uint32_t slot, uint32_t table_word0, uint64_t table = 0x4200000000ull) {
	std::vector<Entry> e;
	e.push_back({IRF::Tag(EntryKind::Bound, 0), 0x40, 0, 1, slot, 0, 0, 0});
	const uint64_t at = table + slot * 16u;
	e.push_back({IRF::Tag(EntryKind::Address, 1), static_cast<uint32_t>(at), static_cast<uint32_t>(at >> 32u), 1,
	             table_word0, 0, 0, 0});
	const auto v = MakeVsharp(0x4000000000ull + table_word0, 0, 0x800, 3);
	e.push_back({IRF::Tag(EntryKind::Vsharp, 0), 0, 0, 4, v[0], v[1], v[2], v[3]});
	return e;
}

void TestWitnessAndCertificate() {
	const auto info = TableInfo();
	const auto ctx  = TableContext();
	auto       entries = TableEntries(3, 0x5000);
	auto       w       = BuildWitness(info, ctx, entries, static_cast<uint32_t>(entries.size()), 16384);
	Check(w.why == Why::Valid && w.words.size() == 2 && w.vsharps.size() == 1, "witness: 2 words, 1 V#");
	Check(w.words.size() == 2 && w.words[0].address == 0x4100000040ull, "witness: bound word at V# base + offset");
	// Duplicates (both halves / every subgroup log the same words) collapse.
	auto doubled = entries;
	doubled.insert(doubled.end(), entries.begin(), entries.end());
	Check(BuildWitness(info, ctx, doubled, static_cast<uint32_t>(doubled.size()), 16384).words.size() == 2,
	      "witness: duplicate entries collapse");
	auto conflict = entries;
	conflict.push_back({IRF::Tag(EntryKind::Bound, 0), 0x40, 0, 1, 4, 0, 0, 0});
	Check(BuildWitness(info, ctx, conflict, static_cast<uint32_t>(conflict.size()), 16384).why == Why::Conflict,
	      "witness: one address with two values: conflict");
	Check(BuildWitness(info, ctx, entries, 20000, 16384).why == Why::Overflow, "witness: overflow");
	Check(BuildWitness(info, ctx, {}, 0, 16384).why == Why::Empty, "witness: empty");
	auto shape = entries;
	shape[0][2] = 5; // a binding the site does not use
	Check(BuildWitness(info, ctx, shape, static_cast<uint32_t>(shape.size()), 16384).why == Why::Shape, "witness: wrong binding: shape");
	auto scalar = entries;
	scalar[0][0] = IRF::Tag(EntryKind::BoundScalar, 0);
	scalar[0][1] = 0x43; // scalar: offset aligned on its own
	auto ws = BuildWitness(info, ctx, scalar, static_cast<uint32_t>(scalar.size()), 16384);
	Check(ws.why == Why::Valid && ws.words[0].address == 0x4100000040ull, "witness: scalar offset aligned on its own");

	std::map<uint64_t, uint32_t> memory {{0x4100000040ull, 3}, {0x4200000030ull, 0x5000}};
	const auto read = [&](uint64_t a, uint32_t& v) {
		const auto it = memory.find(a);
		if (it == memory.end()) return false;
		v = it->second;
		return true;
	};
	Check(Certify(w, ctx, read) == Why::Valid, "certificate: same words and context: valid");
	auto fence = BuildFence(info, w);
	Check(fence.ok && fence.ranges.size() == 1 && fence.Contains(0x4000005000ull) && fence.Contains(0x40000057fcull) &&
	          !fence.Contains(0x4000005803ull + 4),
	      "fence: the logged V#'s extent");
	memory[0x4100000040ull] = 4; // the job record now selects another slot
	Check(Certify(w, ctx, read) == Why::Value, "certificate: a witnessed word changed: value");
	memory[0x4100000040ull] = 3;
	memory[0x4200000030ull] = 0x6000; // the table entry was rewritten (fence from stale table words)
	Check(Certify(w, ctx, read) == Why::Value, "certificate: the table word changed: value (no stale fence)");
	memory[0x4200000030ull] = 0x5000;
	memory.erase(0x4100000040ull);
	Check(Certify(w, ctx, read) == Why::Unreadable, "certificate: unreadable / GPU-modified word: unreadable");
	memory[0x4100000040ull] = 3;
	Check(Certify(w, TableContext(0x1004), read) == Why::Context, "certificate: user data changed: context");
	// The job binding moved (a per-frame ring): the words are read at the new base + the same offsets.
	Check(Certify(w, TableContext(0x1000, 0x4100010000ull), read) == Why::Unreadable,
	      "certificate: binding moved, nothing at the new place: unreadable");
	memory[0x4100010040ull] = 3;
	bool relocated = false;
	Check(Certify(w, TableContext(0x1000, 0x4100010000ull), read, nullptr, true, &relocated) == Why::Valid && relocated,
	      "certificate: binding moved, same bytes at the new place: valid (relocated)");
	memory[0x4100010040ull] = 5;
	Check(Certify(w, TableContext(0x1000, 0x4100010000ull), read) == Why::Value,
	      "certificate: binding moved, other bytes at the new place: value");
	memory[0x4100010040ull] = 3;
	Check(Certify(w, TableContext(0x1000, 0x4100010000ull), read, nullptr, false) == Why::Context,
	      "certificate without relocation: a moved binding is a context change");
	auto other = TableContext(0x1000, 0x4100010000ull);
	other.bindings[0].second[2] = 0x2000; // num_records changed as well
	Check(Certify(w, other, read) == Why::Context, "certificate: a moved binding with other V# fields changed: context");
	Check(Certify(w, TableContext(0x1000, 0x4100000000ull, {16, 10, 1}), read) == Why::Context,
	      "certificate: dispatch size changed: context");
	Check(Certify(Witness {}, ctx, read) == Why::First, "certificate: no witness: first");
	// Mutant: a certificate without the value compare accepts the changed job word.
	const auto mutant_certify = [&](const Witness& prev, const Context& now) {
		return prev.why == Why::Valid && prev.context == now ? Why::Valid : Why::Context;
	};
	memory[0x4100000040ull] = 4;
	Check(mutant_certify(w, ctx) == Why::Valid && Certify(w, ctx, read) != Why::Valid,
	      "mutant certificate without the value compare: wrongly valid (caught)");
}

void TestMissCheck() {
	Fence f;
	f.ok     = true;
	f.ranges = {{0x4000005000ull, 0x4000005803ull}, {0x4000010000ull, 0x4000020000ull}};
	const uint64_t page = 16384;
	std::vector<uint64_t> pages {0x4000004000ull, 0x4000010000ull};
	std::vector<uint64_t> stores {0x4000005004ull, 0x400001fffcull};
	Check(!CheckWrites(f, pages, page, stores, false).Any(), "miss: pages intersecting and stores inside: none");
	pages.push_back(0x4000030000ull);
	auto m = CheckWrites(f, pages, page, stores, false);
	Check(m.cache_pages == 1 && m.first == 0x4000030000ull, "miss: a written page outside the fence");
	stores.push_back(0x4000006000ull);
	m = CheckWrites(f, {}, page, stores, false);
	Check(m.store_dwords == 1, "miss: a logged store outside the fence");
	Check(CheckWrites(f, {}, page, {}, true).Any(), "miss: an overflowed page list proves nothing");
}

// End to end: a program model reads slot = jobs[group], V# = table[slot]; the guest and earlier GPU
// work change memory between dispatches. Whenever the certificate holds, the next dispatch's V#s are
// the logged ones, so its stores stay in the fence.
void TestScheduleModel() {
	uint64_t valid = 0, invalid = 0, misses = 0;
	for (uint32_t seed = 0; seed < 2000; seed++) {
		std::mt19937_64 rng(seed);
		uint64_t       job_base = 0x4100000000ull;
		const uint64_t table    = 0x4200000000ull;
		std::map<uint64_t, uint32_t> memory;
		for (uint32_t g = 0; g < 4; g++) memory[job_base + 4u * g] = static_cast<uint32_t>(rng() % 8u);
		for (uint32_t s = 0; s < 8; s++) memory[table + 16u * s] = 0x1000u * (s + 1u);
		std::vector<bool> gpu_pending(64, false);
		auto info = TableInfo();
		info.site_bindings = {0, UINT32_MAX};
		Witness previous;
		Context ctx = TableContext();
		for (int step = 0; step < 12; step++) {
			// Changes between dispatches: a job word, a table word, an unrelated word, a GPU write.
			const auto change = rng() % 6u;
			if (change == 0) memory[job_base + 4u * (rng() % 4u)] = static_cast<uint32_t>(rng() % 8u);
			if (change == 1) memory[table + 16u * (rng() % 8u)] = 0x1000u * static_cast<uint32_t>(1u + rng() % 16u);
			if (change == 2) memory[0x4300000000ull] = static_cast<uint32_t>(rng());
			if (change == 3) gpu_pending[rng() % 4u] = true; // an earlier dispatch writes a job word
			if (change == 4) {
				// The job binding moves to the next ring slot: the guest copied the records (same bytes) or
				// wrote new ones there.
				const bool copy = rng() % 2u == 0;
				const auto next = job_base + 0x10000u;
				for (uint32_t g = 0; g < 4; g++) {
					memory[next + 4u * g] = copy ? memory[job_base + 4u * g] : static_cast<uint32_t>(rng() % 8u);
				}
				job_base = next;
				ctx      = TableContext(0x1000, job_base);
			}
			const auto read = [&](uint64_t a, uint32_t& v) {
				if (a >= job_base && a < job_base + 16u && gpu_pending[(a - job_base) / 4u]) return false;
				const auto it = memory.find(a);
				if (it == memory.end()) return false;
				v = it->second;
				return true;
			};
			const auto why   = Certify(previous, ctx, read);
			Fence      fence = why == Why::Valid ? BuildFence(info, previous) : Fence {};
			// The GPU runs the dispatch: pending writes land first, then the program reads.
			for (uint32_t g = 0; g < 4; g++) {
				if (gpu_pending[g]) {
					memory[job_base + 4u * g] = static_cast<uint32_t>(rng() % 8u);
					gpu_pending[g]             = false;
				}
			}
			std::vector<Entry> entries;
			std::vector<uint64_t> stores;
			for (uint32_t g = 0; g < 4; g++) {
				const auto slot = memory[job_base + 4u * g] % 8u;
				const auto word = memory[table + 16u * slot];
				entries.push_back({IRF::Tag(EntryKind::Bound, 0), 4u * g, 0, 1, memory[job_base + 4u * g], 0, 0, 0});
				const uint64_t at = table + 16u * slot;
				entries.push_back({IRF::Tag(EntryKind::Address, 1), static_cast<uint32_t>(at), static_cast<uint32_t>(at >> 32u), 1, word, 0, 0, 0});
				const auto v = MakeVsharp(0x4000000000ull + word, 0, 0x800, 3);
				entries.push_back({IRF::Tag(EntryKind::Vsharp, 0), 0, 0, 4, v[0], v[1], v[2], v[3]});
				stores.push_back(0x4000000000ull + word + 4u * (rng() % 0x200u)); // a store inside the V#
			}
			if (why == Why::Valid) {
				valid++;
				misses += CheckWrites(fence, {}, 16384, stores, false).Any() ? 1u : 0u;
			} else {
				invalid++;
			}
			previous = BuildWitness(info, ctx, entries, static_cast<uint32_t>(entries.size()), 16384);
		}
	}
	Check(valid > 5000 && invalid > 1000, "schedule model: both outcomes occur (" + std::to_string(valid) + " valid, " +
	                                          std::to_string(invalid) + " not)");
	Check(misses == 0, "schedule model: 0 stores outside a certified fence, moving ring bindings included (" +
	                       std::to_string(misses) + ")");
}

void TestLine() {
	Counters c;
	c.settles = 10;
	c.eligible = 8;
	c.valid = 6;
	c.why[static_cast<size_t>(Why::Value)] = 2;
	char line[1536];
	const int n = FormatLine(line, sizeof(line), Mode::Verify, c, 10.0);
	const std::string text(line, n > 0 ? static_cast<size_t>(n) : 0u);
	Check(text.find("BdaFence 10s: mode verify | settles 10 eligible 8 cert valid 6") == 0 &&
	          text.find("value 2") != std::string::npos && text.find("fence miss 0 settles") != std::string::npos,
	      "line: counters and reasons");
	Check(ParseMode(nullptr) == Mode::Off && ParseMode("0") == Mode::Off && ParseMode("verify") == Mode::Verify &&
	          ParseMode("1") == Mode::On,
	      "mode parsing");
	Check(AgeBucket(500000) == 0 && AgeBucket(3000000) == 1 && AgeBucket(10000000) == 2 && AgeBucket(20000000) == 3,
	      "reader age buckets");
}

void TestContextDiff() {
	const auto a = TableContext();
	Check(!DiffContext(a, a).Any(), "diff: same context, nothing moved");
	auto d = DiffContext(a, TableContext(0x1000, 0x4100010000ull));
	Check(d.binding_base && !d.binding_other && !d.user_data && d.text.find("bind0 base") != std::string::npos,
	      "diff: a moved binding base is told apart");
	auto b = TableContext();
	b.bindings[0].second[2] = 0x2000;
	d = DiffContext(a, b);
	Check(d.binding_other && !d.binding_base, "diff: num_records changed: binding-other");
	d = DiffContext(a, TableContext(0x1004));
	Check(d.user_data && d.text.find("ud4 0x1000->0x1004") != std::string::npos, "diff: user data register named");
	const auto v = DescribeVsharp(MakeVsharp(0x4000005000ull, 0, 0x800, 3));
	Check(v.find("base 0x4000005000 records 0x800 stride 0 mode 3") == 0, "describe V#");
}

void TestFlipGate() {
	FlipGate gate;
	Check(!gate.TakeGated(5), "flip gate: an ungated request completes directly");
	gate.Gate(5);
	gate.Gate(6);
	Check(gate.Gated() == 2 && !gate.AnyReady(), "flip gate: two gated, none ready");
	Check(gate.TakeGated(6) && gate.TakeGated(5) && gate.AnyReady(), "flip gate: completed ticks move to ready");
	const auto ready = gate.TakeReady();
	Check(ready == std::vector<uint64_t> {6, 5} && !gate.AnyReady() && gate.Gated() == 0, "flip gate: ready taken once, in order");
	Check(!gate.TakeGated(5), "flip gate: a request is gated once");
}

// F8 (KYTY_BDA_FENCE_BOUNDED): the unbounded-writer mark and its undo by a certified lazy fence settle.
void TestUnboundedMark() {
	UnboundedMark mark;
	uint64_t      unbounded = 7; // an older unbounded writer (tick 7)
	mark.Mark(unbounded, 10, 0xb809);
	Check(unbounded == 10, "F8: a mark sets the open recording");
	Check(mark.RestoreForFence(unbounded, 0xb809) && unbounded == 7, "F8: the certified program's own mark is undone");
	Check(!mark.RestoreForFence(unbounded, 0xb809) && unbounded == 7, "F8: a mark is undone once");
	mark.Mark(unbounded, 11, 0xb809);
	Check(!mark.RestoreForFence(unbounded, 0x3370) && unbounded == 11, "F8: another program's mark stays");
	mark.Mark(unbounded, 12, 0);
	Check(!mark.RestoreForFence(unbounded, 0xb809) && unbounded == 12, "F8: a mark of several/unknown writers stays");
	// an uncertified writer marked the open recording first: undoing the certified one keeps it unbounded
	unbounded = 3;
	mark.Mark(unbounded, 20, 0xaaaa); // uncertified (its settle is synchronous: no restore call)
	mark.Mark(unbounded, 20, 0xb809);
	Check(mark.RestoreForFence(unbounded, 0xb809) && unbounded == 20, "F8: an earlier uncertified writer in the recording keeps it");
	// re-marked after the certified commit (another address writer before the settle): nothing undone
	unbounded = 3;
	mark.Mark(unbounded, 30, 0xb809);
	mark.Mark(unbounded, 30, 0xcccc);
	Check(!mark.RestoreForFence(unbounded, 0xb809) && unbounded == 30, "F8: a later mark wins");
	// the tick moved on its own (the mark is stale): nothing undone
	unbounded = 3;
	mark.Mark(unbounded, 40, 0xb809);
	unbounded = 41;
	Check(!mark.RestoreForFence(unbounded, 0xb809) && unbounded == 41, "F8: a stale mark is not applied");
}

// F8 schedule model: random commits of certified (lazy, restore) and uncertified (synchronous) address writers,
// recording submissions between a commit and its settle, and stray settles. Invariant after every step: the
// unbounded tick equals the newest tick holding an uncertified address writer (or the start value): never
// lower (unsafe: a readback could skip a recording with untracked writes), never higher (a certified writer no
// longer pins readbacks once its own mark is undone). `restore` is the undo under test (mutants plug in here).
template <typename Restore>
int UnboundedScheduleViolations(Restore&& restore, int rounds) {
	std::mt19937_64 rng(0x5eedf8ull);
	int             bad = 0;
	for (int round = 0; round < rounds; round++) {
		UnboundedMark mark;
		uint64_t      tick = 1, unbounded = 0, reference = 0;
		for (int step = 0; step < 64; step++) {
			const auto     op   = rng() % 7;
			const uint64_t hash = 0x100 + rng() % 3;
			if (op == 0) {
				tick++; // the recording is submitted
			} else if (op == 1) {
				mark.Mark(unbounded, tick, hash); // certified: commit, dispatch, lazy fence settle
				(void)restore(mark, unbounded, hash);
			} else if (op == 2) {
				mark.Mark(unbounded, tick, hash); // certified, an upload submits the recording before the settle
				tick++;
				(void)restore(mark, unbounded, hash);
			} else if (op == 3) {
				mark.Mark(unbounded, tick, 0x900 + rng() % 2); // uncertified: stays unbounded (its settle drains)
				reference = tick;
			} else if (op == 4) {
				mark.Mark(unbounded, tick, 0); // several address writers in one command
				reference = tick;
			} else if (op == 5) {
				mark.Mark(unbounded, tick, hash); // certified commit, then an uncertified one, then the settle
				mark.Mark(unbounded, tick, 0x900);
				reference = tick;
				(void)restore(mark, unbounded, hash);
			} else {
				(void)restore(mark, unbounded, hash); // a stray settle (no own mark): must not lower it
			}
			if (unbounded != reference) {
				bad++;
				break;
			}
		}
	}
	return bad;
}

void TestUnboundedScheduleModel() {
	const auto real = [](UnboundedMark& m, uint64_t& u, uint64_t h) { return m.RestoreForFence(u, h); };
	Check(UnboundedScheduleViolations(real, 2000) == 0,
	      "F8 schedule model: 2,000 schedules, unbounded tick == newest uncertified writer");
	// mutants: the undo ignores the owner / the newest-mark test / consumes nothing
	const auto no_owner = [](UnboundedMark& m, uint64_t& u, uint64_t) {
		const bool ok = m.valid && u == m.tick;
		m.valid       = false;
		if (ok) u = m.prev;
		return ok;
	};
	const auto to_zero = [](UnboundedMark& m, uint64_t& u, uint64_t h) {
		const bool ok = m.valid && m.hash == h && u == m.tick;
		m.valid       = false;
		if (ok) u = 0; // forgets an older uncertified writer
		return ok;
	};
	const auto never = [](UnboundedMark& m, uint64_t&, uint64_t) {
		m.valid = false;
		return false;
	};
	Check(UnboundedScheduleViolations(no_owner, 2000) > 0, "F8 mutant caught: undo without the owner check");
	Check(UnboundedScheduleViolations(to_zero, 2000) > 0, "F8 mutant caught: undo to 0 instead of the previous writer");
	Check(UnboundedScheduleViolations(never, 2000) > 0, "F8 mutant caught: no undo (the certified writer keeps pinning)");
}

void TestBoundedLine() {
	Counters c;
	char     line[1536];
	int      n = FormatLine(line, sizeof(line), Mode::On, c, 10.0);
	Check(std::string(line, n > 0 ? static_cast<size_t>(n) : 0u).find("bounded") == std::string::npos,
	      "F8 line: no suffix while the switch never acted");
	c.bounded      = 5;
	c.bounded_kept = 2;
	n              = FormatLine(line, sizeof(line), Mode::On, c, 10.0);
	const std::string text(line, n > 0 ? static_cast<size_t>(n) : 0u);
	const std::string suffix = " | bounded 5 kept 2";
	Check(text.size() > suffix.size() && text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0 &&
	          text.find("BdaFence 10s: mode on") == 0,
	      "F8 line: bounded / kept counted at the end");
}

} // namespace


// nps5 ryhitch KYTY_BDA_SYNC_EXACT: the fence of a dispatch from its own witness log (V# entries only).
void TestOwnFence() {
	const auto info    = TableInfo();
	auto       entries = TableEntries(3, 0x5000);
	auto       more    = TableEntries(5, 0x9000);
	more[0][1]         = 0x44; // the second job's record
	entries.insert(entries.end(), more.begin(), more.end());
	auto own = OwnFence(info, entries, static_cast<uint32_t>(entries.size()), 16384);
	Check(own.ok && own.ranges.size() == 2 && own.Contains(0x4000005000ull) && own.Contains(0x40000097fcull) &&
	          !own.Contains(0x4000007000ull),
	      "own fence: the union of the logged V#s' extents");
	// No context is needed: an incomplete or changed context does not matter for the dispatch's own log.
	auto with_ctx = BuildWitness(info, TableContext(), entries, static_cast<uint32_t>(entries.size()), 16384);
	Check(with_ctx.why == Why::Valid && BuildFence(info, with_ctx).ranges == own.ranges,
	      "own fence: same as the fence of the full witness");
	Check(!OwnFence(info, entries, 20000, 16384).ok, "own fence: an overflowed log gives none");
	auto truncated = entries;
	truncated.pop_back();
	Check(!OwnFence(info, truncated, static_cast<uint32_t>(entries.size()), 16384).ok,
	      "own fence: fewer entries than logged gives none");
	auto shape = entries;
	shape[2][0] = IRF::Tag(EntryKind::Vsharp, 7); // a V# source the program does not have
	Check(!OwnFence(info, shape, static_cast<uint32_t>(shape.size()), 16384).ok, "own fence: unknown V# source gives none");
	auto badcount  = entries;
	badcount[2][3] = 3; // a V# entry must carry four words
	Check(!OwnFence(info, badcount, static_cast<uint32_t>(badcount.size()), 16384).ok,
	      "own fence: a V# entry without four words gives none");
	auto unbounded = entries;
	const auto v1  = MakeVsharp(0x4000005000ull, 0, 0x800, 1); // OOB_SELECT 1: offset not bounded
	unbounded[2]   = {IRF::Tag(EntryKind::Vsharp, 0), 0, 0, 4, v1[0], v1[1], v1[2], v1[3]};
	Check(!OwnFence(info, unbounded, static_cast<uint32_t>(unbounded.size()), 16384).ok,
	      "own fence: an unbounded V# extent gives none");
	auto ineligible     = info;
	ineligible.eligible = false;
	Check(!OwnFence(ineligible, entries, static_cast<uint32_t>(entries.size()), 16384).ok, "own fence: ineligible gives none");
	auto empty = OwnFence(info, {}, 0, 16384);
	Check(empty.ok && empty.ranges.empty(), "own fence: an empty log gives an empty fence");
	std::vector<uint64_t> pages {0x4000004000ull};
	Check(CheckWrites(empty, pages, 16384, {}, false).Any(), "own fence: a written page outside an empty fence misses");
	// The settle takes only page bytes inside the own fence (bdaFenceExact.h on the normalized ranges).
	const auto exact = Libs::Graphics::BdaFenceExact::Normalize(own.ranges);
	Check(Libs::Graphics::BdaFenceExact::BytesInside(exact, 0x4000004000ull, 0x4000008000ull) == 0x804,
	      "own fence: 0x804 of the 16 KiB page are taken (V# 0x800 bytes + last dword widening)");
}

// nps5 ryhitch KYTY_BDA_FENCE_HISTORY: certificate against earlier witnesses.
void TestWitnessHistory() {
	const auto info = TableInfo();
	std::map<uint64_t, uint32_t> memory {{0x4100000040ull, 3}, {0x4200000030ull, 0x5000}, {0x4200000050ull, 0x9000}};
	const auto read = [&](uint64_t a, uint32_t& v) {
		const auto it = memory.find(a);
		if (it == memory.end()) return false;
		v = it->second;
		return true;
	};
	const auto e9   = TableEntries(3, 0x5000);
	const auto w9   = BuildWitness(info, TableContext(0x1000, 0x4100000000ull, {16, 9, 1}), e9, static_cast<uint32_t>(e9.size()), 16384);
	const auto e10  = TableEntries(5, 0x9000);
	auto       c10  = TableContext(0x1000, 0x4100000000ull, {16, 10, 1});
	c10.bindings[0].second[2] = 0x1100; // the job binding grew with the job count
	const auto w10  = BuildWitness(info, c10, e10, static_cast<uint32_t>(e10.size()), 16384);
	WitnessHistory h;
	h.Push(w9, 8);
	h.Push(Witness {}, 8); // an invalid witness is not kept
	Check(h.Size() == 1, "history: only valid witnesses are kept");
	uint32_t tries = 0;
	// Newest witness is w10 (10 jobs); the dispatch is back to 9 jobs with the same records: w9 certifies.
	Check(Certify(w10, TableContext(), read) == Why::Context, "history: the newest witness (other job count) fails: context");
	Check(h.Find(TableContext(), read, 8, tries) == 0 && tries == 1, "history: the earlier 9-job witness certifies");
	// Relocated ring binding: the 9-job records at the new base certify too.
	memory[0x4100010040ull] = 3;
	Check(h.Find(TableContext(0x1000, 0x4100010000ull), read, 8, tries) == 0, "history: moved binding, same bytes: certifies");
	memory[0x4100010040ull] = 4;
	Check(h.Find(TableContext(0x1000, 0x4100010000ull), read, 8, tries) == -1 && tries == 1,
	      "history: moved binding, other job record: no certificate");
	// A table word the earlier dispatch read changed: no stale fence.
	memory[0x4200000030ull] = 0x6000;
	Check(h.Find(TableContext(), read, 8, tries) == -1, "history: a witnessed table word changed: no certificate");
	memory[0x4200000030ull] = 0x5000;
	// Only witnesses with the same context are tried; none: 0 tries.
	Check(h.Find(TableContext(0x1004), read, 8, tries) == -1 && tries == 0, "history: user data changed: nothing tried");
	auto incomplete       = TableContext();
	incomplete.incomplete = true;
	Check(h.Find(incomplete, read, 8, tries) == -1 && tries == 0, "history: incomplete context: nothing tried");
	// Repeats move to the front; capacity bounds the list; max_tries bounds the work.
	h.Push(w10, 8);
	h.Push(w9, 8);
	Check(h.Size() == 2 && SameShape(h.At(0), w9) && SameShape(h.At(1), w10), "history: a repeat moves to the front");
	auto w9moved = w9;
	w9moved.context.bindings[0].second[0] += 0x100; // the same shape at another ring slot
	h.Push(w9moved, 8);
	Check(h.Size() == 2, "history: the same shape at a moved binding is one entry");
	for (uint32_t i = 0; i < 12; i++) {
		auto e  = TableEntries(i % 8u, 0x1000u * (i + 1u));
		auto ci = TableContext(0x1000, 0x4100000000ull, {16, 20u + i, 1});
		h.Push(BuildWitness(info, ci, e, static_cast<uint32_t>(e.size()), 16384), 8);
	}
	Check(h.Size() == 8, "history: capacity 8");
	h.Trim(3);
	Check(h.Size() == 3, "history: trim to a smaller capacity");
	Check(h.Find(TableContext(0x1000, 0x4100000000ull, {16, 31, 1}), read, 0, tries) == -1 && tries == 0,
	      "history: max_tries 0 tries nothing");
}

// End to end: jobs[g] for g < count selects slot -> table V#; the job count moves between 2..4 (dispatch size and
// the job binding's num_records with it), records change, the ring moves, earlier GPU work rewrites job words.
// Whenever the history certifies, the dispatch's stores stay in the fence of that witness; a mutant history
// that ignores the value compare (any same-context witness) is caught.
void TestHistoryScheduleModel() {
	uint64_t valid = 0, by_history = 0, invalid = 0, misses = 0, mutant_misses = 0;
	auto     info = TableInfo();
	for (uint32_t seed = 0; seed < 2000; seed++) {
		std::mt19937_64 rng(seed + 77u);
		uint64_t       job_base = 0x4100000000ull;
		const uint64_t table    = 0x4200000000ull;
		std::map<uint64_t, uint32_t> memory;
		for (uint32_t g = 0; g < 4; g++) memory[job_base + 4u * g] = static_cast<uint32_t>(rng() % 8u);
		for (uint32_t s = 0; s < 8; s++) memory[table + 16u * s] = 0x1000u * (s + 1u);
		std::vector<bool> gpu_pending(4, false);
		uint32_t          count = 4;
		const auto ctx_of = [&](uint64_t base, uint32_t n) {
			auto c = TableContext(0x1000, base, {16, n, 1});
			c.bindings[0].second[2] = 4u * n; // num_records follows the job count
			return c;
		};
		Witness        previous;
		WitnessHistory history;
		std::vector<Witness> all; // the mutant's pool
		for (int step = 0; step < 16; step++) {
			const auto change = rng() % 7u;
			if (change == 0) memory[job_base + 4u * (rng() % 4u)] = static_cast<uint32_t>(rng() % 8u);
			if (change == 1) memory[table + 16u * (rng() % 8u)] = 0x1000u * static_cast<uint32_t>(1u + rng() % 16u);
			if (change == 2) gpu_pending[rng() % 4u] = true;
			if (change == 3 || change == 4) count = 2u + static_cast<uint32_t>(rng() % 3u); // the camera moved
			if (change == 5) {
				const bool copy = rng() % 2u == 0;
				const auto next = job_base + 0x10000u;
				for (uint32_t g = 0; g < 4; g++) {
					memory[next + 4u * g] = copy ? memory[job_base + 4u * g] : static_cast<uint32_t>(rng() % 8u);
				}
				job_base = next;
			}
			const auto ctx  = ctx_of(job_base, count);
			const auto read = [&](uint64_t a, uint32_t& v) {
				if (a >= job_base && a < job_base + 16u && gpu_pending[(a - job_base) / 4u]) return false;
				const auto it = memory.find(a);
				if (it == memory.end()) return false;
				v = it->second;
				return true;
			};
			auto     why  = Certify(previous, ctx, read);
			Fence    fence = why == Why::Valid ? BuildFence(info, previous) : Fence {};
			bool     hist  = false;
			uint32_t tries = 0;
			if (why != Why::Valid) {
				const int found = history.Find(ctx, read, 8, tries);
				if (found >= 0) {
					fence = BuildFence(info, history.At(static_cast<size_t>(found)));
					why   = Why::Valid;
					hist  = true;
				}
			}
			// Mutant: the newest same-context witness of the whole run, no word check.
			Fence mutant;
			for (auto it = all.rbegin(); it != all.rend(); ++it) {
				if (SameExceptBindingBases(it->context, ctx) || it->context == ctx) {
					mutant = BuildFence(info, *it);
					break;
				}
			}
			for (uint32_t g = 0; g < 4; g++) {
				if (gpu_pending[g]) {
					memory[job_base + 4u * g] = static_cast<uint32_t>(rng() % 8u);
					gpu_pending[g]             = false;
				}
			}
			std::vector<Entry>    entries;
			std::vector<uint64_t> stores;
			for (uint32_t g = 0; g < count; g++) {
				const auto slot = memory[job_base + 4u * g] % 8u;
				const auto word = memory[table + 16u * slot];
				entries.push_back({IRF::Tag(EntryKind::Bound, 0), 4u * g, 0, 1, memory[job_base + 4u * g], 0, 0, 0});
				const uint64_t at = table + 16u * slot;
				entries.push_back({IRF::Tag(EntryKind::Address, 1), static_cast<uint32_t>(at), static_cast<uint32_t>(at >> 32u), 1, word, 0, 0, 0});
				const auto v = MakeVsharp(0x4000000000ull + word, 0, 0x800, 3);
				entries.push_back({IRF::Tag(EntryKind::Vsharp, 0), 0, 0, 4, v[0], v[1], v[2], v[3]});
				stores.push_back(0x4000000000ull + word + 4u * (rng() % 0x200u));
			}
			if (why == Why::Valid) {
				valid++;
				by_history += hist ? 1u : 0u;
				misses += CheckWrites(fence, {}, 16384, stores, false).Any() ? 1u : 0u;
			} else {
				invalid++;
			}
			if (mutant.ok) mutant_misses += CheckWrites(mutant, {}, 16384, stores, false).Any() ? 1u : 0u;
			// Own fence of this dispatch (KYTY_BDA_SYNC_EXACT) always holds its stores.
			const auto own = OwnFence(info, entries, static_cast<uint32_t>(entries.size()), 16384);
			misses += own.ok && !CheckWrites(own, {}, 16384, stores, false).Any() ? 0u : 1u;
			auto next = BuildWitness(info, ctx, entries, static_cast<uint32_t>(entries.size()), 16384);
			history.Push(std::move(previous), 8);
			previous = next;
			all.push_back(next);
		}
	}
	Check(valid > 5000 && by_history > 1000 && invalid > 1000,
	      "history model: newest, history and failed certificates all occur (" + std::to_string(valid) + " valid, " +
	          std::to_string(by_history) + " by history, " + std::to_string(invalid) + " not)");
	Check(misses == 0, "history model: 0 stores outside a certified or own fence (" + std::to_string(misses) + ")");
	Check(mutant_misses > 0, "history model: a history without the word check misses (caught: " + std::to_string(mutant_misses) + ")");
}

int main() {
	TestExtentRules();
	TestModeOneMutant();
	TestExtentProperty();
	TestInfoEncoding();
	TestMakeContext();
	TestWitnessAndCertificate();
	TestMissCheck();
	TestScheduleModel();
	TestLine();
	TestFlipGate();
	TestContextDiff();
	TestUnboundedMark();
	TestUnboundedScheduleModel();
	TestBoundedLine();
	TestOwnFence();
	TestWitnessHistory();
	TestHistoryScheduleModel();
	std::printf("bda_fence_tests: %d checks, %d failures\n", g_checks, g_failures);
	return g_failures == 0 ? 0 : 1;
}
