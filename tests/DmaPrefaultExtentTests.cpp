// KYTY_DMA_PREFAULT_EXTENT_KB (graphics/host_gpu/renderer/cache/dmaPrefaultExtent.h).
// CPU only, synthetic data, no Vulkan device:
//  - the switch value (KiB, decimal, clamped, anything else off);
//  - the extent rule on a synthetic mapping table: a base that is not 64 KiB aligned or not mapped,
//    a base at a mapping start, a base inside a merged mapping, runs of 64 KiB mappings, a gap, a
//    non-GPU mapping, the cap, the address-space end;
//  - the memo (generation change, other base, collisions);
//  - a first-touch model of the PPSA34056 table (a 1 MiB table of 64 KiB mappings, a page table that
//    reads zero for pages without a buffer, a compute pass reading entries deep in the table through
//    its base pointer): with the extent prefault no read ever sees zero; with KYTY_DMA_PREFAULT_KB's
//    64 KiB span alone (the sk2 run) and with three rule mutations the zero reads come back.

#include "graphics/host_gpu/renderer/cache/dmaPrefaultExtent.h"

#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace Libs::Graphics::DmaPrefaultExtent;

int g_checks   = 0;
int g_failures = 0;

void Check(bool condition, const std::string& what) {
	g_checks++;
	if (!condition) {
		std::printf("DmaPrefaultExtentTests: failed: %s\n", what.c_str());
		g_failures++;
	}
}

constexpr uint64_t K64 = 0x10000;

struct Mapping {
	uint64_t size = 0;
	bool     gpu  = true;
};

// Guest mappings by start (never overlapping).
struct Space {
	std::map<uint64_t, Mapping> maps;
	int                         queries = 0;
	bool Query(uint64_t a, uint64_t* start, uint64_t* size) {
		queries++;
		auto it = maps.upper_bound(a);
		if (it == maps.begin()) return false;
		--it;
		if (a - it->first >= it->second.size || !it->second.gpu) return false;
		*start = it->first;
		*size  = it->second.size;
		return true;
	}
	auto Q() {
		return [this](uint64_t a, uint64_t* s, uint64_t* n) { return Query(a, s, n); };
	}
};

void TestParse() {
	Check(ParseBytes(nullptr) == 0, "unset off");
	Check(ParseBytes("") == 0, "empty off");
	Check(ParseBytes("0") == 0, "0 off");
	Check(ParseBytes("64") == 64u << 10u, "64 KiB");
	Check(ParseBytes("4096") == 4096u << 10u, "4 MiB");
	Check(ParseBytes("99999999") == MaxKb << 10u, "clamped to MaxKb");
	Check(ParseBytes("1x") == 0, "garbage off");
	Check(ParseBytes("-5") == 0, "negative off");
}

void TestExtent() {
	Space s;
	for (uint64_t i = 0; i < 16; i++) s.maps[0x4084000000 + i * K64] = {K64, true}; // 1 MiB run
	s.maps[0x4084200000] = {K64, true};                                              // after a gap
	const auto MiB = uint64_t {1} << 20u;
	Check(Extent(0x4084000000, 64 * MiB, s.Q()) == MiB, "run of 16 x 64 KiB from its start = 1 MiB");
	Check(Extent(0x4084000000, 256u << 10u, s.Q()) == 256u << 10u, "cap clips");
	Check(Extent(0x4084040000, 64 * MiB, s.Q()) == MiB - 0x40000, "a base later in the run");
	Check(Extent(0x4084001000, 64 * MiB, s.Q()) == 0, "not 64 KiB aligned: not a base");
	Check(Extent(0x4084100000, 64 * MiB, s.Q()) == 0, "unmapped base");
	Check(Extent(0x4084200000, 64 * MiB, s.Q()) == K64, "single mapping after the gap");
	Check(Extent(0, 64 * MiB, s.Q()) == 0, "null");
	Check(Extent(0x4084000000, 0, s.Q()) == 0, "cap 0 off");
	// A non-GPU mapping stops the run; a non-GPU base is no base.
	s.maps[0x4084300000] = {K64, true};
	s.maps[0x4084310000] = {K64, false};
	s.maps[0x4084320000] = {K64, true};
	Check(Extent(0x4084300000, 64 * MiB, s.Q()) == K64, "non-GPU neighbour stops the run");
	Check(Extent(0x4084310000, 64 * MiB, s.Q()) == 0, "non-GPU base");
	// A merged mapping (one range of 2 MiB) with the base inside it.
	Space m;
	m.maps[0x5000000000] = {2 * MiB, true};
	Check(Extent(0x5000100000, 64 * MiB, m.Q()) == MiB, "base inside a merged range: its rest");
	// Address-space end: no wrap.
	Space e;
	e.maps[0xffffffffffff0000ull] = {K64, true};
	Check(Extent(0xffffffffffff0000ull, 64 * MiB, e.Q()) == K64, "end of the address space, no wrap");
	// Query count bounded by the cap: a long run is not walked past it.
	Space l;
	for (uint64_t i = 0; i < 4096; i++) l.maps[0x6000000000 + i * K64] = {K64, true};
	l.queries = 0;
	Check(Extent(0x6000000000, MiB, l.Q()) == MiB && l.queries <= 17, "walk stops at the cap");
}

void TestMemo() {
	Memo     memo;
	uint64_t x = 0;
	Check(!memo.Find(0x4084000000, 7, &x), "empty memo");
	memo.Store(0x4084000000, 7, 0x100000);
	Check(memo.Find(0x4084000000, 7, &x) && x == 0x100000, "hit");
	Check(!memo.Find(0x4084000000, 8, &x), "generation change misses");
	Check(!memo.Find(0x4080000000, 7, &x), "other base misses");
	memo.Store(0x4080000000, 7, 0x20000);
	Check(memo.Find(0x4080000000, 7, &x) && x == 0x20000, "second base");
	// Collisions only evict, never answer for another base.
	int wrong = 0;
	for (uint64_t i = 0; i < 1000; i++) {
		const uint64_t b = 0x7000000000 + i * K64 * 37;
		memo.Store(b, 1, i + 1);
		uint64_t v = 0;
		if (memo.Find(b, 1, &v) && v != i + 1) wrong++;
		if (memo.Find(b + K64, 1, &v)) wrong++;
	}
	Check(wrong == 0, "memo never answers for another base");
}

// ---- first-touch model ----------------------------------------------------------------------
constexpr uint64_t kPage = 0x4000; // the buffer cache's 16 KiB pages

enum class Mutation { None, SpanOnly64K, StartOnlyNoRun, CapAt64K, IgnoreGeneration };

struct Model {
	Space              space;
	std::set<uint64_t> resident; // pages with a buffer
	Memo               memo;
	uint64_t           generation = 1;
	uint64_t           zero_reads = 0;
	void MakeResident(uint64_t a, uint64_t n) {
		for (uint64_t p = a & ~(kPage - 1); p < a + n; p += kPage) {
			uint64_t s = 0, z = 0;
			if (space.Query(p, &s, &z)) resident.insert(p); // committed GPU pages only
		}
	}
	void Prefault(uint64_t pointer, Mutation m) {
		const uint64_t span = 64u << 10u; // KYTY_DMA_PREFAULT_KB=64 (sk2)
		MakeResident(pointer, span);
		if (m == Mutation::SpanOnly64K) return;
		uint64_t cap = 4096u << 10u;
		if (m == Mutation::CapAt64K) cap = K64;
		uint64_t extent = 0;
		const uint64_t gen = m == Mutation::IgnoreGeneration ? 0 : generation;
		if (!memo.Find(pointer, gen, &extent)) {
			if (m == Mutation::StartOnlyNoRun) {
				uint64_t s = 0, z = 0;
				extent = space.Query(pointer, &s, &z) && s == pointer ? z : 0;
			} else {
				extent = Extent(pointer, cap, space.Q());
			}
			memo.Store(pointer, gen, extent);
		}
		if (extent > span) MakeResident(pointer + span, extent - span);
	}
	void Read(uint64_t a) {
		if (resident.count(a & ~(kPage - 1)) == 0) {
			zero_reads++;                        // the page reads zero this time
			resident.insert(a & ~(kPage - 1));   // the fault makes the buffer for the next frame
		}
	}
	void Map(uint64_t a) {
		space.maps[a] = {K64, true};
		generation++;
	}
};

uint64_t RunModel(Mutation m, uint32_t seed) {
	Model           md;
	std::mt19937_64 rng(seed);
	const uint64_t  table = 0x4084000000;
	// Loading: the table's 64 KiB pages are mapped one by one over the first frames, the pass reads
	// only the first entries then.
	for (int frame = 0; frame < 3000; frame++) {
		if (frame % 40 == 0 && frame / 40 < 16) md.Map(table + static_cast<uint64_t>(frame / 40) * K64);
		md.Prefault(table, m);
		const int reads = frame < 900 ? 2 : 6;
		for (int r = 0; r < reads; r++) {
			// Gameplay: entries anywhere in the mapped part of the table (deep indexing).
			const uint64_t mapped = std::min<uint64_t>(16, static_cast<uint64_t>(frame / 40 + 1)) * K64;
			const uint64_t limit  = frame < 900 ? 0x8000 : mapped;
			md.Read(table + (rng() % limit & ~uint64_t {15}));
		}
	}
	return md.zero_reads;
}

void TestModel() {
	const uint64_t fixed = RunModel(Mutation::None, 1207);
	Check(fixed == 0, "extent prefault: no zero read (" + std::to_string(fixed) + ")");
	const uint64_t span = RunModel(Mutation::SpanOnly64K, 1207);
	Check(span > 0, "64 KiB span alone (sk2): zero reads come back (" + std::to_string(span) + ")");
	Check(RunModel(Mutation::StartOnlyNoRun, 1207) > 0, "mutant: base mapping only, no run");
	Check(RunModel(Mutation::CapAt64K, 1207) > 0, "mutant: cap 64 KiB");
	Check(RunModel(Mutation::IgnoreGeneration, 1207) > 0, "mutant: memo ignores new mappings");
	for (uint32_t seed = 1; seed <= 20; seed++) {
		Check(RunModel(Mutation::None, seed) == 0, "seed " + std::to_string(seed) + ": no zero read");
	}
}

} // namespace

int main() {
	TestParse();
	TestExtent();
	TestMemo();
	TestModel();
	std::printf("DmaPrefaultExtentTests: %d checks, %d failures\n", g_checks, g_failures);
	return g_failures == 0 ? 0 : 1;
}
