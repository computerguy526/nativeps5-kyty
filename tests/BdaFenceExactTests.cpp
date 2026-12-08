// nps5 ryrestart: KYTY_BDA_FENCE_EXACT (renderer/cache/bdaFenceExact.h + bdaLazySettle.h RecordPending), header
// only, synthetic addresses, no GPU, no game data. Standalone:
//   clang++ -std=c++20 -O2 -Isrc tests/BdaFenceExactTests.cpp -o /tmp/bda_fence_exact_tests && /tmp/bda_fence_exact_tests
// CMake target: bda_fence_exact_tests. `--mutants` also runs rule mutations of Normalize / ForEachInside that the
// checks must catch.
//
// Checked: the switch parse; Normalize (order, merge of overlapping and touching ranges, dword widening, empty
// ranges, the address-space end); ForEachInside / ForEachOutside against a byte model (a partition of the page,
// inside = exactly the fence bytes) on 3,000 random fences; RecordPending: R1 ownership and R2 publication without
// `exact` (the pages, as before), with it (only the fence bytes, publication by ranges), the fallback for Ops
// without BeginPublicationRanges (the pages), the finish rules (pages of the prediction are not taken again, a late
// page outside it is taken whole); and the case that motivated the switch: code bytes sharing a cache page with a
// fence stay unowned and unpublished.
#include "graphics/host_gpu/renderer/cache/bdaLazySettle.h"

#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

using namespace Libs::Graphics;
using namespace Libs::Graphics::BdaLazySettle;
using Ranges = BdaFenceExact::Ranges;

static int g_checks = 0, g_failed = 0;
static bool g_quiet = false;
#define CHECK(c)                                                                                   \
	do {                                                                                           \
		g_checks++;                                                                                \
		if (!(c)) {                                                                                \
			g_failed++;                                                                            \
			if (!g_quiet) std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                \
		}                                                                                          \
	} while (0)

namespace {

// --- the rules under test, with optional mutations (--mutants) ---
int g_mutant = 0; // 0 = the header's rules
Ranges NormalizeM(const Ranges& in) {
	if (g_mutant == 1) { // no dword widening
		Ranges out;
		for (const auto& r: in) if (r.first < r.second) out.push_back(r);
		std::sort(out.begin(), out.end());
		Ranges merged;
		for (const auto& r: out) {
			if (!merged.empty() && r.first <= merged.back().second) merged.back().second = std::max(merged.back().second, r.second);
			else merged.push_back(r);
		}
		return merged;
	}
	if (g_mutant == 2) { // no merge: overlapping ranges stay separate
		Ranges out;
		for (const auto& [b, e]: in) if (b < e) out.emplace_back(b & ~uint64_t {3}, (e + 3u) & ~uint64_t {3});
		std::sort(out.begin(), out.end());
		return out;
	}
	return BdaFenceExact::Normalize(in);
}
template <typename Emit>
void InsideM(const Ranges& exact, uint64_t begin, uint64_t end, Emit&& emit) {
	if (g_mutant == 3) { // emits the whole range when any fence range touches it (the page rule)
		bool any = false;
		BdaFenceExact::ForEachInside(exact, begin, end, [&](uint64_t, uint64_t) { any = true; });
		if (any) emit(begin, end);
		return;
	}
	if (g_mutant == 4) { // starts the search at the first range, misses a range starting before `begin`
		for (const auto& [b, e]: exact) {
			if (b >= begin && b < end) emit(b, std::min(e, end));
		}
		return;
	}
	BdaFenceExact::ForEachInside(exact, begin, end, emit);
}

struct Rng {
	uint64_t s;
	uint32_t Next() {
		s = s * 6364136223846793005ull + 1442695040888963407ull;
		return static_cast<uint32_t>(s >> 33u);
	}
	uint64_t Below(uint64_t n) { return Next() % n; }
};

void TestParse() {
	using BdaFenceExact::Mode;
	CHECK(BdaFenceExact::ParseMode(nullptr) == Mode::Off);
	CHECK(BdaFenceExact::ParseMode("") == Mode::Off);
	CHECK(BdaFenceExact::ParseMode("0") == Mode::Off);
	CHECK(BdaFenceExact::ParseMode("1") == Mode::On);
	CHECK(BdaFenceExact::ParseMode("on") == Mode::On);
	CHECK(BdaFenceExact::ParseMode("2") == Mode::Verify);
	CHECK(BdaFenceExact::ParseMode("verify") == Mode::Verify);
	CHECK(BdaFenceExact::ParseMode("3") == Mode::VerifyExit);
	CHECK(BdaFenceExact::ParseMode("exit") == Mode::VerifyExit);
	CHECK(BdaFenceExact::ParseMode("yes") == Mode::Off);
	CHECK(BdaFenceExact::ParseMode("10") == Mode::Off);
}

void TestNormalize() {
	CHECK(NormalizeM({}).empty());
	CHECK(NormalizeM({{10, 10}, {20, 12}}).empty()); // empty and inverted ranges are dropped
	const auto a = NormalizeM({{0x105, 0x10a}});      // dword widening outward
	CHECK(a.size() == 1 && a[0].first == 0x104 && a[0].second == 0x10c);
	const auto b = NormalizeM({{0x200, 0x300}, {0x100, 0x180}, {0x2f0, 0x400}}); // sort + merge overlap
	CHECK(b.size() == 2 && b[0] == std::make_pair(uint64_t {0x100}, uint64_t {0x180}) &&
	      b[1] == std::make_pair(uint64_t {0x200}, uint64_t {0x400}));
	const auto c = NormalizeM({{0x100, 0x180}, {0x180, 0x200}}); // touching ranges merge
	CHECK(c.size() == 1 && c[0].first == 0x100 && c[0].second == 0x200);
	const auto d = NormalizeM({{0x100, 0x181}, {0x183, 0x200}}); // widening makes them touch
	CHECK(d.size() == 1 && d[0].first == 0x100 && d[0].second == 0x200);
	const auto e = NormalizeM({{UINT64_MAX - 5u, UINT64_MAX - 1u}}); // the address-space end
	CHECK(e.size() == 1 && e[0].first == ((UINT64_MAX - 5u) & ~uint64_t {3}) && e[0].second == UINT64_MAX);
	const auto f = NormalizeM({{0x400, 0x800}, {0x500, 0x600}}); // contained range
	CHECK(f.size() == 1 && f[0].first == 0x400 && f[0].second == 0x800);
}

// Byte model: ForEachInside / ForEachOutside partition [begin, end), inside = exactly the fence bytes.
void TestPartition() {
	constexpr uint64_t kSpace = 4096;
	Rng                rng {0x5eed1234ull};
	for (int round = 0; round < 3000; round++) {
		Ranges raw;
		const int n = static_cast<int>(rng.Below(6));
		for (int i = 0; i < n; i++) {
			const auto b = rng.Below(kSpace);
			raw.emplace_back(b, b + 1u + rng.Below(600));
		}
		const auto exact = NormalizeM(raw);
		std::vector<int> fence(kSpace + 1024, 0);
		for (const auto& [b, e]: raw) {
			for (uint64_t x = b & ~uint64_t {3}; x < ((e + 3u) & ~uint64_t {3}) && x < fence.size(); x++) fence[x] = 1;
		}
		const auto begin = rng.Below(kSpace);
		const auto end   = begin + rng.Below(kSpace - begin + 1);
		std::vector<int> seen(fence.size(), 0);
		bool ordered = true, inside_ok = true, outside_ok = true;
		uint64_t last = begin;
		InsideM(exact, begin, end, [&](uint64_t b, uint64_t e) {
			ordered &= b >= last && b < e && e <= end && b >= begin;
			last = e;
			for (uint64_t x = b; x < e; x++) { seen[x]++; inside_ok &= fence[x] == 1; }
		});
		last = begin;
		BdaFenceExact::ForEachOutside(exact, begin, end, [&](uint64_t b, uint64_t e) {
			ordered &= b >= last && b < e && e <= end;
			last = e;
			for (uint64_t x = b; x < e; x++) { seen[x]++; outside_ok &= fence[x] == 0 || g_mutant == 3; }
		});
		bool partition = true;
		for (uint64_t x = 0; x < seen.size(); x++) {
			partition &= (x >= begin && x < end) ? seen[x] == 1 : seen[x] == 0;
		}
		uint64_t inside_bytes = 0;
		for (uint64_t x = begin; x < end; x++) inside_bytes += fence[x];
		CHECK(ordered);
		CHECK(inside_ok);
		CHECK(outside_ok);
		CHECK(partition);
		CHECK(BdaFenceExact::BytesInside(exact, begin, end) == inside_bytes || g_mutant != 0);
		uint64_t inside_m = 0;
		InsideM(exact, begin, end, [&](uint64_t b, uint64_t e) { inside_m += e - b; });
		CHECK(inside_m == inside_bytes);
		if (g_failed != 0 && g_quiet) return; // a mutant is caught: stop early
	}
}

// --- RecordPending with a stub Ops ---
struct Call {
	uint64_t b, e;
	bool     operator==(const Call&) const = default;
};
struct StubOps {
	uint64_t              cur = 100, done = 0, next_token = 0, ns = 0;
	uint32_t              next_slot = 0;
	std::vector<Call>     owned;
	std::vector<Call>     published_ranges;
	std::vector<uint64_t> published_pages;
	int                   page_publications = 0, range_publications = 0, ended = 0;
	Observed              observed_next;
	bool     Complete(uint64_t tick) const { return tick <= done; }
	void     Wait(uint64_t tick) { done = std::max(done, tick); }
	uint64_t CurrentTick() const { return cur; }
	uint64_t NowNs() { return ++ns; }
	template <typename Add>
	void BuffersOf(uint64_t, Add&&) const {}
	bool Mapped(uint64_t, uint64_t) const { return true; }
	void TakeOwnership(uint64_t b, uint64_t e, uint64_t) { owned.push_back({b, e}); }
	uint64_t BeginPublication(const PageSet& store, uint64_t) {
		page_publications++;
		for (const auto p: store.Pages()) published_pages.push_back(p);
		return ++next_token;
	}
	uint64_t BeginPublicationRanges(const Ranges& r, uint64_t) {
		range_publications++;
		for (const auto& [b, e]: r) published_ranges.push_back({b, e});
		return ++next_token;
	}
	void     EndPublication(uint64_t) { ended++; }
	uint32_t RecordSlot() { return next_slot++; }
	Observed Parse(const Pending&) { return observed_next; }
	void     ApplyStores(const Pending&) {}
	template <typename Add>
	void AllBufferPages(Add&&) const {}
};
// The same Ops without BeginPublicationRanges (a renderer that cannot publish byte ranges).
struct PageOnlyOps : StubOps {
	uint64_t BeginPublicationRanges(const Ranges&, uint64_t) = delete;
};

constexpr uint64_t P = 0x40'2005'0000ull; // a 16 KiB cache page (64 KiB aligned base)

Pending FencePending(const Ranges& fence, bool exact) {
	Pending pending;
	pending.hash = 0xb809;
	for (const auto& [b, e]: fence) {
		for (uint64_t page = PageOf(b, kCachePageSize); page < e; page += kCachePageSize) pending.cache.Add(page);
		pending.store.AddRange(b, e, kStorePageSize);
	}
	if (exact) pending.exact = NormalizeM(fence);
	return pending;
}

bool Covers(const std::vector<Call>& calls, uint64_t x) {
	for (const auto& c: calls) if (x >= c.b && x < c.e) return true;
	return false;
}

void TestRecordPending() {
	// The fence ends inside the second cache page; shader code sits after it in the same page.
	const Ranges   fence {{P + 0x100, P + 0x4400}, {P + 0x8000, P + 0x8040}};
	const uint64_t code = P + 0x4800, code_end = P + 0x4c00;
	{
		Tracker t;
		StubOps ops;
		RecordPending(t, ops, FencePending(fence, false)); // without exact: whole pages, as before
		CHECK(ops.owned.size() == 1 && ops.owned[0] == (Call {P, P + 3 * kCachePageSize}));
		CHECK(Covers(ops.owned, code)); // the page rule owns the code: the CP read waits
		CHECK(ops.page_publications == 1 && ops.range_publications == 0);
		bool code_published = false;
		for (const auto p: ops.published_pages) code_published |= code >= p && code < p + kStorePageSize;
		CHECK(code_published);
		CHECK(t.PendingCount() == 1);
	}
	{
		Tracker t;
		StubOps ops;
		RecordPending(t, ops, FencePending(fence, true)); // KYTY_BDA_FENCE_EXACT
		const std::vector<Call> want {{P + 0x100, P + 0x4400}, {P + 0x8000, P + 0x8040}};
		CHECK(ops.owned == want || g_mutant != 0);
		for (uint64_t x = code; x < code_end; x += 4) CHECK(!Covers(ops.owned, x));
		for (uint64_t x = P + 0x100; x < P + 0x4400; x += 0x80) CHECK(Covers(ops.owned, x));
		CHECK(ops.page_publications == 0 && ops.range_publications == 1);
		CHECK(ops.published_ranges == want || g_mutant != 0);
		for (uint64_t x = code; x < code_end; x += 4) CHECK(!Covers(ops.published_ranges, x));
		CHECK(t.PendingCount() == 1);
		// The prediction keeps the pages (late rule, unmap, counters).
		CHECK(t.Front().cache.Size() == 3 && t.Front().cache.Contains(P + kCachePageSize));
		// Finish: written pages inside the prediction are not taken again (the clip holds); a late
		// page outside it is taken whole.
		ops.done = ops.cur;
		ops.observed_next.cache_pages = {P, P + kCachePageSize, P + 5 * kCachePageSize};
		ops.owned.clear();
		CHECK(Finish(t, ops, 0, Force::None) == 1);
		CHECK(ops.owned.size() == 1 && ops.owned[0] == (Call {P + 5 * kCachePageSize, P + 6 * kCachePageSize}));
		CHECK(ops.ended == 1);
	}
	{
		Tracker     t;
		PageOnlyOps ops;
		RecordPending(t, ops, FencePending(fence, true)); // no byte publication: pages (conservative)
		CHECK(ops.page_publications == 1 && ops.range_publications == 0);
		CHECK(!Covers(ops.owned, code)); // ownership is still exact
	}
	{
		// A dword store at an unaligned fence edge: the widened range covers the whole dword.
		Tracker t;
		StubOps ops;
		RecordPending(t, ops, FencePending({{P + 0x101, P + 0x10e}}, true));
		CHECK(ops.owned.size() == 1 && ops.owned[0] == (Call {P + 0x100, P + 0x110}));
		CHECK(ops.published_ranges.size() == 1 && ops.published_ranges[0] == (Call {P + 0x100, P + 0x110}));
	}
	{
		// Fence ranges spanning several pages and a gap page: ownership = the fence, pages = prediction.
		Tracker t;
		StubOps ops;
		const Ranges wide {{P + 0x3f00, P + 0x9000}, {P + 0x14000, P + 0x14100}};
		RecordPending(t, ops, FencePending(wide, true));
		uint64_t owned = 0;
		for (const auto& c: ops.owned) owned += c.e - c.b;
		CHECK(owned == (0x9000u - 0x3f00u) + 0x100u);
		CHECK(t.Front().cache.Size() == 4); // pages 0, 1, 2 and 5
	}
}

int Run() {
	TestParse();
	TestNormalize();
	TestPartition();
	TestRecordPending();
	return g_failed;
}

} // namespace

int main(int argc, char** argv) {
	const bool mutants = argc > 1 && std::strcmp(argv[1], "--mutants") == 0;
	const int  failed  = Run();
	std::printf("bda_fence_exact_tests: %d checks, %d failed\n", g_checks, failed);
	if (failed != 0) return 1;
	if (mutants) {
		int caught = 0;
		g_quiet    = true;
		for (int m = 1; m <= 4; m++) {
			g_mutant = m;
			g_checks = g_failed = 0;
			if (Run() != 0) caught++;
			else std::printf("mutant %d NOT caught\n", m);
		}
		std::printf("bda_fence_exact_tests: %d of 4 mutants caught\n", caught);
		return caught == 4 ? 0 : 1;
	}
	return 0;
}
