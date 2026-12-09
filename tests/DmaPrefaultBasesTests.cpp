// dma_prefault_bases_tests: KYTY_DMA_PREFAULT_BASES_KB / KYTY_BDA_FAULT_NEIGHBOURS_KB decisions
// (graphics/host_gpu/renderer/cache/dmaPrefaultBases.h): heap-base candidates in user data and anywhere in the flattened SRT,
// the mapping-start test, the walk memo (generation AND frame), the fault window; plus a first-touch model of a sparse heap
// read deep through an SRT base (zero reads with the old rules, none with the new one). CPU only, synthetic data.
#include "graphics/host_gpu/renderer/cache/dmaPrefaultBases.h"
#include "graphics/host_gpu/renderer/cache/dmaPrefaultExtent.h"

#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace Libs::Graphics;
using namespace Libs::Graphics::DmaPrefaultBases;

namespace {

int g_failed = 0;
int g_checks = 0;

void Check(bool ok, const std::string& what) {
	g_checks++;
	if (!ok) {
		g_failed++;
		std::printf("FAIL: %s\n", what.c_str());
	}
}

constexpr uint64_t Page = 16384;
constexpr uint64_t Map  = 65536;

// A synthetic guest: 64 KiB GPU mappings at the given starts (direct-memory mappings do not merge).
struct Guest {
	std::set<uint64_t> starts;
	bool               Query(uint64_t a, uint64_t* start, uint64_t* size) const {
        auto it = starts.upper_bound(a);
        if (it == starts.begin()) return false;
        --it;
        if (a >= *it + Map) return false;
        *start = *it;
        *size  = Map;
        return true;
	}
	bool Committed(uint64_t page) const {
		uint64_t s = 0, z = 0;
		return Query(page, &s, &z);
	}
};

void TestCandidates() {
	Check(IsBaseCandidate(0x0u, 0x50u), "candidate: 0x5000000000");
	Check(IsBaseCandidate(0x00050000u, 0x40u), "candidate: 64 KiB aligned");
	Check(!IsBaseCandidate(0x00058a40u, 0x50u), "candidate: not 64 KiB aligned");
	Check(!IsBaseCandidate(0x0u, 0x0u), "candidate: zero");
	Check(!IsBaseCandidate(0x0u, 0x100u), "candidate: past 40 bits");
	Check(!IsBaseCandidate(0x3f800000u, 0x3f800000u), "candidate: floats");
	// user data base 2 (pairs start at even registers: index 0 of the span = s2), SRT pair at an odd dword
	const std::vector<uint32_t> user = {0x0u, 0x40u, 0x7u, 0x0u};
	const std::vector<uint32_t> flat = {0x3f800000u, 0x0u, 0x50u, 0x0u, 0x40u, 0x00010000u, 0x30u};
	const auto                  c    = Candidates(user, 2, flat);
	Check(c.size() == 3, "candidates: one user-data base, two SRT bases (the repeat of 0x4000000000 kept once)");
	Check(c.size() == 3 && c[0].address == 0x4000000000ull && !c[0].srt && c[0].index == 2, "candidates: ud s[2:3]");
	Check(c.size() == 3 && c[1].address == 0x5000000000ull && c[1].srt && c[1].index == 1, "candidates: srt[1:2] (odd dword)");
	Check(c.size() == 3 && c[2].address == 0x3000010000ull && c[2].srt && c[2].index == 5, "candidates: srt[5:6]");
	// odd user-data base: pairs start at the odd index of the span (s3 = even register 4? no: base 3 -> span index 1 = s4)
	const std::vector<uint32_t> user_odd = {0x9u, 0x0u, 0x50u};
	const auto                  o        = Candidates(user_odd, 3, {});
	Check(o.size() == 1 && o[0].address == 0x5000000000ull && o[0].index == 4, "candidates: odd register base -> s[4:5]");
}

void TestHeapBase() {
	Guest g;
	g.starts = {0x5000000000ull, 0x5000050000ull, 0x5000100000ull};
	auto q   = [&](uint64_t a, uint64_t* s, uint64_t* z) { return g.Query(a, s, z); };
	Check(IsHeapBase(0x5000000000ull, q), "heap base: a mapping start");
	Check(!IsHeapBase(0x5000010000ull, q), "heap base: unmapped");
	Check(!IsHeapBase(0x5000004000ull, q), "heap base: inside a mapping, not its start");
	Check(!IsHeapBase(0, q), "heap base: null");
}

void TestMemo() {
	Memo m(3);
	Check(m.ShouldWalk(0xa0000, 1, 10), "memo: first sight walks");
	Check(!m.ShouldWalk(0xa0000, 1, 11), "memo: same generation, next frame: no walk");
	Check(m.ShouldWalk(0xa0000, 2, 11), "memo: generation changed and a later frame than the last walk: walk");
	Memo n(3);
	Check(n.ShouldWalk(0xb0000, 1, 10), "memo2: first");
	Check(!n.ShouldWalk(0xb0000, 2, 10), "memo2: generation changed in the same frame: no walk");
	Check(n.ShouldWalk(0xb0000, 3, 11), "memo2: generation changed, new frame: walk");
	Check(!n.ShouldWalk(0xb0000, 4, 11), "memo2: again in that frame: no walk");
	Check(n.ShouldWalk(0xb0000, 4, 12), "memo2: the change skipped in frame 11 is caught up in frame 12");
	Check(!n.ShouldWalk(0xb0000, 4, 13), "memo2: unchanged generation: no walk");
	// bound
	Check(n.ShouldWalk(0xc0000, 4, 12) && n.ShouldWalk(0xd0000, 4, 12), "memo2: two more bases");
	Check(n.Size() == 3, "memo2: three entries");
	Check(n.ShouldWalk(0xe0000, 4, 12) && n.Size() == 1, "memo2: past the bound the memo starts over");
	Check(n.ShouldWalk(0xb0000, 4, 12), "memo2: a forgotten base walks again");
}

void TestWindow() {
	auto w = NeighbourWindow(0x3053284000ull, 4096ull << 10u, Page);
	Check(w.start == 0x3053000000ull && w.size == (4ull << 20u), "window: 4 MiB aligned around the fault");
	w = NeighbourWindow(0x3053284000ull, 3000ull << 10u, Page);
	Check(w.size == (2ull << 20u) && w.start == 0x3053200000ull, "window: rounded down to a power of two");
	w = NeighbourWindow(0x3053284000ull, 1000, Page);
	Check(w.size == Page && w.start == 0x3053284000ull, "window: at least one page");
	w = NeighbourWindow(0x3053284000ull, 0, Page);
	Check(w.size == 0, "window: off");
	w = NeighbourWindow(0xffffff0000ull, 64ull << 20u, Page);
	Check(w.start == 0xfffc000000ull && w.size == (64ull << 20u), "window: inside the guest space");
	w = NeighbourWindow(uint64_t {1} << 40u, 1 << 20, Page);
	Check(w.size == 0, "window: past 40 bits");
	Check(DmaPrefaultExtent::ParseBytes("4096") == (4096ull << 10u) && DmaPrefaultExtent::ParseBytes("x") == 0,
	      "switch value: KiB");
}

// First-touch model: a sparse heap of 64 KiB mappings at 0x5000000000; a compute program gets the heap base in SRT dwords
// 93/94 (not a recorded address base, not user data) and reads pages deep in it. Without a rule every first read of a page
// is a zero read; KYTY_DMA_PREFAULT_BASES_KB=16384 caches every committed page of the heap before the first dispatch.
void TestFirstTouchModel() {
	Guest g;
	for (uint64_t off: {0x0ull, 0x50000ull, 0x60000ull, 0x70000ull, 0x100000ull, 0x110000ull, 0x160000ull})
		g.starts.insert(0x5000000000ull + off);
	std::vector<uint32_t> flat(100, 0x3f800000u);
	flat[93] = 0x0u;
	flat[94] = 0x50u;
	const std::vector<uint64_t> reads = {0x5000058000ull, 0x500005c000ull, 0x5000104000ull, 0x5000164000ull};
	auto run = [&](uint64_t heap_bytes) {
		std::set<uint64_t> cached;
		Memo               memo;
		int                zero_reads = 0;
		for (uint64_t frame = 1; frame <= 3; frame++) {
			if (heap_bytes != 0) {
				for (const auto& b: Candidates({}, 0, flat)) {
					if (!IsHeapBase(b.address, [&](uint64_t a, uint64_t* s, uint64_t* z) { return g.Query(a, s, z); }) ||
					    !memo.ShouldWalk(b.address, 1, frame))
						continue;
					for (uint64_t p = b.address; p < b.address + heap_bytes; p += Page)
						if (g.Committed(p)) cached.insert(p);
				}
			}
			for (const auto r: reads) {
				if (!cached.contains(r)) {
					zero_reads++;
					cached.insert(r); // the fault makes the buffer for the next frame
				}
			}
		}
		return zero_reads;
	};
	Check(run(0) == 4, "model: without the rule each page's first read is a zero read (4)");
	Check(run(16384ull << 10u) == 0, "model: with 16 MiB every first read sees a buffer");
	Check(run(1ull << 20u) == 2, "model: a 1 MiB span misses the pages past +1 MiB (+0x104000, +0x164000)");
}

void TestHeapSpans() {
	HeapSpans h(2, 3);
	Check(!h.NoteMap(0x4000570000ull, Map) && !h.HasPending(), "spans: nothing walked, nothing queued");
	h.Register(0x4000000000ull, 16ull << 20u);
	h.Register(0x4000000000ull, 1ull << 20u);
	Check(h.Spans() == 1, "spans: a base registered twice is one span (the larger size kept)");
	Check(h.Inside(0x4000570000ull, Map) && h.Inside(0x4000ff0000ull, Map) && !h.Inside(0x4001000000ull, Map),
	      "spans: inside [base, base + 16 MiB)");
	Check(h.Inside(0x3fffff0000ull, 0x20000), "spans: a mapping straddling the base overlaps");
	Check(!h.Inside(0x4000570000ull, 0), "spans: empty mapping");
	Check(h.NoteMap(0x4000570000ull, Map) && h.HasPending(), "spans: a new mapping inside is queued");
	Check(!h.NoteMap(0x6000000000ull, Map), "spans: outside every heap: not queued");
	h.Register(0x5000000000ull, 16ull << 20u);
	h.Register(0x6000000000ull, 16ull << 20u);
	Check(h.Spans() == 2, "spans: bounded number of heaps");
	(void)h.NoteMap(0x5000010000ull, Map);
	(void)h.NoteMap(0x5000020000ull, Map);
	(void)h.NoteMap(0x5000030000ull, Map);
	auto p = h.TakePending();
	Check(p.size() == 3 && p[0].start == 0x5000010000ull && p[2].start == 0x5000030000ull,
	      "spans: bounded queue, the oldest dropped first");
	Check(!h.HasPending() && h.TakePending().empty(), "spans: the queue is empty after taking it");
}

// A heap page the title maps and reads in the same frame, after the heap was walked in that frame:
// the memo skips the second walk of the frame, the map-time queue still backs the page first.
void TestMapSameFrame() {
	Guest g;
	g.starts = {0x4000000000ull, 0x4000010000ull};
	std::vector<uint32_t> flat = {0x0u, 0x40u};
	auto run = [&](bool queue) {
		Guest     guest = g;
		Memo      memo;
		HeapSpans spans;
		std::set<uint64_t> cached;
		auto walk = [&](uint64_t frame, uint64_t generation) {
			for (const auto& b: Candidates({}, 0, flat)) {
				if (!IsHeapBase(b.address, [&](uint64_t a, uint64_t* s, uint64_t* z) { return guest.Query(a, s, z); }) ||
				    !memo.ShouldWalk(b.address, generation, frame))
					continue;
				spans.Register(b.address, 16ull << 20u);
				for (uint64_t p = b.address; p < b.address + (16ull << 20u); p += Page)
					if (guest.Committed(p)) cached.insert(p);
			}
			for (const auto& r: spans.TakePending())
				if (queue)
					for (uint64_t p = r.start; p < r.start + r.size; p += Page) cached.insert(p);
		};
		walk(1, 1);                            // frame 1: a dispatch walks the heap
		guest.starts.insert(0x4000570000ull);  // frame 1: the title maps a new heap page ...
		(void)spans.NoteMap(0x4000570000ull, Map);
		walk(1, 2);                            // ... and dispatches the reader in the same frame
		return cached.contains(0x4000570000ull) ? 0 : 1;
	};
	Check(run(false) == 1, "same frame: without the map queue the new page is read as zeros");
	Check(run(true) == 0, "same frame: the map queue backs it before the reader");
}

} // namespace

int main() {
	TestCandidates();
	TestHeapBase();
	TestMemo();
	TestWindow();
	TestFirstTouchModel();
	TestHeapSpans();
	TestMapSameFrame();
	std::printf("dma_prefault_bases_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
