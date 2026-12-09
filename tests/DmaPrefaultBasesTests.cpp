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

// Second-level data with no base in any user data / SRT (a dynamic heap): a level-load fault at the heap's start caches its
// window and registers it; a page mapped inside the window later (after the walk) is queued at map time, so its first read
// (many frames later) sees a buffer. The window must reach it: 8 MiB does, 4 MiB does not (the page is at +5.4 MiB).
// (ryvx3 94fd06949; opt-in since rycheap: KYTY_BDA_FAULT_WINDOW_SPANS.)
void TestFaultWindowRegistration() {
	auto run = [&](uint64_t window_bytes) {
		std::set<uint64_t> mapped = {0x4000050000ull};
		std::set<uint64_t> cached;
		HeapSpans          spans;
		int                zero_reads = 0;
		auto read = [&](uint64_t page) {
			for (const auto& r: spans.TakePending())
				for (uint64_t p = r.start; p < r.start + r.size; p += Page) cached.insert(p);
			if (cached.contains(page)) return;
			zero_reads++;
			const auto w = NeighbourWindow(page, window_bytes, Page);
			for (uint64_t p = w.start; p < w.start + w.size; p += Page)
				if (mapped.contains(p & ~(Map - 1))) cached.insert(p);
			cached.insert(page);
			spans.Register(w.start, w.size);
		};
		read(0x4000054000ull);                    // level load: first touch of the heap (unavoidable here)
		mapped.insert(0x4000560000ull);           // later: the title maps a new heap page ...
		(void)spans.NoteMap(0x4000560000ull, Map);
		read(0x4000568000ull);                    // ... and reads it frames later
		return zero_reads;
	};
	Check(run(8ull << 20u) == 1, "fault window 8 MiB: only the level-load first touch reads zeros");
	Check(run(4ull << 20u) == 2, "fault window 4 MiB: the page at +5.4 MiB is outside the window and reads zeros");
}

// The map-time queue gate (NoteGpuMap): heap walks always register spans; fault windows only with
// KYTY_BDA_FAULT_WINDOW_SPANS (rycheap: the proven rule backs windows at the fault only).
void TestMapQueueGate() {
	Check(MapQueueOn(16ull << 20u, 0, false) && MapQueueOn(16ull << 20u, 4ull << 20u, false),
	      "map queue: on with the heap rule");
	Check(!MapQueueOn(0, 4ull << 20u, false), "map queue: windows alone do not queue maps by default");
	Check(MapQueueOn(0, 4ull << 20u, true), "map queue: windows queue maps with KYTY_BDA_FAULT_WINDOW_SPANS");
	Check(!MapQueueOn(0, 0, true) && !MapQueueOn(0, 0, false), "map queue: off without either rule");
}

// ---- KYTY_DMA_PREFAULT_LEAN / _RELEASE / _STATS (rycheap) ----

void TestLeanSwitches() {
	Check(ParseSwitch("1") && !ParseSwitch("0") && !ParseSwitch("10") && !ParseSwitch("") && !ParseSwitch(nullptr),
	      "lean switch: exactly 1");
	Check(ParseReleaseFrames("3") == 3 && ParseReleaseFrames("2") == 2 && ParseReleaseFrames("255") == 255,
	      "release: 2..255 frames");
	Check(ParseReleaseFrames("1") == 0 && ParseReleaseFrames("0") == 0 && ParseReleaseFrames("256") == 0 &&
	          ParseReleaseFrames("3x") == 0 && ParseReleaseFrames("") == 0 && ParseReleaseFrames(nullptr) == 0,
	      "release: anything else off");
	Check(StageTakesHeapRule(false, 2) && StageTakesHeapRule(false, 1) && StageTakesHeapRule(false, ComputeStage),
	      "stage: without lean every DMA stage takes the heap rule");
	Check(StageTakesHeapRule(true, ComputeStage) && !StageTakesHeapRule(true, 1) && !StageTakesHeapRule(true, 2),
	      "stage: lean = compute only");
}

void TestCandidatesInto() {
	const std::vector<uint32_t> user = {0x0u, 0x40u, 0x7u, 0x0u};
	const std::vector<uint32_t> flat = {0x3f800000u, 0x0u, 0x50u, 0x0u, 0x40u, 0x00010000u, 0x30u};
	std::vector<Base>           out  = {{0x1234ull, true, 9}};
	CandidatesInto(user, 2, flat, out);
	const auto ref = Candidates(user, 2, flat);
	bool       same = out.size() == ref.size();
	for (size_t i = 0; same && i < out.size(); i++)
		same = out[i].address == ref[i].address && out[i].srt == ref[i].srt && out[i].index == ref[i].index;
	Check(same, "candidates into: the same list as Candidates, old contents cleared");
	CandidatesInto({}, 0, {}, out);
	Check(out.empty(), "candidates into: empty input empties the buffer");
}

void TestOnceAndNotHeap() {
	Once o(3);
	Check(o.First(0x5000000000ull) && !o.First(0x5000000000ull) && o.Contains(0x5000000000ull), "once: first only");
	Check(o.First(1) && o.First(2) && o.Size() == 3, "once: three keys");
	Check(o.First(3) && o.Size() == 1 && !o.Contains(0x5000000000ull), "once: past the bound it starts over");
	Check(o.First(0x5000000000ull), "once: a forgotten key is first again");
	NotHeap n(2);
	Check(!n.Known(0x100000000ull, 7), "not-heap: unknown");
	n.Note(0x100000000ull, 7);
	Check(n.Known(0x100000000ull, 7) && !n.Known(0x100000000ull, 8), "not-heap: valid in its generation only");
	n.Note(0x200000000ull, 7);
	n.Note(0x200000000ull, 8);
	Check(n.Size() == 2 && n.Known(0x200000000ull, 8) && !n.Known(0x200000000ull, 7), "not-heap: a note updates");
	n.Note(0x300000000ull, 8);
	Check(n.Size() == 1 && n.Known(0x300000000ull, 8) && !n.Known(0x100000000ull, 7), "not-heap: bounded");
}

void TestSpecPages() {
	SpecPages s(Page, 3, 4, 2);
	const auto h = s.AddOrigin({0x5000000000ull, 0xabcull, Kind::Heap, ComputeStage, 93, true});
	const auto w = s.AddOrigin({0x3000000000ull, 0, Kind::Window, 0, 0, false});
	Check(h == 0 && w == 1, "spec: origins indexed");
	Check(s.AddOrigin({}) == 1, "spec: past max origins the last one is reused");
	const uint64_t A = 0x5000058000ull, B = 0x500005c000ull, C = 0x3000004000ull;
	s.NoteMade(A, h);
	s.NoteMade(B, h);
	s.NoteMade(C, w);
	s.NoteMade(0x7000000000ull, 9); // unknown origin: ignored
	Check(s.Pages() == 3 && s.Made() == 3 && s.Origins()[h].pages == 2 && s.Origins()[w].pages == 1,
	      "spec: pages made per origin");
	std::vector<uint64_t> rel;
	s.NoteWrite(A + 0x100, 8, 1, rel);
	s.NoteWrite(A + 0x2000, 8, 1, rel);
	Check(s.Writes() == 2 && s.Origins()[h].written == 1 && s.TwoFrames() == 0 && rel.empty(),
	      "spec: two writes in one frame = one page written, one frame");
	s.NoteWrite(0x6000000000ull, 0x1000, 1, rel);
	Check(s.Writes() == 2, "spec: a write to a page no rule made is not counted");
	s.NoteWrite(A + 0x3000, 0x2000, 2, rel); // straddles A and B
	Check(s.Writes() == 4 && s.Origins()[h].written == 2 && s.TwoFrames() == 1 && rel.empty(),
	      "spec: a range over two pages counts both; A in its second frame");
	s.NoteWrite(A, 4, 3, rel);
	Check(rel.size() == 1 && rel[0] == A, "spec: third distinct frame queues the release");
	s.NoteWrite(A, 4, 4, rel);
	Check(rel.size() == 1, "spec: queued once");
	Check(s.MayBack(A), "spec: still backable until the release is done");
	s.NoteReleased(A, true);
	Check(!s.MayBack(A) && s.Released() == 1 && s.Origins()[h].released == 1, "spec: released = dynamic");
	s.NoteMade(A, h);
	Check(s.Origins()[h].pages == 2 && s.Made() == 3, "spec: a dynamic page is not made again");
	const auto writes = s.Writes();
	s.NoteWrite(A, 4, 5, rel);
	Check(s.Writes() == writes && rel.size() == 1, "spec: writes to a released page are not counted");
	s.NoteReleased(B, false);
	Check(!s.MayBack(B) && s.Kept() == 1 && s.Released() == 1, "spec: a refused release still marks the page dynamic");
	Check(s.MayBack(C) && s.MayBack(0x7000000000ull), "spec: other pages backable");
	s.NoteMade(0x3000008000ull, w);
	s.NoteMade(0x300000c000ull, w); // fifth page: past max_pages
	Check(s.Pages() == 4 && s.Dropped() == 1, "spec: bounded page record");
	// re-made after an unmap dropped its buffer: starts over
	s.NoteWrite(C, 4, 6, rel);
	s.NoteMade(C, w);
	s.NoteWrite(C, 4, 7, rel);
	s.NoteWrite(C, 4, 8, rel);
	Check(rel.size() == 1, "spec: a page made again starts its frame count over");
	const auto top = s.Top(1);
	Check(top.size() == 1 && top[0] == h, "spec: top origin by writes");
	// buffer tags: a release retires the rule's own buffer only
	SpecPages t(Page, 2);
	const auto to = t.AddOrigin({});
	t.NoteMade(A, to, 0x100000007ull);
	Check(t.Tag(A) == 0x100000007ull && t.Tag(B) == 0, "tag: recorded per page, 0 for a page no rule made");
	t.NoteMade(A, to, 0x200000003ull);
	Check(t.Tag(A) == 0x200000003ull, "tag: a page made again records its new buffer");
	t.NoteMade(B, to);
	Check(t.Tag(B) == 0, "tag: unknown buffer = 0 (the release refuses it)");
	SpecPages off(Page, 0);
	const auto o = off.AddOrigin({});
	off.NoteMade(A, o);
	for (uint64_t f = 1; f <= 10; f++) off.NoteWrite(A, 4, f, rel);
	Check(rel.size() == 1 && off.Writes() == 10, "spec: release off never queues (census only)");
}

// Cost + correctness model of one level: a compute reader takes a sparse heap base in SRT dwords 93/94 and reads pages
// deep in it; a pixel stage takes a base into a heap the CPU rewrites every frame (all its pages); the title maps a new
// page into the sparse heap in frame 6. Counted per rule set over 20 frames: page visits of the walks (CPU cost),
// speculative pages the CPU rewrites (write fault + upload + protection per frame each), zero reads of the reader.
struct LevelModel {
	uint64_t visits = 0, dynamic_frames = 0;
	int      zero_reads = 0;
};

LevelModel RunLevel(bool lean, uint32_t release_frames) {
	Guest g;
	for (uint64_t off: {0x0ull, 0x50000ull, 0x60000ull, 0x100000ull, 0x110000ull})
		g.starts.insert(0x5000000000ull + off);
	for (uint64_t off = 0; off < 0x100000ull; off += Map) g.starts.insert(0x2013600000ull + off); // CPU-rewritten heap
	std::vector<uint32_t> cs_flat(100, 0x3f800000u), ps_flat(10, 0x3f800000u);
	cs_flat[93] = 0x0u;
	cs_flat[94] = 0x50u;
	ps_flat[2]  = 0x13600000u;
	ps_flat[3]  = 0x20u;
	const uint64_t span = 16ull << 20u;
	LevelModel     m;
	Memo           memo;
	Once           walked;
	HeapSpans      spans;
	SpecPages      spec(Page, release_frames);
	std::set<uint64_t> cached;
	uint64_t           generation = 1;
	auto               back       = [&](uint64_t start, uint64_t bytes, uint32_t origin) {
        for (uint64_t p = start; p < start + bytes; p += Page) {
            m.visits++;
            if (cached.contains(p) || !g.Committed(p) || !spec.MayBack(p)) continue;
            cached.insert(p);
            spec.NoteMade(p, origin);
        }
	};
	auto stage = [&](uint32_t kind, const std::vector<uint32_t>& flat, uint64_t frame) {
		for (const auto& r: spans.TakePending()) back(r.start, r.size, 0);
		if (!StageTakesHeapRule(lean, kind)) return;
		for (const auto& b: Candidates({}, 0, flat)) {
			if (lean && walked.Contains(b.address)) continue;
			if (!IsHeapBase(b.address, [&](uint64_t a, uint64_t* s, uint64_t* z) { return g.Query(a, s, z); })) continue;
			if (lean ? !walked.First(b.address) : !memo.ShouldWalk(b.address, generation, frame)) continue;
			spans.Register(b.address, span);
			back(b.address, span, spec.AddOrigin({b.address, 0, Kind::Heap, kind, 0, true}));
		}
	};
	const std::vector<uint64_t> reads = {0x5000058000ull, 0x5000104000ull, 0x5000c0c000ull};
	for (uint64_t frame = 1; frame <= 20; frame++) {
		generation++; // the title maps and unmaps every frame
		if (frame == 6) {
			g.starts.insert(0x5000c00000ull);
			(void)spans.NoteMap(0x5000c00000ull, Map);
		}
		// the CPU rewrites its heap every frame: write faults on every page that has a buffer
		std::vector<uint64_t> rel;
		for (uint64_t p = 0x2013600000ull; p < 0x2013700000ull; p += Page) {
			if (!cached.contains(p)) continue;
			m.dynamic_frames++;
			spec.NoteWrite(p, 4, frame, rel);
		}
		for (const auto p: rel) { // the collector pass
			cached.erase(p);
			spec.NoteReleased(p, true);
		}
		stage(2, ps_flat, frame);           // pixel stage
		stage(ComputeStage, cs_flat, frame); // the reader
		for (const auto r: reads) {
			if (frame < 6 && r == 0x5000c0c000ull) continue; // mapped in frame 6
			if (!cached.contains(r)) {
				m.zero_reads++;
				cached.insert(r);
			}
		}
	}
	return m;
}

void TestLeanLevelModel() {
	const auto plain = RunLevel(false, 0);
	const auto lean  = RunLevel(true, 0);
	const auto rel   = RunLevel(true, 3);
	const auto relp  = RunLevel(false, 3);
	Check(plain.zero_reads == 0 && lean.zero_reads == 0 && rel.zero_reads == 0 && relp.zero_reads == 0,
	      "level: the reader never reads zeros (plain, lean, lean + release, plain + release)");
	Check(plain.visits == 20u * 2u * 1024u + 4u,
	      "level: plain walks both bases in every frame (20 x 2 x 1024 page visits + the queued map)");
	Check(lean.visits <= 1024u + 8u, "level: lean walks the reader's base once (+ the queued map)");
	Check(plain.dynamic_frames == 19u * 64u, "level: plain backs the CPU-rewritten heap (64 pages x 19 frames)");
	Check(lean.dynamic_frames == 0, "level: lean never backs it (pixel stage)");
	Check(relp.dynamic_frames == 3u * 64u, "level: plain + release 3 stops paying after 3 frames");
}

// A window is walked at a page's first fault only (lean); a refault (buffer dropped by an unmap) does not walk it again.
void TestLeanWindowRefault() {
	Once faulted;
	int  walks = 0;
	auto fault = [&](uint64_t page, bool lean) {
		if (!lean || faulted.First(page)) walks++;
	};
	fault(0x4175000000ull, true);
	fault(0x4175000000ull, true); // refault after a remap
	fault(0x4175004000ull, true); // another page's first fault: walks
	Check(walks == 2, "window: lean walks on first faults only");
	walks = 0;
	fault(0x4175000000ull, false);
	fault(0x4175000000ull, false);
	Check(walks == 2, "window: plain walks on every fault");
}

// ---- v1.5.2: LEAN releases CPU-rewritten rule pages by default (b13lean playtest SIGBUS) ----

void TestLeanReleaseDefault() {
	Check(EffectiveReleaseFrames(nullptr, true) == LeanReleaseFrames && LeanReleaseFrames == 3u &&
	          EffectiveReleaseFrames("", true) == LeanReleaseFrames,
	      "release default: on (3 frames) with lean when unset");
	Check(EffectiveReleaseFrames(nullptr, false) == 0 && EffectiveReleaseFrames("", false) == 0,
	      "release default: off without lean (plain rules unchanged)");
	Check(EffectiveReleaseFrames("0", true) == 0 && EffectiveReleaseFrames("1", true) == 0,
	      "release default: an explicit 0 (or 1) turns it off with lean");
	Check(EffectiveReleaseFrames("5", true) == 5 && EffectiveReleaseFrames("5", false) == 5 &&
	          EffectiveReleaseFrames("x", true) == 0,
	      "release default: an explicit value wins");
	Check(LeanReleaseFrames <= 3u, "release default: not above the hot-page threshold (3), or hot pages never release");
}

// The runtime's fault livelock guard (ps5recomp nps5_diag.c livelock_tripped): more than `limit` claimed faults at one
// address on one thread, each within 50 ms of the previous one, end in a crash report.
struct LivelockGuard {
	uint64_t limit = 20000, addr = 0, last_ms = 0, count = 0, max_run = 0;
	bool     tripped = false;
	void     Claimed(uint64_t at, uint64_t now_ms) {
        if (at == addr && count != 0 && now_ms - last_ms < 50) {
            count++;
        } else {
            addr  = at;
            count = 1;
        }
        last_ms = now_ms;
        if (count > max_run) max_run = count;
        if (count > limit) tripped = true;
	}
};

// The b13lean playtest sequence on synthetic data: a compute stage's SRT names the start of a heap only the CPU uses
// (I/O request objects at base + 0xbc0000, a 16 MiB walk covers them; a second pair names the real sparse heap the
// reader reads). The lean rule walks both once. A rule page keeps its buffer; the incremental sync re-protects a
// CPU-dirty page with a buffer twice per frame (graphics + compute submits, 30 fps). An I/O thread spins on a lock word
// on that page (a CAS every 5 ms): every first write after a re-protect is a guest write fault the seam claims. The
// collector pass runs once per frame. Counted: the guard's longest same-address run, the write faults, the reader's
// zero reads. 600 s of play (18000 frames).
struct GuardModel {
	uint64_t max_run = 0, faults = 0;
	bool     tripped    = false;
	int      zero_reads = 0;
};

GuardModel RunGuardModel(uint32_t release_frames) {
	Guest g;
	for (uint64_t off = 0; off < 0x1000000ull; off += Map) g.starts.insert(0x2000000000ull + off); // CPU heap, 16 MiB
	for (uint64_t off: {0x0ull, 0x50000ull, 0x100000ull}) g.starts.insert(0x5000000000ull + off); // sparse reader heap
	std::vector<uint32_t> cs_flat(200, 0x3f800000u);
	cs_flat[147] = 0x0u; // the CPU heap's start, through an SRT pair
	cs_flat[148] = 0x20u;
	cs_flat[93]  = 0x0u; // the real reader heap
	cs_flat[94]  = 0x50u;
	const uint64_t     span = 16ull << 20u;
	const uint64_t     lock = 0x2000bc0028ull; // the lock word
	const uint64_t     lock_page = lock & ~(Page - 1u);
	Once               walked;
	SpecPages          spec(Page, release_frames);
	std::set<uint64_t> cached;   // pages with a buffer
	std::set<uint64_t> armed;    // pages write-protected now
	LivelockGuard      guard;
	GuardModel         m;
	const auto         stage = [&] {
        for (const auto& b: Candidates({}, 0, cs_flat)) {
            if (walked.Contains(b.address)) continue;
            if (!IsHeapBase(b.address, [&](uint64_t a, uint64_t* s, uint64_t* z) { return g.Query(a, s, z); })) continue;
            if (!walked.First(b.address)) continue;
            const auto origin = spec.AddOrigin({b.address, 0, Kind::Heap, ComputeStage, 0, true});
            for (uint64_t p = b.address; p < b.address + span; p += Page) {
                if (cached.contains(p) || !g.Committed(p) || !spec.MayBack(p)) continue;
                cached.insert(p);
                armed.insert(p); // a new buffer is clean: write-watched
                spec.NoteMade(p, origin);
            }
        }
	};
	const std::vector<uint64_t> reads = {0x5000058000ull, 0x5000104000ull};
	for (uint64_t frame = 1; frame <= 18000; frame++) {
		const uint64_t t0 = (frame - 1) * 1000 / 30; // ms
		stage();
		for (const auto r: reads) {
			if (!cached.contains(r)) {
				m.zero_reads++;
				cached.insert(r);
			}
		}
		std::vector<uint64_t> rel;
		for (uint64_t t = t0; t < t0 + 33; t += 5) {
			if (t == t0 + 15 && cached.contains(lock_page)) armed.insert(lock_page); // the compute submit's sync
			if (armed.contains(lock_page)) { // the CAS faults; the owner opens the page, the retry runs
				m.faults++;
				guard.Claimed(lock, t);
				spec.NoteWrite(lock, 4, frame, rel);
				armed.erase(lock_page);
			}
		}
		for (const auto p: rel) { // the collector pass: the rule's own buffer is retired
			cached.erase(p);
			armed.erase(p);
			spec.NoteReleased(p, true);
		}
		if (cached.contains(lock_page)) armed.insert(lock_page); // the graphics submit's sync at the frame end
	}
	m.max_run = guard.max_run;
	m.tripped = guard.tripped;
	return m;
}

void TestCpuHeapGuardModel() {
	const auto old_lean = RunGuardModel(EffectiveReleaseFrames("0", true)); // lean as shipped in rycheap-3
	const auto new_lean = RunGuardModel(EffectiveReleaseFrames(nullptr, true));
	Check(old_lean.tripped && old_lean.max_run > 20000,
	      "guard model: lean without the release re-arms the lock page every sync and trips the runtime guard");
	Check(old_lean.faults >= 2u * 18000u - 2u, "guard model: lean without the release takes two write faults per frame");
	Check(!new_lean.tripped && new_lean.max_run <= 2u * LeanReleaseFrames,
	      "guard model: lean (release by default) stops after the release threshold");
	Check(new_lean.faults <= 2u * LeanReleaseFrames, "guard model: no write faults on the released page after that");
	Check(old_lean.zero_reads == 0 && new_lean.zero_reads == 0,
	      "guard model: the reader's sparse heap is still backed before its first read");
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
	TestFaultWindowRegistration();
	TestMapQueueGate();
	TestLeanSwitches();
	TestCandidatesInto();
	TestOnceAndNotHeap();
	TestSpecPages();
	TestLeanLevelModel();
	TestLeanWindowRefault();
	TestLeanReleaseDefault();
	TestCpuHeapGuardModel();
	std::printf("dma_prefault_bases_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
