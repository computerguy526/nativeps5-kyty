// nps5 lazyset: KYTY_BDA_LAZY_SETTLE decision logic and ordering (renderer/cache/bdaLazySettle.h,
// header only) on a synthetic GPU / guest model, no GPU, no game data. Standalone:
//   clang++ -std=c++20 -O2 -Isrc tests/BdaLazySettleTests.cpp -o /tmp/bda_lazy_settle_tests && /tmp/bda_lazy_settle_tests
// CMake target: bda_lazy_settle_tests. `--model-mutants` also runs the renderer-side mistakes the
// model can make (each must make the equivalence fail) and prints how many were caught.
//
// Model: 12 cache pages (16 KiB) in two cache buffers, 4 store pages (4 KiB) without a cache buffer,
// 3 programs with fixed write sets, a GPU that completes ticks late, labels, readers, unmaps (with
// remaps), flips. The reference settles synchronously (the eager drain); the lazy model uses the
// header's steps. A schedule without late pages must end in the same ownership state and guest
// bytes, every reader must see what the reference sees, and every label must be written after the
// stores of the dispatches recorded before it.
#include "graphics/host_gpu/renderer/cache/bdaLazySettle.h"

#include <cstdio>
#include <cstring>
#include <deque>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <vector>

using namespace Libs::Graphics::BdaLazySettle;

static int g_checks = 0, g_failed = 0;
static bool     g_quiet      = false;
static uint64_t g_debug_seed = 0; // --debug <seed>: why a schedule differs
#define WHY(...)                                                                                   \
	do {                                                                                           \
		if (g_debug_seed != 0) std::printf(__VA_ARGS__);                                           \
	} while (0)
#define CHECK(c)                                                                                   \
	do {                                                                                           \
		g_checks++;                                                                                \
		if (!(c)) {                                                                                \
			g_failed++;                                                                            \
			if (!g_quiet) std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                \
		}                                                                                          \
	} while (0)

namespace {

constexpr uint64_t kCacheBase = 0x40'2000'0000ull;
constexpr uint64_t kStoreBase = 0x30'1000'0000ull;
constexpr int      kCachePages = 12; // buffer A = pages 0..5, buffer B = pages 6..11
constexpr int      kStorePages = 4;
constexpr int      kDwords     = 8; // per store page

uint64_t CachePage(int i) { return kCacheBase + static_cast<uint64_t>(i) * kCachePageSize; }
uint64_t StoreDword(int page, int dword) {
	return kStoreBase + static_cast<uint64_t>(page) * kStorePageSize + static_cast<uint64_t>(dword) * 4u;
}

struct Rng {
	uint64_t s;
	uint32_t Next() {
		s = s * 6364136223846793005ull + 1442695040888963407ull;
		return static_cast<uint32_t>(s >> 33);
	}
	int Below(int n) { return static_cast<int>(Next() % static_cast<uint32_t>(n)); }
};

struct ProgramDef {
	uint64_t         hash = 0;
	std::vector<int> cache;                 // cache page indices
	std::vector<std::pair<int, int>> store; // (store page, dword)
};

struct Dispatch {
	uint64_t id = 0, tick = 0, hash = 0;
	std::vector<int> cache;
	std::vector<std::pair<int, int>> store;
};

// Renderer-side mistakes the model can make (--model-mutants).
struct ModelFaults {
	bool label_without_finish   = false; // deferred label written without finishing completed settles
	bool reader_without_finish  = false; // publication reader does not finish the settle it waited for
	bool sync_before_lazy       = false; // a synchronous settle applies its stores before older lazy ones
	bool no_label_hook          = false; // TryDeferLabel ignores LabelMustDefer
	bool no_unmap_hook          = false; // unmap without BeforeUnmap
	bool no_flip_hook           = false; // flip without AtFlip
	bool end_before_record      = false; // the publication ends at record time
};

// One world (reference or lazy).
struct World {
	bool        lazy = false;
	Mode        mode = Mode::Off;
	bool        wide = false;
	// nps5 ryfence (KYTY_BDA_FENCE=1): a dispatch whose certificate holds (every 3rd is refused)
	// settles lazily on its fence = its pages plus a neighbour (a superset, as the V# extent is);
	// fence_drop: the mutant fence loses one written page.
	bool        fence = false, fence_drop = false;
	// F5 gate (KYTY_BDA_FENCE_FLIP=gate): a flip does not finish pending settles; its completion (the
	// guest-visible point) waits for the flip's tick and then finishes the completed settles first.
	// gate_no_finish: the mutant completion that skips the finish.
	bool        flip_gate = false, gate_no_finish = false;
	struct GatedFlip { uint64_t tick = 0; std::map<uint64_t, uint64_t> required; };
	std::deque<GatedFlip> gated_flips;
	int flip_stale = 0, flips_completed = 0, flip_waits = 0;
	ModelFaults faults;
	Tracker     t;

	uint64_t cur = 1, completed = 0, now = 0, next_token = 0;
	uint32_t next_slot = 0;
	std::vector<Dispatch> log; // every dispatch, record order
	std::map<uint32_t, Dispatch> slots;
	std::map<uint64_t, PageSet> pubs;
	std::map<uint64_t, uint64_t> pub_tick;
	std::set<int>  owned;          // cache pages GPU-owned
	std::set<int>  unmapped_cache; // cache pages unmapped
	std::set<int>  refused_store;  // store pages GPU-owned (stores to them are dropped)
	std::map<uint64_t, uint64_t> guest; // store dword -> dispatch id (0 = none, 1e9+n = remap n)
	int crashes = 0;               // ownership taken over an unmapped page (the r0b SIGBUS)
	int max_pending = 0;
	struct Label { uint64_t n = 0, tick = 0; std::map<uint64_t, uint64_t> required; };
	std::deque<Label> deferred;
	std::vector<std::pair<uint64_t, std::map<uint64_t, uint64_t>>> written_labels; // n, guest at write
	std::vector<uint64_t> reads;   // reader results

	// --- Ops ---
	bool     Complete(uint64_t tick) const { return tick <= completed; }
	void     Wait(uint64_t tick) {
        if (tick >= cur) cur = tick + 1; // submits the open recording
        completed = std::max(completed, tick);
	}
	uint64_t CurrentTick() const { return cur; }
	uint64_t NowNs() { return ++now; }
	template <typename Add>
	void BuffersOf(uint64_t page, Add&& add) const {
		if (!wide) return;
		const int i = static_cast<int>((page - kCacheBase) / kCachePageSize);
		if (i >= 0 && i < 6) add(CachePage(0), CachePage(6));
		if (i >= 6 && i < 12) add(CachePage(6), CachePage(12));
	}
	bool Mapped(uint64_t page, uint64_t) const {
		if (page >= kCacheBase && page < CachePage(kCachePages)) {
			return unmapped_cache.count(static_cast<int>((page - kCacheBase) / kCachePageSize)) == 0;
		}
		return true;
	}
	void TakeOwnership(uint64_t begin, uint64_t end, uint64_t) {
		for (uint64_t p = begin; p < end; p += kCachePageSize) {
			const int i = static_cast<int>((p - kCacheBase) / kCachePageSize);
			if (unmapped_cache.count(i) != 0) crashes++;
			owned.insert(i);
		}
	}
	uint64_t BeginPublication(const PageSet& store, uint64_t tick_arg) {
		const auto token = ++next_token;
		pubs[token]      = store;
		pub_tick[token]  = tick_arg;
		if (faults.end_before_record) pubs.erase(token);
		return token;
	}
	void EndPublication(uint64_t token) { pubs.erase(token); }
	uint32_t RecordSlot() {
		const auto slot = next_slot++;
		slots[slot]     = log.back();
		return slot;
	}
	Observed ObservedOf(const Dispatch& d) const {
		Observed o;
		for (const int i: d.cache) o.cache_pages.push_back(CachePage(i));
		for (const auto& [p, w]: d.store) o.store_addresses.push_back(StoreDword(p, w));
		o.stores = static_cast<uint32_t>(d.store.size());
		return o;
	}
	Observed Parse(const Pending& pending) { return ObservedOf(slots.at(pending.slot)); }
	void     ApplyStoresOf(const Dispatch& d) {
		for (const auto& [p, w]: d.store) {
			if (refused_store.count(p) == 0) guest[StoreDword(p, w)] = d.id;
		}
	}
	void ApplyStores(const Pending& pending) {
		ApplyStoresOf(slots.at(pending.slot));
		slots.erase(pending.slot);
	}
	template <typename Add>
	void AllBufferPages(Add&& add) const {
		add(CachePage(0), CachePage(12));
	}

	// --- events ---
	void Settle(const Dispatch& d) { // the synchronous settle's effects
		for (const int i: d.cache) owned.insert(i);
		ApplyStoresOf(d);
	}
	void DoDispatch(const ProgramDef& p, uint64_t id) {
		Dispatch d;
		d.id = id;
		d.tick = cur;
		d.hash = p.hash;
		for (const int i: p.cache) {
			if (unmapped_cache.count(i) == 0) d.cache.push_back(i); // the guest never targets unmapped memory
		}
		d.store = p.store;
		log.push_back(d);
		if (!lazy) {
			Wait(cur);
			Settle(d);
			return;
		}
		if (fence) {
			if (id % 3 != 0) {
				Pending pending;
				pending.hash = p.hash;
				for (const int i: d.cache) {
					pending.cache.Add(CachePage(i));
					const int n = (i + 1) % kCachePages;
					if (unmapped_cache.count(n) == 0) pending.cache.Add(CachePage(n)); // over-marking
				}
				for (const auto& [pg, w]: d.store) {
					pending.store.Add(PageOf(StoreDword(pg, w), kStorePageSize));
					pending.store.Add(PageOf(StoreDword((pg + 1) % kStorePages, 0), kStorePageSize));
				}
				if (fence_drop && !d.cache.empty()) {
					(void)pending.cache.Subtract(CachePage(d.cache.front()), kCachePageSize, kCachePageSize);
				}
				RecordPending(t, *this, std::move(pending));
				max_pending = std::max(max_pending, static_cast<int>(t.PendingCount()));
				return;
			}
			Wait(cur); // no certificate: the synchronous settle, after the older lazy ones
			(void)Finish(t, *this, t.PendingCount(), Force::None);
			Settle(d);
			return;
		}
		Why why {};
		if (Start(t, *this, mode, p.hash, why)) {
			Record(t, *this, p.hash);
			max_pending = std::max(max_pending, static_cast<int>(t.PendingCount()));
			return;
		}
		std::optional<Pending> shadow;
		if (why == Why::Eligible) {
			shadow = t.Predict(
			    p.hash, [&](uint64_t page, auto&& add) { BuffersOf(page, add); },
			    [&](uint64_t page, uint64_t size) { return Mapped(page, size); });
		}
		Wait(cur);
		if (faults.sync_before_lazy) {
			Settle(d);
			(void)Finish(t, *this, t.PendingCount(), Force::None);
		} else {
			(void)Finish(t, *this, t.PendingCount(), Force::None);
			Settle(d);
		}
		(void)t.Settled(p.hash, shadow ? &*shadow : nullptr, ObservedOf(d));
	}
	// The stores a label must see: every dispatch recorded before it.
	std::map<uint64_t, uint64_t> Required() const {
		std::map<uint64_t, uint64_t> req;
		for (const auto& d: log) {
			for (const auto& [p, w]: d.store) {
				if (refused_store.count(p) == 0) req[StoreDword(p, w)] = d.id;
			}
		}
		return req;
	}
	void DoLabel(uint64_t n) {
		const bool defer = lazy && !faults.no_label_hook &&
		                   ((fence ? t.LabelMustDeferAny() : t.LabelMustDefer()) || !deferred.empty());
		if (defer) {
			deferred.push_back({n, cur, Required()});
			return;
		}
		written_labels.push_back({n, guest});
	}
	// The completion runner + GPU thread: deferred labels whose tick completed are written.
	void ServiceLabels() {
		while (!gated_flips.empty() && Complete(gated_flips.front().tick)) {
			if (!gate_no_finish) (void)Finish(t, *this, 0, Force::None);
			for (const auto& [addr, idv]: gated_flips.front().required) {
				const auto it = guest.find(addr);
				if ((it == guest.end() ? 0 : it->second) < idv) flip_stale++;
			}
			flips_completed++;
			gated_flips.pop_front();
		}
		while (!deferred.empty() && Complete(deferred.front().tick)) {
			if (!faults.label_without_finish) (void)Finish(t, *this, 0, Force::None);
			written_labels.push_back({deferred.front().n, guest});
			deferred.pop_front();
		}
	}
	void GpuProgress(Rng& rng) {
		if (rng.Below(2) == 0) cur++; // a flush submits the recording
		completed = std::min(cur - 1, completed + static_cast<uint64_t>(rng.Below(3)));
		ServiceLabels();
	}
	uint64_t ReadCache(int i) {
		if (lazy && owned.count(i) != 0) { // a GPU-owned page drains (ReadMemory)
			Wait(cur);
			(void)Finish(t, *this, 0, Force::None);
			ServiceLabels();
		}
		if (owned.count(i) == 0) return 0; // read as clean: guest bytes (stale if the GPU wrote it)
		uint64_t latest = 0;
		for (const auto& d: log) {
			for (const int c: d.cache) {
				if (c == i) latest = d.id;
			}
		}
		return latest;
	}
	uint64_t ReadStore(int p, int w) {
		if (lazy) {
			// RenderContext::SynchronizeGpuBackingForRead: the newest intersecting publication's tick
			uint64_t tick = 0;
			for (const auto& [token, pages]: pubs) {
				if (pages.Contains(PageOf(StoreDword(p, w), kStorePageSize))) tick = std::max(tick, pub_tick[token]);
			}
			if (tick != 0) {
				Wait(tick);
				if (!faults.reader_without_finish) (void)Finish(t, *this, 0, Force::None);
				ServiceLabels();
			}
		}
		const auto it = guest.find(StoreDword(p, w));
		return it == guest.end() ? 0 : it->second;
	}
	void DoUnmap(int i, uint64_t remap_id) {
		if (lazy && !faults.no_unmap_hook) BeforeUnmap(t, *this, CachePage(i), kCachePageSize);
		unmapped_cache.insert(i);
		owned.erase(i);
		(void)remap_id;
	}
	void DoUnmapStore(int p, uint64_t remap_id) {
		if (lazy && !faults.no_unmap_hook) BeforeUnmap(t, *this, kStoreBase + static_cast<uint64_t>(p) * kStorePageSize, kStorePageSize);
		for (int w = 0; w < kDwords; w++) guest[StoreDword(p, w)] = remap_id; // a new allocation (same sequence as ids)
	}
	void DoFlip() {
		if (lazy && fence && flip_gate) {
			t.Flip();
			(void)Finish(t, *this, 0, Force::None); // completed ones only: no wait at the flip
			if (t.HasPending()) gated_flips.push_back({cur, Required()});
			ServiceLabels();
			return;
		}
		if (lazy && !faults.no_flip_hook) AtFlip(t, *this, false);
		ServiceLabels();
	}
	void Drain() {
		Wait(cur);
		if (lazy) (void)Finish(t, *this, t.PendingCount(), Force::None);
		ServiceLabels();
	}
};

// One seeded schedule on both worlds; returns false when they disagree.
struct ScheduleResult {
	bool equal = true;
	int  flips_completed = 0;
	int  lazy_settles = 0, crashes = 0, max_pending = 0;
	Counters counters;
};

ScheduleResult RunSchedule(uint64_t seed, Mode mode, const ModelFaults& faults, bool with_unmaps, bool wide,
                           bool late_programs, bool fence = false, bool fence_drop = false, bool flip_gate = false,
                           bool gate_no_finish = false) {
	Rng rng {seed * 2654435761ull + 17};
	std::vector<ProgramDef> programs(3);
	for (int k = 0; k < 3; k++) {
		programs[k].hash = 0x1000 + static_cast<uint64_t>(k);
		for (int c = 0; c < 1 + rng.Below(3); c++) programs[k].cache.push_back(rng.Below(kCachePages));
		if (k != 2) { // program 2 has no store history
			for (int s = 0; s < 1 + rng.Below(4); s++) programs[k].store.push_back({rng.Below(kStorePages), rng.Below(kDwords)});
		}
	}
	World ref, lz;
	lz.lazy = true;
	lz.mode = mode;
	lz.wide = wide;
	lz.faults = faults;
	lz.fence      = fence;
	lz.fence_drop = fence_drop;
	lz.flip_gate      = flip_gate;
	lz.gate_no_finish = gate_no_finish;
	ScheduleResult r;
	uint64_t id = 0, label = 0; // id: dispatches and remaps share one sequence (newer = larger)
	for (int step = 0; step < 400; step++) {
		const int ev = rng.Below(100);
		if (ev < 40) {
			const auto& p = programs[rng.Below(3)];
			id++;
			ref.DoDispatch(p, id);
			lz.DoDispatch(p, id);
		} else if (ev < 55) {
			label++;
			ref.DoLabel(label);
			lz.DoLabel(label);
		} else if (ev < 65) {
			const int i = rng.Below(kCachePages);
			const auto a = ref.ReadCache(i), b = lz.ReadCache(i);
			if (a != b) { r.equal = false; WHY("step %d cache read page %d ref %llu lazy %llu\n", step, i, (unsigned long long)a, (unsigned long long)b); }
		} else if (ev < 75) {
			const int p = rng.Below(kStorePages), w = rng.Below(kDwords);
			const auto a = ref.ReadStore(p, w), b = lz.ReadStore(p, w);
			if (a != b) { r.equal = false; WHY("step %d store read %d.%d ref %llu lazy %llu\n", step, p, w, (unsigned long long)a, (unsigned long long)b); }
		} else if (ev < 78 && with_unmaps) {
			id++;
			if (rng.Below(2) == 0) {
				const int i = rng.Below(kCachePages);
				ref.DoUnmap(i, id);
				lz.DoUnmap(i, id);
			} else {
				const int p = rng.Below(kStorePages);
				ref.DoUnmapStore(p, id);
				lz.DoUnmapStore(p, id);
			}
		} else if (ev < 80) {
			// a buffer was created over a store page: its stores are refused from now on (both)
			const int p = rng.Below(kStorePages);
			if (rng.Below(4) == 0) {
				lz.Drain(); // settles before the change (the refusal applies to later finishes in both)
				ref.refused_store.insert(p);
				lz.refused_store.insert(p);
			}
		} else if (ev < 84) {
			ref.DoFlip();
			lz.DoFlip();
		} else if (ev < 86 && late_programs && step > 250) {
			programs[rng.Below(3)].cache.push_back(rng.Below(kCachePages)); // a late page
		} else {
			lz.GpuProgress(rng);
		}
		if (static_cast<int>(lz.t.PendingCount()) > static_cast<int>(kSlots)) r.equal = false;
	}
	lz.Drain();
	ref.Drain();
	// labels: each written after the stores recorded before it (never older bytes)
	if (lz.written_labels.size() != ref.written_labels.size()) r.equal = false;
	for (size_t k = 0; k < lz.written_labels.size() && k < ref.written_labels.size(); k++) {
		if (lz.written_labels[k].first != ref.written_labels[k].first) r.equal = false;
		for (const auto& [addr, idv]: ref.written_labels[k].second) {
			const auto it = lz.written_labels[k].second.find(addr);
			const uint64_t got = it == lz.written_labels[k].second.end() ? 0 : it->second;
			if (got < idv) { r.equal = false; WHY("label %zu dword %llx ref %llu lazy %llu\n", k, (unsigned long long)addr, (unsigned long long)idv, (unsigned long long)got); }

		}
	}
	if (lz.guest != ref.guest) { r.equal = false; WHY("final guest differs\n"); }
	if (fence) {
		// The fence over-marks: every page the reference owns is owned, never fewer.
		for (const int i: ref.owned) {
			if (lz.owned.count(i) == 0) { r.equal = false; WHY("fence: page %d not owned\n", i); }
		}
	} else if (!wide && lz.owned != ref.owned) { r.equal = false; WHY("final owned differs\n"); }
	if (lz.written_labels.size() != ref.written_labels.size()) WHY("label counts %zu vs %zu\n", lz.written_labels.size(), ref.written_labels.size());
	if (lz.crashes != 0) r.equal = false;
	if (lz.flip_stale != 0) { r.equal = false; WHY("a gated flip completed before %d store(s)\n", lz.flip_stale); }
	r.flips_completed = lz.flips_completed;
	r.lazy_settles = static_cast<int>(lz.t.Window().lazy);
	r.crashes      = lz.crashes;
	r.max_pending  = lz.max_pending;
	r.counters     = lz.t.Window();
	return r;
}

Observed Obs(std::vector<uint64_t> cache, std::vector<uint64_t> stores = {}) {
	Observed o;
	o.cache_pages     = std::move(cache);
	o.store_addresses = std::move(stores);
	o.stores          = static_cast<uint32_t>(o.store_addresses.size());
	return o;
}

int RunModelMutants() {
	struct M {
		const char* name;
		ModelFaults f;
		bool        unmaps;
	};
	std::vector<M> ms;
	{ ModelFaults f; f.label_without_finish = true; ms.push_back({"label written without finishing", f, false}); }
	{ ModelFaults f; f.reader_without_finish = true; ms.push_back({"publication reader does not finish", f, false}); }
	{ ModelFaults f; f.sync_before_lazy = true; ms.push_back({"sync settle before older lazy ones", f, false}); }
	{ ModelFaults f; f.no_label_hook = true; ms.push_back({"label hook missing", f, false}); }
	{ ModelFaults f; f.no_unmap_hook = true; ms.push_back({"unmap hook missing", f, true}); }
	{ ModelFaults f; f.end_before_record = true; ms.push_back({"publication ends at record", f, false}); }
	int caught = 0;
	g_quiet = true;
	for (const auto& m: ms) {
		bool failed = false;
		for (uint64_t seed = 1; seed <= 400 && !failed; seed++) {
			failed = !RunSchedule(seed, Mode::On, m.f, m.unmaps, false, false).equal;
		}
		std::printf("model mutant %-40s %s\n", m.name, failed ? "CAUGHT" : "MISSED");
		caught += failed ? 1 : 0;
	}
	g_quiet = false;
	std::printf("model mutants: %d/%zu caught\n", caught, ms.size());
	return caught == static_cast<int>(ms.size()) ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
	const bool model_mutants = argc > 1 && std::strcmp(argv[1], "--model-mutants") == 0;
	if (argc > 2 && std::strcmp(argv[1], "--debug") == 0) {
		g_debug_seed = std::strtoull(argv[2], nullptr, 10);
		const auto r = RunSchedule(g_debug_seed, Mode::On, {}, (g_debug_seed % 2) == 0, argc > 3, false);
		std::printf("seed %llu equal %d lazy %d\n", (unsigned long long)g_debug_seed, r.equal ? 1 : 0, r.lazy_settles);
		return 0;
	}
	// switch parse
	{
		CHECK(ParseMode(nullptr) == Mode::Off && ParseMode("") == Mode::Off && ParseMode("0") == Mode::Off);
		CHECK(ParseMode("off") == Mode::Off && ParseMode("bogus") == Mode::Off);
		CHECK(ParseMode("verify") == Mode::Verify && ParseMode("2") == Mode::Verify);
		CHECK(ParseMode("1") == Mode::On && ParseMode("on") == Mode::On);
		const auto list = ParseSyncList("0x3370034729586756, b809f98b6917afc1,zz,1");
		CHECK(list.size() == 3 && list[0] == 0x3370034729586756ull && list[1] == 0xb809f98b6917afc1ull && list[2] == 1);
		CHECK(ParseSyncList(nullptr).empty() && ParseSyncList(",,").empty());
	}
	// PageSet
	{
		PageSet s;
		CHECK(s.Add(CachePage(1)) && !s.Add(CachePage(1)) && s.Add(CachePage(2)) && s.Add(CachePage(5)));
		std::vector<std::pair<uint64_t, uint64_t>> runs;
		s.ForEachRange(kCachePageSize, [&](uint64_t b, uint64_t e) { runs.push_back({b, e}); });
		CHECK(runs.size() == 2 && runs[0].first == CachePage(1) && runs[0].second == CachePage(3) &&
		      runs[1].first == CachePage(5) && runs[1].second == CachePage(6));
		CHECK(s.Intersects(CachePage(2) + 100, 8, kCachePageSize) && !s.Intersects(CachePage(3), kCachePageSize, kCachePageSize));
		CHECK(s.Subtract(CachePage(1), 2 * kCachePageSize, kCachePageSize) == 2 && s.Size() == 1);
	}
	// R6 learning: 16 synchronous settles, then eligible only with a stable set; a new page resets it
	{
		Tracker t;
		Why     why {};
		const uint64_t h = 0xA;
		CHECK(t.Decide(h) == Why::Learning);
		for (int k = 0; k < 16; k++) {
			CHECK(!t.Begin(Mode::On, h, why) && why == Why::Learning);
			(void)t.Settled(h, nullptr, Obs({CachePage(1)}, {StoreDword(0, 1)}));
		}
		CHECK(t.Decide(h) == Why::Unstable); // the first settle added the pages: 15 stable since
		(void)t.Settled(h, nullptr, Obs({CachePage(1)}, {StoreDword(0, 1)}));
		CHECK(t.Begin(Mode::On, h, why) && why == Why::Eligible);
		CHECK(!t.Begin(Mode::Verify, h, why) && why == Why::Eligible && t.Window().eligible == 2 && t.Window().lazy == 1);
		Tracker u;
		for (int k = 0; k < 16; k++) {
			(void)u.Settled(h, nullptr, Obs({CachePage(k % 2 == 0 ? 1 : 2)})); // pages 1 and 2 alternate
		}
		CHECK(u.Decide(h) == Why::Unstable); // page 2 was new at settle 2: 14 stable since
		for (int k = 0; k < 2; k++) (void)u.Settled(h, nullptr, Obs({CachePage(1)}));
		CHECK(u.Decide(h) == Why::Eligible); // union {1,2} is the prediction: monotonic
		const auto pred = u.Predict(h, [](uint64_t, auto&&) {}, [](uint64_t, uint64_t) { return true; });
		CHECK(pred.cache.Contains(CachePage(1)) && pred.cache.Contains(CachePage(2)) && pred.cache.Size() == 2);
		(void)u.Settled(h, nullptr, Obs({CachePage(7)})); // a new page resets stability
		CHECK(u.Decide(h) == Why::Unstable);
		Tracker v;
		for (int k = 0; k < 16; k++) (void)v.Settled(h, nullptr, Obs({CachePage(1)}));
		CHECK(v.Find(h)->settles == 16 && v.Find(h)->stable == 15 && v.Decide(h) == Why::Unstable);
		(void)v.Settled(h, nullptr, Obs({CachePage(1)}));
		CHECK(v.Decide(h) == Why::Eligible);
		// store logs past the lazy download keep a program synchronous
		Tracker w;
		Observed big = Obs({CachePage(1)});
		big.stores   = kMaxLazyStores + 1;
		for (int k = 0; k < 20; k++) (void)w.Settled(h, nullptr, big);
		CHECK(w.Decide(h) == Why::StoreTail);
		// lazyset2: recency. One big settle early in the session no longer blocks forever: 16 settles
		// in a row that fit the lazy download make the program eligible again; a new big one blocks.
		Tracker x;
		for (int k = 0; k < 20; k++) (void)x.Settled(h, nullptr, Obs({CachePage(1)}));
		CHECK(x.Decide(h) == Why::Eligible);
		(void)x.Settled(h, nullptr, big);
		CHECK(x.Decide(h) == Why::StoreTail && x.Find(h)->max_stores == kMaxLazyStores + 1);
		for (int k = 0; k < 15; k++) (void)x.Settled(h, nullptr, Obs({CachePage(1)}));
		CHECK(x.Decide(h) == Why::StoreTail);
		(void)x.Settled(h, nullptr, Obs({CachePage(1)}));
		CHECK(x.Decide(h) == Why::Eligible); // max_stores stays (diagnostic only)
	}
	// lazyset3: store pages are predicted per 64 KiB block; LatePages names the pages CountLate counts
	{
		Tracker t;
		const uint64_t h = 0xC;
		for (int k = 0; k < 17; k++) (void)t.Settled(h, nullptr, Obs({CachePage(1)}, {StoreDword(1, 0)}));
		const auto pred = t.Predict(h, [](uint64_t, auto&&) {}, [](uint64_t, uint64_t) { return true; });
		const uint64_t block = (kStoreBase + kStorePageSize) & ~(kStorePredictGranule - 1);
		CHECK(pred.store.Size() == kStorePredictGranule / kStorePageSize);
		CHECK(pred.store.Contains(block) && pred.store.Contains(block + kStorePredictGranule - kStorePageSize));
		CHECK(!pred.store.Contains(block + kStorePredictGranule));
		// a store 8 pages away in the same block is no longer late; one in the next block still is
		Observed near_obs = Obs({CachePage(1)}, {StoreDword(9, 0)});
		CHECK(StoreDword(9, 0) / 1 != 0);
		const auto late_near = Tracker::CountLate(pred, near_obs);
		CHECK(late_near.store == ((StoreDword(9, 0) & ~(kStorePredictGranule - 1)) == block ? 0u : 1u));
		Observed far_obs = Obs({CachePage(1), CachePage(5)}, {StoreDword(1, 0)});
		const auto lp = Tracker::LatePages(pred, far_obs);
		CHECK(lp.size() == 1 && !lp[0].store && lp[0].address == CachePage(5));
	}
	// R5: a late page is counted, the program relearns; the second late event is sticky; pinned
	{
		Tracker t;
		const uint64_t h = 0xB;
		for (int k = 0; k < 17; k++) (void)t.Settled(h, nullptr, Obs({CachePage(1)}, {StoreDword(1, 0)}));
		CHECK(t.Decide(h) == Why::Eligible);
		auto pred = t.Predict(h, [](uint64_t, auto&&) {}, [](uint64_t, uint64_t) { return true; });
		CHECK(pred.store_history && pred.store.Contains(kStoreBase + kStorePageSize));
		auto late = t.Settled(h, &pred, Obs({CachePage(1), CachePage(3)}, {StoreDword(1, 2), StoreDword(16, 0)}));
		CHECK(late.cache == 1 && late.store == 1);
		CHECK(t.Window().late_cache_pages == 1 && t.Window().late_store_pages == 1 && t.Window().late_events == 1);
		CHECK(t.Decide(h) == Why::Relearn && !t.Find(h)->sticky);
		for (int k = 0; k < 4; k++) (void)t.Settled(h, nullptr, Obs({CachePage(1)}));
		CHECK(t.Decide(h) != Why::Relearn);
		for (int k = 0; k < 16; k++) (void)t.Settled(h, nullptr, Obs({CachePage(1)}));
		CHECK(t.Decide(h) == Why::Eligible);
		pred = t.Predict(h, [](uint64_t, auto&&) {}, [](uint64_t, uint64_t) { return true; });
		late = t.Settled(h, &pred, Obs({CachePage(9)}));
		CHECK(late.cache == 1 && t.Find(h)->sticky && t.StickyPrograms() == 1 && t.Decide(h) == Why::Sticky);
		for (int k = 0; k < 40; k++) (void)t.Settled(h, nullptr, Obs({CachePage(9)}));
		CHECK(t.Decide(h) == Why::Sticky);
		// an overflowed page list counts as a late event
		Tracker o;
		for (int k = 0; k < 17; k++) (void)o.Settled(h, nullptr, Obs({CachePage(1)}));
		auto p2 = o.Predict(h, [](uint64_t, auto&&) {}, [](uint64_t, uint64_t) { return true; });
		Observed ov = Obs({CachePage(1)});
		ov.overflow = true;
		(void)o.Settled(h, &p2, ov);
		CHECK(o.Window().late_events == 1 && o.Decide(h) == Why::Relearn);
		// pinned
		Tracker q;
		q.SetPinned({h});
		for (int k = 0; k < 40; k++) (void)q.Settled(h, nullptr, Obs({CachePage(1)}));
		Why why {};
		CHECK(!q.Begin(Mode::On, h, why) && why == Why::Pinned && q.Window().why[static_cast<size_t>(Why::Pinned)] == 1);
		// the lost store-log tail is a late store page
		Tracker tl;
		for (int k = 0; k < 17; k++) (void)tl.Settled(h, nullptr, Obs({}, {StoreDword(0, 0)}));
		auto p3 = tl.Predict(h, [](uint64_t, auto&&) {}, [](uint64_t, uint64_t) { return true; });
		Observed lost = Obs({}, {StoreDword(0, 0)});
		lost.tail_lost = 5;
		CHECK(tl.Settled(h, &p3, lost).store == 1 && tl.Window().tail_lost == 5);
	}
	// R5 in the world: a late page is taken at finish (as the synchronous settle would), counted,
	// and the program settles synchronously next time
	{
		World w;
		w.lazy = true;
		w.mode = Mode::On;
		ProgramDef p {0x12, {1}, {}};
		for (int k = 0; k < 17; k++) w.DoDispatch(p, static_cast<uint64_t>(k + 1));
		p.cache.push_back(8);
		w.DoDispatch(p, 30);
		CHECK(w.t.PendingCount() == 1 && w.owned.count(8) == 0);
		w.Drain();
		CHECK(w.owned.count(8) == 1 && w.t.Window().late_cache_pages == 1 && w.t.Decide(0x12) == Why::Relearn);
		w.DoDispatch(p, 31);
		CHECK(!w.t.HasPending());
	}
	// R1 + the r0b crash: the whole-buffer widening is clipped to mapped pages
	{
		Tracker t;
		const uint64_t h = 0xC;
		for (int k = 0; k < 17; k++) (void)t.Settled(h, nullptr, Obs({CachePage(1)}));
		const auto widen = [](uint64_t page, auto&& add) {
			if (page >= CachePage(0) && page < CachePage(6)) add(CachePage(0), CachePage(6));
		};
		const auto hole = [](uint64_t page, uint64_t) { return page != CachePage(4); }; // unmapped 64 KiB-like hole
		const auto pred = t.Predict(h, widen, hole);
		CHECK(pred.cache.Size() == 5 && !pred.cache.Contains(CachePage(4)) && pred.cache.Contains(CachePage(5)));
		CHECK(t.Window().clipped_pages == 1 && t.Window().predicted_cache_pages == 5);
		const auto none = t.Predict(h, widen, [](uint64_t, uint64_t) { return false; });
		CHECK(none.cache.Empty());
		// a page written in the hole is never taken at finish either (counted)
		World w;
		w.lazy = true;
		w.mode = Mode::On;
		w.wide = true;
		w.unmapped_cache.insert(4);
		ProgramDef p {h, {1}, {}};
		for (int k = 0; k < 17; k++) w.DoDispatch(p, static_cast<uint64_t>(k + 1));
		CHECK(w.t.Decide(h) == Why::Eligible);
		w.DoDispatch(p, 100); // lazy: widened to buffer A minus the hole
		CHECK(w.t.PendingCount() == 1 && w.crashes == 0 && w.owned.count(5) == 1 && w.owned.count(4) == 0);
		w.log.back().cache.push_back(4); // the GPU wrote into the hole (garbage pointer)
		w.slots.begin()->second.cache.push_back(4);
		w.Drain();
		CHECK(w.crashes == 0 && w.t.Window().unmapped_late_pages == 1 && w.owned.count(4) == 0);
	}
	// R2 + R3: store pages pending from record to finish; a label in the window is deferred to the
	// settle; a label before the dispatch is not; a program without store history defers nothing
	{
		World w;
		w.lazy = true;
		w.mode = Mode::On;
		ProgramDef st {0xD, {2}, {{1, 3}}};
		ProgramDef cache_only {0xE, {3}, {}};
		for (int k = 0; k < 17; k++) {
			w.DoDispatch(st, static_cast<uint64_t>(k + 1));
			w.DoDispatch(cache_only, static_cast<uint64_t>(k + 100));
		}
		w.DoLabel(1); // before the lazy dispatch: written now
		CHECK(w.written_labels.size() == 1 && w.deferred.empty());
		w.DoDispatch(cache_only, 200);
		CHECK(w.t.PendingCount() == 1 && !w.t.LabelMustDefer());
		w.DoLabel(2); // only a cache-only settle pending: not deferred
		CHECK(w.written_labels.size() == 2);
		w.DoDispatch(st, 201);
		CHECK(w.t.PendingCount() == 2 && w.t.LabelMustDefer());
		CHECK(!w.pubs.empty() && w.guest[StoreDword(1, 3)] == 17); // the store has not landed
		w.DoLabel(3);
		CHECK(w.written_labels.size() == 2 && w.deferred.size() == 1);
		CHECK(w.ReadCache(7) == 0); // an unrelated page never waits
		CHECK(w.t.PendingCount() == 2);
		w.completed = w.cur; // the GPU finishes; the label is written after the stores
		w.cur++;
		w.ServiceLabels();
		CHECK(w.written_labels.size() == 3 && w.written_labels[2].second[StoreDword(1, 3)] == 201);
		CHECK(w.pubs.empty() && !w.t.HasPending());
		// a read of a predicted store page between record and finish waits and sees the new bytes
		w.DoDispatch(st, 202);
		CHECK(w.t.PendingCount() == 1 && w.guest[StoreDword(1, 3)] == 201);
		CHECK(w.ReadStore(1, 3) == 202 && !w.t.HasPending());
		// a read of a predicted cache page waits for the dispatch and sees its bytes
		w.DoDispatch(st, 203);
		CHECK(w.owned.count(2) == 1 && w.t.PendingCount() == 1);
		CHECK(w.ReadCache(2) == 203);
		// refused stores (GPU-owned bytes) are dropped as the synchronous path drops them
		w.refused_store.insert(1);
		w.DoDispatch(st, 204);
		w.Drain();
		CHECK(w.guest[StoreDword(1, 3)] == 203);
	}
	// R4: unmap of a predicted page, a flip and the slot limit each finish pending settles first
	{
		World w;
		w.lazy = true;
		w.mode = Mode::On;
		ProgramDef st {0xF, {2}, {{0, 0}}};
		for (int k = 0; k < 17; k++) w.DoDispatch(st, static_cast<uint64_t>(k + 1));
		w.DoDispatch(st, 50);
		CHECK(w.t.PendingCount() == 1);
		w.DoUnmap(9, 1); // unrelated: nothing forced
		CHECK(w.t.PendingCount() == 1 && w.t.Window().forced_unmap == 0);
		w.DoUnmapStore(0, 2); // the predicted store page: the settle finishes before the remap
		CHECK(w.t.PendingCount() == 0 && w.t.Window().forced_unmap == 1);
		CHECK(w.guest[StoreDword(0, 0)] == 2); // the new allocation keeps its bytes
		CHECK(w.t.Find(0xF)->store.Size() == 1); // the prediction keeps it (a remap is only over-marked)
		w.DoDispatch(st, 51); // still lazy, its store published again, not late
		CHECK(w.t.PendingCount() == 1 && !w.pubs.empty());
		w.Drain();
		CHECK(w.guest[StoreDword(0, 0)] == 51 && w.t.Window().late_events == 0);
		w.DoDispatch(st, 52);
		w.DoFlip();
		CHECK(!w.t.HasPending());
		// slots: 8 at most, the oldest finishes first
		World s;
		s.lazy = true;
		s.mode = Mode::On;
		ProgramDef cache_only {0x10, {5}, {}};
		for (int k = 0; k < 17; k++) s.DoDispatch(cache_only, static_cast<uint64_t>(k + 1));
		for (int k = 0; k < 12; k++) s.DoDispatch(cache_only, static_cast<uint64_t>(k + 100));
		CHECK(s.max_pending == static_cast<int>(kSlots) && s.t.Window().forced_slots >= 1);
		// flip with one_frame: settles recorded before the previous flip finish, newer stay
		World ops;
		ops.lazy = true;
		ops.mode = Mode::On;
		ProgramDef p {0x11, {1}, {}};
		for (int k = 0; k < 17; k++) ops.DoDispatch(p, static_cast<uint64_t>(k + 1));
		ops.DoDispatch(p, 40); // recorded in frame 0
		CHECK(ops.t.PendingCount() == 1);
		AtFlip(ops.t, ops, true); // flip 1: recorded in the previous frame -> may stay
		CHECK(ops.t.PendingCount() == 1);
		AtFlip(ops.t, ops, true); // flip 2: older than the previous flip -> finishes
		CHECK(ops.t.PendingCount() == 0 && ops.t.Window().forced_flip == 1);
	}
	// equivalence: 2,000 seeded schedules without late pages end in the synchronous state
	{
		int unequal = 0, lazy_total = 0, crashes = 0;
		for (uint64_t seed = 1; seed <= 2000; seed++) {
			const auto r = RunSchedule(seed, Mode::On, {}, (seed % 2) == 0, false, false);
			unequal += r.equal ? 0 : 1;
			lazy_total += r.lazy_settles;
			crashes += r.crashes;
			if (!r.equal && unequal <= 3) std::printf("schedule %llu differs\n", static_cast<unsigned long long>(seed));
		}
		CHECK(unequal == 0 && crashes == 0);
		CHECK(lazy_total > 20000); // most settles past learning ran lazily
		// widened predictions (whole buffers): same guest bytes, labels, readers, never an unmapped page
		int wide_unequal = 0;
		for (uint64_t seed = 1; seed <= 500; seed++) {
			wide_unequal += RunSchedule(seed, Mode::On, {}, true, true, false).equal ? 0 : 1;
		}
		CHECK(wide_unequal == 0);
		// with late pages: counted, never a crash; labels and bytes still never older than the reference
		uint64_t late = 0;
		for (uint64_t seed = 1; seed <= 300; seed++) {
			const auto r = RunSchedule(seed, Mode::On, {}, false, false, true);
			late += r.counters.late_cache_pages;
			CHECK(r.crashes == 0);
		}
		CHECK(late > 0);
	}
	// verify mode: the counters equal the on mode's decisions for the same schedule (instant GPU)
	{
		for (uint64_t seed = 1; seed <= 200; seed++) {
			World on, ver;
			on.lazy = ver.lazy = true;
			on.mode = Mode::On;
			ver.mode = Mode::Verify;
			Rng rng {seed};
			std::vector<ProgramDef> ps = {{0x21, {1, 2}, {{0, 1}}}, {0x22, {6}, {}}, {0x23, {3}, {{2, 2}}}};
			uint64_t id = 0;
			for (int k = 0; k < 300; k++) {
				const int pick = rng.Below(3);
				if (k == 150) ps[pick].cache.push_back(10); // one late page
				id++;
				on.DoDispatch(ps[pick], id);
				ver.DoDispatch(ps[pick], id);
				on.completed = on.cur; // instant GPU: the next settle finishes the previous one first
				on.cur++;
			}
			on.Drain();
			const auto& a = on.t.Window();
			const auto& b = ver.t.Window();
			CHECK(a.settles == b.settles && a.eligible == b.eligible && a.why == b.why);
			CHECK(a.late_cache_pages == b.late_cache_pages && a.late_store_pages == b.late_store_pages &&
			      a.late_events == b.late_events);
			CHECK(a.predicted_cache_pages == b.predicted_cache_pages && on.t.StickyPrograms() == ver.t.StickyPrograms());
			CHECK(b.lazy == 0 && a.lazy == a.eligible && ver.slots.empty() && ver.pubs.empty());
			if (g_failed != 0) break;
		}
	}
	// line format
	{
		Counters c;
		c.settles = 690;
		c.eligible = 600;
		c.lazy = 600;
		c.why[static_cast<size_t>(Why::Learning)] = 32;
		c.why[static_cast<size_t>(Why::Unstable)] = 58;
		c.predicted_cache_pages = 1200;
		c.labels_deferred = 7;
		c.finished = 600;
		c.window_ns = 600 * 2'000'000ull;
		c.window_max_ns = 9'000'000;
		c.reader_waits = 3;
		c.reader_wait_ns = 1'500'000;
		char line[1024];
		FormatLine(line, sizeof(line), Mode::On, c, 1, 10.0);
		const std::string s = line;
		CHECK(s.rfind("BdaLazySettle 10s: mode on | settles 690 eligible 600 lazy 600 (learning 32 unstable 58 relearn 0", 0) == 0);
		CHECK(s.find("| late cache pages 0, late store pages 0, late events 0, tail lost 0 |") != std::string::npos);
		CHECK(s.find("predicted pages 1200 (19200 KiB)") != std::string::npos);
		CHECK(s.find("labels deferred 7 | forced: unmap 0 flip 0 slots 0 switch 0 | sticky programs 1") != std::string::npos);
		CHECK(s.find("reader waits 3 (1.50 ms) | window avg 2.000 max 9.000 ms (600 finished)") != std::string::npos);
		FormatLine(line, sizeof(line), Mode::Verify, c, 0, 10.0);
		CHECK(std::strstr(line, "mode verify") != nullptr && std::strstr(line, "reader waits") == nullptr);
		char tiny[16];
		FormatLine(tiny, sizeof(tiny), Mode::On, c, 0, 10.0);
		CHECK(std::strlen(tiny) == sizeof(tiny) - 1);
	}
	{
		// nps5 ryfence (KYTY_BDA_FENCE=1): 2,000 seeded schedules with fence-driven lazy settles end in
		// the reference's guest bytes and labels, own a superset of its pages, and see no late page.
		int unequal = 0, lazy = 0, forced_flip = 0;
		uint64_t late = 0;
		for (uint64_t seed = 1; seed <= 2000; seed++) {
			const auto r = RunSchedule(seed, Mode::On, {}, (seed % 2) == 0, false, false, true);
			unequal += r.equal ? 0 : 1;
			lazy += r.lazy_settles;
			late += r.counters.late_cache_pages + r.counters.late_store_pages;
			forced_flip += static_cast<int>(r.counters.forced_flip);
		}
		CHECK(unequal == 0);
		CHECK(lazy > 20000);
		CHECK(late == 0);
		// F5 as built (finish at the flip; the flip gate needs the GPU-thread hop, see the doc).
		CHECK(forced_flip > 0);
		// Mutant: a fence that misses a written page is caught (late pages or a differing world).
		int caught = 0;
		for (uint64_t seed = 1; seed <= 200; seed++) {
			const auto r = RunSchedule(seed, Mode::On, {}, false, false, false, true, true);
			caught += (!r.equal || r.counters.late_cache_pages != 0) ? 1 : 0;
		}
		CHECK(caught > 100);
		// Mutants of the label rule with the fence: without the label hook labels see older bytes.
		ModelFaults f;
		f.no_label_hook = true;
		int label_caught = 0;
		for (uint64_t seed = 1; seed <= 200; seed++) {
			label_caught += RunSchedule(seed, Mode::On, f, false, false, false, true).equal ? 0 : 1;
		}
		CHECK(label_caught > 0);
		// F4: a pending cache-only settle defers labels (R3's store-history test did not).
		Tracker t;
		Pending cache_only;
		cache_only.hash = 0x77;
		cache_only.cache.Add(CachePage(1));
		cache_only.store_history = false;
		t.Push(cache_only);
		CHECK(t.LabelMustDeferAny());
		CHECK(!t.LabelMustDefer()); // the old rule (mutant "defer only with store history") misses it
		// F5 gate: 2,000 schedules where flips never wait; every gated flip completes after the stores
		// recorded before it; the mutant completion without the finish is caught.
		int gate_unequal = 0, gated = 0, gate_forced = 0;
		for (uint64_t seed = 1; seed <= 2000; seed++) {
			const auto r = RunSchedule(seed, Mode::On, {}, (seed % 2) == 0, false, false, true, false, true);
			gate_unequal += r.equal ? 0 : 1;
			gated += r.flips_completed;
			gate_forced += static_cast<int>(r.counters.forced_flip);
		}
		CHECK(gate_unequal == 0);
		CHECK(gated > 1000);
		CHECK(gate_forced == 0); // the flip itself never waits
		int gate_caught = 0;
		for (uint64_t seed = 1; seed <= 400; seed++) {
			gate_caught += RunSchedule(seed, Mode::On, {}, false, false, false, true, false, true, true).equal ? 0 : 1;
		}
		CHECK(gate_caught > 0);
	}
	std::printf("bda_lazy_settle_tests: %d checks, %d failed\n", g_checks, g_failed);
	int rc = g_failed == 0 ? 0 : 1;
	if (model_mutants) {
		rc |= RunModelMutants();
	}
	return rc;
}
