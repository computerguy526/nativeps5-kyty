#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_BDALAZYSETTLE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_BDALAZYSETTLE_H_

#include "graphics/host_gpu/renderer/cache/bdaFenceExact.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <set>
#include <unordered_map>
#include <vector>

// KYTY_BDA_LAZY_SETTLE=0|verify|1 (live, default 0; nps5 lazyset, cpdesign-2026-12-07 lever A).
//
// A compute program that stores through BDA is settled right after its dispatch is recorded
// (BufferCache::SettleBdaWrites): the GPU is drained to learn which pages it wrote, those pages
// become GPU-owned, and the logged stores to pages without a cache buffer are written into guest
// memory. The drain is a full one by construction. The lazy settle replaces the eager drain with
// per-page ordering:
//  R1 the cache pages the program's settles ever wrote, widened to the whole cache buffers they
//     lie in and clipped to the GPU-mapped ranges, become GPU-owned at record time (as under a
//     writable binding: every reader orders after the dispatch through the GPU-dirty paths);
//  R2 the 4 KiB pages its store logs ever named get a pending backing publication keyed to the
//     dispatch's tick, completed when the settle finishes after the stores were applied (readers
//     that respect publications wait for that tick only);
//  R3 an end-of-pipe label recorded while a lazy settle of a program with store history is
//     pending is deferred to its tick, and written only after the settle finished (guest order =
//     the synchronous order);
//  R4 an unmap that intersects a pending prediction, a flip (every pending settle; with
//     KYTY_BDA_LAZY_SETTLE_FLIP=frame those older than the previous flip) and the 8 download
//     slots finish pending settles first;
//  R5 a page written outside the prediction ("late") is settled at finish, counted, and the
//     program settles synchronously again for 4 settles; after 2 late events it stays synchronous
//     (sticky); KYTY_BDA_LAZY_SETTLE_SYNC=<hash,...> pins programs to synchronous settles;
//  R6 a program settles synchronously for its first 16 settles and is eligible only once its
//     last 16 settles added no new page (stable set), and while its store logs fit the window the
//     lazy download keeps (prefix + KYTY lazy tail window).
// verify: the synchronous settle runs unchanged; beside it every decision above is computed and
// the written pages are compared with the prediction (the late counters must stay 0).
//
// This header is the decision part, free of the renderer runtime (no Vulkan, no logging, no
// clock), so tests/BdaLazySettleTests.cpp drives it with a synthetic GPU / guest model. All state
// is GPU-thread state (no lock).
namespace Libs::Graphics::BdaLazySettle {

enum class Mode : uint8_t { Off, Verify, On };

[[nodiscard]] inline Mode ParseMode(const char* value) noexcept {
	if (value == nullptr || value[0] == '\0' || std::strcmp(value, "0") == 0 ||
	    std::strcmp(value, "off") == 0) {
		return Mode::Off;
	}
	if (std::strcmp(value, "verify") == 0 || std::strcmp(value, "2") == 0) {
		return Mode::Verify;
	}
	if (std::strcmp(value, "1") == 0 || std::strcmp(value, "on") == 0) {
		return Mode::On;
	}
	return Mode::Off;
}

[[nodiscard]] constexpr const char* ModeName(Mode mode) noexcept {
	return mode == Mode::On ? "on" : mode == Mode::Verify ? "verify" : "off";
}

// KYTY_BDA_LAZY_SETTLE_SYNC=<hash,...>: hex shader hashes (with or without 0x) that always settle
// synchronously. Malformed entries are skipped.
[[nodiscard]] inline std::vector<uint64_t> ParseSyncList(const char* value) {
	std::vector<uint64_t> hashes;
	if (value == nullptr) {
		return hashes;
	}
	const char* p = value;
	while (*p != '\0') {
		while (*p == ',' || *p == ' ') {
			p++;
		}
		if (*p == '\0') {
			break;
		}
		char*      end  = nullptr;
		const auto hash = std::strtoull(p, &end, 16);
		if (end != p && (*end == ',' || *end == '\0' || *end == ' ')) {
			hashes.push_back(hash);
			p = end;
		} else {
			while (*p != ',' && *p != '\0') {
				p++;
			}
		}
	}
	return hashes;
}

constexpr uint32_t kLearnSettles  = 16; // R6: synchronous settles before a program may go lazy
constexpr uint32_t kStableSettles = 16; // R6: ... and that many settles in a row without a new page
constexpr uint32_t kRelearnSettles = 4; // R5: synchronous settles after a late event
constexpr uint32_t kStickyLateEvents =
    2; // R5: late events that make a program synchronous for good
constexpr uint32_t kSlots               = 8; // R4: download slots (FaultManager::BdaSlots)
constexpr uint64_t kCachePageSize       = uint64_t {1} << 14; // BufferCache::CACHING_PAGESIZE
constexpr uint64_t kStorePageSize       = 4096;               // R2 publication granule
constexpr uint64_t kStorePredictGranule = uint64_t {1} << 16; // lazyset3: store prediction block
// R6: a lazy settle downloads the store log's prefix (BufferCache::BDA_STORE_LOG_PREFIX) plus this
// many entries past it (its slot's tail window); a program whose settles logged more stays
// synchronous (the synchronous settle fetches any tail).
constexpr uint32_t kStoreLogPrefix  = 4096;
constexpr uint32_t kStoreTailWindow = 12288;
constexpr uint32_t kMaxLazyStores   = kStoreLogPrefix + kStoreTailWindow;

[[nodiscard]] constexpr uint64_t PageOf(uint64_t address, uint64_t page_size) noexcept {
	return address & ~(page_size - 1);
}

// A set of page base addresses of one page size.
class PageSet {
public:
	// true when the page is new
	bool Add(uint64_t page) { return m_pages.insert(page).second; }
	void AddRange(uint64_t begin, uint64_t end, uint64_t page_size) {
		for (uint64_t page = PageOf(begin, page_size); page < end; page += page_size) {
			m_pages.insert(page);
		}
	}
	[[nodiscard]] bool   Contains(uint64_t page) const { return m_pages.count(page) != 0; }
	[[nodiscard]] size_t Size() const noexcept { return m_pages.size(); }
	[[nodiscard]] bool   Empty() const noexcept { return m_pages.empty(); }
	void                 Clear() noexcept { m_pages.clear(); }
	// Pages that overlap [address, address + size) (page_size granules).
	[[nodiscard]] bool Intersects(uint64_t address, uint64_t size, uint64_t page_size) const {
		if (size == 0 || m_pages.empty()) {
			return false;
		}
		const auto it = m_pages.lower_bound(PageOf(address, page_size));
		return it != m_pages.end() && *it < address + size;
	}
	// Removes the pages that overlap [address, address + size); returns how many.
	size_t Subtract(uint64_t address, uint64_t size, uint64_t page_size) {
		if (size == 0) {
			return 0;
		}
		auto       it    = m_pages.lower_bound(PageOf(address, page_size));
		size_t     count = 0;
		const auto end   = address + size;
		while (it != m_pages.end() && *it < end) {
			it = m_pages.erase(it);
			count++;
		}
		return count;
	}
	// Runs of consecutive pages as [begin, end).
	template <typename Func>
	void ForEachRange(uint64_t page_size, Func&& func) const {
		bool     open  = false;
		uint64_t begin = 0;
		uint64_t end   = 0;
		for (const auto page: m_pages) {
			if (open && page == end) {
				end += page_size;
				continue;
			}
			if (open) {
				func(begin, end);
			}
			open  = true;
			begin = page;
			end   = page + page_size;
		}
		if (open) {
			func(begin, end);
		}
	}
	[[nodiscard]] const std::set<uint64_t>& Pages() const noexcept { return m_pages; }
	bool                                    operator==(const PageSet&) const = default;

private:
	std::set<uint64_t> m_pages;
};

// Why a settle runs (or would run) synchronously.
enum class Why : uint8_t {
	Eligible,
	Learning,
	Unstable,
	Relearn,
	Pinned,
	Sticky,
	StoreTail,
	Count
};
constexpr size_t                    WhyCount = static_cast<size_t>(Why::Count);
[[nodiscard]] constexpr const char* WhyName(Why why) noexcept {
	constexpr const char* names[] = {"eligible", "learning", "unstable", "relearn",
	                                 "pinned",   "sticky",   "storetail"};
	return static_cast<size_t>(why) < WhyCount ? names[static_cast<size_t>(why)] : "?";
}

// One program's history (keyed by shader hash).
struct Program {
	PageSet  cache;           // R1: 16 KiB pages its settles found written in cache buffers
	PageSet  store;           // R2: 4 KiB pages its store logs named
	uint32_t settles     = 0; // settles seen
	uint32_t stable      = 0; // settles in a row that added no page
	uint32_t relearn     = 0; // synchronous settles left after a late event
	uint32_t late_events = 0;
	uint32_t max_stores  = 0; // most stores one settle logged (diagnostic)
	uint32_t small_run   = 0; // settles in a row whose store log fit the lazy download (lazyset2)
	bool     sticky      = false;
};

// What one settle's dispatch wrote (from its written-page list and store log).
struct Observed {
	std::vector<uint64_t> cache_pages;       // 16 KiB page addresses (BDA written-page list)
	std::vector<uint64_t> store_addresses;   // logged store addresses (dword granular)
	uint32_t              stores    = 0;     // logged stores (incl. ones past the download)
	uint32_t              tail_lost = 0;     // stores past the lazy download (lost; counts late)
	bool                  overflow  = false; // more pages than the list holds
};

struct Late {
	uint64_t           cache = 0; // written cache pages outside the prediction
	uint64_t           store = 0; // store pages outside the prediction (or lost past the window)
	[[nodiscard]] bool Any() const noexcept { return cache != 0 || store != 0; }
};

// A settle recorded lazily (or, in verify mode, the prediction it would have had).
struct Pending {
	uint64_t hash          = 0;
	uint64_t tick          = 0;
	uint64_t flip          = 0; // Tracker::flips when recorded
	uint64_t recorded_ns   = 0;
	uint64_t token         = 0; // the R2 publication (0: none)
	uint32_t slot          = 0;
	bool     store_history = false;
	PageSet  cache; // R1 prediction (whole buffers, clipped to mapped ranges)
	PageSet  store; // R2 prediction
	// KYTY_BDA_FENCE_EXACT (bdaFenceExact.h; RecordPending only): the certified fence's byte
	// ranges, Normalize'd. Non-empty: R1 takes only these bytes of the `cache` pages and R2
	// publishes only these bytes; `cache` / `store` stay the page prediction (late pages, F7,
	// unmap, counters).
	BdaFenceExact::Ranges exact;
};

struct Counters {
	uint64_t                       settles = 0, eligible = 0, lazy = 0;
	std::array<uint64_t, WhyCount> why {};
	uint64_t late_cache_pages = 0, late_store_pages = 0, late_events = 0, tail_lost = 0;
	uint64_t predicted_cache_pages = 0, predicted_store_pages = 0, clipped_pages = 0;
	uint64_t labels_deferred = 0;
	uint64_t forced_unmap = 0, forced_flip = 0, forced_slots = 0, forced_switch = 0;
	uint64_t reader_waits = 0, reader_wait_ns = 0;
	uint64_t finished = 0, window_ns = 0, window_max_ns = 0;
	uint64_t sticky_new = 0, unmapped_late_pages = 0;
	bool     operator==(const Counters&) const = default;
};

// The decision state of the whole process (GPU thread).
class Tracker {
public:
	void               SetPinned(std::vector<uint64_t> hashes) { m_pinned = std::move(hashes); }
	[[nodiscard]] bool Pinned(uint64_t hash) const {
		return std::find(m_pinned.begin(), m_pinned.end(), hash) != m_pinned.end();
	}

	// R5/R6: whether a settle of `hash` may run lazily now.
	[[nodiscard]] Why Decide(uint64_t hash) const {
		if (Pinned(hash)) {
			return Why::Pinned;
		}
		const auto it = m_programs.find(hash);
		if (it == m_programs.end()) {
			return Why::Learning;
		}
		const auto& p = it->second;
		if (p.sticky) {
			return Why::Sticky;
		}
		if (p.settles < kLearnSettles) {
			return Why::Learning;
		}
		if (p.relearn > 0) {
			return Why::Relearn;
		}
		if (p.stable < kStableSettles) {
			return Why::Unstable;
		}
		// lazyset2: recency, not the all-time maximum (one big loading-time settle made a program
		// synchronous for the whole session); a big settle that does happen lazily is a late event.
		if (p.small_run < kStableSettles) {
			return Why::StoreTail;
		}
		return Why::Eligible;
	}

	// A settle begins: counts its decision. True when it runs lazily (mode On and eligible).
	bool Begin(Mode mode, uint64_t hash, Why& why) {
		why = Decide(hash);
		m_window.settles++;
		m_window.why[static_cast<size_t>(why)]++;
		if (why == Why::Eligible) {
			m_window.eligible++;
		}
		const bool lazy = mode == Mode::On && why == Why::Eligible;
		m_window.lazy += lazy ? 1u : 0u;
		return lazy;
	}

	// R1/R2: the prediction of an eligible settle. `buffers_of(page, add)` calls add(begin, end)
	// for every cache buffer overlapping the 16 KiB page (the whole-buffer widening);
	// `mapped(page, size)` tells whether the page lies in the GPU-mapped ranges (pages outside are
	// never taken: their guest bytes may be gone, the r0b crash).
	template <typename BuffersOf, typename Mapped>
	[[nodiscard]] Pending Predict(uint64_t hash, BuffersOf&& buffers_of, Mapped&& mapped) {
		Pending pending;
		pending.hash  = hash;
		pending.flip  = m_flips;
		const auto it = m_programs.find(hash);
		if (it == m_programs.end()) {
			return pending;
		}
		const auto& p = it->second;
		PageSet     wide;
		for (const auto page: p.cache.Pages()) {
			wide.Add(page);
			buffers_of(page, [&](uint64_t begin, uint64_t end) {
				wide.AddRange(begin, end, kCachePageSize);
			});
		}
		uint64_t clipped = 0;
		for (const auto page: wide.Pages()) {
			if (mapped(page, kCachePageSize)) {
				pending.cache.Add(page);
			} else {
				clipped++;
			}
		}
		// lazyset3: store pages are predicted per 64 KiB block (the guest maps direct memory in 64
		// KiB pieces), not per 4 KiB page: lzv2 saw 18 late store pages from a slowly walking page
		// set. Over-marking is safe (a publication a reader waits on, never an extra byte copied).
		for (const auto page: p.store.Pages()) {
			const auto block = page & ~(kStorePredictGranule - 1);
			pending.store.AddRange(block, block + kStorePredictGranule, kStorePageSize);
		}
		pending.store_history = !p.store.Empty();
		m_window.predicted_cache_pages += pending.cache.Size();
		m_window.predicted_store_pages += pending.store.Size();
		m_window.clipped_pages += clipped;
		return pending;
	}

	// lazyset3 diagnostics: the pages CountLate counts (cache page base / store page base, first
	// 16).
	struct LatePage {
		uint64_t address;
		bool     store;
	};
	[[nodiscard]] static std::vector<LatePage> LatePages(const Pending&  prediction,
	                                                     const Observed& observed) {
		std::vector<LatePage> out;
		PageSet               seen, seen_store;
		for (const auto page: observed.cache_pages) {
			const auto base = PageOf(page, kCachePageSize);
			if (seen.Add(base) && !prediction.cache.Contains(base) && out.size() < 16)
				out.push_back({base, false});
		}
		for (const auto address: observed.store_addresses) {
			const auto base = PageOf(address, kStorePageSize);
			if (seen_store.Add(base) && !prediction.store.Contains(base) && out.size() < 16)
				out.push_back({base, true});
		}
		return out;
	}

	// Pages written outside a prediction (R5); tail_lost stores count as late store pages.
	[[nodiscard]] static Late CountLate(const Pending& prediction, const Observed& observed) {
		Late    late;
		PageSet seen;
		for (const auto page: observed.cache_pages) {
			const auto base = PageOf(page, kCachePageSize);
			if (seen.Add(base) && !prediction.cache.Contains(base)) {
				late.cache++;
			}
		}
		PageSet seen_store;
		for (const auto address: observed.store_addresses) {
			const auto base = PageOf(address, kStorePageSize);
			if (seen_store.Add(base) && !prediction.store.Contains(base)) {
				late.store++;
			}
		}
		late.store += observed.tail_lost != 0 ? 1u : 0u;
		return late;
	}

	// After a settle's writes are known (a synchronous settle, verify's shadow of an eligible one,
	// or a lazy one finishing): R5 for an eligible prediction, then R6 learning. `prediction` is
	// null for settles that were not eligible.
	Late Settled(uint64_t hash, const Pending* prediction, const Observed& observed) {
		Late  late;
		auto& p = m_programs[hash];
		if (prediction != nullptr) {
			late = CountLate(*prediction, observed);
			m_window.late_cache_pages += late.cache;
			m_window.late_store_pages += late.store;
			m_window.tail_lost += observed.tail_lost;
		}
		Learn(p, observed);
		if (prediction != nullptr && (late.Any() || observed.overflow)) {
			m_window.late_events++;
			p.late_events++;
			p.relearn = kRelearnSettles;
			if (p.late_events >= kStickyLateEvents && !p.sticky) {
				p.sticky = true;
				m_window.sticky_new++;
				m_sticky++;
			}
		}
		return late;
	}

	// R6: merges a settle's pages into the history (monotonic: a prediction never shrinks).
	static void Learn(Program& p, const Observed& observed) {
		uint32_t added = 0;
		for (const auto page: observed.cache_pages) {
			added += p.cache.Add(PageOf(page, kCachePageSize)) ? 1u : 0u;
		}
		for (const auto address: observed.store_addresses) {
			added += p.store.Add(PageOf(address, kStorePageSize)) ? 1u : 0u;
		}
		p.stable = added == 0 && !observed.overflow ? p.stable + 1 : 0;
		p.settles++;
		p.max_stores = std::max(p.max_stores, observed.stores);
		p.small_run  = observed.stores > kMaxLazyStores ? 0 : p.small_run + 1;
		if (p.relearn > 0) {
			p.relearn--;
		}
	}

	// --- pending lazy settles (mode On) ---
	void                         Push(Pending pending) { m_pending.push_back(std::move(pending)); }
	[[nodiscard]] bool           HasPending() const noexcept { return !m_pending.empty(); }
	[[nodiscard]] size_t         PendingCount() const noexcept { return m_pending.size(); }
	[[nodiscard]] const Pending& Front() const { return m_pending.front(); }
	Pending                      PopFront() {
		auto front = std::move(m_pending.front());
		m_pending.pop_front();
		return front;
	}
	// A finished lazy settle: window age for the line.
	void NoteFinished(uint64_t recorded_ns, uint64_t now_ns) {
		const auto age = now_ns > recorded_ns ? now_ns - recorded_ns : 0;
		m_window.finished++;
		m_window.window_ns += age;
		m_window.window_max_ns = std::max(m_window.window_max_ns, age);
	}

	// R4 slots: the oldest must finish before another download slot is used.
	[[nodiscard]] bool SlotsFull() const noexcept { return m_pending.size() >= kSlots; }
	// nps5 ryfence F4 (KYTY_BDA_FENCE=1): a label recorded while any settle is pending is deferred
	// (R3 tested store history only: a cache-only settle's late page was not covered).
	[[nodiscard]] bool LabelMustDeferAny() const { return !m_pending.empty(); }
	// R3: a label recorded now is deferred to the pending settles' ticks.
	[[nodiscard]] bool LabelMustDefer() const {
		for (const auto& pending: m_pending) {
			if (pending.store_history) {
				return true;
			}
		}
		return false;
	}
	// R4 unmap: a pending prediction (or its slot) intersects [address, address + size).
	[[nodiscard]] bool UnmapIntersects(uint64_t address, uint64_t size) const {
		for (const auto& pending: m_pending) {
			if (pending.cache.Intersects(address, size, kCachePageSize) ||
			    pending.store.Intersects(address, size, kStorePageSize)) {
				return true;
			}
		}
		return false;
	}
	// R4 flip: settles recorded before the previous flip must finish now (at most one frame of
	// exposure). Call at each flip, then finish FlipDue() pending settles from the front.
	void                 Flip() { m_flips++; }
	[[nodiscard]] size_t FlipDue() const {
		size_t due = 0;
		for (const auto& pending: m_pending) {
			if (pending.flip + 1 < m_flips) {
				due++;
			} else {
				break;
			}
		}
		return due;
	}
	[[nodiscard]] uint64_t Flips() const noexcept { return m_flips; }
	// lazyset2 diagnostics: every program's history (hash, Program).
	template <typename Fn>
	void ForEachProgram(Fn&& fn) const {
		for (const auto& [hash, program]: m_programs) {
			fn(hash, program);
		}
	}

	// Counters of the current window (the 10 s line) and since start.
	Counters&                     Window() noexcept { return m_window; }
	[[nodiscard]] const Counters& Window() const noexcept { return m_window; }
	[[nodiscard]] uint64_t        StickyPrograms() const noexcept { return m_sticky; }
	void                          ResetWindow() noexcept { m_window = {}; }
	[[nodiscard]] const Program*  Find(uint64_t hash) const {
		const auto it = m_programs.find(hash);
		return it == m_programs.end() ? nullptr : &it->second;
	}

private:
	std::unordered_map<uint64_t, Program> m_programs;
	std::deque<Pending>                   m_pending;
	std::vector<uint64_t>                 m_pinned;
	Counters                              m_window;
	uint64_t                              m_flips  = 0;
	uint64_t                              m_sticky = 0;
};

// --- the renderer-facing steps, in the order the guest must observe them ---
// `Ops` is the renderer (BufferCache) or a test model. It provides:
//   bool Complete(uint64_t tick)            the GPU finished `tick`
//   void Wait(uint64_t tick)                block until it did (a GPU wait tagged bda)
//   uint64_t CurrentTick(), NowNs()
//   void BuffersOf(uint64_t page, Add add)  add(begin, end) per cache buffer over the page (R1
//   widening;
//                                           no call = exact pages)
//   bool Mapped(uint64_t page, uint64_t size)  inside the GPU-mapped ranges
//   void TakeOwnership(uint64_t begin, uint64_t end, uint64_t hash)  R1 (and late pages): GPU-owned
//   now uint64_t BeginPublication(const PageSet& store, uint64_t tick)    R2: returns the token
//   uint64_t BeginPublicationRanges(const BdaFenceExact::Ranges&, uint64_t tick)  optional: R2 of
//                                           byte ranges (RecordPending with Pending::exact)
//   void EndPublication(uint64_t token)
//   uint32_t RecordSlot()                    the download of the written-page list and store log
//   Observed Parse(const Pending&)          what the finished dispatch wrote (keeps its stores)
//   void ApplyStores(const Pending&)        writes the parsed stores into guest memory
//   void AllBufferPages(Add add)            every cache buffer (an overflowed page list)
enum class Force : uint8_t { None, Unmap, Flip, Slots, Switch };

template <typename Ops>
void FinishFront(Tracker& t, Ops& ops) {
	const auto pending  = t.PopFront();
	const auto observed = ops.Parse(pending);
	(void)t.Settled(pending.hash, &pending, observed); // R5 counts, R6 learning
	// R2: the publication ends right before the stores land, in the same step, and the stores land
	// before anything later (a deferred label) is written.
	if (pending.token != 0) {
		ops.EndPublication(pending.token);
	}
	ops.ApplyStores(pending);
	// R5: written cache pages outside the prediction are taken now, only inside mapped ranges.
	PageSet written;
	if (observed.overflow) {
		ops.AllBufferPages(
		    [&](uint64_t begin, uint64_t end) { written.AddRange(begin, end, kCachePageSize); });
	} else {
		for (const auto page: observed.cache_pages) {
			written.Add(PageOf(page, kCachePageSize));
		}
	}
	for (const auto page: written.Pages()) {
		if (pending.cache.Contains(page)) {
			continue;
		}
		if (ops.Mapped(page, kCachePageSize)) {
			ops.TakeOwnership(page, page + kCachePageSize, pending.hash);
		} else {
			t.Window().unmapped_late_pages++;
		}
	}
	t.NoteFinished(pending.recorded_ns, ops.NowNs());
}

// Finishes pending settles from the oldest: every completed one, and up to `wait_count` more that
// it waits for (counted under `why`). Returns how many finished.
template <typename Ops>
uint32_t Finish(Tracker& t, Ops& ops, size_t wait_count, Force why) {
	uint32_t finished = 0;
	while (t.HasPending()) {
		const auto tick = t.Front().tick;
		if (!ops.Complete(tick)) {
			if (wait_count == 0) {
				break;
			}
			auto& w = t.Window();
			switch (why) {
				case Force::Unmap: w.forced_unmap++; break;
				case Force::Flip: w.forced_flip++; break;
				case Force::Slots: w.forced_slots++; break;
				case Force::Switch: w.forced_switch++; break;
				case Force::None: break;
			}
			ops.Wait(tick);
		}
		if (wait_count != 0) {
			wait_count--;
		}
		FinishFront(t, ops);
		finished++;
	}
	return finished;
}

// A settle begins: the completed lazy settles finish first (the decision sees their pages), then
// the decision is counted. True when this settle runs lazily (then call Record).
template <typename Ops>
bool Start(Tracker& t, Ops& ops, Mode mode, uint64_t hash, Why& why) {
	if (t.HasPending()) {
		(void)Finish(t, ops, 0, Force::None);
	}
	return t.Begin(mode, hash, why);
}

// A lazy settle right after its dispatch was recorded (Start returned true).
template <typename Ops>
void Record(Tracker& t, Ops& ops, uint64_t hash) {
	(void)Finish(t, ops, 0, Force::None);
	if (t.SlotsFull()) {
		(void)Finish(t, ops, 1, Force::Slots); // R4: the oldest frees its download slot
	}
	auto pending = t.Predict(
	    hash, [&](uint64_t page, auto&& add) { ops.BuffersOf(page, add); },
	    [&](uint64_t page, uint64_t size) { return ops.Mapped(page, size); });
	pending.cache.ForEachRange(kCachePageSize, [&](uint64_t begin, uint64_t end) {
		ops.TakeOwnership(begin, end, hash);
	}); // R1
	const auto tick = ops.CurrentTick();
	if (!pending.store.Empty()) {
		pending.token = ops.BeginPublication(pending.store, tick); // R2
	}
	pending.slot        = ops.RecordSlot();
	pending.tick        = tick;
	pending.recorded_ns = ops.NowNs();
	t.Push(std::move(pending));
}

// nps5 ryfence (KYTY_BDA_FENCE=1, rysettle design E): a lazy settle whose prediction is given: the
// certified fence of the dispatch (bdaFence.h), a guaranteed superset of what it writes, so no
// learning, stability or store-tail rule applies. R1 ownership of `pending.cache`, R2 publication
// of `pending.store`, then the download slot, as Record. `pending.hash` names the program.
template <typename Ops>
void RecordPending(Tracker& t, Ops& ops, Pending pending) {
	(void)Finish(t, ops, 0, Force::None);
	if (t.SlotsFull()) {
		(void)Finish(t, ops, 1, Force::Slots); // R4: the oldest frees its download slot
	}
	// R1; with `pending.exact` (KYTY_BDA_FENCE_EXACT) only the fence bytes of those pages.
	pending.cache.ForEachRange(kCachePageSize, [&](uint64_t begin, uint64_t end) {
		if (pending.exact.empty()) {
			ops.TakeOwnership(begin, end, pending.hash);
		} else {
			BdaFenceExact::ForEachInside(pending.exact, begin, end, [&](uint64_t b, uint64_t e) {
				ops.TakeOwnership(b, e, pending.hash);
			});
		}
	});
	const auto tick = ops.CurrentTick();
	if (!pending.store.Empty()) {
		// R2; with `pending.exact` only the fence bytes (the store pages cover them), when the Ops
		// can publish byte ranges (BeginPublicationRanges); otherwise the pages, as before.
		if constexpr (requires { ops.BeginPublicationRanges(pending.exact, tick); }) {
			pending.token = pending.exact.empty() ? ops.BeginPublication(pending.store, tick)
			                                      : ops.BeginPublicationRanges(pending.exact, tick);
		} else {
			pending.token = ops.BeginPublication(pending.store, tick);
		}
	}
	pending.store_history =
	    true; // F4: labels defer behind it (LabelMustDeferAny covers cache-only too)
	pending.flip        = t.Flips();
	pending.slot        = ops.RecordSlot();
	pending.tick        = tick;
	pending.recorded_ns = ops.NowNs();
	auto& w             = t.Window();
	w.settles++;
	w.eligible++;
	w.lazy++;
	w.predicted_cache_pages += pending.cache.Size();
	w.predicted_store_pages += pending.store.Size();
	t.Push(std::move(pending));
}

// R4 unmap: pending settles over the range finish while it is still mapped (their stores must not
// land in a later allocation there). Predictions keep the range: dropping it made the next settle
// after a remap late (the unit model's equivalence failed); unmapped cache pages are never taken
// (Predict and the finish clip to the mapped ranges), a remapped page is only over-marked.
template <typename Ops>
void BeforeUnmap(Tracker& t, Ops& ops, uint64_t address, uint64_t size) {
	if (t.HasPending() && t.UnmapIntersects(address, size)) {
		(void)Finish(t, ops, t.PendingCount(), Force::Unmap);
	}
}

// R4 flip: every pending settle finishes (one_frame: only those recorded before the previous flip).
template <typename Ops>
void AtFlip(Tracker& t, Ops& ops, bool one_frame) {
	t.Flip();
	if (t.HasPending()) {
		(void)Finish(t, ops, one_frame ? t.FlipDue() : t.PendingCount(), Force::Flip);
	}
}

// "BdaLazySettle 10s: ..." (no newline).
inline int FormatLine(char* out, size_t cap, Mode mode, const Counters& c, uint64_t sticky_programs,
                      double seconds) {
	const auto w = [&](Why why) {
		return static_cast<unsigned long long>(c.why[static_cast<size_t>(why)]);
	};
	const auto u = [](uint64_t v) { return static_cast<unsigned long long>(v); };
	int        n = std::snprintf(
	    out, cap,
	    "BdaLazySettle %.0fs: mode %s | settles %llu eligible %llu lazy %llu (learning %llu "
	    "unstable %llu relearn %llu "
	    "pinned %llu sticky %llu storetail %llu) | late cache pages %llu, late store pages %llu, "
	    "late events %llu, "
	    "tail lost %llu | predicted pages %llu (%llu KiB), store pages %llu, clipped unmapped %llu "
	    "| labels deferred "
	    "%llu | forced: unmap %llu flip %llu slots %llu switch %llu | sticky programs %llu",
	    seconds, ModeName(mode), u(c.settles), u(c.eligible), u(c.lazy), w(Why::Learning),
	    w(Why::Unstable), w(Why::Relearn), w(Why::Pinned), w(Why::Sticky), w(Why::StoreTail),
	    u(c.late_cache_pages), u(c.late_store_pages), u(c.late_events), u(c.tail_lost),
	    u(c.predicted_cache_pages), u(c.predicted_cache_pages * (kCachePageSize / 1024)),
	    u(c.predicted_store_pages), u(c.clipped_pages), u(c.labels_deferred), u(c.forced_unmap),
	    u(c.forced_flip), u(c.forced_slots), u(c.forced_switch), u(sticky_programs));
	if (mode == Mode::On && n >= 0 && static_cast<size_t>(n) < cap) {
		n += std::snprintf(
		    out + n, cap - static_cast<size_t>(n),
		    " | reader waits %llu (%.2f ms) | window avg %.3f max %.3f ms (%llu finished)",
		    u(c.reader_waits), static_cast<double>(c.reader_wait_ns) / 1e6,
		    c.finished != 0
		        ? static_cast<double>(c.window_ns) / 1e6 / static_cast<double>(c.finished)
		        : 0.0,
		    static_cast<double>(c.window_max_ns) / 1e6, u(c.finished));
	}
	return n;
}

} // namespace Libs::Graphics::BdaLazySettle

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_BDALAZYSETTLE_H_
