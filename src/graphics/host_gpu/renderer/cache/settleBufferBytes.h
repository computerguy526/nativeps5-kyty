#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_SETTLEBUFFERBYTES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_SETTLEBUFFERBYTES_H_

// KYTY_MOVIE_LEAN buffer settle (movieLean.h; the buffer analogue of cache/supersededImages.h).
//
// GPU-dirty buffer bytes (BufferCache::m_gpu_modified_ranges) make the clean-for-a-backing-read
// predicate refuse a range until something publishes them (a download: a guest CPU fault's drain
// over its 512 KiB window, a command processor read, a side or eager readback) or a CPU-side write
// supersedes them. A writable binding of a whole buffer (a compute shader binding a 1.6 MiB
// per-draw-constant buffer) marks every byte GPU-dirty, written or not, and the tracker pages
// GPU-owned. Pages the CPU writes afterwards fault, and the fault drains (publishes) the whole
// window around them; pages nobody touches stay GPU-dirty until such a neighbour drain reaches
// them. While a movie plays lean (KYTY_MOVIE_LEAN=2) the passes whose buffers the CPU writes next
// to the constants are dropped, so no neighbour fault drains the window: constants the CPU wrote
// once stay GPU-dirty for minutes and every draw reading them fails its prepared-slot certificate
// ("certunclean", serial path).
//
// The settle looks only at the 4 KiB pages of reads that failed a certificate since its last sweep
// (at most 64; the draw-prep commit notes them) and decides per page:
//  - Drop: the GPU-dirty bytes lie on a page the tracker says the CPU owns (CPU-dirty, never
//  GPU-owned at the same
//    time: a CPU write since the last GPU write made it so). Those bytes are no source any more
//    (the next GPU use uploads the CPU's bytes over them), only the byte bookkeeping lags: the
//    marks go, nothing is copied.
//  - Publish: the page is GPU-owned (protected: no CPU write can have happened), its newest writer
//  has completed, the
//    previous sweep kept it too and no GPU write registered on it since (StuckWatch: stuck for a
//    whole interval, not a page the title is still writing), and no publication, side/eager
//    readback, address writer or GPU-modified image is pending over it. Its dirty bytes are queued
//    for an eager readback (BufferCache::TryIssueEagerReadback, appended at the end of the
//    recording at the next submission and published when it completes): the copy a neighbour drain
//    would have made, without the drain's GPU wait. Only with KYTY_MOVIE_LEAN_SETTLE_BUFFERS=2.
//  - Keep: everything else (no dirty bytes, anything pending, a writer still running or recent).
// The command processor's synchronous read path (KYTY_MOVIE_LEAN_SETTLE_READS) is not used.
// nps5 rylean3: KYTY_SETTLE_WINDOW_KB (default off; WindowConfig / SweepWindows below) widens a
// stuck refused page to the GPU-dirty pages of its drain window, which is what the dropped readers'
// drains published.
//
// Header only (tests/MovieLeanTests.cpp drives it on a synthetic buffer-ownership model).

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics::SettleBufferBytes {

// What the settle knows about one 4 KiB page of a refused read.
struct Page {
	bool dirty_bytes      = false; // GPU-dirty bytes on the page (m_gpu_modified_ranges)
	bool tracker_gpu      = false; // tracker: GPU-owned (protected against CPU access)
	bool tracker_cpu      = false; // tracker: CPU-dirty (hot pages included)
	bool readback_pending = false; // a side or eager readback holds bytes of the page
	bool publication_pending =
	    false; // a backing publication / early release over the page has not landed
	bool unbounded_pending = false; // an address-writing shader may still be writing anything
	bool writer_done       = false; // the newest GPU writer of the page's dirty bytes has completed
	bool written_since_last = false; // a GPU write of the page registered since the previous sweep
	bool image_over         = false; // a GPU-modified image covers bytes of the page
};

enum class Action : uint8_t {
	Keep,
	Drop,    // forget the GPU-dirty marks (the CPU owns the page)
	Publish, // queue an eager readback of the dirty bytes (publish =
	         // KYTY_MOVIE_LEAN_SETTLE_BUFFERS=2)
};

[[nodiscard]] constexpr Action Decide(const Page& p, bool publish) noexcept {
	if (!p.dirty_bytes || p.readback_pending || p.publication_pending || p.unbounded_pending ||
	    !p.writer_done) {
		return Action::Keep;
	}
	if (!p.tracker_gpu && p.tracker_cpu) {
		return Action::Drop;
	}
	if (publish && p.tracker_gpu && !p.written_since_last && !p.image_over) {
		return Action::Publish;
	}
	return Action::Keep;
}

// Why Decide keeps a page (diagnostics: the KYTY_CERT_SETTLE 10 s line); None when it does not keep
// it.
enum class Kept : uint8_t {
	None,
	Clean,   // no GPU-dirty bytes on the page
	Pending, // a readback, publication or address writer pending
	Running, // the newest writer has not completed
	Written, // GPU-owned and stuck, but not watched for a whole interval or written in it
	Image,   // GPU-owned and stuck, but a GPU-modified image covers bytes of the page
	Other,   // no rule applies (publication off, or neither tracker state)
};

[[nodiscard]] constexpr Kept KeepReason(const Page& p, bool publish) noexcept {
	if (Decide(p, publish) != Action::Keep) {
		return Kept::None;
	}
	if (!p.dirty_bytes) {
		return Kept::Clean;
	}
	if (p.readback_pending || p.publication_pending || p.unbounded_pending) {
		return Kept::Pending;
	}
	if (!p.writer_done) {
		return Kept::Running;
	}
	if (publish && p.tracker_gpu && p.written_since_last) {
		return Kept::Written;
	}
	if (publish && p.tracker_gpu && p.image_over) {
		return Kept::Image;
	}
	return Kept::Other;
}

[[nodiscard]] constexpr const char* ActionName(Action a) noexcept {
	switch (a) {
		case Action::Keep: return "keep";
		case Action::Drop: return "drop";
		case Action::Publish: return "publish";
	}
	return "?";
}

// "No GPU write registered since the previous sweep", per page. Write ticks cannot answer it
// (BufferCache prunes the ticks of completed writers to one floor), so the sweep watches the pages
// it kept: every GPU write registration (BufferCache::NoteBufferContentWrite: writable bindings,
// written ranges, image bytes, BDA settles, GPU-timeline CP writes) over one of them marks it. A
// page the previous sweep did not watch counts as written (GPU thread only).
class StuckWatch {
public:
	static constexpr size_t Capacity = 64;
	// The next interval watches these pages (aligned down to `page_size`, duplicates once, at most
	// Capacity). A page the ending interval watched and found unwritten carries its quiet streak on
	// (QuietStreak); any other page starts a new streak.
	void Reset(const uint64_t* pages, size_t count, uint64_t page_size) {
		const auto                        previous_count = m_count;
		const std::array<Entry, Capacity> previous       = m_entries;
		m_count                                          = 0;
		m_low                                            = UINT64_MAX;
		m_high                                           = 0;
		for (size_t i = 0; i < count && m_count < Capacity; i++) {
			const auto page = pages[i] & ~(page_size - 1);
			bool       seen = false;
			for (size_t k = 0; k < m_count; k++) {
				seen = seen || m_entries[k].page == page;
			}
			if (seen) {
				continue;
			}
			uint32_t streak = 0;
			for (size_t k = 0; k < previous_count; k++) {
				if (previous[k].page == page && !previous[k].written) {
					streak =
					    previous[k].streak == UINT32_MAX ? UINT32_MAX : previous[k].streak + 1u;
				}
			}
			m_entries[m_count++] = {page, page + page_size, false, streak};
			m_low                = page < m_low ? page : m_low;
			m_high               = page + page_size > m_high ? page + page_size : m_high;
		}
	}
	void Clear() noexcept { m_count = 0; }
	// A GPU write registration of [address, address + size).
	void NoteWrite(uint64_t address, uint64_t size) {
		if (m_count == 0 || size == 0) {
			return;
		}
		const uint64_t end = address + size < address ? UINT64_MAX : address + size;
		if (end <= m_low || address >= m_high) {
			return;
		}
		for (size_t i = 0; i < m_count; i++) {
			auto& e = m_entries[i];
			if (address < e.end && e.page < end) {
				e.written = true;
			}
		}
	}
	// Watched over the whole interval and not written in it.
	[[nodiscard]] bool Quiet(uint64_t page) const { return QuietStreak(page) != 0; }
	// nps5 ryvx (KYTY_CERT_SETTLE_QUIET): the number of consecutive whole intervals, ending with
	// the current one, over which the page was watched and not written (0: written in the current
	// interval, or not watched).
	[[nodiscard]] uint32_t QuietStreak(uint64_t page) const {
		for (size_t i = 0; i < m_count; i++) {
			if (m_entries[i].page == page) {
				return m_entries[i].written                ? 0u
				       : m_entries[i].streak == UINT32_MAX ? UINT32_MAX
				                                           : m_entries[i].streak + 1u;
			}
		}
		return 0;
	}
	[[nodiscard]] size_t Count() const noexcept { return m_count; }
	[[nodiscard]] bool   Empty() const noexcept { return m_count == 0; }

private:
	struct Entry {
		uint64_t page    = 0;
		uint64_t end     = 0;
		bool     written = false;
		uint32_t streak  = 0; // whole quiet intervals before the current one
	};
	std::array<Entry, Capacity> m_entries {};
	size_t                      m_count = 0;
	uint64_t                    m_low   = UINT64_MAX;
	uint64_t                    m_high  = 0;
};

// What the eager pass did with a queued page.
enum class PublishResult : uint8_t { Issued, Retry, Drop };

// The pages queued for publication until the next submission's eager pass offers them (GPU thread).
// Bounded, no duplicates; a page the pass cannot issue yet (Retry) stays for at most MaxAttempts
// passes. (nps5 rylean3: a capacity parameter for the window settle's queue; PublishQueue is the
// refused pages' 64.)
template <size_t Cap>
class BasicPublishQueue {
public:
	static constexpr size_t   Capacity    = Cap;
	static constexpr uint32_t MaxAttempts = 8;
	using Result                          = PublishResult;

	// False when the page is queued already or the queue is full.
	bool Push(uint64_t page) {
		for (size_t i = 0; i < m_count; i++) {
			if (m_entries[i].page == page) {
				return false;
			}
		}
		if (m_count >= Capacity) {
			return false;
		}
		m_entries[m_count++] = {page, 0};
		return true;
	}
	// Offers every queued page to issue(page) -> Result once; returns the pages issued.
	template <typename Issue>
	uint32_t Offer(Issue&& issue) {
		uint32_t issued = 0;
		size_t   kept   = 0;
		for (size_t i = 0; i < m_count; i++) {
			auto       e = m_entries[i];
			const auto r = issue(e.page);
			if (r == Result::Issued) {
				issued++;
				continue;
			}
			if (r == Result::Retry && ++e.attempts < MaxAttempts) {
				m_entries[kept++] = e;
			} else {
				m_dropped++;
			}
		}
		m_count = kept;
		return issued;
	}
	[[nodiscard]] size_t   Count() const noexcept { return m_count; }
	[[nodiscard]] bool     Empty() const noexcept { return m_count == 0; }
	[[nodiscard]] uint64_t Dropped() const noexcept { return m_dropped; }

private:
	struct Entry {
		uint64_t page     = 0;
		uint32_t attempts = 0;
	};
	std::array<Entry, Capacity> m_entries {};
	size_t                      m_count   = 0;
	uint64_t                    m_dropped = 0;
};
using PublishQueue = BasicPublishQueue<64>;

// nps5 ryvx (KYTY_CERT_SETTLE_GUARD / KYTY_CERT_SETTLE_LOG): the write-back of one settle
// publication, byte-exact. `issue` = the backing bytes of the page when the publication was issued,
// `now` = the backing bytes at completion, `staged` = the GPU copy; all three index the page from
// its first byte. `ranges` are the publication's dirty ranges as (offset, size) within the page.
// Without the guard every range is written whole (the old behaviour). With it, a byte the backing
// changed while the copy was in flight (now != issue: a writer that does not fault wrote it after
// the decision) keeps that newer value; only runs of unchanged bytes are written. write(offset,
// size) writes staged bytes.
struct WriteBack {
	uint64_t ranged       = 0; // bytes in the publication's ranges
	uint64_t written      = 0; // bytes written back
	uint64_t changes      = 0; // written bytes whose value the write changed (staged != now)
	uint64_t moved        = 0; // bytes the backing changed in flight (now != issue)
	uint64_t kept_newer   = 0; // moved bytes the guard did not overwrite
	uint32_t first_change = UINT32_MAX; // offset of the first changed written byte
	uint32_t first_moved  = UINT32_MAX; // offset of the first moved byte
};
template <typename Ranges, typename Write>
WriteBack PublishRanges(const uint8_t* issue, const uint8_t* now, const uint8_t* staged,
                        const Ranges& ranges, bool guard, Write&& write) {
	WriteBack r;
	for (const auto& [offset, size]: ranges) {
		r.ranged += size;
		uint64_t run = 0; // start of the current run of bytes to write
		bool     in  = false;
		for (uint64_t i = offset; i < offset + size; i++) {
			const bool moved = now[i] != issue[i];
			if (moved) {
				r.moved++;
				if (r.first_moved == UINT32_MAX) {
					r.first_moved = static_cast<uint32_t>(i);
				}
			}
			const bool take = !guard || !moved;
			if (take) {
				r.written++;
				if (staged[i] != now[i]) {
					r.changes++;
					if (r.first_change == UINT32_MAX) {
						r.first_change = static_cast<uint32_t>(i);
					}
				}
				if (!in) {
					run = i;
					in  = true;
				}
			} else {
				r.kept_newer++;
				if (in) {
					write(run, i - run);
					in = false;
				}
			}
		}
		if (in) {
			write(run, offset + size - run);
		}
	}
	return r;
}

// ---- nps5 rylean3: the drain-window settle (KYTY_SETTLE_WINDOW_KB, default off) ----
// The settle above stands in for the drains a normal frame makes and a lean movie
// (KYTY_MOVIE_LEAN=2) drops: a guest fault or a command-processor read of any GPU-dirty byte
// downloads (publishes) the whole aligned window around it (512 KiB, BufferCache::ReadMemoryDrain),
// and that is how the never-rewritten constants under a whole-buffer writable binding get
// published. The settle publishes page by page: only a page some draw's certificate refused (the
// first refused read of each draw, at most 64 pages a sweep), quiet for an interval. A draw whose
// constants span several stuck pages is refused again for every one of them in turn, and pages
// beyond the 64 wait for later sweeps. With the window settle, a refused page that is stuck by its
// own facts (ExpandsWindow: GPU-owned, GPU-dirty, newest writer complete, nothing pending over it,
// no GPU-modified image) takes the other GPU-dirty pages of its aligned window, clamped to its
// cache buffer, into the sweep: the pages that window's drain would have published. They are
// decided by the same rules (Decide, publish mode) with their own quiet watch (WindowWatch) and
// their own quiet requirement (KYTY_SETTLE_WINDOW_QUIET, default 2: a page a pass rewrites every
// other frame is never quiet for two intervals, so it is never published). A window page stays
// watched for KYTY_SETTLE_WINDOW_AGE sweeps after its window was last taken in, at most
// KYTY_SETTLE_WINDOW_PAGES (default 256) window pages are looked at per sweep (watched ones first).
// Publication is the refused pages' eager readback (its own queue, offered after theirs), so it is
// exactly the copy the drain would have made, without its GPU wait. Off: no state, no work (the
// watch stays empty).
struct WindowConfig {
	uint64_t window_bytes = 0;   // 0: off
	uint32_t quiet        = 2;   // consecutive quiet sweeps a window page needs (1..64)
	uint32_t max_pages    = 256; // window pages looked at per sweep (1..1024)
	uint32_t max_age =
	    64; // sweeps a window page stays watched after its window was last taken in (1..100000)
	[[nodiscard]] bool On() const noexcept { return window_bytes != 0; }
};

constexpr uint32_t MaxWindowPages = 1024;

// `env(name)` returns the value or nullptr. KYTY_SETTLE_WINDOW_KB must be a power of two in 4..4096
// (else off).
template <typename Env>
[[nodiscard]] WindowConfig ParseWindowConfig(Env&& env) {
	WindowConfig cfg;
	const auto   number = [&](const char* name, uint64_t lo, uint64_t hi, uint64_t& out) {
		const char* v = env(name);
		if (v == nullptr || *v == '\0') {
			return false;
		}
		char*      end   = nullptr;
		const auto value = std::strtoull(v, &end, 10);
		if (end == nullptr || *end != '\0' || value < lo || value > hi) {
			return false;
		}
		out = value;
		return true;
	};
	uint64_t kib = 0;
	if (number("KYTY_SETTLE_WINDOW_KB", 4, 4096, kib) && (kib & (kib - 1)) == 0) {
		cfg.window_bytes = kib * 1024u;
	}
	uint64_t v = 0;
	if (number("KYTY_SETTLE_WINDOW_QUIET", 1, 64, v)) {
		cfg.quiet = static_cast<uint32_t>(v);
	}
	if (number("KYTY_SETTLE_WINDOW_PAGES", 1, MaxWindowPages, v)) {
		cfg.max_pages = static_cast<uint32_t>(v);
	}
	if (number("KYTY_SETTLE_WINDOW_AGE", 1, 100000, v)) {
		cfg.max_age = static_cast<uint32_t>(v);
	}
	return cfg;
}

struct Span {
	uint64_t                     begin = 0;
	uint64_t                     end   = 0;
	[[nodiscard]] constexpr bool Empty() const noexcept { return end <= begin; }
};

// The aligned window around `page`, clamped to [owner_begin, owner_end): the pages a drain at
// `page` would download from the page's cache buffer, whole pages inside the owner only. Empty when
// the page lies outside the owner.
[[nodiscard]] constexpr Span WindowSpan(uint64_t page, uint64_t window_bytes, uint64_t owner_begin,
                                        uint64_t owner_end, uint64_t page_size) noexcept {
	if (window_bytes == 0 || page_size == 0 || page < owner_begin || page >= owner_end) {
		return {};
	}
	const uint64_t w_begin = page & ~(window_bytes - 1);
	const uint64_t w_end   = w_begin + window_bytes < w_begin ? UINT64_MAX : w_begin + window_bytes;
	const uint64_t lo      = w_begin > owner_begin ? w_begin : owner_begin;
	const uint64_t hi      = w_end < owner_end ? w_end : owner_end;
	const uint64_t begin =
	    lo + (page_size - 1) < lo ? UINT64_MAX : (lo + page_size - 1) & ~(page_size - 1);
	const uint64_t end = hi & ~(page_size - 1);
	return end > begin ? Span {begin, end} : Span {};
}

// A refused page whose window the settle takes in: stuck as far as the page's own facts go (the
// quiet watch aside).
[[nodiscard]] constexpr bool ExpandsWindow(const Page& p) noexcept {
	return p.dirty_bytes && p.tracker_gpu && p.writer_done && !p.readback_pending &&
	       !p.publication_pending && !p.unbounded_pending && !p.image_over;
}

// The window pages' quiet watch: as StuckWatch (a page watched over a whole interval and not
// written in it is quiet, streaks carry across intervals), for up to MaxWindowPages pages, sorted,
// with the sweep age of each page.
class WindowWatch {
public:
	struct Kept {
		uint64_t page = 0;
		uint32_t age  = 0;
	};
	// The next interval watches these pages (aligned down to `page_size`, duplicates once with the
	// smallest age, at most MaxWindowPages). A page the ending interval watched and found unwritten
	// carries its streak on.
	void Reset(const Kept* kept, size_t count, uint64_t page_size) {
		std::vector<Entry> next;
		next.reserve(count < MaxWindowPages ? count : MaxWindowPages);
		for (size_t i = 0; i < count; i++) {
			next.push_back({kept[i].page & ~(page_size - 1), page_size, false, 0, kept[i].age});
		}
		std::sort(next.begin(), next.end(), [](const Entry& a, const Entry& b) {
			return a.page != b.page ? a.page < b.page : a.age < b.age;
		});
		next.erase(std::unique(next.begin(), next.end(),
		                       [](const Entry& a, const Entry& b) { return a.page == b.page; }),
		           next.end());
		if (next.size() > MaxWindowPages) {
			next.resize(MaxWindowPages);
		}
		for (auto& e: next) {
			const auto* prev = Find(e.page);
			if (prev != nullptr && !prev->written) {
				e.streak = prev->streak == UINT32_MAX ? UINT32_MAX : prev->streak + 1u;
			}
		}
		m_entries.swap(next);
	}
	void Clear() noexcept { m_entries.clear(); }
	// A GPU write registration of [address, address + size).
	void NoteWrite(uint64_t address, uint64_t size) {
		if (m_entries.empty() || size == 0) {
			return;
		}
		const uint64_t end = address + size < address ? UINT64_MAX : address + size;
		if (end <= m_entries.front().page ||
		    address >= m_entries.back().page + m_entries.back().size) {
			return;
		}
		// The first entry that ends after `address` (entries do not overlap: sorted pages of one
		// size).
		auto it = std::lower_bound(m_entries.begin(), m_entries.end(), address,
		                           [](const Entry& e, uint64_t a) { return e.page + e.size <= a; });
		for (; it != m_entries.end() && it->page < end; ++it) {
			it->written = true;
		}
	}
	// Consecutive whole intervals, ending with the current one, over which the page was watched and
	// not written (0: written in the current interval, or not watched).
	[[nodiscard]] uint32_t QuietStreak(uint64_t page) const {
		const auto* e = Find(page);
		if (e == nullptr || e->written) {
			return 0;
		}
		return e->streak == UINT32_MAX ? UINT32_MAX : e->streak + 1u;
	}
	[[nodiscard]] bool     Watched(uint64_t page) const { return Find(page) != nullptr; }
	[[nodiscard]] uint32_t Age(uint64_t page) const {
		const auto* e = Find(page);
		return e != nullptr ? e->age : 0u;
	}
	template <typename Fn>
	void ForEach(Fn&& fn) const {
		for (const auto& e: m_entries) {
			fn(e.page, e.age);
		}
	}
	[[nodiscard]] size_t Count() const noexcept { return m_entries.size(); }
	[[nodiscard]] bool   Empty() const noexcept { return m_entries.empty(); }

private:
	struct Entry {
		uint64_t page    = 0;
		uint64_t size    = 0;
		bool     written = false;
		uint32_t streak  = 0; // whole quiet intervals before the current one
		uint32_t age     = 0;
	};
	[[nodiscard]] const Entry* Find(uint64_t page) const {
		auto it = std::lower_bound(m_entries.begin(), m_entries.end(), page,
		                           [](const Entry& e, uint64_t p) { return e.page < p; });
		return it != m_entries.end() && it->page == page ? &*it : nullptr;
	}
	std::vector<Entry> m_entries; // sorted by page, unique
};

// The quiet streak of a refused page: its own watch's, or the window watch's when that watched it
// longer (both note every GPU write registration, so either streak is a whole-interval proof; with
// the window settle off the window watch is empty and this is StuckWatch::QuietStreak).
[[nodiscard]] inline uint32_t RefusedQuietStreak(const StuckWatch&  refused,
                                                 const WindowWatch& window, uint64_t page) {
	const auto a = refused.QuietStreak(page);
	const auto b = window.QuietStreak(page);
	return a > b ? a : b;
}

struct WindowSweepResult {
	uint64_t windows  = 0; // windows taken in this sweep
	uint64_t pages    = 0; // window pages looked at
	uint64_t queued   = 0; // published (queued for an eager readback)
	uint64_t dropped  = 0; // GPU-dirty marks dropped (CPU-owned pages)
	uint64_t kept     = 0; // watched on (dirty, not decided yet)
	uint64_t aged_out = 0; // watched pages whose window was not taken in again for max_age sweeps
	uint64_t capped   = 0; // pages of taken-in windows left out by max_pages
	uint64_t full     = 0; // publications the queue refused (kept watched)
};

// One sweep of the window settle (GPU thread; after the refused pages' own sweep, which owns those
// pages):
//   refused            this sweep's refused pages (never decided here)
//   stuck(page)        ExpandsWindow of a refused page's facts
//   owner(page, Span&) the cache buffer range holding the page (false: none)
//   dirty_pages(Span, fn(page))  every page of the span holding GPU-dirty bytes
//   facts(page, written_since_last) -> Page   the page's facts as SettleRefusedPages builds them
//   act(page, Action) -> bool    carries out Drop or Publish (false: not done, e.g. the queue is
//   full)
template <typename Stuck, typename Owner, typename DirtyPages, typename Facts, typename Act>
WindowSweepResult SweepWindows(const WindowConfig& cfg, WindowWatch& watch,
                               std::span<const uint64_t> refused, uint64_t page_size, Stuck&& stuck,
                               Owner&& owner, DirtyPages&& dirty_pages, Facts&& facts, Act&& act) {
	WindowSweepResult r;
	if (!cfg.On()) {
		watch.Clear();
		return r;
	}
	const size_t          limit = cfg.max_pages < MaxWindowPages ? cfg.max_pages : MaxWindowPages;
	std::vector<uint64_t> refused_pages;
	refused_pages.reserve(refused.size());
	for (const auto p: refused) {
		refused_pages.push_back(p & ~(page_size - 1));
	}
	std::sort(refused_pages.begin(), refused_pages.end());
	const auto is_refused = [&](uint64_t page) {
		return std::binary_search(refused_pages.begin(), refused_pages.end(), page);
	};
	// The watched pages first (closest to publication), one sweep older.
	std::vector<WindowWatch::Kept> candidates;
	watch.ForEach([&](uint64_t page, uint32_t age) {
		if (age + 1u > cfg.max_age) {
			r.aged_out++;
		} else if (!is_refused(page) && candidates.size() < limit) {
			candidates.push_back({page, age + 1u});
		}
	});
	// Then the windows of this sweep's stuck refused pages (each window once); a page already
	// watched restarts its age.
	std::vector<uint64_t> taken;
	std::vector<uint64_t> fresh;
	for (const auto page: refused_pages) {
		if (!stuck(page)) {
			continue;
		}
		Span buffer;
		if (!owner(page, buffer)) {
			continue;
		}
		const auto span = WindowSpan(page, cfg.window_bytes, buffer.begin, buffer.end, page_size);
		if (span.Empty() || std::find(taken.begin(), taken.end(), span.begin) != taken.end()) {
			continue;
		}
		taken.push_back(span.begin);
		r.windows++;
		dirty_pages(span, [&](uint64_t p) {
			p &= ~(page_size - 1);
			if (p >= span.begin && p < span.end && !is_refused(p)) {
				fresh.push_back(p);
			}
		});
	}
	std::sort(fresh.begin(), fresh.end());
	fresh.erase(std::unique(fresh.begin(), fresh.end()), fresh.end());
	const size_t watched = candidates.size(); // sorted by page (the watch is)
	for (const auto p: fresh) {
		auto it = std::lower_bound(
		    candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(watched), p,
		    [](const WindowWatch::Kept& k, uint64_t page) { return k.page < page; });
		if (it != candidates.begin() + static_cast<std::ptrdiff_t>(watched) && it->page == p) {
			it->age = 0;
		} else if (candidates.size() < limit) {
			candidates.push_back({p, 0});
		} else {
			r.capped++;
		}
	}
	std::vector<WindowWatch::Kept> kept;
	kept.reserve(candidates.size());
	const uint32_t quiet = cfg.quiet < 1 ? 1u : cfg.quiet;
	for (const auto& c: candidates) {
		r.pages++;
		const Page state  = facts(c.page, watch.QuietStreak(c.page) < quiet);
		const auto action = Decide(state, true);
		if (action == Action::Publish) {
			if (act(c.page, Action::Publish)) {
				r.queued++;
				continue;
			}
			r.full++;
		} else if (action == Action::Drop) {
			if (act(c.page, Action::Drop)) {
				r.dropped++;
				continue;
			}
		}
		if (state.dirty_bytes) {
			kept.push_back(c);
			r.kept++;
		}
	}
	watch.Reset(kept.data(), kept.size(), page_size);
	return r;
}

} // namespace Libs::Graphics::SettleBufferBytes

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_SETTLEBUFFERBYTES_H_
