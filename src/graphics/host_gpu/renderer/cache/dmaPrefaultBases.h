#pragma once

// KYTY_DMA_PREFAULT_BASES_KB=<n> (default 0 = off; nps5 ryvx3): before a shader that reads guest
// memory through its page table (DMA) runs, every HEAP BASE it was given - a 64 KiB aligned guest
// pointer that is the start of a GPU mapping, found in its user data OR anywhere in its flattened
// SRT - gets the committed pages of [base, base + n KiB) resident (BufferCache::MakeResident: one
// buffer per page that has none, a page-table lookup for the others).
//
// A DMA read of a 16 KiB page no cached buffer covers reads zero and only records the fault; the
// buffer exists from the next submission on. KYTY_DMA_PREFAULT_EXTENT_KB covers a table behind a
// USER-DATA base and only the contiguous mappings after it; KYTY_BACK_ADDRESS_BASES covers 48 KiB
// after the SRT slots the recompiler recorded. A compute program that takes the base of a whole
// heap from a flattened-SRT dword pair the recompiler did not record (the address is base plus a
// dynamic offset) and indexes megabytes into it, where the heap's 64 KiB mappings are not
// contiguous, is covered by neither: the first frame that touches a new part of the heap (a level's
// first use of some data) reads zeros there, and whatever is drawn from them is wrong for that
// frame; a reload is clean because the pages have buffers by then.
//
// Cost bound: a base is walked again only when the mapping generation changed AND a new frame
// started since its last walk (mappings change many times per frame in some titles). A mapping made
// later inside a walked heap (a heap mapped and used in the same frame, a remapped page whose
// buffer the unmap dropped) is queued at map time (HeapSpans) and made resident before the next
// DMA-reading operation.
//
// The decisions are pure (CPU-tested: tests/DmaPrefaultBasesTests.cpp).

#include "graphics/host_gpu/renderer/cache/dmaPrefaultExtent.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <span>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::DmaPrefaultBases {

constexpr uint64_t BaseAlign = 0x10000;

// A heap-base candidate from two dwords: 64 KiB aligned, above 4 GiB, inside the 40-bit guest
// space.
[[nodiscard]] constexpr bool IsBaseCandidate(uint32_t low, uint32_t high) noexcept {
	return (low & (BaseAlign - 1u)) == 0 && high >= 1u && high <= 0xffu;
}

struct Base {
	uint64_t address = 0;
	bool     srt     = false; // found in the flattened SRT (else user data)
	uint32_t index = 0; // user-data register (with the program's base) / SRT dword of the low half
};

// The distinct candidates of one stage: user-data pairs first (even registers, as a 64-bit SGPR
// pair starts there), then every flattened-SRT dword pair; a candidate seen twice is kept once
// (first). Into `out` (cleared first; a caller's buffer is reused without a new allocation per
// stage).
inline void CandidatesInto(std::span<const uint32_t> user, uint32_t user_data_base,
                           std::span<const uint32_t> flat, std::vector<Base>& out) {
	out.clear();
	auto add = [&](uint64_t address, bool srt, uint32_t index) {
		for (const auto& b: out) {
			if (b.address == address) return;
		}
		out.push_back({address, srt, index});
	};
	for (size_t reg = user_data_base % 2u; reg + 1u < user.size(); reg += 2u) {
		if (IsBaseCandidate(user[reg], user[reg + 1u])) {
			add(uint64_t {user[reg]} | (uint64_t {user[reg + 1u]} << 32u), false,
			    static_cast<uint32_t>(user_data_base + reg));
		}
	}
	for (size_t i = 0; i + 1u < flat.size(); i++) {
		if (IsBaseCandidate(flat[i], flat[i + 1u])) {
			add(uint64_t {flat[i]} | (uint64_t {flat[i + 1u]} << 32u), true,
			    static_cast<uint32_t>(i));
		}
	}
}

[[nodiscard]] inline std::vector<Base> Candidates(std::span<const uint32_t> user,
                                                  uint32_t                  user_data_base,
                                                  std::span<const uint32_t> flat) {
	std::vector<Base> out;
	auto              add = [&](uint64_t address, bool srt, uint32_t index) {
		for (const auto& b: out) {
			if (b.address == address) return;
		}
		out.push_back({address, srt, index});
	};
	for (size_t reg = user_data_base % 2u; reg + 1u < user.size(); reg += 2u) {
		if (IsBaseCandidate(user[reg], user[reg + 1u])) {
			add(uint64_t {user[reg]} | (uint64_t {user[reg + 1u]} << 32u), false,
			    static_cast<uint32_t>(user_data_base + reg));
		}
	}
	for (size_t i = 0; i + 1u < flat.size(); i++) {
		if (IsBaseCandidate(flat[i], flat[i + 1u])) {
			add(uint64_t {flat[i]} | (uint64_t {flat[i + 1u]} << 32u), true,
			    static_cast<uint32_t>(i));
		}
	}
	return out;
}

// `query(addr, &start, &size)`: the GPU mapping holding addr. A heap base starts its mapping.
template <typename Query>
[[nodiscard]] bool IsHeapBase(uint64_t address, Query&& query) {
	uint64_t start = 0;
	uint64_t size  = 0;
	return address != 0 && query(address, &start, &size) && size != 0 && start == address;
}

// Per base: walk again only when the mapping generation changed and a new frame began since the
// last walk. Bounded: past max_entries the memo starts over (every base is walked once more).
class Memo {
public:
	explicit Memo(size_t max_entries = 4096): m_max(max_entries) {}

	[[nodiscard]] bool ShouldWalk(uint64_t base, uint64_t generation, uint64_t frame) {
		auto it = m_entries.find(base);
		if (it == m_entries.end()) {
			if (m_entries.size() >= m_max) {
				m_entries.clear();
			}
			m_entries.emplace(base, Entry {generation, frame});
			return true;
		}
		if (it->second.generation == generation || it->second.frame == frame) {
			return false;
		}
		it->second = Entry {generation, frame};
		return true;
	}

	[[nodiscard]] size_t Size() const noexcept { return m_entries.size(); }

private:
	struct Entry {
		uint64_t generation = 0;
		uint64_t frame      = 0;
	};
	std::unordered_map<uint64_t, Entry> m_entries;
	size_t                              m_max;
};

// KYTY_BDA_FAULT_NEIGHBOURS_KB=<n> (default 0 = off; FaultManager): a first-touch fault at a page
// makes the committed pages of the naturally aligned window of n KiB around it resident (n rounded
// down to a power of two, at least one 16 KiB page). Data a program reads through pointers it loads
// from guest memory (no base in its user data or SRT) is first touched a few pages at a time; the
// faults of one level load cluster in a few windows, so the pages next to them have buffers before
// a later first use. With KYTY_BDA_FAULT_WINDOW_SPANS=1 the window is registered like a walked heap
// (HeapSpans): a page mapped inside it later is cached before the next DMA operation. The window of
// a fault: [start, start + size).
struct Window {
	uint64_t start = 0;
	uint64_t size  = 0;
};

[[nodiscard]] constexpr Window NeighbourWindow(uint64_t address, uint64_t bytes,
                                               uint64_t page_size) noexcept {
	if (bytes == 0 || page_size == 0) {
		return {};
	}
	uint64_t size = page_size;
	while (size <= bytes / 2u) {
		size *= 2u;
	}
	if (size < page_size) {
		size = page_size;
	}
	constexpr uint64_t GuestLimit = uint64_t {1} << 40u;
	const uint64_t     start      = address & ~(size - 1u);
	if (start >= GuestLimit) {
		return {};
	}
	return {start, size < GuestLimit - start ? size : GuestLimit - start};
}

// Heaps that were walked: a GPU mapping made later inside one of them (a heap the title maps and
// uses in the same frame, or a page it remaps: an unmap drops the page's buffer) is queued by
// RenderContext::MapMemory and made resident before the next DMA-reading operation, i.e. before the
// dispatch the guest submitted after mapping and writing it. Bounded: at most max_spans heaps
// (later ones are not tracked) and max_pending queued ranges (the oldest are dropped; the memo walk
// still covers them a frame later).
class HeapSpans {
public:
	struct Range {
		uint64_t start = 0;
		uint64_t size  = 0;
	};

	explicit HeapSpans(size_t max_spans = 256, size_t max_pending = 4096)
	    : m_max_spans(max_spans), m_max_pending(max_pending) {}

	// A walked heap [base, base + size); an existing span of the same base keeps the larger size.
	void Register(uint64_t base, uint64_t size) {
		if (size == 0) return;
		for (auto& s: m_spans) {
			if (s.start == base) {
				s.size = s.size > size ? s.size : size;
				return;
			}
		}
		if (m_spans.size() < m_max_spans) m_spans.push_back({base, size});
	}

	[[nodiscard]] bool Inside(uint64_t vaddr, uint64_t size) const {
		if (size == 0) return false;
		for (const auto& s: m_spans) {
			if (vaddr < s.start + s.size && s.start < vaddr + size) return true;
		}
		return false;
	}

	// A new mapping: queued when it overlaps a walked heap. Returns whether it was queued.
	bool NoteMap(uint64_t vaddr, uint64_t size) {
		if (!Inside(vaddr, size)) return false;
		if (m_pending.size() >= m_max_pending) m_pending.erase(m_pending.begin());
		m_pending.push_back({vaddr, size});
		return true;
	}

	[[nodiscard]] bool HasPending() const noexcept { return !m_pending.empty(); }

	[[nodiscard]] std::vector<Range> TakePending() {
		std::vector<Range> out;
		out.swap(m_pending);
		return out;
	}

	[[nodiscard]] size_t Spans() const noexcept { return m_spans.size(); }

private:
	std::vector<Range> m_spans;
	std::vector<Range> m_pending;
	size_t             m_max_spans;
	size_t             m_max_pending;
};

// Process-wide: the walked heaps (GPU thread registers, the guest's map calls queue), the switch.
struct SharedHeaps {
	std::mutex        mutex;
	HeapSpans         spans;
	std::atomic<bool> pending {false};
};

[[nodiscard]] inline SharedHeaps& Heaps() {
	static SharedHeaps heaps;
	return heaps;
}

// KYTY_DMA_PREFAULT_BASES_KB in bytes (0 = off).
[[nodiscard]] inline uint64_t SpanBytes() {
	static const uint64_t bytes =
	    DmaPrefaultExtent::ParseBytes(std::getenv("KYTY_DMA_PREFAULT_BASES_KB"));
	return bytes;
}

// KYTY_BDA_FAULT_NEIGHBOURS_KB in bytes (0 = off).
[[nodiscard]] inline uint64_t NeighbourBytes() {
	static const uint64_t bytes =
	    DmaPrefaultExtent::ParseBytes(std::getenv("KYTY_BDA_FAULT_NEIGHBOURS_KB"));
	return bytes;
}

// KYTY_BDA_FAULT_WINDOW_SPANS=1 (default off; ryvx3 94fd06949, opt-in since rycheap): fault windows
// are registered like walked heaps, so a page mapped inside one later is backed at map time before
// the next DMA operation. Modelled on a real event log (an 8 MiB window covers a page mapped +5.4
// MiB after the walk), never run in game; off it keeps the proven rule (windows backed at the fault
// only) and keeps the map queue off windows in memory the title remaps all run long (every remap
// there would make buffers).
[[nodiscard]] inline bool WindowSpansEnabled() {
	static const bool on = [] {
		const char* v = std::getenv("KYTY_BDA_FAULT_WINDOW_SPANS");
		return v != nullptr && v[0] == '1' && v[1] == '\0';
	}();
	return on;
}

// Whether new GPU mappings are checked against the registered spans (NoteGpuMap): heap walks
// register spans; fault windows only with KYTY_BDA_FAULT_WINDOW_SPANS.
[[nodiscard]] constexpr bool MapQueueOn(uint64_t span_bytes, uint64_t neighbour_bytes,
                                        bool window_spans) noexcept {
	return span_bytes != 0 || (neighbour_bytes != 0 && window_spans);
}

// A walked heap or fault window: later mappings inside it are queued (NoteGpuMap).
inline void RegisterSpan(uint64_t base, uint64_t size) {
	auto&            h = Heaps();
	std::scoped_lock lock(h.mutex);
	h.spans.Register(base, size);
}

// RenderContext::MapMemory: queue a new GPU mapping inside a walked heap (or registered fault
// window).
inline void NoteGpuMap(uint64_t vaddr, uint64_t size) {
	if (!MapQueueOn(SpanBytes(), NeighbourBytes(), WindowSpansEnabled())) return;
	auto&            h = Heaps();
	std::scoped_lock lock(h.mutex);
	if (h.spans.NoteMap(vaddr, size)) h.pending.store(true, std::memory_order_release);
}

// The guest frame number the memo uses (RenderContext::RunGarbageCollector stores it).
[[nodiscard]] inline std::atomic<uint64_t>& Frame() {
	static std::atomic<uint64_t> frame {0};
	return frame;
}

// ---------------------------------------------------------------------------------------------------------------------
// KYTY_DMA_PREFAULT_LEAN=1 (default off; nps5 rycheap 12-09): the cheap form of the two rules
// above, for the same first-touch class (a compute program indexing a sparse heap deep through an
// SRT base; second-level data next to earlier faults). Measured on level 1 of the title the rules
// were made for (24-frame dump bursts in every arm): the rig 26.6 ms/f, + the two rules (heap bases
// 16 MiB, fault windows 4 MiB) 37.4 ms/f; with them protection calls 555 -> 3200-5600 per frame,
// guest write faults 100 -> 280-430 per frame, commit +5 ms/f, dispatch BDA +1.3 ms/f. Where it
// went:
//  - every DMA-reading DRAW stage scanned its whole flattened SRT and looked up every candidate's
//  mapping, for every
//    draw (commit time), and the pixel stages carried most of the walked heaps that the CPU
//    rewrites every frame (pairs into the CPU-written GPU heap): each such page then costs a write
//    fault, an upload and a protection change per frame. The reader class the rule exists for is
//    compute: with the switch the heap rule runs for compute stages only (StageTakesHeapRule);
//  - every walked base was walked again in every frame (the title changes mappings many times per
//  frame, so the
//    generation always moved): 16 MiB of page-table lookups and LRU touches per base per frame.
//    With the switch a base is walked once (Once); mappings made later inside a walked heap are
//    queued at map time (HeapSpans) and made resident before the next DMA operation exactly as
//    before, which is what the re-walk was for;
//  - an address already walked skips the mapping lookup; one that was not a heap base is remembered
//  for the mapping
//    generation it was checked in (NotHeap);
//  - every fault walked its window, also the faults of pages that lost their buffer to an unmap
//  (memory the title
//    remaps all run long: each refault backed up to the whole window of remapped memory again).
//    With the switch only a page's first fault walks its window (Once over faulting pages); a
//    refault only makes its own page (the fault path does that anyway).
[[nodiscard]] constexpr bool ParseSwitch(const char* value) {
	return value != nullptr && value[0] == '1' && value[1] == '\0';
}

[[nodiscard]] inline bool LeanEnabled() {
	static const bool on = ParseSwitch(std::getenv("KYTY_DMA_PREFAULT_LEAN"));
	return on;
}

constexpr uint32_t ComputeStage = 4; // Libs::Graphics::ShaderType::Compute

// Whether a stage of this kind takes the heap-base rule.
[[nodiscard]] constexpr bool StageTakesHeapRule(bool lean, uint32_t stage) noexcept {
	return !lean || stage == ComputeStage;
}

// Keys seen once (walked heap bases, walked fault windows). Bounded: past max_entries it starts
// over (every key is walked once more; cheap, and a heap may have changed by then).
class Once {
public:
	explicit Once(size_t max_entries = 4096): m_max(max_entries) {}

	// True the first time a key is seen.
	[[nodiscard]] bool First(uint64_t key) {
		if (m_keys.find(key) != m_keys.end()) {
			return false;
		}
		if (m_keys.size() >= m_max) {
			m_keys.clear();
		}
		m_keys.emplace(key, 0u);
		return true;
	}
	[[nodiscard]] bool   Contains(uint64_t key) const { return m_keys.find(key) != m_keys.end(); }
	[[nodiscard]] size_t Size() const noexcept { return m_keys.size(); }

private:
	std::unordered_map<uint64_t, uint8_t> m_keys;
	size_t                                m_max;
};

// Candidates found not to be heap bases, valid while the mapping generation they were checked in
// holds (a new mapping could start at the address). Bounded: past max_entries it starts over.
class NotHeap {
public:
	explicit NotHeap(size_t max_entries = 4096): m_max(max_entries) {}

	[[nodiscard]] bool Known(uint64_t address, uint64_t generation) const {
		const auto it = m_entries.find(address);
		return it != m_entries.end() && it->second == generation;
	}
	void Note(uint64_t address, uint64_t generation) {
		if (m_entries.size() >= m_max && m_entries.find(address) == m_entries.end()) {
			m_entries.clear();
		}
		m_entries[address] = generation;
	}
	[[nodiscard]] size_t Size() const noexcept { return m_entries.size(); }

private:
	std::unordered_map<uint64_t, uint64_t> m_entries;
	size_t                                 m_max;
};

// ---------------------------------------------------------------------------------------------------------------------
// Speculative pages: the pages the rules made resident (no read asked for them), with the guest CPU
// writes they take.
//
// KYTY_DMA_PREFAULT_STATS=1 (diagnostic, default off): one census line per 10 s (rule work, pages
// made, ms/f) and the origins whose pages take the most guest writes ("DmaPrefaultLean ..." on
// stderr). KYTY_DMA_PREFAULT_RELEASE=<n> (2..255; default off, 3 with KYTY_DMA_PREFAULT_LEAN=1, see
// EffectiveReleaseFrames; 0 = off): a speculative page that takes
// guest CPU write faults in n distinct frames is released at the next collector pass (its one-page
// buffer retired as an idle buffer would be) and remembered as dynamic: no rule backs it again (a
// read still faults it in, as without the rules). CPU-rewritten data that no DMA reader reads
// otherwise costs a write fault, an upload and a protection change every frame. A page that the GPU
// does read through its page table while the CPU rewrites it reads zero once after the release (as
// its first read would without the rules); hence off by default without LEAN. Hot pages (3
// write-fault frames in a row by default) stop faulting, so n above 3 never releases them.
enum class Kind : uint8_t { Heap, Map, Window };

struct Origin {
	uint64_t base     = 0; // heap base / mapping start / window start
	uint64_t hash     = 0; // the stage that gave the base (heap)
	Kind     kind     = Kind::Heap;
	uint32_t stage    = 0;
	uint32_t index    = 0;
	bool     srt      = false;
	uint64_t pages    = 0; // pages made
	uint64_t written  = 0; // of them, pages with at least one guest write
	uint64_t writes   = 0; // guest write faults on its pages
	uint64_t released = 0;
};

class SpecPages {
public:
	static constexpr uint32_t NoOrigin = UINT32_MAX;

	SpecPages(uint64_t page_size, uint32_t release_frames, size_t max_pages = size_t {1} << 18u,
	          size_t max_origins = 4096)
	    : m_page(page_size), m_release_frames(release_frames), m_max_pages(max_pages),
	      m_max_origins(max_origins) {}

	// A new origin (index); past max_origins the last one is reused for every further origin
	// ("other").
	uint32_t AddOrigin(const Origin& o) {
		if (m_origins.size() < m_max_origins) {
			m_origins.push_back(o);
		}
		return static_cast<uint32_t>(m_origins.size() - 1u);
	}

	// Whether a rule may back this page (false: released as dynamic).
	[[nodiscard]] bool MayBack(uint64_t page) const {
		const auto it = m_pages.find(page & ~(m_page - 1u));
		return it == m_pages.end() || !it->second.released;
	}

	// A rule made the page resident; `tag` names the buffer it made (BufferCache: slot index +
	// generation), so a release retires that buffer only, never one made later at the page (a read
	// that faulted it in after an unmap dropped the rule's buffer). A page made again starts over.
	void NoteMade(uint64_t page, uint32_t origin, uint64_t tag = 0) {
		page &= ~(m_page - 1u);
		if (origin >= m_origins.size()) return;
		auto it = m_pages.find(page);
		if (it == m_pages.end()) {
			if (m_pages.size() >= m_max_pages) {
				m_dropped++;
				return;
			}
			it = m_pages.emplace(page, Entry {}).first;
		} else if (it->second.released) {
			return;
		}
		it->second     = Entry {origin, 0, 0, false, false, false};
		it->second.tag = tag;
		m_origins[origin].pages++;
		m_made++;
	}

	// The buffer tag NoteMade recorded (0: none / unknown page).
	[[nodiscard]] uint64_t Tag(uint64_t page) const {
		const auto it = m_pages.find(page & ~(m_page - 1u));
		return it == m_pages.end() ? 0 : it->second.tag;
	}

	// A guest CPU write fault over [vaddr, vaddr + size) in `frame`: counted on the speculative
	// pages it touches; the pages that reach the release threshold are appended to `release` (once
	// each).
	void NoteWrite(uint64_t vaddr, uint64_t size, uint64_t frame, std::vector<uint64_t>& release) {
		if (size == 0 || m_pages.empty()) return;
		const uint64_t first = vaddr & ~(m_page - 1u);
		const uint64_t last  = (vaddr + size - 1u) & ~(m_page - 1u);
		for (uint64_t page = first; page <= last && page >= first; page += m_page) {
			auto it = m_pages.find(page);
			if (it == m_pages.end() || it->second.released) continue;
			auto& e = it->second;
			auto& o = m_origins[e.origin];
			o.writes++;
			m_writes++;
			if (!e.written) {
				e.written = true;
				o.written++;
			}
			if (e.frames == 0 || e.last_frame != frame) {
				e.frames++;
				e.last_frame = frame;
				if (e.frames == 2) m_two_frames++;
			}
			if (m_release_frames != 0 && e.frames >= m_release_frames && !e.queued) {
				e.queued = true;
				release.push_back(page);
			}
		}
	}

	// The release of a queued page was done (`done`) or refused (its buffer is not the rule's
	// one-page buffer any more: another tag, grown by a lookup, or the GPU wrote it): either way
	// the page is dynamic now (no rule backs it again).
	void NoteReleased(uint64_t page, bool done) {
		auto it = m_pages.find(page & ~(m_page - 1u));
		if (it == m_pages.end()) return;
		it->second.released = true;
		if (done) {
			m_origins[it->second.origin].released++;
			m_released++;
		} else {
			m_kept++;
		}
	}

	[[nodiscard]] size_t                     Pages() const noexcept { return m_pages.size(); }
	[[nodiscard]] uint64_t                   Made() const noexcept { return m_made; }
	[[nodiscard]] uint64_t                   Writes() const noexcept { return m_writes; }
	[[nodiscard]] uint64_t                   TwoFrames() const noexcept { return m_two_frames; }
	[[nodiscard]] uint64_t                   Released() const noexcept { return m_released; }
	[[nodiscard]] uint64_t                   Kept() const noexcept { return m_kept; }
	[[nodiscard]] uint64_t                   Dropped() const noexcept { return m_dropped; }
	[[nodiscard]] const std::vector<Origin>& Origins() const noexcept { return m_origins; }

	// The `n` origins with the most writes (ties: more pages first), indices.
	[[nodiscard]] std::vector<uint32_t> Top(size_t n) const {
		std::vector<uint32_t> idx(m_origins.size());
		for (uint32_t i = 0; i < idx.size(); i++)
			idx[i] = i;
		std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
			const auto& x = m_origins[a];
			const auto& y = m_origins[b];
			return x.writes != y.writes ? x.writes > y.writes : x.pages > y.pages;
		});
		if (idx.size() > n) idx.resize(n);
		return idx;
	}

private:
	struct Entry {
		uint32_t origin     = 0;
		uint32_t frames     = 0; // distinct frames with writes
		uint64_t last_frame = 0;
		bool     written    = false;
		bool     queued     = false;
		bool     released   = false;
		uint64_t tag        = 0; // the buffer the rule made
	};
	std::unordered_map<uint64_t, Entry> m_pages;
	std::vector<Origin>                 m_origins;
	uint64_t                            m_page;
	uint32_t                            m_release_frames;
	size_t                              m_max_pages;
	size_t                              m_max_origins;
	uint64_t                            m_made       = 0;
	uint64_t                            m_writes     = 0;
	uint64_t                            m_two_frames = 0;
	uint64_t                            m_released   = 0;
	uint64_t                            m_kept       = 0;
	uint64_t                            m_dropped    = 0;
};

// KYTY_DMA_PREFAULT_RELEASE value: 2..255 distinct frames, anything else off.
[[nodiscard]] constexpr uint32_t ParseReleaseFrames(const char* value) {
	if (value == nullptr || *value == '\0') return 0;
	uint32_t n = 0;
	for (const char* p = value; *p != '\0'; p++) {
		if (*p < '0' || *p > '9') return 0;
		n = n * 10u + static_cast<uint32_t>(*p - '0');
		if (n > 255u) return 0;
	}
	return n >= 2u ? n : 0u;
}

// With KYTY_DMA_PREFAULT_LEAN=1 the release is on by default (LeanReleaseFrames frames): the lean
// heap rule backs every heap a COMPUTE stage names, and a compute SRT may name the start of a heap
// that only the CPU uses (I/O request objects, locks). Such pages stay rule buffers that the
// incremental sync re-protects every frame, so every CPU write there faults every frame (b13lean
// playtest: 230 write faults and 2200 protection calls per frame against 100 and 555 without the
// rule) and a thread that spins on a lock word there takes a claimed fault at the same address
// after every re-protect, which the runtime's fault livelock guard (more than 20000 such faults,
// each within 50 ms of the last) ends as a crash after about 8 minutes. Releasing the pages that
// take guest writes in LeanReleaseFrames distinct frames ends both. An explicit value wins (`0`
// turns the release off again); without LEAN the default stays off.
constexpr uint32_t LeanReleaseFrames = 3;

[[nodiscard]] constexpr uint32_t EffectiveReleaseFrames(const char* value, bool lean) {
	if (value == nullptr || *value == '\0') return lean ? LeanReleaseFrames : 0u;
	return ParseReleaseFrames(value);
}

[[nodiscard]] inline uint32_t ReleaseFrames() {
	static const uint32_t n =
	    EffectiveReleaseFrames(std::getenv("KYTY_DMA_PREFAULT_RELEASE"), LeanEnabled());
	return n;
}

[[nodiscard]] inline bool StatsEnabled() {
	static const bool on = ParseSwitch(std::getenv("KYTY_DMA_PREFAULT_STATS"));
	return on;
}

// The speculative-page record runs only with the census or the release on, and a rule on.
[[nodiscard]] inline bool TrackingOn() {
	static const bool on =
	    (StatsEnabled() || ReleaseFrames() != 0) && (SpanBytes() != 0 || NeighbourBytes() != 0);
	return on;
}

// Rule work counters (census; GPU thread adds, the census line reads and resets).
struct Counters {
	std::atomic<uint64_t> stages {0};      // DMA stages that reached the heap rule
	std::atomic<uint64_t> heap_stages {0}; // ... of the kind that takes it
	std::atomic<uint64_t> candidates {0};
	std::atomic<uint64_t> known {0};    // skipped: walked already (lean)
	std::atomic<uint64_t> not_heap {0}; // skipped: not a heap base in this generation (lean)
	std::atomic<uint64_t> lookups {0};  // mapping lookups
	std::atomic<uint64_t> walks {0};
	std::atomic<uint64_t> walk_pages {0};
	std::atomic<uint64_t> map_pages {0};
	std::atomic<uint64_t> windows {0};
	std::atomic<uint64_t> window_skips {
	    0}; // lean: a page faulting again (its window walked at its first fault)
	std::atomic<uint64_t> window_pages {0};
	std::atomic<uint64_t> heap_ns {0};
	std::atomic<uint64_t> window_ns {0};
};

// Process-wide record (guest threads note writes, the GPU thread notes pages made and does the
// releases).
struct SharedSpec {
	std::mutex            mutex;
	SpecPages             pages;
	std::vector<uint64_t> release;
	std::atomic<bool>     release_pending {false};
	Counters              counters;

	SharedSpec(uint64_t page_size, uint32_t release_frames): pages(page_size, release_frames) {}
};

constexpr uint64_t SpecPageSize = 0x4000; // BufferCache::CACHING_PAGESIZE

[[nodiscard]] inline SharedSpec& Spec() {
	static SharedSpec spec(SpecPageSize, ReleaseFrames());
	return spec;
}

// BufferCache::InvalidateMemory (a guest write fault, and the fault-ahead runs it opens).
inline void NoteCpuWrite(uint64_t vaddr, uint64_t size) {
	auto&            s = Spec();
	std::scoped_lock lock(s.mutex);
	const auto       before = s.release.size();
	s.pages.NoteWrite(vaddr, size, Frame().load(std::memory_order_relaxed), s.release);
	if (s.release.size() != before) s.release_pending.store(true, std::memory_order_release);
}

[[nodiscard]] inline std::vector<uint64_t> TakeReleases() {
	auto&                 s = Spec();
	std::vector<uint64_t> out;
	if (!s.release_pending.load(std::memory_order_acquire)) return out;
	std::scoped_lock lock(s.mutex);
	out.swap(s.release);
	s.release_pending.store(false, std::memory_order_relaxed);
	return out;
}

} // namespace Libs::Graphics::DmaPrefaultBases
