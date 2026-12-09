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
// later inside a walked heap (a heap mapped and used in the same frame, a remapped page whose buffer
// the unmap dropped) is queued at map time (HeapSpans) and made resident before the next DMA-reading
// operation.
//
// The decisions are pure (CPU-tested: tests/DmaPrefaultBasesTests.cpp).

#include "graphics/host_gpu/renderer/cache/dmaPrefaultExtent.h"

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

// A heap-base candidate from two dwords: 64 KiB aligned, above 4 GiB, inside the 40-bit guest space.
[[nodiscard]] constexpr bool IsBaseCandidate(uint32_t low, uint32_t high) noexcept {
	return (low & (BaseAlign - 1u)) == 0 && high >= 1u && high <= 0xffu;
}

struct Base {
	uint64_t address = 0;
	bool     srt     = false; // found in the flattened SRT (else user data)
	uint32_t index   = 0;     // user-data register (with the program's base) / SRT dword of the low half
};

// The distinct candidates of one stage: user-data pairs first (even registers, as a 64-bit SGPR pair
// starts there), then every flattened-SRT dword pair; a candidate seen twice is kept once (first).
[[nodiscard]] inline std::vector<Base> Candidates(std::span<const uint32_t> user, uint32_t user_data_base,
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
			add(uint64_t {flat[i]} | (uint64_t {flat[i + 1u]} << 32u), true, static_cast<uint32_t>(i));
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

// Per base: walk again only when the mapping generation changed and a new frame began since the last
// walk. Bounded: past max_entries the memo starts over (every base is walked once more).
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
// a later first use. The window of a fault: [start, start + size).
struct Window {
	uint64_t start = 0;
	uint64_t size  = 0;
};

[[nodiscard]] constexpr Window NeighbourWindow(uint64_t address, uint64_t bytes, uint64_t page_size) noexcept {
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

// Heaps that were walked: a GPU mapping made later inside one of them (a heap the title maps and uses
// in the same frame, or a page it remaps: an unmap drops the page's buffer) is queued by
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

	explicit HeapSpans(size_t max_spans = 256, size_t max_pending = 4096): m_max_spans(max_spans), m_max_pending(max_pending) {}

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
	static const uint64_t bytes = DmaPrefaultExtent::ParseBytes(std::getenv("KYTY_DMA_PREFAULT_BASES_KB"));
	return bytes;
}

// RenderContext::MapMemory: queue a new GPU mapping inside a walked heap.
inline void NoteGpuMap(uint64_t vaddr, uint64_t size) {
	if (SpanBytes() == 0) return;
	auto&            h = Heaps();
	std::scoped_lock lock(h.mutex);
	if (h.spans.NoteMap(vaddr, size)) h.pending.store(true, std::memory_order_release);
}

// The guest frame number the memo uses (RenderContext::RunGarbageCollector stores it).
[[nodiscard]] inline std::atomic<uint64_t>& Frame() {
	static std::atomic<uint64_t> frame {0};
	return frame;
}

} // namespace Libs::Graphics::DmaPrefaultBases
