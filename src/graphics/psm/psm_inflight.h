#ifndef KYTY_GRAPHICS_PSM_INFLIGHT_H_
#define KYTY_GRAPHICS_PSM_INFLIGHT_H_

// NPS5_PSM_INFLIGHT (a diagnosis and its fix candidate; default 0 = off), the in-flight write guard:
//   1 count: every guest range a recorded tick binds (Memory::Resolve) is noted with that tick and the CPU write watch is
//     armed over it. A guest CPU store into such a page while its newest reading tick has not completed is a hit; so is a
//     map, unmap or guest mprotect of the range, and a host write the runtime announces (file reads, our CP's own writes).
//     Hits are counted by kind and size class; the first NPS5_PSM_INFLIGHT_LOG (64) are logged with tick, page and the
//     time until their tick completed.
//   3 stall exact: as 2, but only for a store into the exact bytes of a small (<= 64 KiB) bound range.
//   2 stall: as 1, and the faulting guest thread waits (up to NPS5_PSM_INFLIGHT_STALL_MS, 200) until the tick that
//     reads the page completes, so a store never lands under GPU work recorded before it (zero-copy guest memory).
// NPS5_PSM_INFLIGHT_BIG_MB (default 0 = no limit): bound ranges larger than this are noted but not watched.
// Pure part (tables, ring, wait loop): tests/psm/psm_inflight_test.cpp.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <memory>

namespace Libs::Graphics::Psm::Inflight {

inline constexpr uint32_t PageBits   = 14; // 16 KiB host pages
inline constexpr uint32_t ChunkBits  = 22; // 4 MiB
inline constexpr uint32_t ChunkPages = 1u << (ChunkBits - PageBits);
inline constexpr uint64_t Limit      = uint64_t {1} << 40u;
inline constexpr uint64_t ChunkCount = Limit >> ChunkBits;
inline constexpr uint64_t SmallBytes = 64 * 1024; // size class 0: <= 64 KiB (descriptors, constants, per-draw data)

enum class Cls : uint8_t { Small = 0, Mid = 1, Big = 2 }; // Big: a range of a whole chunk or more, noted per chunk
enum class Kind : uint8_t { Store = 0, Map, Unmap, Protect, Host, Count };

[[nodiscard]] inline int ParseMode(const char* text) noexcept {
	if (text == nullptr || *text == 0) return 0;
	const long v = std::strtol(text, nullptr, 10);
	return v >= 1 && v <= 3 ? int(v) : 0;
}

[[nodiscard]] constexpr Cls ClassOf(uint64_t size) noexcept {
	return size <= SmallBytes ? Cls::Small : size < (uint64_t {1} << ChunkBits) ? Cls::Mid : Cls::Big;
}

// The newest tick that reads each page. Written by the recording thread (Note), read anywhere, also in a signal handler
// (Reader, Newest: atomics only, no allocation). Ticks are kept as 32 bits, as psm_memory's MarkPages does.
class Table {
public:
	static constexpr uint32_t ExactSlots = 8;
	struct Hit {
		uint64_t tick    = 0; // 0: none
		Cls      cls     = Cls::Small;
		uint64_t program = 0; // the shader whose binding noted it last (pages only)
	};

	// [lo, hi) is read by `tick`. A range of a whole chunk or more is kept per chunk (one store per 4 MiB).
	void Note(uint64_t lo, uint64_t hi, uint64_t tick, uint64_t program = 0) {
		if (lo >= hi || lo >= Limit) return;
		hi                 = std::min(hi, Limit);
		const auto  t      = static_cast<uint32_t>(tick);
		const Cls   cls    = ClassOf(hi - lo);
		const auto  c      = static_cast<uint8_t>(cls);
		for (uint64_t at = lo; at < hi;) {
			const uint64_t chunk = at >> ChunkBits;
			const uint64_t stop  = std::min(hi, (chunk + 1) << ChunkBits);
			Chunk&         ch    = Get(chunk);
			if (cls == Cls::Big) {
				Raise(ch.tick, t);
			} else {
				const auto first = uint32_t((at >> PageBits) & (ChunkPages - 1));
				const auto last  = uint32_t(((stop - 1) >> PageBits) & (ChunkPages - 1));
				for (uint32_t p = first; p <= last; p++) {
					if (cls == Cls::Small) {
						const uint64_t page_lo = (at & ~((uint64_t {1} << ChunkBits) - 1)) + (uint64_t {p} << PageBits);
						const uint64_t b0      = std::max(lo, page_lo) - page_lo;
						const uint64_t b1      = std::min(hi, page_lo + (uint64_t {1} << PageBits)) - page_lo - 1;
						const uint8_t  slot    = ch.exact_next[p].fetch_add(1, std::memory_order_relaxed) % ExactSlots;
						ch.exact[p][slot].store(uint64_t {t} << 32u | b0 << 16u | (b1 - b0), std::memory_order_release);
					}
					if (Raise(ch.page[p], t)) {
						ch.cls[p].store(c, std::memory_order_relaxed);
						ch.program[p].store(program, std::memory_order_relaxed);
					} else if (ch.page[p].load(std::memory_order_relaxed) == t && c < ch.cls[p].load(std::memory_order_relaxed)) {
						ch.cls[p].store(c, std::memory_order_relaxed);
						ch.program[p].store(program, std::memory_order_relaxed);
					}
				}
			}
			at = stop;
		}
	}

	// The newest reader of the page holding `address` (a page entry wins a tie against its chunk's: it is more precise).
	[[nodiscard]] Hit Reader(uint64_t address) const noexcept {
		Hit h;
		if (address >= Limit) return h;
		const Chunk* ch = Find(address >> ChunkBits);
		if (ch == nullptr) return h;
		const auto p  = uint32_t((address >> PageBits) & (ChunkPages - 1));
		const auto pt = ch->page[p].load(std::memory_order_acquire);
		const auto ct = ch->tick.load(std::memory_order_acquire);
		if (pt != 0 && pt >= ct) {
			h.tick    = pt;
			h.cls     = Cls(ch->cls[p].load(std::memory_order_relaxed));
			h.program = ch->program[p].load(std::memory_order_relaxed);
		} else if (ct != 0) {
			h.tick = ct;
			h.cls  = Cls::Big;
		}
		return h;
	}

	// The newest tick above `done` among the small ranges that hold the byte at `address` exactly (0: none). A byte of a
	// page whose small ranges are all elsewhere is no conflict, only a neighbour (rings of per-draw constants share pages).
	[[nodiscard]] uint64_t Exact(uint64_t address, uint64_t done) const noexcept {
		if (address >= Limit) return 0;
		const Chunk* ch = Find(address >> ChunkBits);
		if (ch == nullptr) return 0;
		const auto     p   = uint32_t((address >> PageBits) & (ChunkPages - 1));
		const uint64_t off = address & ((uint64_t {1} << PageBits) - 1);
		uint64_t       best = 0;
		for (uint32_t i = 0; i < ExactSlots; i++) {
			const uint64_t e  = ch->exact[p][i].load(std::memory_order_acquire);
			const uint64_t t  = e >> 32u;
			const uint64_t b0 = (e >> 16u) & 0xffffu;
			const uint64_t n  = e & 0xffffu;
			if (t > static_cast<uint32_t>(done) && t > best && off >= b0 && off <= b0 + n) best = t;
		}
		return best;
	}

	// The newest reader of any page of [lo, hi) (maps, unmaps, host writes).
	[[nodiscard]] Hit Newest(uint64_t lo, uint64_t hi) const noexcept {
		Hit best;
		if (lo >= hi || lo >= Limit) return best;
		hi = std::min(hi, Limit);
		for (uint64_t chunk = lo >> ChunkBits; chunk <= (hi - 1) >> ChunkBits; chunk++) {
			const Chunk* ch = Find(chunk);
			if (ch == nullptr) continue;
			const auto ct = ch->tick.load(std::memory_order_acquire);
			if (ct > best.tick) best = {ct, Cls::Big, 0};
			const uint64_t from  = std::max(lo, chunk << ChunkBits);
			const uint64_t to    = std::min(hi, (chunk + 1) << ChunkBits);
			const auto     first = uint32_t((from >> PageBits) & (ChunkPages - 1));
			const auto     last  = uint32_t(((to - 1) >> PageBits) & (ChunkPages - 1));
			for (uint32_t p = first; p <= last; p++) {
				const auto pt = ch->page[p].load(std::memory_order_acquire);
				if (pt > best.tick || (pt != 0 && pt == best.tick && best.cls == Cls::Big)) {
					best = {pt, Cls(ch->cls[p].load(std::memory_order_relaxed)), ch->program[p].load(std::memory_order_relaxed)};
				}
			}
		}
		return best;
	}

	[[nodiscard]] uint64_t Chunks() const noexcept { return made_.load(std::memory_order_relaxed); }

	~Table() {
		for (auto& slot: chunks_->s) delete slot.load(std::memory_order_relaxed);
	}

private:
	struct Chunk {
		std::atomic<uint32_t> tick {0}; // Big ranges over the whole chunk
		std::atomic<uint32_t> page[ChunkPages] {};
		std::atomic<uint8_t>  cls[ChunkPages] {};
		std::atomic<uint64_t> program[ChunkPages] {};
		// The last ExactSlots small ranges of each page, exactly: tick << 32 | first byte << 16 | (last byte - first) in the page.
		std::atomic<uint64_t> exact[ChunkPages][ExactSlots] {};
		std::atomic<uint8_t>  exact_next[ChunkPages] {};
	};
	struct Slots {
		std::atomic<Chunk*> s[ChunkCount] {};
	};

	static bool Raise(std::atomic<uint32_t>& at, uint32_t t) noexcept {
		uint32_t old = at.load(std::memory_order_relaxed);
		while (old < t) {
			if (at.compare_exchange_weak(old, t, std::memory_order_release, std::memory_order_relaxed)) return true;
		}
		return false;
	}
	Chunk& Get(uint64_t chunk) {
		auto& slot = chunks_->s[chunk];
		Chunk* ch  = slot.load(std::memory_order_acquire);
		if (ch == nullptr) {
			auto* made = new Chunk();
			if (slot.compare_exchange_strong(ch, made, std::memory_order_acq_rel)) {
				made_.fetch_add(1, std::memory_order_relaxed);
				return *made;
			}
			delete made;
		}
		return *ch;
	}
	[[nodiscard]] const Chunk* Find(uint64_t chunk) const noexcept {
		return chunks_->s[chunk].load(std::memory_order_acquire);
	}

	std::unique_ptr<Slots> chunks_ = std::make_unique<Slots>();
	std::atomic<uint64_t>  made_ {0};
};

// Per tick, a range is noted (and its watch armed) once: a small direct-mapped memo of (lo, hi, tick). Recording thread.
class Memo {
public:
	// True: already noted in this tick.
	bool Seen(uint64_t lo, uint64_t hi, uint64_t tick) noexcept {
		auto& e = e_[(lo * 0x9E3779B97F4A7C15ull ^ hi) >> 54u];
		if (e.lo == lo && e.hi == hi && e.tick == tick) return true;
		e = {lo, hi, tick};
		return false;
	}

private:
	struct E {
		uint64_t lo = 0, hi = 0, tick = 0;
	};
	E e_[1024];
};

// The first hits, for logging outside the signal handler. Push: async-signal-safe (atomics, fixed storage).
struct Record {
	uint64_t address = 0, size = 0, tick = 0, done = 0, open = 0, ns = 0, program = 0;
	Kind     kind    = Kind::Store;
	Cls      cls     = Cls::Small;
	bool     stalled = false;
	bool     exact   = false; // the store hit the bytes of a small bound range, not only its page
};
class Ring {
public:
	static constexpr uint32_t Capacity = 256;
	bool Push(const Record& r) noexcept {
		const uint32_t i = next_.fetch_add(1, std::memory_order_relaxed);
		if (i >= Capacity) return false;
		slot_[i] = r;
		ready_[i].store(true, std::memory_order_release);
		return true;
	}
	// Calls fn(record) for each pushed record not taken yet, in order, as long as take(record) says it is ready to go
	// (its tick completed); stops at the first that is not. Returns how many were taken.
	template <typename Take, typename Fn>
	uint32_t Drain(Take&& take, Fn&& fn) {
		uint32_t n = 0;
		while (taken_ < Capacity && ready_[taken_].load(std::memory_order_acquire) && take(slot_[taken_])) {
			fn(slot_[taken_]);
			taken_++;
			n++;
		}
		return n;
	}
	[[nodiscard]] uint32_t Pushed() const noexcept { return std::min(next_.load(std::memory_order_relaxed), Capacity); }

private:
	Record                slot_[Capacity];
	std::atomic<bool>     ready_[Capacity] {};
	std::atomic<uint32_t> next_ {0};
	uint32_t              taken_ = 0; // the draining thread only
};

// Stall: wait until done() reaches `tick` or `timeout_ns` passed. Returns whether the tick completed.
template <typename Done, typename Now, typename Pause>
bool WaitFor(uint64_t tick, Done&& done, Now&& now, Pause&& pause, uint64_t timeout_ns) {
	if (done() >= tick) return true;
	const uint64_t start = now();
	for (uint32_t spin = 0;; spin++) {
		if (done() >= tick) return true;
		if (now() - start >= timeout_ns) return false;
		pause(spin);
	}
}

} // namespace Libs::Graphics::Psm::Inflight

#endif // KYTY_GRAPHICS_PSM_INFLIGHT_H_
