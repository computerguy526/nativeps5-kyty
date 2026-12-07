#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_SETTLEBUFFERBYTES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_SETTLEBUFFERBYTES_H_

// KYTY_MOVIE_LEAN buffer settle (movieLean.h; the buffer analogue of cache/supersededImages.h).
//
// GPU-dirty buffer bytes (BufferCache::m_gpu_modified_ranges) make the clean-for-a-backing-read predicate refuse a
// range until something publishes them (a download: a guest CPU fault's drain over its 512 KiB window, a command
// processor read, a side or eager readback) or a CPU-side write supersedes them. A writable binding of a whole buffer
// (a compute shader binding a 1.6 MiB per-draw-constant buffer) marks every byte GPU-dirty, written or not, and the
// tracker pages GPU-owned. Pages the CPU writes afterwards fault, and the fault drains (publishes) the whole window
// around them; pages nobody touches stay GPU-dirty until such a neighbour drain reaches them. While a movie plays lean
// (KYTY_MOVIE_LEAN=2) the passes whose buffers the CPU writes next to the constants are dropped, so no neighbour fault
// drains the window: constants the CPU wrote once stay GPU-dirty for minutes and every draw reading them fails its
// prepared-slot certificate ("certunclean", serial path).
//
// The settle looks only at the 4 KiB pages of reads that failed a certificate since its last sweep (at most 64; the
// draw-prep commit notes them) and decides per page:
//  - Drop: the GPU-dirty bytes lie on a page the tracker says the CPU owns (CPU-dirty, never GPU-owned at the same
//    time: a CPU write since the last GPU write made it so). Those bytes are no source any more (the next GPU use
//    uploads the CPU's bytes over them), only the byte bookkeeping lags: the marks go, nothing is copied.
//  - Publish: the page is GPU-owned (protected: no CPU write can have happened), its newest writer has completed, the
//    previous sweep kept it too and no GPU write registered on it since (StuckWatch: stuck for a whole interval, not a
//    page the title is still writing), and no publication, side/eager readback, address writer or GPU-modified image
//    is pending over it. Its
//    dirty bytes are queued for an eager readback (BufferCache::TryIssueEagerReadback, appended at the end of the
//    recording at the next submission and published when it completes): the copy a neighbour drain would have made,
//    without the drain's GPU wait. Only with KYTY_MOVIE_LEAN_SETTLE_BUFFERS=2.
//  - Keep: everything else (no dirty bytes, anything pending, a writer still running or recent).
// The command processor's synchronous read path (KYTY_MOVIE_LEAN_SETTLE_READS) is not used.
//
// Header only (tests/MovieLeanTests.cpp drives it on a synthetic buffer-ownership model).

#include <array>
#include <cstddef>
#include <cstdint>

namespace Libs::Graphics::SettleBufferBytes {

// What the settle knows about one 4 KiB page of a refused read.
struct Page {
	bool dirty_bytes         = false; // GPU-dirty bytes on the page (m_gpu_modified_ranges)
	bool tracker_gpu         = false; // tracker: GPU-owned (protected against CPU access)
	bool tracker_cpu         = false; // tracker: CPU-dirty (hot pages included)
	bool readback_pending    = false; // a side or eager readback holds bytes of the page
	bool publication_pending = false; // a backing publication / early release over the page has not landed
	bool unbounded_pending   = false; // an address-writing shader may still be writing anything
	bool writer_done         = false; // the newest GPU writer of the page's dirty bytes has completed
	bool written_since_last  = false; // a GPU write of the page registered since the previous sweep
	bool image_over          = false; // a GPU-modified image covers bytes of the page
};

enum class Action : uint8_t {
	Keep,
	Drop,    // forget the GPU-dirty marks (the CPU owns the page)
	Publish, // queue an eager readback of the dirty bytes (publish = KYTY_MOVIE_LEAN_SETTLE_BUFFERS=2)
};

[[nodiscard]] constexpr Action Decide(const Page& p, bool publish) noexcept {
	if (!p.dirty_bytes || p.readback_pending || p.publication_pending || p.unbounded_pending || !p.writer_done) {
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

// Why Decide keeps a page (diagnostics: the KYTY_CERT_SETTLE 10 s line); None when it does not keep it.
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

// "No GPU write registered since the previous sweep", per page. Write ticks cannot answer it (BufferCache prunes the
// ticks of completed writers to one floor), so the sweep watches the pages it kept: every GPU write registration
// (BufferCache::NoteBufferContentWrite: writable bindings, written ranges, image bytes, BDA settles, GPU-timeline CP
// writes) over one of them marks it. A page the previous sweep did not watch counts as written (GPU thread only).
class StuckWatch {
public:
	static constexpr size_t Capacity = 64;
	// The next interval watches these pages (aligned down to `page_size`, duplicates once, at most Capacity). A page
	// the ending interval watched and found unwritten carries its quiet streak on (QuietStreak); any other page starts
	// a new streak.
	void Reset(const uint64_t* pages, size_t count, uint64_t page_size) {
		const auto                  previous_count = m_count;
		const std::array<Entry, Capacity> previous = m_entries;
		m_count = 0;
		m_low   = UINT64_MAX;
		m_high  = 0;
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
					streak = previous[k].streak == UINT32_MAX ? UINT32_MAX : previous[k].streak + 1u;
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
	// nps5 ryvx (KYTY_CERT_SETTLE_QUIET): the number of consecutive whole intervals, ending with the current one,
	// over which the page was watched and not written (0: written in the current interval, or not watched).
	[[nodiscard]] uint32_t QuietStreak(uint64_t page) const {
		for (size_t i = 0; i < m_count; i++) {
			if (m_entries[i].page == page) {
				return m_entries[i].written ? 0u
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

// The pages queued for publication until the next submission's eager pass offers them (GPU thread). Bounded, no
// duplicates; a page the pass cannot issue yet (Retry) stays for at most MaxAttempts passes.
class PublishQueue {
public:
	static constexpr size_t   Capacity    = 64;
	static constexpr uint32_t MaxAttempts = 8;
	enum class Result : uint8_t { Issued, Retry, Drop };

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

// nps5 ryvx (KYTY_CERT_SETTLE_GUARD / KYTY_CERT_SETTLE_LOG): the write-back of one settle publication, byte-exact.
// `issue` = the backing bytes of the page when the publication was issued, `now` = the backing bytes at completion,
// `staged` = the GPU copy; all three index the page from its first byte. `ranges` are the publication's dirty ranges as
// (offset, size) within the page. Without the guard every range is written whole (the old behaviour). With it, a byte
// the backing changed while the copy was in flight (now != issue: a writer that does not fault wrote it after the
// decision) keeps that newer value; only runs of unchanged bytes are written. write(offset, size) writes staged bytes.
struct WriteBack {
	uint64_t ranged     = 0; // bytes in the publication's ranges
	uint64_t written    = 0; // bytes written back
	uint64_t changes    = 0; // written bytes whose value the write changed (staged != now)
	uint64_t moved      = 0; // bytes the backing changed in flight (now != issue)
	uint64_t kept_newer = 0; // moved bytes the guard did not overwrite
	uint32_t first_change = UINT32_MAX; // offset of the first changed written byte
	uint32_t first_moved  = UINT32_MAX; // offset of the first moved byte
};
template <typename Ranges, typename Write>
WriteBack PublishRanges(const uint8_t* issue, const uint8_t* now, const uint8_t* staged, const Ranges& ranges, bool guard,
                        Write&& write) {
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

} // namespace Libs::Graphics::SettleBufferBytes

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_SETTLEBUFFERBYTES_H_
