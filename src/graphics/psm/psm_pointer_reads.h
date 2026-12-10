#ifndef KYTY_GRAPHICS_PSM_PSM_POINTER_READS_H_
#define KYTY_GRAPHICS_PSM_PSM_POINTER_READS_H_

// psm: CPU reads of guest memory (indirect records, draw counts, predicates) while the GPU may be
// storing through guest pointers. Such a store can go anywhere and nobody notes its range, so the
// read may come too early. Waiting for every one of them would stall each draw, so it is learned per
// 4 KiB page:
//  - the first reads of a page wait (at most a few, and few a frame) and compare the bytes before and
//    after: a page whose bytes moved is written by the GPU, and its reads wait from then on;
//  - any other read is taken at once, and looked at again when the stores that could have changed it
//    are done: bytes that moved mark the page (one stale read, then right);
//  - a marked page whose waits change nothing for a long time is let go again.

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::Psm {

// Before the command processor reads [address, +size) with the CPU (recording thread). May commit
// and wait. NPS5_PSM_PTR_LEARN=0: never waits for stores through pointers.
void BeforeCpRead(uint64_t address, uint64_t size);
// Stores through guest pointers are recorded or under way: any range may be written by the GPU.
[[nodiscard]] bool PointerStoresPending() noexcept;
// They are, and a CPU read of `address` would wait for them: better read by the GPU itself.
[[nodiscard]] bool PointerMayWrite(uint64_t address) noexcept;

class PointerReads {
public:
	static constexpr uint32_t Probation   = 4;    // waits of a page nothing is known about
	static constexpr uint32_t FrameWaits  = 4;    // such waits a frame, over all pages
	static constexpr uint32_t Forget      = 64;   // waits in a row that changed nothing
	static constexpr size_t   MaxPages    = 4096;
	static constexpr size_t   MaxEarly    = 256;

	struct Stats {
		uint64_t early = 0, waits = 0, changed = 0, missed = 0, forgotten = 0;
	};

	// A read of [address, +size) whose bytes are `value` (a digest) now, stores through pointers
	// pending up to `tick`. True: wait for the tick, then call Waited. False: read now.
	bool Ask(uint64_t address, uint32_t size, uint64_t value, uint64_t tick, uint64_t frame) {
		if (m_pages.size() >= MaxPages && !m_pages.contains(address >> PageBits)) {
			m_pages.clear();
		}
		auto& page = m_pages[address >> PageBits];
		if (frame != m_frame) {
			m_frame = frame;
			m_frame_waits = 0;
		}
		if (page.written) {
			m_stats.waits++;
			return true;
		}
		if (page.waits < Probation && m_frame_waits < FrameWaits) {
			page.waits++;
			m_frame_waits++;
			m_stats.waits++;
			return true;
		}
		m_stats.early++;
		if (m_early.size() < MaxEarly) {
			m_early.push_back({address, value, tick, size});
		}
		return false;
	}

	void Waited(uint64_t address, uint64_t before, uint64_t after) {
		auto& page = m_pages[address >> PageBits];
		if (before != after) {
			page.written = true;
			page.same    = 0;
			m_stats.changed++;
		} else if (page.written && ++page.same >= Forget) {
			page.written = false;
			page.waits   = Probation;
			m_stats.forgotten++;
		}
	}

	// Looks at the early reads whose tick is done. digest(address, size): the bytes now.
	template <typename Digest>
	void Check(uint64_t done, Digest&& digest) {
		for (size_t i = 0; i < m_early.size();) {
			const auto early = m_early[i];
			if (early.tick > done) {
				i++;
				continue;
			}
			m_early[i] = m_early.back();
			m_early.pop_back();
			if (digest(early.address, early.size) != early.value) {
				auto& page   = m_pages[early.address >> PageBits];
				page.written = true;
				page.same    = 0;
				m_stats.missed++;
			}
		}
	}

	// Whether Ask would say wait (the frame's budget aside).
	[[nodiscard]] bool WouldWait(uint64_t address) const {
		const auto it = m_pages.find(address >> PageBits);
		return it == m_pages.end() || it->second.written || it->second.waits < Probation;
	}
	[[nodiscard]] bool         HasEarly() const { return !m_early.empty(); }
	[[nodiscard]] const Stats& GetStats() const { return m_stats; }

private:
	static constexpr uint32_t PageBits = 12;
	struct Page {
		uint32_t waits   = 0;
		uint32_t same    = 0;
		bool     written = false;
	};
	struct Early {
		uint64_t address = 0, value = 0, tick = 0;
		uint32_t size = 0;
	};
	std::unordered_map<uint64_t, Page> m_pages;
	std::vector<Early>                 m_early;
	uint64_t                           m_frame       = 0;
	uint32_t                           m_frame_waits = 0;
	Stats                              m_stats;
};

} // namespace Libs::Graphics::Psm

#endif // KYTY_GRAPHICS_PSM_PSM_POINTER_READS_H_
