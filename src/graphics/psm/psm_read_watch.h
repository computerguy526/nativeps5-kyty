#ifndef KYTY_GRAPHICS_PSM_PSM_READ_WATCH_H_
#define KYTY_GRAPHICS_PSM_PSM_READ_WATCH_H_

// psm: NPS5_PSM_READ_WATCH=1 (diagnosis, default off): was a CPU read of the command processor ahead of the GPU?
//
// The command processor reads guest memory with the CPU where the console's GPU would (the arguments of an indirect
// draw that takes the CPU path, a draw count, a predicate). It waits first for the GPU work that is known to write the
// bytes; work that writes through guest pointers is not known. With labels that block the command processor
// (completion) the GPU has caught up at every wait of the stream, so the read is right anyway; with labels that do not
// (NPS5_PSM_LABELS=auto/split) the read can come before the kernel that writes the bytes ran: the draw is recorded
// with last frame's arguments (a first vertex or first instance outside the buffers of this frame: a GPU address fault).
//
// The watch keeps what each small read saw and the tick that was open then. Once the GPU has completed that tick,
// all work recorded before the read is done: the bytes are compared again. Bytes that moved: the read was early (or
// the game's CPU wrote them since, which a completion run shows as well: compare the two). No Metal in here.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::Psm {

class ReadWatch {
public:
	static constexpr uint32_t MaxBytes   = 32;   // a record of an indirect draw is 16 or 20
	static constexpr size_t   MaxPending = 8192; // reads not yet checked (more: not watched, counted)

	struct Read {
		uint64_t                      address = 0;
		uint64_t                      tick    = 0; // the tick open at the read
		uint64_t                      frame   = 0;
		uint32_t                      size    = 0;
		std::array<uint8_t, MaxBytes> bytes {};
	};
	struct Early {
		Read                          read;
		std::array<uint8_t, MaxBytes> now {};
		uint64_t                      done = 0; // the completed tick at the check
	};
	struct Stats {
		uint64_t reads = 0, checked = 0, early = 0, unwatched = 0;
	};

	// The command processor read `size` bytes at `address`, `tick` open.
	void Note(uint64_t address, const void* bytes, uint64_t size, uint64_t tick, uint64_t frame) {
		if (size == 0 || size > MaxBytes || bytes == nullptr) {
			return;
		}
		m_stats.reads++;
		if (m_pending.size() >= MaxPending) {
			m_stats.unwatched++;
			return;
		}
		Read r;
		r.address = address;
		r.tick    = tick;
		r.frame   = frame;
		r.size    = static_cast<uint32_t>(size);
		std::memcpy(r.bytes.data(), bytes, size);
		m_pending.push_back(r);
	}

	[[nodiscard]] bool Due(uint64_t done) const noexcept { return !m_pending.empty() && m_pending.front().tick <= done; }

	// The GPU has completed `done`: every read made while a tick <= done was open is compared with memory
	// (read(address, bytes, size) fills the bytes there now, false: unreadable, not compared). The early ones are
	// appended to `out` (if given).
	template <class ReadFn>
	void Check(uint64_t done, ReadFn&& read, std::vector<Early>* out = nullptr) {
		while (!m_pending.empty() && m_pending.front().tick <= done) {
			const Read r = m_pending.front();
			m_pending.pop_front();
			std::array<uint8_t, MaxBytes> now {};
			if (!read(r.address, now.data(), r.size)) {
				continue;
			}
			m_stats.checked++;
			if (std::memcmp(now.data(), r.bytes.data(), r.size) == 0) {
				continue;
			}
			m_stats.early++;
			auto& site = m_sites[r.address];
			site.count++;
			site.last = {r, now, done};
			if (out != nullptr) {
				out->push_back(site.last);
			}
		}
	}

	struct Site {
		uint64_t count = 0;
		Early    last;
	};
	// The addresses whose reads were early, most often first (at most `most`).
	[[nodiscard]] std::vector<std::pair<uint64_t, Site>> Sites(size_t most) const {
		std::vector<std::pair<uint64_t, Site>> sites(m_sites.begin(), m_sites.end());
		std::sort(sites.begin(), sites.end(), [](const auto& a, const auto& b) {
			return a.second.count != b.second.count ? a.second.count > b.second.count : a.first < b.first;
		});
		if (sites.size() > most) {
			sites.resize(most);
		}
		return sites;
	}
	[[nodiscard]] const Stats& GetStats() const noexcept { return m_stats; }
	[[nodiscard]] size_t       Pending() const noexcept { return m_pending.size(); }

private:
	std::deque<Read>                   m_pending; // by tick (reads come in order)
	std::unordered_map<uint64_t, Site> m_sites;
	Stats                              m_stats;
};

// After the command processor read guest memory with the CPU (graphicsRun ReadGuestForCp). Any thread.
void AfterCpRead(uint64_t address, const void* bytes, uint64_t size);
// The watch's findings so far, to the log (the GPU error report calls it). Any thread.
void LogReadWatch(const char* when);

} // namespace Libs::Graphics::Psm

#endif
