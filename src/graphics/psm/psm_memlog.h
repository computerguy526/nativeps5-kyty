// psm: a diagnostic of guest-window lifetimes (NPS5_PSM_MEMLOG=1, default off) and the retire hold
// (NPS5_PSM_RETIRE_HOLD=<ticks>, default 0). CPU only, no Metal: psm_memory feeds it, tests/psm/psm_memlog_test.cpp
// drives it with synthetic ticks.
//
// What it answers: when a command buffer faults on the GPU (PageFault), were the windows its encoders resolved still
// alive? Every window gets a record (made, retired, unlisted from the page table, freed; the newest tick that resolved
// it). A window freed while a tick that resolved it had not completed is a lifetime hole: it is counted when it
// happens, and the dump at a GPU error lists the faulting tick's windows with their state and the last events.
#ifndef KYTY_GRAPHICS_PSM_PSM_MEMLOG_H_
#define KYTY_GRAPHICS_PSM_PSM_MEMLOG_H_

#include <array>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics::Psm::MemLog {

// The completed tick a release may act on: `hold` ticks behind the GPU's (0: the GPU's).
[[nodiscard]] constexpr uint64_t HeldDone(uint64_t done, uint64_t hold) noexcept {
	return done > hold ? done - hold : 0;
}

enum class Ev : uint8_t { Make, Retire, Unlist, Free, Leave, Chunk, Table, Unmap, Hole };
[[nodiscard]] inline const char* EvName(Ev e) {
	switch (e) {
		case Ev::Make: return "make";
		case Ev::Retire: return "retire";
		case Ev::Unlist: return "unlist";
		case Ev::Free: return "free";
		case Ev::Leave: return "leave";
		case Ev::Chunk: return "bda-chunk";
		case Ev::Table: return "bda-table";
		case Ev::Unmap: return "unmap";
		case Ev::Hole: return "HOLE";
	}
	return "?";
}

struct Event {
	uint64_t ns = 0, a = 0, b = 0, c = 0, tick = 0, done = 0;
	Ev       kind = Ev::Make;
};

enum class State : uint8_t { Live, Retired, Unlisted, Freed };
[[nodiscard]] inline const char* StateName(State s) {
	switch (s) {
		case State::Live: return "live";
		case State::Retired: return "retired";
		case State::Unlisted: return "unlisted";
		case State::Freed: return "FREED";
	}
	return "?";
}

struct WinInfo {
	uint64_t base = 0, end = 0, gpu = 0, buffer_gpu = 0, buffer_len = 0;
	uint64_t made = 0, retired = 0, freed = 0, last_use = 0; // ticks (0: not yet)
	State    state = State::Live;
};

// All functions lock; any thread.
class Log {
public:
	static constexpr size_t RingSize  = 4096;
	static constexpr size_t TickSlots = 64;
	static constexpr size_t MaxInfos  = size_t {1} << 16u;

	void Note(Ev kind, uint64_t a, uint64_t b, uint64_t c, uint64_t tick, uint64_t done, uint64_t ns) {
		std::lock_guard lock(m_mutex);
		m_ring[m_next++ % RingSize] = {ns, a, b, c, tick, done, kind};
	}
	void Made(uint64_t serial, const WinInfo& info) {
		std::lock_guard lock(m_mutex);
		if (m_infos.size() >= MaxInfos) Prune();
		m_infos[serial] = info;
	}
	// A resolve handed the window out for work recorded in `tick`.
	void Used(uint64_t serial, uint64_t tick) {
		std::lock_guard lock(m_mutex);
		auto            it = m_infos.find(serial);
		if (it != m_infos.end() && it->second.last_use < tick) it->second.last_use = tick;
		auto& slot = m_ticks[tick % TickSlots];
		if (slot.first != tick) {
			slot.first = tick;
			slot.second.clear();
		}
		if (slot.second.size() >= 256) return;
		for (auto s: slot.second) {
			if (s == serial) return;
		}
		slot.second.push_back(serial);
	}
	// The window's range changed (cut): what it covers from now on.
	void Moved(uint64_t serial, uint64_t base, uint64_t end, uint64_t gpu) {
		std::lock_guard lock(m_mutex);
		auto            it = m_infos.find(serial);
		if (it == m_infos.end()) return;
		it->second.base = base;
		it->second.end  = end;
		it->second.gpu  = gpu;
	}
	void SetState(uint64_t serial, State state, uint64_t tick) {
		std::lock_guard lock(m_mutex);
		auto            it = m_infos.find(serial);
		if (it == m_infos.end()) return;
		it->second.state = state;
		if (state == State::Retired) it->second.retired = tick;
	}
	// The window goes (its buffer may leave the residency set) with the GPU at `done`: true, and a Hole event, when a
	// tick that resolved it has not completed.
	bool Freed(uint64_t serial, uint64_t tick, uint64_t done, uint64_t ns) {
		std::lock_guard lock(m_mutex);
		auto            it = m_infos.find(serial);
		if (it == m_infos.end()) return false;
		it->second.state = State::Freed;
		it->second.freed = tick;
		const bool hole  = it->second.last_use > done;
		if (hole) {
			m_holes++;
			m_ring[m_next++ % RingSize] = {ns, it->second.base, it->second.end, it->second.last_use, tick, done, Ev::Hole};
		}
		return hole;
	}
	[[nodiscard]] uint64_t Holes() {
		std::lock_guard lock(m_mutex);
		return m_holes;
	}
	[[nodiscard]] std::vector<std::pair<uint64_t, WinInfo>> TickWindows(uint64_t tick) {
		std::lock_guard                           lock(m_mutex);
		std::vector<std::pair<uint64_t, WinInfo>> out;
		const auto&                               slot = m_ticks[tick % TickSlots];
		if (slot.first != tick) return out;
		for (auto s: slot.second) {
			auto it = m_infos.find(s);
			if (it != m_infos.end()) out.emplace_back(s, it->second);
		}
		return out;
	}
	[[nodiscard]] std::vector<Event> Last(size_t n) {
		std::lock_guard    lock(m_mutex);
		std::vector<Event> out;
		const size_t       have = m_next < RingSize ? m_next : RingSize;
		for (size_t i = (n < have ? have - n : 0); i < have; i++) {
			out.push_back(m_ring[(m_next - have + i) % RingSize]);
		}
		return out;
	}
	// Lines for a GPU error of `tick` (the GPU at `done`, recording at `current`).
	[[nodiscard]] std::vector<std::string> Dump(uint64_t tick, uint64_t done, uint64_t current, size_t events) {
		std::vector<std::string> lines;
		char                     buf[400];
		std::snprintf(buf, sizeof(buf), "memlog: GPU error in tick %llu (done %llu, recording %llu), holes so far %llu",
		              (unsigned long long)tick, (unsigned long long)done, (unsigned long long)current, (unsigned long long)Holes());
		lines.emplace_back(buf);
		for (uint64_t t = tick > 2 ? tick - 2 : 0; t <= tick; t++) {
			for (const auto& [serial, w]: TickWindows(t)) {
				const bool inside = w.gpu >= w.buffer_gpu && w.gpu - w.buffer_gpu + (w.end - w.base) <= w.buffer_len;
				std::snprintf(buf, sizeof(buf),
				              "memlog:  tick %llu window #%llu guest 0x%llx-0x%llx gpu 0x%llx (buffer 0x%llx+0x%llx%s) %s made %llu "
				              "retired %llu freed %llu last use %llu",
				              (unsigned long long)t, (unsigned long long)serial, (unsigned long long)w.base, (unsigned long long)w.end,
				              (unsigned long long)w.gpu, (unsigned long long)w.buffer_gpu, (unsigned long long)w.buffer_len,
				              inside ? "" : ", OUTSIDE", StateName(w.state), (unsigned long long)w.made, (unsigned long long)w.retired,
				              (unsigned long long)w.freed, (unsigned long long)w.last_use);
				lines.emplace_back(buf);
			}
		}
		for (const auto& e: Last(events)) {
			std::snprintf(buf, sizeof(buf), "memlog:  ev %-9s 0x%llx 0x%llx 0x%llx tick %llu done %llu t%.3f", EvName(e.kind),
			              (unsigned long long)e.a, (unsigned long long)e.b, (unsigned long long)e.c, (unsigned long long)e.tick,
			              (unsigned long long)e.done, double(e.ns) * 1e-9);
			lines.emplace_back(buf);
		}
		return lines;
	}

private:
	void Prune() { // m_mutex held: freed windows go first
		for (auto it = m_infos.begin(); it != m_infos.end();) {
			it = it->second.state == State::Freed ? m_infos.erase(it) : std::next(it);
		}
	}
	std::mutex                                                        m_mutex;
	std::array<Event, RingSize>                                       m_ring {};
	size_t                                                            m_next  = 0;
	uint64_t                                                          m_holes = 0;
	std::unordered_map<uint64_t, WinInfo>                             m_infos;
	std::array<std::pair<uint64_t, std::vector<uint64_t>>, TickSlots> m_ticks {};
};

} // namespace Libs::Graphics::Psm::MemLog

#endif
