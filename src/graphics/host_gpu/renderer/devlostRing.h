#pragma once

// nps5 ryrtfault KYTY_DEVLOST_RING=1 (diagnostic, default off; needs KYTY_FLIGHTREC on, read once): the last
// `Capacity` draws and dispatches (kind, VS or CS hash, PS hash, scheduler tick) are kept in a lock-free ring
// and printed when the device is lost, with a summary of the newest ticks. KosmicKrisp has no GPU
// breadcrumbs (no VK_AMD_buffer_marker / NV checkpoints) and kk-safe's flight summary holds only MSL lengths,
// so without this a Metal GPU address fault (kIOGPUCommandBufferCallbackErrorPageFault) names no shader.
// The work of ticks after the GPU's last completed tick (printed by MasterSemaphore with the error) was in
// flight. Pure logic here (tests/DevlostRingTests.cpp, synthetic values); the hooks are in flightRecDraw.cpp
// (FlightRecDraw::Begin, every draw and dispatch) and diagnosticCheckpoints.cpp (device loss).

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace Libs::Graphics::DevlostRing {

struct Entry {
	uint64_t seq  = 0; // 1-based order of Note calls
	uint64_t h0   = 0; // VS (draw) or CS (dispatch) hash
	uint64_t h1   = 0; // PS hash of a draw, 0 for a dispatch
	uint64_t tick = 0; // scheduler tick the work is recorded into
	char     kind = 0; // 'D' draw, 'X' dispatch
};

// Multi-producer ring (seqlock per slot: a reader skips a slot being rewritten). Note is wait-free.
template <size_t N>
class Ring {
	static_assert(N >= 2 && (N & (N - 1)) == 0, "power of two");

public:
	void Note(char kind, uint64_t h0, uint64_t h1, uint64_t tick) noexcept {
		const uint64_t seq  = m_head.fetch_add(1, std::memory_order_relaxed) + 1;
		Slot&          slot = m_slots[(seq - 1) & (N - 1)];
		slot.seq.store(0, std::memory_order_relaxed); // busy
		std::atomic_thread_fence(std::memory_order_release);
		slot.h0.store(h0, std::memory_order_relaxed);
		slot.h1.store(h1, std::memory_order_relaxed);
		slot.tick.store(tick, std::memory_order_relaxed);
		slot.kind.store(static_cast<uint8_t>(kind), std::memory_order_relaxed);
		slot.seq.store(seq, std::memory_order_release);
	}

	[[nodiscard]] uint64_t Count() const noexcept { return m_head.load(std::memory_order_acquire); }

	// Oldest first; only slots that hold their own sequence number at both ends of the copy.
	[[nodiscard]] std::vector<Entry> Snapshot() const {
		const uint64_t     head  = m_head.load(std::memory_order_acquire);
		const uint64_t     n     = std::min<uint64_t>(head, N);
		std::vector<Entry> out;
		out.reserve(static_cast<size_t>(n));
		for (uint64_t seq = head - n + 1; seq <= head; seq++) {
			const Slot& slot = m_slots[(seq - 1) & (N - 1)];
			if (slot.seq.load(std::memory_order_acquire) != seq) continue;
			Entry e;
			e.seq  = seq;
			e.h0   = slot.h0.load(std::memory_order_relaxed);
			e.h1   = slot.h1.load(std::memory_order_relaxed);
			e.tick = slot.tick.load(std::memory_order_relaxed);
			e.kind = static_cast<char>(slot.kind.load(std::memory_order_relaxed));
			std::atomic_thread_fence(std::memory_order_acquire);
			if (slot.seq.load(std::memory_order_relaxed) != seq) continue;
			out.push_back(e);
		}
		return out;
	}

private:
	struct Slot {
		std::atomic<uint64_t> seq {0}, h0 {0}, h1 {0}, tick {0};
		std::atomic<uint8_t>  kind {0};
	};
	std::atomic<uint64_t> m_head {0};
	std::array<Slot, N>   m_slots {};
};

struct Group {
	char     kind  = 0;
	uint64_t h0    = 0;
	uint64_t h1    = 0;
	uint32_t count = 0;
};
struct TickSummary {
	uint64_t           tick = 0;
	uint32_t           work = 0; // draws + dispatches of the tick in the ring
	std::vector<Group> groups;   // distinct (kind, h0, h1), in order of first appearance
};

// The newest `ticks` distinct ticks of `entries` (by tick value, newest first), each with its work grouped.
[[nodiscard]] inline std::vector<TickSummary> Summarize(const std::vector<Entry>& entries, size_t ticks) {
	std::vector<uint64_t> values;
	for (const auto& e: entries) {
		if (std::find(values.begin(), values.end(), e.tick) == values.end()) values.push_back(e.tick);
	}
	std::sort(values.begin(), values.end(), [](uint64_t a, uint64_t b) { return a > b; });
	if (values.size() > ticks) values.resize(ticks);
	std::vector<TickSummary> out;
	for (const auto tick: values) {
		TickSummary s;
		s.tick = tick;
		for (const auto& e: entries) {
			if (e.tick != tick) continue;
			s.work++;
			auto it = std::find_if(s.groups.begin(), s.groups.end(), [&](const Group& g) {
				return g.kind == e.kind && g.h0 == e.h0 && g.h1 == e.h1;
			});
			if (it == s.groups.end()) {
				s.groups.push_back(Group {e.kind, e.h0, e.h1, 1});
			} else {
				it->count++;
			}
		}
		out.push_back(std::move(s));
	}
	return out;
}

// The device-loss report: the newest `tail` entries one per line (newest last), then the summary of the
// newest `ticks` ticks. Lines without a trailing newline.
[[nodiscard]] inline std::vector<std::string> FormatReport(const std::vector<Entry>& entries, uint64_t noted,
                                                           size_t tail, size_t ticks) {
	std::vector<std::string> lines;
	char                     buf[192];
	std::snprintf(buf, sizeof(buf),
	              "[devlost-ring] %" PRIu64 " draws/dispatches noted, %zu in the ring; newest %zu (newest last):",
	              noted, entries.size(), std::min(tail, entries.size()));
	lines.emplace_back(buf);
	const size_t first = entries.size() > tail ? entries.size() - tail : 0;
	for (size_t i = first; i < entries.size(); i++) {
		const auto& e = entries[i];
		if (e.kind == 'X') {
			std::snprintf(buf, sizeof(buf), "[devlost-ring]  #%" PRIu64 " tick %" PRIu64 " dispatch cs %016" PRIx64,
			              e.seq, e.tick, e.h0);
		} else {
			std::snprintf(buf, sizeof(buf),
			              "[devlost-ring]  #%" PRIu64 " tick %" PRIu64 " draw vs %016" PRIx64 " ps %016" PRIx64, e.seq,
			              e.tick, e.h0, e.h1);
		}
		lines.emplace_back(buf);
	}
	for (const auto& s: Summarize(entries, ticks)) {
		std::snprintf(buf, sizeof(buf), "[devlost-ring] tick %" PRIu64 ": %u draws/dispatches, %zu distinct", s.tick,
		              s.work, s.groups.size());
		lines.emplace_back(buf);
		for (const auto& g: s.groups) {
			if (g.kind == 'X') {
				std::snprintf(buf, sizeof(buf), "[devlost-ring]   cs %016" PRIx64 " x%u", g.h0, g.count);
			} else {
				std::snprintf(buf, sizeof(buf), "[devlost-ring]   vs %016" PRIx64 " ps %016" PRIx64 " x%u", g.h0,
				              g.h1, g.count);
			}
			lines.emplace_back(buf);
		}
	}
	return lines;
}

} // namespace Libs::Graphics::DevlostRing
