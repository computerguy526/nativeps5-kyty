// SPDX-License-Identifier: GPL-2.0-only
// Owner: part sched. The controller around KYTY_CP_LEAD_MAX_MS (keel-cp-labels' leadbound.h is the bookkeeping core; this file carries the rules of Kyty BoundCpLead with injected renderer calls). KYTY_CP_LEAD_MAX_MS (live in the ASTRO, Playroom and PPSA21564 profiles, =16): after a submit of the CP, wait until no
// recording it submitted more than the bound ago is still incomplete on the GPU. Timing only; the wait is the one a readback drain makes on an
// earlier tick. Bounded (the bound + 50 ms), never fatal: a timeout or failure Abandons that tick and holds the bound off until it completes.
// The newest recording is never waited for (the GPU would be left without work). Same rules as Kyty's cpLeadBound.h + BoundCpLead
// (graphicsRun.cpp), as our own code; the renderer calls are injected (LeadOps), so this is pure and unit-tested. Recorder thread only.
#ifndef KEEL_CP_LEADCTL_H_
#define KEEL_CP_LEADCTL_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace Keel::Cp {

// "0", unset, junk, signs = off; 1..200 = the bound in ms (larger values and overflow clamp to 200). Trailing whitespace is accepted.
[[nodiscard]] inline int64_t LeadParseMs(const char* value) noexcept {
	if (value == nullptr || value[0] < '0' || value[0] > '9') return 0;
	char* end = nullptr;
	const auto parsed = std::strtoull(value, &end, 10);
	if (end == nullptr) return 0;
	while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') end++;
	if (*end != '\0') return 0;
	return static_cast<int64_t>(parsed > 200u ? 200u : parsed);
}
inline constexpr uint64_t kLeadWaitSlackNs = 50'000'000u;
[[nodiscard]] constexpr uint64_t LeadWaitTimeoutNs(int64_t limit_ms) noexcept {
	const auto ms = static_cast<uint64_t>(std::clamp<int64_t>(limit_ms, 0, 200));
	return ms * 1'000'000u + kLeadWaitSlackNs;
}

class LeadTracker {
public:
	static constexpr size_t kCapacity = 256;
	// `tick` was submitted at now_ns (ticks arrive increasing). A full ring forgets its oldest entry.
	void Submitted(uint64_t tick, uint64_t now_ns) noexcept {
		if (m_count == kCapacity) Pop();
		m_entries[(m_head + m_count) % kCapacity] = {tick, now_ns};
		m_count++;
	}
	void Completed(uint64_t gpu_tick) noexcept {
		while (m_count != 0 && m_entries[m_head].tick <= gpu_tick) Pop();
		if (m_hold_tick != 0 && gpu_tick >= m_hold_tick) m_hold_tick = 0;
	}
	void Abandon(uint64_t tick) noexcept {
		while (m_count != 0 && m_entries[m_head].tick <= tick) Pop();
		m_hold_tick = std::max<uint64_t>(tick, 1u);
	}
	[[nodiscard]] bool Held() const noexcept { return m_hold_tick != 0; }
	// The newest tick older than limit_ns, never the last submitted; 0 = none, and 0 while abandoned.
	[[nodiscard]] uint64_t WaitTick(uint64_t now_ns, uint64_t limit_ns) const noexcept {
		uint64_t tick = 0;
		if (m_hold_tick != 0) return 0;
		for (size_t i = 0; i + 1 < m_count; i++) {
			const auto& e = m_entries[(m_head + i) % kCapacity];
			if (now_ns < e.ns || now_ns - e.ns <= limit_ns) break;
			tick = e.tick;
		}
		return tick;
	}
	[[nodiscard]] size_t Size() const noexcept { return m_count; }
	void Clear() noexcept { m_head = 0; m_count = 0; m_hold_tick = 0; }
private:
	struct Entry { uint64_t tick = 0, ns = 0; };
	void Pop() noexcept { m_head = (m_head + 1) % kCapacity; m_count--; }
	std::array<Entry, kCapacity> m_entries {};
	size_t   m_head = 0, m_count = 0;
	uint64_t m_hold_tick = 0;
};

enum class LeadWait : uint8_t { Done, NotDispatched, Timeout, Failed };

// The renderer side, injected: current_tick = the tick the NEXT recording gets (the one just submitted is current_tick - 1).
struct LeadOps {
	void* ctx = nullptr;
	uint64_t (*current_tick)(void*)  = nullptr;
	uint64_t (*known_gpu_tick)(void*) = nullptr;
	void     (*refresh)(void*)        = nullptr;                          // a driver query for the GPU tick (only when a wait is due)
	LeadWait (*wait)(void*, uint64_t tick, uint64_t timeout_ns) = nullptr; // never unbounded; NotDispatched: the host has not queued `tick`
	uint64_t (*now_ns)(void*)         = nullptr;
};

struct LeadStats { uint64_t submits = 0, waits = 0, wait_ns = 0, wait_max_ns = 0, timeouts = 0, failures = 0, undispatched = 0; };

class LeadBound {
public:
	// Live switch: ms (0 = off). Switching off clears the tracker.
	void SetLimitMs(int64_t ms) noexcept { m_limit_ms = ms < 0 ? 0 : (ms > 200 ? 200 : ms); }
	[[nodiscard]] int64_t LimitMs() const noexcept { return m_limit_ms; }
	// Call after every CP submit (BufferFlush), on the recorder thread. Returns the ns waited.
	uint64_t AfterSubmit(const LeadOps& o) {
		if (m_limit_ms <= 0) {
			if (m_tracker.Size() != 0 || m_tracker.Held()) m_tracker.Clear();
			return 0;
		}
		auto now = o.now_ns(o.ctx);
		m_tracker.Submitted(o.current_tick(o.ctx) - 1u, now);
		m_stats.submits++;
		m_tracker.Completed(o.known_gpu_tick(o.ctx));
		const uint64_t limit_ns = static_cast<uint64_t>(m_limit_ms) * 1'000'000u;
		uint64_t waited = 0;
		if (m_tracker.WaitTick(now, limit_ns) != 0) {
			o.refresh(o.ctx);
			m_tracker.Completed(o.known_gpu_tick(o.ctx));
			if (const uint64_t tick = m_tracker.WaitTick(now, limit_ns); tick != 0) {
				switch (o.wait(o.ctx, tick, LeadWaitTimeoutNs(m_limit_ms))) {
					case LeadWait::Done: m_tracker.Completed(tick); break;
					case LeadWait::NotDispatched: m_stats.undispatched++; break; // retried at the next submit
					case LeadWait::Timeout: m_stats.timeouts++; m_tracker.Abandon(tick); break;
					case LeadWait::Failed: m_stats.failures++; m_tracker.Abandon(tick); break;
				}
				waited = o.now_ns(o.ctx) - now;
				m_stats.waits++; m_stats.wait_ns += waited; m_stats.wait_max_ns = std::max(m_stats.wait_max_ns, waited);
			}
		}
		return waited;
	}
	[[nodiscard]] const LeadStats& Stats() const noexcept { return m_stats; }
	[[nodiscard]] LeadTracker& Tracker() noexcept { return m_tracker; }
private:
	int64_t     m_limit_ms = 0;
	LeadTracker m_tracker;
	LeadStats   m_stats;
};

} // namespace Keel::Cp

#endif // KEEL_CP_LEADCTL_H_
