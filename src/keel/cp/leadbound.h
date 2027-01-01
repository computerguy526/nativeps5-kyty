// SPDX-License-Identifier: GPL-2.0-only
// keel_cp lead bound (KYTY_CP_LEAD_MAX_MS, commits 8d3a473af / e098f4cf9): bookkeeping only, port of Kyty's
// command_processor/cpLeadBound.h (graphicsRun BufferFlush calls Submitted/WaitTick/Abandon/Completed).
// A submit by the CP waits until no submitted, incomplete recording is older than the bound; the wait is bounded
// (timeout = bound + 50 ms) and never fatal: on timeout/failure Abandon(tick) holds the bound off until that tick completes.
// The newest recording is never waited for (the GPU would be left without work). GPU/recorder thread only: no locking.
#ifndef KEEL_CP_LEADBOUND_H_
#define KEEL_CP_LEADBOUND_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace Keel::Cp::leadbound {

// "0", unset, junk, signs = off; 1..200 = the bound in ms (larger values, overflow included, clamp
// to 200). Trailing whitespace (a CR from a CRLF env file, a space) is accepted.
[[nodiscard]] inline int64_t ParseMs(const char* value) noexcept {
	if (value == nullptr || value[0] < '0' || value[0] > '9') {
		return 0;
	}
	char*      end    = nullptr;
	const auto parsed = std::strtoull(value, &end, 10); // ULLONG_MAX on overflow
	if (end == nullptr) {
		return 0;
	}
	while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') {
		end++;
	}
	if (*end != '\0') {
		return 0;
	}
	return static_cast<int64_t>(parsed > 200u ? 200u : parsed);
}

// How long one bound wait may block: the bound plus 50 ms. The tick waited for is already older
// than the bound, so a normal wait is a few ms; longer means a long GPU job or a hang.
inline constexpr uint64_t        kWaitSlackNs = 50'000'000u;
[[nodiscard]] constexpr uint64_t WaitTimeoutNs(int64_t limit_ms) noexcept {
	const auto ms = static_cast<uint64_t>(std::clamp<int64_t>(limit_ms, 0, 200));
	return ms * 1'000'000u + kWaitSlackNs;
}

class Tracker {
public:
	static constexpr size_t kCapacity = 256;

	// The CP submitted the recording `tick` at `now_ns`. Ticks arrive in increasing order. When the
	// ring is full the oldest entry is forgotten (its recording is then not waited for).
	void Submitted(uint64_t tick, uint64_t now_ns) noexcept {
		if (m_count == kCapacity) {
			Pop();
		}
		m_entries[(m_head + m_count) % kCapacity] = {tick, now_ns};
		m_count++;
	}

	// The GPU has completed every tick <= gpu_tick.
	void Completed(uint64_t gpu_tick) noexcept {
		while (m_count != 0 && m_entries[m_head].tick <= gpu_tick) {
			Pop();
		}
		if (m_hold_tick != 0 && gpu_tick >= m_hold_tick) {
			m_hold_tick = 0;
		}
	}

	// A wait for `tick` timed out or failed: forget every entry up to it and make no wait until
	// Completed() reports it, so a long or stuck GPU job costs one timeout, not one per submit.
	void Abandon(uint64_t tick) noexcept {
		while (m_count != 0 && m_entries[m_head].tick <= tick) {
			Pop();
		}
		m_hold_tick = std::max<uint64_t>(tick, 1u);
	}
	[[nodiscard]] bool Held() const noexcept { return m_hold_tick != 0; }

	// The tick to wait for so that no tracked recording submitted more than limit_ns ago is still
	// incomplete: the newest such recording (its completion implies the older ones'). 0 = none.
	// The recording submitted last is never returned: with one recording in flight there is
	// nothing queued behind it, and waiting for it would leave the GPU without work.
	// Also 0 while a wait is abandoned (Abandon). A submit time later than now_ns counts as age 0.
	[[nodiscard]] uint64_t WaitTick(uint64_t now_ns, uint64_t limit_ns) const noexcept {
		uint64_t tick = 0;
		if (m_hold_tick != 0) {
			return 0;
		}
		for (size_t i = 0; i + 1 < m_count; i++) {
			const auto& entry = m_entries[(m_head + i) % kCapacity];
			if (now_ns < entry.ns || now_ns - entry.ns <= limit_ns) {
				break;
			}
			tick = entry.tick;
		}
		return tick;
	}

	[[nodiscard]] size_t Size() const noexcept { return m_count; }
	void                 Clear() noexcept {
		m_head      = 0;
		m_count     = 0;
		m_hold_tick = 0;
	}

private:
	struct Entry {
		uint64_t tick = 0;
		uint64_t ns   = 0;
	};
	void Pop() noexcept {
		m_head = (m_head + 1) % kCapacity;
		m_count--;
	}
	std::array<Entry, kCapacity> m_entries {};
	size_t                       m_head      = 0;
	size_t                       m_count     = 0;
	uint64_t                     m_hold_tick = 0; // Abandon: no wait until this tick completes
};

} // namespace Keel::Cp::leadbound

#endif // KEEL_CP_LEADBOUND_H_
