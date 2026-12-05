#ifndef KYTY_HYBRID_LEVELRELEASE_H_
#define KYTY_HYBRID_LEVELRELEASE_H_

#include <algorithm>
#include <cstdint>

// nps5 level release (KYTY_LEVEL_RELEASE=1, default off). When the game opens a new level
// (nps5_vfs_phase changes) the previous level's textures, targets and buffers are no longer
// referenced, but the collectors only react to device usage against the planning budget (idle
// retire 600 frames), so they stay until the new level has grown on top of them (hero_ape_escape
// after a long session: 15.4 GB, +3 GB step at the load, exit 86 at 19354 MiB).
// This pure state machine turns a phase change into one release window: once the phase has been
// stable for grace_ms (a hop chain waits for its last scene), and the footprint is at least
// min_pct of the self limit, it publishes a reduced budget factor for window_ms (the same lever as
// the footprint governor, never below it) plus a one-shot native image pool flush and malloc
// relief. It never changes the self limit and never evicts anything the GC would not (resources
// still referenced by the new level are re-created on use, as with the governor).
// Tests: tests/LevelReleaseTests.cpp. Work: work/research/f50mem-2026-12-05.md.
namespace Hybrid {

struct LevelReleaseConfig {
	bool     enabled         = false;
	uint64_t limit_mib       = 0;
	uint32_t grace_ms        = 3000;
	uint32_t window_ms       = 6000;
	uint32_t min_pct         = 60;  // act only when the footprint is at least this share of the limit
	uint32_t factor_permille = 500; // budget factor during the window
};

class LevelRelease {
public:
	enum class Action : uint8_t { None, Begin, End };

	explicit LevelRelease(const LevelReleaseConfig& config): m_config(config) {}

	[[nodiscard]] bool Usable() const { return m_config.enabled && m_config.limit_mib != 0; }
	[[nodiscard]] bool Active() const { return m_active; }
	[[nodiscard]] uint32_t FactorPermille() const {
		return Usable() && m_active ? std::min<uint32_t>(m_config.factor_permille, 1000) : 1000;
	}
	[[nodiscard]] uint64_t MinMib() const { return m_config.limit_mib * m_config.min_pct / 100; }
	[[nodiscard]] uint32_t Windows() const { return m_windows; }

	// One sample: the runtime's level phase counter, the footprint (MiB), a monotonic clock (ms).
	// The first phase seen only seeds the state (the boot is not a boundary); a negative phase
	// (counter not exported) disables the machine.
	Action Step(int phase, uint64_t footprint_mib, uint64_t now_ms) {
		if (!Usable() || phase < 0) {
			return Action::None;
		}
		if (!m_seeded) {
			m_seeded = true;
			m_phase  = phase;
			return Action::None;
		}
		if (phase != m_phase) {
			m_phase   = phase;
			m_pending = true;
			m_changed = now_ms;
			// a new boundary inside a window: the window ends, the new one waits for its grace
			if (m_active) {
				m_active = false;
				return Action::End;
			}
			return Action::None;
		}
		if (m_active) {
			if (now_ms - m_start >= m_config.window_ms) {
				m_active = false;
				return Action::End;
			}
			return Action::None;
		}
		if (m_pending && now_ms - m_changed >= m_config.grace_ms) {
			m_pending = false;
			if (footprint_mib >= MinMib()) {
				m_active = true;
				m_start  = now_ms;
				m_windows++;
				return Action::Begin;
			}
		}
		return Action::None;
	}

private:
	LevelReleaseConfig m_config;
	bool               m_seeded  = false;
	bool               m_pending = false;
	bool               m_active  = false;
	int                m_phase   = 0;
	uint64_t           m_changed = 0;
	uint64_t           m_start   = 0;
	uint32_t           m_windows = 0;
};

// Both levers on one budget: the lower factor wins.
[[nodiscard]] inline uint32_t CombinedBudgetPermille(uint32_t governor, uint32_t level) {
	return std::min(governor, level);
}

} // namespace Hybrid

#endif // KYTY_HYBRID_LEVELRELEASE_H_
