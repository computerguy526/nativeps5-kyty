// SPDX-License-Identifier: GPL-2.0-only
// Owner: part shadow. The rules of the KEEL_CP=2 watcher thread (shadow_kyty.cpp), one Tick per second. Pure: cp_shadow_test.
//
// Why a watcher prints: a game run is ended by a signal, so the atexit report never runs, and KEEL_CP_SMOKE_STOP needs a count that
// stands still (a replay's end), which a rendering game never has. Without a line on a timer such a run has no [keel-shadow] cp
// line at all and reads as hollow (keelhang 2026-12-12: kh1..kh3 rendered at KEEL_CP=2 and printed nothing).
#ifndef KEEL_CP_SHADOW_WATCH_H_
#define KEEL_CP_SHADOW_WATCH_H_

#include <cstdint>

namespace Keel::Cp::shadow {

struct WatchRule {
	uint32_t line_every = 10;    // seconds between two tally lines while the count moves (0: no lines on a timer)
	uint32_t smoke_idle = 0;     // KEEL_CP_SMOKE_STOP: seconds the count must stand still (0: no smoke stop)
	uint64_t smoke_min  = 50000; // KEEL_CP_SMOKE_MIN: ... once this many items were compared
};

class Watch {
public:
	struct Act {
		bool line = false; // print the tally now (the last line of a run wins)
		bool stop = false; // smoke stop: print the tally and exit 0
	};
	explicit Watch(const WatchRule& rule) noexcept: m_rule(rule) {}
	// `compared`: the items compared so far (never goes down).
	[[nodiscard]] Act Tick(uint64_t compared) noexcept {
		Act act;
		m_still = compared == m_last ? m_still + 1 : 0;
		m_last  = compared;
		if (m_rule.smoke_idle != 0 && compared >= m_rule.smoke_min && m_still >= m_rule.smoke_idle) {
			act.stop = true;
			return act;
		}
		// The first line comes with the first compared items (a run that dies early still has one), then one per period, and
		// only when the count moved since the last line: an idle game does not fill the log.
		const bool first = m_printed == 0 && compared != 0;
		m_since++;
		if (m_rule.line_every != 0 && compared != m_printed && (first || m_since >= m_rule.line_every)) {
			act.line  = true;
			m_printed = compared;
			m_since   = 0;
		}
		return act;
	}

private:
	WatchRule m_rule;
	uint64_t  m_last = 0, m_printed = 0;
	uint32_t  m_still = 0, m_since = 0;
};

} // namespace Keel::Cp::shadow

#endif // KEEL_CP_SHADOW_WATCH_H_
