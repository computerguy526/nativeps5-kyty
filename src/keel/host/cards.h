#ifndef KEEL_HOST_CARDS_H_
#define KEEL_HOST_CARDS_H_

// Keel cards: which overlay the player sees (the USER's wish of 2026-12-11).
//  - the CENTRE card stays up until the whole first-start build list is built (not only until the first game frame);
//  - the small CORNER box is for builds that happen during play, after that;
//  - a replay that stops moving for kStallMs while the game runs releases the card (a stuck build must not cover a running game).
// Wraps ProgressOverlay::Machine (look, fades, bar, ETA unchanged) and only decides what "a game frame has been seen" means to it.
// Pure; tests/keel/KeelCardsTests.cpp.

#include "graphics/progressOverlay.h"

#include <cstdint>

namespace Keel::Host {

namespace PO = Libs::Graphics::ProgressOverlay;
namespace CP = Libs::Graphics::CompileProgress;

class CardPolicy {
public:
	static constexpr uint64_t kStallMs = 30000;

	// Advances to now_ms (monotonic). game_frame: a real game frame has been presented (the presenter's flag).
	PO::View Step(uint64_t now_ms, const CP::Snapshot& s, bool game_frame) {
		const bool active = PO::ReplayActive(s);
		if (s.replay_total != 0) m_list_seen = true;
		if (active) {
			if (s.replay_done != m_last_done || s.replay_total != m_last_total) {
				m_last_done    = s.replay_done;
				m_last_total   = s.replay_total;
				m_progress_ms  = now_ms;
			}
		}
		if (!m_opening_done) {
			if (game_frame && !active) {
				// the first frame is out and nothing (more) is being replayed: the first-start list is built, or there was none
				m_opening_done = true;
			} else if (game_frame && active && now_ms - m_progress_ms >= kStallMs) {
				m_opening_done = true;
				m_released_by_stall = true;
			}
		}
		const bool eff = game_frame && m_opening_done;
		return m_machine.Step(now_ms, s, eff);
	}

	void Cut() { m_machine.Cut(); }
	bool Visible() const { return m_machine.Visible(); }
	bool OpeningDone() const { return m_opening_done; }
	bool ReleasedByStall() const { return m_released_by_stall; }
	bool ListSeen() const { return m_list_seen; }

private:
	PO::Machine m_machine;
	bool        m_opening_done      = false;
	bool        m_list_seen         = false;
	bool        m_released_by_stall = false;
	uint64_t    m_last_done = 0, m_last_total = 0, m_progress_ms = 0;
};

} // namespace Keel::Host

#endif
