// SPDX-License-Identifier: GPL-2.0-only
#ifndef KEEL_FRONT_HOLD_H_
#define KEEL_FRONT_HOLD_H_

// The front end's memory of a held slice flush (CommandScheduler::m_flush_held / g_held_activity in psm_seam_sync.mm):
// a flush was held when the GPU had work; the next ask is "idle" when nothing was recorded since (the activity counter did not
// move). Pure, so tests drive it without Kyty. Behaviour reference: the inline code of CommandScheduler::Flush before the table.

#include <cstdint>

#include "keel/render.h"

namespace Keel::Front {

struct HoldTracker {
	bool     held = false;
	uint64_t held_activity = 0;

	[[nodiscard]] bool Idle(uint64_t activity) const noexcept { return held && activity == held_activity; }
	// `activity` is the value Idle() was asked with (read before the answer).
	void OnAnswer(Keel::FlushAnswer answer, uint64_t activity) noexcept {
		switch (answer) {
			case Keel::FlushAnswer::Hold:
				held          = true;
				held_activity = activity;
				break;
			case Keel::FlushAnswer::Commit: held = false; break;
			case Keel::FlushAnswer::Wait: break; // still held (or never held): unchanged
		}
	}
	// FlushAndWait / Finish / Hold paths of the scheduler.
	void Release() noexcept { held = false; }
	void Hold(uint64_t activity) noexcept { held = true; held_activity = activity; }
};

} // namespace Keel::Front

#endif // KEEL_FRONT_HOLD_H_
