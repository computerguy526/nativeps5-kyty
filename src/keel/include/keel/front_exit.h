// SPDX-License-Identifier: GPL-2.0-only
#ifndef KEEL_FRONT_EXIT_H_
#define KEEL_FRONT_EXIT_H_

// Who writes the exit-reason file at an exit, by KEEL_DIAG mode (psm_guard.mm Leave, hybrid/kytyGpuBridge.cpp):
//   0: Kyty's writer only (today's behaviour).  1: Keel writes it (Runtime::SayExit); Kyty's writer is the fallback when Keel
//   could not write.  2 (shadow): Kyty writes; Keel builds its line and compares (the tally goes to the [keel-shadow] line).
// Pure, so a test fixes the table.

namespace Keel::Front {

struct ExitPlan {
	bool keel_says;    // call Runtime::SayExit with the Kyty line (mode 2: compare) or without
	bool pass_kyty_line; // mode 2: hand SayExit the line Kyty writes
	bool kyty_says_first; // Kyty writes unconditionally
	bool kyty_says_if_keel_failed;
};

[[nodiscard]] constexpr ExitPlan PlanExit(int mode) noexcept {
	switch (mode) {
		case 1: return {true, false, false, true};
		case 2: return {true, true, true, false};
		default: return {false, false, true, false};
	}
}

} // namespace Keel::Front

#endif // KEEL_FRONT_EXIT_H_
