// psm: a draw waits for a module's build at most once past the cap (NPS5_PSM_WAIT_ONCE, default 0 = off).
//
// WaitModule waits up to 30 s for a module a draw must have (wait_ns < 0), then the draw is left out. Without the word,
// every later draw of the same module waits its own 30 s again: when Metal's compiler takes minutes for that build
// (wolvperf21, Wolverine jungle combat: one flip a minute for 4+ minutes), the game crawls. With the word, a module whose
// wait ran out once is not waited for again until it is built: its draws are left out (as any draw past the cap) and
// the frame goes on. Pure: tests/psm/psm_waitonce_test.cpp.
#ifndef KYTY_GRAPHICS_PSM_PSM_WAITONCE_H_
#define KYTY_GRAPHICS_PSM_PSM_WAITONCE_H_

#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics::Psm::WaitOnce {

[[nodiscard]] inline bool ParseOn(const char* text) {
	return text != nullptr && std::strtol(text, nullptr, 10) == 1;
}

// The wait a draw makes for a module still building: wait_ns as asked (< 0: until built, up to the cap; 0: none),
// except 0 when the word is on and an earlier wait for this module ran out.
[[nodiscard]] inline int64_t WaitNs(bool on, bool ran_out_before, int64_t wait_ns) {
	return on && ran_out_before ? 0 : wait_ns;
}

// Whether a wait that ended now marks the module: it asked to wait, waited at least the cap and the module is not built.
[[nodiscard]] inline bool RanOut(int64_t wait_ns, uint64_t waited_ns, uint64_t cap_ns, bool still_pending) {
	return still_pending && wait_ns != 0 && waited_ns >= cap_ns;
}

} // namespace Libs::Graphics::Psm::WaitOnce

#endif // KYTY_GRAPHICS_PSM_PSM_WAITONCE_H_
