// A request to quit the application, from anywhere: the Dock's Quit (and the system's: logout,
// shutdown), Cmd+Q, the app menu's Quit, the window's close button, a script. Every one ends in
// the same place as closing the window: the window loop ends (WindowContext::RunStep returns
// false) and the renderer asks the host to exit after its close-time saves (kytyGpuBridge.cpp
// RendererEnd). Header only, no window: tests/HostQuitTests.cpp.
//
// Why a latch next to the SDL event: the quit that AppKit delivers (an Apple Event, then
// NSApplication terminate:) is turned into SDL_EVENT_QUIT by SDL's own application class or
// delegate. A host that owns NSApplication (its own delegate, a class that does not forward
// terminate:) or a reader that takes the event first leaves the loop with nothing. The latch is
// set by macosQuit.cpp (terminate: and the quit Apple Event) whatever SDL does with it, and the
// loop looks at it every step, so the SDL event is the fast path and the latch the guarantee.
#pragma once

#include <SDL3/SDL_events.h>

#include <atomic>
#include <cstdint>

namespace Libs::Graphics::HostQuit {

// The SDL events that mean "the application is asked to end". (A window's close button is
// SDL_EVENT_WINDOW_CLOSE_REQUESTED: the window handler ends the loop for it.)
constexpr bool IsQuitEvent(uint32_t type) noexcept {
	return type == SDL_EVENT_QUIT || type == SDL_EVENT_TERMINATING;
}

inline std::atomic<uint32_t>& Requests() noexcept {
	static std::atomic<uint32_t> n {0};
	return n;
}

// Called from any thread. Latches the request and queues SDL_EVENT_QUIT (which also wakes a loop
// that waits for events). `push` is SDL_PushEvent in the application; a test passes its own.
// Returns the number of requests so far (1 = the first).
template <class Push>
uint32_t Request(Push&& push) {
	const uint32_t n = Requests().fetch_add(1, std::memory_order_acq_rel) + 1;
	SDL_Event      quit {};
	quit.type = SDL_EVENT_QUIT;
	push(&quit);
	return n;
}

inline bool Requested() noexcept {
	return Requests().load(std::memory_order_acquire) != 0;
}

// The fallback (rcreview 12-15): the latch ends the app only when the window loop steps again. While the main thread is
// busy elsewhere (a long prepare hold, a stuck step) Quit, logout and shutdown were swallowed. A Quit repeated at least
// kFallbackMs after the first one, which the loop has not taken up yet, ends the process at once (macosQuit.cpp;
// NSApplication's terminate: is no use, SDL turns it into the same event). Once the loop ended (its close-time saves run)
// a repeat never cuts them short.
inline constexpr uint64_t kFallbackMs = 5000;
inline std::atomic<uint64_t>& FirstRequestMs() noexcept {
	static std::atomic<uint64_t> ms {0};
	return ms;
}
inline std::atomic<bool>& ServedFlag() noexcept {
	static std::atomic<bool> served {false};
	return served;
}
// The window loop ended (for a quit, the close button, anything): later requests are its business.
inline void MarkServed() noexcept {
	ServedFlag().store(true, std::memory_order_release);
}
[[nodiscard]] constexpr bool FallBack(uint32_t request_number, uint64_t first_ms, uint64_t now_ms, bool served) noexcept {
	return !served && request_number >= 2 && first_ms != 0 && now_ms >= first_ms + kFallbackMs;
}
// Request with the time (ms, any monotonic clock that is never 0 here): true when this request should end the process (FallBack).
template <class Push>
bool RequestAt(Push&& push, uint64_t now_ms, uint32_t* number = nullptr) {
	const uint32_t n     = Request(push);
	if (number != nullptr) *number = n;
	uint64_t       first = 0;
	(void)FirstRequestMs().compare_exchange_strong(first, now_ms, std::memory_order_acq_rel);
	first = FirstRequestMs().load(std::memory_order_acquire);
	return FallBack(n, first, now_ms, ServedFlag().load(std::memory_order_acquire));
}

// What one loop step does: the loop ends for a quit event taken from the queue and for a latched
// request even when its event never arrived. `type` = the event of this step (0 = none).
constexpr bool LoopShouldEnd(uint32_t type, bool latched) noexcept {
	return latched || IsQuitEvent(type) || type == SDL_EVENT_WINDOW_CLOSE_REQUESTED;
}

} // namespace Libs::Graphics::HostQuit
