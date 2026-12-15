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

// What one loop step does: the loop ends for a quit event taken from the queue and for a latched
// request even when its event never arrived. `type` = the event of this step (0 = none).
constexpr bool LoopShouldEnd(uint32_t type, bool latched) noexcept {
	return latched || IsQuitEvent(type) || type == SDL_EVENT_WINDOW_CLOSE_REQUESTED;
}

} // namespace Libs::Graphics::HostQuit
