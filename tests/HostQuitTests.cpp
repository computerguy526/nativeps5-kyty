// hostQuit.h: a quit request (the Dock's Quit, Cmd+Q, the app menu, a latched request) reaches the
// window loop's shutdown path. Synthetic events, no window, no AppKit.
#include "graphics/presentation/window/hostQuit.h"

#include <cstdio>
#include <vector>

using namespace Libs::Graphics::HostQuit;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

int main() {
	// the events that mean quit
	CHECK(IsQuitEvent(SDL_EVENT_QUIT));
	CHECK(IsQuitEvent(SDL_EVENT_TERMINATING));
	CHECK(!IsQuitEvent(SDL_EVENT_KEY_DOWN));
	CHECK(!IsQuitEvent(SDL_EVENT_WINDOW_CLOSE_REQUESTED)); // the window handler's, not an app quit
	CHECK(!IsQuitEvent(0));

	// nothing requested: an idle step does not end the loop
	CHECK(!Requested());
	CHECK(!LoopShouldEnd(0, Requested()));
	CHECK(!LoopShouldEnd(SDL_EVENT_KEY_DOWN, Requested()));

	// the close button and a quit event end the loop (as before)
	CHECK(LoopShouldEnd(SDL_EVENT_WINDOW_CLOSE_REQUESTED, false));
	CHECK(LoopShouldEnd(SDL_EVENT_QUIT, false));
	CHECK(LoopShouldEnd(SDL_EVENT_TERMINATING, false));

	// a Dock-style request: queues SDL_EVENT_QUIT; that event ends the loop
	std::vector<SDL_Event> queue;
	const auto             n = Request([&](SDL_Event* e) { queue.push_back(*e); });
	CHECK(n == 1);
	CHECK(queue.size() == 1 && queue[0].type == SDL_EVENT_QUIT);
	CHECK(Requested());
	CHECK(LoopShouldEnd(queue[0].type, false));

	// the event never arrives (taken by another reader, a push that failed): the latch alone ends it
	CHECK(LoopShouldEnd(0, Requested()));
	CHECK(LoopShouldEnd(SDL_EVENT_KEY_DOWN, Requested()));

	// a second request (the user clicks Quit again) counts, queues again, nothing breaks
	CHECK(Request([&](SDL_Event* e) { queue.push_back(*e); }) == 2);
	CHECK(queue.size() == 2);

	// rcreview 12-15: the fallback. A repeat at least kFallbackMs after the first, the loop not stepping: the system's quit.
	CHECK(!FallBack(1, 1000, 999999, false));                 // the first request never falls back
	CHECK(!FallBack(2, 1000, 1000 + kFallbackMs - 1, false)); // too soon: a double click on Quit
	CHECK(FallBack(2, 1000, 1000 + kFallbackMs, false));
	CHECK(!FallBack(3, 1000, 1000 + kFallbackMs * 4, true));  // the loop ended: its saves are never cut short
	CHECK(!FallBack(2, 0, 99999, false));                      // no first time known
	// RequestAt keeps the first time (requests 1 and 2 above had none: the first RequestAt sets it)
	CHECK(!RequestAt([&](SDL_Event* e) { queue.push_back(*e); }, 50000));
	CHECK(FirstRequestMs().load() == 50000);
	CHECK(!RequestAt([&](SDL_Event* e) { queue.push_back(*e); }, 50000 + kFallbackMs - 1));
	uint32_t number = 0;
	CHECK(RequestAt([&](SDL_Event* e) { queue.push_back(*e); }, 50000 + kFallbackMs, &number));
	CHECK(number == Requests().load()); // the number the decision used
	MarkServed();
	CHECK(!RequestAt([&](SDL_Event* e) { queue.push_back(*e); }, 50000 + kFallbackMs * 3));
	CHECK(FirstRequestMs().load() == 50000);

	if (g_fail != 0) {
		std::printf("host_quit_tests: %d failed\n", g_fail);
		return 1;
	}
	std::printf("host_quit_tests: ok\n");
	return 0;
}
