// Keel window key routing (src/keel/host/keys.h) against the key switch of ProcessEvent in window.cpp; SDL values static_asserted.
#include "keel/host/keys.h"

#include <SDL3/SDL_keycode.h>

#include <cstdio>

using namespace Keel::Host::Keys;

static_assert(kQ == SDLK_Q && kF == SDLK_F && kP == SDLK_P && kEquals == SDLK_EQUALS && kReturn == SDLK_RETURN);
static_assert(kKpEnter == SDLK_KP_ENTER && kF2 == SDLK_F2 && kF7 == SDLK_F7 && kF8 == SDLK_F8 && kF11 == SDLK_F11);
static_assert(kShift == SDL_KMOD_SHIFT && kCtrl == SDL_KMOD_CTRL && kAlt == SDL_KMOD_ALT && kGui == SDL_KMOD_GUI);

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

int main() {
	const Caps mac {true, false};
	// quit and fullscreen
	CHECK(RouteKey(kQ, kGui, true, mac).action == Action::Quit && RouteKey(kQ, kGui, true, mac).fire);
	CHECK(!RouteKey(kQ, kGui, false, mac).fire && RouteKey(kQ, kGui, false, mac).consumed); // key-up: consumed, nothing fires
	CHECK(RouteKey(kQ, 0, true, mac).action == Action::Game && !RouteKey(kQ, 0, true, mac).consumed);   // plain Q is a game key
	CHECK(RouteKey(kF11, 0, true, mac).action == Action::ToggleFullscreen);
	CHECK(RouteKey(kF, kGui | kCtrl, true, mac).action == Action::ToggleFullscreen);
	CHECK(RouteKey(kReturn, kAlt, true, mac).action == Action::ToggleFullscreen);
	CHECK(RouteKey(kKpEnter, kAlt, true, mac).action == Action::ToggleFullscreen);
	CHECK(RouteKey(kReturn, 0, true, mac).action == Action::Game);
	// Cmd+Shift+F: the frame-rate hotkey, only without Ctrl/Alt
	CHECK(RouteKey(kF, kGui | kShift, true, mac).action == Action::FramerateHotkey);
	CHECK(RouteKey(kF, kGui | kShift | kAlt, true, mac).action == Action::Game);
	CHECK(RouteKey(kF, kGui | kShift | kCtrl, true, mac).action == Action::ToggleFullscreen); // Cmd+Ctrl wins, as the original
	CHECK(RouteKey(kF, 0, true, mac).action == Action::Game);
	// F7 / F8 (every platform)
	CHECK(RouteKey(kF7, 0, true, mac).action == Action::ToggleMouseToJoystick);
	CHECK(RouteKey(kF8, 0, true, {false, false}).action == Action::CycleKeyboardPlayer);
	// overlay: F2 and Cmd+P; Ctrl cycles the limit, Shift the details
	CHECK(RouteKey(kF2, 0, true, mac).action == Action::OverlayToggle);
	CHECK(RouteKey(kF2, kCtrl, true, mac).action == Action::OverlayCycleLimit);
	CHECK(RouteKey(kF2, kShift, true, mac).action == Action::OverlayDetails);
	CHECK(RouteKey(kF2, kCtrl | kShift, true, mac).action == Action::OverlayCycleLimit);
	CHECK(RouteKey(kP, kGui, true, mac).action == Action::OverlayToggle);
	CHECK(RouteKey(kP, 0, true, mac).action == Action::Game);               // plain P: game
	CHECK(RouteKey(kP, kGui, true, {false, false}).action == Action::Game); // not mac: P is not ours
	// capture key '=': ours only when a consumer is registered and no modifier is held
	CHECK(RouteKey(kEquals, 0, true, mac).action == Action::Game);
	const Caps cap {true, true};
	CHECK(RouteKey(kEquals, 0, true, cap).action == Action::Capture && RouteKey(kEquals, 0, true, cap).fire);
	CHECK(!RouteKey(kEquals, 0, false, cap).fire && RouteKey(kEquals, 0, false, cap).consumed);
	CHECK(RouteKey(kEquals, kShift, true, cap).action == Action::Capture);   // Shift only types '+': the key stays ours
	CHECK(RouteKey(kEquals, kGui, true, cap).action == Action::Game);
	CHECK(RouteKey(kEquals, kCtrl, true, cap).action == Action::Game);
	// not a mac build: the mac-only shortcuts are not ours
	CHECK(RouteKey(kQ, kGui, true, {false, false}).action == Action::Game);
	CHECK(RouteKey(kF11, 0, true, {false, false}).action == Action::Game);
	// every other key is the game's
	for (uint32_t k = 'a'; k <= 'z'; k++) {
		if (k == kQ || k == kF || k == kP) continue;
		CHECK(RouteKey(k, 0, true, cap).action == Action::Game && !RouteKey(k, 0, true, cap).consumed);
	}
	std::printf(g_fail == 0 ? "KeelKeysTests: ok\n" : "KeelKeysTests: %d FAILED\n", g_fail);
	return g_fail == 0 ? 0 : 1;
}
