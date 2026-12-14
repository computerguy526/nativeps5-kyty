#ifndef KEEL_HOST_KEYS_H_
#define KEEL_HOST_KEYS_H_

// Keel window-level key routing: which key belongs to the window (quit, fullscreen, overlay ...) and which goes on to the game's
// keyboard pad. A transcription of the key switch in WindowContext::ProcessEvent (graphics/presentation/window/window.cpp, macOS
// build), as a pure function; plus the capture key '=' (host-level, only when a capture consumer is registered).
// Key and modifier values are SDL3's (tests/keel/KeelKeysTests.cpp static_asserts them against the SDL headers).

#include <cstdint>

namespace Keel::Host::Keys {

// SDL3 keycodes used here.
inline constexpr uint32_t kQ = 'q', kF = 'f', kP = 'p', kEquals = '=', kReturn = '\r', kKpEnter = 0x40000058u;
inline constexpr uint32_t kF2 = 0x4000003bu, kF7 = 0x40000040u, kF8 = 0x40000041u, kF11 = 0x40000044u;
// SDL3 modifier masks.
inline constexpr uint16_t kShift = 0x0003, kCtrl = 0x00c0, kAlt = 0x0300, kGui = 0x0c00;

enum class Action : uint8_t {
	Game,               // not ours: on to the game's keyboard pad (HostInputKey)
	Quit,
	ToggleFullscreen,
	FramerateHotkey,    // Cmd+Shift+F: the host's live frame-rate floor cycle
	ToggleMouseToJoystick,
	CycleKeyboardPlayer,
	OverlayToggle,
	OverlayDetails,
	OverlayCycleLimit,  // Ctrl+F2/P: cycle the frame limit (shows the overlay when it cycled)
	Capture,            // '=': the host's capture request
};

struct Route {
	Action action   = Action::Game;
	bool   consumed = false; // the game never sees this key event (down, up or repeat)
	bool   fire     = false; // run the action now (a first key-down); consumed key-ups/repeats do nothing
};

struct Caps {
	bool apple   = true;  // the macOS shortcuts (Cmd+Q, F11, Cmd+Ctrl+F, Alt+Enter, Cmd+P ...)
	bool capture = false; // a capture consumer is registered: '=' is ours
};

// key: SDL keycode; mod: SDL key modifier bits; pressed: key-down with repeat == 0.
inline Route RouteKey(uint32_t key, uint16_t mod, bool pressed, const Caps& caps = {}) {
	const bool gui = (mod & kGui) != 0, ctrl = (mod & kCtrl) != 0, alt = (mod & kAlt) != 0, shift = (mod & kShift) != 0;
	const auto ours = [&](Action a) { return Route {a, true, pressed}; };
	if (caps.apple) {
		switch (key) {
			case kQ:
				if (gui) return ours(Action::Quit);
				break;
			case kF11: return ours(Action::ToggleFullscreen);
			case kF:
				if (gui && ctrl) return ours(Action::ToggleFullscreen);
				if (gui && shift && !ctrl && !alt) return ours(Action::FramerateHotkey);
				break;
			case kReturn:
			case kKpEnter:
				if (alt) return ours(Action::ToggleFullscreen);
				break;
			default: break;
		}
	}
	switch (key) {
		case kF7: return ours(Action::ToggleMouseToJoystick);
		case kF8: return ours(Action::CycleKeyboardPlayer);
		case kP:
			if (!caps.apple || !gui) break; // plain P is a game key
			[[fallthrough]];
		case kF2:
			if (ctrl) return ours(Action::OverlayCycleLimit);
			if (shift) return ours(Action::OverlayDetails);
			return ours(Action::OverlayToggle);
		case kEquals:
			if (caps.capture && !gui && !ctrl && !alt) return ours(Action::Capture);
			break;
		default: break;
	}
	return {};
}

} // namespace Keel::Host::Keys

#endif
