#ifndef KEEL_HOST_KEYBOARD_H_
#define KEEL_HOST_KEYBOARD_H_

// Keel keyboard pad: the default keyboard -> pad resolution of hostInput.cpp (DefaultKeyboardInput / NormalizeKey / SetStickKey) as
// data and pure functions. Used by HostInputKey under KEEL_HOST=1 when no custom mapping is configured (a custom keymap stays Kyty's
// table). Key values are SDL3 keycodes, button bits are Kyty's PAD_BUTTON_* (both static_asserted in the tests / in hostInput.cpp).
// Pure; tests/keel/KeelKeyboardTests.cpp.

#include <cstdint>

namespace Keel::Host::Keyboard {

// SDL3 keycodes.
inline constexpr uint32_t kBackspace = 0x08, kTab = 0x09, kReturn = 0x0d, kA = 'a', kC = 'c', kD = 'd', kE = 'e', kF = 'f', kG = 'g', kH = 'h',
                          kI = 'i', kJ = 'j', kK = 'k', kL = 'l', kQ = 'q', kS = 's', kT = 't', kW = 'w', kZ = 'z', k1 = '1', k2 = '2', k3 = '3';
inline constexpr uint32_t kReturn2 = 0x40000000u | 0x9e /* SDL_SCANCODE_RETURN2 */, kF6 = 0x4000003fu;
inline constexpr uint32_t kRight = 0x4000004fu, kLeft = 0x40000050u, kDown = 0x40000051u, kUp = 0x40000052u;
inline constexpr uint32_t kLShift = 0x400000e1u, kLCtrl = 0x400000e0u, kLAlt = 0x400000e2u, kLGui = 0x400000e3u;
inline constexpr uint32_t kRShift = 0x400000e5u, kRCtrl = 0x400000e4u, kRAlt = 0x400000e6u, kRGui = 0x400000e7u;

// Kyty's pad button bits (libs/controller.h).
inline constexpr uint32_t kBtnL3 = 0x2, kBtnR3 = 0x4, kBtnOptions = 0x8, kBtnUp = 0x10, kBtnRight = 0x20, kBtnDown = 0x40, kBtnLeft = 0x80,
                          kBtnL2 = 0x100, kBtnR2 = 0x200, kBtnL1 = 0x400, kBtnR1 = 0x800, kBtnTriangle = 0x1000, kBtnCircle = 0x2000,
                          kBtnCross = 0x4000, kBtnSquare = 0x8000;

enum class Kind : uint8_t { None, Button, Stick, Setting, TouchPad, TouchPadMode };
enum Axis : uint8_t { LeftX = 0, LeftY = 1, RightX = 2, RightY = 3 };
enum Setting : uint8_t { SpeakerVolume = 0, VibrationIntensity = 1, TriggerEffectIntensity = 2 };

struct Action {
	Kind     kind     = Kind::None;
	uint32_t button   = 0;     // Kind::Button
	uint8_t  axis     = 0;     // Kind::Stick
	bool     positive = false; // Kind::Stick
	uint8_t  setting  = 0;     // Kind::Setting
	float    touch_x  = 0.0f;  // Kind::TouchPad
	bool     operator==(const Action&) const = default;
};

// The right-hand modifier keys are the left-hand ones (NormalizeKey).
inline uint32_t Normalize(uint32_t key) {
	switch (key) {
		case kRShift: return kLShift;
		case kRCtrl: return kLCtrl;
		case kRAlt: return kLAlt;
		case kRGui: return kLGui;
		default: return key;
	}
}

inline Action Btn(uint32_t b) { Action a; a.kind = Kind::Button; a.button = b; return a; }
inline Action Stk(Axis x, bool pos) { Action a; a.kind = Kind::Stick; a.axis = x; a.positive = pos; return a; }
inline Action Set(Setting s) { Action a; a.kind = Kind::Setting; a.setting = s; return a; }
inline Action Touch(float x) { Action a; a.kind = Kind::TouchPad; a.touch_x = x; return a; }

// The default keyboard: WASD left stick, FTGH right stick, arrows d-pad, JIKL face buttons (cross, triangle, square, circle), Q/E
// L1/R1, Z/C L2/R2, Shift/Ctrl L3/R3, Return options, Backspace/Tab touch pad halves, F6 touch pad mode, 1-3 settings.
inline Action Resolve(uint32_t key) {
	switch (Normalize(key)) {
		case kBackspace: return Touch(0.25f);
		case kF6: { Action a; a.kind = Kind::TouchPadMode; return a; }
		case kTab: return Touch(0.75f);
		case k1: return Set(SpeakerVolume);
		case k2: return Set(VibrationIntensity);
		case k3: return Set(TriggerEffectIntensity);
		case kA: return Stk(LeftX, false);
		case kD: return Stk(LeftX, true);
		case kW: return Stk(LeftY, false);
		case kS: return Stk(LeftY, true);
		case kF: return Stk(RightX, false);
		case kH: return Stk(RightX, true);
		case kT: return Stk(RightY, false);
		case kG: return Stk(RightY, true);
		case kUp: return Btn(kBtnUp);
		case kLeft: return Btn(kBtnLeft);
		case kDown: return Btn(kBtnDown);
		case kRight: return Btn(kBtnRight);
		case kJ: return Btn(kBtnCross);
		case kI: return Btn(kBtnTriangle);
		case kK: return Btn(kBtnSquare);
		case kL: return Btn(kBtnCircle);
		case kQ: return Btn(kBtnL1);
		case kE: return Btn(kBtnR1);
		case kZ: return Btn(kBtnL2);
		case kC: return Btn(kBtnR2);
		case kLShift: return Btn(kBtnL3);
		case kLCtrl: return Btn(kBtnR3);
		case kReturn:
		case kReturn2: return Btn(kBtnOptions);
		default: return {};
	}
}

// Held stick keys -> axis value: both or neither = 128 (centred), negative only = 0, positive only = 255.
class StickKeys {
public:
	// Returns the axis value after the change.
	int Set(uint8_t axis, bool positive, bool down) {
		auto& k = m_keys[axis & 3];
		(positive ? k.pos : k.neg) = down;
		return Value(axis);
	}
	int Value(uint8_t axis) const {
		const auto& k = m_keys[axis & 3];
		if (k.neg && !k.pos) return 0;
		if (k.pos && !k.neg) return 255;
		return 128;
	}

private:
	struct K { bool neg = false, pos = false; };
	K m_keys[4];
};

// L2 / R2 are analog triggers on the pad: a key press is full travel.
inline int TriggerValue(bool down) { return down ? 255 : 0; }

} // namespace Keel::Host::Keyboard

#endif
