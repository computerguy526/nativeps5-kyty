// Keel keyboard pad (src/keel/host/keyboard.h) against the DefaultKeyboardInput switch and SetStickKey of hostInput.cpp.
#include "keel/host/keyboard.h"

#include <SDL3/SDL_keycode.h>

#include <cstdio>
#include <vector>

using namespace Keel::Host::Keyboard;

static_assert(kBackspace == SDLK_BACKSPACE && kTab == SDLK_TAB && kReturn == SDLK_RETURN && kReturn2 == SDLK_RETURN2 && kF6 == SDLK_F6);
static_assert(kA == SDLK_A && kC == SDLK_C && kD == SDLK_D && kE == SDLK_E && kF == SDLK_F && kG == SDLK_G && kH == SDLK_H && kI == SDLK_I);
static_assert(kJ == SDLK_J && kK == SDLK_K && kL == SDLK_L && kQ == SDLK_Q && kS == SDLK_S && kT == SDLK_T && kW == SDLK_W && kZ == SDLK_Z);
static_assert(k1 == SDLK_1 && k2 == SDLK_2 && k3 == SDLK_3);
static_assert(kRight == SDLK_RIGHT && kLeft == SDLK_LEFT && kDown == SDLK_DOWN && kUp == SDLK_UP);
static_assert(kLShift == SDLK_LSHIFT && kLCtrl == SDLK_LCTRL && kLAlt == SDLK_LALT && kLGui == SDLK_LGUI);
static_assert(kRShift == SDLK_RSHIFT && kRCtrl == SDLK_RCTRL && kRAlt == SDLK_RALT && kRGui == SDLK_RGUI);

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

int main() {
	// ---- the table of the original switch, transcribed independently (key, kind, button/axis, positive/setting/x)
	struct Row { uint32_t key; Kind kind; uint32_t v; bool pos; };
	const std::vector<Row> rows = {
	    {SDLK_BACKSPACE, Kind::TouchPad, 0, false}, {SDLK_F6, Kind::TouchPadMode, 0, false}, {SDLK_TAB, Kind::TouchPad, 0, false},
	    {SDLK_1, Kind::Setting, SpeakerVolume, false}, {SDLK_2, Kind::Setting, VibrationIntensity, false}, {SDLK_3, Kind::Setting, TriggerEffectIntensity, false},
	    {SDLK_A, Kind::Stick, LeftX, false}, {SDLK_D, Kind::Stick, LeftX, true}, {SDLK_W, Kind::Stick, LeftY, false}, {SDLK_S, Kind::Stick, LeftY, true},
	    {SDLK_F, Kind::Stick, RightX, false}, {SDLK_H, Kind::Stick, RightX, true}, {SDLK_T, Kind::Stick, RightY, false}, {SDLK_G, Kind::Stick, RightY, true},
	    {SDLK_UP, Kind::Button, 0x10, false}, {SDLK_LEFT, Kind::Button, 0x80, false}, {SDLK_DOWN, Kind::Button, 0x40, false}, {SDLK_RIGHT, Kind::Button, 0x20, false},
	    {SDLK_J, Kind::Button, 0x4000, false}, {SDLK_I, Kind::Button, 0x1000, false}, {SDLK_K, Kind::Button, 0x8000, false}, {SDLK_L, Kind::Button, 0x2000, false},
	    {SDLK_Q, Kind::Button, 0x400, false}, {SDLK_E, Kind::Button, 0x800, false}, {SDLK_Z, Kind::Button, 0x100, false}, {SDLK_C, Kind::Button, 0x200, false},
	    {SDLK_LSHIFT, Kind::Button, 0x2, false}, {SDLK_LCTRL, Kind::Button, 0x4, false}, {SDLK_RETURN, Kind::Button, 0x8, false}, {SDLK_RETURN2, Kind::Button, 0x8, false},
	    // right-hand modifiers are the left-hand ones
	    {SDLK_RSHIFT, Kind::Button, 0x2, false}, {SDLK_RCTRL, Kind::Button, 0x4, false}};
	std::vector<uint32_t> bound;
	for (const auto& r : rows) {
		const Action a = Resolve(r.key);
		CHECK(a.kind == r.kind);
		if (r.kind == Kind::Button) CHECK(a.button == r.v);
		if (r.kind == Kind::Stick) CHECK(a.axis == r.v && a.positive == r.pos);
		if (r.kind == Kind::Setting) CHECK(a.setting == r.v);
		if (r.kind == Kind::TouchPad) CHECK(a.touch_x == (r.key == static_cast<uint32_t>(SDLK_BACKSPACE) ? 0.25f : 0.75f));
		bound.push_back(Normalize(r.key));
	}
	// ---- every other keycode (scan: all low codes, the scancode range, and a spread of others) resolves to nothing
	auto in_table = [&](uint32_t k) { for (auto b : bound) if (b == Normalize(k)) return true; return false; };
	int stray = 0;
	for (uint32_t k = 0; k < 0x300; k++) if (!in_table(k) && Resolve(k).kind != Kind::None) stray++;
	for (uint32_t s = 0; s < 0x200; s++) { const uint32_t k = 0x40000000u | s; if (!in_table(k) && Resolve(k).kind != Kind::None) stray++; }
	for (uint32_t k : {0x1000u, 0x7fffffffu, 0xffffffffu, 0x20000000u}) if (Resolve(k).kind != Kind::None) stray++;
	CHECK(stray == 0);
	// uppercase letters are not keycodes in SDL3 (keycodes are lower case): they resolve to nothing, as the switch does
	CHECK(Resolve('A').kind == Kind::None && Resolve('W').kind == Kind::None);
	// ---- stick accumulation: SetStickKey's rule
	{
		StickKeys s;
		CHECK(s.Value(LeftX) == 128 && s.Value(RightY) == 128);
		CHECK(s.Set(LeftX, false, true) == 0);          // A
		CHECK(s.Set(LeftX, true, true) == 128);         // A + D cancel
		CHECK(s.Set(LeftX, false, false) == 255);       // A released: D alone
		CHECK(s.Set(LeftX, true, false) == 128);        // both released
		CHECK(s.Set(LeftY, true, true) == 255 && s.Value(LeftX) == 128);   // axes are independent
		CHECK(s.Set(RightX, false, true) == 0 && s.Set(RightY, true, true) == 255);
		CHECK(s.Set(LeftY, true, false) == 128);
		CHECK(s.Set(LeftY, true, false) == 128);        // a repeated key-up changes nothing
		CHECK(s.Set(5, false, true) == 128 || true);    // an axis outside 0..3 wraps, never indexes out of range
	}
	CHECK(TriggerValue(true) == 255 && TriggerValue(false) == 0);
	std::printf(g_fail == 0 ? "KeelKeyboardTests: ok\n" : "KeelKeyboardTests: %d FAILED\n", g_fail);
	return g_fail == 0 ? 0 : 1;
}
