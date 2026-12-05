#pragma once

// Who owns a number-row / numpad key in the game window (window.cpp ProcessEvent). One place
// for the precedence of the three opt-in key sets, so it is a test and not an accident of the
// code order:
//
//   1. physics key  (NPS5_PHYS_LIVE_KEY=1): Shift+9 only (USER 2026-12-05). Plain 9 is never the
//                   physics key: it stays the scenery key 9 ("other") with the scenery keys on, or
//                   reaches the game with them off. Shift+9 is never a scenery key while the
//                   physics key is on (no key of the two sets is shared).
//   1b. patch key   (NPS5_PATCH_LIVE_KEY=<patch>): Shift+6 only (plain 6 stays the scenery key).
//   2. cheat keys   (NPS5_CHEAT_KEYS=1, needs KYTY_SCENE_KEYS=1 for the panel and the toast, and a
//                   binary with the cheat patch points): 0 and minus.
//   3. scenery keys (KYTY_SCENE_KEYS=1): 4 help, 5 preset, 6 flowers, 7 grass, 8 moss, 9 other.
//   Everything else (1-3, any key with every switch off) reaches the game as before.
//
// Pure (no SDL, no environment) so tests/PhysLiveKeyTests.cpp checks it.

#include <cstdint>

namespace Libs::Graphics::KeyRoute {

enum class Owner : uint8_t { Game, Physics, PatchLive, Cheat, Scenery };

// digit: physical number row / numpad digit 0..9, or -1; minus: the minus key (row or numpad);
// shift: a Shift key is held. phys_on: NPS5_PHYS_LIVE_KEY=1; scene_keys_on: KYTY_SCENE_KEYS=1;
// cheats_on: the cheat keys are live (gate on and the patch points found).
inline constexpr Owner Route(int digit, bool minus, bool shift, bool phys_on, bool scene_keys_on,
                             bool cheats_on, bool patch_on = false) noexcept {
	if (phys_on && !minus && digit == 9 && shift) return Owner::Physics;
	if (patch_on && !minus && digit == 6 && shift) return Owner::PatchLive;
	if (!scene_keys_on) return Owner::Game;
	if (cheats_on && (minus || digit == 0)) return Owner::Cheat;
	if (!minus && digit >= 4 && digit <= 9) return Owner::Scenery;
	return Owner::Game;
}

// The keyboard-pad mapping (hostInput.cpp) leaves out a binding on a key the router hands to an
// opt-in key set (with or without Shift: a binding has no modifier), and only those: the same
// switches, so a key that still reaches the game (e.g. 0 and minus with NPS5_CHEAT_KEYS=1 but
// KYTY_SCENE_KEYS unset) keeps its pad binding.
inline constexpr bool Reserved(int digit, bool minus, bool phys_on, bool scene_keys_on,
                               bool cheats_on, bool patch_on = false) noexcept {
	return Route(digit, minus, false, phys_on, scene_keys_on, cheats_on, patch_on) != Owner::Game ||
	       Route(digit, minus, true, phys_on, scene_keys_on, cheats_on, patch_on) != Owner::Game;
}

} // namespace Libs::Graphics::KeyRoute
