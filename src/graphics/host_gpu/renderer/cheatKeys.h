// LOCAL cheat keys (never in a release or public repo, same policy as KK_BLAME): in-game on/off of the translated title's run-time
// patch points "cheat_jump" (infinite jumps) and "cheat_godmode" (invincibility) through the recompiler's nps5_patches_live_set.
//
//   NPS5_CHEAT_KEYS=1   (with KYTY_SCENE_KEYS=1, which hosts the help panel and the toast): 0 = infinite jumps on/off, - = invincible on/off
//                       (physical number-row 0 / minus, numpad 0 / minus too: 1-9 are taken by the keyboard-pad cycles and the scenery keys).
//                       Shown in the help panel (4) as the "Cheats (local build)" section, and only when the running binary has the patch
//                       points (nps5_patches_* symbols and both keys found). Default off: the keys then reach the game as before.
//
// This header is pure (no emulator, no dlsym, no SDL) so tests/CheatKeysTests.cpp is a plain executable. The runtime half is cheatKeys.cpp.
#pragma once

#include "graphics/host_gpu/renderer/sceneSkip.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace Libs::Graphics::CheatKeys {

enum class Key : uint8_t { None, Jump, God };

// digit = physical number row / numpad digit (0..9) or -1; minus = the minus key (number row or numpad).
inline constexpr Key KeyFromInput(int digit, bool minus) noexcept {
	if (minus) return Key::God;
	return digit == 0 ? Key::Jump : Key::None;
}

struct Entry {
	Key         key;
	const char* patch;   // the profile's patch key
	const char* keycap;  // text on the panel
	const char* label;   // "Infinite jumps"
	int         index = -1; // nps5 patch index, -1 = this binary does not have it
	bool        on    = false;
};

inline constexpr size_t kEntryCount = 2;

class Controller {
public:
	// `find(patch key)` -> index of the patch in the binary or -1; `get(index)` -> its current value.
	// Enabled only when the gate is on AND every cheat patch was found (a binary without them hides the section and ignores the keys).
	void Init(bool gate, const std::function<int(const char*)>& find, const std::function<int(int)>& get) {
		m_e[0] = {Key::Jump, "cheat_jump", "0", "Infinite jumps"};
		m_e[1] = {Key::God, "cheat_godmode", "-", "Invincible"};
		bool all = gate;
		for (auto& e: m_e) {
			e.index = gate ? find(e.patch) : -1;
			e.on    = e.index >= 0 && get(e.index) != 0;
			all     = all && e.index >= 0;
		}
		m_enabled = all;
	}
	[[nodiscard]] bool Enabled() const { return m_enabled; }
	[[nodiscard]] const Entry& At(size_t i) const { return m_e[i]; }

	struct Result {
		bool        consumed = false; // the key is ours (down, up and repeat never reach the game)
		bool        changed  = false;
		bool        failed   = false; // the setter refused (patches not resolved yet)
		std::string line1, line2;     // the toast
	};
	// `set(index, on)` -> new value 0/1, or -1 when refused.
	Result OnKey(Key key, bool pressed, const std::function<int(int, int)>& set) {
		Result r;
		if (!m_enabled || key == Key::None) return r;
		r.consumed = true;
		if (!pressed) return r;
		for (auto& e: m_e) {
			if (e.key != key) continue;
			const int v = set(e.index, e.on ? 0 : 1);
			if (v < 0) {
				r.failed = true;
				r.line1  = std::string(e.label) + ": not available yet";
				r.line2  = "the game has not started";
				return r;
			}
			e.on      = v != 0;
			r.changed = true;
			r.line1   = std::string(e.label) + (e.on ? ": ON" : ": OFF");
			r.line2   = "cheat (local build)";
		}
		return r;
	}

	// The panel section; empty when the cheats are not available.
	[[nodiscard]] std::vector<SceneSkip::PanelLine> MakePanel() const {
		std::vector<SceneSkip::PanelLine> out;
		if (!m_enabled) return out;
		out.push_back({"Cheats (local build)", SceneSkip::PanelKind::Heading});
		for (const auto& e: m_e) {
			std::string line = std::string(e.keycap) + "  " + e.label;
			while (line.size() < 22) line += ' ';
			line += e.on ? "ON" : "OFF";
			out.push_back({line, e.on ? SceneSkip::PanelKind::On : SceneSkip::PanelKind::Off});
		}
		return out;
	}

private:
	Entry m_e[kEntryCount];
	bool  m_enabled = false;
};

// ---- runtime half (cheatKeys.cpp) ----
[[nodiscard]] bool Enabled() noexcept; // gate + patch points found (decided once)
bool               HandleKey(Key key, bool pressed); // true = consumed
size_t             AppendPanel(SceneSkip::PanelText* out, size_t used, size_t cap); // after the scenery lines; returns the new count

} // namespace Libs::Graphics::CheatKeys
