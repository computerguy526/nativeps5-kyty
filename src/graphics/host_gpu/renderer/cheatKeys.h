// Cheat keys (opt-in, off by default; shipped since v1.4.8): in-game on/off of
// the translated title's run-time patch points "cheat_jump" (infinite jumps) and "cheat_godmode"
// (invincibility) through the recompiler's nps5_patches_live_set.
//
//   NPS5_CHEAT_KEYS=1   (with KYTY_SCENE_KEYS=1, which hosts the help panel and the toast): 0 =
//   infinite jumps on/off, - = invincible on/off
//                       (physical number-row 0 / minus, numpad 0 / minus too: 1-9 are taken by the
//                       keyboard-pad cycles and the scenery keys). Shown in the help panel (4) as
//                       the "Cheats" section, and only when the running binary has
//                       the patch points (nps5_patches_* symbols and both keys found). Default off:
//                       the keys then reach the game as before.
//
// This header is pure (no emulator, no dlsym, no SDL) so tests/CheatKeysTests.cpp is a plain
// executable. The runtime half is cheatKeys.cpp.
#pragma once

#include "graphics/host_gpu/renderer/sceneSkip.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace Libs::Graphics::CheatKeys {

enum class Key : uint8_t { None, Jump, God };

// digit = physical number row / numpad digit (0..9) or -1; minus = the minus key (number row or
// numpad).
inline constexpr Key KeyFromInput(int digit, bool minus) noexcept {
	if (minus) return Key::God;
	return digit == 0 ? Key::Jump : Key::None;
}

struct Entry {
	Key         key;
	const char* patch;      // the profile's patch key
	const char* keycap;     // text on the panel
	const char* label;      // "Infinite jumps"
	int         index = -1; // nps5 patch index, -1 = this binary does not have it
	bool        on    = false;
};

inline constexpr size_t kEntryCount = 2;

class Controller {
public:
	// `find(patch key)` -> index of the patch in the binary or -1; `get(index)` -> its current
	// value, kept and asked again on every press and panel (the launch words, e.g.
	// NPS5_ASTRO_CHEAT_JUMP=1, apply only when the patches resolve, which may be after Init).
	// Enabled only when the gate is on AND every cheat patch was found (a binary without them
	// hides the section and ignores the keys).
	void Init(bool gate, const std::function<int(const char*)>& find,
	          const std::function<int(int)>& get) {
		m_get    = get;
		m_e[0]   = {Key::Jump, "cheat_jump", "0", "Infinite jumps"};
		m_e[1]   = {Key::God, "cheat_godmode", "-", "Invincible"};
		bool all = gate;
		for (auto& e: m_e) {
			e.index = gate ? find(e.patch) : -1;
			e.on    = e.index >= 0 && get(e.index) != 0;
			all     = all && e.index >= 0;
		}
		m_enabled = all;
	}
	[[nodiscard]] bool         Enabled() const { return m_enabled; }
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
			e.on        = Current(e);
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
			r.line2   = "cheat (opt-in)";
		}
		return r;
	}

	// The panel section; empty when the cheats are not available.
	[[nodiscard]] std::vector<SceneSkip::PanelLine> MakePanel() const {
		std::vector<SceneSkip::PanelLine> out;
		if (!m_enabled) return out;
		out.push_back({"Cheats", SceneSkip::PanelKind::Heading});
		for (const auto& e: m_e) {
			const bool  on   = Current(e);
			std::string line = std::string(e.keycap) + "  " + e.label;
			while (line.size() < 22)
				line += ' ';
			line += on ? "ON" : "OFF";
			out.push_back({line, on ? SceneSkip::PanelKind::On : SceneSkip::PanelKind::Off});
		}
		return out;
	}

private:
	// the patch's value now (the getter), else the last one this controller set
	[[nodiscard]] bool Current(const Entry& e) const {
		return m_get && e.index >= 0 ? m_get(e.index) != 0 : e.on;
	}
	Entry                    m_e[kEntryCount];
	bool                     m_enabled = false;
	std::function<int(int)>  m_get;
};

// Scripted cheat-key presses for automated checks (NPS5_CHEAT_KEYS_SCRIPT, default off; needs
// NPS5_CHEAT_KEYS=1 and KYTY_SCENE_KEYS=1): "<seconds>:<key>[,...]", key 0 (or J) = infinite jumps,
// - (or G) = invincible, e.g. "40:0,40:-,90:0" (seconds after the scenery runtime started = the
// first presented frame; decimals ok). Entries sorted by time, at most 64, bad entries counted. A
// press the setter refuses (patches not resolved yet) is retried by the runtime every 1 s (10
// times).
struct ScriptKey {
	uint64_t at_ms = 0;
	Key      key   = Key::None;
};
struct KeyScript {
	std::vector<ScriptKey> keys;
	uint32_t               bad = 0;
};
inline KeyScript ParseKeyScript(std::string_view text) {
	KeyScript out;
	while (!text.empty()) {
		const size_t     comma = text.find(',');
		std::string_view item  = text.substr(0, comma);
		text = comma == std::string_view::npos ? std::string_view {} : text.substr(comma + 1);
		while (!item.empty() && item.front() == ' ')
			item.remove_prefix(1);
		while (!item.empty() && item.back() == ' ')
			item.remove_suffix(1);
		if (item.empty()) continue;
		const size_t colon = item.find(':');
		if (colon == std::string_view::npos || out.keys.size() >= 64) {
			out.bad++;
			continue;
		}
		const auto when = item.substr(0, colon);
		const auto what = item.substr(colon + 1);
		bool       ok   = !when.empty() && when.size() <= 8 && when.front() != '.';
		size_t     dots = 0;
		for (const char c: when) {
			if (c == '.')
				dots++;
			else if (c < '0' || c > '9')
				ok = false;
		}
		ok    = ok && dots <= 1;
		Key k = Key::None;
		if (what.size() == 1) {
			const char c = what[0];
			k            = (c == '0' || c == 'J' || c == 'j')   ? Key::Jump
			               : (c == '-' || c == 'G' || c == 'g') ? Key::God
			                                                    : Key::None;
		}
		if (!ok || k == Key::None) {
			out.bad++;
			continue;
		}
		const double ms = std::atof(std::string(when).c_str()) * 1000.0;
		out.keys.push_back({static_cast<uint64_t>(ms + 0.5), k});
	}
	for (size_t i = 1; i < out.keys.size(); i++) { // stable insertion sort by time (at most 64)
		for (size_t j = i; j > 0 && out.keys[j].at_ms < out.keys[j - 1].at_ms; j--)
			std::swap(out.keys[j], out.keys[j - 1]);
	}
	return out;
}

// ---- runtime half (cheatKeys.cpp) ----
[[nodiscard]] bool Enabled() noexcept;               // gate + patch points found (decided once)
bool               HandleKey(Key key, bool pressed); // true = consumed
size_t             AppendPanel(SceneSkip::PanelText* out, size_t used,
                               size_t cap); // after the scenery lines; returns the new count
void StartScript(); // NPS5_CHEAT_KEYS_SCRIPT (called once when the scenery runtime starts)

} // namespace Libs::Graphics::CheatKeys
