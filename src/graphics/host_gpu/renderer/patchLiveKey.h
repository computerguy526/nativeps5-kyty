#pragma once

// nps5 playtest: a live on/off key for ONE run-time patch setting of the translated title (the
// recompiler's nps5_patches_* API, the same one the cheat keys use). Default off: nothing is
// read, no key is taken, every key keeps its meaning.
//
//   NPS5_PATCH_LIVE_KEY=<patch key>   enables the key and names the setting (a plain name, e.g.
//                                     the key a title profile gives a lighting option). The
//                                     title's own launch word (profile env row) sets the START
//                                     state; the key flips it live, no relaunch.
//   NPS5_PATCH_LIVE_LABEL=<text>      what the player sees ("GI"); default = the patch key.
//   NPS5_PATCH_LIVE_INVERT=1          the setting's flag ON means the FEATURE is off (a patch
//                                     that switches something off): the toast / panel show the
//                                     feature state, the key writes the opposite flag.
//   NPS5_PATCH_LIVE_KEY_SCRIPT=<s>[,<s>...]   automated checks only: press the key s seconds after
//                                     the scenery runtime started (decimals ok, <= 64, sorted); a
//                                     press the runtime refuses (patches not resolved yet) is
//                                     retried every 1 s (10 times).
//
// Key: Shift+6 (number row or numpad). Shift+7 / 8 / 9 are the foliage fast / still and the
// physics keys. Plain 6 stays the scenery key 6; only Shift+6 is taken while this key is on
// (the scenery toggles ignore Shift, so no scenery function is lost: plain 6 does the same).
// Each press shows a toast ("GI: OFF") and the 4 help panel (KYTY_SCENE_KEYS=1) a line
// "Shift+6  GI  on|off". The patch bytes are re-read by the translated code every pass, so the
// change is live.
//
// This header is pure (no emulator, no dlsym, no SDL) so tests/PatchLiveKeyTests.cpp is a plain
// executable. The runtime half (environment, dlsym, toast, panel line) is patchLiveKey.cpp.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace Libs::Graphics::PatchLive {

inline constexpr int  kKeyDigit   = 6;
inline constexpr char kKeyLabel[] = "Shift+6";
inline constexpr bool IsKeyDigit(int digit) noexcept {
	return digit == kKeyDigit;
}
enum class KeyAction : uint8_t { None, Toggle };
inline constexpr KeyAction ActionFor(bool is_key, bool shift) noexcept {
	return is_key && shift ? KeyAction::Toggle : KeyAction::None;
}

// "1" exactly = on (the switch convention of the other nps5 keys).
inline bool EnvIsOne(const char* v) noexcept {
	return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// A patch key / label: 1..40 characters of [A-Za-z0-9 _.-], not starting with a dot or a blank.
inline bool PlainText(std::string_view s) noexcept {
	if (s.empty() || s.size() > 40 || s.front() == '.' || s.front() == ' ') return false;
	for (const char c: s) {
		const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
		                (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.' || c == ' ';
		if (!ok) return false;
	}
	return true;
}

struct Config {
	bool        enabled = false; // the switch is set and the names are plain
	std::string patch;           // the patch key
	std::string label;           // shown to the player
	bool        invert = false;
};

// The three environment words (NULL = unset). An unusable patch name or label leaves it off.
inline Config ParseConfig(const char* patch, const char* label, const char* invert) {
	Config c;
	if (patch == nullptr || !PlainText(patch)) return c;
	c.patch = patch;
	if (label != nullptr && label[0] != '\0') {
		if (!PlainText(label)) return c;
		c.label = label;
	} else {
		c.label = c.patch;
	}
	c.invert  = EnvIsOne(invert);
	c.enabled = true;
	return c;
}

// The Metal renderer (psm, build define KYTY_PSM) cannot hold some settings: the key refuses to switch the feature ON
// and says why (a line a player can read). Pure: nullptr = nothing refused.
//   gi_probes: without the texture-reuse fix (NPS5_PSM_TEX_COMPARE_NONDEPTH=1) the probes' textures grow from 0.9 to
//   7.6 GB in 14 s on that renderer and the game ends at the memory limit. With the fix the key works.
// `tex_reuse_fixed`: NPS5_PSM_TEX_COMPARE_NONDEPTH is 1 (EnvIsOne of the word).
inline const char* RefusedOnMetal(std::string_view patch, bool tex_reuse_fixed) noexcept {
	return (patch == "gi_probes" && !tex_reuse_fixed) ? "not in the Metal renderer (too much memory)" : nullptr;
}

class Controller {
public:
	// A reason the feature may not be switched ON (nullptr: no such reason). Off is always allowed.
	void SetRefuseOn(const char* reason) { m_refuse = reason; }
	// `find(patch key)` -> index of the patch in the binary or -1; `get(index)` -> its current flag
	// (asked again on every press and panel: the launch word applies only when the patches
	// resolve, which may be after Init). Available only when the config is enabled and the patch
	// exists in the running binary (a binary without it ignores the key).
	void Init(const Config& cfg, const std::function<int(const char*)>& find,
	          const std::function<int(int)>& get) {
		m_cfg   = cfg;
		m_get   = get;
		m_index = cfg.enabled ? find(cfg.patch.c_str()) : -1;
		m_avail = cfg.enabled && m_index >= 0;
	}
	[[nodiscard]] bool Available() const { return m_avail; }
	[[nodiscard]] int  Index() const { return m_index; }

	// The feature state the player sees, from the flag byte.
	[[nodiscard]] bool FeatureOn() const {
		const bool flag = m_get && m_index >= 0 ? m_get(m_index) != 0 : m_flag;
		return m_cfg.invert ? !flag : flag;
	}

	struct Result {
		bool        consumed = false; // the key is ours (down, up and repeat never reach the game)
		bool        changed  = false;
		bool        failed   = false; // the setter refused (patches not resolved yet)
		bool        refused  = false; // the renderer cannot hold the feature on (SetRefuseOn): nothing was changed
		std::string line1, line2;     // the toast
	};
	// `set(index, flag)` -> new flag 0/1, or -1 when refused.
	Result OnKey(bool pressed, const std::function<int(int, int)>& set) {
		Result r;
		if (!m_avail) return r;
		r.consumed = true;
		if (!pressed) return r;
		const bool want_feature = !FeatureOn();
		if (want_feature && m_refuse != nullptr) {
			r.refused = true;
			r.line1   = m_cfg.label + ": not available";
			r.line2   = m_refuse;
			return r;
		}
		const int v = set(m_index, (m_cfg.invert ? !want_feature : want_feature) ? 1 : 0);
		if (v < 0) {
			r.failed = true;
			r.line1  = m_cfg.label + ": not available yet";
			r.line2  = "the game has not started";
			return r;
		}
		m_flag    = v != 0;
		r.changed = true;
		r.line1   = m_cfg.label + (FeatureOn() ? ": ON" : ": OFF");
		r.line2   = std::string(kKeyLabel) + " toggles";
		return r;
	}

	// The 4 help panel line: "Shift+6  GI                on" (empty when not available).
	[[nodiscard]] std::string PanelLine() const {
		if (!m_avail) return {};
		std::string line = std::string(kKeyLabel) + "  " + m_cfg.label;
		while (line.size() < 22)
			line += ' ';
		return line + (FeatureOn() ? "on" : m_refuse != nullptr ? "off (not in this renderer)" : "off");
	}
	// "[patchkey] Shift+6: GI -> off (patch gi_probes flag 1)"
	[[nodiscard]] std::string LogLine() const {
		const bool flag = m_get && m_index >= 0 ? m_get(m_index) != 0 : m_flag;
		return std::string("[patchkey] ") + kKeyLabel + ": " + m_cfg.label + " -> " +
		       (FeatureOn() ? "on" : "off") + " (patch " + m_cfg.patch + " flag " +
		       (flag ? "1" : "0") + (m_cfg.invert ? ", inverted" : "") + ")";
	}

private:
	Config                  m_cfg;
	std::function<int(int)> m_get;
	const char*             m_refuse = nullptr;
	int                     m_index = -1;
	bool                    m_avail = false;
	bool                    m_flag  = false;
};

// "<seconds>[,<seconds>...]": press times in ms, sorted, at most 64; bad entries counted.
struct Script {
	std::vector<uint64_t> at_ms;
	uint32_t              bad = 0;
};
inline Script ParseScript(std::string_view text) {
	Script out;
	while (!text.empty()) {
		const size_t     comma = text.find(',');
		std::string_view item  = text.substr(0, comma);
		text = comma == std::string_view::npos ? std::string_view {} : text.substr(comma + 1);
		while (!item.empty() && item.front() == ' ')
			item.remove_prefix(1);
		while (!item.empty() && item.back() == ' ')
			item.remove_suffix(1);
		if (item.empty()) continue;
		bool   ok   = item.size() <= 8 && item.front() != '.' && out.at_ms.size() < 64;
		size_t dots = 0;
		for (const char c: item) {
			if (c == '.')
				dots++;
			else if (c < '0' || c > '9')
				ok = false;
		}
		if (!ok || dots > 1) {
			out.bad++;
			continue;
		}
		out.at_ms.push_back(
		    static_cast<uint64_t>(std::atof(std::string(item).c_str()) * 1000.0 + 0.5));
	}
	for (size_t i = 1; i < out.at_ms.size(); i++) { // stable insertion sort (at most 64)
		for (size_t j = i; j > 0 && out.at_ms[j] < out.at_ms[j - 1]; j--)
			std::swap(out.at_ms[j], out.at_ms[j - 1]);
	}
	return out;
}

// ---- runtime half (patchLiveKey.cpp) ----
[[nodiscard]] bool Available() noexcept;    // enabled + patch found in the binary (decided once)
bool               HandleKey(bool pressed); // true = consumed
[[nodiscard]] std::string PanelLine();      // "" unless available
void                      StartScript();    // NPS5_PATCH_LIVE_KEY_SCRIPT (once, at runtime start)

} // namespace Libs::Graphics::PatchLive
