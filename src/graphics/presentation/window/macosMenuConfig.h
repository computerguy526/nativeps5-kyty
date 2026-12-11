#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_MACOSMENUCONFIG_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_MACOSMENUCONFIG_H_

// nps5: the rules of the macOS menu bar (macosMenu.cpp) that need no window, in one header so
// tests/MacosMenuConfigTests.cpp can run them stand-alone:
//  - the menu bar is off unless KYTY_MACOS_MENUBAR=1;
//  - the choices the menu saved (<settings dir>/metalfx_menu.cfg) are read and written only outside
//  an nps5
//    run, so a click in one session never changes a later test run;
//  - an environment variable (KYTY_METALFX, KYTY_METALFX_FG) always wins over the saved choice.
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace Libs::Graphics::MenuConfig {

// Looks a variable up (std::getenv, or a table in the tests).
using GetEnvFn = const char* (*)(const char* name);

[[nodiscard]] inline bool Set(GetEnvFn get, const char* name) {
	const char* value = get(name);
	return value != nullptr && value[0] != '\0';
}

// KYTY_MACOS_MENUBAR=1 puts Kyty's menu bar (Quit, Fullscreen, Overlay, MetalFX) in place of the
// application's main menu. Off by default: the host application keeps the menu it has.
[[nodiscard]] inline bool MenuBarEnabled(GetEnvFn get) {
	const char* value = get("KYTY_MACOS_MENUBAR");
	return value != nullptr && std::strcmp(value, "1") == 0;
}

// NPS5_TROPHIES=1 (the ps5recomp runtime hands the title's trophy calls to Kyty): the app menu
// gets "Trophies Viewer" (Cmd+T). Without the switch the item is left out.
[[nodiscard]] inline bool TrophyViewerItem(GetEnvFn get) {
	const char* value = get("NPS5_TROPHIES");
	return value != nullptr && std::strcmp(value, "1") == 0;
}

// An nps5 run (scripts/nps5 run, the title runner, a test session): NPS5_TITLE_RUN=1, or a run tag
// or class set.
[[nodiscard]] inline bool UnderNps5Run(GetEnvFn get) {
	const char* title_run = get("NPS5_TITLE_RUN");
	return (title_run != nullptr && title_run[0] == '1') || Set(get, "NPS5_RUN_TAG") ||
	       Set(get, "NPS5_RUN_CLASS");
}

// The saved choices are read and written only outside an nps5 run and with a settings directory.
[[nodiscard]] inline bool SavedConfigAllowed(GetEnvFn get) {
	return !UnderNps5Run(get) && Set(get, "PS4RECOMP_DATA_DIR");
}

// The Metal renderer (psm): which MetalFX rows of the Graphics menu can do anything there.
//  - Frame Generation: that renderer has none, the rows are grey with the reason.
//  - Upscaling: it scales only where it knows the title's pass (KYTY_METALFX_PASS, KYTY_METALFX_UE_ROLES) or the title has
//    its own scaler that KYTY_METALFX (a value other than off / 0) hands to MetalFX; otherwise the rows are grey.
// Everywhere else (the Vulkan renderer: psm false) every row is usable.
[[nodiscard]] inline bool FrameGenUsable(bool psm) {
	return !psm;
}
[[nodiscard]] inline bool UpscaleUsable(GetEnvFn get, bool psm) {
	if (!psm) {
		return true;
	}
	if (Set(get, "KYTY_METALFX_PASS") || Set(get, "KYTY_METALFX_UE_ROLES")) {
		return true;
	}
	const char* mode = get("KYTY_METALFX");
	return mode != nullptr && mode[0] != '\0' && std::strcmp(mode, "off") != 0 && std::strcmp(mode, "0") != 0;
}
inline constexpr const char* kFrameGenGreyTitle = "Frame Generation: not in the Metal renderer";
inline constexpr const char* kUpscaleGreyTitle  = "Upscaling (MetalFX): not for this title in the Metal renderer";

// NPS5_MENU_TEST_SCRIPT (automated checks only, never set by a profile): "<seconds>:<item>[,...]" presses a menu row at that
// second after the menu was built, through the same action as a click. Items: overlay, scale_off, scale_spatial,
// scale_temporal, fg_off, fg_on, reset, fullscreen. Sorted by time, at most 32; bad entries (and Quit) are counted and dropped.
struct MenuPress {
	unsigned long at_ms = 0;
	std::string   item;
};
struct MenuScript {
	std::vector<MenuPress> presses;
	unsigned               bad = 0;
};
[[nodiscard]] inline bool KnownMenuItem(const std::string& item) {
	for (const char* name: {"overlay", "scale_off", "scale_spatial", "scale_temporal", "fg_off", "fg_on", "reset", "fullscreen"}) {
		if (item == name) {
			return true;
		}
	}
	return false;
}
[[nodiscard]] inline MenuScript ParseMenuScript(const char* text) {
	MenuScript out;
	while (text != nullptr && *text != '\0') {
		const char*       end  = std::strchr(text, ',');
		std::string item(text, end != nullptr ? static_cast<size_t>(end - text) : std::strlen(text));
		text = end != nullptr ? end + 1 : nullptr;
		while (!item.empty() && item.front() == ' ') {
			item.erase(0, 1);
		}
		while (!item.empty() && item.back() == ' ') {
			item.pop_back();
		}
		if (item.empty()) {
			continue;
		}
		const auto  colon = item.find(':');
		std::string when  = colon == std::string::npos ? "" : item.substr(0, colon);
		std::string what  = colon == std::string::npos ? "" : item.substr(colon + 1);
		bool        ok    = !when.empty() && when.size() <= 8 && when[0] != '.' && KnownMenuItem(what) && out.presses.size() < 32;
		int         dots  = 0;
		for (const char c: when) {
			dots += c == '.';
			ok = ok && (c == '.' || (c >= '0' && c <= '9'));
		}
		if (!ok || dots > 1) {
			out.bad++;
			continue;
		}
		out.presses.push_back({static_cast<unsigned long>(std::atof(when.c_str()) * 1000.0 + 0.5), what});
	}
	for (size_t i = 1; i < out.presses.size(); i++) {
		for (size_t j = i; j > 0 && out.presses[j].at_ms < out.presses[j - 1].at_ms; j--) {
			std::swap(out.presses[j], out.presses[j - 1]);
		}
	}
	return out;
}

enum class Upscale { Unset, Off, Spatial, Temporal };

struct Saved {
	Upscale upscale   = Upscale::Unset; // Unset: keep what the environment or the default says
	int     frame_gen = -1;             // -1 unset, 0 off, 1 on
};

// Parses the file text ("upscale=temporal\nframegen=1\n"). A choice the environment already decides
// (env_upscale: KYTY_METALFX is set; env_frame_gen: KYTY_METALFX_FG is set) is left Unset: the
// environment wins.
[[nodiscard]] inline Saved ParseSaved(const char* text, bool env_upscale, bool env_frame_gen) {
	Saved       saved;
	const char* line = text;
	while (line != nullptr && *line != '\0') {
		const char*       end = std::strchr(line, '\n');
		const std::string row(line,
		                      end != nullptr ? static_cast<size_t>(end - line) : std::strlen(line));
		line          = end != nullptr ? end + 1 : nullptr;
		const auto eq = row.find('=');
		if (eq == std::string::npos) {
			continue;
		}
		const std::string key = row.substr(0, eq);
		std::string       val = row.substr(eq + 1);
		while (!val.empty() && (val.back() == '\r' || val.back() == ' ')) {
			val.pop_back();
		}
		if (!env_upscale && key == "upscale") {
			if (val == "temporal") {
				saved.upscale = Upscale::Temporal;
			} else if (val == "spatial") {
				saved.upscale = Upscale::Spatial;
			} else if (val == "off") {
				saved.upscale = Upscale::Off;
			}
		} else if (!env_frame_gen && key == "framegen") {
			saved.frame_gen = std::atoi(val.c_str()) != 0 ? 1 : 0;
		}
	}
	return saved;
}

[[nodiscard]] inline std::string FormatSaved(Upscale upscale, bool frame_gen) {
	const char* name = upscale == Upscale::Temporal  ? "temporal"
	                   : upscale == Upscale::Spatial ? "spatial"
	                                                 : "off";
	return std::string("upscale=") + name + "\nframegen=" + (frame_gen ? "1" : "0") + "\n";
}

// The render-size choice of a title whose render size is its own runtime patch (patch.render_scale
// in the per-game settings file <PS4RECOMP_DATA_DIR>/settings/<last folder of NPS5_APP0_DIR>.cfg,
// read by the translated runtime at the next launch). The menu offers it only for the title that
// has the patch (macosMenu.cpp).
constexpr const char* kRenderScaleKey = "patch.render_scale=";

// The real path of an existing folder (realpath), false when it does not resolve.
using ResolveFn = bool (*)(const char* path, std::string& out);
inline bool RealPath(const char* path, std::string& out) {
	char buf[PATH_MAX];
	if (path == nullptr || ::realpath(path, buf) == nullptr) {
		return false;
	}
	out = buf;
	return true;
}

// The settings file of the running title, or "" when the data folder or the app0 folder is missing
// or the folder name is empty. The name follows the runtime (ps4_settings.m settings_path over
// ps4_vfs.c discover_app_root): the last folder of the real path of NPS5_APP0_DIR, else of
// PS4_APP_DIR, whichever exists first (a symlinked or relative app0 folder names the file of the
// folder it points at); when neither resolves, the last folder of NPS5_APP0_DIR as written.
[[nodiscard]] inline std::string GameSettingsFile(GetEnvFn get, ResolveFn resolve = RealPath) {
	const char* data_dir = get("PS4RECOMP_DATA_DIR");
	if (data_dir == nullptr || data_dir[0] == '\0') {
		return {};
	}
	std::string root;
	for (const char* name: {"NPS5_APP0_DIR", "PS4_APP_DIR"}) {
		const char* dir = get(name);
		if (dir != nullptr && dir[0] != '\0' && resolve(dir, root)) {
			break;
		}
		root.clear();
	}
	if (root.empty()) {
		const char* app0 = get("NPS5_APP0_DIR");
		if (app0 == nullptr || app0[0] == '\0') {
			return {};
		}
		root = app0;
	}
	while (root.size() > 1 && root.back() == '/') {
		root.pop_back();
	}
	const auto        slash = root.rfind('/');
	const std::string base  = slash == std::string::npos ? root : root.substr(slash + 1);
	if (base.empty() || base == "/") {
		return {};
	}
	return std::string(data_dir) + "/settings/" + base + ".cfg";
}

// Replaces the file at path with text: written to <path>.tmp, then renamed over it, so a crash or
// a full disk never leaves the title's settings file cut short. False (and the old file kept) on
// any error.
[[nodiscard]] inline bool WriteFileReplacing(const std::string& path, const std::string& text) {
	if (path.empty()) {
		return false;
	}
	const std::string tmp = path + ".tmp";
	std::FILE*        f   = std::fopen(tmp.c_str(), "w");
	if (f == nullptr) {
		return false;
	}
	const bool written = std::fwrite(text.data(), 1, text.size(), f) == text.size();
	const bool closed  = std::fclose(f) == 0;
	if (!written || !closed || std::rename(tmp.c_str(), path.c_str()) != 0) {
		std::remove(tmp.c_str());
		return false;
	}
	return true;
}

// Index into keys[0..count) of the file's last patch.render_scale line (a value that starts with
// the key), else 0 (the first key, the title's own size).
[[nodiscard]] inline int ParseRenderChoice(const std::string& text, const char* const* keys,
                                           int count) {
	int    index = 0;
	size_t pos   = 0;
	while (pos < text.size()) {
		size_t end = text.find('\n', pos);
		if (end == std::string::npos) {
			end = text.size();
		}
		const std::string line = text.substr(pos, end - pos);
		pos                    = end + 1;
		if (line.compare(0, std::strlen(kRenderScaleKey), kRenderScaleKey) != 0) {
			continue;
		}
		const std::string value = line.substr(std::strlen(kRenderScaleKey));
		for (int i = 0; i < count; i++) {
			if (value.compare(0, std::strlen(keys[i]), keys[i]) == 0) {
				index = i;
			}
		}
	}
	return index;
}

// The file text with every patch.render_scale line replaced by one line for key (other lines kept
// in order).
[[nodiscard]] inline std::string WithRenderChoice(const std::string& text, const char* key) {
	std::string out;
	size_t      pos = 0;
	while (pos < text.size()) {
		size_t     end  = text.find('\n', pos);
		const bool last = end == std::string::npos;
		if (last) {
			end = text.size();
		}
		const std::string line = text.substr(pos, end - pos);
		pos                    = end + 1;
		if (line.compare(0, std::strlen(kRenderScaleKey), kRenderScaleKey) != 0) {
			out += line;
			out += '\n';
		}
	}
	return out + kRenderScaleKey + key + "\n";
}

} // namespace Libs::Graphics::MenuConfig

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_MACOSMENUCONFIG_H_
