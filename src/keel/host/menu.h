#ifndef KEEL_HOST_MENU_H_
#define KEEL_HOST_MENU_H_

// Keel menu model: the rows of the macOS menu bar (app menu + Graphics menu) as data, built from the same rules as macosMenu.cpp
// (macosMenuConfig.h: MenuBarEnabled, TrophyViewerItem, UpscaleUsable, FrameGenUsable) and the same titles, key equivalents and tags,
// so the AppKit side (window_mac.mm) only walks the list. Pure; tests/keel/KeelMenuTests.cpp.

#include "graphics/presentation/window/macosMenuConfig.h"

#include <string>
#include <vector>

namespace Keel::Host::Menu {

namespace MC = Libs::Graphics::MenuConfig;

inline constexpr unsigned long kCmd = 1ul << 20u, kCtrl = 1ul << 18u; // NSEventModifierFlagCommand / Control

enum Tag : long {
	kQuit = 1, kFullscreen = 3, kOverlay = 4, kTrophies = 5, kTitleSpeed = 6,
	kScaleOff = 10, kScaleSpat = 11, kScaleTemp = 12, kFgOff = 20, kFgOn = 21, kResetFx = 30, kRenderFirst = 50,
};

struct Item {
	std::string   title;
	std::string   key;       // key equivalent ("" none)
	unsigned long mods = 0;
	long          tag  = 0;  // 0: a heading / separator, not clickable
	bool          enabled   = true;
	bool          separator = false;
	bool          operator==(const Item&) const = default;
};
struct Submenu {
	std::string       title;
	std::vector<Item> items;
};

struct Options {
	MC::GetEnvFn get        = nullptr; // environment lookup
	bool         psm        = true;    // the Metal renderer
	std::string  app_name   = "Game";
	bool         playroom   = false;   // the title with a render-size row set
	bool         render_usable = false;
	std::vector<std::string> render_labels; // 4 labels when playroom
};

inline Item Row(const char* t, const char* key, unsigned long mods, long tag, bool enabled = true) {
	return {t, key, mods, tag, enabled, false};
}
inline Item Sep() { return {"", "", 0, 0, false, true}; }

// An empty result = no menu bar (KYTY_MACOS_MENUBAR is not 1): the host application keeps the menu it has.
inline std::vector<Submenu> Build(const Options& o) {
	if (o.get == nullptr || !MC::MenuBarEnabled(o.get)) return {};
	Submenu app {"", {}};
	app.items.push_back(Row("Toggle Fullscreen", "f", kCmd | kCtrl, kFullscreen));
	app.items.push_back(Row("Performance Overlay", "p", kCmd, kOverlay));
	app.items.push_back(Row("Frame Rate in Window Title", "", 0, kTitleSpeed));
	if (MC::TrophyViewerItem(o.get)) app.items.push_back(Row("Trophies Viewer", "t", kCmd, kTrophies));
	app.items.push_back(Sep());
	app.items.push_back(Row(("Quit " + o.app_name).c_str(), "q", kCmd, kQuit));

	Submenu gfx {"Graphics", {}};
	const bool fx = MC::UpscaleUsable(o.get, o.psm), fg = MC::FrameGenUsable(o.psm);
	gfx.items.push_back(Row(fx ? "Upscaling (MetalFX)" : MC::kUpscaleGreyTitle, "", 0, 0, false));
	gfx.items.push_back(Row("Off (Game Upscaler)", "", 0, kScaleOff, fx));
	gfx.items.push_back(Row("MetalFX Spatial", "", 0, kScaleSpat, fx));
	gfx.items.push_back(Row("MetalFX Temporal", "", 0, kScaleTemp, fx));
	gfx.items.push_back(Sep());
	gfx.items.push_back(Row(fg ? "Frame Generation (MetalFX)" : MC::kFrameGenGreyTitle, "", 0, 0, false));
	gfx.items.push_back(Row("Off", "", 0, kFgOff, fg));
	gfx.items.push_back(Row("MetalFX Frame Interpolation (2x)", "", 0, kFgOn, fg));
	gfx.items.push_back(Sep());
	if (o.playroom) {
		gfx.items.push_back(Sep());
		gfx.items.push_back(Row("Render Resolution (applies at next launch)", "", 0, 0, false));
		for (int i = 0; i < 4 && i < static_cast<int>(o.render_labels.size()); i++)
			gfx.items.push_back(Row(o.render_labels[static_cast<size_t>(i)].c_str(), "", 0, kRenderFirst + i, o.render_usable));
		gfx.items.push_back(Sep());
		gfx.items.push_back(Row("Output Resolution", "", 0, 0, false));
	}
	gfx.items.push_back(Row("Reset Temporal & FrameGen History", "", 0, kResetFx));
	return {app, gfx};
}

// Tag of a scripted press (NPS5_MENU_TEST_SCRIPT item names), 0 = none.
inline long TagOfScriptItem(const std::string& item) {
	if (item == "overlay") return kOverlay;
	if (item == "scale_off") return kScaleOff;
	if (item == "scale_spatial") return kScaleSpat;
	if (item == "scale_temporal") return kScaleTemp;
	if (item == "fg_off") return kFgOff;
	if (item == "fg_on") return kFgOn;
	if (item == "reset") return kResetFx;
	if (item == "fullscreen") return kFullscreen;
	return 0;
}

} // namespace Keel::Host::Menu

#endif
