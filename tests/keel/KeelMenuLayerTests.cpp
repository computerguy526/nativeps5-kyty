// Keel menu model (menu.h) vs the rows macosMenu.cpp builds, and the Metal layer settings (layer.h) vs psm_device.mm SetLayer().
#include "keel/host/layer.h"
#include "keel/host/menu.h"

#include <cstdio>
#include <cstring>
#include <map>
#include <string>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

using namespace Keel::Host;
using namespace Keel::Host::Menu;

static std::map<std::string, std::string> g_env;
static const char* Get(const char* n) { auto i = g_env.find(n); return i == g_env.end() ? nullptr : i->second.c_str(); }

static const Item* Find(const Submenu& m, long tag) { for (auto& i : m.items) if (i.tag == tag) return &i; return nullptr; }

int main() {
	Options o; o.get = Get; o.app_name = "Astro";
	// menu bar off unless KYTY_MACOS_MENUBAR=1
	CHECK(Build(o).empty());
	g_env["KYTY_MACOS_MENUBAR"] = "0"; CHECK(Build(o).empty());
	g_env["KYTY_MACOS_MENUBAR"] = "1";
	auto m = Build(o);
	CHECK(m.size() == 2 && m[1].title == "Graphics");
	// app menu rows: titles, key equivalents, modifiers, tags exactly as macosMenu.cpp
	CHECK(m[0].items.size() == 5); // no trophies row
	CHECK(m[0].items[0] == (Item {"Toggle Fullscreen", "f", kCmd | kCtrl, kFullscreen, true, false}));
	CHECK(m[0].items[1] == (Item {"Performance Overlay", "p", kCmd, kOverlay, true, false}));
	CHECK(m[0].items[2].title == "Frame Rate in Window Title" && m[0].items[2].tag == kTitleSpeed && m[0].items[2].key.empty());
	CHECK(m[0].items[3].separator);
	CHECK(m[0].items[4] == (Item {"Quit Astro", "q", kCmd, kQuit, true, false}));
	// trophies row only with NPS5_TROPHIES=1
	g_env["NPS5_TROPHIES"] = "1";
	m = Build(o);
	CHECK(m[0].items.size() == 6 && Find(m[0], kTrophies) != nullptr && Find(m[0], kTrophies)->key == "t");
	g_env["NPS5_TROPHIES"] = "0";
	CHECK(Find(Build(o)[0], kTrophies) == nullptr);
	// Metal renderer: frame generation grey with its reason; upscaling grey unless a pass/mode is set
	m = Build(o);
	CHECK(Find(m[1], kFgOn) != nullptr && !Find(m[1], kFgOn)->enabled && !Find(m[1], kFgOff)->enabled);
	bool fg_reason = false, up_reason = false;
	for (auto& i : m[1].items) { fg_reason |= i.title == MC::kFrameGenGreyTitle; up_reason |= i.title == MC::kUpscaleGreyTitle; }
	CHECK(fg_reason && up_reason);
	CHECK(!Find(m[1], kScaleSpat)->enabled);
	g_env["KYTY_METALFX"] = "spatial";
	m = Build(o);
	CHECK(Find(m[1], kScaleSpat)->enabled && Find(m[1], kScaleTemp)->enabled && Find(m[1], kScaleOff)->enabled);
	g_env["KYTY_METALFX"] = "off";
	CHECK(!Build(o)[1].items.empty() && !Find(Build(o)[1], kScaleSpat)->enabled);
	g_env.erase("KYTY_METALFX"); g_env["KYTY_METALFX_PASS"] = "1";
	CHECK(Find(Build(o)[1], kScaleSpat)->enabled);
	// the Vulkan renderer: every row usable
	o.psm = false;
	m = Build(o);
	CHECK(Find(m[1], kFgOn)->enabled && Find(m[1], kScaleTemp)->enabled);
	o.psm = true;
	// the reset row is always last and enabled
	CHECK(Build(o)[1].items.back().tag == kResetFx && Build(o)[1].items.back().enabled);
	// render-size rows for the one title that has them
	o.playroom = true; o.render_usable = true; o.render_labels = {"720p", "900p", "1080p", "1440p"};
	m = Build(o);
	CHECK(Find(m[1], kRenderFirst) != nullptr && Find(m[1], kRenderFirst + 3)->title == "1440p" && Find(m[1], kRenderFirst + 1)->enabled);
	o.render_usable = false;
	CHECK(!Find(Build(o)[1], kRenderFirst)->enabled);
	// every clickable row has a unique, non-zero tag; headings have tag 0 and are disabled
	{
		std::map<long, int> seen;
		for (auto& sub : Build(o)) for (auto& i : sub.items) { if (i.separator) continue; if (i.tag == 0) CHECK(!i.enabled); else CHECK(++seen[i.tag] == 1); }
	}
	// script names map to tags
	CHECK(TagOfScriptItem("overlay") == kOverlay && TagOfScriptItem("fullscreen") == kFullscreen && TagOfScriptItem("reset") == kResetFx);
	CHECK(TagOfScriptItem("scale_temporal") == kScaleTemp && TagOfScriptItem("fg_on") == kFgOn && TagOfScriptItem("quit") == 0);
	for (const char* n : {"overlay", "scale_off", "scale_spatial", "scale_temporal", "fg_off", "fg_on", "reset", "fullscreen"})
		CHECK(TagOfScriptItem(n) != 0 && MC::KnownMenuItem(n));

	// ---- layer settings
	{
		auto s = MakeLayerSettings(1024, 576, 2.0, 2, nullptr, nullptr);
		CHECK(s.pixel_w == 2048 && s.pixel_h == 1152 && s.scale == 2.0 && s.drawables == 2 && !s.display_sync && s.bgra8 && s.framebuffer_only && s.drawable_timeout);
		s = MakeLayerSettings(1024, 576, 2.0, 3, nullptr, nullptr);
		CHECK(s.drawables == 3);                                    // paced: three
		s = MakeLayerSettings(1024, 576, 2.0, 3, nullptr, "2");
		CHECK(s.drawables == 2);                                    // NPS5_PSM_DRAWABLES wins
		s = MakeLayerSettings(1024, 576, 2.0, 2, nullptr, "3");
		CHECK(s.drawables == 3);
		s = MakeLayerSettings(1024, 576, 2.0, 2, nullptr, "7");
		CHECK(s.drawables == 3);
		s = MakeLayerSettings(1024, 576, 2.0, 3, nullptr, "x");
		CHECK(s.drawables == 2);
		s = MakeLayerSettings(1024, 576, 2.0, 2, "1", nullptr); CHECK(s.display_sync);
		s = MakeLayerSettings(1024, 576, 2.0, 2, "0", nullptr); CHECK(!s.display_sync);
		s = MakeLayerSettings(1024, 576, 2.0, 2, "", nullptr);  CHECK(!s.display_sync);
		s = MakeLayerSettings(1024.4, 575.6, 1.5, 2, nullptr, nullptr); CHECK(s.pixel_w == 1537 && s.pixel_h == 863);
		s = MakeLayerSettings(0, 0, 0, 2, nullptr, nullptr);          CHECK(s.pixel_w == 0 && s.scale == 1.0);
		int dummy = 0;
		const auto w = MakeHostWindow(&dummy, &dummy, MakeLayerSettings(800, 450, 2.0, 2, nullptr, nullptr), 120.0, true);
		CHECK(w.ns_window == &dummy && w.metal_layer == &dummy && w.pixel_w == 1600 && w.pixel_h == 900 && w.refresh_hz == 120.0 && w.adaptive);
	}
	std::printf(g_fail == 0 ? "KeelMenuLayerTests: ok\n" : "KeelMenuLayerTests: %d FAILED\n", g_fail);
	return g_fail == 0 ? 0 : 1;
}
