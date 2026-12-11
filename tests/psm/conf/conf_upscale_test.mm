// psmetal conformance: KYTY_METALFX=spatial in place of a title's own upscale pass (psm_upscale.h): here the test
// program ps_upscale, which binds what such a pass binds and draws green. Own process: the words are read once.
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_case.h"

#import <AppKit/AppKit.h>

#include <cstdlib>
using namespace Conf;

static const bool g_env = [] {
	setenv("KYTY_METALFX", "spatial", 1);
	setenv("KYTY_METALFX_PASS", "78763e11c67e87f0:1019", 1);
	return true;
}();

static Image Pass(uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h, const char* name) {
	// The scene: grey on the left, white on the right.
	std::vector<uint32_t> px(size_t {in_w} * in_h);
	for (size_t i = 0; i < px.size(); i++) px[i] = i % in_w < in_w / 2 ? 0xff404040u : 0xffffffffu;
	const uint64_t scene = Upload(px.data(), px.size() * 4, 65536), motion = Alloc(size_t {in_w} * in_h * 4, 65536);
	uint32_t       constants[16] {};
	constants[4] = out_w, constants[5] = out_h, constants[6] = in_w, constants[7] = in_h, constants[11] = 1, constants[13] = 1;
	const uint64_t cb = Upload(constants, sizeof(constants), 256);
	const auto     t  = NewTarget(out_w, out_h, Rgba16F);
	Cmd            c  = Begin(t);
	c.Vs(CONF_VS(vs_full), W({0.0f}));
	c.Ps(CONF_PS(ps_upscale), Words({W(BufferSharp(cb, 16, 4, F32x4_FLOAT)), W(TextureSharp(motion, in_w, in_h, F8888_UNORM, 0)),
	                                 W(TextureSharp(scene, in_w, in_h, F8888_UNORM, 0)), W(SamplerSharp(false))}));
	c.DrawAuto(3);
	return Render(c, t, name);
}

// The scene, scaled: not the pass's own green.
PSM_TEST(upscale_spatial_replaces_the_pass) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	PSM_CHECK(g_env);
	const auto img = Pass(128, 72, 256, 144, "upscale_spatial");
	if (NearPixel(img.At(40, 70), {{0, 1, 0, 1}}, 0.01f)) { // this GPU has no MetalFX: the pass itself
		PsmTest::Skipped() = true;
		return;
	}
	EXPECT_RECT(img, 8, 8, 110, 136, {{0.251f, 0.251f, 0.251f, 1}}, 0.02f);
	EXPECT_RECT(img, 146, 8, 248, 136, {{1, 1, 1, 1}}, 0.02f);
}

// No real upscale (a loading screen's 1:1 pass): the pass draws.
PSM_TEST(upscale_leaves_other_sizes_alone) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	EXPECT_ALL(Pass(128, 72, 128, 72, "upscale_same_size"), {{0, 1, 0, 1}});
}

// The menu's entries, while the game runs: off, the pass draws; on again, MetalFX does. From the next frame on.
PSM_TEST(upscale_follows_the_menu) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const auto set   = reinterpret_cast<void (*)(uint8_t)>(Symbol("_ZN4Libs8Graphics7MetalFx14SetUpscaleModeENS1_4ModeE"));
	const auto get   = reinterpret_cast<uint8_t (*)()>(Symbol("_ZN4Libs8Graphics7MetalFx14GetUpscaleModeEv"));
	const auto frame = reinterpret_cast<void (*)()>(Symbol("_ZN4Libs8Graphics3Psm7Upscale8FrameEndEv"));
	PSM_CHECK(set != nullptr && get != nullptr && frame != nullptr);
	if (set == nullptr || get == nullptr || frame == nullptr) return;
	const auto scaled = [](const Image& img) { return !NearPixel(img.At(40, 70), {{0, 1, 0, 1}}, 0.01f); };
	PSM_EQ(get(), 1);
	if (!scaled(Pass(128, 72, 256, 144, nullptr))) { // this GPU has no MetalFX
		PsmTest::Skipped() = true;
		return;
	}
	set(0);
	PSM_EQ(get(), 0);
	frame();
	EXPECT_ALL(Pass(128, 72, 256, 144, nullptr), {{0, 1, 0, 1}});
	set(1);
	frame();
	PSM_CHECK(scaled(Pass(128, 72, 256, 144, nullptr)));
	PSM_EQ(get(), 1);
}

// The same by the menu bar's own entries, as a person picks them.
PSM_TEST(upscale_menu_bar) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const auto init  = reinterpret_cast<void (*)(void*)>(Symbol("_ZN4Libs8Graphics13MacosMenuInitEP10SDL_Window"));
	const auto get   = reinterpret_cast<uint8_t (*)()>(Symbol("_ZN4Libs8Graphics7MetalFx14GetUpscaleModeEv"));
	const auto frame = reinterpret_cast<void (*)()>(Symbol("_ZN4Libs8Graphics3Psm7Upscale8FrameEndEv"));
	PSM_CHECK(init != nullptr && get != nullptr && frame != nullptr);
	if (init == nullptr || get == nullptr || frame == nullptr) return;
	const auto scaled = [](const Image& img) { return !NearPixel(img.At(40, 70), {{0, 1, 0, 1}}, 0.01f); };
	if (!scaled(Pass(128, 72, 256, 144, nullptr))) { // this GPU has no MetalFX
		PsmTest::Skipped() = true;
		return;
	}
	setenv("NPS5_TITLE_RUN", "1", 1); // (nothing saved is read or written)
	unsetenv("KYTY_MACOS_MENUBAR");   // (NPS5_PSM_PLAY has set it)
	// (the menu is the main thread's, which waits in its run loop; the frames are this one's)
	const auto on_main = [](auto&& what) {
		__block bool ok = false;
		dispatch_sync(dispatch_get_main_queue(), ^{ ok = what([NSApplication sharedApplication]); });
		return ok;
	};
	PSM_CHECK(on_main([&](NSApplication* app) {
		NSMenu* before = app.mainMenu;
		init(nullptr);
		return app.mainMenu == before; // the application keeps its own menu ...
	}));
	setenv("KYTY_MACOS_MENUBAR", "1", 1); // ... without this word
	const auto pick = [&](NSString* title) {
		const bool done = on_main([&](NSApplication* app) {
			init(nullptr);
			for (NSMenuItem* top in app.mainMenu.itemArray) {
				if (NSMenuItem* item = [top.submenu itemWithTitle:title]; item != nil && item.target != nil) {
					reinterpret_cast<void (*)(id, SEL, id)>([item.target methodForSelector:item.action])(item.target, item.action, item);
					return true;
				}
			}
			return false;
		});
		frame();
		return done;
	};
	PSM_CHECK(pick(@"Off (Game Upscaler)"));
	PSM_EQ(get(), 0);
	EXPECT_ALL(Pass(128, 72, 256, 144, nullptr), {{0, 1, 0, 1}});
	PSM_CHECK(pick(@"MetalFX Spatial"));
	PSM_EQ(get(), 1);
	PSM_CHECK(scaled(Pass(128, 72, 256, 144, nullptr)));
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
