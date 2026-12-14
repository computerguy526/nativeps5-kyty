#include "graphics/presentation/window/macosMenu.h"

#include "graphics/host_gpu/renderer/metalfx.h"
#include "graphics/presentation/performanceOverlay.h"
#include "graphics/presentation/window/macosMenuConfig.h"
#include "graphics/presentation/window/windowTitle.h"
#include "keel/host.h"
#include "keel/host/menu.h"

#include <SDL3/SDL.h>
#include <string>

#if defined(__APPLE__)
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <string>
#endif

namespace Libs::LibNpTrophy2 {
bool OpenViewer(std::string* error); // libs/libTrophy.cpp
}

namespace Libs::Graphics {

#if defined(__APPLE__)

namespace {

using IdFn        = void* (*)(void*, SEL);
using IdIdFn      = void* (*)(void*, SEL, void*);
using IdStrFn     = void* (*)(void*, SEL, const char*);
using IdInitFn    = void* (*)(void*, SEL, void*, SEL, void*);
using VoidIdFn    = void (*)(void*, SEL, void*);
using VoidBoolFn  = void (*)(void*, SEL, signed char);
using VoidLongFn  = void (*)(void*, SEL, long);
using VoidUlongFn = void (*)(void*, SEL, unsigned long);
using LongFn      = long (*)(void*, SEL);

constexpr unsigned long kCmdMask  = 1ul << 20u; // NSEventModifierFlagCommand
constexpr unsigned long kCtrlMask = 1ul << 18u; // NSEventModifierFlagControl

enum MenuTag : long {
	kQuit        = 1,
	kFullscreen  = 3,
	kOverlay     = 4,
	kTrophies    = 5,
	kTitleSpeed  = 6,
	kScaleOff    = 10,
	kScaleSpat   = 11,
	kScaleTemp   = 12,
	kFgOff       = 20,
	kFgOn        = 21,
	kResetFx     = 30,
	kRenderFirst = 50, // Playroom render sizes: kRenderFirst + index
};

struct MenuItems {
	SDL_Window* window     = nullptr;
	void*       target     = nullptr;
	void*       speed      = nullptr;
	void*       scale_off  = nullptr;
	void*       scale_spat = nullptr;
	void*       scale_temp = nullptr;
	void*       fg_off     = nullptr;
	void*       fg_on      = nullptr;
	bool        fg_ok      = true;
	bool        fx_usable  = true; // MetalFX rows can do something with this renderer and title
	// Astro's Playroom: the render size of the scene, applied at the next launch
	// (patch.render_scale)
	void* render_items[4] = {};
	int   render_index    = 0;
	bool  render_usable   = false;
};

MenuItems& State() {
	static MenuItems s;
	return s;
}

void* NsString(const char* text) {
	void* cls = objc_getClass("NSString");
	if (cls == nullptr) {
		return nullptr;
	}
	return reinterpret_cast<IdStrFn>(objc_msgSend)(cls, sel_registerName("stringWithUTF8String:"),
	                                               text != nullptr ? text : "");
}

void* NewObj(const char* class_name) {
	void* cls = objc_getClass(class_name);
	if (cls == nullptr) {
		return nullptr;
	}
	void* obj = reinterpret_cast<IdFn>(objc_msgSend)(cls, sel_registerName("alloc"));
	return obj != nullptr ? reinterpret_cast<IdFn>(objc_msgSend)(obj, sel_registerName("init"))
	                      : nullptr;
}

void* AddItem(void* menu, const char* title, const char* key, unsigned long mods, long tag,
              void* target, bool enabled = true) {
	void* cls  = objc_getClass("NSMenuItem");
	void* item = reinterpret_cast<IdFn>(objc_msgSend)(cls, sel_registerName("alloc"));
	item       = reinterpret_cast<IdInitFn>(objc_msgSend)(
	    item, sel_registerName("initWithTitle:action:keyEquivalent:"), NsString(title),
	    enabled ? sel_registerName("kytyMenuAction:") : nullptr, NsString(key));
	if (item == nullptr) {
		return nullptr;
	}
	if (mods != 0) {
		reinterpret_cast<VoidUlongFn>(objc_msgSend)(
		    item, sel_registerName("setKeyEquivalentModifierMask:"), mods);
	}
	reinterpret_cast<VoidLongFn>(objc_msgSend)(item, sel_registerName("setTag:"), tag);
	if (enabled && target != nullptr) {
		reinterpret_cast<VoidIdFn>(objc_msgSend)(item, sel_registerName("setTarget:"), target);
	}
	reinterpret_cast<VoidBoolFn>(objc_msgSend)(item, sel_registerName("setEnabled:"),
	                                           enabled ? 1 : 0);
	reinterpret_cast<VoidIdFn>(objc_msgSend)(menu, sel_registerName("addItem:"), item);
	return item;
}

void AddSeparator(void* menu) {
	void* cls = objc_getClass("NSMenuItem");
	void* sep = reinterpret_cast<IdFn>(objc_msgSend)(cls, sel_registerName("separatorItem"));
	if (sep != nullptr) {
		reinterpret_cast<VoidIdFn>(objc_msgSend)(menu, sel_registerName("addItem:"), sep);
	}
}

// Astro's Playroom (PPSA01325): its render size is the title's own patch (render_scale in the
// game's settings file).
constexpr const char* kPlayroomRenderKeys[]   = {"native", "p1440", "p1080", "p720"};
constexpr const char* kPlayroomRenderLabels[] = {"Native 4K (3840x2160)", "1440p (2560x1440)",
                                                 "1080p (1920x1080)", "720p (1280x720)"};

bool IsPlayroomTitle() {
	const char* title_id = std::getenv("NPS5_TITLE_ID");
	return title_id != nullptr && std::strcmp(title_id, "PPSA01325") == 0;
}

const char* EnvLookup(const char* name) {
	return std::getenv(name);
}

std::string GameSettingsFile() {
	return MenuConfig::GameSettingsFile(EnvLookup);
}

std::string ReadTextFile(const std::string& path) {
	std::string text;
	if (std::FILE* f = path.empty() ? nullptr : std::fopen(path.c_str(), "r"); f != nullptr) {
		char   buf[4096];
		size_t n = 0;
		while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) {
			text.append(buf, n);
		}
		std::fclose(f);
	}
	return text;
}

int ReadPlayroomRender() {
	return MenuConfig::ParseRenderChoice(ReadTextFile(GameSettingsFile()), kPlayroomRenderKeys, 4);
}

bool WritePlayroomRender(int index) {
	const std::string path = GameSettingsFile();
	if (path.empty()) {
		return false;
	}
	return MenuConfig::WriteFileReplacing(
	    path, MenuConfig::WithRenderChoice(ReadTextFile(path), kPlayroomRenderKeys[index]));
}

void SetChecked(void* item, bool checked) {
	if (item != nullptr) {
		reinterpret_cast<VoidLongFn>(objc_msgSend)(item, sel_registerName("setState:"),
		                                           checked ? 1L : 0L);
	}
}

void SaveInteractiveMenuConfig() {
	if (!MenuConfig::SavedConfigAllowed(EnvLookup)) {
		return;
	}
	const char*       data_dir = std::getenv("PS4RECOMP_DATA_DIR");
	const std::string dir      = std::string(data_dir) + "/settings";
	void*             fm = reinterpret_cast<IdFn>(objc_msgSend)(objc_getClass("NSFileManager"),
	                                                            sel_registerName("defaultManager"));
	if (fm != nullptr) {
		using MkdirFn = signed char (*)(void*, SEL, void*, signed char, void*, void**);
		reinterpret_cast<MkdirFn>(objc_msgSend)(
		    fm,
		    sel_registerName("createDirectoryAtPath:withIntermediateDirectories:attributes:error:"),
		    NsString(dir.c_str()), 1, nullptr, nullptr);
	}
	const std::string path = dir + "/metalfx_menu.cfg";
	if (std::FILE* f = std::fopen(path.c_str(), "w"); f != nullptr) {
		const auto mode = MetalFx::GetUpscaleMode();
		const auto up   = mode == MetalFx::Mode::Temporal  ? MenuConfig::Upscale::Temporal
		                  : mode == MetalFx::Mode::Spatial ? MenuConfig::Upscale::Spatial
		                                                   : MenuConfig::Upscale::Off;
		const auto text = MenuConfig::FormatSaved(up, MetalFx::FrameGenEnabled());
		std::fputs(text.c_str(), f);
		std::fclose(f);
	}
}

void RunMenuAction(long tag) {
	auto& s = State();
	// A grey row does nothing, however it is pressed (a script too).
	if (((tag == kFgOff || tag == kFgOn) && !s.fg_ok) ||
	    ((tag == kScaleOff || tag == kScaleSpat || tag == kScaleTemp) && !s.fx_usable)) {
		std::fprintf(stderr, "[menu] row %ld is grey in this renderer: nothing done\n", tag);
		return;
	}
	if (tag >= kRenderFirst && tag < kRenderFirst + 4) {
		if (WritePlayroomRender(static_cast<int>(tag - kRenderFirst))) {
			s.render_index = static_cast<int>(tag - kRenderFirst);
			MacosMenuSync();
		}
		return;
	}
	switch (tag) {
		case kQuit: {
			SDL_Event quit {};
			quit.type = SDL_EVENT_QUIT;
			SDL_PushEvent(&quit);
			break;
		}
		case kFullscreen:
			if (s.window != nullptr) {
				const auto flags = static_cast<uint32_t>(SDL_GetWindowFlags(s.window));
				SDL_SetWindowFullscreen(s.window, (flags & SDL_WINDOW_FULLSCREEN) == 0u);
			}
			break;
		case kOverlay: TogglePerformanceOverlay(); break;
		case kTitleSpeed:
			WindowTitle::SpeedShown() = !WindowTitle::SpeedShown();
			MacosMenuSync();
			break;
		case kTrophies: {
			std::string error;
			if (!LibNpTrophy2::OpenViewer(&error)) {
				SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_INFORMATION, "Trophies Viewer",
				                         error.c_str(), s.window);
			}
			break;
		}
		case kScaleOff:
			MetalFx::SetUpscaleMode(MetalFx::Mode::Off);
			SaveInteractiveMenuConfig();
			MacosMenuSync();
			break;
		case kScaleSpat:
			MetalFx::SetUpscaleMode(MetalFx::Mode::Spatial);
			SaveInteractiveMenuConfig();
			MacosMenuSync();
			break;
		case kScaleTemp:
			MetalFx::SetUpscaleMode(MetalFx::Mode::Temporal);
			SaveInteractiveMenuConfig();
			MacosMenuSync();
			break;
		case kFgOff:
			MetalFx::SetFrameGenEnabled(false);
			SaveInteractiveMenuConfig();
			MacosMenuSync();
			break;
		case kFgOn:
			MetalFx::SetFrameGenEnabled(true);
			SaveInteractiveMenuConfig();
			MacosMenuSync();
			break;
		case kResetFx: MetalFx::ResetHistory(); break;
		default: break;
	}
}

void HandleMenuAction(id /*self*/, SEL /*_cmd*/, id sender) {
	if (sender == nullptr) {
		return;
	}
	RunMenuAction(reinterpret_cast<LongFn>(objc_msgSend)(sender, sel_registerName("tag")));
}

// NPS5_MENU_TEST_SCRIPT (macosMenuConfig.h; automated checks only): the rows pressed by a script, on the main thread, with a log line.
void StartMenuScript() {
	const char* text = std::getenv("NPS5_MENU_TEST_SCRIPT");
	if (text == nullptr || text[0] == '\0') {
		return;
	}
	const auto script = MenuConfig::ParseMenuScript(text);
	std::fprintf(stderr, "[menu] test script: %zu presses, %u bad entries\n", script.presses.size(), script.bad);
	const auto t0 = std::chrono::steady_clock::now();
	for (const auto& press: script.presses) {
		const long tag = press.item == "overlay"          ? kOverlay
		                 : press.item == "scale_off"      ? kScaleOff
		                 : press.item == "scale_spatial"  ? kScaleSpat
		                 : press.item == "scale_temporal" ? kScaleTemp
		                 : press.item == "fg_off"         ? kFgOff
		                 : press.item == "fg_on"          ? kFgOn
		                 : press.item == "reset"          ? kResetFx
		                                                  : kFullscreen;
		const auto item = press.item;
		const auto at   = t0 + std::chrono::milliseconds(press.at_ms);
		auto*      block_state = new std::pair<long, std::string>(tag, item);
		dispatch_after(dispatch_time(DISPATCH_TIME_NOW, std::chrono::duration_cast<std::chrono::nanoseconds>(at - t0).count()),
		               dispatch_get_main_queue(), ^{
			               const auto mode_before = static_cast<int>(MetalFx::GetUpscaleMode());
			               std::fprintf(stderr, "[menu] test script: press %s (upscale mode %d, overlay %d)\n", block_state->second.c_str(),
			                            mode_before, PerformanceOverlayEnabled() ? 1 : 0);
			               RunMenuAction(block_state->first);
			               std::fprintf(stderr, "[menu] test script: after %s: upscale mode %d, overlay %d\n", block_state->second.c_str(),
			                            static_cast<int>(MetalFx::GetUpscaleMode()), PerformanceOverlayEnabled() ? 1 : 0);
			               delete block_state;
		               });
	}
}

void LoadInteractiveMenuConfig() {
	if (MenuConfig::UnderNps5Run(EnvLookup)) {
		std::printf("MetalFX menu: saved choices not loaded (nps5 run); the environment decides\n");
		return;
	}
	const char* data_dir = std::getenv("PS4RECOMP_DATA_DIR");
	if (data_dir == nullptr || data_dir[0] == '\0') {
		return;
	}
	const std::string path = std::string(data_dir) + "/settings/metalfx_menu.cfg";
	std::FILE*        f    = std::fopen(path.c_str(), "r");
	if (f == nullptr) {
		return;
	}
	std::string text;
	char        chunk[256];
	while (std::fgets(chunk, sizeof(chunk), f) != nullptr) {
		text += chunk;
	}
	std::fclose(f);
	const bool env_upscale   = std::getenv("KYTY_METALFX") != nullptr;
	const bool env_frame_gen = std::getenv("KYTY_METALFX_FG") != nullptr;
	const auto saved         = MenuConfig::ParseSaved(text.c_str(), env_upscale, env_frame_gen);
	if (saved.upscale != MenuConfig::Upscale::Unset) {
		MetalFx::SetUpscaleMode(
		    saved.upscale == MenuConfig::Upscale::Temporal  ? MetalFx::Mode::Temporal
		    : saved.upscale == MenuConfig::Upscale::Spatial ? MetalFx::Mode::Spatial
		                                                    : MetalFx::Mode::Off);
	}
	if (saved.frame_gen >= 0) {
		MetalFx::SetFrameGenEnabled(saved.frame_gen != 0);
	}
	std::printf("MetalFX menu: loaded %s: upscale=%s framegen=%s%s%s\n", path.c_str(),
	            saved.upscale == MenuConfig::Upscale::Unset      ? "-"
	            : saved.upscale == MenuConfig::Upscale::Temporal ? "temporal"
	            : saved.upscale == MenuConfig::Upscale::Spatial  ? "spatial"
	                                                             : "off",
	            saved.frame_gen < 0    ? "-"
	            : saved.frame_gen != 0 ? "on"
	                                   : "off",
	            env_upscale ? " (KYTY_METALFX kept from the environment)" : "",
	            env_frame_gen ? " (KYTY_METALFX_FG kept from the environment)" : "");
	std::fflush(stdout);
}

// KEEL_HOST=1: the same two menus from the model of keel/host/menu.h (tested in tests/keel/KeelMenuLayerTests.cpp); the AppKit
// calls and the action target stay the ones above. Returns the Graphics menu and fills the item handles by tag.
void* BuildKeelMenus(MenuItems& s, void* app_mi, const std::string& app_name) {
#if defined(KYTY_PSM)
	constexpr bool kPsm = true;
#else
	constexpr bool kPsm = false;
#endif
	Keel::Host::Menu::Options mo;
	mo.get      = EnvLookup;
	mo.psm      = kPsm;
	mo.app_name = app_name;
	mo.playroom = IsPlayroomTitle();
	if (mo.playroom) {
		const bool env_set = std::getenv("NPS5_PLAYROOM_RENDER") != nullptr;
		s.render_index     = ReadPlayroomRender();
		s.render_usable    = !env_set && !GameSettingsFile().empty();
		mo.render_usable   = s.render_usable;
		for (const char* label: kPlayroomRenderLabels) {
			mo.render_labels.emplace_back(label);
		}
	}
	const auto model = Keel::Host::Menu::Build(mo);
	if (model.size() != 2) {
		return nullptr;
	}
	s.fx_usable = MenuConfig::UpscaleUsable(EnvLookup, kPsm);
	s.fg_ok     = MenuConfig::FrameGenUsable(kPsm);
	void* menus[2] = {NewObj("NSMenu"), nullptr};
	void* gfx = reinterpret_cast<IdFn>(objc_msgSend)(objc_getClass("NSMenu"), sel_registerName("alloc"));
	gfx = reinterpret_cast<IdIdFn>(objc_msgSend)(gfx, sel_registerName("initWithTitle:"), NsString(model[1].title.c_str()));
	reinterpret_cast<VoidBoolFn>(objc_msgSend)(gfx, sel_registerName("setAutoenablesItems:"), 0);
	menus[1] = gfx;
	for (int m = 0; m < 2; m++) {
		for (const auto& it: model[static_cast<size_t>(m)].items) {
			if (it.separator) {
				AddSeparator(menus[m]);
				continue;
			}
			const bool clickable = it.tag != 0;
			void* item = AddItem(menus[m], it.title.c_str(), it.key.c_str(), it.mods, it.tag, clickable ? s.target : nullptr,
			                     clickable && it.enabled);
			using namespace Keel::Host::Menu;
			if (it.tag == kTitleSpeed) s.speed = item;
			else if (it.tag == kScaleOff) s.scale_off = item;
			else if (it.tag == kScaleSpat) s.scale_spat = item;
			else if (it.tag == kScaleTemp) s.scale_temp = item;
			else if (it.tag == kFgOff) s.fg_off = item;
			else if (it.tag == kFgOn) s.fg_on = item;
			else if (it.tag >= kRenderFirst && it.tag < kRenderFirst + 4) s.render_items[it.tag - kRenderFirst] = item;
		}
	}
	reinterpret_cast<VoidIdFn>(objc_msgSend)(app_mi, sel_registerName("setSubmenu:"), menus[0]);
	return gfx;
}

} // namespace

void MacosMenuInit(SDL_Window* window) {
	if (!MenuConfig::MenuBarEnabled(EnvLookup)) {
		return; // KYTY_MACOS_MENUBAR=1 turns the menu bar on; the application keeps its own menu
		        // otherwise
	}
	auto& s  = State();
	s.window = window;

	LoadInteractiveMenuConfig();

	void* ns_app_cls = objc_getClass("NSApplication");
	void* app = ns_app_cls != nullptr ? reinterpret_cast<IdFn>(objc_msgSend)(
	                                        ns_app_cls, sel_registerName("sharedApplication"))
	                                  : nullptr;
	if (app == nullptr) {
		return;
	}

	Class target_cls = objc_lookUpClass("KytyMenuTarget");
	if (target_cls == nullptr) {
		target_cls = objc_allocateClassPair(objc_getClass("NSObject"), "KytyMenuTarget", 0);
		if (target_cls != nullptr) {
			class_addMethod(target_cls, sel_registerName("kytyMenuAction:"),
			                reinterpret_cast<IMP>(HandleMenuAction), "v@:@");
			objc_registerClassPair(target_cls);
		}
	}
	if (target_cls == nullptr) {
		return;
	}
	if (s.target == nullptr) {
		void* inst = reinterpret_cast<IdFn>(objc_msgSend)(reinterpret_cast<void*>(target_cls),
		                                                  sel_registerName("alloc"));
		s.target   = reinterpret_cast<IdFn>(objc_msgSend)(inst, sel_registerName("init"));
	}

	const char* title_env = std::getenv("NPS5_WINDOW_TITLE_NAME");
	std::string app_name  = (title_env != nullptr && title_env[0] != '\0') ? title_env : "Game";
	if (app_name == "Game") {
		void* pi = reinterpret_cast<IdFn>(objc_msgSend)(objc_getClass("NSProcessInfo"),
		                                                sel_registerName("processInfo"));
		if (pi != nullptr) {
			void* n     = reinterpret_cast<IdFn>(objc_msgSend)(pi, sel_registerName("processName"));
			using StrFn = const char* (*)(void*, SEL);
			const char* u =
			    n != nullptr
			        ? reinterpret_cast<StrFn>(objc_msgSend)(n, sel_registerName("UTF8String"))
			        : nullptr;
			if (u != nullptr && u[0] != '\0') {
				app_name = u;
			}
		}
	}

	void* menubar = NewObj("NSMenu");
	void* app_mi  = NewObj("NSMenuItem");
	void* gfx_mi  = NewObj("NSMenuItem");
	if (menubar == nullptr || app_mi == nullptr || gfx_mi == nullptr) {
		return;
	}
	reinterpret_cast<VoidIdFn>(objc_msgSend)(menubar, sel_registerName("addItem:"), app_mi);
	reinterpret_cast<VoidIdFn>(objc_msgSend)(menubar, sel_registerName("addItem:"), gfx_mi);

	void* gfx_menu = nullptr;
	if (Keel::Host::Selected() == Keel::Host::Impl::Keel) {
		gfx_menu = BuildKeelMenus(s, app_mi, app_name);
	}
	if (gfx_menu == nullptr) {
		// App menu
		void* app_menu = NewObj("NSMenu");
		AddItem(app_menu, "Toggle Fullscreen", "f", kCmdMask | kCtrlMask, kFullscreen, s.target);
		AddItem(app_menu, "Performance Overlay", "p", kCmdMask, kOverlay, s.target);
		s.speed = AddItem(app_menu, "Frame Rate in Window Title", "", 0, kTitleSpeed, s.target);
		if (MenuConfig::TrophyViewerItem(EnvLookup)) {
			AddItem(app_menu, "Trophies Viewer", "t", kCmdMask, kTrophies, s.target);
		}
		AddSeparator(app_menu);
		const std::string quit_title = "Quit " + app_name;
		AddItem(app_menu, quit_title.c_str(), "q", kCmdMask, kQuit, s.target);
		reinterpret_cast<VoidIdFn>(objc_msgSend)(app_mi, sel_registerName("setSubmenu:"), app_menu);

		// Graphics / MetalFX menu
		gfx_menu =
		    reinterpret_cast<IdFn>(objc_msgSend)(objc_getClass("NSMenu"), sel_registerName("alloc"));
		gfx_menu = reinterpret_cast<IdIdFn>(objc_msgSend)(gfx_menu, sel_registerName("initWithTitle:"),
		                                                  NsString("Graphics"));
		reinterpret_cast<VoidBoolFn>(objc_msgSend)(gfx_menu, sel_registerName("setAutoenablesItems:"),
		                                           0);
	#if defined(KYTY_PSM)
		constexpr bool kPsm = true; // the Metal renderer: rows that cannot work there are grey, with the reason
	#else
		constexpr bool kPsm = false;
	#endif
		s.fx_usable            = MenuConfig::UpscaleUsable(EnvLookup, kPsm);
		const bool fg_usable   = MenuConfig::FrameGenUsable(kPsm);
		AddItem(gfx_menu, s.fx_usable ? "Upscaling (MetalFX)" : MenuConfig::kUpscaleGreyTitle, "", 0, 0, nullptr, false);
		s.scale_off  = AddItem(gfx_menu, "Off (Game Upscaler)", "", 0, kScaleOff, s.target, s.fx_usable);
		s.scale_spat = AddItem(gfx_menu, "MetalFX Spatial", "", 0, kScaleSpat, s.target, s.fx_usable);
		s.scale_temp = AddItem(gfx_menu, "MetalFX Temporal", "", 0, kScaleTemp, s.target, s.fx_usable);
		AddSeparator(gfx_menu);
		AddItem(gfx_menu, fg_usable ? "Frame Generation (MetalFX)" : MenuConfig::kFrameGenGreyTitle, "", 0, 0, nullptr, false);
		s.fg_off = AddItem(gfx_menu, "Off", "", 0, kFgOff, s.target, fg_usable);
		s.fg_on  = AddItem(gfx_menu, "MetalFX Frame Interpolation (2x)", "", 0, kFgOn, s.target, fg_usable);
		s.fg_ok  = fg_usable;
		AddSeparator(gfx_menu);
		if (IsPlayroomTitle()) {
			const bool env_set = std::getenv("NPS5_PLAYROOM_RENDER") != nullptr;
			s.render_index     = ReadPlayroomRender();
			s.render_usable    = !env_set && !GameSettingsFile().empty();
			AddSeparator(gfx_menu);
			AddItem(gfx_menu, "Render Resolution (applies at next launch)", "", 0, 0, nullptr, false);
			for (int i = 0; i < 4; i++) {
				s.render_items[i] = AddItem(gfx_menu, kPlayroomRenderLabels[i], "", 0, kRenderFirst + i,
				                            s.target, s.render_usable);
			}
			AddSeparator(gfx_menu);
			AddItem(gfx_menu, "Output Resolution", "", 0, 0, nullptr, false);
		}
		AddItem(gfx_menu, "Reset Temporal & FrameGen History", "", 0, kResetFx, s.target);

	}
	reinterpret_cast<VoidIdFn>(objc_msgSend)(gfx_mi, sel_registerName("setSubmenu:"), gfx_menu);

	reinterpret_cast<VoidIdFn>(objc_msgSend)(app, sel_registerName("setMainMenu:"), menubar);
	MacosMenuSync();
}

void MacosMenuStartScript() {
	static bool started = false;
	if (!started) {
		started = true;
		StartMenuScript(); // the first press is at its time after this call: the scenery runtime's start, the first picture
	}
}

void MacosMenuSync() {
	auto&      s    = State();
	const auto mode = MetalFx::GetUpscaleMode();
	const bool fg   = MetalFx::FrameGenEnabled();
	SetChecked(s.speed, WindowTitle::SpeedShown());
	// A grey row is never ticked: it would say something that is not so.
	SetChecked(s.scale_off, s.fx_usable && mode == MetalFx::Mode::Off);
	SetChecked(s.scale_spat, s.fx_usable && mode == MetalFx::Mode::Spatial);
	SetChecked(s.scale_temp, s.fx_usable && mode == MetalFx::Mode::Temporal);
	SetChecked(s.fg_off, s.fg_ok && !fg);
	SetChecked(s.fg_on, s.fg_ok && fg);
	for (int i = 0; i < 4; i++) {
		if (s.render_items[i] != nullptr) {
			SetChecked(s.render_items[i], i == s.render_index);
		}
	}
}

void MacosMenuShutdown() {
	auto& s  = State();
	s.window = nullptr;
}

#else

void MacosMenuInit(SDL_Window*) {}
void MacosMenuSync() {}
void MacosMenuShutdown() {}
void MacosMenuStartScript() {}

#endif

} // namespace Libs::Graphics
