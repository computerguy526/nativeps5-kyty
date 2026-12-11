// psm-src: src/graphics/psm/psm_messages.mm
// psm-flags: -framework AppKit
// The settings keys' messages (psm_messages.h): the layers of a view. No window, no GPU.

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_messages.h"
#include "libs/dialog.h"
#include "psm_test.h"

#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace Libs::Graphics {
bool PerformanceOverlayEnabled() noexcept;
void TogglePerformanceOverlay() noexcept;
void TogglePerformanceOverlayDetails() noexcept;
void NotifyTrophyUnlocked(std::string_view name, int32_t grade, std::span<const std::byte> icon);
} // namespace Libs::Graphics
namespace Libs::Graphics { // what the messages ask for (sceneSkip.cpp, psm_seam.mm)
namespace SceneSkip {
bool   KeysEnabled() noexcept { return false; }
bool   PhysKeyEnabled() noexcept { return false; }
bool   PatchKeyEnabled() noexcept { return false; }
bool   ToastWanted() noexcept { return false; }
bool   ToastView(char*, size_t, char*, size_t, float&) { return false; }
bool   PanelWanted() noexcept { return false; }
size_t PanelView(PanelText*, size_t, float&) { return 0; }
} // namespace SceneSkip
namespace Psm {
CAMetalLayer* Layer() noexcept { return nil; }
Counters&     GetCounters() noexcept {
	static Counters counters;
	return counters;
}
} // namespace Psm
} // namespace Libs::Graphics
namespace Libs::Dialog::SystemDialog { // libs/dialog.cpp
static bool         g_open = false;
static HostSnapshot g_dialog {};
bool GetHostSnapshot(HostSnapshot* snapshot) {
	*snapshot = g_dialog;
	return g_open;
}
void SetVisibilityCallback(void (*)()) {}
bool HostClose(uint64_t generation) {
	return generation == g_dialog.generation && std::exchange(g_open, false);
}
} // namespace Libs::Dialog::SystemDialog

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;

namespace {

CALayer* Root() {
	auto* root   = [CALayer layer];
	root.bounds  = CGRectMake(0, 0, 1280, 720);
	auto* other  = [CALayer layer]; // somebody else's
	other.name   = @"other";
	[root addSublayer:other];
	return root;
}
NSString* TextOf(CALayer* box, NSUInteger line) {
	return [static_cast<NSAttributedString*>(static_cast<CATextLayer*>(box.sublayers[line]).string) string];
}

} // namespace

PSM_TEST(a_toast_shows_and_goes) {
	auto*          root = Root();
	Messages::View view;
	std::strcpy(view.toast[0], "Flowers: off");
	std::strcpy(view.toast[1], "18 shader pairs");
	view.toast_alpha = 0.5f;
	Messages::Show(root, view);
	PSM_EQ(root.sublayers.count, NSUInteger {2});
	auto* box = root.sublayers[1];
	PSM_EQ(box.sublayers.count, NSUInteger {2});
	PSM_CHECK([TextOf(box, 0) isEqualToString:@"Flowers: off"]);
	PSM_NEAR(box.opacity, 0.5, 1e-6);
	const auto r = box.frame; // at the top, in the middle, inside
	PSM_NEAR(CGRectGetMidX(r), 640.0, 1.0);
	PSM_CHECK(CGRectGetMaxY(r) < 720 && CGRectGetMaxY(r) > 690 && r.size.width > 50);
	PSM_CHECK(CGRectGetMinY(static_cast<CALayer*>(box.sublayers[0]).frame) >
	          CGRectGetMinY(static_cast<CALayer*>(box.sublayers[1]).frame));
	Messages::Show(root, view); // again: not twice
	PSM_EQ(root.sublayers.count, NSUInteger {2});
	Messages::Show(root, {});
	PSM_EQ(root.sublayers.count, NSUInteger {1});
	PSM_CHECK([root.sublayers[0].name isEqualToString:@"other"]);
}

PSM_TEST(the_panel_lists_its_lines) {
	auto*          root = Root();
	Messages::View view;
	for (int i = 0; i < 3; i++) {
		std::snprintf(view.panel[i].text, sizeof(view.panel[i].text), "line %d \xff", i); // (bad UTF-8: an empty line)
		view.panel[i].kind = static_cast<uint8_t>(SceneSkip::PanelKind::On);
	}
	std::strcpy(view.panel[0].text, "Scenery keys");
	view.panel_lines = 3;
	view.panel_alpha = 1;
	Messages::Show(root, view);
	PSM_EQ(root.sublayers.count, NSUInteger {2});
	auto* box = root.sublayers[1];
	PSM_EQ(box.sublayers.count, NSUInteger {3});
	PSM_CHECK([TextOf(box, 0) isEqualToString:@"Scenery keys"] && TextOf(box, 2).length == 0);
	PSM_CHECK(box.frame.origin.x < 40 && CGRectGetMaxY(box.frame) < 720);
}

PSM_TEST(speed_and_trophy_at_the_top_right) {
	auto*          root = Root();
	Messages::View view;
	std::strcpy(view.speed[0], "28.6 fps");
	std::strcpy(view.trophy[0], "Trophy earned");
	std::strcpy(view.trophy[1], "A name");
	Messages::Show(root, view);
	PSM_EQ(root.sublayers.count, NSUInteger {3});
	const auto speed = root.sublayers[1].frame, trophy = root.sublayers[2].frame;
	PSM_CHECK(CGRectGetMaxX(speed) < 1280 && CGRectGetMaxX(speed) > 1240 && CGRectGetMaxY(speed) < 720);
	PSM_CHECK(CGRectGetMaxY(trophy) < CGRectGetMinY(speed)); // below it
	PSM_CHECK([TextOf(root.sublayers[2], 1) isEqualToString:@"A name"]);
	view.speed[0][0] = 0;
	Messages::Show(root, view);
	PSM_EQ(root.sublayers.count, NSUInteger {2});
	PSM_CHECK(CGRectGetMaxY(root.sublayers[1].frame) > 690);
}

PSM_TEST(the_rate_is_of_the_last_half_second) {
	Messages::Speed speed;
	PSM_CHECK(!speed.Update(100, 10.0) && speed.fps == 0);
	PSM_CHECK(!speed.Update(110, 10.4));
	PSM_CHECK(speed.Update(115, 10.5));
	PSM_NEAR(speed.fps, 30.0, 1e-9);
	PSM_CHECK(speed.Update(145, 11.5));
	PSM_NEAR(speed.fps, 30.0, 1e-9);
	speed.Reset();
	PSM_CHECK(!speed.Update(1000, 60.0));
}

PSM_TEST(f2_and_a_trophy_do_not_need_a_window) {
	PSM_CHECK(!PerformanceOverlayEnabled());
	TogglePerformanceOverlay();
	PSM_CHECK(PerformanceOverlayEnabled());
	TogglePerformanceOverlayDetails();
	PSM_CHECK(PerformanceOverlayEnabled());
	TogglePerformanceOverlay();
	PSM_CHECK(!PerformanceOverlayEnabled());
	NotifyTrophyUnlocked("A name", 1, {});
}

PSM_TEST(a_system_window_closes_by_itself) {
	namespace Dialogs = Libs::Dialog::SystemDialog;
	const auto said = [](double seconds) {
		Messages::View view;
		Messages::DialogView(view, seconds);
		return std::string(view.dialog[0]) + "|" + view.dialog[1];
	};
	PSM_CHECK(said(1.0) == "|");
	Dialogs::g_open   = true;
	Dialogs::g_dialog = {Dialogs::Kind::Error, 7, static_cast<int32_t>(0x80550006u)};
	PSM_CHECK(said(100.0).find("0x80550006") != std::string::npos && Dialogs::g_open);
	PSM_CHECK(said(104.9) != "|" && Dialogs::g_open);
	PSM_CHECK(said(105.1) != "|" && !Dialogs::g_open);
	PSM_CHECK(said(105.2) == "|");
	Dialogs::g_open   = true; // another one has its own time
	Dialogs::g_dialog = {Dialogs::Kind::Signin, 8, 0};
	PSM_CHECK(said(106.0).find("sign-in") != std::string::npos && Dialogs::g_open);
	PSM_CHECK(said(110.0) != "|" && Dialogs::g_open);
	(void)said(111.1);
	PSM_CHECK(!Dialogs::g_open);
	auto*          root = Root();
	Messages::View view;
	std::strcpy(view.dialog[0], "The game reports an error.");
	std::strcpy(view.dialog[1], "Error code 0x00000001.");
	Messages::Show(root, view);
	PSM_EQ(root.sublayers.count, NSUInteger {2});
	const auto r = root.sublayers[1].frame;
	PSM_NEAR(CGRectGetMidX(r), 640.0, 1.0);
	PSM_NEAR(CGRectGetMidY(r), 360.0, 1.0);
}

PSM_TEST_MAIN()
