// psm-src: src/graphics/psm/psm_messages.mm
// psm-flags: -framework AppKit
// The settings keys' messages (psm_messages.h): the layers of a view. No window, no GPU.

#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_messages.h"
#include "psm_test.h"

#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>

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
} // namespace Psm
} // namespace Libs::Graphics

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

PSM_TEST_MAIN()
