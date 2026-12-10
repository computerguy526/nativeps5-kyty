// psmetal: the settings keys' messages (psm_messages.h).

#include "graphics/psm/psm_messages.h"

#include "graphics/psm/psm_device.h"

#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>

#include <algorithm>
#include <atomic>
#include <utility>

namespace Libs::Graphics::Psm::Messages {

namespace {

NSString* const Name = @"psm message";

NSColor* Colour(SceneSkip::PanelKind kind) {
	using K         = SceneSkip::PanelKind;
	const auto rgb  = [](int r, int g, int b) {
		return [NSColor colorWithSRGBRed:r / 255.0 green:g / 255.0 blue:b / 255.0 alpha:1];
	};
	switch (kind) {
		case K::Title: return rgb(255, 255, 255);
		case K::Heading: return rgb(190, 200, 215);
		case K::On: return rgb(120, 220, 140);
		case K::Off: return rgb(255, 199, 51);
		case K::Note: return rgb(150, 190, 255);
		default: return rgb(130, 136, 146);
	}
}

// A box of text lines; the first one is at the top.
CALayer* Box(NSArray<NSAttributedString*>* lines, CGFloat pad, CGFloat scale, float alpha) {
	CGFloat w = 0, h = 2 * pad;
	for (NSAttributedString* line in lines) {
		w = std::max(w, std::ceil(line.size.width));
		h += std::ceil(line.size.height);
	}
	auto* box           = [CALayer layer];
	box.name            = Name;
	box.zPosition       = 1001;
	box.cornerRadius    = 8;
	box.backgroundColor = [NSColor colorWithSRGBRed:0.06 green:0.07 blue:0.09 alpha:0.9].CGColor;
	box.opacity         = alpha;
	box.bounds          = CGRectMake(0, 0, w + 2 * pad, h);
	box.anchorPoint     = CGPointMake(0, 0);
	CGFloat y           = h - pad;
	for (NSAttributedString* line in lines) {
		auto* text         = [CATextLayer layer];
		text.contentsScale = scale;
		text.string        = line;
		y -= std::ceil(line.size.height);
		text.frame = CGRectMake(pad, y, w + 1, std::ceil(line.size.height));
		[box addSublayer:text];
	}
	return box;
}

NSAttributedString* Line(const char* text, CGFloat size, NSColor* colour) {
	NSString* s = [NSString stringWithUTF8String:text];
	return [[NSAttributedString alloc] initWithString:s != nil ? s : @""
	                                       attributes:@{
		                                       NSFontAttributeName : [NSFont systemFontOfSize:size],
		                                       NSForegroundColorAttributeName : colour
	                                       }];
}

void Tick() {
	CAMetalLayer* over = Layer();
	if (over == nil) {
		return;
	}
	static bool shown = false;
	View        view;
	if (SceneSkip::ToastWanted() && !SceneSkip::ToastView(view.toast[0], sizeof(view.toast[0]), view.toast[1],
	                                                      sizeof(view.toast[1]), view.toast_alpha)) {
		view.toast_alpha = 0;
	}
	if (SceneSkip::PanelWanted()) {
		view.panel_lines = SceneSkip::PanelView(view.panel, SceneSkip::kPanelMaxLines, view.panel_alpha);
	}
	const bool any = view.toast_alpha > 0 || view.panel_lines != 0;
	if (any || std::exchange(shown, any)) {
		shown = any;
		Show(over, view);
	}
}

} // namespace

void Show(CALayer* root, const View& view) {
	[CATransaction begin];
	[CATransaction setDisableActions:YES];
	for (CALayer* layer in [root.sublayers copy]) {
		if ([layer.name isEqualToString:Name]) {
			[layer removeFromSuperlayer];
		}
	}
	const auto size  = root.bounds.size;
	const auto scale = root.contentsScale;
	const auto f     = std::max(0.5, size.height / 720.0);
	if (view.toast_alpha > 0) { // at the top, in the middle
		auto* lines = [NSMutableArray arrayWithObject:Line(view.toast[0], 22 * f, NSColor.whiteColor)];
		if (view.toast[1][0] != 0) {
			[lines addObject:Line(view.toast[1], 15 * f, Colour(SceneSkip::PanelKind::Off))];
		}
		auto* box    = Box(lines, 12 * f, scale, view.toast_alpha);
		box.position = CGPointMake((size.width - box.bounds.size.width) / 2,
		                           size.height - box.bounds.size.height - 16 * f);
		[root addSublayer:box];
	}
	if (view.panel_lines != 0) { // top left
		auto* lines = [NSMutableArray array];
		for (size_t i = 0; i < view.panel_lines; i++) {
			const auto kind = static_cast<SceneSkip::PanelKind>(view.panel[i].kind);
			[lines addObject:Line(view.panel[i].text, (kind == SceneSkip::PanelKind::Title ? 20 : 16) * f,
			                      Colour(kind))];
		}
		auto* box    = Box(lines, 14 * f, scale, view.panel_alpha);
		box.position = CGPointMake(16 * f, size.height - box.bounds.size.height - 16 * f);
		[root addSublayer:box];
	}
	[CATransaction commit];
}

void FrameEnd() {
	static const bool started = [] {
		if (!SceneSkip::KeysEnabled() && !SceneSkip::PhysKeyEnabled() && !SceneSkip::PatchKeyEnabled()) {
			return false;
		}
		dispatch_async(dispatch_get_main_queue(), ^{
			static dispatch_source_t timer = nil;
			timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_main_queue());
			dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, 0), 100 * NSEC_PER_MSEC,
			                          20 * NSEC_PER_MSEC);
			dispatch_source_set_event_handler(timer, ^{
				Tick();
			});
			dispatch_resume(timer);
		});
		return true;
	}();
	(void)started;
}

} // namespace Libs::Graphics::Psm::Messages
