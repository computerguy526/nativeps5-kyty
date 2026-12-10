// psmetal: the "PREPARING SHADERS" card (psm_cache_prepare.h): Core Animation layers over the Metal
// layer, so it shows while the game presents nothing, costs its frames nothing and is in no frame
// dump. Main thread; shown after 300 ms of preparing, gone when it ends.

#include "graphics/psm/psm_cache_prepare.h"
#include "graphics/psm/psm_device.h"

#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>

namespace Libs::Graphics::Psm::Cache {

namespace {

struct Card {
	dispatch_source_t timer = nil;
	CALayer*          box   = nil;
	CALayer*          bar   = nil;
	CATextLayer*      text  = nil;
	int               ticks = 0;
};

Card& C() {
	static auto* card = new Card;
	return *card;
}

constexpr CGFloat Width = 360, Height = 64, Margin = 14;

void Build(CAMetalLayer* over) {
	auto& c             = C();
	c.box               = [CALayer layer];
	c.box.backgroundColor = [NSColor colorWithCalibratedWhite:0.05 alpha:0.85].CGColor;
	c.box.cornerRadius  = 10;
	c.box.zPosition     = 1000;
	c.text              = [CATextLayer layer];
	c.text.fontSize     = 15;
	c.text.foregroundColor = [NSColor whiteColor].CGColor;
	c.text.contentsScale   = over.contentsScale;
	c.text.frame        = CGRectMake(Margin, 26, Width - 2 * Margin, 24);
	auto* track         = [CALayer layer];
	track.backgroundColor = [NSColor colorWithCalibratedWhite:1 alpha:0.2].CGColor;
	track.frame         = CGRectMake(Margin, 14, Width - 2 * Margin, 5);
	track.cornerRadius  = 2.5;
	c.bar               = [CALayer layer];
	c.bar.backgroundColor = [NSColor colorWithCalibratedRed:0.3 green:0.65 blue:1 alpha:1].CGColor;
	c.bar.cornerRadius  = 2.5;
	[track addSublayer:c.bar];
	[c.box addSublayer:c.text];
	[c.box addSublayer:track];
	[over addSublayer:c.box];
}

void Tick() {
	auto&         c    = C();
	uint64_t      done = 0, total = 0;
	const bool    running = PrepareProgress(done, total);
	CAMetalLayer* over    = Layer();
	c.ticks++;
	[CATransaction begin];
	[CATransaction setDisableActions:YES];
	if (!running) {
		[c.box removeFromSuperlayer];
		c.box = nil;
		dispatch_source_cancel(c.timer);
		c.timer = nil;
	} else if (over != nil && c.ticks >= 3) {
		if (c.box == nil) {
			Build(over);
		}
		c.box.frame   = CGRectMake(24, 24, Width, Height);
		c.text.string = [NSString stringWithFormat:@"PREPARING SHADERS   %llu / %llu", done, total];
		c.bar.frame   = CGRectMake(0, 0, (Width - 2 * Margin) * (total != 0 ? double(done) / double(total) : 1.0), 5);
	}
	[CATransaction commit];
}

} // namespace

void StartCard() {
	dispatch_async(dispatch_get_main_queue(), ^{
		auto& c = C();
		if (c.timer != nil) {
			return;
		}
		c.timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_main_queue());
		dispatch_source_set_timer(c.timer, dispatch_time(DISPATCH_TIME_NOW, 0), 100 * NSEC_PER_MSEC, 20 * NSEC_PER_MSEC);
		dispatch_source_set_event_handler(c.timer, ^{
			Tick();
		});
		dispatch_resume(c.timer);
	});
}

} // namespace Libs::Graphics::Psm::Cache
