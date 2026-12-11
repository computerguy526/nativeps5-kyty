// psmetal: the card (psm_cache_prepare.h): Core Animation layers over the Metal layer, so it shows
// while the game presents nothing, costs its frames nothing and is in no frame dump. Main thread;
// "PREPARING SHADERS" after 300 ms of that, "COMPILING SHADERS" while the game waits for builds
// (psm_jobs.h CardRule).

#include "graphics/psm/psm_cache_prepare.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_jobs.h"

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
	uint64_t          built = 0; // by the pool, before the card
	int               begun = 0; // the tick at which something was prepared first: how much
	uint64_t          first = 0;
	Jobs::CardRule    rule;
};

Card& C() {
	static auto* card = new Card;
	return *card;
}

constexpr CGFloat Width = 430, Height = 64, Margin = 14;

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
	const bool    preparing = PrepareProgress(done, total);
	const bool    compiling = c.rule.Tick(Jobs::TheWaits().TotalNs()) && !preparing;
	CAMetalLayer* over      = Layer();
	c.ticks++;
	if (!preparing && !compiling) {
		if (c.box != nil) {
			[CATransaction begin];
			[CATransaction setDisableActions:YES];
			[c.box removeFromSuperlayer];
			[CATransaction commit];
			c.box = nil;
		}
		return;
	}
	if (over == nil || c.ticks < 3) {
		return;
	}
	[CATransaction begin];
	[CATransaction setDisableActions:YES];
	if (c.box == nil) {
		Build(over);
		c.built = Jobs::ThePool().GetCounts().done;
	}
	double part = total != 0 ? double(done) / double(total) : 1.0;
	if (preparing) {
		// How long it will take, once it has run for 10 s of the 100 ms ticks.
		if (c.begun == 0 && done != 0) {
			c.begun = c.ticks;
			c.first = done;
		}
		NSString* left = @"";
		if (const auto ticks = static_cast<uint64_t>(c.ticks - c.begun); c.begun != 0 && ticks >= 100 && done > c.first && total > done) {
			const auto seconds = (total - done) * ticks / (done - c.first) / 10u;
			left = seconds >= 90 ? [NSString stringWithFormat:@"   %llu MIN LEFT", (seconds + 30) / 60] : seconds >= 50 ? @"   1 MIN LEFT" : @"   SECONDS LEFT";
		}
		c.text.string = total == 0 ? @"PREPARING SHADERS   READING THE GAME'S" // (its list, and the library they are in)
		                           : [NSString stringWithFormat:@"PREPARING SHADERS   %llu / %llu%@", done, total, left];
	} else {
		// (How many more the game will ask for is not known: the bar runs round.)
		const auto built = Jobs::ThePool().GetCounts().done - c.built;
		c.text.string    = [NSString stringWithFormat:@"COMPILING SHADERS   %llu", built];
		part             = double(c.ticks % 20 + 1) / 20.0;
	}
	c.box.frame = CGRectMake(24, 24, Width, Height);
	c.bar.frame = CGRectMake(0, 0, (Width - 2 * Margin) * part, 5);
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
