// psmetal: the card and the box of the builds (psm_cache_prepare.h), the look of the Vulkan renderer's (progressOverlay.h) and its
// rules (progressEta.h): Core Animation layers over the Metal layer, so they show while the game presents nothing, cost the
// game's frames nothing and are in no frame dump. Main thread.
//   In the middle, until the game's first picture, while the first draw waits for builds: "PREPARING SHADERS", the bar,
//   "X / T", and the time left.
//   In the corner, after it, whenever shaders, pipelines or kernels are built behind the game, or the game waits for one:
//   "COMPILING SHADERS", the bar, and the time left when it is known and more than 5 s. Gone by itself when it is done.
// Nothing is built, shown or kept while nothing is built: a tick of 100 ms that reads a few counters.

#include "graphics/progressEta.h"
#include "graphics/psm/psm.h"
#include "graphics/psm/psm_cache_prepare.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_jobs.h"
#include "graphics/psm/psm_layer_dump.h"

#import <AppKit/AppKit.h>
#import <QuartzCore/QuartzCore.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace Libs::Graphics::Psm::Cache {

namespace {

namespace Eta = Libs::Graphics::ProgressEta;

struct Card {
	dispatch_source_t timer = nil;
	int               ticks = 0;
	Jobs::CardRule    rule;
	Eta::Estimator    estimator;
	Eta::BoxGate      gate;
	Eta::Place        place = Eta::Place::None; // what is on the screen
	uint64_t          built_before = 0;
	// The middle card: a panel over the window with the block in the middle.
	CALayer *panel = nil, *track = nil, *fill = nil;
	CATextLayer *title = nil, *counts = nil, *percent = nil, *left = nil;
	// The corner box.
	CALayer *box = nil, *box_track = nil, *box_fill = nil;
	CATextLayer *box_text = nil, *box_left = nil;
};

Card& C() {
	static auto* card = new Card;
	return *card;
}

CATextLayer* Text(CGFloat size, NSColor* colour, NSTextAlignment align, CGFloat scale) {
	auto* text            = [CATextLayer layer];
	text.fontSize         = size;
	text.foregroundColor  = colour.CGColor;
	text.contentsScale    = scale;
	text.alignmentMode    = align == NSTextAlignmentCenter ? kCAAlignmentCenter : align == NSTextAlignmentRight ? kCAAlignmentRight : kCAAlignmentLeft;
	return text;
}

NSColor* Amber() { return [NSColor colorWithCalibratedRed:1.0 green:0.78 blue:0.2 alpha:1]; }

void Remove(Card& c) {
	[c.panel removeFromSuperlayer];
	[c.box removeFromSuperlayer];
	c.panel = c.track = c.fill = c.box = c.box_track = c.box_fill = nil;
	c.title = c.counts = c.percent = c.left = c.box_text = c.box_left = nil;
	c.place = Eta::Place::None;
}

void BuildCentre(Card& c, CAMetalLayer* over) {
	const CGFloat scale = over.contentsScale;
	c.panel                 = [CALayer layer];
	c.panel.backgroundColor = [NSColor colorWithCalibratedRed:15 / 255.0 green:18 / 255.0 blue:23 / 255.0 alpha:0.97].CGColor;
	c.panel.zPosition       = 1000;
	c.title                 = Text(28, [NSColor whiteColor], NSTextAlignmentCenter, scale);
	c.track                 = [CALayer layer];
	c.track.backgroundColor = [NSColor colorWithCalibratedRed:56 / 255.0 green:61 / 255.0 blue:74 / 255.0 alpha:1].CGColor;
	c.track.cornerRadius    = 6;
	c.fill                  = [CALayer layer];
	c.fill.backgroundColor  = Amber().CGColor;
	c.fill.cornerRadius     = 6;
	[c.track addSublayer:c.fill];
	c.counts  = Text(14, [NSColor whiteColor], NSTextAlignmentLeft, scale);
	c.percent = Text(14, [NSColor whiteColor], NSTextAlignmentRight, scale);
	c.left    = Text(14, [NSColor whiteColor], NSTextAlignmentCenter, scale);
	for (CALayer* layer in @[ c.title, c.track, c.counts, c.percent, c.left ]) {
		[c.panel addSublayer:layer];
	}
	[over addSublayer:c.panel];
}

constexpr CGFloat BoxWidth = 330, BoxHeight = 58, Margin = 14;

void BuildBox(Card& c, CAMetalLayer* over) {
	const CGFloat scale  = over.contentsScale;
	c.box                = [CALayer layer];
	c.box.backgroundColor = [NSColor colorWithCalibratedRed:15 / 255.0 green:18 / 255.0 blue:23 / 255.0 alpha:0.92].CGColor;
	c.box.cornerRadius   = 12;
	c.box.zPosition      = 1000;
	c.box_text           = Text(14, [NSColor whiteColor], NSTextAlignmentLeft, scale);
	c.box_left           = Text(12, [NSColor colorWithCalibratedWhite:0.7 alpha:1], NSTextAlignmentLeft, scale);
	c.box_track          = [CALayer layer];
	c.box_track.backgroundColor = [NSColor colorWithCalibratedWhite:1 alpha:0.2].CGColor;
	c.box_track.cornerRadius    = 2.5;
	c.box_fill           = [CALayer layer];
	c.box_fill.backgroundColor = Amber().CGColor;
	c.box_fill.cornerRadius    = 2.5;
	[c.box_track addSublayer:c.box_fill];
	for (CALayer* layer in @[ c.box_text, c.box_left, c.box_track ]) {
		[c.box addSublayer:layer];
	}
	[over addSublayer:c.box];
}

// The time left, in words, for the work; "" when it is not known.
NSString* Left(Card& c, uint64_t now_ms, const Eta::Work& work, bool for_box) {
	const auto left = c.estimator.Update(now_ms, Eta::WeightedDone(work), Eta::WeightedTotal(work));
	if (!left.known || (for_box && left.seconds < Eta::kBoxMinLeftS)) {
		return @"";
	}
	char words[48];
	Eta::FormatLeft(words, sizeof(words), left.quantised);
	return [NSString stringWithUTF8String:words];
}

void Tick() {
	auto&  c      = C();
	const auto now_ms = static_cast<uint64_t>(CACurrentMediaTime() * 1000.0);
	Eta::Work  first, all;
	bool       running = PrepareWork(first, all);
	uint64_t   done = 0, total = 0;
	bool       preparing  = PrepareProgress(done, total);
	// The prepare's limit was reached: the game goes on. The middle says so for a while, then the box has the rest.
	const auto gave_up    = PrepareGaveUpMs();
	const bool notice     = preparing && Eta::GaveUpNotice(gave_up, now_ms);
	preparing             = preparing && (gave_up == 0 || notice);
	bool       picture    = GetCounters().presents.load(std::memory_order_relaxed) != 0;
	const bool waits      = c.rule.Tick(Jobs::TheWaits().TotalNs()) && !preparing;
	// NPS5_PSM_CARD_DEMO=1 (checks only, off): 20 s of made-up work for the card, then 20 s of it behind the game for the box.
	static const bool demo = std::getenv("NPS5_PSM_CARD_DEMO") != nullptr;
	static uint64_t   demo_start = 0; // the first real picture: the clock of the other checks' words
	if (demo && demo_start == 0 && picture) {
		demo_start = now_ms;
	}
	if (demo && demo_start != 0 && now_ms - demo_start < 40000) {
		const uint64_t t = now_ms - demo_start;
		const double   part = double(t % 20000) / 20000.0;
		const auto     fill = [part](Eta::Work& w) {
            w = {static_cast<uint64_t>(300 * part), 300, static_cast<uint64_t>(100 * part), 100, static_cast<uint64_t>(30 * part), 30};
		};
		fill(first);
		fill(all);
		running   = true;
		preparing = t < 20000;
		picture   = t >= 20000;
		done      = first.shaders_done + first.pipelines_done + first.kernels_done;
		total     = first.shaders_total + first.pipelines_total + first.kernels_total;
	}
	bool background = running && Eta::WeightedDone(all) < Eta::WeightedTotal(all);
	c.ticks++;
	auto place = Eta::PlaceOf(picture, preparing, background, waits);
	// The box: after some need that lasts, and a second after it (no flicker for the builds of a moment).
	const bool box = c.gate.Tick(now_ms, place == Eta::Place::Corner);
	if (place != Eta::Place::Centre) {
		place = box ? Eta::Place::Corner : Eta::Place::None;
	}
	CAMetalLayer* over = Layer();
	LayerDumpTick(over); // (checks only: a word that is not set costs one flag read)
	if (place == Eta::Place::None || over == nil) {
		if (c.place != Eta::Place::None) {
			[CATransaction begin];
			[CATransaction setDisableActions:YES];
			Remove(c);
			c.estimator.Reset();
			[CATransaction commit];
		}
		return;
	}
	if (c.ticks < 3 && place == Eta::Place::Corner) {
		return;
	}
	[CATransaction begin];
	[CATransaction setDisableActions:YES];
	if (place != c.place) { // the time of one place is not the other's
		Remove(c);
		c.estimator.Reset();
		c.place = place;
		if (place == Eta::Place::Centre) {
			BuildCentre(c, over);
		} else {
			BuildBox(c, over);
			c.built_before = Jobs::ThePool().GetCounts().done;
		}
	}
	const CGSize size = over.bounds.size; // the window's, in points: a window of another size or fullscreen is read again each tick
	if (place == Eta::Place::Centre) {
		const double  fraction = Eta::Fraction(first);
		const CGFloat bar_w = std::min<CGFloat>(400, size.width * 0.75), bar_h = 12;
		const CGFloat left_x = (size.width - bar_w) / 2, mid_y = size.height / 2;
		c.panel.frame  = CGRectMake(0, 0, size.width, size.height);
		c.title.frame  = CGRectMake(0, mid_y + 26, size.width, 36);
		c.track.frame  = CGRectMake(left_x, mid_y - 6, bar_w, bar_h);
		c.fill.frame   = CGRectMake(0, 0, std::max<CGFloat>(bar_h, bar_w * fraction), bar_h);
		c.counts.frame = CGRectMake(left_x, mid_y - 34, bar_w / 2, 20);
		c.percent.frame = CGRectMake(left_x + bar_w / 2, mid_y - 34, bar_w / 2, 20);
		c.left.frame   = CGRectMake(0, mid_y - 62, size.width, 20);
		c.title.string = @"PREPARING SHADERS";
		c.counts.string = total == 0 ? @"READING THE GAME'S SHADERS" : [NSString stringWithFormat:@"%llu / %llu", done, total];
		c.percent.string = [NSString stringWithFormat:@"%u%%", static_cast<unsigned>(std::lround(fraction * 100.0))];
		c.left.string    = notice ? @"THIS IS TAKING LONGER THAN IT MAY: THE GAME GOES ON, THE REST IS BUILT WHILE YOU PLAY"
		                          : Left(c, now_ms, first, false);
	} else {
		// What is built behind the game; where only a wait is known, how many were built since (the bar runs round).
		const bool    known = preparing || background;
		const Eta::Work& work = preparing ? first : all;
		double        fraction = known ? Eta::Fraction(work) : double(c.ticks % 20 + 1) / 20.0;
		NSString*     left = @"";
		if (known) {
			c.box_text.string = [NSString stringWithFormat:@"COMPILING SHADERS   %llu / %llu", work.shaders_done + work.pipelines_done + work.kernels_done,
			                                                work.shaders_total + work.pipelines_total + work.kernels_total];
			left = Left(c, now_ms, work, true);
		} else {
			c.box_text.string = [NSString stringWithFormat:@"COMPILING SHADERS   %llu", Jobs::ThePool().GetCounts().done - c.built_before];
		}
		// (The time is in the box when it is known and more than 5 s: "almost done" is not a time of more than 5 s.)
		c.box_left.string = left;
		c.box.frame       = CGRectMake(24, 24, BoxWidth, BoxHeight);
		c.box_text.frame  = CGRectMake(Margin, 30, BoxWidth - 2 * Margin, 20);
		c.box_left.frame  = CGRectMake(Margin, 12, BoxWidth - 2 * Margin, 16);
		c.box_track.frame = CGRectMake(Margin, 6, BoxWidth - 2 * Margin, 5);
		c.box_fill.frame  = CGRectMake(0, 0, (BoxWidth - 2 * Margin) * fraction, 5);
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
