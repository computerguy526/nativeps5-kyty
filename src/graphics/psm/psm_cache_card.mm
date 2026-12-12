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
	Eta::Presence     presence;
	Eta::CardHold     hold;
	Eta::TailWatch    tail; // a few builds that stand are no work to show; a few that go on are
	Eta::Estimator::Left est;
	uint64_t          shown_since = 0; // when the card (the middle one) came up
	Eta::Place        place = Eta::Place::None; // what is on the screen
	// The middle card: a panel over the window with the block in the middle (the look of v1.5's: progressEta.h CardOf).
	CALayer *panel = nil, *track = nil, *fill = nil, *ring = nil, *arc = nil, *sweep = nil;
	CATextLayer *title = nil, *counts = nil, *percent = nil, *left = nil;
	// The corner box (BoxOf).
	CALayer *box = nil, *box_ring = nil, *box_arc = nil;
	CATextLayer *box_text = nil, *box_waiting = nil, *box_left = nil;
};

Card& C() {
	static auto* card = new Card;
	return *card;
}

NSColor* Rgb(int r, int g, int b, int a = 255) {
	return [NSColor colorWithSRGBRed:r / 255.0 green:g / 255.0 blue:b / 255.0 alpha:a / 255.0];
}

CATextLayer* Text(CGFloat size, NSColor* colour, NSTextAlignment align, CGFloat scale) {
	auto* text            = [CATextLayer layer];
	text.fontSize         = size;
	text.foregroundColor  = colour.CGColor;
	text.contentsScale    = scale;
	text.alignmentMode    = align == NSTextAlignmentCenter ? kCAAlignmentCenter : align == NSTextAlignmentRight ? kCAAlignmentRight : kCAAlignmentLeft;
	return text;
}

// v1.5's spinner: a faint ring, and a 0.3-turn amber arc that turns once in 0.9 s (a Core Animation animation: no tick of ours).
void BuildSpinner(CALayer* parent, CALayer* __strong& ring_out, CALayer* __strong& arc_out, CGFloat scale) {
	auto* ring        = [CAShapeLayer layer];
	ring.fillColor    = nil;
	ring.strokeColor  = Rgb(56, 61, 74).CGColor;
	ring.contentsScale = scale;
	auto* arc         = [CAShapeLayer layer];
	arc.fillColor     = nil;
	arc.strokeColor   = Rgb(255, 199, 51).CGColor;
	arc.strokeStart   = 0;
	arc.strokeEnd     = 0.3;
	arc.lineCap       = kCALineCapButt;
	arc.contentsScale = scale;
	auto* turn        = [CABasicAnimation animationWithKeyPath:@"transform.rotation.z"];
	turn.fromValue    = @0.0;
	turn.toValue      = @(-2.0 * M_PI); // clockwise on the screen
	turn.duration     = 0.9;
	turn.repeatCount  = HUGE_VALF;
	[arc addAnimation:turn forKey:@"turn"];
	[parent addSublayer:ring];
	[parent addSublayer:arc];
	ring_out = ring;
	arc_out  = arc;
}
void PlaceSpinner(CALayer* ring_layer, CALayer* arc_layer, CGFloat cx, CGFloat cy_top, CGFloat radius, CGFloat thickness, CGFloat height) {
	const CGRect frame = CGRectMake(cx - radius, height - cy_top - radius, 2 * radius, 2 * radius);
	for (CAShapeLayer* layer in @[ (CAShapeLayer*)ring_layer, (CAShapeLayer*)arc_layer ]) {
		layer.bounds    = CGRectMake(0, 0, 2 * radius, 2 * radius);
		layer.position  = CGPointMake(CGRectGetMidX(frame), CGRectGetMidY(frame));
		layer.lineWidth = thickness;
		CGPathRef path  = CGPathCreateWithEllipseInRect(CGRectMake(0, 0, 2 * radius, 2 * radius), nullptr);
		if (layer == (CAShapeLayer*)arc_layer) { // starts at the top and goes clockwise
			CGMutablePathRef arc = CGPathCreateMutable();
			CGPathAddArc(arc, nullptr, radius, radius, radius, M_PI_2, M_PI_2 - 2 * M_PI, true);
			layer.path = arc;
			CGPathRelease(arc);
		} else {
			layer.path = path;
		}
		CGPathRelease(path);
	}
}

void Remove(Card& c) {
	[c.panel removeFromSuperlayer];
	[c.box removeFromSuperlayer];
	c.panel = c.track = c.fill = c.ring = c.arc = c.sweep = c.box = c.box_ring = c.box_arc = nil;
	c.title = c.counts = c.percent = c.left = c.box_text = c.box_waiting = c.box_left = nil;
	c.place = Eta::Place::None;
}

void Appear(CALayer* layer, double seconds) { // v1.5 fades in (150 ms)
	auto* fade = [CABasicAnimation animationWithKeyPath:@"opacity"];
	fade.fromValue = @0.0;
	fade.toValue   = @1.0;
	fade.duration  = seconds;
	[layer addAnimation:fade forKey:@"in"];
}

void BuildCentre(Card& c, CAMetalLayer* over) {
	const CGFloat scale = over.contentsScale;
	c.panel                 = [CALayer layer];
	c.panel.backgroundColor = Rgb(15, 18, 23, 247).CGColor;
	c.panel.zPosition       = 1000;
	BuildSpinner(c.panel, c.ring, c.arc, scale);
	c.title                 = Text(28, [NSColor whiteColor], NSTextAlignmentCenter, scale);
	c.track                 = [CALayer layer];
	c.track.backgroundColor = Rgb(56, 61, 74).CGColor;
	c.fill                  = [CALayer layer];
	c.fill.backgroundColor  = Rgb(255, 199, 51).CGColor;
	[c.track addSublayer:c.fill];
	c.counts  = Text(14, [NSColor whiteColor], NSTextAlignmentLeft, scale);
	c.percent = Text(14, [NSColor whiteColor], NSTextAlignmentRight, scale);
	c.left    = Text(14, [NSColor whiteColor], NSTextAlignmentCenter, scale);
	for (CALayer* layer in @[ c.title, c.track, c.counts, c.percent, c.left ]) {
		[c.panel addSublayer:layer];
	}
	[over addSublayer:c.panel];
	Appear(c.panel, 0.15);
}

void BuildBox(Card& c, CAMetalLayer* over) {
	const CGFloat scale  = over.contentsScale;
	c.box                = [CALayer layer];
	c.box.backgroundColor = Rgb(15, 18, 23, 235).CGColor;
	c.box.borderColor    = Rgb(255, 255, 255, 28).CGColor;
	c.box.borderWidth    = 1;
	c.box.zPosition      = 1000;
	BuildSpinner(c.box, c.box_ring, c.box_arc, scale);
	c.box_text           = Text(14, [NSColor whiteColor], NSTextAlignmentLeft, scale);
	c.box_waiting        = Text(12, Rgb(176, 180, 192), NSTextAlignmentLeft, scale);
	c.box_left           = Text(12, Rgb(176, 180, 192), NSTextAlignmentLeft, scale);
	for (CALayer* layer in @[ c.box_text, c.box_waiting, c.box_left ]) {
		[c.box addSublayer:layer];
	}
	[over addSublayer:c.box];
	Appear(c.box, 0.15);
}

// The time left, in words, for the work; "" when it is not known.
NSString* Left(Card& c, bool for_box) {
	const auto& left = c.est; // (worked out once a tick)
	if (!left.known || (for_box && left.seconds < Eta::kBoxMinLeftS)) {
		return @"";
	}
	char words[48];
	Eta::FormatLeft(words, sizeof(words), left.quantised);
	return [NSString stringWithUTF8String:words];
}

CGFloat Width(NSString* text, CGFloat size) {
	return text.length == 0 ? 0 : [text sizeWithAttributes:@{NSFontAttributeName : [NSFont fontWithName:@"Helvetica" size:size]}].width;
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
	// NPS5_PSM_CARD_DEMO=1 (checks only, off): 20 s of made-up work for the card, 3 s of none (the card goes: builds after it
	// are play's, the box), then 20 s of it behind the game for the box.
	static const bool demo = std::getenv("NPS5_PSM_CARD_DEMO") != nullptr;
	static uint64_t   demo_start = 0; // the first real picture: the clock of the other checks' words
	if (demo && demo_start == 0 && picture) {
		demo_start = now_ms;
	}
	if (demo && demo_start != 0 && now_ms - demo_start >= 20000 && now_ms - demo_start < 23000) {
		first = all = Eta::Work {};
		running = preparing = false;
		done = total = 0;
	} else if (demo && demo_start != 0 && now_ms - demo_start < 43000) {
		const uint64_t t = now_ms - demo_start < 20000 ? now_ms - demo_start : now_ms - demo_start - 3000;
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
	bool background = running && !c.tail.Tick(now_ms, all.shaders_done + all.pipelines_done + all.kernels_done, all.shaders_total + all.pipelines_total + all.kernels_total);
	c.ticks++;
	// ONE source for the card and the box: everything that is built, of every kind and in every phase, as one total.
	const auto sum = [](const Eta::Work& w) { return std::pair<uint64_t, uint64_t> {w.shaders_done + w.pipelines_done + w.kernels_done, w.shaders_total + w.pipelines_total + w.kernels_total}; };
	const auto [all_done, all_total] = sum(all);
	if (!demo || demo_start == 0) {
		done = all_done;
		total = all_total;
	}
	// The estimate of the whole, once a tick: it is the time line, and it decides how long the card stays.
	c.est = c.estimator.Update(now_ms, Eta::WeightedDone(all), Eta::WeightedTotal(all));
	auto place = c.hold.Tick(now_ms, preparing, background, waits, c.est.known || gave_up != 0, gave_up != 0 && !notice ? 1e9 : c.est.seconds);
	(void)picture;
	// The box: after some need that lasts, and a second after it (no flicker for the builds of a moment).
	const bool box = c.gate.Tick(now_ms, place == Eta::Place::Corner);
	const bool handover = c.place == Eta::Place::Centre && place == Eta::Place::Corner; // the card turns into the box at once
	if (place != Eta::Place::Centre) {
		place = box || handover ? Eta::Place::Corner : Eta::Place::None;
	}
	place = c.presence.Tick(now_ms, place); // the card does not close between two phases
	{ // (what the card sees, for the log: a change of place, and every 5 s)
		static Eta::Place last_place = Eta::Place::None;
		static uint64_t   last_say   = 0;
		if (place != last_place || now_ms - last_say >= 5000) {
			if (place != Eta::Place::None || last_place != Eta::Place::None) {
				std::fprintf(stderr, "[psm] card: %s (preparing %d, background %d, waits %d, picture %d) first %llu/%llu all %llu/%llu\n",
				             place == Eta::Place::Centre ? "centre" : place == Eta::Place::Corner ? "corner" : "none", preparing, background, waits, picture,
				             static_cast<unsigned long long>(first.shaders_done + first.pipelines_done + first.kernels_done),
				             static_cast<unsigned long long>(first.shaders_total + first.pipelines_total + first.kernels_total),
				             static_cast<unsigned long long>(all_done), static_cast<unsigned long long>(all_total));
			}
			last_place = place;
			last_say   = now_ms;
		}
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
	if (place != Eta::Place::Centre) {
		c.shown_since = 0;
	}
	if (place != c.place) { // the card's look to the box's: the same source goes on (the estimator is not reset)
		Remove(c);
		c.place = place;
		if (place == Eta::Place::Centre) {
			BuildCentre(c, over);
		} else {
			BuildBox(c, over);
		}
	}
	const CGSize size = over.bounds.size; // the window's, in points: a window of another size or fullscreen is read again each tick
	// One unit: the count's fraction (honest: it goes down only when more work is found), no percent until all is counted.
	const bool   counted  = PrepareTotalKnown() && all_total != 0;
	const double fraction = Eta::CountFraction(all);
	if (place == Eta::Place::Centre) {
		const auto g = Eta::CardOf(size.width, size.height);
		const CGFloat H = size.height;
		auto top = [H](CGFloat y, CGFloat h) { return H - y - h; };
		c.panel.frame = CGRectMake(0, 0, size.width, H);
		PlaceSpinner(c.ring, c.arc, g.spinner_cx, g.spinner_cy, g.spinner_radius, g.spinner_thickness, H);
		c.title.fontSize = g.title_size;
		c.title.frame  = CGRectMake(0, top(g.title_y, g.title_size * 1.2), size.width, g.title_size * 1.2);
		c.track.frame  = CGRectMake(g.bar.x, top(g.bar.y, g.bar.h), g.bar.w, g.bar.h);
		c.track.cornerRadius = g.bar.h * 0.5;
		c.fill.cornerRadius  = g.bar.h * 0.5;
		const bool known = counted;
		if (c.shown_since == 0) {
			c.shown_since = now_ms;
		}
		c.fill.frame   = CGRectMake(0, 0, known ? std::max<CGFloat>(g.bar.h, g.bar.w * fraction) : g.bar.w * 0.25, g.bar.h);
		if (!known) { // v1.5: nothing counted yet, a pill sweeps along the track
			if ([c.fill animationForKey:@"sweep"] == nil) {
				auto* sweep = [CABasicAnimation animationWithKeyPath:@"position.x"];
				sweep.fromValue = @(g.bar.w * 0.125);
				sweep.toValue   = @(g.bar.w * 0.875);
				sweep.duration  = 0.9;
				sweep.autoreverses = YES;
				sweep.repeatCount  = HUGE_VALF;
				sweep.timingFunction = [CAMediaTimingFunction functionWithName:kCAMediaTimingFunctionEaseInEaseOut];
				[c.fill addAnimation:sweep forKey:@"sweep"];
			}
		} else {
			[c.fill removeAnimationForKey:@"sweep"];
		}
		const CGFloat line = g.small_size * 1.25;
		for (CATextLayer* t in @[ c.counts, c.percent, c.left ]) {
			t.fontSize = g.small_size;
		}
		c.counts.frame  = CGRectMake(g.bar.x, top(g.counts_y, line), g.bar.w / 2, line);
		c.percent.frame = CGRectMake(g.bar.x + g.bar.w / 2, top(g.counts_y, line), g.bar.w / 2, line);
		c.left.frame    = CGRectMake(0, top(g.left_y, line), size.width, line);
		c.title.string  = @"PREPARING SHADERS";
		c.counts.string  = known ? [NSString stringWithFormat:@"%llu / %llu", done, total] : (all_done != 0 ? [NSString stringWithFormat:@"%llu", all_done] : @"");
		c.percent.string = known ? [NSString stringWithFormat:@"%u%%", static_cast<unsigned>(std::lround(fraction * 100.0))] : @"";
		NSString* words = Left(c, false);
		if (words.length == 0 && Eta::ShowEstimating(false, now_ms - c.shown_since)) {
			words = @"estimating...";
		}
		c.left.string    = notice ? @"THIS IS TAKING LONGER THAN IT MAY: THE GAME GOES ON, THE REST IS BUILT WHILE YOU PLAY" : words;
	} else {
		// "COMPILING n" (n still to build), "DRAW WAITING" while the game waits for a build, the time under it.
		const uint64_t todo = all_total > all_done ? all_total - all_done : Jobs::ThePool().GetCounts().queued + Jobs::ThePool().GetCounts().running;
		NSString*      main = [NSString stringWithFormat:@"COMPILING %llu", std::max<uint64_t>(todo, 1)];
		NSString*      left = Left(c, true);
		NSString*      wait = waits ? @"DRAW WAITING" : @"";
		const float    f    = Eta::Scale(size.height);
		const int      extras = (wait.length != 0) + (left.length != 0);
		const auto     g = Eta::BoxOf(size.width, size.height, Width(main, 14 * f), std::max(Width(wait, 14 * f * 0.85f), Width(left, 14 * f * 0.85f)), extras);
		const CGFloat  H = size.height;
		c.box.frame        = CGRectMake(g.box.x, H - g.box.y - g.box.h, g.box.w, g.box.h);
		c.box.cornerRadius = g.radius;
		const CGRect inner = c.box.frame;
		PlaceSpinner(c.box_ring, c.box_arc, g.spinner_cx - inner.origin.x, g.spinner_cy - g.box.y, g.spinner_radius, g.spinner_thickness, inner.size.height);
		const CGFloat tw = g.box.w - (g.text_x - g.box.x) - 10 * f;
		c.box_text.fontSize = g.size;
		c.box_text.frame    = CGRectMake(g.text_x - g.box.x, g.box.h - (g.text_y - g.box.y) - g.size * 1.2, tw, g.size * 1.2);
		c.box_text.string   = main;
		int row = 0;
		for (CATextLayer* t in @[ c.box_waiting, c.box_left ]) {
			NSString* str = t == c.box_waiting ? wait : left;
			t.string      = str;
			t.fontSize    = g.extra_size;
			if (str.length != 0) {
				t.frame = CGRectMake(g.text_x - g.box.x, g.box.h - (g.extra_y - g.box.y + g.extra_step * row) - g.extra_size * 1.2, tw, g.extra_size * 1.2);
				row++;
			}
		}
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
