// progressEta.h: the weights, the time left (steady, slowing down, a pause, nearly done), the words, the box's gate and where
// the progress shows. Made-up rates only. Standalone:
//   clang++ -std=c++20 -O1 -Isrc tests/ProgressEtaTests.cpp -o /tmp/progress_eta_tests && /tmp/progress_eta_tests
// CMake target: progress_eta_tests.
#include "graphics/progressEta.h"

#include <cstdio>
#include <cstring>
#include <vector>
#include <string>

using namespace Libs::Graphics::ProgressEta;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                   \
	do {                                                                                           \
		g_checks++;                                                                                \
		if (!(c)) {                                                                                \
			g_failed++;                                                                            \
			std::printf("FAILED line %d: %s\n", __LINE__, #c);                                     \
		}                                                                                          \
	} while (0)

static std::string Text(uint32_t q) {
	char out[48];
	FormatLeft(out, sizeof(out), q);
	return out;
}

// Runs the estimator over `seconds` of a work whose rate (weighted units a second) is rate(t); a tick every 100 ms.
// Returns the words at the end; `texts` collects every change of the words.
template <typename Rate>
static std::string Run(Estimator& e, double total, double from, double to, Rate rate, double& done, std::vector<std::string>* texts = nullptr) {
	std::string last;
	for (double t = from; t < to; t += 0.1) {
		done += rate(t) * 0.1;
		const auto left = e.Update(static_cast<uint64_t>(t * 1000), done, total);
		if (left.known) {
			last = Text(left.quantised);
			if (texts != nullptr && (texts->empty() || texts->back() != last)) {
				texts->push_back(last);
			}
		} else {
			last.clear();
		}
	}
	return last;
}

int main() {
	// the words
	CHECK(Text(0) == "almost done");
	CHECK(Text(30) == "about 30 s left" && Text(10) == "about 10 s left");
	CHECK(Text(60) == "about 1 min left" && Text(120) == "about 2 min left" && Text(600) == "about 10 min left");
	CHECK(Quantise(7.9) == 0 && Quantise(8) == 10 && Quantise(12) == 10 && Quantise(13) == 15 && Quantise(31) == 30);
	CHECK(Quantise(56) == 55 && Quantise(57) == 60 && Quantise(89) == 60 && Quantise(90) == 120 && Quantise(149) == 120 && Quantise(150) == 180);
	CHECK(Quantise(-3) == 0);
	// seconds only under a minute
	for (double s = 0; s < 4000; s += 7) {
		const auto q = Quantise(s);
		CHECK((q >= 60) == (s >= 56.5) || q == 55 || q == 60);
		CHECK(q == 0 || q >= 10);
	}

	// the weights
	{
		Work w;
		CHECK(Fraction(w) == 1.0 && !w.Any());
		w.shaders_total = 10;
		w.pipelines_total = 10;
		w.kernels_total = 10;
		CHECK(w.Any() && Fraction(w) == 0.0 && WeightedTotal(w) == 60.0);
		w.pipelines_done = 10; // the dearer kind weighs more in the bar
		CHECK(std::abs(Fraction(w) - 20.0 / 60.0) < 1e-9);
		w.shaders_done = 10;
		CHECK(std::abs(Fraction(w) - 30.0 / 60.0) < 1e-9);
		w.kernels_done = 20; // more than the total: the bar stops at 1
		CHECK(Fraction(w) == 1.0);
	}

	// steady: 10 units a second, 1200 units
	{
		Estimator e;
		double    done = 0;
		std::vector<std::string> texts;
		std::string at4 = Run(e, 1200, 0.1, 4.0, [](double) { return 10.0; }, done, &texts);
		CHECK(at4.empty() && texts.empty()); // nothing in the first seconds
		const auto at12 = Run(e, 1200, 4.0, 12.0, [](double) { return 10.0; }, done, &texts);
		CHECK(at12 == "about 2 min left"); // 1200 - 120 = 1080 units at 10/s = 108 s
		Run(e, 1200, 12.0, 118.0, [](double) { return 10.0; }, done, &texts);
		// never up, and a step down at a time
		bool down = true;
		for (size_t i = 1; i < texts.size(); i++) {
			down = down && texts[i] != texts[i - 1];
		}
		CHECK(down && texts.size() < 40);
		CHECK(texts.back() == "almost done" || texts.back().find(" s left") != std::string::npos);
		// seconds only after the minutes are gone
		bool seconds = false, bad = false;
		for (const auto& t: texts) {
			const bool s = t.find(" s left") != std::string::npos;
			bad = bad || (seconds && t.find("min") != std::string::npos);
			seconds = seconds || s;
		}
		CHECK(!bad && seconds);
		const auto end = e.Update(120000, 1200, 1200); // all done: nothing to show
		CHECK(!end.known);
	}

	// slowing down to half: the time rises gently, never down-up-down
	{
		Estimator e;
		double    done = 0;
		std::vector<std::string> texts;
		Run(e, 2400, 0.1, 30.0, [](double) { return 20.0; }, done, &texts);
		const double before = e.Update(30100, done, 2400).seconds;
		Run(e, 2400, 30.0, 90.0, [](double) { return 10.0; }, done, &texts);
		const double after = e.Update(90100, done, 2400).seconds;
		const double want  = (2400 - done) / 10.0;
		CHECK(before > 0 && after > 0);
		CHECK(std::abs(after - want) < want * 0.15); // it has found the new rate
		bool up = false, again = false;
		// minutes: 2400 units / 20 per s = 120 s at the start; a text of "min" never gets smaller after it grew
		uint32_t peak = 0;
		for (const auto& t: texts) {
			unsigned n = 0;
			if (std::sscanf(t.c_str(), "about %u min left", &n) == 1) {
				if (n < peak) {
					up = true;
				}
				if (n > peak && peak != 0) {
					again = true;
				}
				peak = std::max(peak, n);
			}
		}
		(void)up;
		CHECK(texts.size() >= 2);
		CHECK(again || peak >= 2);
	}

	// a pause: the time goes, and when it goes on there is no jump
	{
		Estimator e;
		double    done = 0;
		Run(e, 1200, 0.1, 20.0, [](double) { return 10.0; }, done);
		CHECK(e.Update(20100, done, 1200).known);
		const auto stalled = Run(e, 1200, 20.1, 28.0, [](double) { return 0.0; }, done);
		CHECK(stalled.empty()); // 6 s without progress: unknown
		std::vector<std::string> texts;
		Run(e, 1200, 28.0, 31.0, [](double) { return 10.0; }, done, &texts);
		CHECK(texts.empty() || texts.size() <= 1); // no estimate from a fresh start for the first seconds (a window of 3 s)
		const auto later = Run(e, 1200, 31.0, 40.0, [](double) { return 10.0; }, done, &texts);
		CHECK(!later.empty() && later.find("min left") != std::string::npos);
	}

	// nearly done
	{
		Estimator e;
		double    done = 0;
		const auto t = Run(e, 1000, 0.1, 99.0, [](double) { return 10.0; }, done);
		CHECK(t == "about 10 s left" || t == "about 5 s left" || t == "almost done");
		const auto fin = Run(e, 1000, 99.0, 99.7, [](double) { return 10.0; }, done);
		CHECK(fin == "almost done");
		CHECK(!e.Update(100000, 1000, 1000).known);
		// and a new round starts clean: nothing for the first seconds again
		CHECK(!e.Update(100100, 0, 500).known && !e.Update(103000, 20, 500).known);
	}

	// a total that grows (more is found) does not make the time jump by more than the smoothing allows
	{
		Estimator e;
		double    done = 0;
		Run(e, 1000, 0.1, 30.0, [](double) { return 10.0; }, done);
		const double a = e.Update(30000, done, 1000).seconds;
		const double b = e.Update(30100, done, 2000).seconds;
		CHECK(b - a < 10.0); // the clock is not set to the new raw value at once
	}

	// the box's gate
	{
		BoxGate g;
		CHECK(!g.Tick(0, true) && !g.Tick(200, true) && g.Tick(300, true)); // 300 ms of need
		CHECK(g.Tick(900, false) && g.Tick(1200, false) && !g.Tick(1400, false)); // held for a second after the last need
		BoxGate h;
		CHECK(!h.Tick(0, true) && !h.Tick(100, false) && !h.Tick(200, true) && !h.Tick(450, true) && h.Tick(500, true)); // a break restarts
		BoxGate i;
		for (uint64_t t = 0; t < 5000; t += 100) {
			CHECK(!i.Tick(t, false)); // nothing needed: never shown, nothing to pay
		}
	}

	// where it shows
	CHECK(PlaceOf(false, true, false, false) == Place::Centre);
	CHECK(PlaceOf(false, true, true, true) == Place::Centre);
	// The game has shown frames (empty ones, before its first draw) while the prepare still holds it: the middle, not the corner.
	CHECK(PlaceOf(true, true, true, false) == Place::Centre);
	CHECK(PlaceOf(true, true, false, false) == Place::Centre);
	CHECK(PlaceOf(true, true, true, true) == Place::Centre);
	CHECK(PlaceOf(true, false, true, false) == Place::Corner);
	CHECK(PlaceOf(true, false, false, true) == Place::Corner);
	CHECK(PlaceOf(true, false, false, false) == Place::None);
	CHECK(PlaceOf(false, false, false, false) == Place::None);
	CHECK(PlaceOf(false, false, true, false) == Place::Corner);
	// The limit of the hold: the middle says so for a while, then the corner takes over.
	CHECK(!GaveUpNotice(0, 5000));
	CHECK(GaveUpNotice(1000, 1000) && GaveUpNotice(1000, 1000 + kGaveUpNoticeMs - 1));
	CHECK(!GaveUpNotice(1000, 1000 + kGaveUpNoticeMs) && !GaveUpNotice(5000, 4000));

	// one dialog: the bar never goes back while work goes on, a new total only slows it, finished starts a new bar
	{
		Bar b;
		CHECK(b.Update(0.2, true) == 0.2 && b.Update(0.5, true) == 0.5);
		CHECK(b.Update(0.3, true) == 0.5); // the total grew (the list was loaded after the journal): not back
		CHECK(b.Update(0.7, true) == 0.7 && b.Update(1.0, true) == 1.0);
		CHECK(b.Update(1.0, false) == 0.0 && b.Update(0.1, true) == 0.1); // finished: the next work is a new bar
		CHECK(b.Update(7.0, true) == 1.0 && b.Update(-1.0, true) == 1.0);
		Bar c; // other work begins without a gap in between (fewer done than before): a new bar, not the old full one
		CHECK(c.Update(1.0, true, 430) == 1.0 && c.Update(0.1, true, 30) == 0.1 && c.Update(0.05, true, 31) == 0.1);
	}
	// one dialog: a phase that ends and the next that starts never close the card; only a real end does, after the grace
	{
		Presence p;
		uint64_t t = 0;
		bool closed_between = false;
		for (int phase = 0; phase < 4; phase++) {
			for (int i = 0; i < 30; i++, t += 100) {
				closed_between = closed_between || (p.Tick(t, Place::Centre) != Place::Centre);
			}
			for (int i = 0; i < 12; i++, t += 100) { // a gap of 1.2 s between two phases: nothing wanted
				closed_between = closed_between || (p.Tick(t, Place::None) != Place::Centre);
			}
		}
		CHECK(!closed_between);
		CHECK(p.Tick(t, Place::None) == Place::Centre);                       // still within the grace
		CHECK(p.Tick(t + 1600, Place::None) == Place::None);                  // really over
		// the card hands over to the box only when the box is what is wanted (builds that go on behind the game)
		Presence q;
		CHECK(q.Tick(0, Place::Centre) == Place::Centre && q.Tick(100, Place::Corner) == Place::Corner);
		CHECK(q.Tick(200, Place::None) == Place::None);
		// a box never turns into the card by itself and a box that ends is gone at once (its own gate holds it a second)
		Presence r;
		CHECK(r.Tick(0, Place::Corner) == Place::Corner && r.Tick(100, Place::None) == Place::None);
		// the place with the whole list not yet built: the card, whatever the game has shown
		CHECK(PlaceOf(true, true, true, true) == Place::Centre && PlaceOf(false, true, false, false) == Place::Centre);
		// and the box only for builds after it
		CHECK(PlaceOf(true, false, true, false) == Place::Corner && PlaceOf(true, false, false, true) == Place::Corner);
	}

	// bar, percent and count tell one story: the count's fraction, whatever the kinds weigh (the case of 279 / 430 shown full)
	{
		Work w;
		w.shaders_total = 300; w.pipelines_total = 100; w.kernels_total = 30; // 430 builds
		w.shaders_done = 279; // all of what is done are the cheap kind: weighted it would look further than the count
		CHECK(std::abs(CountFraction(w) - 279.0 / 430.0) < 1e-9);
		w.shaders_done = 100; w.pipelines_done = 79; w.kernels_done = 100 - 100 + 0;
		CHECK(std::abs(CountFraction(w) - 179.0 / 430.0) < 1e-9 && std::abs(Fraction(w) - CountFraction(w)) > 0.01); // they differ
		Work none;
		CHECK(CountFraction(none) == 1.0);
		// the card's own sequence: a finished session left the bar full; other work begins with 279 of 430 done
		Bar bar;
		CHECK(bar.Update(CountFraction(Work {430, 430, 0, 0, 0, 0}), true, 430) == 1.0);
		Work again;
		again.shaders_total = 300; again.pipelines_total = 100; again.kernels_total = 30; again.shaders_done = 279;
		const double shown = bar.Update(CountFraction(again), true, 279);
		CHECK(std::abs(shown - 279.0 / 430.0) < 1e-9); // 65 %, as the count says, not 100 %
		CHECK(std::lround(shown * 100.0) == 65);
	}

	// the time line is never blank for long: estimating... until the rate is known
	CHECK(!ShowEstimating(false, 2999) && ShowEstimating(false, 3000) && !ShowEstimating(true, 60000));
	CHECK(std::string(kEstimatingText) == "estimating...");
	// honest count: more work found (the list read after the journal) lowers the fraction instead of leaving it full
	{
		Work w;
		w.shaders_total = 1; w.shaders_done = 1; // the journal's one item, before the list is counted
		CHECK(CountFraction(w) == 1.0);
		w.shaders_total = 5487; // the list is queued
		CHECK(CountFraction(w) < 0.001);
	}

	// one dialog: the card stays in the middle after the first draw is let go, until the list is built (the user's stages:
	// journal, scene, rest); it is handed to the box once, and only when what is left is long
	{
		CardHold h;
		uint64_t t = 0;
		// held: the card
		CHECK(h.Tick(t, true, true, false, false, 0) == Place::Centre);
		// released at 7.5 s with a part of the list still to build, time unknown: the same card stays
		for (t = 7500; t < 12000; t += 100) {
			CHECK(h.Tick(t, false, true, false, false, 0) == Place::Centre);
		}
		CHECK(h.Tick(t, false, true, false, true, 30.0) == Place::Centre); // 30 s left: stays
		CHECK(h.Tick(t + 100, false, false, false, true, 0) == Place::None); // built: gone, no box
		// a long rest (minutes left): handed to the box once, and it stays the box
		CardHold g;
		CHECK(g.Tick(0, true, true, false, false, 0) == Place::Centre);
		CHECK(g.Tick(8000, false, true, false, true, 600.0) == Place::Corner);
		CHECK(g.Tick(8100, false, true, false, true, 10.0) == Place::Corner); // never back to the middle
		CHECK(g.Tick(60000, false, false, false, true, 0) == Place::None);
		// too long after the release: handed over whatever the estimate
		CardHold k;
		CHECK(k.Tick(0, true, true, false, false, 0) == Place::Centre);
		CHECK(k.Tick(1000, false, true, false, false, 0) == Place::Centre);
		CHECK(k.Tick(1000 + CardHold::kStayMaxMs, false, true, false, false, 0) == Place::Corner);
		// a game that waits for a build is the box, not the card
		CardHold w;
		CHECK(w.Tick(0, false, false, true, false, 0) == Place::Corner);
		// builds that come up in play (nothing was held): the box, never the card
		CardHold p;
		CHECK(p.Tick(0, false, true, false, false, 0) == Place::Corner && p.Tick(5000, false, true, false, true, 5.0) == Place::Corner);
	}

	// a tail that never finishes (5522 of 5524, the run of the warm start) is no work to show
	CHECK(IsTail(5522, 5524) && IsTail(5524, 5524) && IsTail(97, 100) && IsTail(0, 3));
	CHECK(!IsTail(5400, 5524) && !IsTail(0, 100) && !IsTail(90, 100) && !IsTail(5000, 5524));
	{
		CardHold h; // the card for the real work, none for the tail
		CHECK(h.Tick(0, true, true, false, false, 0) == Place::Centre);
		CHECK(h.Tick(5000, false, !IsTail(5522, 5524), false, false, 0) == Place::None);
	}
	// ... but only when it STANDS: a few live builds in play that go on are work for the box
	{
		TailWatch w; // the warm start's tail: 2 left, nothing moves
		CHECK(!w.Tick(0, 5522, 5524));
		CHECK(!w.Tick(TailWatch::kTailStallMs - 1, 5522, 5524));
		CHECK(w.Tick(TailWatch::kTailStallMs, 5522, 5524));
		CHECK(w.Tick(90000, 5522, 5524));
		CHECK(!w.Tick(90100, 5523, 5524)); // one finished: it moves again, not a tail until it stands again
		CHECK(w.Tick(90100 + TailWatch::kTailStallMs, 5523, 5524));
		CHECK(w.Tick(90200 + TailWatch::kTailStallMs, 5524, 5524)); // all built: nothing to show
		TailWatch p; // a level in play asks for 2 more: the total grows, they build within seconds: shown all the time
		uint64_t t = 200000, done = 5524, total = 5526;
		for (int i = 0; i < 2; i++, t += 2500, done++) {
			CHECK(!p.Tick(t, done, total));
			CHECK(!p.Tick(t + 2000, done, total));
		}
		CHECK(p.Tick(t, done, total)); // done
		TailWatch b; // a big rest is never a tail, however long it stands
		CHECK(!b.Tick(0, 5000, 5524) && !b.Tick(600000, 5000, 5524));
		TailWatch g; // three of three that never start: a tail after the stall
		CHECK(!g.Tick(0, 0, 3) && g.Tick(TailWatch::kTailStallMs, 0, 3));
		// with the card: the live build that goes on keeps the box; the stood tail lets it go
		CardHold h;
		TailWatch tw;
		CHECK(h.Tick(0, false, !tw.Tick(0, 5524, 5526), false, false, 0) == Place::Corner);
		CHECK(h.Tick(3000, false, !tw.Tick(3000, 5525, 5526), false, false, 0) == Place::Corner);
		CHECK(h.Tick(9000, false, !tw.Tick(9000, 5525, 5526), false, false, 0) == Place::None);
	}

	std::printf("ProgressEtaTests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
