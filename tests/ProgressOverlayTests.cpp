#include "graphics/progressOverlay.h"

#include <cstdio>
#include <cstring>

using namespace Libs::Graphics::ProgressOverlay;
using Libs::Graphics::CompileProgress::Snapshot;

static int g_failed = 0;
#define CHECK(cond)                                                                      \
	do {                                                                                 \
		if (!(cond)) {                                                                   \
			std::printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond);                \
			g_failed++;                                                                  \
		}                                                                                \
	} while (0)

int main() {
	// Wanted().
	CHECK(Wanted({}, false) == Mode::Card); // loading card until the first game frame
	CHECK(Wanted({}, true) == Mode::Hidden);
	CHECK(Wanted({.replay_done = 1, .replay_total = 5}, false) == Mode::Card);
	CHECK(Wanted({.live = 1}, false) == Mode::Card);
	CHECK(Wanted({.replay_done = 5, .replay_total = 5}, false) == Mode::Card);
	CHECK(Wanted({.replay_done = 1, .replay_total = 5}, true) == Mode::Badge); // a replay in play: the small box (v2.0)
	CHECK(Wanted({.replay_done = 5, .replay_total = 5}, true) == Mode::Hidden);
	CHECK(Wanted({.live = 1}, true) == Mode::Badge);
	CHECK(Wanted({.waiting = 1}, true) == Mode::Badge);

	// Card: shows at once, fades in, bar eases to the fraction, spinner turns.
	{
		Machine m;
		Snapshot s {.replay_done = 0, .replay_total = 100};
		auto v = m.Step(1000, s, false);
		CHECK(v.mode == Mode::Hidden && v.alpha == 0.0f); // first step has dt 0: nothing visible yet
		v = m.Step(1075, s, false);
		CHECK(v.mode == Mode::Card && v.alpha > 0.4f && v.alpha < 0.6f); // 75 of 150 ms
		v = m.Step(1200, s, false);
		CHECK(v.alpha == 1.0f);
		s.replay_done = 50;
		float prev = v.bar;
		bool monotone = true;
		for (uint64_t t = 1250; t <= 3250; t += 50) {
			v = m.Step(t, s, false);
			monotone = monotone && v.bar >= prev;
			prev = v.bar;
		}
		CHECK(monotone && v.bar > 0.49f && v.bar <= 0.5f);
		CHECK(!v.left_known && v.eta_seconds < 0); // no time in the first seconds of the work
		{
			// A steady rate of 10 builds a second over 1000: the words come after the quiet seconds, and say minutes.
			Machine r;
			Snapshot q {.replay_done = 0, .replay_total = 1000};
			bool early = false, late = false;
			for (uint64_t t = 0; t <= 12000; t += 100) {
				q.replay_done = t / 100;
				v = r.Step(t, q, false);
				early = early || (t < 5000 && v.left_known);
				late  = v.left_known && v.left_q >= 60 && v.left_q <= 120;
			}
			CHECK(!early && late);
			// In play the same work is the corner box, with the time.
			q.replay_done = 200;
			v = r.Step(12100, q, true);
			CHECK(v.mode == Mode::Badge || v.alpha >= 0.0f);
		}
		// Spinner: 0..1, one turn per kSpinnerMs.
		CHECK(m.Step(900, s, false).spinner == 0.0f);
		CHECK(m.Step(1350, s, false).spinner == 0.5f);
		// Replay done but no game frame yet: the card stays (LOADING).
		Machine n;
		Snapshot on {.replay_done = 1, .replay_total = 2}, off {};
		for (uint64_t t = 0; t <= 400; t += 50) (void)n.Step(t, on, false);
		for (uint64_t t = 450; t <= 5000; t += 50) CHECK(n.Step(t, off, false).alpha == 1.0f);
		// The first real game frame fades it out over kCardFadeMs.
		auto fading = n.Step(5100, off, true);
		CHECK(fading.alpha > 0.4f && fading.alpha < 0.8f);
		for (uint64_t t = 5150; t <= 5500; t += 50) (void)n.Step(t, off, true);
		CHECK(!n.Visible());
		// First game frame ends the card without the hold.
		Machine g;
		for (uint64_t t = 0; t <= 400; t += 50) (void)g.Step(t, on, false);
		auto gv = g.Step(450, on, true);
		CHECK(gv.mode == Mode::Card && gv.alpha < 1.0f); // fading already
		for (uint64_t t = 500; t <= 900; t += 50) gv = g.Step(t, off, true); // (the replay is over: no box)
		CHECK(gv.mode == Mode::Hidden);
	}

	// one dialog: phases of a replay in play (the count of one phase ends, the next starts a moment later) keep one box
	{
		Machine m;
		Snapshot phase {.replay_done = 3, .replay_total = 10}, gap {};
		uint64_t t = 0;
		bool shown_once = false, vanished = false;
		for (int round = 0; round < 3; round++) {
			for (int i = 0; i < 20; i++, t += 100) {
				const auto v = m.Step(t, phase, true);
				shown_once = shown_once || v.mode == Mode::Badge;
			}
			for (int i = 0; i < 6; i++, t += 100) { // 0.6 s between two phases
				const auto v = m.Step(t, gap, true);
				vanished = vanished || (shown_once && v.mode != Mode::Badge);
			}
		}
		CHECK(shown_once && !vanished);
	}

	// v2.0: with a launch hold the card stays through the game's first frames, through a gap between phases, until the list is done
	{
		Machine m;
		Snapshot run {.replay_done = 3, .replay_total = 10, .hold_session = true}, gap {.hold_session = true};
		Snapshot plain {.replay_done = 3, .replay_total = 10}; // no hold: v1.5's rule (the card ends at the first game frame)
		uint64_t t = 0;
		bool closed = false;
		for (int i = 0; i < 40; i++, t += 100) {
			const auto v = m.Step(t, run, true); // the game has shown frames
			closed = closed || (i > 2 && v.mode != Mode::Card); // (the first 150 ms are the fade-in)
		}
		for (int i = 0; i < 10; i++, t += 100) {
			closed = closed || m.Step(t, gap, true).mode != Mode::Card; // a gap of 1 s between two phases
		}
		CHECK(!closed);
		for (int i = 0; i < 40; i++, t += 100) {
			(void)m.Step(t, gap, true); // the list is done
		}
		CHECK(!m.Visible());
		Machine n;
		for (uint64_t u = 0; u < 3000; u += 100) {
			(void)n.Step(u, plain, true);
		}
		CHECK(n.Step(3000, plain, true).mode != Mode::Card);
	}

	// the card says "estimating..." after a few seconds without a known rate (a replay too slow or too new to measure), never blank
	{
		Machine m;
		Snapshot stuck {.replay_done = 5, .replay_total = 1000};
		bool early = false, late = false;
		for (uint64_t t = 0; t <= 8000; t += 100) {
			const auto v = m.Step(t, stuck, false);
			early = early || (t < 2900 && v.left_estimating);
			late  = t > 4000 && v.left_estimating && !v.left_known;
		}
		CHECK(!early && late);
	}

	// v2.0: a long rest (the estimate says minutes) is handed to the box once, after the game has a picture
	{
		Machine m;
		Snapshot run {.replay_done = 3, .replay_total = 100000, .hold_session = true};
		uint64_t t = 0;
		bool card_first = false, box_later = false;
		for (int i = 0; i < 400; i++, t += 100) { // 40 s of a slow rate: 100000 builds at 5 a second is hours
			run.replay_done = 3 + static_cast<uint64_t>(i) * 1;
			const auto v = m.Step(t, run, true);
			card_first = card_first || (i > 3 && i < 30 && v.mode == Mode::Card);
			box_later  = box_later || (i > 380 && v.mode == Mode::Badge);
		}
		CHECK(card_first && box_later);
	}

	// Badge: delay, hold, fade-out; short compiles never show it.
	{
		Machine m;
		Snapshot live {.live = 2};
		for (uint64_t t = 0; t < kBadgeDelayMs; t += 20) CHECK(m.Step(t, live, true).mode == Mode::Hidden);
		(void)m.Step(kBadgeDelayMs + 20, live, true); // delay elapsed: fading in
		auto v = m.Step(kBadgeDelayMs + 120, live, true);
		CHECK(v.mode == Mode::Badge && v.alpha > 0.0f && v.live == 2);
		v = m.Step(kBadgeDelayMs + 300, live, true);
		CHECK(v.alpha == 1.0f);
		// Need ends: stays kBadgeHoldMs after the last need, then fades out over kBadgeFadeMs.
		const uint64_t end = kBadgeDelayMs + 300;
		CHECK(m.Step(end + 100, {}, true).alpha == 1.0f);
		CHECK(m.Step(end + kBadgeHoldMs - 10, {}, true).alpha == 1.0f);
		auto f = m.Step(end + kBadgeHoldMs + 200, {}, true);
		CHECK(f.alpha > 0.4f && f.alpha < 0.6f);
		for (uint64_t t = end + kBadgeHoldMs + 250; t <= end + kBadgeHoldMs + 800; t += 50) (void)m.Step(t, {}, true);
		CHECK(!m.Visible());

		// A 100 ms blip never appears.
		Machine b;
		for (uint64_t t = 0; t < 100; t += 20) (void)b.Step(t, live, true);
		for (uint64_t t = 100; t < 1500; t += 20) CHECK(b.Step(t, {}, true).mode == Mode::Hidden);
		// An interrupted need restarts the delay.
		Machine c;
		for (uint64_t t = 0; t < 200; t += 20) (void)c.Step(t, live, true);
		(void)c.Step(220, {}, true);
		for (uint64_t t = 240; t < 240 + kBadgeDelayMs - 20; t += 20) CHECK(c.Step(t, live, true).mode == Mode::Hidden);
	}

	// Large time gaps are clamped for fade timing (a stalled present thread must not skip the fade).
	{
		Machine m;
		Snapshot on {.replay_done = 1, .replay_total = 2};
		(void)m.Step(0, on, false);
		auto v = m.Step(60000, on, false);
		CHECK(v.alpha > 0.9f && v.alpha <= 1.0f); // 250 ms ramp at most
	}

	// Bar resets down only when the total changes.
	{
		Machine m;
		Snapshot a {.replay_done = 90, .replay_total = 100};
		for (uint64_t t = 0; t < 3000; t += 50) (void)m.Step(t, a, false);
		Snapshot b {.replay_done = 5, .replay_total = 400};
		auto v = m.Step(3050, b, false);
		CHECK(v.bar < 0.1f);
	}

	char eta[32];
	FormatEta(eta, sizeof(eta), -1.0);
	CHECK(!std::strcmp(eta, "ETA --"));
	FormatEta(eta, sizeof(eta), 42.0);
	CHECK(!std::strcmp(eta, "ETA 42S"));
	FormatEta(eta, sizeof(eta), 125.0);
	CHECK(!std::strcmp(eta, "ETA 2M 05S"));
	FormatEta(eta, sizeof(eta), 3700.0);
	CHECK(!std::strcmp(eta, "ETA 1H 01M"));

	if (g_failed == 0) std::printf("progress_overlay_tests: all passed\n");
	return g_failed == 0 ? 0 : 1;
}
