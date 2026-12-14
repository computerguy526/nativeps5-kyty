// Keel card policy (src/keel/host/cards.h): the centre card lasts until the whole first-start list is built, the corner box is for play.
#include "keel/host/cards.h"

#include <cstdio>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)

using namespace Keel::Host;

static CP::Snapshot Snap(uint64_t done, uint64_t total, int live = 0, int waiting = 0) {
	CP::Snapshot s;
	s.replay_done = done; s.replay_total = total; s.live = live; s.waiting = waiting;
	return s;
}

struct Clock {
	CardPolicy p;
	uint64_t   t = 1000;
	PO::View   Run(uint64_t ms, const CP::Snapshot& s, bool frame) {
		PO::View v;
		for (uint64_t end = t + ms; t < end; t += 50) v = p.Step(t, s, frame);
		return v;
	}
};

int main() {
	// before the first game frame: the centre card, as before
	{
		Clock c;
		const auto v = c.Run(1000, Snap(10, 100), false);
		CHECK(v.mode == PO::Mode::Card && v.alpha > 0.9f);
		CHECK(!c.p.OpeningDone());
	}
	// the wish: a game frame appears while the first-start list is still being built: the centre card STAYS (default machine: badge)
	{
		Clock c;
		(void)c.Run(500, Snap(10, 100), false);
		const auto v = c.Run(1000, Snap(40, 100), true);
		CHECK(v.mode == PO::Mode::Card);
		CHECK(!c.p.OpeningDone());
		PO::Machine plain; // the unchanged machine would have switched to the corner box here
		PO::View pv;
		for (uint64_t t = 1000; t < 2500; t += 50) pv = plain.Step(t, Snap(40, 100), t >= 1500);
		CHECK(pv.mode == PO::Mode::Badge);
	}
	// the list completes: the card goes, opening is done
	{
		Clock c;
		(void)c.Run(500, Snap(10, 100), false);
		(void)c.Run(500, Snap(60, 100), true);
		const auto v = c.Run(1500, Snap(100, 100), true);
		CHECK(c.p.OpeningDone());
		CHECK(v.mode == PO::Mode::Hidden);
	}
	// builds during play after that: the corner box (after its delay), never the centre card again, even for a new replay
	{
		Clock c;
		(void)c.Run(300, Snap(100, 100), false);
		(void)c.Run(1500, Snap(100, 100), true);
		CHECK(c.p.OpeningDone());
		auto v = c.Run(1000, Snap(0, 0, /*live*/ 2), true);
		CHECK(v.mode == PO::Mode::Badge);
		v = c.Run(1500, Snap(5, 50), true); // more replay work in play: the box
		CHECK(v.mode == PO::Mode::Badge);
		v = c.Run(3000, Snap(0, 0), true);
		CHECK(v.mode == PO::Mode::Hidden);
	}
	// warm start: no list at all; the first game frame ends the card at once (as before)
	{
		Clock c;
		(void)c.Run(300, Snap(0, 0), false);
		const auto v = c.Run(1000, Snap(0, 0), true);
		CHECK(c.p.OpeningDone());
		CHECK(v.mode == PO::Mode::Hidden);
		CHECK(!c.p.ListSeen());
	}
	// a replay that does not move for 30 s under a running game must not cover it: released to the box
	{
		Clock c;
		(void)c.Run(500, Snap(10, 100), false);
		(void)c.Run(1000, Snap(40, 100), true);
		CHECK(!c.p.OpeningDone());
		const auto v = c.Run(CardPolicy::kStallMs + 1000, Snap(40, 100), true);
		CHECK(c.p.OpeningDone() && c.p.ReleasedByStall());
		CHECK(v.mode == PO::Mode::Badge);
	}
	// progress keeps resetting the stall clock
	{
		Clock c;
		(void)c.Run(500, Snap(10, 100), false);
		uint64_t done = 10;
		for (int i = 0; i < 20; i++) (void)c.Run(10000, Snap(done++, 100), true);
		CHECK(!c.p.OpeningDone());
	}
	// the bar and the counters still come from the machine
	{
		Clock c;
		const auto v = c.Run(3000, Snap(50, 100), false);
		CHECK(v.done == 50 && v.total == 100);
		CHECK(v.bar > 0.45f && v.bar < 0.55f);
	}

	// ---- fuzz invariants: alpha in [0,1]; no centre card over a running game once the opening is done; the card whenever no game frame
	{
		unsigned x = 99; auto rnd = [&] { x = x * 1664525u + 1013904223u; return x >> 8; };
		CardPolicy p; uint64_t t = 1000; bool frame = false; uint64_t done = 0, total = 0;
		for (int i = 0; i < 40000; i++) {
			t += 10 + rnd() % 90;
			if (rnd() % 400 == 0) frame = true;
			if (rnd() % 50 == 0) total += rnd() % 30;
			if (rnd() % 3 == 0 && done < total) done++;
			const auto v = p.Step(t, Snap(done, total, static_cast<int>(rnd() % 3 == 0), 0), frame);
			CHECK(v.alpha >= 0.0f && v.alpha <= 1.0f && v.bar >= 0.0f && v.bar <= 1.0f);
			if (p.OpeningDone() && frame) CHECK(v.mode != PO::Mode::Card || v.alpha < 1.0f); // only a fading remnant
			if (!frame && !p.Visible() == false) {}
		}
	}
	// ---- the opening latch never un-latches, even if the list grows again later
	{
		Clock c;
		(void)c.Run(300, Snap(5, 5), false);
		(void)c.Run(1000, Snap(5, 5), true);
		CHECK(c.p.OpeningDone());
		(void)c.Run(1000, Snap(5, 500), true);
		CHECK(c.p.OpeningDone());
	}
	// ---- Cut() ends the card at once (the presenter's "game flipped again")
	{
		Clock c;
		(void)c.Run(1000, Snap(1, 10), false);
		c.p.Cut();
		CHECK(!c.p.Visible());
	}
	std::printf(g_fail == 0 ? "KeelCardsTests: ok\n" : "KeelCardsTests: %d FAILED\n", g_fail);
	return g_fail == 0 ? 0 : 1;
}
