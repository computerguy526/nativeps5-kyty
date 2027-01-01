// psm_order: which encoder touched a piece of memory, and what an encoder waits for.
#include "graphics/psm/psm_order.h"
#include "psm_test.h"

#include <random>
#include <utility>

using namespace Libs::Graphics::Psm;

static Mark S(uint64_t strict, uint64_t loose = 0) { return {strict, loose}; }

PSM_TEST(marks_by_page) {
	WriteMarks m;
	PSM_CHECK(m.Newest(0x1000, 0x2000) == S(0));
	PSM_CHECK(!m.Known(0x1000, 0x2000));
	m.Note(0x10000, 0x10010, 5);
	m.Note(0x12ff0, 0x14000, 7);
	PSM_CHECK(m.Newest(0x10800, 0x10900) == S(5)); // the same page
	PSM_CHECK(m.Newest(0x11000, 0x12000) == S(0));
	PSM_CHECK(m.Newest(0x11000, 0x12001) == S(7));
	PSM_CHECK(m.Newest(0x10000, 0x14000) == S(7));
	PSM_CHECK(!m.Known(0x10000, 0x14000)); // 0x11000 never was
	PSM_CHECK(m.Known(0x12000, 0x14000));
	PSM_CHECK(m.Newest(0x14000, 0x15000) == S(0));
	m.Note(0x10000, 0x10020, 3); // an older one does not take it back
	PSM_CHECK(m.Newest(0x10000, 0x10010) == S(5));
	// What was answered before is not kept past a new write.
	m.Note(0x11000, 0x11004, 9);
	PSM_CHECK(m.Newest(0x11000, 0x12000) == S(9));
	PSM_CHECK(m.Newest(0x11000, 0x11000) == S(0)); // nothing
	PSM_CHECK(m.Known(0x10000, 0x14000));
}

PSM_TEST(marks_far_and_wide) {
	WriteMarks m;
	m.Note(0x500000000, 0x500001000, 4);
	PSM_CHECK(m.Newest(0x540000000, 0x540001000) == S(4)); // 1 GiB on: the same slot
	PSM_CHECK(m.Newest(0, WriteMarks::Most + 1) == S(AnyEncoder)); // too large to say
	PSM_CHECK(!m.Known(0, WriteMarks::Most + 1));
	m.Note(0, WriteMarks::Most + 1, 6); // too large to note: everything
	PSM_CHECK(m.Newest(0x700000000, 0x700000004) == S(6));
	m.NoteAnywhere(8);
	PSM_CHECK(m.Newest(0x700000000, 0x700000004) == S(8));
	m.NoteAnywhere(7);
	PSM_CHECK(m.Newest(0x700000000, 0x700000004) == S(8));
}

PSM_TEST(marks_of_both_kinds) {
	WriteMarks m;
	m.Note(0x1000, 0x2000, 5);
	m.Note(0x2000, 0x3000, 6, true);
	PSM_CHECK(m.Newest(0x1000, 0x3000) == S(5, 6));
	PSM_CHECK(m.Newest(0x2000, 0x3000) == S(0, 6));
	m.Note(0x2000, 0x3000, 7);
	PSM_CHECK(m.Newest(0x1000, 0x3000) == S(7)); // the newer one was behind the loose one
	m.Note(0x1000, 0x2000, 8, true);
	PSM_CHECK(m.Newest(0x1000, 0x3000) == S(7, 8));
}

PSM_TEST(mark_groups_keep_both_kinds_and_coverage) {
	constexpr uint64_t page = 4096, group = 64 * page, alias = 1ull << 30;
	WriteMarks m(true);
	m.Note(group, 2 * group - page, 10);
	m.Note(0, page, 99); // must not leak into a partial leading group
	m.Note(2 * group + page, 3 * group, 100, true);
	PSM_CHECK(!m.Known(group, 2 * group));
	m.Note(2 * group - 1, 2 * group, 12, true);
	PSM_CHECK(m.Known(group, 2 * group));
	PSM_CHECK(m.Newest(group - 1, 2 * group + 1) == S(10, 12));
	m.Note(alias + 2 * group - 1, alias + 2 * group, 13);
	PSM_CHECK(m.Newest(group, 2 * group) == S(13)); // last loose mark overwritten via an alias
	m.Note(group, 2 * group, 14, true);
	PSM_CHECK(m.Newest(group, 2 * group) == S(0, 14));
	m.NoteAnywhere(21);
	PSM_CHECK(m.Newest(group, 2 * group) == S(21, 14));
	PSM_CHECK(!m.Known(group, 2 * group + 1)); // wide marks do not fill holes
	m.Note(alias - group, alias + group, 30);
	PSM_CHECK(m.Known(alias - group, alias + group));
	PSM_CHECK(m.Newest(alias - group, alias + group) == S(99));
}

PSM_TEST(mark_groups_match_the_page_scan) {
	WriteMarks flat(false), groups(true);
	std::mt19937_64 rng(829);
	constexpr uint64_t sizes[] = {1, 4095, 4096, 262143, 262144, 262145, 700000,
	                              16ull << 20, WriteMarks::Most, WriteMarks::Most + 1};
	const auto compare = [&](uint64_t lo, uint64_t hi) {
		PSM_CHECK(flat.Newest(lo, hi) == groups.Newest(lo, hi));
		PSM_EQ(flat.Known(lo, hi), groups.Known(lo, hi));
	};
	for (int i = 0; i < 3000; i++) {
		const auto lo = rng() % (1ull << 32);
		const auto hi = lo + sizes[rng() % 7];
		const auto mark = rng() % 8192; // out of order too
		const bool loose = (rng() & 1u) != 0;
		for (auto* table: {&flat, &groups}) {
			table->Note(lo, hi, mark, loose);
			if (i % 79 == 0) table->Note(0, WriteMarks::Most + 1, i, loose);
			if (i % 113 == 0) table->NoteAnywhere(i);
		}
		compare(lo, hi);
		compare(lo + (1ull << 30), lo + (1ull << 30) + sizes[rng() % std::size(sizes)]);
		compare(0, 16ull << 20); // reused after each generation change
	}
	compare(UINT64_MAX - WriteMarks::Most, UINT64_MAX);
	compare(9, 9);
	compare(10, 9);
}

// A dispatch's writes are noted when its resources are resolved; other encoders may begin before it is encoded.
PSM_TEST(pending_writes) {
	WriteMarks    m;
	PendingWrites p;
	p.Add(0x1000, 0x2000, 4, false, m);
	PSM_CHECK(m.Newest(0x1000, 0x2000) == S(4));
	p.Began(4, false, m);
	p.Began(5, false, m); // an upload came between
	PSM_CHECK(m.Newest(0x1000, 0x2000) == S(5));
	p.Settle(6, true, m);
	PSM_CHECK(m.Newest(0x1000, 0x2000) == S(0, 6));
	p.Began(7, false, m);
	PSM_CHECK(m.Newest(0x1000, 0x2000) == S(0, 6)); // settled
	p.Add(0x3000, 0x4000, 8, false, m);
	for (uint64_t e = 8; e < 20; e++) {
		p.Began(e, false, m);
	}
	PSM_CHECK(m.Newest(0x3000, 0x4000) == S(10)); // nobody settled it
	PSM_EQ(p.Size(), size_t {0});
	p.Add(0x5000, 0x6000, 30, false, m);
	p.Settle(29, false, m); // noted for the one after: it stays there
	PSM_CHECK(m.Newest(0x5000, 0x6000) == S(30));
}

PSM_TEST(order_strict) {
	EncoderOrder o;
	o.Begin(100);
	PSM_CHECK(o.Needs(S(0), 0) == S(0));
	PSM_CHECK(o.Needs(S(40), 50) == S(0)); // complete
	PSM_CHECK(o.Needs(S(60), 50) == S(60));
	PSM_CHECK(o.Needs(S(60), 50) == S(0)); // once
	PSM_CHECK(o.Needs(S(55), 50) == S(0)); // 60 is behind it
	PSM_CHECK(o.Needs(S(90), 50) == S(90));
	PSM_CHECK(o.Needs(S(100), 50) == S(AnyEncoder)); // itself, or the one before: everything
	PSM_CHECK(o.Needs(S(AnyEncoder), 50) == S(0));
	PSM_EQ(o.Strict(), uint64_t {99});
	o.Begin(101);
	PSM_EQ(o.Strict(), uint64_t {0});
	PSM_CHECK(o.Needs(S(AnyEncoder), 50) == S(AnyEncoder));
	PSM_CHECK(o.Needs(S(99, 98), 50) == S(0));
	// Older than the fences reach back: everything.
	o.Begin(1000);
	PSM_CHECK(o.Needs(S(60), 50) == S(AnyEncoder));
	PSM_CHECK(o.Needs(S(999), 50) == S(0));
	// Everything before it is complete.
	o.Begin(1001);
	PSM_CHECK(o.Needs(S(AnyEncoder), 1000) == S(AnyEncoder)); // not known: asked for all the same
	o.Begin(1002);
	PSM_CHECK(o.Needs(S(1000, 1001), 1001) == S(0));
}

PSM_TEST(order_loose) {
	EncoderOrder o;
	o.Begin(100);
	// A loose encoder says nothing of the strict ones before it.
	PSM_CHECK(o.Needs(S(0, 90), 50) == S(0, 90));
	PSM_CHECK(o.Needs(S(80), 50) == S(80));
	PSM_CHECK(o.Needs(S(80, 90), 50) == S(0));
	PSM_CHECK(o.Needs(S(0, 85), 50) == S(0)); // 90 is behind it
	// A strict one is behind the loose ones before it.
	PSM_CHECK(o.Needs(S(95, 93), 50) == S(95));
	PSM_CHECK(o.Needs(S(0, 94), 50) == S(0));
	PSM_CHECK(o.Needs(S(0, 97), 50) == S(0, 97));
	PSM_CHECK(o.Needs(S(96), 50) == S(96)); // not behind 97
	// Its own writes.
	PSM_CHECK(o.Needs(S(0, 100), 50) == S(0));
	// A loose encoder: behind the loose one before it from the start.
	o.Begin(120, 110);
	PSM_CHECK(o.Needs(S(0, 110), 50) == S(0));
	PSM_CHECK(o.Needs(S(105), 50) == S(105));
	o.Begin(1000);
	PSM_CHECK(o.Needs(S(0, 60), 50) == S(AnyEncoder));
}

// NPS5_PSM_WAIT_ORDER. A synthetic frame: encoder 1 (a kernel) writes a list, the stream waits on the label behind
// it, encoder 2 (a pass) reads the list in its vertex stage. The model runs an encoder's vertex work as soon as
// what it waits for has run; without a wait it runs first (the GPU overlaps them): it reads the list unwritten.
namespace {
struct Overlap {
	WaitOrder order;
	uint64_t  serial = 0, done = 0; // encoders begun / completed by the GPU
	bool      passed = false;
	// Begins a pass; returns whether its vertex stage sees what all encoders before it wrote.
	bool Pass() {
		serial++;
		if (std::exchange(passed, false)) {
			order.Passed(serial);
		}
		return order.Needs(done); // waits for all before it: sees their writes; else it runs ahead of them
	}
	void Kernel() { serial++; }
	void WaitPassedOnPendingLabel() { passed = true; }
};
} // namespace

PSM_TEST(wait_order_holds_passes_behind_a_passed_wait) {
	Overlap o;
	// Without a wait: nothing is known to be needed (the rule adds no waits to ordinary passes).
	o.Kernel();
	PSM_CHECK(!o.Pass());
	// The race: kernel, wait passed on the pending label, pass. The pass must be held.
	o.Kernel(); // 3
	o.WaitPassedOnPendingLabel();
	PSM_CHECK(o.Pass()); // 4
	PSM_EQ(o.order.mark, 3u);
	// Later passes of the frame stay held until the GPU completed encoder 3.
	PSM_CHECK(o.Pass()); // 5
	o.done = 2;
	PSM_CHECK(o.Pass());
	o.done = 3;
	PSM_CHECK(!o.Pass());
	// A newer wait moves the mark on, an older report does not take it back.
	o.Kernel();
	o.WaitPassedOnPendingLabel();
	PSM_CHECK(o.Pass());
	const auto mark = o.order.mark;
	o.order.Passed(2);
	PSM_EQ(o.order.mark, mark);
	o.done = mark;
	PSM_CHECK(!o.Pass());
	// Encoder 1 as the first pass after a wait: nothing before it.
	WaitOrder first;
	first.Passed(1);
	PSM_CHECK(!first.Needs(0));
	first.Passed(0);
	PSM_CHECK(!first.Needs(0));
}

PSM_TEST_MAIN()
