// psm_order: which encoder wrote a piece of memory, and what a pass's vertex stages wait for.
#include "graphics/psm/psm_order.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm;

PSM_TEST(marks_by_page) {
	WriteMarks m;
	PSM_EQ(m.Newest(0x1000, 0x2000), uint64_t {0});
	m.Note(0x10000, 0x10010, 5);
	m.Note(0x12ff0, 0x14000, 7);
	PSM_EQ(m.Newest(0x10800, 0x10900), uint64_t {5}); // the same page
	PSM_EQ(m.Newest(0x11000, 0x12000), uint64_t {0});
	PSM_EQ(m.Newest(0x11000, 0x12001), uint64_t {7});
	PSM_EQ(m.Newest(0x10000, 0x14000), uint64_t {7});
	PSM_EQ(m.Newest(0x14000, 0x15000), uint64_t {0});
	m.Note(0x10000, 0x10010, 3); // an older one does not take it back
	PSM_EQ(m.Newest(0x10000, 0x10010), uint64_t {5});
	// What was answered before is not kept past a new write.
	m.Note(0x11000, 0x11004, 9);
	PSM_EQ(m.Newest(0x11000, 0x12000), uint64_t {9});
	PSM_EQ(m.Newest(0x11000, 0x11000), uint64_t {0}); // nothing
}

PSM_TEST(marks_far_and_wide) {
	WriteMarks m;
	m.Note(0x500000000, 0x500001000, 4);
	PSM_EQ(m.Newest(0x540000000, 0x540001000), uint64_t {4}); // 1 GiB on: the same slot
	PSM_EQ(m.Newest(0, WriteMarks::Most + 1), UINT64_MAX);    // too large to say
	m.Note(0, WriteMarks::Most + 1, 6);                       // too large to note: everything
	PSM_EQ(m.Newest(0x700000000, 0x700000004), uint64_t {6});
	m.NoteAnywhere(8);
	PSM_EQ(m.Newest(0x700000000, 0x700000004), uint64_t {8});
}

// A dispatch's writes are noted when its resources are resolved; other encoders may begin before it is encoded.
PSM_TEST(pending_writes) {
	WriteMarks    m;
	PendingWrites p;
	p.Add(0x1000, 0x2000, 4, m);
	PSM_EQ(m.Newest(0x1000, 0x2000), uint64_t {4});
	p.Began(4, m);
	p.Began(5, m); // an upload came between
	PSM_EQ(m.Newest(0x1000, 0x2000), uint64_t {5});
	p.Settle(6, m);
	PSM_EQ(m.Newest(0x1000, 0x2000), uint64_t {6});
	p.Began(7, m);
	PSM_EQ(m.Newest(0x1000, 0x2000), uint64_t {6}); // settled
	p.Add(0x3000, 0x4000, 8, m);
	for (uint64_t e = 8; e < 20; e++) {
		p.Began(e, m);
	}
	PSM_EQ(m.Newest(0x3000, 0x4000), uint64_t {10}); // nobody settled it
	PSM_EQ(p.Size(), size_t {0});
	p.Add(0x5000, 0x6000, 30, m);
	p.Settle(29, m); // noted for the one after: it stays there
	PSM_EQ(m.Newest(0x5000, 0x6000), uint64_t {30});
}

PSM_TEST(vertex_order) {
	VertexOrder o;
	o.Begin(100);
	PSM_EQ(o.Needs(0, 0), uint64_t {0});
	PSM_EQ(o.Needs(40, 50), uint64_t {0}); // complete
	PSM_EQ(o.Needs(60, 50), uint64_t {60});
	PSM_EQ(o.Needs(60, 50), uint64_t {0}); // once
	PSM_EQ(o.Needs(55, 50), uint64_t {0}); // 60 is behind it
	PSM_EQ(o.Needs(90, 50), uint64_t {90});
	PSM_EQ(o.Needs(100, 50), uint64_t {99}); // not itself
	PSM_EQ(o.Needs(UINT64_MAX, 50), uint64_t {0});
	PSM_EQ(o.Waits(), uint64_t {99});
	o.Begin(101);
	PSM_EQ(o.Waits(), uint64_t {0});
	PSM_EQ(o.Needs(UINT64_MAX, 50), uint64_t {100});
	// Older than the fences reach back: the oldest of them, which is behind it.
	o.Begin(1000);
	PSM_EQ(o.Needs(60, 50), uint64_t {1000 - VertexOrder::Fences + 1});
	PSM_EQ(o.Needs(61, 50), uint64_t {0});
	PSM_EQ(o.Needs(1000 - VertexOrder::Fences + 2, 50), uint64_t {1000 - VertexOrder::Fences + 2});
}

PSM_TEST_MAIN()
