// psm_inflight: NPS5_PSM_INFLIGHT, the in-flight write guard's tables (which tick reads a page), per-tick memo, hit ring
// and the stall wait. Synthetic addresses and ticks.
#include "graphics/psm/psm_inflight.h"
#include "psm_test.h"

#include <atomic>
#include <chrono>
#include <thread>

using namespace Libs::Graphics::Psm::Inflight;

namespace {
constexpr uint64_t KiB = 1024, MiB = 1024 * KiB;
// A synthetic GPU timeline: `done` completed ticks.
struct Timeline {
	uint64_t done = 0;
	bool     Pending(uint64_t tick) const { return tick != 0 && tick > done; }
};
} // namespace

PSM_TEST(parse) {
	PSM_CHECK(ParseMode(nullptr) == 0);
	PSM_CHECK(ParseMode("") == 0);
	PSM_CHECK(ParseMode("0") == 0);
	PSM_CHECK(ParseMode("1") == 1);
	PSM_CHECK(ParseMode("2") == 2);
	PSM_CHECK(ParseMode("3") == 3);
	PSM_CHECK(ParseMode("4") == 0);
	PSM_CHECK(ParseMode("x") == 0);
}

PSM_TEST(classes) {
	PSM_CHECK(ClassOf(16) == Cls::Small);
	PSM_CHECK(ClassOf(64 * KiB) == Cls::Small);
	PSM_CHECK(ClassOf(64 * KiB + 1) == Cls::Mid);
	PSM_CHECK(ClassOf(4 * MiB - 1) == Cls::Mid);
	PSM_CHECK(ClassOf(4 * MiB) == Cls::Big);
	PSM_CHECK(ClassOf(2736 * MiB) == Cls::Big);
}

PSM_TEST(write_before_completion_is_a_hit) {
	Table    t;
	Timeline gpu;
	const uint64_t desc = 0x11935d3900; // a small per-draw range
	t.Note(desc, desc + 16 * KiB, 7, 0xc820);
	gpu.done = 6;
	auto h = t.Reader(desc + 100);
	PSM_CHECK(h.tick == 7);
	PSM_CHECK(h.cls == Cls::Small);
	PSM_CHECK(h.program == 0xc820);
	PSM_CHECK(gpu.Pending(h.tick)); // tick 7 still runs: a store here is under GPU work
	gpu.done = 7;
	PSM_CHECK(!gpu.Pending(t.Reader(desc + 100).tick)); // completed: the store is safe
}

PSM_TEST(untouched_pages_are_never_hits) {
	Table t;
	t.Note(0x100000000, 0x100000000 + 32 * KiB, 5);
	PSM_CHECK(t.Reader(0x100000000 + 32 * KiB).tick == 0);  // the next page
	PSM_CHECK(t.Reader(0x100000000 - 1).tick == 0);         // the page before
	PSM_CHECK(t.Reader(0x200000000).tick == 0);             // another chunk
	PSM_CHECK(t.Reader(uint64_t {1} << 41u).tick == 0);     // past the limit
	PSM_CHECK(t.Newest(0x300000000, 0x300000000 + MiB).tick == 0);
}

PSM_TEST(newest_reader_wins) {
	Table t;
	const uint64_t a = 0x40000000;
	t.Note(a, a + 16 * KiB, 9);
	t.Note(a, a + 16 * KiB, 4); // an older tick never lowers it
	PSM_CHECK(t.Reader(a).tick == 9);
	t.Note(a, a + 16 * KiB, 12);
	PSM_CHECK(t.Reader(a).tick == 12);
}

PSM_TEST(big_ranges_kept_per_chunk) {
	Table t;
	const uint64_t heap = 0x1210000000, size = 2736 * MiB; // a heap bound by every draw
	t.Note(heap, heap + size, 30);
	const uint64_t chunks_before = t.Chunks();
	PSM_CHECK(chunks_before == size / (4 * MiB));
	auto h = t.Reader(heap + 1234 * MiB + 77);
	PSM_CHECK(h.tick == 30);
	PSM_CHECK(h.cls == Cls::Big);
	PSM_CHECK(t.Reader(heap + size).tick == 0);
	// A newer small binding inside it is the more precise answer.
	t.Note(heap + 8 * MiB, heap + 8 * MiB + 16 * KiB, 31, 0xabc);
	h = t.Reader(heap + 8 * MiB);
	PSM_CHECK(h.tick == 31 && h.cls == Cls::Small && h.program == 0xabc);
	// An older page entry loses against a newer chunk-wide one.
	t.Note(heap, heap + size, 40);
	h = t.Reader(heap + 8 * MiB);
	PSM_CHECK(h.tick == 40 && h.cls == Cls::Big);
	PSM_CHECK(t.Chunks() == chunks_before); // no new chunk for a range seen before
}

PSM_TEST(ranges_over_chunk_borders) {
	Table t;
	const uint64_t lo = 4 * MiB - 32 * KiB, hi = 4 * MiB + 32 * KiB; // 64 KiB over a 4 MiB border
	t.Note(lo, hi, 3);
	for (uint64_t a = lo; a < hi; a += 16 * KiB) PSM_CHECK(t.Reader(a).tick == 3);
	PSM_CHECK(t.Reader(hi).tick == 0);
	PSM_CHECK(t.Reader(lo - 1).tick == 0);
	// Newest over a range that only partly overlaps.
	PSM_CHECK(t.Newest(hi - 16 * KiB, hi + MiB).tick == 3);
	PSM_CHECK(t.Newest(hi, hi + MiB).tick == 0);
}

PSM_TEST(map_and_unmap_of_a_read_range) {
	Table    t;
	Timeline gpu {10};
	const uint64_t amm = 0xc2e0b70000; // an AMM page remapped by the title
	t.Note(amm, amm + 64 * KiB, 12);
	PSM_CHECK(gpu.Pending(t.Newest(amm + 48 * KiB, amm + 112 * KiB).tick)); // a remap of the second half
	PSM_CHECK(!gpu.Pending(t.Newest(amm + 64 * KiB, amm + 128 * KiB).tick)); // the next 64 KiB: not read
	gpu.done = 12;
	PSM_CHECK(!gpu.Pending(t.Newest(amm, amm + 64 * KiB).tick));
}

PSM_TEST(smallest_class_kept_for_a_tick) {
	Table t;
	const uint64_t a = 0x80000000;
	t.Note(a, a + MiB, 5, 1);         // mid
	t.Note(a, a + 16 * KiB, 5, 2);    // small, same tick: the narrower binding names the page
	auto h = t.Reader(a);
	PSM_CHECK(h.tick == 5 && h.cls == Cls::Small && h.program == 2);
	PSM_CHECK(t.Reader(a + 512 * KiB).cls == Cls::Mid);
}

PSM_TEST(exact_bytes_of_small_ranges) {
	Table t;
	const uint64_t page = 0x1122700000; // a ring of per-draw constants: many small ranges share a page
	t.Note(page + 0x100, page + 0x140, 20); // 64 bytes read by tick 20
	t.Note(page + 0x800, page + 0x900, 21); // 256 bytes read by tick 21
	PSM_CHECK(t.Reader(page + 0x2000).tick == 21);       // the page is read...
	PSM_CHECK(t.Exact(page + 0x2000, 10) == 0);           // ...but not these bytes: a neighbour, no conflict
	PSM_CHECK(t.Exact(page + 0x100, 10) == 20);
	PSM_CHECK(t.Exact(page + 0x13f, 10) == 20);
	PSM_CHECK(t.Exact(page + 0x140, 10) == 0);            // one past the end
	PSM_CHECK(t.Exact(page + 0x8ff, 10) == 21);
	PSM_CHECK(t.Exact(page + 0x100, 20) == 0);            // tick 20 completed
	PSM_CHECK(t.Exact(page + 0x880, 20) == 21);
	PSM_CHECK(t.Exact(page + 0x880, 21) == 0);
}

PSM_TEST(exact_over_a_page_border) {
	Table t;
	const uint64_t lo = 0x2000000000 + 16 * KiB - 32, hi = lo + 64; // 32 bytes in each of two pages
	t.Note(lo, hi, 5);
	PSM_CHECK(t.Exact(lo, 0) == 5);
	PSM_CHECK(t.Exact(lo + 31, 0) == 5);
	PSM_CHECK(t.Exact(lo + 32, 0) == 5);  // first byte of the second page
	PSM_CHECK(t.Exact(hi - 1, 0) == 5);
	PSM_CHECK(t.Exact(hi, 0) == 0);
	PSM_CHECK(t.Exact(lo - 1, 0) == 0);
}

PSM_TEST(exact_not_kept_for_mid_and_big) {
	Table t;
	t.Note(0x3000000000, 0x3000000000 + MiB, 7); // a vertex stream: page-level only
	PSM_CHECK(t.Reader(0x3000000000 + 100).tick == 7);
	PSM_CHECK(t.Exact(0x3000000000 + 100, 0) == 0);
}

PSM_TEST(exact_slots_recycle) {
	Table t;
	const uint64_t page = 0x4000000000;
	for (uint64_t i = 0; i < Table::ExactSlots + 4; i++) t.Note(page + i * 64, page + i * 64 + 64, 100 + i);
	PSM_CHECK(t.Exact(page, 0) == 0); // the oldest ranges left the page's slots
	PSM_CHECK(t.Exact(page + (Table::ExactSlots + 3) * 64, 0) == 100 + Table::ExactSlots + 3);
}

PSM_TEST(memo_once_per_tick) {
	auto* m = new Memo();
	PSM_CHECK(!m->Seen(0x1000, 0x5000, 1));
	PSM_CHECK(m->Seen(0x1000, 0x5000, 1));
	PSM_CHECK(!m->Seen(0x1000, 0x5000, 2)); // a new tick notes it again
	PSM_CHECK(!m->Seen(0x1000, 0x6000, 2)); // another range
	PSM_CHECK(m->Seen(0x1000, 0x6000, 2));
	delete m;
}

PSM_TEST(ring_logs_completed_in_order) {
	auto* ring = new Ring();
	for (uint64_t i = 1; i <= 5; i++) {
		Record r;
		r.tick = i * 10;
		PSM_CHECK(ring->Push(r));
	}
	std::vector<uint64_t> got;
	uint64_t done = 25;
	auto take = [&](const Record& r) { return r.tick <= done; };
	auto put  = [&](const Record& r) { got.push_back(r.tick); };
	PSM_CHECK(ring->Drain(take, put) == 2); // 10, 20; stops at 30
	done = 100;
	PSM_CHECK(ring->Drain(take, put) == 3);
	PSM_CHECK(got.size() == 5 && got[0] == 10 && got[4] == 50);
	PSM_CHECK(ring->Drain(take, put) == 0);
	delete ring;
}

PSM_TEST(ring_is_bounded) {
	auto* ring = new Ring();
	uint32_t ok = 0;
	for (uint32_t i = 0; i < Ring::Capacity + 100; i++) ok += ring->Push(Record {}) ? 1u : 0u;
	PSM_CHECK(ok == Ring::Capacity);
	PSM_CHECK(ring->Pushed() == Ring::Capacity);
	delete ring;
}

PSM_TEST(stall_until_tick_completes) {
	// A fake GPU completes one tick per pause; the writer waits for tick 5.
	uint64_t done = 2, clock = 0;
	uint32_t pauses = 0;
	const bool ok = WaitFor(
	    5, [&] { return done; }, [&] { return clock; },
	    [&](uint32_t) {
		    pauses++;
		    clock += 1000;
		    done++;
	    },
	    1'000'000);
	PSM_CHECK(ok);
	PSM_CHECK(done == 5);
	PSM_CHECK(pauses == 3);
}

PSM_TEST(no_stall_after_completion) {
	uint32_t pauses = 0;
	PSM_CHECK(WaitFor(5, [] { return uint64_t {7}; }, [] { return uint64_t {0}; }, [&](uint32_t) { pauses++; }, 10));
	PSM_CHECK(pauses == 0);
}

PSM_TEST(stall_times_out) {
	uint64_t clock = 0;
	PSM_CHECK(!WaitFor(9, [] { return uint64_t {3}; }, [&] { return clock; }, [&](uint32_t) { clock += 100; }, 1000));
	PSM_CHECK(clock >= 1000);
}

PSM_TEST(stall_with_real_threads) {
	std::atomic<uint64_t> done {0};
	std::thread gpu([&] {
		for (int i = 0; i < 4; i++) {
			std::this_thread::sleep_for(std::chrono::milliseconds(2));
			done.fetch_add(1);
		}
	});
	const auto t0 = std::chrono::steady_clock::now();
	auto now = [&] { return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()); };
	const bool ok = WaitFor(4, [&] { return done.load(); }, now, [](uint32_t) { std::this_thread::yield(); }, 2'000'000'000ull);
	gpu.join();
	PSM_CHECK(ok);
	PSM_CHECK(done.load() == 4);
}

PSM_TEST(concurrent_note_and_read) {
	auto* t = new Table();
	std::atomic<bool> stop {false};
	std::thread reader([&] {
		while (!stop.load()) {
			const auto h = t->Reader(0x500000000 + 3 * 16 * KiB);
			PSM_CHECK(h.tick <= 1000);
		}
	});
	for (uint64_t tick = 1; tick <= 1000; tick++) t->Note(0x500000000, 0x500000000 + 64 * KiB, tick);
	stop = true;
	reader.join();
	PSM_CHECK(t->Reader(0x500000000).tick == 1000);
	delete t;
}

PSM_TEST_MAIN()
