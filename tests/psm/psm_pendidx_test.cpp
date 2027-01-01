// psm_pendidx: the bucket index of NPS5_PSM_PENDING_INDEX answers GpuWriteTick's question (newest uncompleted tick
// writing into [lo, hi)) exactly as the walk over all pending writes. Synthetic writes and queries.
#include "graphics/psm/psm_pendidx.h"
#include "psm_test.h"

#include <memory>
#include <random>
#include <vector>

using namespace Libs::Graphics::Psm;
using PendIdx::Index;
using PendIdx::Write;

PSM_TEST(parse) {
	PSM_CHECK(PendIdx::ParseMode(nullptr) == 0);
	PSM_CHECK(PendIdx::ParseMode("0") == 0);
	PSM_CHECK(PendIdx::ParseMode("1") == 1);
	PSM_CHECK(PendIdx::ParseMode("2") == 2);
	PSM_CHECK(PendIdx::ParseMode("3") == 0);
	PSM_CHECK(PendIdx::ParseMode("x") == 0);
}

PSM_TEST(small_cases) {
	std::vector<Write> ws {{0x10000, 0x10100, 5}, {0x10080, 0x10200, 7}, {0x50000, 0x60000, 9}};
	auto idx = std::make_unique<Index>();
	idx->Rebuild(ws);
	uint64_t tick = 0, checked = 0;
	PSM_CHECK(idx->Query(ws, 0x10000, 0x10004, 0, tick, checked));
	PSM_CHECK(tick == 5);
	PSM_CHECK(idx->Query(ws, 0x100fc, 0x10104, 0, tick, checked));
	PSM_CHECK(tick == 7);
	PSM_CHECK(idx->Query(ws, 0x100fc, 0x10104, 6, tick, checked)); // tick 5 done: only 7 is left
	PSM_CHECK(tick == 7);
	PSM_CHECK(idx->Query(ws, 0x100fc, 0x10104, 7, tick, checked)); // all done
	PSM_CHECK(tick == 0);
	PSM_CHECK(idx->Query(ws, 0x10200, 0x10300, 0, tick, checked)); // touches the end only: half-open
	PSM_CHECK(tick == 0);
	PSM_CHECK(idx->Query(ws, 0x4fffc, 0x50000, 0, tick, checked));
	PSM_CHECK(tick == 0);
	PSM_CHECK(idx->Query(ws, 0x4fffc, 0x50001, 0, tick, checked));
	PSM_CHECK(tick == 9);
	// an alias 1 GiB up lands in the same bucket but is not written
	PSM_CHECK(idx->Query(ws, 0x10000 + (uint64_t {1} << 30u), 0x10004 + (uint64_t {1} << 30u), 0, tick, checked));
	PSM_CHECK(tick == 0);
	// tick updated in place (same range written again): no rebuild needed
	ws[0].tick = 11;
	PSM_CHECK(idx->Query(ws, 0x10000, 0x10004, 0, tick, checked));
	PSM_CHECK(tick == 11);
	// a query over more than 4 MiB is refused
	PSM_CHECK(!idx->Query(ws, 0, 64ull << 20u, 0, tick, checked));
}

PSM_TEST(wide_writes) {
	std::vector<Write> ws {{0, 256ull << 20u, 3}, {0x2000000, 0x2000040, 4}};
	auto idx = std::make_unique<Index>();
	idx->Rebuild(ws);
	PSM_CHECK(idx->wide() == 1);
	uint64_t tick = 0, checked = 0;
	PSM_CHECK(idx->Query(ws, 0x1234560, 0x1234568, 0, tick, checked));
	PSM_CHECK(tick == 3);
	PSM_CHECK(idx->Query(ws, 0x2000000, 0x2000008, 0, tick, checked));
	PSM_CHECK(tick == 4);
	PSM_CHECK(idx->Query(ws, 0x2000000, 0x2000008, 3, tick, checked));
	PSM_CHECK(tick == 4);
	PSM_CHECK(idx->Query(ws, 0x2000000, 0x2000008, 4, tick, checked));
	PSM_CHECK(tick == 0);
	PSM_CHECK(idx->Query(ws, 300ull << 20u, (300ull << 20u) + 8, 0, tick, checked));
	PSM_CHECK(tick == 0);
}

// The caller's life cycle (psm_memory.mm): append with Add, update ticks in place, prune completed entries and Rebuild.
// Every query is checked against the walk, including the narrow-query/wide-write mixes and aliased addresses.
PSM_TEST(random_against_walk) {
	std::mt19937_64 rng(1234);
	auto idx = std::make_unique<Index>();
	std::vector<Write> ws;
	uint64_t tick = 1, done = 0, queries = 0, refused = 0;
	const auto addr = [&] {
		const uint64_t base = (rng() % 4) * (uint64_t {1} << 30u); // four 1 GiB areas: bucket aliases
		return base + (rng() % (48ull << 20u)) / 4 * 4;
	};
	const auto size = [&]() -> uint64_t {
		switch (rng() % 8) {
			case 0: return 4 + rng() % 64;
			case 1: return (rng() % 1024 + 1) * 64;
			case 2: return (rng() % 64 + 1) << 16u;
			case 3: return (rng() % 512 + 1) << 20u; // wide
			default: return 4 + rng() % 4096;
		}
	};
	for (int step = 0; step < 20000; step++) {
		const uint32_t what = rng() % 10;
		if (what < 4) {
			const uint64_t lo = addr(), hi = lo + size();
			if (!ws.empty() && rng() % 4 == 0) {
				ws[rng() % ws.size()].tick = tick; // same range again
			} else {
				ws.push_back({lo, hi, tick});
				idx->Add(static_cast<uint32_t>(ws.size() - 1), lo, hi);
			}
			if (rng() % 3 == 0) tick++;
		} else if (what == 4) {
			done += rng() % 3;
			if (done >= tick) done = tick - 1;
			if (rng() % 2 == 0) {
				std::erase_if(ws, [&](const Write& w) { return w.tick <= done; });
				idx->Rebuild(ws);
			}
		} else {
			const uint64_t lo = rng() % 5 == 0 && !ws.empty() ? ws[rng() % ws.size()].lo + rng() % 128 : addr();
			const uint64_t hi = lo + (rng() % 7 == 0 ? (rng() % 8 + 1) << 20u : 4 + rng() % 256);
			uint64_t got = 0, checked = 0;
			if (!idx->Query(ws, lo, hi, done, got, checked)) {
				refused++;
				continue;
			}
			queries++;
			PSM_EQ(got, PendIdx::Walk(ws, lo, hi, done));
		}
	}
	PSM_CHECK(queries > 5000);
	PSM_CHECK(refused > 0);
}

// The index looks at far fewer entries than the walk when the writes are spread out (the point of it).
PSM_TEST(fewer_entries_checked) {
	std::vector<Write> ws;
	auto idx = std::make_unique<Index>();
	for (uint32_t i = 0; i < 1000; i++) {
		ws.push_back({uint64_t {i} << 20u, (uint64_t {i} << 20u) + 4096, i + 1});
		idx->Add(i, ws.back().lo, ws.back().hi);
	}
	uint64_t tick = 0, checked = 0;
	for (uint32_t i = 0; i < 1000; i++) {
		PSM_CHECK(idx->Query(ws, (uint64_t {i} << 20u) + 8, (uint64_t {i} << 20u) + 12, 0, tick, checked));
		PSM_EQ(tick, uint64_t {i} + 1);
	}
	PSM_CHECK(checked <= 1000);
}

PSM_TEST_MAIN()
