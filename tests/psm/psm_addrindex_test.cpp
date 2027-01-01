// psm_addrindex: the by-address index of NPS5_PSM_TARGET_INDEX gives exactly the targets a write can cover
// (Cover::Covers), the same set as the walk over all of them. Synthetic targets and writes.
#include "graphics/psm/psm_addrindex.h"
#include "graphics/psm/psm_cover.h"
#include "psm_test.h"

#include <algorithm>
#include <random>
#include <vector>

using namespace Libs::Graphics::Psm;

namespace {
struct T {
	uint64_t address, size;
};
std::vector<const T*> Walk(const std::vector<T>& ts, uint64_t a, uint64_t s, uint32_t slack) {
	std::vector<const T*> out;
	for (const auto& t: ts) {
		if (Cover::Covers(a, s, t.address, t.size, slack)) out.push_back(&t);
	}
	std::sort(out.begin(), out.end());
	return out;
}
std::vector<const T*> Indexed(const AddrIndex::Index<const T*>& idx, uint64_t a, uint64_t s, uint32_t slack) {
	std::vector<const T*> out;
	idx.EachIn(a, AddrIndex::End(a, s), [&](const T* t) {
		if (Cover::Covers(a, s, t->address, t->size, slack)) out.push_back(t);
	});
	std::sort(out.begin(), out.end());
	return out;
}
} // namespace

PSM_TEST(parse) {
	PSM_CHECK(AddrIndex::ParseMode(nullptr) == 0);
	PSM_CHECK(AddrIndex::ParseMode("0") == 0);
	PSM_CHECK(AddrIndex::ParseMode("1") == 1);
	PSM_CHECK(AddrIndex::ParseMode("2") == 2);
	PSM_CHECK(AddrIndex::ParseMode("3") == 0);
	PSM_CHECK(AddrIndex::ParseMode("x") == 0);
}

PSM_TEST(each_in) {
	std::vector<int>            items {50, 10, 30, 30, 70};
	AddrIndex::Index<int>       idx;
	idx.Build(items, [](int v) { return uint64_t(v); });
	PSM_CHECK(idx.size() == 5);
	std::vector<int> got;
	idx.EachIn(10, 50, [&](int v) { got.push_back(v); });
	PSM_CHECK((got == std::vector<int> {10, 30, 30})); // [lo, hi): 50 left out
	got.clear();
	idx.EachIn(50, 50, [&](int v) { got.push_back(v); });
	PSM_CHECK(got.empty());
	got.clear();
	idx.EachIn(0, UINT64_MAX, [&](int v) { got.push_back(v); });
	PSM_CHECK((got == std::vector<int> {10, 30, 30, 50, 70}));
	PSM_CHECK(AddrIndex::End(UINT64_MAX - 4, 100) == UINT64_MAX);
	PSM_CHECK(AddrIndex::End(16, 16) == 32);
}

PSM_TEST(cover_candidates_exact) {
	// Targets of image-like sizes packed and overlapping in a 64 MiB space; writes of every kind: the image itself,
	// a little short (padding), a little larger, a whole heap, a sliver, unaligned.
	std::mt19937_64 rng(7);
	uint64_t        compared = 0, hits = 0;
	for (int round = 0; round < 200; round++) {
		std::vector<T> ts;
		const size_t   n = 1 + rng() % 200;
		for (size_t i = 0; i < n; i++) {
			const uint64_t size = (uint64_t {1} << (12 + rng() % 12)) + (rng() % 3 == 0 ? rng() % 4096 : 0);
			ts.push_back({(rng() % (64u << 20)) & ~uint64_t {255}, size});
		}
		if (round % 10 == 0) ts.push_back({ts[0].address, 0}); // a zero-size one never is covered
		AddrIndex::Index<const T*> idx;
		std::vector<const T*>      ptrs;
		for (const auto& t: ts) ptrs.push_back(&t);
		idx.Build(ptrs, [](const T* t) { return t->address; });
		for (int w = 0; w < 200; w++) {
			const auto&    t = ts[rng() % ts.size()];
			uint64_t       a = t.address, s = t.size;
			switch (rng() % 6) {
				case 0: break;
				case 1: s = s - s / 32; break;               // padding left out
				case 2: a -= std::min<uint64_t>(a, rng() % 65536); s += rng() % 131072; break; // a little larger
				case 3: a = rng() % (64u << 20); s = 1 + rng() % (8u << 20); break; // anywhere
				case 4: a = 0; s = 64u << 20; break;          // the whole heap
				case 5: a += rng() % 4096; s = 1 + rng() % 4096; break; // a sliver
			}
			for (const uint32_t slack: {0u, 1000u, 4000u}) {
				const auto walk = Walk(ts, a, s, slack);
				PSM_CHECK(walk == Indexed(idx, a, s, slack));
				hits += walk.size();
				compared++;
			}
		}
	}
	PSM_CHECK(compared == 200u * 200u * 3u);
	PSM_CHECK(hits > 1000); // the writes did cover targets
}

PSM_TEST(negative_control) {
	// An index that leaves out the lower end would miss a target at exactly the write's address.
	std::vector<T>             ts {{4096, 4096}};
	AddrIndex::Index<const T*> idx;
	std::vector<const T*>      ptrs {&ts[0]};
	idx.Build(ptrs, [](const T* t) { return t->address; });
	std::vector<const T*> wrong;
	idx.EachIn(4097, 8192, [&](const T* t) { wrong.push_back(t); });
	PSM_CHECK(wrong.empty());
	PSM_CHECK(Walk(ts, 4096, 4096, 1000).size() == 1);
	PSM_CHECK(Indexed(idx, 4096, 4096, 1000).size() == 1);
}

PSM_TEST_MAIN()
