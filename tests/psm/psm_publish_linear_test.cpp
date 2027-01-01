// NPS5_PSM_PUBLISH_LINEAR (psm_publish_linear.h): which images a dispatch writes go to guest memory after it.
// Synthetic surfaces in the shape of a CPU readback (a 384x216 R32F linear image) next to a tiled target and a depth plane.
#include "graphics/psm/psm_publish_linear.h"
#include "psm_test.h"

#include <utility>
#include <vector>

using Libs::Graphics::Psm::PublishLinear::Collector;
using Libs::Graphics::Psm::PublishLinear::Image;
using Libs::Graphics::Psm::PublishLinear::ParseOn;
using Libs::Graphics::Psm::PublishLinear::Wanted;

namespace {
constexpr uint64_t Readback = 0x1000a00000ull; // made-up address
constexpr uint64_t Size     = 384ull * 216ull * 4ull;

std::vector<std::pair<uint64_t, uint64_t>> DrainAll(Collector& c) {
	std::vector<std::pair<uint64_t, uint64_t>> out;
	c.Drain([&](uint64_t a, uint64_t s) { out.emplace_back(a, s); });
	return out;
}
} // namespace

PSM_TEST(only_linear_single_sample_colour) {
	PSM_CHECK(Wanted({Readback, Size, 0, 1, false}));
	PSM_CHECK(!Wanted({Readback, Size, 27, 1, false})); // tiled (the title's render targets)
	PSM_CHECK(!Wanted({Readback, Size, 0, 4, false}));  // MSAA
	PSM_CHECK(!Wanted({Readback, Size, 0, 1, true}));   // depth / stencil plane
	PSM_CHECK(!Wanted({0, Size, 0, 1, false}));
	PSM_CHECK(!Wanted({Readback, 0, 0, 1, false}));
}

PSM_TEST(notes_only_while_collecting) {
	Collector c;
	PSM_CHECK(!c.Note({Readback, Size, 0, 1, false})); // a draw's write: not collected
	c.Begin();
	PSM_CHECK(c.Collecting());
	PSM_CHECK(c.Note({Readback, Size, 0, 1, false}));
	PSM_CHECK(!c.Note({Readback, Size, 0, 1, false}));        // the same image twice in one dispatch
	PSM_CHECK(!c.Note({Readback + Size, Size, 27, 1, false})); // a tiled one
	PSM_CHECK(c.Note({Readback + Size, 64, 0, 1, false}));
	PSM_CHECK(c.Pending() == 2);
	const auto out = DrainAll(c);
	PSM_CHECK(out.size() == 2);
	PSM_CHECK(out[0].first == Readback && out[0].second == Size);
	PSM_CHECK(out[1].first == Readback + Size && out[1].second == 64);
	PSM_CHECK(!c.Collecting() && c.Pending() == 0);
	PSM_CHECK(!c.Note({Readback, Size, 0, 1, false})); // after the dispatch
	PSM_CHECK(DrainAll(c).empty());
}

PSM_TEST(begin_forgets_a_dispatch_that_returned_early) {
	Collector c;
	c.Begin();
	(void)c.Note({Readback, Size, 0, 1, false});
	c.Cancel();
	PSM_CHECK(c.Pending() == 0 && !c.Collecting());
	c.Begin();
	(void)c.Note({Readback + 0x100000, Size, 0, 1, false});
	c.Begin(); // the next dispatch without a drain: the earlier range is gone
	PSM_CHECK(c.Pending() == 0);
}

PSM_TEST(at_most_max_ranges_rest_counted) {
	Collector c;
	c.Begin();
	for (int i = 0; i < Collector::Max + 3; i++) {
		(void)c.Note({Readback + uint64_t(i) * 0x10000, 0x100, 0, 1, false});
	}
	PSM_CHECK(c.Pending() == Collector::Max);
	PSM_CHECK(c.Dropped() == 3);
	PSM_CHECK(DrainAll(c).size() == size_t(Collector::Max));
}

PSM_TEST(word_parse) {
	PSM_CHECK(ParseOn("1"));
	PSM_CHECK(!ParseOn("0"));
	PSM_CHECK(!ParseOn(nullptr));
	PSM_CHECK(!ParseOn(""));
	PSM_CHECK(!ParseOn("10"));
}

PSM_TEST_MAIN()
