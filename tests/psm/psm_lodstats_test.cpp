// The mip statistics' CPU half (psm_lodstats.h): the shader's field, the ring of counters, the report.

#include "graphics/psm/psm_lodstats.h"
#include "psm_test.h"

#include <memory>

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;
namespace Report = LodStatsReport;

namespace {

struct Ring {
	std::vector<uint8_t>                        memory = std::vector<uint8_t>(LodStats::CounterRing::Bytes);
	std::unique_ptr<LodStats::CounterRing>      ring   = std::make_unique<LodStats::CounterRing>();
	std::array<uint8_t, Report::ReportSize>     report {};
	Ring() { ring->Init(memory.data()); }
	// What a draw does: `count` samples of counter `id` at `level`.
	void Draw(uint32_t id, uint32_t level, uint32_t count = 0) {
		auto* words = ring->Counters(ring->Current());
		words[id]   = std::min(words[id], level);
		words[Report::Entries + id] += count;
	}
	uint64_t Entry(uint32_t id) const {
		uint64_t entry = 0;
		std::memcpy(&entry, report.data() + 64 + id * 8u, 8);
		return entry;
	}
	uint32_t Level(uint32_t id) const { return static_cast<uint32_t>(Entry(id) >> 56u) & 0xfu; }
	uint32_t Count(uint32_t id) const { return static_cast<uint32_t>(Entry(id)) & 0xffffffu; }
};

} // namespace

PSM_TEST(field_names_the_guests_levels) {
	uint32_t words[8] {};
	PSM_EQ(LodStats::Field(words, 3, true), 0x8000u); // no counter
	words[5] = 1u << 25u;
	words[6] = 0x42u;
	words[3] = 1u << 12u;  // BASE_LEVEL 1
	words[1] = 0x280u << 8u; // MIN_LOD 2.5
	// The view starts at level 2 (MIN_LOD) or at 4 (a texture without its finest levels).
	PSM_EQ(LodStats::Field(words, 2, true), 0x42u | 2u << 8u | 0x280u << 16u);
	PSM_EQ(LodStats::Field(words, 4, true), 0x42u | 4u << 8u | 0x280u << 16u);
	PSM_EQ(LodStats::Field(words, 2, false), 0x42u | 2u << 8u | 0xfffu << 16u);
	// A sample that wants level 3 of it: 1 below the view's first level 4.
	uint32_t counters[LodStats::Words];
	std::fill_n(counters, Report::Entries, Report::Unsampled);
	std::fill_n(counters + Report::Entries, Report::Entries, 0u);
	Report::RecordSample(counters, LodStats::Field(words, 4, true), -1.0f);
	PSM_EQ(counters[0x42], 3u);
	PSM_EQ(counters[Report::Entries + 0x42], 0u); // not finer than MIN_LOD
	Report::RecordSample(counters, LodStats::Field(words, 4, true), -2.0f);
	PSM_EQ(counters[0x42], 2u);
	PSM_EQ(counters[Report::Entries + 0x42], 1u);
}

PSM_TEST(a_draw_without_counters_needs_none) {
	std::vector<ShaderRecompiler::IR::DescriptorValue> images(3);
	PSM_CHECK(!LodStats::AnyCounter(images));
	images[2].dwords[5] = 1u << 25u;
	PSM_CHECK(LodStats::AnyCounter(images));
}

PSM_TEST(a_report_holds_the_draws_before_it) {
	Ring r;
	r.Draw(5, 2, 7);
	const int first = r.ring->Take();
	r.Draw(5, 4); // after the report, the GPU still busy with the first one
	r.Draw(9, 1);
	const int second = r.ring->Take();
	PSM_CHECK(first >= 0 && second >= 0 && first != second);
	r.ring->Finish(static_cast<uint32_t>(first), true, r.report.data());
	uint32_t valid = 0;
	std::memcpy(&valid, r.report.data(), 4);
	PSM_EQ(valid, 1u);
	PSM_CHECK(r.Level(5) == 2 && r.Count(5) == 7 && r.Level(9) == 15);
	r.ring->Finish(static_cast<uint32_t>(second), true, r.report.data());
	PSM_CHECK(r.Level(5) == 4 && r.Count(5) == 0 && r.Level(9) == 1);
	const int third = r.ring->Take();
	r.ring->Finish(static_cast<uint32_t>(third), true, r.report.data());
	for (uint32_t i = 0; i < Report::Counters; i++) {
		PSM_EQ(r.Entry(i), 0x0f00000000000000ull | uint64_t {i} << 24u);
	}
}

PSM_TEST(without_a_reset_the_counters_go_on) {
	Ring r;
	r.Draw(5, 3, 2);
	const int a = r.ring->Take();
	r.Draw(5, 4, 1);
	const int b = r.ring->Take();
	r.ring->Finish(static_cast<uint32_t>(a), LodStats::Resets(0), r.report.data());
	PSM_CHECK(r.Level(5) == 3 && r.Count(5) == 2);
	r.ring->Finish(static_cast<uint32_t>(b), LodStats::Resets(1u << 19u), r.report.data());
	PSM_CHECK(r.Level(5) == 3 && r.Count(5) == 3);
	const int c = r.ring->Take();
	r.ring->Finish(static_cast<uint32_t>(c), true, r.report.data());
	PSM_EQ(r.Level(5), 15u);
}

PSM_TEST(a_full_ring_loses_nothing) {
	Ring             r;
	std::vector<int> taken;
	for (int slot = r.ring->Take(); slot >= 0; slot = r.ring->Take()) {
		taken.push_back(slot);
	}
	PSM_EQ(taken.size(), size_t {LodStats::CounterRing::Slots - 1u});
	r.Draw(1, 6); // goes into the slot that could not be handed over
	PSM_EQ(r.ring->Take(), -1);
	for (const int slot: taken) {
		r.ring->Finish(static_cast<uint32_t>(slot), true, r.report.data());
		PSM_EQ(r.Level(1), 15u);
	}
	const int last = r.ring->Take();
	PSM_CHECK(last >= 0);
	r.ring->Finish(static_cast<uint32_t>(last), true, r.report.data());
	PSM_EQ(r.Level(1), 6u);
}

// NPS5_PSM_LODSTATS_EVERY: which frames count, and what the others' reports say.
PSM_TEST(reports_between_the_frames_that_count) {
	PSM_CHECK(LodStats::CountsIn(0, 8) && LodStats::CountsIn(1, 8) && !LodStats::CountsIn(2, 8) && !LodStats::CountsIn(7, 8) && LodStats::CountsIn(8, 8));
	for (uint64_t frame = 0; frame < 5; frame++) PSM_CHECK(LodStats::CountsIn(frame, 1) && LodStats::CountsIn(frame, 2));
	LodStats::Repeats         repeats;
	LodStats::Repeats::Report one {}, two {}, three {};
	one[70] = 1, two[70] = 2, three[70] = 3;
	PSM_CHECK(repeats.Next() == nullptr);
	repeats.Keep(one);
	repeats.Keep(two);
	for (int round = 0; round < 3; round++) { // two reports a frame
		PSM_EQ((*repeats.Next())[70], 1);
		PSM_EQ((*repeats.Next())[70], 2);
	}
	repeats.Keep(three);
	PSM_EQ((*repeats.Next())[70], 3);
	PSM_EQ((*repeats.Next())[70], 3);
	for (uint8_t i = 0; i < 20; i++) { // more than are kept
		one[70] = i;
		repeats.Keep(one);
	}
	PSM_CHECK(repeats.Next() != nullptr);
	// Half counted: dropped, and the next report is whole again.
	Ring r;
	r.Draw(3, 2);
	const int part = r.ring->Take();
	r.Draw(4, 5);
	const int whole = r.ring->Take();
	r.ring->Discard(static_cast<uint32_t>(part), true);
	r.ring->Finish(static_cast<uint32_t>(whole), true, r.report.data());
	PSM_CHECK(r.Level(3) == 15u && r.Level(4) == 5u);
}

PSM_TEST_MAIN()
