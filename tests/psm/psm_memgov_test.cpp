// psm_memgov.h: how far psm's caches shrink under the footprint governor's factor, and that they never
// grow, never go below their floors, and are left alone when no factor is published.
#include "graphics/psm/psm_memgov.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm::MemGov;

namespace {
constexpr uint64_t MiB = uint64_t {1} << 20u;
const Limits       Base = {4096 * MiB, 10'000'000'000u, 2'000'000'000u, 120, 32 * MiB, 300, 10'000'000'000u, 2'000'000'000u};
} // namespace

PSM_TEST(no_pressure_changes_nothing) {
	for (const uint32_t p: {1000u, 1001u, 5000u}) {
		const auto l = Under(Base, p);
		PSM_CHECK(l.texture_budget == Base.texture_budget && l.idle_ns == Base.idle_ns && l.stale_ns == Base.stale_ns &&
		          l.spare_frames == Base.spare_frames && l.staging_keep == Base.staging_keep && l.age_frames == Base.age_frames);
	}
}

PSM_TEST(sixty_percent_scales_every_cache) {
	const auto l = Under(Base, 600);
	PSM_CHECK(l.texture_budget == 2576980377u); // 4096 MiB x 0.6
	PSM_CHECK(l.idle_ns == 6'000'000'000u);
	PSM_CHECK(l.stale_ns == 1'200'000'000u);
	PSM_CHECK(l.spare_frames == 72);
	PSM_CHECK(l.staging_keep == 32 * MiB * 600 / 1000);
	PSM_CHECK(l.age_frames == 180);
}

PSM_TEST(floors_hold_at_the_lowest_factor) {
	const auto l = Under(Base, 1);
	PSM_CHECK(l.texture_budget == 256 * MiB);
	PSM_CHECK(l.idle_ns == 1'000'000'000u);
	PSM_CHECK(l.stale_ns == 500'000'000u);
	PSM_CHECK(l.spare_frames == 8);
	PSM_CHECK(l.staging_keep == 4 * MiB);
	PSM_CHECK(l.age_frames == 30);
}

PSM_TEST(a_value_below_its_floor_is_never_raised) {
	Limits small = Base;
	small.texture_budget = 100 * MiB; // below the 256 MiB floor: stays
	small.idle_ns        = 500'000'000u;
	small.spare_frames   = 4;
	const auto l = Under(small, 100);
	PSM_CHECK(l.texture_budget == 100 * MiB);
	PSM_CHECK(l.idle_ns == 500'000'000u);
	PSM_CHECK(l.spare_frames == 4);
}

// Under pressure an idle target is let go sooner (the governor's teeth on the biggest psm-owned item), never below its floor.
PSM_TEST(targets_are_let_go_sooner_under_pressure) {
	const auto l = Under(Base, 600);
	PSM_CHECK(l.target_idle_ns == 6'000'000'000u && l.target_snap_ns == 1'200'000'000u);
	const auto low = Under(Base, 1);
	PSM_CHECK(low.target_idle_ns == 3'000'000'000u && low.target_snap_ns == 1'000'000'000u);
	PSM_CHECK(Under(Base, 1000).target_idle_ns == Base.target_idle_ns);
	Limits off = Base;
	off.target_idle_ns = off.target_snap_ns = 0; // NPS5_PSM_TARGET_IDLE_S=0: they stay, under pressure too
	PSM_CHECK(Under(off, 200).target_idle_ns == 0 && Under(off, 200).target_snap_ns == 0);
}

PSM_TEST(zero_means_off_and_stays_off) {
	Limits off = Base;
	off.idle_ns = off.stale_ns = 0; // NPS5_PSM_TEX_IDLE_S=0: never
	const auto l = Under(off, 300);
	PSM_CHECK(l.idle_ns == 0 && l.stale_ns == 0);
}

PSM_TEST(lower_factor_never_keeps_more) {
	Limits prev = Base;
	for (uint32_t p = 1000; p >= 1; p -= (p > 50 ? 7 : 1)) {
		const auto l = Under(Base, p);
		PSM_CHECK(l.texture_budget <= prev.texture_budget && l.idle_ns <= prev.idle_ns && l.stale_ns <= prev.stale_ns &&
		          l.spare_frames <= prev.spare_frames && l.staging_keep <= prev.staging_keep && l.age_frames <= prev.age_frames);
		PSM_CHECK(l.texture_budget <= Base.texture_budget);
		prev = l;
		if (p == 1) break;
	}
}

PSM_TEST(the_lower_factor_wins_and_zero_is_unpublished) {
	PSM_EQ(Combine(1000, 1000), 1000u);
	PSM_EQ(Combine(600, 1000), 600u);
	PSM_EQ(Combine(1000, 750), 750u);
	PSM_EQ(Combine(600, 750), 600u);
	PSM_EQ(Combine(0, 0), 1000u);
	PSM_EQ(Combine(0, 400), 400u);
	PSM_EQ(Combine(9999, 9999), 1000u);
}

// Freed small blocks (the zone keeps their pages): 6000 of 8000 bytes written and freed, then the relief.
// A target's memory counts as rewritten only when EVERY page's counter went up since the snapshot.
PSM_TEST(all_pages_changed_needs_every_page) {
	const std::vector<uint64_t> before {5, 5, 9, 0};
	PSM_CHECK(AllPagesChanged(before, {6, 7, 10, 1}));
	PSM_CHECK(!AllPagesChanged(before, {6, 7, 10, 0}));  // one page untouched
	PSM_CHECK(!AllPagesChanged(before, {6, 5, 10, 1}));
	PSM_CHECK(!AllPagesChanged(before, {4, 7, 10, 1}));  // a counter that went down is no store
	PSM_CHECK(!AllPagesChanged({}, {}));                 // nothing to compare: not rewritten
	PSM_CHECK(!AllPagesChanged(before, {6, 7, 10}));     // other size: not the same memory
	PSM_CHECK(!AllPagesChanged(before, {}));
}

PSM_TEST(ranges_cover_bytes_once) {
	std::vector<std::pair<uint64_t, uint64_t>> none, parts {{300, 400}, {50, 150}, {120, 200}, {130, 140}}, all {{180, 900}, {0, 180}},
	    outside {{0, 100}, {200, 300}};
	PSM_CHECK(CoveredBytes(100, 200, none) == 0);
	PSM_CHECK(CoveredBytes(100, 350, parts) == 150);
	PSM_CHECK(CoveredBytes(100, 200, all) == 100);
	PSM_CHECK(CoveredBytes(100, 200, outside) == 0);
}

// NPS5_PSM_TARGET_REACHED: a later image across a part of this one takes its memory; one inside it, one next to it and one
// that only seems to touch it through padding do not.
PSM_TEST(reached_from_outside_only_by_an_image_across_it) {
	constexpr uint64_t B = 0x10000000, S = 8 * MiB;
	// across its second half and on: yes; across its start from below: yes
	PSM_CHECK(ReachedFromOutside(B, S, B + 4 * MiB, 8 * MiB));
	PSM_CHECK(ReachedFromOutside(B, S, B - 6 * MiB, 8 * MiB));
	// all of it and more (the old rule's case) is also a yes
	PSM_CHECK(ReachedFromOutside(B, S, B - MiB, 16 * MiB));
	// negative controls: inside it (a level, a slice, a smaller extent at its address), the same range, next to it, far away
	PSM_CHECK(!ReachedFromOutside(B, S, B, 2 * MiB));
	PSM_CHECK(!ReachedFromOutside(B, S, B + 6 * MiB, 2 * MiB));
	PSM_CHECK(!ReachedFromOutside(B, S, B + 3 * MiB, MiB));
	PSM_CHECK(!ReachedFromOutside(B, S, B, S));
	PSM_CHECK(!ReachedFromOutside(B, S, B + S, 8 * MiB));
	PSM_CHECK(!ReachedFromOutside(B, S, B - 8 * MiB, 8 * MiB));
	PSM_CHECK(!ReachedFromOutside(B, S, B + 64 * MiB, 8 * MiB));
	// padding: a neighbour whose computed size laps 64 KiB (or a sixteenth of the smaller) into it, or an inner image that
	// sticks that little out of its end
	PSM_CHECK(!ReachedFromOutside(B, S, B - 8 * MiB, 8 * MiB + 65536));
	PSM_CHECK(!ReachedFromOutside(B, S, B - 8 * MiB, 8 * MiB + S / 16));
	PSM_CHECK(ReachedFromOutside(B, S, B - 8 * MiB, 8 * MiB + S / 16 + 1));
	PSM_CHECK(!ReachedFromOutside(B, S, B + 6 * MiB, 2 * MiB + 65536));
	PSM_CHECK(!ReachedFromOutside(B, S, B + 4 * MiB, 4 * MiB + 4 * MiB / 16));
	PSM_CHECK(ReachedFromOutside(B, S, B + 4 * MiB, 4 * MiB + 4 * MiB / 15 + 2));
	// nothing
	PSM_CHECK(!ReachedFromOutside(B, 0, B, S) && !ReachedFromOutside(B, S, B, 0));
}

PSM_TEST(relief_is_off_unless_asked_and_returns_freed_pages) {
	unsetenv("NPS5_PSM_RELIEF");
	PSM_CHECK(Relieve("test") == 0);
	setenv("NPS5_PSM_RELIEF", "0", 1);
	PSM_CHECK(Relieve("test") == 0);
	setenv("NPS5_PSM_RELIEF", "1", 1);
	std::vector<char*> blocks;
	for (int i = 0; i < 6000; i++) {
		blocks.push_back(static_cast<char*>(std::malloc(8000)));
		std::memset(blocks.back(), 0x5a + i, 8000);
	}
	const auto held = Footprint();
	for (auto* b: blocks) {
		std::free(b);
	}
	const auto freed = Relieve("test");
	const auto after = Footprint();
	std::printf("held %llu MB after %llu MB relief %llu MB\n", (unsigned long long)(held >> 20), (unsigned long long)(after >> 20),
	            (unsigned long long)(freed >> 20));
	PSM_CHECK(after <= held + (1u << 20u)); // never more than before
	unsetenv("NPS5_PSM_RELIEF");
}

// NPS5_PSM_TARGET_KEEP_PARTIAL: the GPU's texels stay unless a store reached every page since the GPU write.
PSM_TEST(keep_partial_rule) {
	const std::vector<uint64_t> before {5, 5, 9, 0};
	PSM_EQ(PagesChanged(before, before), size_t {0});
	PSM_EQ(PagesChanged(before, {6, 5, 9, 0}), size_t {1});
	PSM_EQ(PagesChanged(before, {6, 7, 10, 1}), size_t {4});
	PSM_CHECK(KeepsWrittenTexels(before, before));            // nothing stored: its texels
	PSM_CHECK(KeepsWrittenTexels(before, {6, 5, 9, 0}));      // one page of four
	PSM_CHECK(KeepsWrittenTexels(before, {6, 7, 10, 0}));     // all but one
	PSM_CHECK(!KeepsWrittenTexels(before, {6, 7, 10, 1}));    // every page: guest memory is the image now
	PSM_CHECK(!KeepsWrittenTexels({}, {}));                   // no snapshot: as without the word
	PSM_CHECK(!KeepsWrittenTexels(before, {6, 5, 9}));        // another range: no answer
	PSM_CHECK(!KeepsWrittenTexels({3}, {4}));                 // a one-page image that was stored to
	PSM_CHECK(KeepsWrittenTexels({3}, {3}));
}

PSM_TEST_MAIN()
