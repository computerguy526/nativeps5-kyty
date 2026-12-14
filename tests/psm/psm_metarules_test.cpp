// psm_metarules.h: the Vulkan path's transient-memory rules as psm decides them (synthetic addresses).
#include "graphics/psm/psm_metarules.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm::MetaRules;

PSM_TEST(size_rule_only_at_the_base_and_only_larger) {
	PSM_CHECK(OversizedAtBase(0x408fff0000, 0x540000, 0x408fff0000, 0x20000));  // a 5.25 MiB image fill over an HTILE key
	PSM_CHECK(!OversizedAtBase(0x408fff0000, 0x20000, 0x408fff0000, 0x20000)); // the metadata's own size: a clear
	PSM_CHECK(!OversizedAtBase(0x408fff0000, 0x10000, 0x408fff0000, 0x20000)); // one slice: a clear
	PSM_CHECK(!OversizedAtBase(0x408ffe0000, 0x540000, 0x408fff0000, 0x20000)); // from below: not this rule
	PSM_CHECK(!OversizedAtBase(0x408fff0000, 0x540000, 0x408fff0000, 0));       // no size known
}

PSM_TEST(covered_htile_is_stale_only_when_idle_two_frames) {
	// A key inside a fill that starts below it, depth bound 2 frames ago: stale.
	PSM_CHECK(CoveredStale(true, 0x408fff0000, 0x540000, 0x4090460000, 98, 100));
	// Bound this frame or the last: kept (its next clear may come before its next bind).
	PSM_CHECK(!CoveredStale(true, 0x408fff0000, 0x540000, 0x4090460000, 99, 100));
	PSM_CHECK(!CoveredStale(true, 0x408fff0000, 0x540000, 0x4090460000, 100, 100));
	// DCC/CMASK: never by this rule (the Vulkan rule is HTILE only).
	PSM_CHECK(!CoveredStale(false, 0x408fff0000, 0x540000, 0x4090460000, 1, 100));
	// At the write's base (the size rule's case) or outside it: not covered.
	PSM_CHECK(!CoveredStale(true, 0x4090460000, 0x540000, 0x4090460000, 1, 100));
	PSM_CHECK(!CoveredStale(true, 0x408fff0000, 0x10000, 0x4090460000, 1, 100));
}

PSM_TEST(alias_write_ends_other_fills_only) {
	PSM_CHECK(FillSuperseded(0x300000, 0x40000, 0x2f0000, 0x20000)); // another image drawn over the armed one
	PSM_CHECK(!FillSuperseded(0x300000, 0x40000, 0x300000, 0x40000)); // its own write: TakeSurfaceFill's
	PSM_CHECK(!FillSuperseded(0x300000, 0x40000, 0x340000, 0x10000)); // next to it
}

PSM_TEST(proven_fill_takes_colour_images_wholly_inside) {
	FillImage lum {0x408cc70000, 0x9000, true, true, false}; // a 1/8-size image inside a 5.25 MiB zero fill
	PSM_CHECK(ProvenFillTakes(0x408c820000, 0x540000, lum));
	FillImage partial {0x408ccb0000, 0x540000, true, true, false}; // sticks out past the fill: today's rule
	PSM_CHECK(!ProvenFillTakes(0x408c820000, 0x540000, partial));
	FillImage depth = lum;
	depth.depth_or_stencil = true;
	PSM_CHECK(!ProvenFillTakes(0x408c820000, 0x540000, depth));
	FillImage msaa = lum;
	msaa.single_sample = false;
	PSM_CHECK(!ProvenFillTakes(0x408c820000, 0x540000, msaa));
	FillImage fresh = lum;
	fresh.gpu_written = false; // never drawn: nothing kept to be stale
	PSM_CHECK(!ProvenFillTakes(0x408c820000, 0x540000, fresh));
	PSM_CHECK(!ProvenFillTakes(0x408c820000, 0, lum));
	FillImage now = lum;
	now.written_this_frame = true; // may be written after the fill in submission order: kept
	PSM_CHECK(!ProvenFillTakes(0x408c820000, 0x540000, now));
}

// v2ray 12-14: the surface-fill side (NPS5_PSM_FILL_SIZE_RULE / _META_DROP_COVERED_ALL / _FILL_WRITE_SUPERSEDES).
PSM_TEST(other_target_live_this_or_last_frame) {
	PSM_CHECK(OtherTargetLive(100, 100));
	PSM_CHECK(OtherTargetLive(99, 100));
	PSM_CHECK(!OtherTargetLive(98, 100)); // idle two frames: another moment's memory, may take the fill
	PSM_CHECK(!OtherTargetLive(0, 100));  // never bound
	PSM_CHECK(OtherTargetLive(1, 1));
}

PSM_TEST(covered_any_kind_drops_dcc_and_cmask_too) {
	PSM_CHECK(CoveredStaleAnyKind(0x408fff0000, 0x540000, 0x4090460000, 98, 100));
	PSM_CHECK(!CoveredStaleAnyKind(0x408fff0000, 0x540000, 0x4090460000, 99, 100)); // live: kept
	PSM_CHECK(!CoveredStaleAnyKind(0x4090460000, 0x540000, 0x4090460000, 1, 100));  // at the base: the size rule's
	PSM_CHECK(!CoveredStaleAnyKind(0x408fff0000, 0x10000, 0x4090460000, 1, 100));   // outside
	// The HTILE-only rule says no for the same DCC range (negative control).
	PSM_CHECK(!CoveredStale(false, 0x408fff0000, 0x540000, 0x4090460000, 98, 100));
}

PSM_TEST(fill_ends_older_fills_it_overlaps) {
	PSM_CHECK(FillEndsOlderFill(0x300000, 0x40000, 0x100000, 0x240000)); // inside
	PSM_CHECK(FillEndsOlderFill(0x300000, 0x40000, 0x300000, 0x10000));  // same base, part of it
	PSM_CHECK(FillEndsOlderFill(0x300000, 0x40000, 0x330000, 0x40000));  // tail overlap
	PSM_CHECK(!FillEndsOlderFill(0x300000, 0x40000, 0x340000, 0x10000)); // next to it
	PSM_CHECK(!FillEndsOlderFill(0x300000, 0x40000, 0x2f0000, 0x10000)); // just below
	PSM_CHECK(!FillEndsOlderFill(0x300000, 0, 0x300000, 0x10000));
	PSM_CHECK(!FillEndsOlderFill(0x300000, 0x40000, 0x300000, 0));
}

PSM_TEST_MAIN()
