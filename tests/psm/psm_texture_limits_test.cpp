// Metal's texture limits and the target slice clamp (psm_texture_limits.h), CPU only.

#include "graphics/psm/psm_texture_limits.h"
#include "psm_test.h"

#include <cstring>

using namespace Libs::Graphics::Psm;

PSM_TEST(the_descriptor_a_game_run_aborted_on_is_beyond_the_limits) {
	// Seen in a game run: a 2D colour target asked for 6212 array slices (Metal: "arrayLength (6212) greater than the
	// maximum allowed size of 2048", process aborted).
	const char* why = TextureLimits::Beyond(1440, 810, 1, 6212, 1, false);
	PSM_CHECK(why != nullptr && std::strcmp(why, "array length") == 0);
}

PSM_TEST(shapes_within_the_limits_are_left_alone) {
	PSM_CHECK(TextureLimits::Beyond(1440, 810, 1, 1, 1, false) == nullptr);
	PSM_CHECK(TextureLimits::Beyond(16384, 16384, 1, 2048, 15, false) == nullptr); // every limit exactly
	PSM_CHECK(TextureLimits::Beyond(2048, 2048, 2048, 1, 12, true) == nullptr);
	PSM_CHECK(TextureLimits::Beyond(1, 1, 1, 6, 1, false) == nullptr); // a cube's six faces
}

PSM_TEST(one_past_each_limit_is_refused) {
	PSM_CHECK(TextureLimits::Beyond(1440, 810, 1, 2049, 1, false) != nullptr);
	PSM_CHECK(TextureLimits::Beyond(16385, 16, 1, 1, 1, false) != nullptr);
	PSM_CHECK(TextureLimits::Beyond(16, 16385, 1, 1, 1, false) != nullptr);
	PSM_CHECK(TextureLimits::Beyond(2049, 16, 16, 1, 1, true) != nullptr);
	PSM_CHECK(TextureLimits::Beyond(16, 16, 2049, 1, 1, true) != nullptr);
	PSM_CHECK(TextureLimits::Beyond(16, 16, 16, 2, 1, true) != nullptr);
	PSM_CHECK(TextureLimits::Beyond(16, 16, 1, 1, 16, false) != nullptr);
	PSM_CHECK(TextureLimits::Beyond(0, 16, 1, 1, 1, false) != nullptr);
	PSM_CHECK(TextureLimits::Beyond(16, 16, 1, 0, 1, false) != nullptr);
}

PSM_TEST(a_slice_max_beyond_the_array_limit_keeps_the_first_slice_only) {
	uint32_t last = 6211;
	PSM_CHECK(TextureLimits::ClampTargetSlices(0, last));
	PSM_EQ(last, 0u);
	last = 6211;
	PSM_CHECK(TextureLimits::ClampTargetSlices(5, last));
	PSM_EQ(last, 5u);
	last = 2048; // one past: not a real array either
	PSM_CHECK(TextureLimits::ClampTargetSlices(0, last));
	PSM_EQ(last, 0u);
}

PSM_TEST(real_arrays_keep_their_slices) {
	// Negative controls: a layered target within the limit is not touched.
	uint32_t last = 2047;
	PSM_CHECK(TextureLimits::ClampTargetSlices(0, last));
	PSM_EQ(last, 2047u);
	last = 5;
	PSM_CHECK(TextureLimits::ClampTargetSlices(0, last));
	PSM_EQ(last, 5u);
	last = 0;
	PSM_CHECK(TextureLimits::ClampTargetSlices(0, last));
	PSM_EQ(last, 0u);
}

PSM_TEST(a_first_slice_beyond_the_limit_or_after_the_last_is_refused) {
	uint32_t last = 6211;
	PSM_CHECK(!TextureLimits::ClampTargetSlices(2048, last));
	last = 3;
	PSM_CHECK(!TextureLimits::ClampTargetSlices(4, last));
}

// NPS5_PSM_BLOCK_VIEWS (BlockViewOf). The shapes are those of a game run: a BC4 array of four 512x512 slices whose
// blocks a kernel stored through a 128x128 image of 8-byte texels that had three slices; the array read all zero.
PSM_TEST(a_block_array_over_a_target_with_its_first_slices) {
	using TextureLimits::BlockViewLayers;
	using TextureLimits::BlockViewOf;
	// The run's shapes: off and the old rule refuse it (the bug), the new mode takes the target's slices.
	PSM_CHECK(BlockViewOf(0, 4, 512, 512, 4, 128, 128, 3) == BlockViewLayers::None);
	PSM_CHECK(BlockViewOf(1, 4, 512, 512, 4, 128, 128, 3) == BlockViewLayers::None);
	PSM_CHECK(BlockViewOf(2, 4, 512, 512, 4, 128, 128, 3) == BlockViewLayers::First);
	PSM_CHECK(BlockViewOf(2, 4, 512, 512, 4, 128, 128, 1) == BlockViewLayers::First);
	// Exactly the T#'s layers: both modes, as before (a virtual-texture pool).
	PSM_CHECK(BlockViewOf(1, 4, 512, 512, 4, 128, 128, 4) == BlockViewLayers::All);
	PSM_CHECK(BlockViewOf(2, 4, 512, 512, 4, 128, 128, 4) == BlockViewLayers::All);
	PSM_CHECK(BlockViewOf(1, 4, 8192, 8192, 1, 2048, 2048, 1) == BlockViewLayers::All);
	PSM_CHECK(BlockViewOf(0, 4, 512, 512, 4, 128, 128, 4) == BlockViewLayers::None);
}

PSM_TEST(other_memory_is_never_a_block_view) {
	using TextureLimits::BlockViewLayers;
	using TextureLimits::BlockViewOf;
	for (const int mode: {1, 2}) {
		PSM_CHECK(BlockViewOf(mode, 4, 512, 512, 4, 128, 128, 5) == BlockViewLayers::None); // more layers than the T#
		PSM_CHECK(BlockViewOf(mode, 4, 512, 512, 4, 128, 64, 3) == BlockViewLayers::None);  // another extent
		PSM_CHECK(BlockViewOf(mode, 4, 512, 512, 4, 512, 512, 3) == BlockViewLayers::None); // texels, not blocks
		PSM_CHECK(BlockViewOf(mode, 4, 512, 512, 4, 127, 128, 3) == BlockViewLayers::None);
		PSM_CHECK(BlockViewOf(mode, 1, 512, 512, 4, 512, 512, 3) == BlockViewLayers::None); // not block-compressed
		PSM_CHECK(BlockViewOf(mode, 4, 512, 512, 4, 128, 128, 0) == BlockViewLayers::None);
		PSM_CHECK(BlockViewOf(mode, 4, 512, 512, 0, 128, 128, 0) == BlockViewLayers::None);
	}
	// Extents that are not whole blocks round up (a 6x6 mip has 2x2 blocks).
	PSM_CHECK(BlockViewOf(2, 4, 6, 6, 2, 2, 2, 1) == BlockViewLayers::First);
	PSM_CHECK(BlockViewOf(2, 4, 6, 6, 2, 1, 1, 1) == BlockViewLayers::None);
}

PSM_TEST_MAIN()
