// psm_cover.h: which buffer writes count as a write of an image's memory.
#include "graphics/psm/psm_cover.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm::Cover;

constexpr uint64_t Image = 0x2a0000; // 1440x810 of 2 bytes, whole 64 KiB blocks

PSM_TEST(the_default_is_twice_the_image) {
	PSM_CHECK(Covers(0x1000000, Image, 0x1000000, Image, 1000));
	PSM_CHECK(Covers(0x1000000, Image - Image / 16u, 0x1000000, Image, 1000)); // padding left out
	PSM_CHECK(!Covers(0x1000000, Image - Image / 16u - 0x1000, 0x1000000, Image, 1000));
	// The Rayman frame buffer: 0x540000 cleared whole, the image 0x20000 into it (TNT1, 12-13).
	PSM_CHECK(Covers(0x408c820000ull, 0x540000, 0x408c840000ull, Image, 1000));
	PSM_CHECK(!Covers(0x408c820000ull, 0x560000 + 0x20000, 0x408c840000ull, Image, 1000));
}

PSM_TEST(a_smaller_slack_leaves_out_the_larger_buffer) {
	PSM_CHECK(!Covers(0x408c820000ull, 0x540000, 0x408c840000ull, Image, 250));
	PSM_CHECK(Covers(0x408c840000ull, Image, 0x408c840000ull, Image, 0));
	PSM_CHECK(Covers(0x408c840000ull, Image + 65536, 0x408c840000ull, Image, 0));
	PSM_CHECK(!Covers(0x408c840000ull, Image + 65537, 0x408c840000ull, Image, 0));
}

PSM_TEST(it_must_start_at_or_before_the_image) {
	PSM_CHECK(!Covers(0x408c840000ull + 4, Image, 0x408c840000ull, Image, 1000));
	PSM_CHECK(!Covers(0, 0, 0, 0, 1000));
	PSM_CHECK(SizeFits(Image, Image, 0) && !SizeFits(Image / 2u, Image, 1000));
}

PSM_TEST_MAIN()
