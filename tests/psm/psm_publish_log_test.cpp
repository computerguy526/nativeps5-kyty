// NPS5_PSM_PUBLISH_LOG (psm_publish_log.h): the word that lifts psm's first-8 publish log limit.
#include "graphics/psm/psm_publish_log.h"
#include "psm_test.h"

using Libs::Graphics::Psm::PublishLog::Parse;

PSM_TEST(unset_keeps_first_8) {
	PSM_CHECK(!Parse(nullptr).on);
	PSM_CHECK(Parse(nullptr).limit == 8);
	PSM_CHECK(!Parse("").on);
	PSM_CHECK(Parse("").limit == 8);
}

PSM_TEST(number_sets_limit) {
	PSM_CHECK(Parse("200").on);
	PSM_CHECK(Parse("200").limit == 200);
	PSM_CHECK(Parse("0").on);
	PSM_CHECK(Parse("0").limit == 0); // every publish
	PSM_CHECK(Parse("1").limit == 1);
}

PSM_TEST(junk_is_off) {
	PSM_CHECK(!Parse("x").on);
	PSM_CHECK(Parse("x").limit == 8);
	PSM_CHECK(!Parse("-3").on);
}

PSM_TEST_MAIN()
