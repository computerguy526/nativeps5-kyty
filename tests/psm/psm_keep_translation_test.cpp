#include "graphics/psm/psm_keep_translation.h"
#include "psm_test.h"

using Libs::Graphics::Psm::KeepTranslation::FromEnv;

PSM_TEST(keep_translation_defaults_on) {
	PSM_CHECK(FromEnv(nullptr));
	PSM_CHECK(FromEnv(""));
	PSM_CHECK(FromEnv("x"));
}

PSM_TEST(keep_translation_word_values) {
	PSM_CHECK(!FromEnv("0"));
	PSM_CHECK(!FromEnv("0x0"));
	PSM_CHECK(FromEnv("1"));
	PSM_CHECK(FromEnv("2"));
}

PSM_TEST_MAIN()
