// What the words of a title profile mean for this renderer (psm_settings.h), CPU only.

#include "graphics/psm/psm_settings.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm::Settings;

// Off unless this renderer's own word turns them on: a profile that has KYTY_BINDLESS=1 changes nothing.
PSM_TEST(bindless_is_off_by_default) {
	PSM_CHECK(!Bindless(nullptr, nullptr));
	PSM_CHECK(!Bindless(nullptr, "1"));
	PSM_CHECK(!Bindless("", "1"));
	PSM_CHECK(!Bindless("0", "1"));
}

PSM_TEST(bindless_own_word) {
	PSM_CHECK(Bindless("1", nullptr));
	PSM_CHECK(Bindless("1", "1"));
	PSM_CHECK(!Bindless("1", "0")); // the title's profile says no
}

// The one switch: "profile" (or BindlessDefault = "profile") follows the title's word.
PSM_TEST(bindless_follows_the_profile) {
	PSM_CHECK(Bindless("profile", "1"));
	PSM_CHECK(!Bindless("profile", "0"));
	PSM_CHECK(!Bindless("profile", nullptr));
	PSM_CHECK(Bindless(nullptr, "1", "profile"));
	PSM_CHECK(!Bindless(nullptr, nullptr, "profile"));
	PSM_CHECK(!Bindless("0", "1", "profile")); // its own word still turns them off
}

// KYTY_PIPELINE_SKIP: 1 (the shared preset) and not set leave the frame's budget in charge.
PSM_TEST(draws_wait_for_pipelines) {
	PSM_EQ(DrawWaitMs(nullptr, nullptr, nullptr), NoFixedWait);
	PSM_EQ(DrawWaitMs(nullptr, "1", "8000"), NoFixedWait);
	PSM_EQ(DrawWaitMs(nullptr, "", "8000"), NoFixedWait);
	PSM_EQ(DrawWaitMs(nullptr, "0", "8000"), int64_t {8000});
	PSM_EQ(DrawWaitMs(nullptr, "0", nullptr), int64_t {-1});
	PSM_EQ(DrawWaitMs(nullptr, "0", "0"), int64_t {-1});
	// The renderer's own word wins.
	PSM_EQ(DrawWaitMs("0", "0", "8000"), int64_t {0});
	PSM_EQ(DrawWaitMs("-1", "1", nullptr), int64_t {-1});
	PSM_EQ(DrawWaitMs("25", "0", "8000"), int64_t {25});
}

PSM_TEST(drawn_images_are_published) {
	PSM_CHECK(!Publish(nullptr, nullptr));
	PSM_CHECK(!Publish(nullptr, "0"));
	PSM_CHECK(!Publish(nullptr, ""));
	PSM_CHECK(Publish(nullptr, "1"));
	PSM_CHECK(Publish(nullptr, "verify"));
	PSM_CHECK(!Publish("0", "1"));
	PSM_CHECK(Publish("1", nullptr));
	PSM_CHECK(Publish("1", "0"));
}

PSM_TEST_MAIN()
