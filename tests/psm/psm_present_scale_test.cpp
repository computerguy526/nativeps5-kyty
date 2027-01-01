// NPS5_PSM_PRESENT_MFX (psm_present_scale.h): when the display buffer is scaled with MetalFX spatial before the present.
// No GPU.
#include "graphics/psm/psm_present_scale.h"
#include "psm_test.h"

namespace PS = Libs::Graphics::Psm::PresentScale;

PSM_TEST(word) {
	PSM_CHECK(PS::Parse("1") == PS::Mode::Spatial);
	PSM_CHECK(PS::Parse("spatial") == PS::Mode::Spatial);
	PSM_CHECK(PS::Parse(nullptr) == PS::Mode::Off);
	PSM_CHECK(PS::Parse("") == PS::Mode::Off);
	PSM_CHECK(PS::Parse("0") == PS::Mode::Off);
	PSM_CHECK(PS::Parse("temporal") == PS::Mode::Off);
}

PSM_TEST(enlargement_is_scaled) {
	PSM_CHECK(PS::Wanted(PS::Mode::Spatial, 1920, 1080, 3024, 1701)); // 1080p buffer, full-screen 14" laptop
	PSM_CHECK(PS::Wanted(PS::Mode::Spatial, 1920, 1080, 3840, 2160));
	PSM_CHECK(PS::Wanted(PS::Mode::Spatial, 1280, 720, 3840, 2160)); // exactly 3x
}

PSM_TEST(same_or_smaller_keeps_the_plain_present) {
	PSM_CHECK(!PS::Wanted(PS::Mode::Spatial, 1920, 1080, 1920, 1080));
	PSM_CHECK(!PS::Wanted(PS::Mode::Spatial, 1920, 1080, 1122, 632)); // the 40 % test window
	PSM_CHECK(!PS::Wanted(PS::Mode::Spatial, 3840, 2160, 3024, 1701));
	PSM_CHECK(!PS::Wanted(PS::Mode::Spatial, 1920, 1080, 2400, 1000)); // one side smaller (other aspect)
}

PSM_TEST(limits) {
	PSM_CHECK(!PS::Wanted(PS::Mode::Off, 1920, 1080, 3840, 2160));
	PSM_CHECK(!PS::Wanted(PS::Mode::Spatial, 0, 0, 3840, 2160));
	PSM_CHECK(!PS::Wanted(PS::Mode::Spatial, 960, 540, 3840, 2160)); // 4x: beyond the scaler's range here
	PSM_CHECK(!PS::Wanted(PS::Mode::Spatial, 8000, 8000, 20000, 20000));
}

PSM_TEST_MAIN()
