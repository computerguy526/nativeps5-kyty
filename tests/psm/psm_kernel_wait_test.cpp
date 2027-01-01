// NPS5_PSM_RT_NOWAIT (psm_kernel_wait.h): how long a dispatch waits for a kernel Metal is still building.
#include "graphics/psm/psm_kernel_wait.h"
#include "psm_test.h"

namespace KW = Libs::Graphics::Psm::KernelWait;

PSM_TEST(word_parses) {
	PSM_CHECK(KW::ParseRayNoWait("1"));
	PSM_CHECK(!KW::ParseRayNoWait("0"));
	PSM_CHECK(!KW::ParseRayNoWait(""));
	PSM_CHECK(!KW::ParseRayNoWait(nullptr));
}

PSM_TEST(word_off_keeps_old_limits) {
	// negative control: without the word a ray kernel waits like any other
	PSM_CHECK(KW::LimitNs(false, 4'000'000u, true, false) == KW::LongestNs);
	PSM_CHECK(KW::LimitNs(true, 4'000'000u, true, false) == 4'000'000u);
	PSM_CHECK(KW::LimitNs(false, 4'000'000u, false, false) == KW::LongestNs);
	PSM_CHECK(KW::LimitNs(true, 0u, false, false) == 0u);
}

PSM_TEST(word_on_acts_on_ray_kernels_only) {
	PSM_CHECK(KW::LimitNs(false, 4'000'000u, true, true) == 0u);
	PSM_CHECK(KW::LimitNs(true, 4'000'000u, true, true) == 0u);
	PSM_CHECK(KW::LimitNs(false, 4'000'000u, false, true) == KW::LongestNs); // other kernels still wait
	PSM_CHECK(KW::LimitNs(true, 4'000'000u, false, true) == 4'000'000u);
}

PSM_TEST_MAIN()
