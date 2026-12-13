// The guest side of LowLatency on the Metal renderer (psm_lowlatency.cpp): no low-latency mode and no frame generation, so every
// call answers as the Vulkan renderer does without VK_NV_low_latency2 (frame 0, nothing marked), and none of them is a stub any more.
// No GPU.
// psm-src: src/graphics/psm/psm_lowlatency.cpp

#include "graphics/presentation/window/lowLatency.h"
#include "graphics/psm/psm_stubs.h"
#include "psm_test.h"

#include <fstream>
#include <string>
#include <thread>

using namespace Libs::Graphics;

namespace {

std::string StubsFile() {
	const std::string here = __FILE__;
	std::ifstream     in(here.substr(0, here.rfind("tests/psm/")) + "src/graphics/psm/psm_seam_stubs.S");
	return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

} // namespace

PSM_TEST(a_cpu_flip_has_no_latency_frame) {
	// sceVideoOutSubmitFlip: Begin, the reservation takes the frame, End (videoOut.cpp VideoOutSubmitFlip / ReserveFlipRequest).
	for (int i = 0; i < 1000; i++) {
		const auto begun = LowLatency::BeginCpuFlip();
		PSM_CHECK(begun == 0);
		PSM_CHECK(LowLatency::TakeCpuFlipFrame() == 0);
		LowLatency::EndCpuFlip(begun);
	}
	// A reservation without a Begin on this thread (a GPU flip's thread) takes nothing either.
	PSM_CHECK(LowLatency::TakeCpuFlipFrame() == 0);
}

PSM_TEST(the_mode_is_never_on) {
	PSM_CHECK(!LowLatency::Enabled());
	PSM_CHECK(!LowLatency::WantExtensions(true, true));
}

PSM_TEST(threads_do_not_see_each_others_frames) {
	uint64_t other = 1;
	std::thread t([&] {
		(void)LowLatency::BeginCpuFlip();
		other = LowLatency::TakeCpuFlipFrame();
	});
	t.join();
	PSM_CHECK(other == 0);
	PSM_CHECK(LowLatency::TakeCpuFlipFrame() == 0);
}

PSM_TEST(they_are_no_longer_stubs) {
	const auto s = StubsFile();
	if (s.empty()) {
		std::printf("     (no psm_seam_stubs.S here: skipped)\n");
		return;
	}
	PSM_CHECK(s.find("LowLatency") == std::string::npos);
	for (const char* name: {"Libs::Graphics::LowLatency::BeginCpuFlip()", "Libs::Graphics::LowLatency::EndCpuFlip(unsigned long long)",
	                        "Libs::Graphics::LowLatency::TakeCpuFlipFrame()"}) {
		PSM_CHECK(Psm::Stubs::WhyAllowed(name) == nullptr); // were it called as a stub again, the gate must see it
	}
}

PSM_TEST_MAIN()
