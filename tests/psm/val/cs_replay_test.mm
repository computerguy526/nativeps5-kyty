// psm-src: src/graphics/psm/psm_dispcap_format.cpp
// psm-src: src/graphics/psm/psm_spirv.cpp
// psm-src: src/graphics/psm/psm_segptr.cpp
// psm-flags: -I/opt/homebrew/opt/spirv-cross/include -DXXH_INLINE_ALL -lcompression
// psm-flags: /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-msl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-glsl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-core.a
// cs_replay's selftest (tests/psm/val/cs_replay.mm --selftest) in the psm suite: synthetic captures and kernels only.
#define CS_REPLAY_NO_MAIN 1
#include "cs_replay.mm"
#include "psm_test.h"

PSM_TEST(cs_replay_selftest) {
	if (PsmTest::Device() == nil) return;
	PSM_EQ(CsReplay::Selftest(), 0);
}

PSM_TEST_MAIN()
