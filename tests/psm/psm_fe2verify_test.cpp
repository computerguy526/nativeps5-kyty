// psm_fe2verify.h: the frame list of NPS5_PSM_FEEDBACK_EARLY_VERIFY; psm_cache_state.h: FEEDBACK_EARLY=2's record variant.
#include "graphics/psm/psm_cache_state.h"
#include "graphics/psm/psm_fe2verify.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm;

PSM_TEST(frames_parse) {
	const auto f = Fe2Verify::Frames::Parse("2600-2601,3000");
	PSM_CHECK(f.ranges.size() == 2);
	PSM_CHECK(f.Has(2600) && f.Has(2601) && f.Has(3000));
	PSM_CHECK(!f.Has(2599) && !f.Has(2602) && !f.Has(3001));
	PSM_CHECK(Fe2Verify::Frames::Parse(nullptr).ranges.empty());
	PSM_CHECK(Fe2Verify::Frames::Parse("").ranges.empty());
	PSM_CHECK(Fe2Verify::Frames::Parse("x").ranges.empty());
	PSM_CHECK(Fe2Verify::Frames::Parse("9-3").ranges.empty()); // backwards: nothing
	PSM_CHECK(Fe2Verify::Frames::Parse("5-").ranges.empty());
}

PSM_TEST(kill_early_variant_round_trip) {
	PSM_CHECK(Cache::VariantOf(ShaderFlagKillEarly) == Cache::VariantKillEarly);
	PSM_CHECK(Cache::FlagsOf(Cache::VariantKillEarly) == ShaderFlagKillEarly);
	PSM_CHECK(Cache::VariantOf(ShaderFlagNone) == Cache::VariantNone);
	// Distinct from the other variants (its own record and module key).
	PSM_CHECK((Cache::VariantKillEarly & (Cache::VariantFixupClip | Cache::VariantFlipY | Cache::VariantRectList | Cache::VariantRayLimit |
	                                      Cache::VariantNoDepthExport)) == 0);
	PSM_CHECK(Cache::VariantOf(ShaderFlagKillEarly | ShaderFlagNoDepthExport) == (Cache::VariantKillEarly | Cache::VariantNoDepthExport));
}

PSM_TEST_MAIN()
