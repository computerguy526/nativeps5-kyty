// KYTY_DEPTH_COMPRESS_DISABLE_BIND: the draw that only expands a cleared depth image keeps its depth target (psm_target.mm DepthActive
// uses psm_depth_use.h). Rayman's 1x1 stand-in shadow map of levels without sun: HTILE fast-cleared, then one
// draw with depth and stencil tests off and DEPTH_COMPRESS_DISABLE set, then read as a texture. No GPU.
#include "graphics/psm/psm_depth_use.h"
#include "psm_test.h"

using Libs::Graphics::Psm::DepthTargetUsed;
using Libs::Graphics::Psm::DepthUse;

namespace {
DepthUse StandIn() {
	DepthUse u;
	u.depth_compress_disable = true;
	u.htile_acceleration     = true;
	return u;
}
} // namespace

// Without the word the draw has no depth target: the clear never lands (the fault).
PSM_TEST(expanding_draw_is_unbound_without_the_word) {
	PSM_CHECK(!DepthTargetUsed(StandIn(), false));
}

// With it the target is bound and the pending clear is taken by the pass.
PSM_TEST(expanding_draw_binds_with_the_word) {
	PSM_CHECK(DepthTargetUsed(StandIn(), true));
}

// Only that case: no HTILE, or compress-disable off, or nothing else on: still unbound.
PSM_TEST(nothing_else_changes) {
	auto no_htile = StandIn();
	no_htile.htile_acceleration = false;
	PSM_CHECK(!DepthTargetUsed(no_htile, true));
	auto no_disable = StandIn();
	no_disable.depth_compress_disable = false;
	PSM_CHECK(!DepthTargetUsed(no_disable, true));
	PSM_CHECK(!DepthTargetUsed(DepthUse {}, true));
	DepthUse tested;
	tested.z_enable = true;
	PSM_CHECK(DepthTargetUsed(tested, false)); // an ordinary draw is unchanged
	DepthUse stencil;
	stencil.has_stencil    = true;
	stencil.stencil_enable = true;
	PSM_CHECK(DepthTargetUsed(stencil, false));
}

PSM_TEST_MAIN()
