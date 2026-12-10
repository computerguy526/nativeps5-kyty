// psm-flags: -Wno-invalid-offsetof
// Scissor rules and primitive expansion of guest draws (psm_draw_util.h), CPU only.

#include "graphics/psm/psm_draw_util.h"
#include "psm_test.h"

#include <vector>

namespace Libs::Graphics::Psm {
static int g_unsupported;
void       Unsupported(const char*) {
	g_unsupported++;
}
} // namespace Libs::Graphics::Psm

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;

static bool Same(const Rect& r, int l, int t, int right, int b) {
	return r.left == l && r.top == t && r.right == right && r.bottom == b;
}

PSM_TEST(scissor_intersection) {
	HW::Context ctx;
	ctx.SetScreenScissor(0, 0, 1920, 1080);
	ctx.SetGenericScissor(100, 50, 4000, 4000, false);
	HW::ScanModeControl smc;
	smc.vport_scissor_enable = true;
	ctx.SetViewportScissor(0, 0, 0, 800, 600, false);
	PSM_CHECK(Same(FinalScissor(ctx.GetScreenViewport(), smc, 0, 1920, 1080), 100, 50, 800, 600));
	// Clamped to the framebuffer.
	PSM_CHECK(Same(FinalScissor(ctx.GetScreenViewport(), smc, 0, 640, 360), 100, 50, 640, 360));
	// Without the viewport scissor.
	smc.vport_scissor_enable = false;
	PSM_CHECK(Same(FinalScissor(ctx.GetScreenViewport(), smc, 0, 1920, 1080), 100, 50, 1920, 1080));
	// The window offset moves only the rectangles that ask for it.
	ctx.SetWindowOffset(10, 20);
	ctx.SetGenericScissor(100, 50, 200, 100, true);
	PSM_CHECK(Same(FinalScissor(ctx.GetScreenViewport(), smc, 0, 1920, 1080), 110, 70, 210, 120));
	// Empty.
	ctx.SetScreenScissor(0, 0, 0, 0);
	PSM_CHECK(!FinalScissor(ctx.GetScreenViewport(), smc, 0, 1920, 1080).Valid());
}

PSM_TEST(scissor_clip_rects) {
	HW::Context ctx;
	HW::ScanModeControl smc;
	smc.vport_scissor_enable = false;
	ctx.SetScreenScissor(0, 0, 1000, 1000);
	ctx.SetClipRectRule(0xaaaa); // inside rectangle 0
	ctx.SetClipRectTL(0, 10, 20, false);
	ctx.SetClipRectBR(0, 30, 40);
	PSM_CHECK(Same(FinalScissor(ctx.GetScreenViewport(), smc, 0, 1000, 1000), 10, 20, 30, 40));
	ctx.SetClipRectRule(0); // nothing passes
	PSM_CHECK(!FinalScissor(ctx.GetScreenViewport(), smc, 0, 1000, 1000).Valid());
	g_unsupported = 0;
	ctx.SetClipRectRule(0x1234); // not an intersection: left alone, counted
	PSM_CHECK(Same(FinalScissor(ctx.GetScreenViewport(), smc, 0, 1000, 1000), 0, 0, 1000, 1000));
	PSM_CHECK(g_unsupported == 1);
}

PSM_TEST(fan_expansion) {
	std::vector<uint32_t> out;
	ExpandFans(out, 5, 5, {});
	PSM_CHECK((out == std::vector<uint32_t> {1, 2, 0, 2, 3, 0, 3, 4, 0}));
	ExpandFans(out, 8, 4, {}); // two quads
	PSM_CHECK((out == std::vector<uint32_t> {1, 2, 0, 2, 3, 0, 5, 6, 4, 6, 7, 4}));
	ExpandFans(out, 4, 4, {9, 8, 7, 6}); // the draw's own indices
	PSM_CHECK((out == std::vector<uint32_t> {8, 7, 9, 7, 6, 9}));
	ExpandFans(out, 2, 2, {});
	PSM_CHECK(out.empty());
	ExpandFans(out, 7, 4, {}); // a partial quad is dropped
	PSM_CHECK(out.size() == 6);
}

PSM_TEST(fullscreen_shapes) {
	const float sx[] = {-1, 1, -1, 1}, sy[] = {-1, -1, 1, 1};
	PSM_CHECK(CornersCoverClipSpace(sx, sy, 4));
	const float fx[] = {-1, 1, 1, -1}, fy[] = {-1, -1, 1, 1}; // a bow tie as a strip
	PSM_CHECK(!CornersCoverClipSpace(fx, fy, 4));
	const float hx[] = {-1, 0, -1, 0}, hy[] = {-1, -1, 1, 1}; // half the screen
	PSM_CHECK(!CornersCoverClipSpace(hx, hy, 4));
	const float tx[] = {-1, 3, -1}, ty[] = {-1, -1, 3};
	PSM_CHECK(CornersCoverClipSpace(tx, ty, 3));
	const float ux[] = {3, -1, -1}, uy[] = {1, -3, 1};
	PSM_CHECK(CornersCoverClipSpace(ux, uy, 3));
	const float vx[] = {-1, 1, -1}, vy[] = {-1, -1, 1}; // only the lower left half
	PSM_CHECK(!CornersCoverClipSpace(vx, vy, 3));
	const float uv[] = {0, 1, 0, 1}, uw[] = {0, 0, 1, 1};
	PSM_CHECK(!CornersCoverClipSpace(uv, uw, 4));
}

PSM_TEST(pipeline_budget) {
	PipelineBudget budget(6000000);
	// A target is recurrent once it was drawn in four frames running.
	for (uint64_t frame = 10; frame < 13; frame++) {
		budget.NoteTarget(0x1000, frame);
		PSM_CHECK(budget.MustWait(3840, 2160, true));
	}
	budget.NoteTarget(0x1000, 13);
	PSM_CHECK(!budget.MustWait(3840, 2160, true));
	// Depth-only and small targets are never skipped.
	PSM_CHECK(budget.MustWait(3840, 2160, false));
	PSM_CHECK(budget.MustWait(1024, 512, true));
	// Another target in the same frame does not inherit it.
	budget.NoteTarget(0x2000, 13);
	PSM_CHECK(budget.MustWait(3840, 2160, true));
	budget.NoteTarget(0x1000, 13);
	PSM_CHECK(!budget.MustWait(3840, 2160, true));
	// The budget is the frame's.
	PSM_CHECK(budget.RemainingNs() == 6000000);
	budget.Spend(4000000);
	PSM_CHECK(budget.RemainingNs() == 2000000);
	budget.Spend(9000000);
	PSM_CHECK(budget.RemainingNs() == 0);
	budget.NoteTarget(0x1000, 14);
	PSM_CHECK(budget.RemainingNs() == 6000000);
	PSM_CHECK(!budget.MustWait(3840, 2160, true));
	// A frame without it starts over.
	budget.NoteTarget(0x1000, 16);
	PSM_CHECK(budget.MustWait(3840, 2160, true));
}

PSM_TEST_MAIN()
