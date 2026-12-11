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

PSM_TEST(a_draw_takes_the_newest_result_the_gpu_is_done_with) {
	DelayedRing ring;
	uint64_t    gpu  = 0; // the newest completed tick
	const auto  done = [&](uint64_t tick) { return tick <= gpu; };
	// Nothing written, or nothing completed: no draw.
	PSM_CHECK(ring.Newest(100, done) == -1);
	const int first = ring.Writable(-1, done);
	PSM_CHECK(first >= 0);
	ring.Written(first, 10, 100);
	PSM_CHECK(ring.Newest(100, done) == -1);
	gpu = 9;
	PSM_CHECK(ring.Newest(101, done) == -1);
	// Frame 100's result is used while frame 101's is with the GPU.
	const int second = ring.Writable(-1, done);
	PSM_CHECK(second >= 0 && second != first);
	ring.Written(second, 11, 101);
	gpu = 10;
	PSM_CHECK(ring.Newest(102, done) == first);
	gpu = 11;
	PSM_CHECK(ring.Newest(102, done) == second);
	// An old result is not used: the draw was away in between.
	PSM_CHECK(ring.Newest(101 + DelayedRing::MaxAge, done) == second);
	PSM_CHECK(ring.Newest(102 + DelayedRing::MaxAge, done) == -1);
}

PSM_TEST(a_result_in_use_is_not_written) {
	DelayedRing ring;
	uint64_t    gpu  = 0;
	const auto  done = [&](uint64_t tick) { return tick <= gpu; };
	// Far behind: every slot is with the GPU, so there is no copy.
	for (uint64_t tick = 1; tick <= DelayedRing::Size; tick++) {
		const int slot = ring.Writable(ring.Newest(tick, done), done);
		PSM_CHECK(slot >= 0);
		ring.Written(slot, tick, tick);
	}
	PSM_CHECK(ring.Writable(ring.Newest(5, done), done) == -1);
	// The first completes: it is the newest result, and stays.
	gpu = 1;
	const int newest = ring.Newest(5, done);
	PSM_CHECK(newest >= 0 && ring.Writable(newest, done) == -1);
	// A hundred frames, the GPU two behind: always a result, always a place for the copy.
	gpu = DelayedRing::Size;
	for (uint64_t frame = DelayedRing::Size + 1; frame < 100; frame++) {
		gpu             = frame - 2;
		const int use   = ring.Newest(frame, done);
		const int write = ring.Writable(use, done);
		PSM_CHECK(use >= 0 && write >= 0 && use != write);
		ring.Written(write, frame, frame);
	}
}

PSM_TEST(old_addresses_make_room) {
	RecentAddresses<int, 4, 100> table;
	bool                         reused = true;
	for (uint64_t a = 1; a <= 4; a++) {
		auto* v = table.Get(a, 10 + a, &reused);
		PSM_CHECK(v != nullptr && *v == 0 && !reused);
		*v = static_cast<int>(a);
	}
	for (uint64_t frame = 20; frame < 200; frame++) { // 2..4 stay in use
		for (uint64_t a = 2; a <= 4; a++) {
			auto* v = table.Get(a, frame, &reused);
			PSM_CHECK(v != nullptr && *v == static_cast<int>(a) && !reused);
		}
		(void)table.Get(1, 20, &reused);
	}
	// Too early for a fifth; later it takes the place of address 1, and only that.
	PSM_CHECK(table.Get(5, 119, &reused) == nullptr && table.Refused() == 1);
	auto* five = table.Get(5, 200, &reused);
	PSM_CHECK(five != nullptr && reused && *five == 1 && table.Evicted() == 1);
	*five = 5;
	PSM_CHECK(*table.Get(5, 201, &reused) == 5 && !reused);
	PSM_CHECK(*table.Get(4, 201, &reused) == 4 && !reused);
	// Ever new addresses, each asked for once: a few are taken in, then no more.
	uint32_t taken = 0;
	for (uint64_t i = 0; i < 1000; i++) {
		taken += table.Get(100 + i, 1000 + i * 200, &reused) != nullptr ? 1 : 0;
	}
	PSM_CHECK(taken >= 4 && taken <= 12);
	PSM_CHECK(table.Refused() > 900);
}

// Which dispatches a frame can do without while their kernel is built.
PSM_TEST(a_dispatch_is_left_out_only_when_its_picture_comes_back_every_frame) {
	KernelBudget budget(6'000'000);
	PSM_CHECK(!budget.EveryFrame(1, 7, 10)); // never written
	for (uint64_t frame = 10; frame < 13; frame++) {
		budget.NoteWrite(1, 7, frame);
		budget.NoteWrite(1, 7, frame); // (twice a frame)
	}
	PSM_CHECK(!budget.EveryFrame(1, 7, 13)); // three frames
	budget.NoteWrite(1, 7, 13);
	PSM_CHECK(budget.EveryFrame(1, 7, 13) && budget.EveryFrame(1, 7, 14));
	PSM_CHECK(!budget.EveryFrame(1, 8, 14)); // another size or format
	PSM_CHECK(!budget.EveryFrame(2, 7, 14)); // elsewhere
	PSM_CHECK(!budget.EveryFrame(1, 7, 15)); // a frame without it: it is not made every frame
	// Asked for and left out counts as written: it may stay out for some frames.
	budget.NoteWrite(1, 7, 14);
	PSM_CHECK(budget.EveryFrame(1, 7, 15));
	budget.NoteWrite(1, 7, 16);
	PSM_CHECK(!budget.EveryFrame(1, 7, 16));
}

PSM_TEST(pictures_that_share_memory_are_never_left_out) {
	KernelBudget budget(6'000'000);
	for (uint64_t frame = 0; frame < 20; frame++) { // two surfaces in one place, each every frame
		budget.NoteWrite(1, 7, frame);
		PSM_CHECK(!budget.EveryFrame(1, 8, frame));
		budget.NoteWrite(1, 8, frame);
		PSM_CHECK(!budget.EveryFrame(1, 7, frame));
	}
	for (uint64_t frame = 0; frame < 20; frame++) { // a dispatch's picture, and a draw's target
		budget.NoteWrite(2, 7, frame);
		budget.NoteWrite(2, KernelBudget::AnyDraw, frame);
		PSM_CHECK(!budget.EveryFrame(2, 7, frame));
		PSM_CHECK(!budget.EveryFrame(2, KernelBudget::AnyDraw, frame));
	}
}

PSM_TEST(a_frame_waits_for_dispatches_within_its_budget) {
	KernelBudget budget(6'000'000);
	PSM_CHECK(budget.RemainingNs(1) == 6'000'000);
	budget.Spend(1, 4'000'000);
	PSM_CHECK(budget.RemainingNs(1) == 2'000'000);
	budget.Spend(1, 40'000'000); // one that had to wait
	PSM_CHECK(budget.RemainingNs(1) == 0);
	PSM_CHECK(budget.RemainingNs(2) == 6'000'000); // the next frame
	budget.Spend(2, 1'000'000);
	PSM_CHECK(budget.RemainingNs(2) == 5'000'000);
}

PSM_TEST(a_target_is_noted_once_a_frame) {
	PipelineBudget budget(6'000'000);
	PSM_CHECK(budget.NoteTarget(1, 1) && !budget.NoteTarget(1, 1));
	PSM_CHECK(budget.NoteTarget(2, 1) && budget.NoteTarget(1, 1) && budget.NoteTarget(1, 2));
}

// Only an object with its own depth may be missing for a frame.
PSM_TEST(what_leaves_a_hole) {
	constexpr uint32_t Less = 1, Equal = 2, LessEqual = 3, GreaterEqual = 6, Always = 7;
	for (const uint32_t compare: {Less, LessEqual, GreaterEqual}) {
		PSM_CHECK(StandsAlone(true, true, compare, 300));
		PSM_CHECK(!StandsAlone(true, false, compare, 300)); // behind a pre-pass, or a light
		PSM_CHECK(!StandsAlone(true, true, compare, 3) && !StandsAlone(true, true, compare, 6)); // over the whole picture
	}
	PSM_CHECK(!StandsAlone(true, true, Equal, 300) && !StandsAlone(true, false, Equal, 300));
	PSM_CHECK(!StandsAlone(false, false, Less, 300) && !StandsAlone(false, true, Less, 300));
	PSM_CHECK(!StandsAlone(true, true, Always, 300) && !StandsAlone(true, true, 0, 300));
}

// A few of them: not the scene.
PSM_TEST(only_a_few_draws_are_left_out) {
	PipelineBudget budget(6'000'000);
	budget.NoteTarget(0x1000, 7);
	for (uint32_t i = 0; i < PipelineBudget::MostLeftOut; i++) {
		PSM_CHECK(!budget.LeftOutEnough());
		budget.NoteLeftOut();
	}
	PSM_CHECK(budget.LeftOutEnough());
	budget.NoteTarget(0x2000, 7); // another target of the frame
	PSM_CHECK(budget.LeftOutEnough());
	budget.NoteTarget(0x1000, 8); // the next frame
	PSM_CHECK(!budget.LeftOutEnough());
}

PSM_TEST(a_converted_record_becomes_a_direct_draw) {
	DrawArgs indirect, direct;
	indirect.kind       = DrawArgs::Kind::IndexedIndirect;
	indirect.index_type = 1;
	const uint32_t record[10] = {4, 2, 1, 0, 300, 0xfffffff9u, 3, 4, 0x18, 6};
	PSM_CHECK(DirectMeshDraw(record, indirect, direct));
	PSM_CHECK(direct.kind == DrawArgs::Kind::Indexed && direct.index_count == 300 &&
	          direct.instance_count == 2 && direct.index_addr == 0x600000018ull);
	PSM_CHECK(direct.base_vertex == -7 && direct.first_instance == 3 && direct.index_type == 1 &&
	          direct.offsets_from_args && direct.args_addr == 0);
	indirect.kind = DrawArgs::Kind::AutoIndirect;
	PSM_CHECK(DirectMeshDraw(record, indirect, direct));
	PSM_CHECK(direct.kind == DrawArgs::Kind::Auto && direct.first_vertex == 0xfffffff9u &&
	          direct.index_addr == 0);
	// A refused or never written record.
	const uint32_t zero[10] {};
	PSM_CHECK(!DirectMeshDraw(zero, indirect, direct));
	const uint32_t refused[10] = {0, 0, 1, 0, 0xffffffffu};
	PSM_CHECK(!DirectMeshDraw(refused, indirect, direct));
}

PSM_TEST(known_programs_are_found_and_no_others) {
	static KnownPrograms known;
	PSM_CHECK(!known.Has(0));
	PSM_CHECK(!known.Has(77));
	known.Add(0);
	PSM_CHECK(!known.Has(0));
	uint64_t key = 0x9e3779b97f4a7c15ull;
	std::vector<uint64_t> keys;
	for (int i = 0; i < 200; i++) {
		keys.push_back(key);
		key = (key ^ (key >> 29u)) * 0xbf58476d1ce4e5b9ull;
	}
	for (int i = 0; i < 100; i++) {
		known.Add(keys[i]);
		known.Add(keys[i]);
	}
	for (int i = 0; i < 200; i++) PSM_EQ(known.Has(keys[i]), i < 100);
	// Full: what does not fit is not found, what was there still is.
	for (uint64_t k = 1; k < 100000; k++) known.Add(k * 0x100000001b3ull);
	for (int i = 0; i < 100; i++) PSM_CHECK(known.Has(keys[i]));
	for (int i = 100; i < 200; i++) PSM_CHECK(!known.Has(keys[i]));
}

PSM_TEST(a_query_box_writes_no_target) {
	PSM_CHECK(!WritesTargets(0, false, false, false, false, false));
	PSM_CHECK(!WritesTargets(0, true, false, false, false, false));
	PSM_CHECK(!WritesTargets(0, false, true, true, true, true)); // no depth buffer
	PSM_CHECK(WritesTargets(1, true, false, false, false, false));
	PSM_CHECK(WritesTargets(0, true, true, false, false, false));
	PSM_CHECK(WritesTargets(0, true, false, true, false, false));
	PSM_CHECK(WritesTargets(0, true, false, false, true, false));
	PSM_CHECK(WritesTargets(0, true, false, false, false, true));
}

PSM_TEST_MAIN()
