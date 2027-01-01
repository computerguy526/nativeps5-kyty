// psm-flags: -Wno-invalid-offsetof
// Scissor rules and primitive expansion of guest draws (psm_draw_util.h), CPU only.

#include "graphics/psm/psm_draw_util.h"
#include "graphics/psm/psm_records.h"
#include "graphics/psm/psm_shader.h"
#include "psm_test.h"

#include <array>
#include <cstring>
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

PSM_TEST(the_record_before_the_newest_is_found_only_when_done) {
	DelayedRing ring;
	uint64_t    gpu  = 0;
	const auto  done = [&](uint64_t tick) { return tick <= gpu; };
	PSM_CHECK(ring.Before(-1, done) == -1);
	const int a = ring.Writable(-1, done);
	ring.Written(a, 1, 1);
	gpu = 1;
	PSM_CHECK(ring.Before(ring.Newest(2, done), done) == -1); // the first result has none before it
	const int b = ring.Writable(ring.Newest(2, done), done);
	ring.Written(b, 2, 2);
	PSM_CHECK(ring.Before(ring.Newest(3, done), done) == -1); // b not done: the newest is a, nothing before it
	gpu = 2;
	PSM_CHECK(ring.Newest(3, done) == b && ring.Before(b, done) == a);
	// A gap in the copies (one frame without a slot): no "before", the newest stands alone.
	const int c = ring.Writable(b, done);
	ring.Written(c, 3, 3);
	gpu = 3;
	PSM_CHECK(ring.Before(ring.Newest(4, done), done) == b);
}

PSM_TEST(an_old_record_is_drawn_only_while_it_holds_still) {
	const uint32_t empty[10] {};
	const uint32_t burst[10] = {2, 1, 1, 0, 360, 0, 0, 0, 0x1000, 5};
	uint32_t       moved[10];
	std::memcpy(moved, burst, sizeof(moved));
	moved[4] = 288; // particles died
	uint32_t ring2[10];
	std::memcpy(ring2, burst, sizeof(ring2));
	ring2[8] = 0x2000; // same count, the game's other buffer
	PSM_CHECK(SteadyRecord(empty, nullptr) == StaleRecord::Nothing);
	PSM_CHECK(SteadyRecord(empty, empty) == StaleRecord::Nothing);
	PSM_CHECK(SteadyRecord(burst, burst) == StaleRecord::Draw);
	// Negative controls: each of these was drawn from the old result before (black particles).
	PSM_CHECK(SteadyRecord(burst, nullptr) == StaleRecord::Cpu);
	PSM_CHECK(SteadyRecord(burst, empty) == StaleRecord::Cpu);
	PSM_CHECK(SteadyRecord(empty, burst) == StaleRecord::Cpu);
	PSM_CHECK(SteadyRecord(moved, burst) == StaleRecord::Cpu);
	PSM_CHECK(SteadyRecord(ring2, burst) == StaleRecord::Cpu);
}

// A goo blob breaks: the record of frame f is rec[f]; the draw of frame f sees the conversion of frame f - 2 (the GPU two behind).
// The old way draws rec[f - 2] whenever it is not empty; the new one only when rec[f - 2] == rec[f - 3], else reads rec[f].
PSM_TEST(a_burst_of_particles_is_never_drawn_from_another_frames_record) {
	std::vector<std::array<uint32_t, 10>> rec(40);
	for (uint32_t f = 10; f < 30; f++) { // 20 frames of liquid, counts falling, the game's two index buffers in turn
		rec[f] = {3, 1, 1, 0, (30 - f) * 24, 0, 0, 0, (f & 1) != 0 ? 0x2000u : 0x1000u, 5};
	}
	for (uint32_t f = 30; f < 36; f++) { // a steady emitter: the same record six frames
		rec[f] = {1, 1, 1, 0, 48, 0, 0, 0, 0x3000, 5};
	}
	int old_wrong = 0, new_wrong = 0, cpu = 0, drawn = 0;
	for (uint32_t f = 3; f < rec.size(); f++) {
		const auto& now = rec[f];
		const auto& stale = rec[f - 2];
		const bool  stale_empty = stale[0] == 0 || stale[1] == 0 || stale[4] == 0;
		const bool  now_empty   = now[0] == 0 || now[1] == 0 || now[4] == 0;
		if (!stale_empty && stale != now) old_wrong++;
		if (stale_empty && !now_empty) old_wrong++;
		switch (SteadyRecord(stale.data(), rec[f - 3].data())) {
			case StaleRecord::Cpu: cpu++; break; // = rec[f]: right
			case StaleRecord::Draw: drawn++; new_wrong += stale != now ? 1 : 0; break;
			case StaleRecord::Nothing: new_wrong += now_empty ? 0 : 1; break;
		}
	}
	PSM_CHECK(old_wrong >= 20); // negative control: every liquid frame was drawn from another frame's record
	// The new way misses 4 frames, none with a changing record: the burst's first two (nothing drawn yet: the same lag as before)
	// and the two after the steady emitter stopped (its own unchanged record, two frames longer). Never a moving one.
	PSM_CHECK(new_wrong == 4);
	PSM_CHECK(cpu >= 18 && drawn >= 2);
}

PSM_TEST(pending_builds_never_wrap) {
	PSM_CHECK(PendingOf(1962, 2019, 0) == 0); // the playtest's totals line: 2^64 - 57 before
	PSM_CHECK(PendingOf(100, 60, 10) == 30);
	PSM_CHECK(PendingOf(0, 0, 0) == 0);
	PSM_CHECK(uint64_t {1962} - 2019 - 0 > uint64_t {1} << 63); // negative control: the old formula
}

// meshnow K3 (mode 4): per-site prove-then-trust.
static constexpr uint64_t kMs = 1'000'000, kIdle = 2000 * kMs;
PSM_TEST(a_new_site_is_proved_before_it_is_trusted) {
	MeshSite site;
	uint64_t now = 1 * kMs;
	int      cpu = 0;
	for (int f = 0; f < 10; f++, now += 16 * kMs) {
		uint32_t gen = 0;
		const auto path = site.Draw(7, 0, now, kIdle, 3, &gen);
		if (path == MeshPath::Prove) {
			cpu++;
			site.Result(gen, true, 3);
		} else {
			PSM_CHECK(path == MeshPath::Gpu);
		}
	}
	PSM_EQ(cpu, 3); // exactly three CPU-drawn frames
	PSM_CHECK(site.state == MeshSite::State::Trusted);
	MeshSite at_once; // control: PROVE=0 trusts at once
	PSM_CHECK(at_once.Draw(7, 0, now, kIdle, 0) == MeshPath::Gpu);
}

PSM_TEST(a_site_that_differs_is_refused_for_the_level) {
	for (int control = 0; control < 2; control++) {
		MeshSite site;
		uint64_t now = 1 * kMs;
		int      gpu = 0;
		for (int f = 0; f < 20; f++, now += 16 * kMs) {
			uint32_t gen  = 0;
			const auto path = site.Draw(7, 0, now, kIdle, 3, &gen);
			if (path == MeshPath::Prove) {
				site.Result(gen, control == 1 || f != 1, 3); // one differing word in the second proving frame
			}
			gpu += path == MeshPath::Gpu ? 1 : 0;
		}
		if (control == 0) {
			PSM_CHECK(site.state == MeshSite::State::Refused);
			PSM_EQ(gpu, 0);
			PSM_CHECK(site.Draw(9, 0, now, kIdle, 3) == MeshPath::Cpu); // new inputs do not lift it within the level
			PSM_CHECK(site.Draw(9, 0, now + kIdle, kIdle, 3) == MeshPath::Prove); // the idle restart (next level) does
		} else {
			PSM_CHECK(site.state == MeshSite::State::Trusted); // control: equal words
			PSM_EQ(gpu, 17);
		}
	}
}

PSM_TEST(changed_inputs_or_writers_prove_again) {
	MeshSite site;
	uint32_t gen = 0;
	for (int f = 0; f < 3; f++) {
		(void)site.Draw(7, 1, uint64_t(f + 1) * kMs, kIdle, 3, &gen);
		site.Result(gen, true, 3);
	}
	PSM_CHECK(site.Draw(7, 1, 5 * kMs, kIdle, 3) == MeshPath::Gpu);
	PSM_CHECK(site.Draw(8, 1, 6 * kMs, kIdle, 3, &gen) == MeshPath::Prove); // inputs
	const auto old = gen;
	for (int f = 0; f < 3; f++) {
		(void)site.Draw(8, 1, uint64_t(f + 7) * kMs, kIdle, 3, &gen);
		site.Result(gen, true, 3);
	}
	PSM_CHECK(site.Draw(8, 1, 11 * kMs, kIdle, 3) == MeshPath::Gpu);
	PSM_CHECK(site.Draw(8, 2, 12 * kMs, kIdle, 3, &gen) == MeshPath::Prove); // writers
	PSM_CHECK(!site.Result(old, false, 3) && site.state == MeshSite::State::Proving); // a stale compare is not counted
}

PSM_TEST(two_seconds_idle_prove_again) {
	MeshSite site;
	uint32_t gen = 0;
	for (int f = 0; f < 3; f++) {
		(void)site.Draw(7, 0, uint64_t(f + 1) * kMs, kIdle, 3, &gen);
		site.Result(gen, true, 3);
	}
	PSM_CHECK(site.Draw(7, 0, 1000 * kMs, kIdle, 3) == MeshPath::Gpu); // 1 s gap: still trusted
	PSM_CHECK(site.Draw(7, 0, 3000 * kMs, kIdle, 3) == MeshPath::Prove); // 2 s: proved again
}

PSM_TEST(watch_mode_compares_every_draw) {
	PSM_EQ(MeshProveDraws(nullptr), 3u);
	PSM_EQ(MeshProveDraws("all"), MeshProveAll);
	PSM_EQ(MeshProveDraws("0"), 0u);
	PSM_EQ(MeshProveDraws("60"), 60u);
	PSM_EQ(MeshProveDraws("61"), 3u);
	PSM_EQ(MeshProveDraws("x"), 3u);
	MeshSite site;
	uint32_t gen = 0;
	for (int f = 0; f < 500; f++) {
		PSM_CHECK(site.Draw(7, 0, uint64_t(f + 1) * 16 * kMs, kIdle, MeshProveAll, &gen) == MeshPath::Prove);
		site.Result(gen, true, MeshProveAll);
	}
}

// Mode 4 draws what mode 0 would: the record of this frame, converted behind its writer. The burst model of the STEADY
// test, here per frame: mode 4 reads rec[f] (the GPU conversion in the same frame), mode 3 the record of two frames ago.
PSM_TEST(no_frame_is_drawn_from_another_frames_record) {
	std::vector<std::array<uint32_t, 10>> rec(40);
	for (uint32_t f = 10; f < 30; f++) {
		rec[f] = {3, 1, 1, 0, (30 - f) * 24, 0, 0, 0, (f & 1) != 0 ? 0x2000u : 0x1000u, 5};
	}
	for (uint32_t f = 30; f < 36; f++) {
		rec[f] = {1, 1, 1, 0, 48, 0, 0, 0, 0x3000, 5};
	}
	MeshSite site;
	int      wrong4 = 0, wrong3 = 0, cpu3 = 0;
	for (uint32_t f = 3; f < rec.size(); f++) {
		uint32_t   gen  = 0;
		const auto path = site.Draw(7, 0, uint64_t(f + 1) * 16 * kMs, kIdle, 3, &gen);
		const auto& drawn4 = rec[f]; // Prove: the CPU read of this frame; Gpu: the conversion of this frame's record
		if (path == MeshPath::Prove) site.Result(gen, true, 3);
		wrong4 += drawn4 != rec[f] ? 1 : 0;
		// control: mode 3 without STEADY draws rec[f - 2]; with STEADY it reads on the CPU where the record moved
		const auto& stale = rec[f - 2];
		const bool  stale_empty = stale[0] == 0 || stale[1] == 0 || stale[4] == 0;
		const bool  now_empty   = rec[f][0] == 0 || rec[f][1] == 0 || rec[f][4] == 0;
		wrong3 += (!stale_empty && stale != rec[f]) || (stale_empty && !now_empty) ? 1 : 0;
		cpu3 += SteadyRecord(stale.data(), rec[f - 3].data()) == StaleRecord::Cpu ? 1 : 0;
	}
	PSM_EQ(wrong4, 0);
	PSM_CHECK(wrong3 >= 20 && cpu3 >= 4); // negative control (the mode-3 numbers of the STEADY test)
}

// Mode 4 does not hold the record behind an unknown kernel's counts (FRAME_DONE and the bounded records do that job).
PSM_TEST(nothing_is_held_behind_an_unknown_kernels_counts) {
	MeshSite site;
	int      held4 = 0, held3 = 0;
	for (uint64_t f = 0; f < 200; f++) {
		const uint64_t counts = f >= 50 && f < 60 ? f + 1 : (f >= 60 ? 60 : 0); // g_native_counts_frame set in 50..59
		uint32_t       gen    = 0;
		const auto     path   = site.Draw(7, 0, (f + 1) * 16 * kMs, kIdle, 3, &gen);
		if (path == MeshPath::Prove) site.Result(gen, true, 3);
		held4 += f >= 50 && path != MeshPath::Gpu ? 1 : 0;
		held3 += f >= 50 && Records::HoldAt(f, counts, 0, 60).waits ? 1 : 0;
	}
	PSM_EQ(held4, 0);
	PSM_CHECK(held3 >= 60); // control: mode 3's HoldAt holds 60 frames
}

PSM_TEST(mode4_eligibility) {
	PSM_CHECK(MeshEligible(1, 0, 0, false, true, 900) == MeshRefusal::None);
	PSM_CHECK(MeshEligible(2, 0, 0, false, true, 900) == MeshRefusal::Count);
	PSM_CHECK(MeshEligible(1, 0x1000, 0, false, true, 900) == MeshRefusal::Count);
	PSM_CHECK(MeshEligible(1, 0, 4, false, true, 900) == MeshRefusal::Split);
	PSM_CHECK(MeshEligible(1, 0, 0, true, true, 900) == MeshRefusal::Restart);
	PSM_CHECK(MeshEligible(1, 0, 0, false, true, 0) == MeshRefusal::NoSize);
	PSM_CHECK(MeshEligible(1, 0, 0, false, false, 0) == MeshRefusal::None);
}

// NPS5_PSM_RECT_INDIRECT: an indirect rectangle-list record as the rect vertex variant draws it.
PSM_TEST(rect_indirect_record_six_vertices_a_rectangle) {
	const auto r = RectIndirectRecord(6, 2, 9, 4);
	PSM_CHECK(r.vertices == 12 && r.instances == 2 && r.first == 18 && r.first_instance == 4);
	PSM_CHECK(RectIndirectRecord(3, 1, 0, 0).vertices == 6);
	PSM_CHECK(RectIndirectRecord(5, 1, 0, 0).vertices == 6); // a partial rectangle draws nothing more
	PSM_CHECK(RectIndirectRecord(0, 1, 0, 0).vertices == 0);
}

// Negative controls: absurd records (garbage the GPU has not written yet) draw nothing.
PSM_TEST(rect_indirect_record_absurd_draws_nothing) {
	PSM_CHECK(RectIndirectRecord(0xffffffffu, 1, 0, 0).vertices == 0);
	PSM_CHECK(RectIndirectRecord(0xffffffffu, 1, 0, 0).instances == 0);
	PSM_CHECK(RectIndirectRecord(6, 70000, 0, 0).vertices == 0);
	PSM_CHECK(RectIndirectRecord(3u * 4194304u, 1, 0, 0).vertices == 6u * 4194304u);
	PSM_CHECK(RectIndirectRecord(3u * 4194305u, 1, 0, 0).vertices == 0);
}

// rcreview 12-15: only what the rect vertex variant draws is native; the rest stays on the CPU read (no plain triangles, no drop).
PSM_TEST(rect_indirect_native_only_for_the_rect_variant) {
	PSM_CHECK(RectIndirectNative(true, false, false, 0, 1, 0));    // one record: its stride is not used
	PSM_CHECK(RectIndirectNative(true, false, false, 0, 8, 16));
	PSM_CHECK(RectIndirectNative(true, false, false, 0, 1, 18));
	PSM_CHECK(!RectIndirectNative(false, false, false, 0, 1, 16)); // word off
	PSM_CHECK(!RectIndirectNative(true, true, false, 0, 1, 20));   // indexed
	PSM_CHECK(!RectIndirectNative(true, false, true, 0, 1, 16));   // a mesh draw
	PSM_CHECK(!RectIndirectNative(true, false, false, 1, 1, 16));  // vertex buffers: no rect variant
	PSM_CHECK(!RectIndirectNative(true, false, false, 0, 4, 18));  // records the converter cannot step
}

// NPS5_PSM_REFUSE_LOG: a few lines per (reason, primitive type), bounded kinds and lines; reasons compared by pointer.
PSM_TEST(refusal_log_bounds) {
	static const char* const mesh = "mesh indirect";
	static const char* const rect = "rect list";
	RefusalLog log(2, 2, 5);
	PSM_CHECK(log.Take(mesh, 17));
	PSM_CHECK(log.Take(mesh, 17));
	PSM_CHECK(!log.Take(mesh, 17)); // per kind (2)
	PSM_CHECK(log.Take(rect, 17));  // another reason, same primitive: another kind
	PSM_CHECK(!log.Take(mesh, 4));  // a third kind: over the kinds bound (2)
	PSM_CHECK(log.Take(rect, 17));  // 4 lines
	PSM_CHECK(!log.Take(rect, 17));
	RefusalLog total(10, 10, 2);
	PSM_CHECK(total.Take(mesh, 1) && total.Take(mesh, 2));
	PSM_CHECK(!total.Take(rect, 3)); // total bound (2)
}

PSM_TEST(noop_ps_stores_word) {
	PSM_CHECK(NoopPsStoresOn("1"));
	PSM_CHECK(!NoopPsStoresOn(nullptr));
	PSM_CHECK(!NoopPsStoresOn(""));
	PSM_CHECK(!NoopPsStoresOn("0"));
	PSM_CHECK(!NoopPsStoresOn("2"));
	PSM_CHECK(!NoopPsStoresOn("10"));
	// The DB flags alone still decide when the word is off.
	PSM_CHECK(PixelProgramTried(true, false, true, false, 0x11d2f70e00ull));
	PSM_CHECK(!PixelProgramTried(false, false, true, false, 0x11d2f70e00ull));
	// Word on: a target-less draw with a pixel shader is tried...
	PSM_CHECK(PixelProgramTried(false, true, true, false, 0x11d2f70e00ull));
	// ...but not one with targets (its flags decide), one whose target the renderer cannot take, or one without a pixel shader.
	PSM_CHECK(!PixelProgramTried(false, true, false, false, 0x11d2f70e00ull));
	PSM_CHECK(!PixelProgramTried(false, true, true, true, 0x11d2f70e00ull));
	PSM_CHECK(!PixelProgramTried(false, true, true, false, 0));
}

// wolvchars: mesh programs are linked to the pixel shader's parameters (unpacked fields, relocations) only with
// NPS5_PSM_MESH_FIELDS=1; vertex shaders always, rectangle lists and draws without a pixel shader never.
PSM_TEST(mesh_programs_link_pixel_parameters_only_with_the_word) {
	static_assert(LinksPixelParameters(true, false, false, false));
	PSM_CHECK(LinksPixelParameters(true, false, false, false));  // vertex shader
	PSM_CHECK(LinksPixelParameters(true, false, false, true));
	PSM_CHECK(!LinksPixelParameters(true, true, false, false));  // mesh: as before (negative control)
	PSM_CHECK(LinksPixelParameters(true, true, false, true));    // mesh with the word
	PSM_CHECK(!LinksPixelParameters(true, false, true, true));   // rectangle list
	PSM_CHECK(!LinksPixelParameters(true, true, true, true));
	PSM_CHECK(!LinksPixelParameters(false, false, false, true)); // no pixel shader
	PSM_CHECK(!LinksPixelParameters(false, true, false, true));
}

PSM_TEST(first_call_only_once) {
	std::atomic<bool> done {false};
	PSM_CHECK(FirstCall(done));
	PSM_CHECK(!FirstCall(done));
	PSM_CHECK(!FirstCall(done));
	std::atomic<bool> other {false};
	PSM_CHECK(FirstCall(other)); // per flag
}

PSM_TEST_MAIN()
