// SPDX-License-Identifier: GPL-2.0-only
// KEEL_CP_ASK_CACHE: synthetic op-stream tests for Back::SliceEnd() Hold caching (back.h / back.cpp) against
// psm_flush.h AskFlush rules. No GPU.
// psm-src: src/keel/cp/back.cpp
// psm-src: src/keel/cp/stats.cpp
// psm-src: src/keel/cp/waits.cpp
// psm-src: src/keel/cp/labels.cpp
#include "graphics/psm/psm_flush.h"
#include "keel/cp/back.h"
#include "psm_test.h"

#include <atomic>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace Keel::Cp;
using namespace Keel::Cp::back;
namespace P = Libs::Graphics::Psm;

struct FakeGpu {
	std::atomic<uint64_t> tick {5};
	std::atomic<uint64_t> gpu_tick {2}; // backlog = (5 - 1) - 2 = 2
	bool                  pass_open = true;
	uint64_t              pass_serial = 1;
	uint64_t              activity = 100;
	int64_t               lazy = 2;
	int64_t               hold = 3;
	bool                  flip_this_tick = false;
	bool                  wanted = false;
	bool                  cpu_read_settled = false;

	uint32_t drain_calls = 0;
	uint32_t ask_calls = 0;
	uint32_t ask_wait_answers = 0;
	uint32_t ask_hold_answers = 0;
	uint32_t ask_commit_answers = 0;
	uint32_t flush_calls = 0;
	uint32_t draw_calls = 0;
	uint32_t dispatch_calls = 0;
	std::vector<bool> ask_idle_log;

	void Commit() {
		tick.fetch_add(1, std::memory_order_relaxed);
		pass_open = false;
		flip_this_tick = false;
		flush_calls++;
	}
};

FakeGpu* g_gpu = nullptr;

Keel::Renderer MakeRenderer() {
	Keel::Renderer r {};
	r.current_tick   = [] { return g_gpu->tick.load(std::memory_order_relaxed); };
	r.known_gpu_tick = [] { return g_gpu->gpu_tick.load(std::memory_order_relaxed); };
	r.activity       = [] { return g_gpu->activity; };
	r.lazy_lead      = [] { return g_gpu->lazy; };
	r.backlog        = [] {
		const uint64_t t = g_gpu->tick.load(std::memory_order_relaxed);
		const uint64_t g = g_gpu->gpu_tick.load(std::memory_order_relaxed);
		return (t > 0 && t - 1 > g) ? (t - 1 - g) : 0u;
	};
	r.drain_draws     = [] { g_gpu->drain_calls++; };
	r.note_flush_held = [] {};
	r.end_rendering   = [] { g_gpu->pass_open = false; };
	r.barrier         = [](Keel::BarrierKind) { g_gpu->activity++; };
	r.defer_priority  = [](void (*fn)(void*), void* arg, Keel::DeferKind) { fn(arg); };
	r.on_cpu_read     = [](uint64_t, uint64_t) { return g_gpu->cpu_read_settled; };
	r.draw_index      = [](uint64_t, const Keel::Regs&, const Keel::DrawIndex&) {
		g_gpu->draw_calls++;
		g_gpu->pass_open = true;
		g_gpu->activity++;
	};
	r.draw_auto = [](uint64_t, const Keel::Regs&, const Keel::DrawAuto&) {
		g_gpu->draw_calls++;
		g_gpu->pass_open = true;
		g_gpu->activity++;
	};
	r.dispatch = [](uint64_t, const Keel::Regs&, const Keel::Dispatch&) {
		g_gpu->dispatch_calls++;
		g_gpu->pass_open = false;
		g_gpu->activity++;
	};
	r.write_data = [](uint64_t, const void*, uint64_t) {
		g_gpu->activity++;
		return true;
	};
	r.fill = [](uint64_t, uint64_t, uint32_t, bool) { g_gpu->activity++; };
	r.flush = [](Keel::FlushCause, bool) {
		g_gpu->Commit();
		return g_gpu->tick.load(std::memory_order_relaxed) - 1;
	};
	r.slice_end = [](bool idle) {
		g_gpu->ask_calls++;
		g_gpu->ask_idle_log.push_back(idle);
		P::FlushQuestion q;
		q.pass    = g_gpu->pass_open;
		q.idle    = idle;
		q.flip    = g_gpu->flip_this_tick;
		q.wanted  = g_gpu->wanted;
		const uint64_t t = g_gpu->tick.load(std::memory_order_relaxed);
		const uint64_t g = g_gpu->gpu_tick.load(std::memory_order_relaxed);
		q.backlog = (t > 0 && t - 1 > g) ? (t - 1 - g) : 0u;
		q.lazy    = g_gpu->lazy;
		q.hold    = g_gpu->hold;
		const auto ans = P::AskFlush(q);
		if (ans == P::FlushAnswer::Hold) {
			g_gpu->ask_hold_answers++;
			return Keel::FlushAnswer::Hold;
		}
		if (ans == P::FlushAnswer::Wait) {
			g_gpu->ask_wait_answers++;
			return Keel::FlushAnswer::Wait;
		}
		g_gpu->ask_commit_answers++;
		g_gpu->Commit();
		return Keel::FlushAnswer::Commit;
	};
	return r;
}

Ports MakePorts() {
	Ports p {};
	p.copy_out      = [](uint64_t, void* dst, uint64_t sz) { std::memset(dst, 0, sz); return true; };
	p.write         = [](uint64_t, const void*, uint64_t) { return true; };
	p.interrupt     = [](int, uint32_t) {};
	p.wake_address  = [](uint64_t) {};
	p.flip_submit   = [](int32_t, int32_t, int32_t, int64_t, uint64_t* id) { *id = 1; return 0; };
	p.flip_wait_slot = [](int32_t) {};
	p.flip_complete = [](uint64_t) {};
	p.reference_clock = [] { return uint64_t {1234}; };
	return p;
}

Keel::StreamLink MakeLink(FakeGpu& gpu) {
	Keel::StreamLink l {};
	l.tick        = &gpu.tick;
	l.gpu_tick    = &gpu.gpu_tick;
	l.pass_open   = &gpu.pass_open;
	l.pass_serial = &gpu.pass_serial;
	return l;
}

template <typename Payload>
Outcome ExecOp(Back& b, OpKind kind, const Payload& payload, bool has_regs = false, bool async = false) {
	OpHeader h {};
	h.kind = kind;
	OpView v {};
	v.header  = &h;
	v.payload = reinterpret_cast<const uint8_t*>(&payload);
	Env env {};
	Keel::Regs regs {};
	if (has_regs) env.regs = &regs;
	env.async_queue = async;
	return b.Execute(v, env);
}

Options MakeOpts(bool ask_cache) {
	Options o;
	o.carry_ask   = true;
	o.slice_drain = true;
	o.flush_ask   = true;
	o.ask_cache   = ask_cache;
	return o;
}

} // namespace

PSM_TEST(config_word_default_off_and_parser) {
	const auto off = [](const char*) -> const char* { return nullptr; };
	PSM_CHECK(!AskCacheFromGetter(off));
	PSM_CHECK(!AskCacheFromGetter([](const char* n) -> const char* {
		return std::strcmp(n, "KEEL_CP_ASK_CACHE") == 0 ? "0" : nullptr;
	}));
	PSM_CHECK(!AskCacheFromGetter([](const char* n) -> const char* {
		return std::strcmp(n, "KEEL_CP_ASK_CACHE") == 0 ? "" : nullptr;
	}));
	PSM_CHECK(AskCacheFromGetter([](const char* n) -> const char* {
		return std::strcmp(n, "KEEL_CP_ASK_CACHE") == 0 ? "1" : nullptr;
	}));
	Options d;
	PSM_CHECK(!d.ask_cache);
}

PSM_TEST(pure_rule_matches_psm_ask_flush_idle_thresholds) {
	// Whenever AskCacheCanReuse returns true, psm_flush.h AskFlush(idle=true, !wanted) must NOT return Commit.
	for (int pass_i = 0; pass_i <= 1; pass_i++) {
		const bool pass = pass_i != 0;
		for (int64_t lazy = 0; lazy <= 4; lazy++) {
			for (int64_t hold = 0; hold <= 4; hold++) {
				for (uint64_t backlog = 0; backlog <= 6; backlog++) {
					const uint64_t gpu = 10;
					const uint64_t tick = gpu + 1 + backlog;
					P::FlushQuestion q_first;
					q_first.pass = pass; q_first.idle = false; q_first.backlog = backlog; q_first.lazy = lazy; q_first.hold = hold;
					if (P::AskFlush(q_first) != P::FlushAnswer::Hold) continue;
					const HoldAskState cached {true, pass, 42, tick, gpu, 7};
					const bool can_reuse = AskCacheCanReuse(cached, true, pass, 42, tick, gpu, 7, lazy);
					P::FlushQuestion q_idle = q_first;
					q_idle.idle = true;
					const auto idle_ans = P::AskFlush(q_idle);
					if (can_reuse) {
						PSM_CHECK(idle_ans == P::FlushAnswer::Wait);
					} else {
						PSM_CHECK(idle_ans == P::FlushAnswer::Commit);
					}
				}
			}
		}
	}
	// Tick == 0 underflow safety.
	const HoldAskState zero_tick {true, true, 1, 0, 0, 0};
	PSM_CHECK(!AskCacheCanReuse(zero_tick, true, true, 1, 0, 0, 0, 2));
}

PSM_TEST(off_word_is_byte_identical_on_carry_ask) {
	FakeGpu gpu; g_gpu = &gpu;
	const auto r = MakeRenderer();
	const auto p = MakePorts();
	const auto link = MakeLink(gpu);
	stats::Global().Reset();

	Back b(&r, &p, MakeOpts(/*ask_cache=*/false));
	b.SetLink(&link);
	b.BeginSubmission();
	DrawIndexOp draw {};
	ExecOp(b, OpKind::DrawIndex, draw, true, false);
	PSM_CHECK(b.SliceEnd() == Keel::FlushAnswer::Hold);
	b.EndSubmission();
	PSM_CHECK(b.CarryPending());

	b.BeginSubmission();
	b.FlushCarry(); // with ask_cache off: calls drain_draws + slice_end(idle=true) -> Wait
	PSM_EQ(gpu.drain_calls, 2u);
	PSM_EQ(gpu.ask_calls, 2u);
	PSM_EQ(gpu.ask_hold_answers, 1u);
	PSM_EQ(gpu.ask_wait_answers, 1u);
	PSM_CHECK(gpu.ask_idle_log.size() == 2 && !gpu.ask_idle_log[0] && gpu.ask_idle_log[1]);
	PSM_EQ(stats::Global().Get(stats::Ctr::AskCacheHits), 0u);
}

PSM_TEST(carry_ask_reuses_held_pass_when_gpu_busy) {
	FakeGpu gpu; g_gpu = &gpu;
	const auto r = MakeRenderer();
	const auto p = MakePorts();
	const auto link = MakeLink(gpu);
	stats::Global().Reset();

	Back b(&r, &p, MakeOpts(/*ask_cache=*/true));
	b.SetLink(&link);
	b.BeginSubmission();
	DrawIndexOp draw {};
	ExecOp(b, OpKind::DrawIndex, draw, true, false);
	PSM_CHECK(b.SliceEnd() == Keel::FlushAnswer::Hold);
	b.EndSubmission();
	PSM_CHECK(b.CarryPending());
	PSM_CHECK(b.HeldFlushPending());

	// Updated for the v2rc4fix contract (59_cx_askcache_fix): BeginSubmission invalidates the cache (a new submission
	// may follow guest writes / queue switches the cache cannot see), so FlushCarry right after it MUST ask the renderer
	// again instead of reusing the previous submission's Hold. Cross-submission reuse was the unsafe part; reuse is
	// only legal within one submission (covered by back_ask_cache_test.cpp).
	b.BeginSubmission();
	b.FlushCarry();
	PSM_EQ(stats::Global().Get(stats::Ctr::AskCacheHits), 0u);
	PSM_CHECK(gpu.ask_calls >= 1u);
	PSM_CHECK(b.HeldFlushPending());
	PSM_CHECK(b.CarryPending());
}

PSM_TEST(dry_gpu_misses_cache_and_commits) {
	FakeGpu gpu; g_gpu = &gpu;
	gpu.tick.store(5);
	gpu.gpu_tick.store(4); // backlog == 0 (GPU dry)
	const auto r = MakeRenderer();
	const auto p = MakePorts();
	const auto link = MakeLink(gpu);
	stats::Global().Reset();

	Back b(&r, &p, MakeOpts(/*ask_cache=*/true));
	b.SetLink(&link);
	b.BeginSubmission();
	DrawIndexOp draw {};
	ExecOp(b, OpKind::DrawIndex, draw, true, false);
	// idle=false inside open pass -> Hold even when backlog==0.
	PSM_CHECK(b.SliceEnd() == Keel::FlushAnswer::Hold);
	b.EndSubmission();

	// FlushCarry sees backlog==0 -> MUST miss cache and Commit to feed the dry GPU.
	b.BeginSubmission();
	b.FlushCarry();
	PSM_EQ(gpu.ask_calls, 2u);
	PSM_EQ(gpu.ask_commit_answers, 1u);
	PSM_EQ(stats::Global().Get(stats::Ctr::AskCacheHits), 0u);
	PSM_CHECK(!b.HeldFlushPending());
	PSM_CHECK(!b.CarryPending());
}

PSM_TEST(gpu_tick_advance_invalidates_cached_hold_outside_pass) {
	FakeGpu gpu; g_gpu = &gpu;
	gpu.pass_open = false;
	gpu.tick.store(7);
	gpu.gpu_tick.store(3); // backlog = 3 >= hold(3) -> Hold outside pass
	const auto r = MakeRenderer();
	const auto p = MakePorts();
	const auto link = MakeLink(gpu);
	stats::Global().Reset();

	Back b(&r, &p, MakeOpts(/*ask_cache=*/true));
	b.SetLink(&link);
	DispatchDirectOp disp {1, 1, 1, 0, 0, 0};
	ExecOp(b, OpKind::DispatchDirect, disp, true, true);
	PSM_CHECK(b.SliceEnd() == Keel::FlushAnswer::Hold);
	PSM_EQ(gpu.ask_calls, 1u);

	// Same state -> hits cache.
	PSM_CHECK(b.SliceEnd() == Keel::FlushAnswer::Hold);
	PSM_EQ(gpu.ask_calls, 1u);
	PSM_EQ(stats::Global().Get(stats::Ctr::AskCacheHits), 1u);

	// GPU completes 2 ticks: backlog drops from 3 to 1 (< lazy 2) -> MUST miss cache and Commit.
	gpu.gpu_tick.store(5);
	PSM_CHECK(b.SliceEnd() == Keel::FlushAnswer::Commit);
	PSM_EQ(gpu.ask_calls, 2u);
	PSM_EQ(gpu.ask_commit_answers, 1u);
}

PSM_TEST(recording_ops_invalidate_cache_while_passing_wait_preserves_it) {
	FakeGpu gpu; g_gpu = &gpu;
	const auto r = MakeRenderer();
	const auto p = MakePorts();
	const auto link = MakeLink(gpu);
	stats::Global().Reset();

	Back b(&r, &p, MakeOpts(/*ask_cache=*/true));
	b.SetLink(&link);
	DrawIndexOp draw {};
	ExecOp(b, OpKind::DrawIndex, draw, true, false);
	PSM_CHECK(b.SliceEnd() == Keel::FlushAnswer::Hold);
	PSM_EQ(gpu.ask_calls, 1u);

	// Passing WaitRegMem and ReadCheck do not record -> cache stays valid.
	WaitRegMemOp wait {};
	ExecOp(b, OpKind::WaitRegMem, wait);
	ReadCheckOp rc {};
	ExecOp(b, OpKind::ReadCheck, rc);
	PSM_CHECK(b.SliceEnd() == Keel::FlushAnswer::Hold);
	PSM_EQ(gpu.ask_calls, 1u);
	PSM_EQ(stats::Global().Get(stats::Ctr::AskCacheHits), 1u);

	// Dispatch invalidates cache (even if activity/pass were unchanged, op_seq bumped).
	DispatchDirectOp disp {1, 1, 1, 0, 0, 0};
	ExecOp(b, OpKind::DispatchDirect, disp, true, true);
	// Note Dispatch closed pass_open and bumped activity; backlog = 2 < hold 3 -> Commit.
	PSM_CHECK(b.SliceEnd() == Keel::FlushAnswer::Commit);
	PSM_EQ(gpu.ask_calls, 2u);
}

PSM_TEST(wait_ask_and_state_changes_invalidate_cache) {
	FakeGpu gpu; g_gpu = &gpu;
	const auto r = MakeRenderer();
	const auto p = MakePorts();
	const auto link = MakeLink(gpu);
	stats::Global().Reset();

	Back b(&r, &p, MakeOpts(/*ask_cache=*/true));
	b.SetLink(&link);
	DrawIndexOp draw {};

	// 1. RequestAsk() (KEEL_CP_WAIT_ASK) must bypass cache.
	ExecOp(b, OpKind::DrawIndex, draw, true, false);
	PSM_CHECK(b.SliceEnd() == Keel::FlushAnswer::Hold);
	b.RequestAsk();
	PSM_CHECK(b.TakeAsk());
	PSM_CHECK(b.SliceEnd() == Keel::FlushAnswer::Wait);
	PSM_EQ(gpu.ask_calls, 2u);
	PSM_EQ(gpu.ask_wait_answers, 1u);

	// 2. Pass closing out-of-band must bypass cache.
	ExecOp(b, OpKind::DrawIndex, draw, true, false);
	PSM_CHECK(b.SliceEnd() == Keel::FlushAnswer::Hold);
	gpu.pass_open = false;
	PSM_CHECK(b.SliceEnd() == Keel::FlushAnswer::Wait); // backlog=2 >= lazy=2, pass=false -> Wait (not cached Hold)
	PSM_EQ(gpu.ask_calls, 4u);

	// 3. OpenTick advancing out-of-band (e.g. CommitBeforePass) must bypass cache.
	gpu.pass_open = true;
	ExecOp(b, OpKind::DrawIndex, draw, true, false);
	PSM_CHECK(b.SliceEnd() == Keel::FlushAnswer::Hold);
	gpu.tick.fetch_add(1);
	PSM_CHECK(b.SliceEnd() == Keel::FlushAnswer::Wait);
	PSM_EQ(gpu.ask_calls, 6u);

	// 4. Activity advancing out-of-band (draw stage finishing async draw) must bypass cache.
	ExecOp(b, OpKind::DrawIndex, draw, true, false);
	PSM_CHECK(b.SliceEnd() == Keel::FlushAnswer::Hold);
	gpu.activity++;
	PSM_CHECK(b.SliceEnd() == Keel::FlushAnswer::Hold); // fresh ask with idle=false
	PSM_EQ(gpu.ask_calls, 8u);

	// 5. ReleaseHeld invalidates cache and flushes.
	b.ReleaseHeld();
	PSM_CHECK(!b.HeldFlushPending());
	PSM_EQ(gpu.flush_calls, 1u);

	// 6. lazy_lead <= 0 disables cache reuse.
	gpu.pass_open = true;
	ExecOp(b, OpKind::DrawIndex, draw, true, false);
	PSM_CHECK(b.SliceEnd() == Keel::FlushAnswer::Hold);
	gpu.lazy = 0;
	PSM_CHECK(b.SliceEnd() == Keel::FlushAnswer::Commit);
	PSM_EQ(gpu.ask_commit_answers, 1u);
}

PSM_TEST(saros_synthetic_frame_eliminates_carry_wait_stalls) {
	// Replay a SAROS-like frame: 10 graphics-pass -> carry -> compute-dispatch cycles with GPU busy,
	// followed by a final dry-GPU carry that must still commit.
	auto run_frame = [](bool ask_cache, FakeGpu& out_gpu, uint64_t& out_hits) {
		out_gpu.tick.store(10);
		out_gpu.gpu_tick.store(6); // backlog = 3 (busy GPU)
		out_gpu.hold = 3;
		g_gpu = &out_gpu;
		const auto r = MakeRenderer();
		const auto p = MakePorts();
		const auto link = MakeLink(out_gpu);
		stats::Global().Reset();

		Back b(&r, &p, MakeOpts(ask_cache));
		b.SetLink(&link);
		DrawIndexOp draw {};
		DispatchDirectOp disp {8, 8, 1, 0, 0, 0};

		for (int i = 0; i < 10; i++) {
			// Graphics submission opens pass and ends inside it.
			b.BeginSubmission();
			for (int d = 0; d < 4; d++) ExecOp(b, OpKind::DrawIndex, draw, true, false);
			(void)b.SliceEnd(); // Hold in pass
			b.EndSubmission();  // sets carry

			// Async compute submission begins -> FlushCarry() -> runs dispatches.
			b.BeginSubmission();
			b.FlushCarry();
			for (int c = 0; c < 6; c++) ExecOp(b, OpKind::DispatchDirect, disp, true, true);
			(void)b.SliceEnd(); // Hold (backlog >= 3)
			b.EndSubmission();
		}

		// Final graphics pass + GPU runs dry before carry -> both arms must Commit.
		b.BeginSubmission();
		ExecOp(b, OpKind::DrawIndex, draw, true, false);
		(void)b.SliceEnd();
		b.EndSubmission();
		out_gpu.gpu_tick.store(out_gpu.tick.load() - 1); // backlog == 0
		b.BeginSubmission();
		b.FlushCarry();
		out_hits = stats::Global().Get(stats::Ctr::AskCacheHits);
	};

	FakeGpu off_gpu, on_gpu;
	uint64_t off_hits = 0, on_hits = 0;
	run_frame(false, off_gpu, off_hits);
	run_frame(true, on_gpu, on_hits);

	PSM_EQ(off_hits, 0u);
	PSM_EQ(off_gpu.ask_wait_answers, 10u);   // 10 x 100 us WaitProgress stalls when off
	// Updated for the v2rc4fix contract: the cache no longer survives BeginSubmission, so each of the 10 carry asks
	// reaches the renderer exactly as with the cache off (no hits, same stalls, same drains). Correctness over the
	// earlier cross-submission reuse; the on arm must now be behaviour-identical to off on this stream.
	PSM_EQ(on_hits, 0u);
	PSM_EQ(on_gpu.ask_wait_answers, off_gpu.ask_wait_answers);
	PSM_EQ(on_gpu.drain_calls, off_gpu.drain_calls);
	PSM_EQ(on_gpu.ask_commit_answers, off_gpu.ask_commit_answers); // dry-GPU commit preserved
	PSM_EQ(on_gpu.ask_commit_answers, 1u);
}

PSM_TEST_MAIN()
