// SPDX-License-Identifier: GPL-2.0-only
// KEEL_CP_ASK_CACHE invalidation contract (race-free validity, link/reset/submission/queue/indirect/standalone-write invalidation), synthetic, no GPU.
// psm-src: src/keel/cp/back.cpp
// psm-src: src/keel/cp/stats.cpp
// psm-src: src/keel/cp/waits.cpp
// psm-src: src/keel/cp/labels.cpp
#include "keel/cp/back.h"
#include "psm_test.h"

#include <cstring>
#include <thread>

namespace {
using namespace Keel::Cp;
using namespace Keel::Cp::back;
using Keel::FlushAnswer;

// Keep activity, pass and ticks constant. Only a fresh renderer ask can see the new answer.
struct Fixture {
	static inline Fixture* current;
	std::atomic<uint64_t> tick {5}, gpu {3};
	bool pass = false, settle = false;
	uint64_t serial = 7;
	unsigned asks = 0, drains = 0, draws = 0, writes = 0, barriers = 0;
	FlushAnswer answer = FlushAnswer::Hold;
	Keel::StreamLink link {&tick, &gpu, &pass, &serial};
	Keel::Renderer r {};
	Ports p {};
	Back back;

	explicit Fixture(bool enabled = true)
	    : back(&r, &p, Options {.flush_ask = true, .carry_ask = true, .slice_drain = true, .ask_cache = enabled}) {
		current = this;
		r.activity = [] { return uint64_t {42}; };
		r.lazy_lead = [] { return int64_t {1}; };
		r.current_tick = [] { return current->tick.load(); };
		r.backlog = [] { return uint64_t {1}; };
		r.flush = [](Keel::FlushCause, bool) { return uint64_t {0}; };
		r.drain_draws = [] { ++current->drains; };
		r.slice_end = [](bool) { ++current->asks; return current->answer; };
		r.on_cpu_read = [](uint64_t, uint64_t) { return current->settle; };
		r.defer_priority = [](void (*fn)(void*), void* arg, Keel::DeferKind) { fn(arg); };
		r.barrier = [](Keel::BarrierKind) { ++current->barriers; };
		r.draw_auto = [](uint64_t, const Keel::Regs&, const Keel::DrawAuto&) { ++current->draws; };
		r.draw_index = [](uint64_t, const Keel::Regs&, const Keel::DrawIndex&) { ++current->draws; };
		p.copy_out = [](uint64_t, void* dst, uint64_t n) { std::memset(dst, 1, n); return true; };
		p.write = [](uint64_t, const void*, uint64_t) { ++current->writes; return true; };
		back.SetLink(&link);
		back.BeginSubmission();
	}

	void Prime() {
		PSM_EQ(back.SliceEnd(), FlushAnswer::Hold);
		PSM_EQ(asks, 1u);
		answer = FlushAnswer::Commit;
	}
	void ExpectMiss() {
		PSM_EQ(back.SliceEnd(), FlushAnswer::Commit);
		PSM_EQ(asks, 2u);
		PSM_EQ(drains, 2u);
	}
	void ReadCheck(uint32_t queue, Env env = {}) {
		OpHeader h {.kind = OpKind::ReadCheck, .queue = queue};
		back.Execute(OpView {&h}, env);
	}
};

PSM_TEST(replace_link_with_equal_counters) {
	Fixture f;
	f.Prime();
	auto replacement = f.link;
	f.back.SetLink(&replacement);
	f.ExpectMiss();
}

PSM_TEST(reconnect_same_link) {
	Fixture f;
	f.Prime();
	f.back.SetLink(&f.link);
	f.ExpectMiss();
}

PSM_TEST(renderer_reset_matching_counters) {
	Fixture f;
	f.Prime();
	f.back.OnRendererReset();
	f.ExpectMiss();
}

PSM_TEST(renderer_pass_restarted) {
	Fixture f;
	f.pass = true;
	f.Prime();
	++f.serial;
	f.ExpectMiss();
}

PSM_TEST(new_submission_before_first_op) {
	Fixture f;
	f.pass = true;
	f.Prime();
	f.back.EndSubmission();
	f.back.BeginSubmission();
	f.back.FlushCarry();
	PSM_EQ(f.asks, 2u);
	PSM_EQ(f.drains, 2u);
	PSM_CHECK(!f.back.CarryPending());
}

PSM_TEST(switch_between_compute_queues) {
	Fixture f;
	f.ReadCheck(1, {.async_queue = true});
	f.Prime();
	f.ReadCheck(2, {.async_queue = true});
	f.ExpectMiss();
}

PSM_TEST(queue_readiness_changed) {
	Fixture f;
	f.Prime();
	f.ReadCheck(0, {.other_queue_runnable = true});
	f.ExpectMiss();
}

PSM_TEST(standalone_cp_write) {
	Fixture f;
	f.Prime();
	uint32_t value = 5;
	PSM_CHECK(f.back.CpWrite(0x10000, &value, sizeof(value)));
	PSM_EQ(f.writes, 1u);
	f.ExpectMiss();
}

PSM_TEST(standalone_defer_guest_write) {
	Fixture f;
	f.Prime();
	f.back.DeferGuestWrite(0x10000, 5, 4);
	PSM_EQ(f.writes, 1u);
	f.ExpectMiss();
}

PSM_TEST(standalone_eop_barrier_only) {
	Fixture f;
	f.Prime();
	f.back.EndOfPipeEffects(Keel::Front::EopVariant::Write32, 0, 0, 0);
	PSM_EQ(f.barriers, 1u);
	f.ExpectMiss();
}

PSM_TEST(settled_front_read) {
	Fixture f;
	f.Prime();
	f.settle = true;
	std::thread([&] { f.back.ReadGuestForCp<uint32_t>(0x10000); }).join();
	f.ExpectMiss();
}

PSM_TEST(settle_during_lookup) {
	Fixture f;
	f.Prime();
	f.settle = true;
	f.r.lazy_lead = [] {
		std::thread([] { Fixture::current->back.ReadGuestForCp<uint32_t>(0x10000); }).join();
		return int64_t {1};
	};
	f.ExpectMiss();
}

PSM_TEST(settle_during_ask_survives_hold_publication) {
	Fixture f;
	f.settle = true;
	f.r.slice_end = [](bool) {
		if (++Fixture::current->asks == 1)
			std::thread([] { Fixture::current->back.ReadGuestForCp<uint32_t>(0x10000); }).join();
		return Fixture::current->answer;
	};
	f.Prime();
	f.ExpectMiss();
}

PSM_TEST(concurrent_settles_and_asks) {
	Fixture f;
	f.settle = true;
	std::thread front([&] {
		for (int i = 0; i < 2000; ++i) f.back.ReadGuestForCp<uint32_t>(0x10000);
	});
	for (int i = 0; i < 2000; ++i) (void)f.back.SliceEnd();
	front.join();
	PSM_EQ(f.asks, f.drains);
}

PSM_TEST(cpu_expanded_indirect_run_and_indexed_multi) {
	for (bool multi : {false, true}) {
		Fixture f;
		PSM_EQ(f.back.SliceEnd(), FlushAnswer::Hold);
		// Held-flush check at draw 16 asks and caches Hold. Draw 17 must invalidate it.
		OpHeader h {.kind = multi ? OpKind::DrawIndirectMulti : OpKind::DrawIndirect};
		DrawIndirectOp op {};
		op.args_base = 0x10000;
		op.max_count_or_count = 17;
		op.stride = 20;
		if (multi) op.flags = IndirectFlagIndexed;
		Keel::Regs regs {};
		f.back.Execute(OpView {&h, reinterpret_cast<const uint8_t*>(&op)}, {.regs = &regs});
		PSM_EQ(f.draws, 17u);
		PSM_EQ(f.asks, 2u);
		f.answer = FlushAnswer::Commit;
		PSM_EQ(f.back.SliceEnd(), FlushAnswer::Commit);
		PSM_EQ(f.asks, 3u);
		PSM_EQ(f.drains, 3u);
	}
}

PSM_TEST(negative_control_same_queue_unsettled_read_then_progress) {
	Fixture f;
	f.ReadCheck(2, {.async_queue = true});
	f.Prime();
	f.ReadCheck(2, {.async_queue = true});
	f.back.ReadGuestForCp<uint32_t>(0x10000);
	PSM_EQ(f.back.SliceEnd(), FlushAnswer::Hold);
	PSM_EQ(f.asks, 1u);
	PSM_EQ(f.drains, 1u);
	f.ExpectMiss(); // never skip progress indefinitely
}

PSM_TEST(default_off_and_flip_now_guard) {
	PSM_CHECK(!Options {}.ask_cache);
	PSM_CHECK(!AskCacheFromGetter(nullptr));
	PSM_CHECK(!AskCacheFromGetter([](const char* key) {
		return std::strcmp(key, "KEEL_CP_ASK_CACHE") == 0 || std::strcmp(key, "NPS5_PSM_FLIP_NOW") == 0 ? "1" : "0";
	}));
	Fixture f(false);
	f.Prime();
	f.ExpectMiss();
}
} // namespace

PSM_TEST_MAIN()
