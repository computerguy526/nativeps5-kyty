// SPDX-License-Identifier: GPL-2.0-only
// keel/render.h: the table, the registry and a recording fake renderer driven the way the front end drives it. No GPU.
// psm-src: src/keel/front/render_registry.cpp
#include "keel/front_convert.h"
#include "keel/front_hold.h"
#include "keel/render.h"
#include "psm_test.h"

#include <string>
#include <vector>

namespace {
struct Log {
	std::vector<std::string> calls;
	uint64_t                 last_submit = 0;
	Keel::DrawIndex          index;
	Keel::DrawIndirect       indirect;
	Keel::Dispatch           dispatch;
	Keel::PresentInfo        present;
};
Log g_log;

Keel::Renderer MakeFake(bool indirect_ok = true) {
	Keel::Renderer r;
	r.shutdown   = [] { g_log.calls.push_back("shutdown"); };
	r.draw_auto  = [](uint64_t id, const Keel::Regs&, const Keel::DrawAuto&) { g_log.calls.push_back("draw_auto"); g_log.last_submit = id; };
	r.draw_index = [](uint64_t id, const Keel::Regs&, const Keel::DrawIndex& d) { g_log.calls.push_back("draw_index"); g_log.last_submit = id; g_log.index = d; };
	r.draw_indirect = [](uint64_t, const Keel::Regs&, const Keel::DrawIndirect& d) { g_log.calls.push_back("draw_indirect"); g_log.indirect = d; return true; };
	r.dispatch   = [](uint64_t id, const Keel::Regs&, const Keel::Dispatch& d) { g_log.calls.push_back("dispatch"); g_log.last_submit = id; g_log.dispatch = d; };
	r.fill       = [](uint64_t, uint64_t, uint32_t, bool) { g_log.calls.push_back("fill"); };
	r.copy       = [](uint64_t, uint64_t, uint64_t, bool, bool) { g_log.calls.push_back("copy"); };
	r.write_data = [](uint64_t, const void*, uint64_t) { g_log.calls.push_back("write_data"); return true; };
	r.read_gds   = [](uint32_t*, uint32_t, uint32_t) { g_log.calls.push_back("read_gds"); };
	r.on_map     = [](uint64_t, uint64_t) { g_log.calls.push_back("on_map"); };
	r.on_unmap   = [](uint64_t, uint64_t) { g_log.calls.push_back("on_unmap"); };
	r.handle_fault = [](uint64_t, bool) { g_log.calls.push_back("handle_fault"); return true; };
	r.note_cpu_write = [](uint64_t, uint64_t) { g_log.calls.push_back("note_cpu_write"); return true; };
	r.is_mapped  = [](uint64_t, uint64_t) { return true; };
	r.on_cpu_read = [](uint64_t, uint64_t) { g_log.calls.push_back("on_cpu_read"); return true; };
	r.gpu_write_pending = [](uint64_t, uint64_t) { return false; };
	r.wait_idle  = [](Keel::WaitReason) { g_log.calls.push_back("wait_idle"); };
	r.present    = [](const Keel::PresentInfo& p) { g_log.calls.push_back("present"); g_log.present = p; };
	(void)indirect_ok;
	return r;
}
} // namespace

PSM_TEST(empty_table_has_no_core) {
	const Keel::Renderer empty;
	PSM_CHECK(!empty.HasCore());
	PSM_EQ(empty.abi, Keel::kRenderAbi);
	PSM_EQ(empty.size, sizeof(Keel::Renderer));
}

PSM_TEST(every_core_field_is_required) {
	// Clearing any single core field makes HasCore false: a renderer cannot forget one.
	const auto full = MakeFake();
	PSM_CHECK(full.HasCore());
#define KEEL_CLEAR(field)                                                                          \
	{                                                                                              \
		auto r = full;                                                                             \
		r.field = nullptr;                                                                         \
		PSM_CHECK(!r.HasCore());                                                                   \
	}
	KEEL_CLEAR(shutdown) KEEL_CLEAR(draw_auto) KEEL_CLEAR(draw_index) KEEL_CLEAR(draw_indirect) KEEL_CLEAR(dispatch)
	KEEL_CLEAR(fill) KEEL_CLEAR(copy) KEEL_CLEAR(write_data) KEEL_CLEAR(read_gds) KEEL_CLEAR(on_map) KEEL_CLEAR(on_unmap)
	KEEL_CLEAR(handle_fault) KEEL_CLEAR(note_cpu_write) KEEL_CLEAR(is_mapped) KEEL_CLEAR(on_cpu_read)
	KEEL_CLEAR(gpu_write_pending) KEEL_CLEAR(wait_idle) KEEL_CLEAR(present)
#undef KEEL_CLEAR
	auto r = full; // end_of_pipe is the target shape, not core yet
	PSM_CHECK(r.end_of_pipe == nullptr && r.HasCore());
}

PSM_TEST(registry_installs_and_clears) {
	PSM_CHECK(Keel::Current() == nullptr);
	const auto fake = MakeFake();
	Keel::SetRenderer(&fake);
	PSM_CHECK(Keel::Current() == &fake);
	Keel::SetRenderer(nullptr);
	PSM_CHECK(Keel::Current() == nullptr);
}

PSM_TEST(front_calls_reach_the_installed_renderer_in_order) {
	g_log = {};
	const auto fake = MakeFake();
	Keel::SetRenderer(&fake);
	const Keel::Regs regs; // a fake does not read the registers
	struct IdxArgs {
		uint32_t index_count = 36;
		const void* index_addr = reinterpret_cast<const void*>(0x4000);
		uint32_t instance_count = 2, index_type_and_size = 0x41, first_instance = 3;
		int32_t base_vertex = -5;
		int offset_source = 1;
		uint32_t render_target_slice_offset = 7;
		uint64_t gpu_instance_address = 0x99;
	} idx;
	Keel::Current()->draw_index(11, regs, Keel::Front::MakeDrawIndex(idx, 1));
	Keel::Current()->dispatch(12, regs, Keel::Front::MakeDispatchDirect(8, 4, 2, 0x20, true));
	Keel::Current()->fill(0x1000, 64, 0xdead, false);
	Keel::Current()->present(Keel::PresentInfo {0x2000, 1920, 1080, 1920, 5, true, false});
	Keel::Current()->wait_idle(Keel::WaitReason::Idle);
	PSM_CHECK((g_log.calls == std::vector<std::string> {"draw_index", "dispatch", "fill", "present", "wait_idle"}));
	PSM_EQ(g_log.last_submit, 12u);
	PSM_EQ(g_log.index.index_count, 36u);
	PSM_EQ(g_log.index.index_addr, 0x4000u);
	PSM_EQ(g_log.index.index_type, 1u);
	PSM_CHECK(g_log.index.offsets_from_args);
	PSM_CHECK(g_log.dispatch.async && g_log.dispatch.groups[0] == 8 && g_log.dispatch.groups[2] == 2);
	PSM_CHECK(g_log.present.swap_rb && !g_log.present.hdr && g_log.present.width == 1920);
	Keel::SetRenderer(nullptr);
}

PSM_TEST(indirect_refusal_is_reported_to_the_caller) {
	// The caller reads the record on the CPU and tries a direct draw when the renderer says false (psm: NPS5_PSM_NATIVE_INDIRECT=0).
	auto refuse = MakeFake();
	refuse.draw_indirect = [](uint64_t, const Keel::Regs&, const Keel::DrawIndirect&) { return false; };
	Keel::SetRenderer(&refuse);
	PSM_CHECK(!Keel::Current()->draw_indirect(1, Keel::Regs {}, Keel::DrawIndirect {}));
	Keel::SetRenderer(nullptr);
}

PSM_TEST(abi2_additions_default_to_assume_everything_changed_and_are_optional) {
	PSM_EQ(Keel::kRenderAbi, 7u);
	const Keel::Regs r;
	PSM_CHECK(r.dirty == ~uint64_t {0} && r.serial == 0);
	const Keel::Renderer empty;
	PSM_CHECK(empty.frame_end == nullptr && empty.sync_bindless == nullptr);
	PSM_CHECK(empty.wait_tick_for == nullptr && empty.draw_packet == nullptr && empty.query_result == nullptr && empty.queue_query_clear == nullptr && empty.snapshot_gds == nullptr && empty.release_gds == nullptr);
	auto fake = MakeFake();
	PSM_CHECK(fake.HasCore()); // frame_end / sync_bindless stay optional: HasCore does not ask for them
}

PSM_TEST(regs_validity) {
	Keel::Regs r;
	PSM_CHECK(!r.Valid());
	r.ctx = reinterpret_cast<Libs::Graphics::HW::Context*>(0x10);
	r.uc  = reinterpret_cast<Libs::Graphics::HW::UserConfig*>(0x20);
	PSM_CHECK(!r.Valid());
	r.sh  = reinterpret_cast<Libs::Graphics::HW::Shader*>(0x30);
	PSM_CHECK(r.Valid());
}

// ---- stream control ----
namespace {
struct StreamLog {
	std::vector<std::string> calls;
	uint64_t                 tick = 1, gpu_tick = 0, activity = 0;
	std::vector<Keel::DeferKind> kinds;
	int ran = 0;
};
StreamLog g_stream;

Keel::Renderer MakeStreamFake() {
	Keel::Renderer r = MakeFake();
	r.connect = [](const Keel::StreamLink& l) { g_stream.calls.push_back("connect"); if (l.tick) l.tick->store(g_stream.tick); };
	r.disconnect = [] { g_stream.calls.push_back("disconnect"); };
	r.current_tick = [] { return g_stream.tick; };
	r.known_gpu_tick = [] { return g_stream.gpu_tick; };
	r.activity = [] { return g_stream.activity; };
	r.lazy_lead = [] { return int64_t {2}; };
	r.wait_tick = [](uint64_t) { g_stream.calls.push_back("wait_tick"); };
	r.flush = [](Keel::FlushCause, bool) { g_stream.calls.push_back("flush"); return ++g_stream.tick; };
	r.slice_end = [](bool idle) { g_stream.calls.push_back(idle ? "slice_end(idle)" : "slice_end"); return Keel::FlushAnswer::Hold; };
	r.backlog = [] { return uint64_t {7}; };
	r.note_flush_held = [] {};
	r.set_progress_hook = [](void (*)(void*), void*) {};
	r.defer_priority = [](void (*fn)(void*), void* arg, Keel::DeferKind k) { g_stream.kinds.push_back(k); fn(arg); };
	r.defer = [](void (*fn)(void*), void* arg) { fn(arg); };
	r.pop_ready = [] {}; r.pop_pending = [] {}; r.drain_priority = [] {}; r.wait_priority = [](uint64_t) {};
	r.drain_draws = [] {}; r.drain_draws_for_label = [] {}; r.end_rendering = [] {};
	r.barrier = [](Keel::BarrierKind) {};
	r.label_fill = [](uint64_t, uint64_t, uint32_t) { return true; };
	r.take_query_clear = [](uint64_t, uint64_t) { return false; };
	r.is_gpu_written = [](uint64_t, uint64_t) { return false; };
	r.log_guest_write = [](const char*, uint64_t, uint64_t) {};
	r.presents = [] { return uint64_t {3}; };
	return r;
}
} // namespace

PSM_TEST(stream_group_is_required_as_a_whole) {
	const auto full = MakeStreamFake();
	PSM_CHECK(full.HasCore() && full.HasStream());
	PSM_CHECK(!MakeFake().HasStream());
	auto r = full;
	r.slice_end = nullptr;
	PSM_CHECK(!r.HasStream());
}

PSM_TEST(deferred_callbacks_run_exactly_once_with_their_argument) {
	g_stream = {};
	const auto fake = MakeStreamFake();
	int hits = 0;
	struct Box { int* hits; };
	Box box {&hits};
	fake.defer_priority([](void* a) { ++*static_cast<Box*>(a)->hits; }, &box, Keel::DeferKind::EopInterrupt);
	fake.defer([](void* a) { ++*static_cast<Box*>(a)->hits; }, &box);
	PSM_EQ(hits, 2);
	PSM_CHECK(g_stream.kinds.size() == 1 && g_stream.kinds[0] == Keel::DeferKind::EopInterrupt);
}

PSM_TEST(stream_link_hands_over_the_front_ends_atomics) {
	g_stream = {};
	g_stream.tick = 41;
	const auto fake = MakeStreamFake();
	std::atomic<uint64_t> tick {0}, gpu {0};
	Keel::StreamLink link;
	link.tick = &tick;
	link.gpu_tick = &gpu;
	fake.connect(link);
	PSM_EQ(tick.load(), 41u);
	fake.disconnect();
	PSM_CHECK((g_stream.calls == std::vector<std::string> {"connect", "disconnect"}));
}

// Differential: HoldTracker against the inline bookkeeping CommandScheduler::Flush had (m_flush_held / g_held_activity),
// over random answer and activity sequences (20000 steps, seed printed).
PSM_TEST(hold_tracker_differential) {
	struct Old { // psm_seam_sync.mm before the table
		bool held = false; uint64_t held_activity = 0;
		void Step(uint64_t activity, Keel::FlushAnswer answer, bool& idle_out) {
			idle_out = held && activity == held_activity;
			switch (answer) {
				case Keel::FlushAnswer::Hold: held = true; held_activity = activity; break;
				case Keel::FlushAnswer::Wait: break;
				case Keel::FlushAnswer::Commit: held = false; break;
			}
		}
	};
	uint64_t x = 0x4b45454c;
	auto next = [&x] { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; };
	std::printf("seed 0x4b45454c\n");
	Old old;
	Keel::Front::HoldTracker now;
	uint64_t activity = 0;
	for (int i = 0; i < 20000; i++) {
		if (next() % 3 != 0) activity += next() % 3; // often unchanged: the idle case
		const auto answer = static_cast<Keel::FlushAnswer>(next() % 3);
		bool old_idle = false;
		const bool new_idle = now.Idle(activity);
		old.Step(activity, answer, old_idle);
		now.OnAnswer(answer, activity);
		PSM_CHECK(new_idle == old_idle);
		PSM_CHECK(now.held == old.held && now.held_activity == old.held_activity);
		if (next() % 17 == 0) { now.Release(); old.held = false; }
	}
}

PSM_TEST_MAIN()
