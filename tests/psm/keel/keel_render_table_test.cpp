// SPDX-License-Identifier: GPL-2.0-only
// keel/render.h: the table, the registry and a recording fake renderer driven the way the front end drives it. No GPU.
// psm-src: src/keel/front/render_registry.cpp
#include "keel/front_convert.h"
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

PSM_TEST(regs_validity) {
	Keel::Regs r;
	PSM_CHECK(!r.Valid());
	r.ctx = reinterpret_cast<Libs::Graphics::HW::Context*>(0x10);
	r.uc  = reinterpret_cast<Libs::Graphics::HW::UserConfig*>(0x20);
	PSM_CHECK(!r.Valid());
	r.sh  = reinterpret_cast<Libs::Graphics::HW::Shader*>(0x30);
	PSM_CHECK(r.Valid());
}

PSM_TEST_MAIN()
