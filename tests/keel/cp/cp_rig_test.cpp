// SPDX-License-Identifier: GPL-2.0-only
// The replay parity rig (src/keel/cp/rig.*): digests of an op stream through Back + the real cores are equal under the three
// tick-completion schedules, and a changed stream is caught at the right frame. Synthetic data only.
#include <atomic>
#include <cstdarg>
#include <string>

#include "../check.h"
#include "fake_renderer.h"
#include "keel/cp/back.h"
#include "keel/cp/back_ports.h"
#include "keel/cp/rig.h"
#include "keel/trace/digest.h"
#include "keel/trace/traceRenderer.h"

using namespace Keel;
using namespace Keel::Cp;
using namespace Keel::Cp::back;

namespace {
struct OpBuf {
	OpHeader h {}; alignas(8) uint8_t payload[256] {}; std::vector<uint8_t> data;
	template <typename T> static OpBuf Make(OpKind k, const T& p, const void* d = nullptr, uint32_t n = 0) {
		OpBuf b; b.h.kind = k; b.h.data_size = n; std::memcpy(b.payload, &p, sizeof(T));
		if (d) b.data.assign(static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n);
		return b;
	}
	OpView View() const { OpView v; v.header = &h; v.payload = payload; v.data = data.empty() ? nullptr : data.data(); return v; }
};
Regs g_regs { reinterpret_cast<Libs::Graphics::HW::Context*>(1), reinterpret_cast<Libs::Graphics::HW::UserConfig*>(1), reinterpret_cast<Libs::Graphics::HW::Shader*>(1) };

// `tweak` perturbs one op of frame 2 (the negative test).
std::string Run(rig::Schedule s, bool tweak, rig::Config* cfg_out = nullptr) {
	Fake::State st; Fake::g = &st;
	rig::Config cfg; cfg.schedule = s; cfg.late = 3; cfg.keep_calls = true;
	const Renderer* r = rig::Install(cfg);
	const Cp::Ports* p = rig::WrapPorts(Fake::PortsTable());
	Options o; o.idle_flush_draws = 0; o.gfx_slice_draws = 0;
	Back b(r, p, o);
	EngineCore core(b, CoreOptions {});
	b.SetDeps(core.AsDeps());
	Env e; e.regs = &g_regs; e.event_id = 0x21;
	b.BeginSubmission();
	for (int f = 0; f < 4; f++) {
		for (int i = 0; i < 3; i++) {
			DrawIndexOp di; di.index_addr = 0x4000 + i; di.index_count = 3 * (i + 1) + (tweak && f == 2 && i == 1 ? 1 : 0); di.instance_count = 1;
			b.Execute(OpBuf::Make(OpKind::DrawIndex, di).View(), e);
		}
		EndOfPipeOp eop; eop.dst = 0x5000 + 16u * f; eop.value = 10 + f; eop.event_write_source = 2; eop.eop_event_type = 0x2f; eop.event_index = 6; eop.size = 4; eop.interrupt_selector = 2; eop.interrupt_context_id = 3;
		b.Execute(OpBuf::Make(OpKind::EndOfPipe, eop).View(), e);
		WaitRegMemOp w; w.addr = eop.dst; w.ref = eop.value; w.mask = 0xffffffff; w.func = 3; w.size = 4;
		b.Execute(OpBuf::Make(OpKind::WaitRegMem, w).View(), e);
		FlipOp fl; fl.variant = static_cast<uint32_t>(FlipVariant::Label); fl.dst = 0x6000 + 4u * f; fl.value = f + 1;
		b.Execute(OpBuf::Make(OpKind::Flip, fl).View(), e);
		PresentInfo pi; pi.address = 0x100000 + f; r->present(pi); // the flip packet's present closes the frame in the digest
		r->flush(FlushCause::SliceEnd, true);
	}
	rig::Finish();
	if (cfg_out) *cfg_out = cfg;
	std::string t = rig::DigestText() + rig::EffectsText();
	Trace::UnwrapRenderer();
	Fake::g = nullptr;
	return t;
}
} // namespace

int main() {
	const std::string a = Run(rig::Schedule::Immediate, false);
	CHECK(a.find("keel-effects v1") != std::string::npos);
	CHECK(a.rfind("keel-digest v1\n", 0) == 0);
	std::vector<uint64_t> frames;
	CHECK(Trace::Digest::FromText(a.substr(0, a.find("keel-effects")), &frames));
	CHECK(frames.size() >= 4);
	CHECK(Run(rig::Schedule::OneLate, false) == a);
	CHECK(Run(rig::Schedule::NLate, false) == a);
	CHECK(Run(rig::Schedule::Immediate, false) == a); // repeatable
	const std::string t = Run(rig::Schedule::Immediate, true);
	CHECK(t != a);
	std::vector<uint64_t> tf;
	CHECK(Trace::Digest::FromText(t.substr(0, t.find("keel-effects")), &tf));
	size_t first = 0;
	while (first < tf.size() && first < frames.size() && tf[first] == frames[first]) first++;
	CHECK_EQ(first, size_t {2}); // the perturbed op is in frame 2: frames 0 and 1 are identical
	// env parsing
	CHECK(rig::ParseSchedule("late1", nullptr) == rig::Schedule::OneLate);
	uint32_t late = 0;
	CHECK(rig::ParseSchedule("late5", &late) == rig::Schedule::NLate && late == 5);
	CHECK(rig::ParseSchedule(nullptr, nullptr) == rig::Schedule::Immediate);
	return Finish("cp_rig_test");
}
