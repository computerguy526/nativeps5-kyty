// SPDX-License-Identifier: GPL-2.0-only
// keel_cp back, KEEL_CP_DRAW_STAGE: the per-op hint to the renderer's draw stage (Renderer::draw_packet). Without it psm
// queues no draw (its stage thread sits idle and every draw is recorded on the CP's recorder thread). The rule is Kyty's
// (CommandProcessor::ExecuteOp): draws, waits and events keep the queued draws; an end-of-pipe label is its own kind;
// everything else is a fence. Synthetic data only.
#include <cstdarg>
#include <map>
#include <string>
#include <vector>

#include "../check.h"
#include "fake_renderer.h"
#include "keel/cp/back.h"
#include "keel/cp/back_ports.h"

using namespace Keel;
using namespace Keel::Cp;
using namespace Keel::Cp::back;

namespace {
struct OpBuf {
	OpHeader h {}; alignas(8) uint8_t payload[256] {}; std::vector<uint8_t> data;
	template <typename T> static OpBuf Make(OpKind k, const T& p, const void* d = nullptr, uint32_t dsize = 0) {
		OpBuf b; b.h.kind = k; b.h.data_size = dsize; std::memcpy(b.payload, &p, sizeof(T));
		if (d) b.data.assign(static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + dsize);
		return b;
	}
	OpView View() const { OpView v; v.header = &h; v.payload = payload; v.data = data.empty() ? nullptr : data.data(); return v; }
};
Regs g_regs { reinterpret_cast<Libs::Graphics::HW::Context*>(1), reinterpret_cast<Libs::Graphics::HW::UserConfig*>(1), reinterpret_cast<Libs::Graphics::HW::Shader*>(1) };
Env E() { Env e; e.regs = &g_regs; e.event_id = 0x21; return e; }

// The fences the renderer was told, each with the number of renderer draw calls seen before it (the hint comes first).
std::vector<std::pair<uint32_t, size_t>>* g_fences = nullptr;
size_t Draws() { size_t n = 0; for (const auto& c : Fake::g->calls) n += c.rfind("draw_", 0) == 0 ? 1u : 0u; return n; }

struct Rig {
	Fake::State st;
	Renderer    rend;
	std::vector<std::pair<uint32_t, size_t>> fences;
	std::unique_ptr<Back> back;
	std::unique_ptr<EngineCore> core;
	Rig(bool word, bool hook) {
		Fake::g = &st; g_fences = &fences;
		rend = *Fake::Table();
		if (hook) rend.draw_packet = [](uint32_t fence) { g_fences->push_back({fence, Draws()}); };
		Options o; o.idle_flush_draws = 0; o.gfx_slice_draws = 0; o.draw_stage = word;
		back = std::make_unique<Back>(&rend, Fake::PortsTable(), o);
		core = std::make_unique<EngineCore>(*back, CoreOptions {});
		back->SetDeps(core->AsDeps());
		back->BeginSubmission();
	}
	~Rig() { core.reset(); back.reset(); Fake::g = nullptr; g_fences = nullptr; }
	void Run(const OpBuf& b) { (void)back->Execute(b.View(), E()); }
};

void RunFrame(Rig& r) {
	DrawIndexOp di; di.index_addr = 0x4000; di.index_count = 6; di.instance_count = 1; di.index_type_and_size = 1;
	DrawAutoOp da; da.vertex_count = 3; da.instance_count = 1;
	EventWriteOp ev; ev.event_type = 0x0f;
	WaitRegMemOp w; w.addr = 0x5000; w.ref = 7; w.mask = 0xffffffff; w.func = 3; w.size = 4;
	EndOfPipeOp e; e.dst = 0x5000; e.value = 7; e.event_write_source = 2; e.eop_event_type = 0x2f; e.event_index = 6; e.size = 4;
	uint32_t v = 9; WriteDataOp wd; wd.dst = 0x6000; wd.dw_num = 1;
	DispatchDirectOp dd; dd.x = dd.y = dd.z = 1;
	r.Run(OpBuf::Make(OpKind::DrawIndex, di));
	r.Run(OpBuf::Make(OpKind::EventWrite, ev));
	r.Run(OpBuf::Make(OpKind::DrawAuto, da));
	r.Run(OpBuf::Make(OpKind::EndOfPipe, e));
	r.Run(OpBuf::Make(OpKind::WaitRegMem, w));
	r.Run(OpBuf::Make(OpKind::WriteData, wd, &v, 4));
	r.Run(OpBuf::Make(OpKind::DispatchDirect, dd));
	r.Run(OpBuf::Make(OpKind::DrawIndex, di));
}

void TestFenceTable() {
	for (uint32_t k = 0; k <= static_cast<uint32_t>(OpKind::Count); k++) {
		const auto kind = static_cast<OpKind>(k);
		const uint32_t f = DrawPacketFence(kind);
		const bool keeps = kind == OpKind::DrawIndex || kind == OpKind::DrawAuto || kind == OpKind::WaitRegMem || kind == OpKind::EventWrite ||
		                   kind == OpKind::ReadCheck || kind == OpKind::StreamBegin || kind == OpKind::StreamEnd || kind == OpKind::LockstepRead ||
		                   kind == OpKind::BundleCompact || kind == OpKind::Count;
		const bool label = kind == OpKind::EndOfPipe || kind == OpKind::ReleaseMem;
		if (keeps) CHECK_EQ(f, kDrawPacketKeeps);
		else if (label) CHECK_EQ(f, kDrawPacketLabel);
		else { CHECK_EQ(f, 32u + k); CHECK(f != kDrawPacketKeeps && f != kDrawPacketLabel && f < 96u); } // a fence, inside psm's 96 counters
	}
	// what must drain the stage: everything that records renderer work other than a direct draw, or writes guest memory
	for (auto k : {OpKind::DrawIndirect, OpKind::DrawIndirectMulti, OpKind::DispatchDirect, OpKind::DispatchIndirect, OpKind::WriteData,
	               OpKind::DmaData, OpKind::Flip, OpKind::WaitFlipDone, OpKind::ReferenceClock, OpKind::DumpConstRam})
		CHECK(DrawPacketFence(k) != kDrawPacketKeeps && DrawPacketFence(k) != kDrawPacketLabel);
}

void TestWordOff() { // the default: the renderer hears nothing, as before
	Rig r(false, true);
	RunFrame(r);
	CHECK(r.fences.empty());
	CHECK_EQ(Draws(), size_t {3});
}

void TestWordOn() {
	Rig r(true, true);
	RunFrame(r);
	const uint32_t K = kDrawPacketKeeps, L = kDrawPacketLabel;
	const std::vector<std::pair<uint32_t, size_t>> want = {
	    {K, 0},                                               // draw: told before the renderer's draw call
	    {K, 1},                                               // event
	    {K, 1},                                               // draw
	    {L, 2},                                               // end-of-pipe label
	    {K, 2},                                               // wait
	    {32u + static_cast<uint32_t>(OpKind::WriteData), 2},  // fence
	    {32u + static_cast<uint32_t>(OpKind::DispatchDirect), 2},
	    {K, 2},
	};
	CHECK(r.fences == want);
	CHECK_EQ(Draws(), size_t {3});
}

void TestWordOnNoHook() { // an older renderer table without draw_packet: the word does nothing, nothing is called through null
	Rig r(true, false);
	RunFrame(r);
	CHECK(r.fences.empty());
	CHECK_EQ(Draws(), size_t {3});
}

// The same ops give the same renderer calls and guest effects with the word on and off (the hint changes no result here).
void TestSameCalls() {
	std::vector<std::string> calls[2], events[2];
	for (int i = 0; i < 2; i++) { Rig r(i == 1, true); RunFrame(r); calls[i] = r.st.calls; events[i] = r.st.events; }
	CHECK(calls[0] == calls[1]);
	CHECK(events[0] == events[1]);
}
} // namespace

int main() {
	TestFenceTable();
	TestWordOff();
	TestWordOn();
	TestWordOnNoHook();
	TestSameCalls();
	return Finish("cp_draw_stage_test");
}
