// SPDX-License-Identifier: GPL-2.0-only
// keel_cp back, KEEL_CP_FLUSH_ASK: the back's optional submits (the end-of-pipe batch, the idle-GPU flush) ask the renderer's
// slice rule (Renderer::slice_end: hold / wait / commit) instead of committing, as Kyty's BufferFlush does under psm
// (CommandScheduler::Flush). Forced submits stay direct. Synthetic data only.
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
	template <typename T> static OpBuf Make(OpKind k, const T& p) { OpBuf b; b.h.kind = k; std::memcpy(b.payload, &p, sizeof(T)); return b; }
	OpView View() const { OpView v; v.header = &h; v.payload = payload; v.data = nullptr; return v; }
};
Regs g_regs { reinterpret_cast<Libs::Graphics::HW::Context*>(1), reinterpret_cast<Libs::Graphics::HW::UserConfig*>(1), reinterpret_cast<Libs::Graphics::HW::Shader*>(1) };
Env E() { Env e; e.regs = &g_regs; e.event_id = 0x21; return e; }
uint64_t g_backlog = 0;

struct Rig {
	Fake::State st;
	Renderer    rend;
	std::unique_ptr<Back> back;
	std::unique_ptr<EngineCore> core;
	Rig(bool word, uint32_t eop_batch, uint32_t idle_draws) {
		Fake::g = &st; g_backlog = 0;
		rend = *Fake::Table();
		rend.backlog = [] { return g_backlog; };
		Options o; o.gfx_slice_draws = 0; o.eop_flush_batch = eop_batch; o.idle_flush_draws = idle_draws; o.flush_ask = word;
		back = std::make_unique<Back>(&rend, Fake::PortsTable(), o);
		core = std::make_unique<EngineCore>(*back, CoreOptions {});
		back->SetDeps(core->AsDeps());
		back->BeginSubmission();
	}
	~Rig() { core.reset(); back.reset(); Fake::g = nullptr; }
	void Run(const OpBuf& b) { (void)back->Execute(b.View(), E()); }
	// RELEASE_MEM, a 32-bit label (data_sel 1), no interrupt: the shape ASTRO sends ~1000 times a frame
	void Label(uint64_t dst, uint32_t value) {
		ReleaseMemOp r; r.body[0] = 0x52d; r.body[1] = 0x20010000; r.body[2] = static_cast<uint32_t>(dst); r.body[3] = static_cast<uint32_t>(dst >> 32u); r.body[4] = value;
		Run(OpBuf::Make(OpKind::ReleaseMem, r));
	}
	void Draw() { DrawAutoOp da; da.vertex_count = 3; da.instance_count = 1; Run(OpBuf::Make(OpKind::DrawAuto, da)); }
	size_t Asked() const { return st.slice_idle_asked.size(); }
};

// Word off (the default): the batch commits, the slice rule is not asked.
void TestEopBatchOff() {
	Rig r(false, 4, 0);
	for (uint32_t i = 0; i < 12; i++) r.Label(0x5000 + 8 * i, i);
	CHECK_EQ(r.st.flushes, uint64_t {3});
	CHECK_EQ(r.Asked(), size_t {0});
}

// Word on: one question per batch, no commit of the back's own; the answer is the renderer's.
void TestEopBatchAsks() {
	Rig r(true, 4, 0);
	r.st.slice_answer = FlushAnswer::Hold;
	for (uint32_t i = 0; i < 12; i++) r.Label(0x5000 + 8 * i, i);
	CHECK_EQ(r.st.flushes, uint64_t {0});
	CHECK_EQ(r.Asked(), size_t {3});
	CHECK(r.back->HeldFlushPending());
	r.st.slice_answer = FlushAnswer::Commit; // (psm's slice_end commits by itself)
	for (uint32_t i = 0; i < 4; i++) r.Label(0x6000 + 8 * i, i);
	CHECK_EQ(r.Asked(), size_t {4});
	CHECK(!r.back->HeldFlushPending());
	CHECK_EQ(r.st.flushes, uint64_t {0});
}

// The idle-GPU flush after draws: off commits, on asks.
void TestIdleFlush() {
	{ Rig r(false, 1000, 2); for (int i = 0; i < 2; i++) r.Draw(); CHECK_EQ(r.st.flushes, uint64_t {1}); CHECK_EQ(r.Asked(), size_t {0}); }
	{ Rig r(true, 1000, 2); r.st.slice_answer = FlushAnswer::Hold; for (int i = 0; i < 2; i++) r.Draw(); CHECK_EQ(r.st.flushes, uint64_t {0}); CHECK_EQ(r.Asked(), size_t {1}); }
}

// A held submit is asked again after 16 draws once the GPU is down to its last submission, not while it has more to run.
void TestHeldRelease() {
	Rig r(true, 1, 0);
	r.st.slice_answer = FlushAnswer::Hold;
	r.Label(0x5000, 1);
	CHECK_EQ(r.Asked(), size_t {1});
	CHECK(r.back->HeldFlushPending());
	g_backlog = 3;
	for (int i = 0; i < 40; i++) r.Draw();
	CHECK_EQ(r.Asked(), size_t {1});                      // GPU busy: left alone
	g_backlog = 1;
	r.st.activity = 56;                                   // (the fake's activity counter does not move by itself)
	r.st.slice_answer = FlushAnswer::Commit;
	for (int i = 0; i < 16; i++) r.Draw();
	CHECK_EQ(r.Asked(), size_t {2});
	CHECK(r.st.slice_idle_asked.size() == 2 && !r.st.slice_idle_asked[1]); // draws were recorded since the hold: not idle
	CHECK(!r.back->HeldFlushPending());
	for (int i = 0; i < 64; i++) r.Draw();
	CHECK_EQ(r.Asked(), size_t {2});                      // nothing held: no more questions
}

// A forced submit (a wait on the open tick, a carry) commits whatever the word says.
void TestForcedStaysDirect() {
	Rig r(true, 1000, 0);
	r.st.slice_answer = FlushAnswer::Hold;
	CHECK(r.back->MaybeFlush(FlushCause::Other, true));
	CHECK_EQ(r.st.flushes, uint64_t {1});
	CHECK_EQ(r.Asked(), size_t {0});
}

// The labels themselves do not depend on the word: same guest effects after completion.
void TestSameEffects() {
	std::vector<std::string> ev[2];
	for (int w = 0; w < 2; w++) {
		Rig r(w == 1, 4, 0);
		for (uint32_t i = 0; i < 9; i++) r.Label(0x5000 + 8 * i, 100 + i);
		Fake::Flush(FlushCause::SliceEnd, true); Fake::CompleteAll();
		ev[w] = r.st.events;
		for (uint32_t i = 0; i < 9; i++) CHECK_EQ(Fake::Rd(0x5000 + 8 * i, 4), uint64_t {100 + i});
	}
	CHECK(ev[0] == ev[1]);
}
} // namespace

int main() {
	TestEopBatchOff();
	TestEopBatchAsks();
	TestIdleFlush();
	TestHeldRelease();
	TestForcedStaysDirect();
	TestSameEffects();
	return Finish("cp_flush_ask_test");
}
