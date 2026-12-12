// SPDX-License-Identifier: GPL-2.0-only
// KEEL_CP_PRED_CLEAN (bug fix, default on): KYTY_PREDICATION_NO_DRAIN=2 means "a boolean predicate with the wait bit is read
// without draining the GPU when no deferred label covers it and its bytes are clean" (Kyty ExecPredication). The clean half is
// Renderer::gpu_write_pending; before the fix it was always "not clean", so every such predicate forced a submit and waited for
// the GPU. Owed bytes, a pending label, the other modes and the word off keep the drain. Synthetic data only.
#include <algorithm>
#include <cstring>
#include <memory>
#include <set>
#include <string>

#include "../check.h"
#include "fake_renderer.h"
#include "keel/cp/back.h"
#include "keel/cp/back_ports.h"
#include "keel/cp/stats.h"

using namespace Keel;
using namespace Keel::Cp;
using namespace Keel::Cp::back;

namespace {
struct OpBuf {
	OpHeader h {}; alignas(8) uint8_t payload[256] {};
	template <typename T> static OpBuf Make(OpKind k, const T& p) { OpBuf b; b.h.kind = k; std::memcpy(b.payload, &p, sizeof(T)); return b; }
	OpView View() const { OpView v; v.header = &h; v.payload = payload; v.data = nullptr; return v; }
};
Regs g_regs { reinterpret_cast<Libs::Graphics::HW::Context*>(1), reinterpret_cast<Libs::Graphics::HW::UserConfig*>(1), reinterpret_cast<Libs::Graphics::HW::Shader*>(1) };
Env E() { Env e; e.regs = &g_regs; e.event_id = 0x21; return e; }
uint64_t Ctr(stats::Ctr c) { return stats::Global().Get(c); }
std::set<uint64_t> g_owed; // predicate addresses the GPU still owes

struct Rig {
	Fake::State st;
	Renderer rend;
	std::unique_ptr<Back> back;
	std::unique_ptr<EngineCore> core;
	Rig(int mode, bool word, bool with_hook = true) {
		Fake::g = &st;
		st.schedule = Fake::Schedule::NLate; // a label stays pending over the flushes of a test
		rend = *Fake::Table();
		rend.gpu_write_pending = with_hook ? +[](uint64_t a, uint64_t) { return g_owed.count(a) != 0; } : nullptr;
		Options o; o.idle_flush_draws = 0; o.gfx_slice_draws = 0;
		back = std::make_unique<Back>(&rend, Fake::PortsTable(), o);
		CoreOptions co; co.predication_no_drain = mode; co.predication_clean = word;
		core = std::make_unique<EngineCore>(*back, co);
		back->SetDeps(core->AsDeps());
		g_owed.clear();
		back->BeginSubmission();
	}
	~Rig() { Fake::CompleteAll(); core.reset(); back.reset(); Fake::g = nullptr; g_owed.clear(); }
	// Boolean predicate, condition 0 (skip when the value is not zero). Returns the skip answer.
	uint64_t Pred(uint64_t addr, uint32_t wait_op = 1) {
		PredicationOp p; p.address = addr; p.condition = 0; p.op = 3; p.wait_op = wait_op;
		return back->Execute(OpBuf::Make(OpKind::Predication, p).View(), E()).result.value;
	}
	size_t Timing(const char* prefix) const { return static_cast<size_t>(std::count_if(st.timing.begin(), st.timing.end(), [&](const std::string& c) { return c.rfind(prefix, 0) == 0; })); }
	bool Drained() const { return Timing("flush force") != 0 && Timing("wait_tick") != 0; }
	bool Quiet() const { return st.timing.empty(); }
};
void Put(uint64_t addr, uint64_t v) { Fake::Wr(addr, &v, 8); }

// Mode 2, clean bytes, no label: no forced submit, no GPU wait; the value still decides.
void TestCleanSkipsDrain() {
	Rig r(2, true);
	Put(0x6000, 1); Put(0x6010, 0);
	const uint64_t clean = Ctr(stats::Ctr::PredicationClean);
	CHECK_EQ(r.Pred(0x6000), uint64_t {1});
	CHECK_EQ(r.Pred(0x6010), uint64_t {0});
	CHECK(r.Quiet());
	CHECK_EQ(Ctr(stats::Ctr::PredicationClean), clean + 2);
}
// Mode 2, the GPU still owes the bytes: the full drain, as before.
void TestOwedDrains() {
	Rig r(2, true);
	Put(0x6100, 1);
	g_owed.insert(0x6100);
	const uint64_t clean = Ctr(stats::Ctr::PredicationClean);
	CHECK_EQ(r.Pred(0x6100), uint64_t {1});
	CHECK(r.Drained());
	CHECK_EQ(r.Timing("drain_priority"), size_t {0}); // no label: the completion runner is not waited for
	CHECK_EQ(Ctr(stats::Ctr::PredicationClean), clean);
}
// Mode 2, a label deferred over the predicate: drain and wait for the labels, clean or not.
void TestLabelDrains() {
	Rig r(2, true);
	EndOfPipeOp e; e.dst = 0x6200; e.value = 1; e.event_write_source = 2; e.eop_event_type = 0x2f; e.event_index = 6; e.size = 4;
	(void)r.back->Execute(OpBuf::Make(OpKind::EndOfPipe, e).View(), E());
	r.st.timing.clear();
	const uint64_t clean = Ctr(stats::Ctr::PredicationClean);
	(void)r.Pred(0x6200);
	CHECK(r.Drained());
	CHECK_EQ(r.Timing("drain_priority"), size_t {1});
	CHECK_EQ(Ctr(stats::Ctr::PredicationClean), clean);
}
// Negative: the word off, the same clean predicate drains (the behaviour before the fix).
void TestWordOff() {
	Rig r(2, false);
	Put(0x6300, 1);
	const uint64_t clean = Ctr(stats::Ctr::PredicationClean);
	CHECK_EQ(r.Pred(0x6300), uint64_t {1});
	CHECK(r.Drained());
	CHECK_EQ(Ctr(stats::Ctr::PredicationClean), clean);
}
// A renderer table without the hook cannot say "clean": drain.
void TestNoHook() {
	Rig r(2, true, false);
	Put(0x6400, 0);
	CHECK_EQ(r.Pred(0x6400), uint64_t {0});
	CHECK(r.Drained());
}
// The other modes are untouched: 0 drains whatever the renderer says, 1 never drains; without the wait bit nothing drains.
void TestOtherModes() {
	{ Rig r(0, true); Put(0x6500, 1); CHECK_EQ(r.Pred(0x6500), uint64_t {1}); CHECK(r.Drained()); }
	{ Rig r(1, true); Put(0x6510, 1); g_owed.insert(0x6510); CHECK_EQ(r.Pred(0x6510), uint64_t {1}); CHECK(r.Quiet()); }
	{ Rig r(2, true); Put(0x6520, 1); g_owed.insert(0x6520); CHECK_EQ(r.Pred(0x6520, 0), uint64_t {1}); CHECK(r.Quiet()); }
	{ Rig r(0, true); Put(0x6530, 1); CHECK_EQ(r.Pred(0x6530, 0), uint64_t {1}); CHECK(r.Quiet()); }
}
// A frame's worth: 22 clean predicates and one owed -> one drain, not 23.
void TestFrame() {
	Rig r(2, true);
	for (uint64_t i = 0; i < 23; i++) Put(0x7000 + i * 0x10, i & 1u);
	g_owed.insert(0x7000 + 11 * 0x10);
	for (uint64_t i = 0; i < 23; i++) CHECK_EQ(r.Pred(0x7000 + i * 0x10), i & 1u);
	CHECK_EQ(r.Timing("flush force"), size_t {1});
	CHECK_EQ(r.Timing("wait_tick"), size_t {1});
}
} // namespace

int main() {
	TestCleanSkipsDrain();
	TestOwedDrains();
	TestLabelDrains();
	TestWordOff();
	TestNoHook();
	TestOtherModes();
	TestFrame();
	return Finish("cp_pred_clean_test");
}
