// SPDX-License-Identifier: GPL-2.0-only
// KEEL_CP_WAIT_ASK (keeldrain 12-14, with KEEL_CP_WAIT_NOW): a failed WAIT_REG_MEM on a word the GPU still owes does not commit at
// once (a forced Renderer::flush, an empty command buffer on every retry); it asks that its slice end with the slice rule
// (Back::SliceEnd -> Renderer::slice_end), also when the slice made no progress, as Kyty's suspended queue reaches
// CommandScheduler::Flush. Off: byte-identical to before (forced flush, no extra question). Synthetic op streams only.
#include <algorithm>
#include <cstring>
#include <memory>
#include <set>
#include <string>

#include "../check.h"
#include "fake_renderer.h"
#include "front_test_util.h"
#include "keel/cp.h"
#include "keel/cp/back.h"
#include "keel/cp/back_ports.h"
#include "keel/cp/front_glue.h"
#include "keel/cp/stats.h"

using namespace Keel;
using namespace Keel::Cp;
using namespace Keel::Cp::back;
using namespace Keel::Cp::ftest;

namespace {
std::set<uint64_t> g_owed; // words the GPU still owes (gpu_write_pending)

size_t Forced(const Fake::State& st) {
	return static_cast<size_t>(std::count_if(st.timing.begin(), st.timing.end(), [](const std::string& t) { return t.rfind("flush force", 0) == 0; }));
}
uint64_t Ctr(stats::Ctr c) { return stats::Global().Get(c); }

// ---- back level ----------------------------------------------------------------------------------------------------------
struct OpBuf {
	OpHeader h {}; alignas(8) uint8_t payload[256] {};
	template <typename T> static OpBuf Make(OpKind k, const T& p) { OpBuf b; b.h.kind = k; std::memcpy(b.payload, &p, sizeof(T)); return b; }
	OpView View() const { OpView v; v.header = &h; v.payload = payload; v.data = nullptr; return v; }
};
Regs g_regs { reinterpret_cast<Libs::Graphics::HW::Context*>(1), reinterpret_cast<Libs::Graphics::HW::UserConfig*>(1), reinterpret_cast<Libs::Graphics::HW::Shader*>(1) };
back::Env E() { back::Env e; e.regs = &g_regs; e.event_id = 0x21; return e; }

struct Rig {
	Fake::State st;
	Renderer rend;
	std::unique_ptr<Back> back;
	std::unique_ptr<EngineCore> core;
	Rig(bool now, bool ask) {
		Fake::g = &st;
		rend = *Fake::Table();
		rend.gpu_write_pending = [](uint64_t a, uint64_t) { return g_owed.count(a) != 0; };
		Options o; o.idle_flush_draws = 0; o.gfx_slice_draws = 0;
		back = std::make_unique<Back>(&rend, Fake::PortsTable(), o);
		CoreOptions co; co.wait_now = now; co.wait_ask = ask;
		core = std::make_unique<EngineCore>(*back, co);
		back->SetDeps(core->AsDeps());
		g_owed.clear();
		back->BeginSubmission();
	}
	~Rig() { core.reset(); back.reset(); Fake::g = nullptr; g_owed.clear(); }
	bool Wait(uint64_t addr, uint32_t ref) {
		WaitRegMemOp w; w.addr = addr; w.ref = ref; w.mask = 0xffffffff; w.func = 3; w.size = 4;
		return back->Execute(OpBuf::Make(OpKind::WaitRegMem, w).View(), E()).result.suspended;
	}
};

// Off (WAIT_NOW only): an owed word's failed wait forces a commit at every evaluation and asks nothing (the 12-13 behaviour).
void TestOffForces() {
	Rig r(true, false);
	g_owed.insert(0x9000);
	const uint64_t wnf = Ctr(stats::Ctr::WaitNowFlushes), asks = Ctr(stats::Ctr::WaitAsks);
	CHECK(r.Wait(0x9000, 1));
	CHECK(r.Wait(0x9000, 1));
	CHECK_EQ(Forced(r.st), size_t {2});
	CHECK_EQ(Ctr(stats::Ctr::WaitNowFlushes), wnf + 2);
	CHECK_EQ(Ctr(stats::Ctr::WaitAsks), asks);
	CHECK(!r.back->TakeAsk());
	CHECK(r.st.slice_idle_asked.empty());
}

// On: no forced commit; the request is set once per failed evaluation and read once.
void TestOnAsks() {
	Rig r(true, true);
	g_owed.insert(0x9100);
	const uint64_t wnf = Ctr(stats::Ctr::WaitNowFlushes), asks = Ctr(stats::Ctr::WaitAsks);
	CHECK(r.Wait(0x9100, 5));
	CHECK_EQ(Forced(r.st), size_t {0});
	CHECK_EQ(r.st.flushes, uint64_t {0});
	CHECK_EQ(Ctr(stats::Ctr::WaitNowFlushes), wnf);
	CHECK_EQ(Ctr(stats::Ctr::WaitAsks), asks + 1);
	CHECK(r.back->TakeAsk());
	CHECK(!r.back->TakeAsk()); // read and cleared
	uint32_t v = 5; Fake::Wr(0x9100, &v, 4); g_owed.erase(0x9100); // the GPU finished
	CHECK(!r.Wait(0x9100, 5));
	CHECK(!r.back->TakeAsk());
	CHECK_EQ(Forced(r.st), size_t {0});
}

// On: a word nobody owes asks nothing (it waits for another queue or the game, not for the GPU).
void TestOnNotOwed() {
	Rig r(true, true);
	CHECK(r.Wait(0x9200, 3));
	CHECK(!r.back->TakeAsk());
	CHECK_EQ(Forced(r.st), size_t {0});
}

// On: the ask needs WAIT_NOW (without it the read settles and the word is never "owed" at the wait).
void TestAskWithoutNow() {
	Rig r(false, true);
	g_owed.insert(0x9300);
	CHECK(r.Wait(0x9300, 3));
	CHECK(!r.back->TakeAsk());
}

// A wait on a label of the open tick that does not (yet) hold the value: off = a forced commit (the label's tick must reach the GPU);
// on = no commit at the wait, the slice end asks. With or without WAIT_NOW.
void TestLabelOpenTick(bool now, bool ask) {
	Rig r(now, ask);
	EndOfPipeOp e; e.dst = 0x9400; e.value = 0x55; e.event_write_source = 2; e.eop_event_type = 0x2f; e.event_index = 6; e.size = 4; e.interrupt_selector = 0;
	r.back->Execute(OpBuf::Make(OpKind::EndOfPipe, e).View(), E());
	const size_t before = Forced(r.st);
	const uint64_t lf = Ctr(stats::Ctr::FlushForcedWaitLabel), fails = Ctr(stats::Ctr::WaitFailLabel);
	CHECK(r.Wait(0x9400, 0x66)); // waits for a later value than the label's
	CHECK_EQ(Ctr(stats::Ctr::WaitFailLabel), fails + 1);
	if (ask) {
		CHECK_EQ(Forced(r.st), before);
		CHECK_EQ(Ctr(stats::Ctr::FlushForcedWaitLabel), lf);
		CHECK(r.back->TakeAsk());
	} else {
		CHECK_EQ(Forced(r.st), before + 1);
		CHECK_EQ(Ctr(stats::Ctr::FlushForcedWaitLabel), lf + 1);
		CHECK(!r.back->TakeAsk());
	}
	CHECK(!r.Wait(0x9400, 0x55)); // the label's own value passes at record time (CP-visible), nothing asked
	CHECK(!r.back->TakeAsk());
}

// ---- glue level: the slice end -------------------------------------------------------------------------------------------
struct GlueEnv {
	Fake::State st;
	Renderer rend;
	Config cfg;
	std::unique_ptr<Back> back;
	std::unique_ptr<EngineCore> core;
	glue::Runtime rt;
	explicit GlueEnv(bool ask) {
		Fake::g = &st;
		rend = *Fake::Table();
		rend.gpu_write_pending = [](uint64_t a, uint64_t) { return g_owed.count(a) != 0; };
		cfg.mode = Mode::Keel;
		Options o; o.idle_flush_draws = 0; o.gfx_slice_draws = 0;
		back = std::make_unique<Back>(&rend, Fake::PortsTable(), o);
		CoreOptions co; co.wait_now = true; co.wait_ask = ask;
		core = std::make_unique<EngineCore>(*back, co);
		back->SetDeps(core->AsDeps());
		rt.back = back.get(); rt.core = core.get(); rt.renderer = &rend; rt.ports = Fake::PortsTable(); rt.config = &cfg;
		ResetFrontGlue();
		g_owed.clear();
	}
	~GlueEnv() { core.reset(); back.reset(); Fake::g = nullptr; g_owed.clear(); }
};
sched::Submission Sub(const Words& w, uint64_t seq) {
	sched::Submission s; s.kind = sched::Kind::Graphics; s.queue_id = 0; s.queue = sched::QueueIndex(0);
	s.addr = Addr(w.data()); s.dwords = static_cast<uint32_t>(w.size()); s.sequence = seq; return s;
}
Words WaitWord(uint64_t addr, uint32_t ref) { return Words {Hdr(7, 0x3C), 0x10u | 3u, static_cast<uint32_t>(addr), 0, ref, 0xffffffffu, 0x10}; }

// A stream that starts with the wait (no progress before it): off = a forced commit per try, no question; on = one question per
// try (slice_end), no forced commit; both complete once the GPU wrote the word, the draw after the wait runs once.
void GlueNoProgress(bool ask) {
	GlueEnv e(ask);
	const uint64_t addr = 0x7400;
	uint32_t zero = 0; Fake::Wr(addr, &zero, 4);
	g_owed.insert(addr);
	static Words w; w = WaitWord(addr, 1); Cat(w, ftest::DrawAuto(2));
	auto s = Sub(w, 1);
	const uint64_t noprog = Ctr(stats::Ctr::AsksNoProgress);
	auto r = RunFrontSlice(s, e.rt);
	CHECK(r.end == sched::SliceEnd::Blocked && !r.progress);
	r = RunFrontSlice(s, e.rt);
	CHECK(r.end == sched::SliceEnd::Blocked && !r.progress);
	if (ask) {
		CHECK_EQ(Forced(e.st), size_t {0});
		CHECK_EQ(e.st.slice_idle_asked.size(), size_t {2});
		CHECK_EQ(Ctr(stats::Ctr::AsksNoProgress), noprog + 2);
	} else {
		CHECK_EQ(Forced(e.st), size_t {2});
		CHECK(e.st.slice_idle_asked.empty());
		CHECK_EQ(Ctr(stats::Ctr::AsksNoProgress), noprog);
	}
	uint32_t one = 1; Fake::Wr(addr, &one, 4); g_owed.erase(addr);
	r = RunFrontSlice(s, e.rt);
	CHECK(r.end == sched::SliceEnd::Complete && r.progress);
	size_t draws = 0; for (auto& c : e.st.calls) if (c.rfind("draw_auto", 0) == 0) draws++;
	CHECK_EQ(draws, size_t {1});
	CHECK(!e.back->TakeAsk());
}

// A slice that made progress before the owed wait asks once (the progress question), not twice.
void GlueProgressAsksOnce() {
	GlueEnv e(true);
	const uint64_t addr = 0x7500;
	uint32_t zero = 0; Fake::Wr(addr, &zero, 4);
	g_owed.insert(addr);
	static Words w; w = ftest::DrawAuto(1); Cat(w, WaitWord(addr, 1)); Cat(w, ftest::DrawAuto(2));
	auto s = Sub(w, 2);
	const uint64_t noprog = Ctr(stats::Ctr::AsksNoProgress);
	auto r = RunFrontSlice(s, e.rt);
	CHECK(r.end == sched::SliceEnd::Blocked && r.progress);
	CHECK_EQ(e.st.slice_idle_asked.size(), size_t {1});
	CHECK_EQ(Ctr(stats::Ctr::AsksNoProgress), noprog);
	CHECK_EQ(Forced(e.st), size_t {0});
	CHECK(!e.back->TakeAsk()); // the slice end consumed the request
}

// The question is the slice rule's: a Hold answer holds (the scheduler releases a held recording when every queue waits), a Commit
// answer commits. Both are the renderer's call, not the wait's.
void GlueAnswersAreTheRenderers() {
	for (const FlushAnswer a : {FlushAnswer::Hold, FlushAnswer::Commit}) {
		GlueEnv e(true);
		e.st.slice_answer = a;
		const uint64_t addr = 0x7600;
		uint32_t zero = 0; Fake::Wr(addr, &zero, 4);
		g_owed.insert(addr);
		static Words w; w = WaitWord(addr, 1);
		auto s = Sub(w, 3);
		(void)RunFrontSlice(s, e.rt);
		CHECK_EQ(e.st.slice_idle_asked.size(), size_t {1});
		CHECK_EQ(e.back->HeldFlushPending(), a == FlushAnswer::Hold);
		CHECK_EQ(Forced(e.st), size_t {0});
		if (a == FlushAnswer::Hold) {
			e.back->ReleaseHeld(); // what sched does before it parks with every queue waiting
			CHECK_EQ(Forced(e.st), size_t {1});
		}
	}
}

// Config: the word is off unless asked for.
void ConfigWord() {
	struct Kv { const char* k; const char* v; };
	static const Kv* cur = nullptr; static int n = 0;
	auto get = [](const char* k) -> const char* { for (int i = 0; i < n; i++) if (std::strcmp(cur[i].k, k) == 0) return cur[i].v; return nullptr; };
	static const Kv off[] = {{"KEEL_CP", "1"}, {"KEEL_CP_WAIT_NOW", "1"}};
	cur = off; n = 2;
	CHECK(!Keel::Cp::ConfigFromGetter(get).wait_ask);
	static const Kv on[] = {{"KEEL_CP", "1"}, {"KEEL_CP_WAIT_NOW", "1"}, {"KEEL_CP_WAIT_ASK", "1"}};
	cur = on; n = 3;
	CHECK(Keel::Cp::ConfigFromGetter(get).wait_ask);
}
// psm's run-on question reaches the Keel scheduler only with the word, and only on the recorder thread.
void RunOnWantedGate() {
	CHECK(!Keel::Cp::RunOnWanted()); // not started
	for (const bool ask : {false, true}) {
		Fake::State fs; Fake::g = &fs;
		RegisterFront();
		Config cfg; cfg.mode = Mode::Keel; cfg.cp_seq = false; cfg.wait_ask = ask;
		CHECK(Start(Fake::Table(), Fake::PortsTable(), cfg));
		CHECK(!Keel::Cp::RunOnWanted()); // this test's thread is not the recorder
		uint64_t progress = 7;
		(void)Keel::Cp::CanGoOn(&progress); // answers (nothing queued) without blocking
		Shutdown();
		glue::SetFront(nullptr);
		Fake::g = nullptr;
	}
	CHECK(!Keel::Cp::RunOnWanted());
}
} // namespace

int main() {
	TestOffForces();
	TestOnAsks();
	TestOnNotOwed();
	TestAskWithoutNow();
	TestLabelOpenTick(true, false);
	TestLabelOpenTick(true, true);
	TestLabelOpenTick(false, false);
	TestLabelOpenTick(false, true);
	GlueNoProgress(false);
	GlueNoProgress(true);
	GlueProgressAsksOnce();
	GlueAnswersAreTheRenderers();
	ConfigWord();
	RunOnWantedGate();
	return Finish("cp_wait_ask_test");
}
