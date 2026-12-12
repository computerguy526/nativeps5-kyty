// SPDX-License-Identifier: GPL-2.0-only
// keel_cp back, KEEL_CP_SLICE_DRAIN: Back::SliceEnd drains the renderer's draw stage before it asks slice_end, as Kyty's
// CommandScheduler::Flush does under psm (DrainDraws, then the question). psm's rule holds a slice end inside an open pass;
// with draws still queued for the stage the pass is not open yet when the question is asked, psm answers "commit", and its
// Flush then records the queued draws and ends the pass at the commit (ASTRO Sky: ~9 extra pass cuts a frame, the G-buffer
// pass in 9 pieces instead of 5). The model below is that stage: draws queue, a drain records them into an open pass, a
// commit cuts an open pass. Synthetic data only.
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <string>
#include <thread>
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
	OpHeader h {}; alignas(8) uint8_t payload[256] {};
	template <typename T> static OpBuf Make(OpKind k, const T& p) { OpBuf b; b.h.kind = k; std::memcpy(b.payload, &p, sizeof(T)); return b; }
	OpView View() const { OpView v; v.header = &h; v.payload = payload; v.data = nullptr; return v; }
};
Regs g_regs { reinterpret_cast<Libs::Graphics::HW::Context*>(1), reinterpret_cast<Libs::Graphics::HW::UserConfig*>(1), reinterpret_cast<Libs::Graphics::HW::Shader*>(1) };
Env E() { Env e; e.regs = &g_regs; e.event_id = 0x21; return e; }

// The stage model (single thread): psm's queued draws, its pass, its slice rule (psm_flush.h AskFlush, lazy > 0: an open
// pass holds a non-idle slice end; an idle one waits while the GPU has work, else commits: a pass is cut only when the GPU
// would run dry) and its Flush (drain first, then commit; an open pass ends at the commit).
struct Stage {
	uint32_t queued = 0;     // draws queued for the stage, not recorded yet
	bool     pass   = false; // the renderer's own pass state (what slice_end reads)
	uint64_t backlog = 1;    // committed, not done (1: the GPU still runs something)
	uint32_t cuts = 0, commits = 0, holds = 0, waits = 0, asked = 0;
	void Drain() { if (queued != 0) { pass = true; queued = 0; } }
	void Commit() { Drain(); if (pass) { cuts++; pass = false; } commits++; }
};
Stage* s_stage = nullptr;

struct Rig {
	Fake::State st;
	Stage       stage;
	Renderer    rend;
	std::unique_ptr<Back> back;
	std::unique_ptr<EngineCore> core;
	Rig(bool word, bool flush_ask, uint32_t eop_batch = 1000, bool with_drain = true) {
		Fake::g = &st; s_stage = &stage;
		rend = *Fake::Table();
		rend.draw_auto = [](uint64_t, const Regs&, const DrawAuto&) { Fake::Note("draw_auto"); s_stage->queued++; Fake::g->activity++; }; // (psm's activity counts recorded work)
		if (with_drain) rend.drain_draws = [] { Fake::g->timing.push_back("drain_draws"); s_stage->Drain(); };
		else rend.drain_draws = nullptr;
		rend.slice_end = [](bool idle) {
			Fake::g->timing.push_back("slice_end"); Fake::g->slice_idle_asked.push_back(idle); s_stage->asked++;
			if (s_stage->pass && !idle) { s_stage->holds++; return FlushAnswer::Hold; }
			if (s_stage->pass && s_stage->backlog >= 1) { s_stage->waits++; return FlushAnswer::Wait; }
			s_stage->Commit(); return FlushAnswer::Commit;
		};
		rend.flush = [](FlushCause c, bool force) { s_stage->Commit(); return Fake::Flush(c, force); };
		Options o; o.gfx_slice_draws = 0; o.eop_flush_batch = eop_batch; o.idle_flush_draws = 0; o.flush_ask = flush_ask; o.slice_drain = word;
		back = std::make_unique<Back>(&rend, Fake::PortsTable(), o);
		core = std::make_unique<EngineCore>(*back, CoreOptions {});
		back->SetDeps(core->AsDeps());
		back->BeginSubmission();
	}
	~Rig() { core.reset(); back.reset(); Fake::g = nullptr; s_stage = nullptr; }
	void Run(const OpBuf& b) { (void)back->Execute(b.View(), E()); }
	void Draw() { DrawAutoOp da; da.vertex_count = 3; da.instance_count = 1; Run(OpBuf::Make(OpKind::DrawAuto, da)); }
	void Label(uint64_t dst, uint32_t value) { // RELEASE_MEM, 32-bit label, no interrupt (ASTRO's ~1000 a frame)
		ReleaseMemOp r; r.body[0] = 0x52d; r.body[1] = 0x20010000; r.body[2] = static_cast<uint32_t>(dst); r.body[3] = static_cast<uint32_t>(dst >> 32u); r.body[4] = value;
		Run(OpBuf::Make(OpKind::ReleaseMem, r));
	}
	bool DrainedBeforeAsk() const { // every slice_end in timing has a drain_draws right before it
		for (size_t i = 0; i < st.timing.size(); i++)
			if (st.timing[i] == "slice_end" && (i == 0 || st.timing[i - 1] != "drain_draws")) return false;
		return true;
	}
	size_t Drains() const { size_t n = 0; for (const auto& t : st.timing) n += t == "drain_draws"; return n; }
};

// Word off (the default): the slice end is asked with the draws still queued; the renderer sees no pass, commits, and the
// commit records the queued draws and cuts the pass. This is the behaviour the word fixes; off must keep it.
void TestOffCutsThePass() {
	Rig r(false, false);
	for (int i = 0; i < 5; i++) r.Draw();
	CHECK(r.back->SliceEnd() == FlushAnswer::Commit);
	CHECK_EQ(r.stage.cuts, 1u);
	CHECK_EQ(r.stage.holds, 0u);
	CHECK_EQ(r.Drains(), size_t {0});
}

// Word on: drain, then the question; the renderer sees its pass and holds. No cut, the recording stays held.
void TestOnHoldsInPass() {
	Rig r(true, false);
	for (int i = 0; i < 5; i++) r.Draw();
	CHECK(r.back->SliceEnd() == FlushAnswer::Hold);
	CHECK_EQ(r.stage.cuts, 0u);
	CHECK_EQ(r.stage.commits, 0u);
	CHECK(r.back->HeldFlushPending());
	CHECK(r.DrainedBeforeAsk());
	CHECK_EQ(r.Drains(), size_t {1});
}

// Word on, nothing queued and no pass: the answer is the same commit as without the word (the drain changes only what the
// renderer knows, not its rule).
void TestOnHonestCommit() {
	Rig r(true, false);
	CHECK(r.back->SliceEnd() == FlushAnswer::Commit);
	CHECK_EQ(r.stage.commits, 1u);
	CHECK_EQ(r.stage.cuts, 0u);
	CHECK(!r.back->HeldFlushPending());
	CHECK(r.DrainedBeforeAsk());
}

// The idle flag is passed through unchanged: an idle question (nothing recorded since the hold) may still commit a pass
// (psm cuts a pass only when the GPU would run dry; here the model commits).
void TestIdleUnchanged() {
	for (int w = 0; w < 2; w++) {
		Rig r(w == 1, false);
		r.st.activity = 7;
		for (int i = 0; i < 3; i++) r.Draw();
		(void)r.back->SliceEnd();         // first question: activity moved since construction -> not idle
		(void)r.back->SliceEnd();         // nothing recorded since: idle
		CHECK_EQ(r.st.slice_idle_asked.size(), size_t {2});
		CHECK(!r.st.slice_idle_asked[0]);
	}
}

// Through the op path (KEEL_CP_FLUSH_ASK on, an end-of-pipe batch after draws): the back's pass mirror is not linked (as
// when the stage has not opened the pass yet), MaybeFlush asks SliceEnd. Off: the pass is cut once per batch; on: held.
void TestEopBatchThroughOps() {
	uint32_t cuts[2] = {}, holds[2] = {};
	std::vector<std::string> calls[2];
	for (int w = 0; w < 2; w++) {
		Rig r(w == 1, true, 4);
		for (int round = 0; round < 6; round++) {
			for (int i = 0; i < 20; i++) r.Draw();
			for (uint32_t i = 0; i < 4; i++) r.Label(0x5000 + 8 * i, 10 * round + i);
		}
		cuts[w] = r.stage.cuts; holds[w] = r.stage.holds; calls[w] = r.st.calls;
		if (w == 1) CHECK(r.DrainedBeforeAsk());
	}
	CHECK(cuts[0] >= 1u);   // off: the first batch cuts the pass (later ones find it closed or the hold released)
	CHECK_EQ(cuts[1], 0u);  // on: never
	CHECK(holds[1] >= 1u);
	CHECK(calls[0] == calls[1]); // what is drawn and written does not depend on the word
}

// A renderer table without drain_draws: the word asks as before, no crash.
void TestNoDrainHook() {
	Rig r(true, false, 1000, false);
	for (int i = 0; i < 3; i++) r.Draw();
	CHECK(r.back->SliceEnd() == FlushAnswer::Commit);
	CHECK_EQ(r.stage.asked, 1u);
}

// Word off: no drain_draws call anywhere in a mixed sequence (draws, labels, slice ends): off is today's calls exactly.
void TestOffNoDrain() {
	Rig r(false, true, 4);
	for (int round = 0; round < 4; round++) {
		for (int i = 0; i < 9; i++) r.Draw();
		for (uint32_t i = 0; i < 4; i++) r.Label(0x7000 + 8 * i, round);
		(void)r.back->SliceEnd();
	}
	CHECK_EQ(r.Drains(), size_t {0});
}

// Threads: a real stage thread records the queued draws (as psm's "psm draws" thread) and owns the pass; the recorder thread
// queues draws and ends slices. drain_draws waits until the stage has recorded everything queued. With the word every slice
// end after draws holds (the drained stage has its pass open); the stage closes its pass now and then by itself (other
// targets). Checked: no cut by a slice-end commit, and (under TSan) no race between the two threads.
struct ThreadedStage {
	std::mutex m; std::condition_variable cv;
	uint32_t queued = 0; bool pass = false; bool stop = false; uint64_t recorded = 0;
	std::atomic<uint32_t> cuts {0}, holds {0}, commits {0};
	void Loop() {
		std::unique_lock lk(m);
		for (;;) {
			cv.wait(lk, [&] { return stop || queued != 0; });
			if (queued == 0 && stop) return;
			queued--; pass = true; recorded++;
			if ((recorded % 37u) == 0) pass = false; // the next draw has other targets: the stage ends its pass
			cv.notify_all();
		}
	}
	void Queue() { { std::lock_guard lk(m); queued++; } cv.notify_all(); }
	void Drain() { std::unique_lock lk(m); cv.wait(lk, [&] { return queued == 0; }); }
	bool PassOpen() { std::lock_guard lk(m); return pass; }
	void Commit() { Drain(); std::lock_guard lk(m); if (pass) { cuts++; pass = false; } commits++; }
};
ThreadedStage* s_ts = nullptr;

void TestThreadedStage() {
	for (int w = 0; w < 2; w++) {
		Fake::State st; Fake::g = &st;
		ThreadedStage ts; s_ts = &ts;
		std::thread stage([&] { ts.Loop(); });
		Renderer rend = *Fake::Table();
		rend.draw_auto = [](uint64_t, const Regs&, const DrawAuto&) { s_ts->Queue(); };
		rend.drain_draws = [] { s_ts->Drain(); };
		rend.slice_end = [](bool idle) {
			if (s_ts->PassOpen() && !idle) { s_ts->holds++; return FlushAnswer::Hold; }
			s_ts->Commit(); return FlushAnswer::Commit;
		};
		Options o; o.gfx_slice_draws = 0; o.eop_flush_batch = 1000; o.idle_flush_draws = 0; o.slice_drain = w == 1;
		auto back = std::make_unique<Back>(&rend, Fake::PortsTable(), o);
		auto core = std::make_unique<EngineCore>(*back, CoreOptions {});
		back->SetDeps(core->AsDeps());
		back->BeginSubmission();
		uint32_t asked_in_pass = 0;
		std::thread recorder([&] {
			for (int round = 0; round < 400; round++) {
				const int n = 1 + round % 7;
				for (int i = 0; i < n; i++) { DrawAutoOp da; da.vertex_count = 3; da.instance_count = 1; (void)back->Execute(OpBuf::Make(OpKind::DrawAuto, da).View(), E()); }
				st.activity++;
				const auto a = back->SliceEnd();
				if (w == 1 && a == FlushAnswer::Hold) asked_in_pass++;
			}
		});
		recorder.join();
		{ std::lock_guard lk(ts.m); ts.stop = true; } ts.cv.notify_all();
		stage.join();
		if (w == 1) { CHECK_EQ(ts.cuts.load(), 0u); CHECK(asked_in_pass > 0u); }
		else CHECK(ts.cuts.load() + ts.holds.load() > 0u); // (off: timing decides; only that it ran)
		core.reset(); back.reset(); Fake::g = nullptr; s_ts = nullptr;
	}
}
} // namespace

int main() {
	TestOffCutsThePass();
	TestOnHoldsInPass();
	TestOnHonestCommit();
	TestIdleUnchanged();
	TestEopBatchThroughOps();
	TestNoDrainHook();
	TestOffNoDrain();
	TestThreadedStage();
	return Finish("cp_slice_drain_test");
}
