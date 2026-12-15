// SPDX-License-Identifier: GPL-2.0-only
// keel_cp front glue on the fake renderer: a parsed stream's renderer calls equal its op list; a failed wait blocks the slice and the
// retry neither repeats executed ops nor skips the rest; a full Start/Submit round trip through the scheduler.
#include "../check.h"
#include "fake_renderer.h"
#include "front_test_util.h"
#include "keel/cp.h"
#include "keel/cp/front_glue.h"
#include "keel/cp/shadow.h"
#include "keel/cp/stats.h"
#include <atomic>
#include <cstring>

#include <chrono>
#include <thread>

using namespace Keel::Cp;
using namespace Keel::Cp::ftest;

namespace {
struct Env {
	Fake::State                st;
	Config                     cfg;
	std::unique_ptr<back::Back> back;
	std::unique_ptr<back::EngineCore> core;
	glue::Runtime              rt;
	Env() {
		Fake::g = &st;
		cfg.mode = Mode::Keel;
		back::Options bo; bo.idle_flush_draws = 0; bo.gfx_slice_draws = 0;
		back = std::make_unique<back::Back>(Fake::Table(), Fake::PortsTable(), bo);
		back::CoreOptions co;
		core = std::make_unique<back::EngineCore>(*back, co);
		back->SetDeps(core->AsDeps());
		rt.back = back.get(); rt.core = core.get(); rt.renderer = Fake::Table(); rt.ports = Fake::PortsTable(); rt.config = &cfg;
		ResetFrontGlue();
	}
	~Env() { Fake::g = nullptr; }
};
std::vector<std::string> Calls(const Env& e, const char* prefix) { std::vector<std::string> v; for (auto& c : e.st.calls) if (c.rfind(prefix, 0) == 0) v.push_back(c); return v; }
sched::Submission Sub(const Words& w, uint64_t seq, uint32_t queue_id = 0) {
	sched::Submission s; s.kind = queue_id == 0 ? sched::Kind::Graphics : sched::Kind::Compute; s.queue_id = queue_id; s.queue = sched::QueueIndex(queue_id);
	s.addr = Addr(w.data()); s.dwords = static_cast<uint32_t>(w.size()); s.sequence = seq; return s;
}
} // namespace

static void CallsEqualOps() {
	Env e;
	Words w = SetCx(0x200, {2});
	Cat(w, DrawAuto(5)); Cat(w, DrawAuto(7));
	Cat(w, Words {Hdr(5, 0x15), 2, 3, 4, 1}); // DISPATCH_DIRECT 2 3 4 mode 1
	Cat(w, Words {Hdr(3, 0x2d), 9, 0});
	auto s = Sub(w, 1);
	const auto r = RunFrontSlice(s, e.rt);
	CHECK(r.end == sched::SliceEnd::Complete && r.progress);
	CHECK_EQ(Calls(e, "draw_auto").size(), 3u);
	CHECK_EQ(Calls(e, "dispatch").size(), 1u);
	// order: draw v=5, draw v=7, dispatch, draw v=9
	std::vector<std::string> order;
	for (auto& c : e.st.calls) if (c.rfind("draw_auto", 0) == 0 || c.rfind("dispatch", 0) == 0) order.push_back(c.substr(0, c.find(' ')) + (c.find(" v=") != std::string::npos ? c.substr(c.find(" v="), 4) : std::string()));
	CHECK(order.size() == 4 && order[0] == "draw_auto v=5" && order[1] == "draw_auto v=7" && order[2] == "dispatch" && order[3] == "draw_auto v=9");
	CHECK(e.st.slice_idle_asked.size() == 1); // slice_end once, after the slice made progress
}

static void BlockedWaitRetry() {
	Env e;
	uint32_t mem = 0; // the guest word the wait watches is in the FAKE guest memory (ports copy_out reads it)
	const uint64_t wait_addr = 0x7000;
	uint32_t zero = 0; Fake::Wr(wait_addr, &zero, 4);
	Words w = DrawAuto(1);
	Cat(w, Words {Hdr(7, 0x3C), 0x10u | 3u, static_cast<uint32_t>(wait_addr), 0, 1, 0xffffffffu, 0x10});
	Cat(w, DrawAuto(2));
	(void)mem;
	auto s = Sub(w, 2);
	auto r = RunFrontSlice(s, e.rt);
	CHECK(r.end == sched::SliceEnd::Blocked && r.progress);
	CHECK_EQ(Calls(e, "draw_auto").size(), 1u);
	r = RunFrontSlice(s, e.rt);                // still blocked, nothing repeated
	CHECK(r.end == sched::SliceEnd::Blocked);
	CHECK_EQ(Calls(e, "draw_auto").size(), 1u);
	uint32_t one = 1; Fake::Wr(wait_addr, &one, 4); // the game / another queue wrote it
	r = RunFrontSlice(s, e.rt);
	CHECK(r.end == sched::SliceEnd::Complete);
	CHECK_EQ(Calls(e, "draw_auto").size(), 2u);    // the draw after the wait ran once, the one before did not run again
}

static void StartThroughScheduler() {
	Fake::State fs; Fake::g = &fs;
	RegisterFront();
	Config cfg; cfg.mode = Mode::Keel; cfg.cp_seq = false;
	CHECK(Start(Fake::Table(), Fake::PortsTable(), cfg));
	static Words w;
	w = DrawAuto(3); Cat(w, DrawAuto(4));
	CHECK(Submit(0, Addr(w.data()), static_cast<uint32_t>(w.size()), 0) != 0);
	FrameEnd();
	Shutdown(); // finishes the admitted submission and joins the recorder; the fake's call list is read only after that (no race)
	size_t n = 0; for (auto& c : fs.calls) if (c.rfind("draw_auto", 0) == 0) n++;
	CHECK_EQ(n, 2u);
	glue::SetFront(nullptr);
	Fake::g = nullptr;
}

// KEEL_CP_STATS: the "KeelCp <n>f" line is printed every stats_every frame ends (it never was before 12-13: nothing called
// stats::ReportFrame). Negative control: word off, no line.
static std::atomic<int> g_stats_lines {0};
static std::atomic<bool> g_stats_shape {true};
static void StatsLineIsPrinted() {
	for (int word = 0; word < 2; word++) {
		Fake::State fs; Fake::g = &fs;
		RegisterFront();
		Config cfg; cfg.mode = Mode::Keel; cfg.cp_seq = false; cfg.stats = word == 1; cfg.stats_every = 4;
		g_stats_lines = 0;
		stats::SetReportSink([](const char* line) { g_stats_lines++; if (std::strncmp(line, "KeelCp ", 7) != 0) g_stats_shape = false; });
		CHECK(Start(Fake::Table(), Fake::PortsTable(), cfg));
		static Words w;
		w = DrawAuto(3);
		for (int f = 0; f < 9; f++) {
			CHECK(Submit(0, Addr(w.data()), static_cast<uint32_t>(w.size()), 0) != 0);
			FrameEnd();
		}
		Shutdown(); // runs what was posted, joins the recorder
		CHECK_EQ(g_stats_lines.load(), word == 1 ? 2 : 0); // frames 4 and 8
		CHECK(g_stats_shape.load());
		stats::SetReportSink(nullptr);
		glue::SetFront(nullptr);
		Fake::g = nullptr;
	}
}

// The shadow's own guest read must survive an indirect register list at an unreadable address (a crash in the first ASTRO shadow run).
static void ShadowSurvivesUnreadableIndirect() {
	RegisterFront();
	const auto factory = shadow::GetFrontRefFactory();
	CHECK(factory != nullptr);
	if (factory == nullptr) return;
	std::unique_ptr<shadow::FrontRef> ref(factory());
	Words w = {Hdr(5, 0x9F), 0x10, 0, 0, 2}; // SET_CONTEXT_REG_INDIRECT, 2 pairs at address 0x10 (unmapped)
	auto hc = std::make_unique<Libs::Graphics::HW::Context>(); auto hu = std::make_unique<Libs::Graphics::HW::UserConfig>(); auto hs = std::make_unique<Libs::Graphics::HW::Shader>();
	shadow::KeelFrontStart st; st.regs.ctx = hc.get(); st.regs.uc = hu.get(); st.regs.sh = hs.get(); st.commands = w.data(); st.dwords = static_cast<size_t>(w.size());
	ref->Begin(st);
	shadow::Tuple t; bool has_regs = false, race = false; shadow::RegsDigest rd; uint64_t dirty = 0;
	int steps = 0;
	while (steps < 8 && ref->Next(&t, &has_regs, &rd, &dirty, &race) == shadow::FrontRef::Step::Op) ++steps;
	CHECK(true); // reached here: no fault
}

static int g_reads = 0;
static bool FakeGuestRead(uint64_t, uint64_t size, void* dst) { ++g_reads; std::memset(dst, 0, size); return true; }
// KeelFrontStart::guest_read replaces the plain read (Kyty's resolver read in the live shadow).
static void ShadowUsesGivenReader() {
	RegisterFront();
	std::unique_ptr<shadow::FrontRef> ref(shadow::GetFrontRefFactory()());
	auto hc = std::make_unique<Libs::Graphics::HW::Context>(); auto hu = std::make_unique<Libs::Graphics::HW::UserConfig>(); auto hs = std::make_unique<Libs::Graphics::HW::Shader>();
	Words w = {Hdr(5, 0x9F), 0x10, 0, 0, 2};
	shadow::KeelFrontStart st; st.regs.ctx = hc.get(); st.regs.uc = hu.get(); st.regs.sh = hs.get(); st.commands = w.data(); st.dwords = w.size(); st.guest_read = &FakeGuestRead;
	ref->Begin(st);
	shadow::Tuple t; bool has_regs = false, race = false; shadow::RegsDigest rd; uint64_t dirty = 0;
	for (int i = 0; i < 8 && ref->Next(&t, &has_regs, &rd, &dirty, &race) == shadow::FrontRef::Step::Op; ++i) {}
	CHECK(g_reads >= 1);
}

// ---- guest bias (KEEL_CP=1 crashed at flip 0 in ASTRO: the submission's guest address was read as a host pointer) ----
// One block, two halves: the "guest-numbered" half holds DECOY streams, the bytes the game really wrote are `bias` higher (the host
// view). A front that forgets the bias parses the decoy (other draw counts) instead of faulting, so the test fails by value.
struct BiasedSpace {
	static constexpr size_t kHalfWords = 4096;
	std::vector<uint32_t> block = std::vector<uint32_t>(2 * kHalfWords, 0);
	uint64_t bias = kHalfWords * sizeof(uint32_t);
	size_t   used = 0;
	// Places `real` in the host view and `decoy` at the same guest-numbered spot; returns the GUEST address.
	uint64_t Put(const Words& real, const Words& decoy) {
		const size_t at = used; used += std::max(real.size(), decoy.size()) + 8;
		std::memcpy(&block[at], decoy.data(), decoy.size() * 4);
		std::memcpy(&block[kHalfWords + at], real.data(), real.size() * 4);
		return Addr(&block[at]);
	}
	BiasedSpace() { SetGuestBias(bias); }
	~BiasedSpace() { SetGuestBias(0); }
};
static std::vector<std::string> DrawCounts(const Env& e) {
	std::vector<std::string> v;
	for (auto& c : e.st.calls) if (c.rfind("draw_auto", 0) == 0 && c.find(" v=") != std::string::npos) v.push_back(c.substr(c.find(" v=") + 3, c.find(' ', c.find(" v=") + 1) - c.find(" v=") - 3));
	return v;
}
static sched::Submission SubAt(uint64_t guest_addr, uint32_t dwords, uint64_t seq, uint32_t queue_id = 0) {
	sched::Submission s; s.kind = queue_id == 0 ? sched::Kind::Graphics : sched::Kind::Compute; s.queue_id = queue_id; s.queue = sched::QueueIndex(queue_id);
	s.addr = guest_addr; s.dwords = dwords; s.sequence = seq; return s;
}

static void BiasDefaultIsZero() { CHECK_EQ(GuestBias(), 0u); }

static void RootBufferIsReadAtGuestPlusBias() {
	Env e;
	BiasedSpace sp;
	CHECK_EQ(GuestBias(), sp.bias);
	Words real = DrawAuto(5); Cat(real, DrawAuto(7));
	Words decoy = DrawAuto(91); Cat(decoy, DrawAuto(92));
	const uint64_t guest = sp.Put(real, decoy);
	auto s = SubAt(guest, static_cast<uint32_t>(real.size()), 11);
	const auto r = RunFrontSlice(s, e.rt);
	CHECK(r.end == sched::SliceEnd::Complete && r.progress);
	const auto d = DrawCounts(e);
	CHECK(d.size() == 2 && d[0] == "5" && d[1] == "7");
}

// INDIRECT_BUFFER callee and chain: the packet holds guest addresses; the callee bytes are at guest + bias too.
static void IndirectBufferIsReadAtGuestPlusBias() {
	Env e;
	BiasedSpace sp;
	const uint64_t callee = sp.Put(DrawAuto(21), DrawAuto(93));
	const uint64_t chain  = sp.Put(DrawAuto(23), DrawAuto(94));
	Words real = DrawAuto(20);
	Cat(real, Words {Hdr(4, 0x3F), static_cast<uint32_t>(callee), static_cast<uint32_t>(callee >> 32), 3u});
	Cat(real, DrawAuto(22));
	Cat(real, Words {Hdr(4, 0x3F), static_cast<uint32_t>(chain), static_cast<uint32_t>(chain >> 32), 3u | (1u << 20)});
	Words decoy(real.size(), 0x80000000u); // type-2 filler: a front without the bias draws nothing
	const uint64_t guest = sp.Put(real, decoy);
	auto s = SubAt(guest, static_cast<uint32_t>(real.size()), 12);
	const auto r = RunFrontSlice(s, e.rt);
	CHECK(r.end == sched::SliceEnd::Complete);
	const auto d = DrawCounts(e);
	CHECK(d.size() == 4 && d[0] == "20" && d[1] == "21" && d[2] == "22" && d[3] == "23");
}

// A compute queue's submission takes the same path (AgcDriverSubmitAcb).
static void ComputeQueueIsReadAtGuestPlusBias() {
	Env e;
	BiasedSpace sp;
	const Words real = {Hdr(5, 0x15), 2, 3, 4, 1};  // DISPATCH_DIRECT 2 3 4
	const Words decoy = {0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u, 0x80000000u};
	const uint64_t guest = sp.Put(real, decoy);
	auto s = SubAt(guest, static_cast<uint32_t>(real.size()), 13, 0x20);
	const auto r = RunFrontSlice(s, e.rt);
	CHECK(r.end == sched::SliceEnd::Complete);
	CHECK_EQ(Calls(e, "dispatch").size(), 1u);
}

// The whole path the game takes: Start, Submit(guest address) from another thread, the recorder thread parses at guest + bias.
// Lifetime: the buffer outlives Shutdown; Shutdown joins the recorder before the state goes (TSan: build with CPFLAGS=-fsanitize=thread).
static void SubmitThroughSchedulerWithBias() {
	Fake::State fs; Fake::g = &fs;
	static BiasedSpace* sp = new BiasedSpace(); // outlives the recorder thread
	RegisterFront();
	Config cfg; cfg.mode = Mode::Keel; cfg.cp_seq = false;
	CHECK(Start(Fake::Table(), Fake::PortsTable(), cfg));
	Words real = DrawAuto(31); Cat(real, DrawAuto(32)); Cat(real, DrawAuto(33));
	Words decoy(real.size(), 0x80000000u);
	const uint64_t guest = sp->Put(real, decoy);
	std::thread game([&] { CHECK(Submit(0, guest, static_cast<uint32_t>(real.size()), 0) != 0); FrameEnd(); });
	game.join();
	auto draws = [&] { size_t n = 0; for (auto& c : fs.calls) if (c.rfind("draw_auto", 0) == 0) n++; return n; };
	Shutdown(); // finishes what was admitted, then joins the recorder (fs.calls is only read after the join: no race with it)
	CHECK_EQ(draws(), 3u);
	CHECK(!Running());
	CHECK_EQ(Submit(0, guest, static_cast<uint32_t>(real.size()), 0), 0u); // after Shutdown: refused, nothing touched
	glue::SetFront(nullptr);
	SetGuestBias(0);
	Fake::g = nullptr;
}

// The shadow's reference front (KEEL_CP=2) gets a HOST root pointer from Kyty, but the callee address inside the packet is a guest one.
static void ShadowIndirectBufferUsesBias() {
	BiasedSpace sp;
	RegisterFront();
	std::unique_ptr<shadow::FrontRef> ref(shadow::GetFrontRefFactory()());
	const uint64_t callee = sp.Put(DrawAuto(41), DrawAuto(95));
	Words w = {Hdr(4, 0x3F), static_cast<uint32_t>(callee), static_cast<uint32_t>(callee >> 32), 3u};
	auto hc = std::make_unique<Libs::Graphics::HW::Context>(); auto hu = std::make_unique<Libs::Graphics::HW::UserConfig>(); auto hs = std::make_unique<Libs::Graphics::HW::Shader>();
	shadow::KeelFrontStart st; st.regs.ctx = hc.get(); st.regs.uc = hu.get(); st.regs.sh = hs.get(); st.commands = w.data(); st.dwords = w.size(); st.guest_read = &FakeGuestRead;
	ref->Begin(st);
	shadow::Tuple t; bool has_regs = false, race = false; shadow::RegsDigest rd; uint64_t dirty = 0;
	std::vector<uint32_t> counts;
	for (int i = 0; i < 8 && ref->Next(&t, &has_regs, &rd, &dirty, &race) == shadow::FrontRef::Step::Op; ++i) {
		if (t.kind == OpKind::DrawAuto) { DrawAutoOp op {}; std::memcpy(&op, t.payload, sizeof op); counts.push_back(op.vertex_count); }
	}
	CHECK(counts.size() == 1 && counts[0] == 41u);
	glue::SetFront(nullptr);
}

// KEEL_CP_FRAME_TICK: the tick a finished submission notes for FrameEnd. Off: the open tick. On: the renderer's newest tick
// with recorded work (here: the one before the open tick, as after a slice end that committed).
static uint64_t g_recorded_calls = 0;
static void FrameTickWord() {
	Words w = DrawAuto(5);
	for (int word = 0; word < 2; word++) {
		for (int hook = 0; hook < 2; hook++) {
			Env e;
			e.cfg.frame_tick = word == 1;
			e.st.tick = 9;
			Keel::Renderer rend = *Fake::Table();
			g_recorded_calls = 0;
			if (hook == 1) rend.recorded_tick = [] { g_recorded_calls++; return Fake::g->tick - 1; };
			e.rt.renderer = &rend;
			CHECK_EQ(CompletedTick(e.rt), uint64_t {word == 1 && hook == 1 ? 8u : 9u});
			auto s = Sub(w, 1);
			const auto r = RunFrontSlice(s, e.rt);
			CHECK(r.end == sched::SliceEnd::Complete);
			CHECK_EQ(r.tick, uint64_t {word == 1 && hook == 1 ? 8u : 9u}); // (the fake's slice end commits nothing: the tick stays 9)
			CHECK(word == 1 && hook == 1 ? g_recorded_calls == 2 : g_recorded_calls == 0); // off: the renderer is not asked
			CHECK_EQ(Calls(e, "draw_auto").size(), 1u);
		}
	}
	glue::Runtime none;
	CHECK_EQ(CompletedTick(none), uint64_t {0});
}

// KEEL_CP_CALLEE_COPY's question "does uncompleted GPU work own the callee?" costs one renderer call per INDIRECT_BUFFER. A renderer
// that hands out its two counters (render.h ABI 7) is not called while no uncompleted tick writes guest memory; it is called (and
// believed) as soon as one does. Negative control: without the counters every callee asks.
static uint64_t g_owes_calls = 0;
static bool     g_owes_answer = false;
static void GpuWrittenFastPath() {
	Words callee = DrawAuto(7);
	Words w = {Hdr(4, 0x3F), static_cast<uint32_t>(Addr(callee.data())), static_cast<uint32_t>(Addr(callee.data()) >> 32), static_cast<uint32_t>(callee.size())};
	Cat(w, DrawAuto(1));
	std::atomic<uint64_t> newest {0}, done {0};
	struct Case { bool words; uint64_t newest, done; bool owed; uint64_t calls; };
	const Case cases[] = {
	    {false, 0, 0, false, 1}, // no counters: asked
	    {true, 0, 0, false, 0},  // nothing ever written: not asked
	    {true, 5, 5, false, 0},  // the newest writing tick completed: not asked
	    {true, 5, 9, true, 0},   // ... whatever the renderer would say (it is not asked)
	    {true, 6, 5, false, 1},  // a writing tick is not completed: asked
	    {true, 6, 5, true, 1},   // ... and believed: the callee is read in order
	};
	uint64_t seq = 40;
	for (const Case& c : cases) {
		Env e;
		Keel::Renderer rend = *Fake::Table();
		g_owes_calls = 0; g_owes_answer = c.owed;
		rend.is_gpu_written = [](uint64_t, uint64_t) { g_owes_calls++; return g_owes_answer; };
		newest = c.newest; done = c.done;
		if (c.words) { rend.gpu_written_newest = &newest; rend.gpu_done_tick = &done; }
		CHECK_EQ(rend.NothingGpuWritten(), c.words && c.newest <= c.done);
		back::Options bo; bo.idle_flush_draws = 0; bo.gfx_slice_draws = 0;
		e.back = std::make_unique<back::Back>(&rend, Fake::PortsTable(), bo);
		back::CoreOptions co;
		e.core = std::make_unique<back::EngineCore>(*e.back, co);
		e.back->SetDeps(e.core->AsDeps());
		e.rt.back = e.back.get(); e.rt.core = e.core.get(); e.rt.renderer = &rend;
		ResetFrontGlue();
		Fake::Wr(Addr(callee.data()), callee.data(), callee.size() * 4u); // what the ordered read answers (the fake guest memory)
		auto s = Sub(w, seq++);
		const auto r = RunFrontSlice(s, e.rt);
		CHECK(r.end == sched::SliceEnd::Complete);
		CHECK_EQ(g_owes_calls, c.calls);
		CHECK_EQ(Calls(e, "draw_auto").size(), 2u); // the callee's draw and the caller's, either way
		const bool read_in_order = !Calls(e, "on_cpu_read").empty();
		CHECK_EQ(read_in_order, c.calls == 1 && c.owed); // the ordered read only when the renderer was asked and said "owed"
		ResetFrontGlue(); // (the per-queue front holds this case's back)
	}
}

// rcreview 12-15: NothingGpuWritten reads done before newest. Pending write at 5 (done 4); between the two reads it completes (done 5)
// and another thread marks a write at 6. The answer must be "written" (6 pending); newest-then-done read 5 <= 5: "nothing".
static std::atomic<uint64_t> g_nw_newest {0}, g_nw_done {0};
void NothingWrittenReadOrder() {
	Keel::Renderer r {};
	r.gpu_written_newest = &g_nw_newest;
	r.gpu_done_tick      = &g_nw_done;
	g_nw_newest = 5; g_nw_done = 4;
	CHECK(!r.NothingGpuWrittenWith(+[] { g_nw_done = 5; g_nw_newest = 6; }));
	g_nw_newest = 5; g_nw_done = 4;
	CHECK(!r.NothingGpuWrittenWith(+[] { g_nw_done = 5; }));  // done advanced past the old newest only: still answers from the first read
	g_nw_newest = 5; g_nw_done = 5;
	CHECK(r.NothingGpuWrittenWith(nullptr));
	CHECK(r.NothingGpuWritten());
}

// Rayman TNT1 rc 65 (keel_ry1, 12-13): a submission ended with draws still queued for the renderer's draw stage; the tick noted for
// FrameEnd was the open one; the stage committed that tick on its own (a pass commit) and recorded the rest of the queue into the
// next; FrameEnd saw its tick complete and returned; the game took the frame's memory back; the stage read a shader program out
// of it. The fake models the stage: draws are queued, the queue is recorded only when the recording thread asks (recorded_tick,
// as psm's RecordedTick -> DrainQueuedDraws), and recording them here commits the open tick first.
static int      g_stage_queued = 0;
static uint64_t g_stage_last_recorded_in = 0;
static void FrameEndCoversQueuedDraws() {
	Words w = DrawAuto(5);
	Cat(w, DrawAuto(6));
	for (int word = 1; word >= 0; word--) {
		Env e;
		CHECK(e.cfg.frame_tick); // the default
		e.cfg.frame_tick = word == 1;
		e.st.tick = 9;
		Keel::Renderer rend = *Fake::Table();
		g_stage_queued = 0; g_stage_last_recorded_in = 0;
		rend.draw_auto = [](uint64_t, const Keel::Regs&, const Keel::DrawAuto&) { g_stage_queued++; }; // queued, not recorded
		rend.recorded_tick = [] {
			if (g_stage_queued != 0) { // the stage: commits the open tick (pass commit), records what is queued into the next
				Fake::g->tick++;
				g_stage_last_recorded_in = Fake::g->tick;
				g_stage_queued = 0;
			}
			return Fake::g->tick;
		};
		back::Options bo; bo.idle_flush_draws = 0; bo.gfx_slice_draws = 0;
		e.back = std::make_unique<back::Back>(&rend, Fake::PortsTable(), bo);
		back::CoreOptions co;
		e.core = std::make_unique<back::EngineCore>(*e.back, co);
		e.back->SetDeps(e.core->AsDeps());
		e.rt.back = e.back.get(); e.rt.core = e.core.get(); e.rt.renderer = &rend;
		ResetFrontGlue();
		auto s = Sub(w, 70 + static_cast<uint64_t>(word));
		const auto r = RunFrontSlice(s, e.rt);
		CHECK(r.end == sched::SliceEnd::Complete);
		if (word == 1) {
			CHECK_EQ(g_stage_queued, 0);                  // every draw of the submission is recorded when it completes
			CHECK_EQ(r.tick, g_stage_last_recorded_in);   // ... in a tick the frame end waits for
			CHECK_EQ(r.tick, uint64_t {10});
		} else { // negative control (the bug): the open tick is noted, the draws are still queued behind it
			CHECK_EQ(g_stage_queued, 2);
			CHECK_EQ(r.tick, uint64_t {9});
		}
		ResetFrontGlue();
	}
}

int main() {
	FrameEndCoversQueuedDraws();
	GpuWrittenFastPath();
	NothingWrittenReadOrder();
	FrameTickWord();
	BiasDefaultIsZero();
	RootBufferIsReadAtGuestPlusBias();
	IndirectBufferIsReadAtGuestPlusBias();
	ComputeQueueIsReadAtGuestPlusBias();
	ShadowIndirectBufferUsesBias();
	SubmitThroughSchedulerWithBias();
	BiasDefaultIsZero();
	ShadowUsesGivenReader();
	ShadowSurvivesUnreadableIndirect();
	CallsEqualOps();
	BlockedWaitRetry();
	StartThroughScheduler();
	StatsLineIsPrinted();
	return Finish("cp_front_glue_test");
}
