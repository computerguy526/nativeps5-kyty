// SPDX-License-Identifier: GPL-2.0-only
// keel_cp front glue on the fake renderer: a parsed stream's renderer calls equal its op list; a failed wait blocks the slice and the
// retry neither repeats executed ops nor skips the rest; a full Start/Submit round trip through the scheduler.
#include "../check.h"
#include "fake_renderer.h"
#include "front_test_util.h"
#include "keel/cp.h"
#include "keel/cp/front_glue.h"
#include "keel/cp/shadow.h"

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
	for (int i = 0; i < 3000; i++) {
		size_t n = 0; for (auto& c : fs.calls) if (c.rfind("draw_auto", 0) == 0) n++;
		if (n >= 2) break;
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
	size_t n = 0; for (auto& c : fs.calls) if (c.rfind("draw_auto", 0) == 0) n++;
	CHECK_EQ(n, 2u);
	Shutdown();
	glue::SetFront(nullptr);
	Fake::g = nullptr;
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

int main() {
	ShadowUsesGivenReader();
	ShadowSurvivesUnreadableIndirect();
	CallsEqualOps();
	BlockedWaitRetry();
	StartThroughScheduler();
	return Finish("cp_front_glue_test");
}
