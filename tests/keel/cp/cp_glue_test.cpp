// SPDX-License-Identifier: GPL-2.0-only
// cp.cpp glue: Start refuses without a front or incomplete renderer/ports (the process stays on Kyty's CP), runs a registered
// front's slices, Submit/FrameEnd/Post reach the scheduler, Shutdown is safe twice. Owner: lead. Fake renderer: fake_renderer.h.
#include "../check.h"
#include "keel/cp.h"
#include "keel/cp/cp_glue.h"
#include "keel/cp/back_ports.h"
#include "fake_renderer.h"

#include <atomic>
#include <chrono>

static std::atomic<int> g_slices {0};
static Keel::Cp::sched::SliceResult Slice(void*, Keel::Cp::sched::Submission&, Keel::Cp::glue::Runtime& rt) {
	g_slices++;
	CHECK(rt.back != nullptr && rt.sched != nullptr && rt.core != nullptr);
	return {Keel::Cp::sched::SliceEnd::Complete, true, 0};
}

static std::atomic<int> g_lead_slices {0};
static Keel::Cp::sched::SliceResult LeadSlice(void*, Keel::Cp::sched::Submission&, Keel::Cp::glue::Runtime& rt) {
	// two flushes 5 ms apart with a 1 ms lead bound: the second flush must wait for the tick of the first (via wait_tick)
	rt.back->MaybeFlush(Keel::FlushCause::Other, true);
	usleep(5000);
	rt.back->MaybeFlush(Keel::FlushCause::Other, true);
	(void)Keel::Cp::glue::EndSlice(rt, true);
	g_lead_slices++;
	return {Keel::Cp::sched::SliceEnd::Complete, true, 0};
}

int main() {
	using namespace Keel::Cp;
	Config cfg; cfg.mode = Mode::Keel;
	CHECK(!Running());
	CHECK_EQ(Submit(0, 0x1000, 8, 0), 0ull);   // not started: nothing admitted
	CHECK(!Start(nullptr, nullptr, cfg));      // null renderer/ports
	CHECK(!Start(nullptr, nullptr, Config{}));  // mode Kyty
	{ Config sh; sh.mode = Mode::Shadow; CHECK(!Start(nullptr, nullptr, sh)); }
	Shutdown(); Shutdown();                    // safe without Start
	CHECK(!Running());
	// With a front registered, Start brings the threads up and Submit reaches run_slice.
	Fake::State fs; Fake::g = &fs;
	const Keel::Renderer* r = Fake::Table(); const Ports* pt = Fake::PortsTable();
	CHECK(!Start(r, pt, cfg));                  // no front registered: stays on Kyty
	glue::Front front; front.run_slice = &Slice;
	glue::SetFront(&front);
	cfg.cp_seq = false; // recorder parses directly: no parser thread
	CHECK(Start(r, pt, cfg));
	CHECK(Running());
	CHECK(Start(r, pt, cfg)); // idempotent
	CHECK(Submit(0, 0x1000, 8, 0) != 0);
	CHECK(Submit(0x20, 0x2000, 8, 0) != 0);
	CHECK(Submit(0x99, 0x2000, 8, 0) == 0);    // bad queue id: nothing admitted
	FrameEnd();
	for (int i = 0; i < 2000 && g_slices.load() < 2; i++) usleep(1000);
	CHECK(g_slices.load() >= 2);
	char buf[256]; CHECK(FormatStats(buf, sizeof buf) >= 0);
	Shutdown(); Shutdown();
	CHECK(!Running());
	glue::SetFront(nullptr);

	// Lead bound (KYTY_CP_LEAD_MAX_MS) and EndSlice are wired: a flush hook runs the bound after every flush.
	{
		Fake::State fs2; Fake::g = &fs2; fs2.schedule = Fake::Schedule::NLate; fs2.late = 10; // ticks stay unfinished: the bound must wait
		glue::Front lf; lf.run_slice = &LeadSlice; glue::SetFront(&lf);
		Config lc; lc.mode = Mode::Keel; lc.cp_seq = false; lc.lead_max_ms = 1;
		static Keel::Cp::Ports realclock; realclock = *Fake::PortsTable(); // the fake clock is constant; the bound needs time to pass
		realclock.now_ns = [] { return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count()); };
		static Keel::Renderer bounded; bounded = *Fake::Table(); // ABI 4: a bounded wait is used when the renderer has one
		bounded.wait_tick_for = [](uint64_t, uint64_t) { Fake::g->timing.push_back("wait_tick_for"); return true; };
		CHECK(Start(&bounded, &realclock, lc));
		CHECK(Submit(0, 0x3000, 8, 0) != 0);
		for (int i = 0; i < 2000 && g_lead_slices.load() < 1; i++) usleep(1000);
		CHECK(g_lead_slices.load() >= 1);
		int waits = 0; for (const auto& t : fs2.timing) if (t == "wait_tick_for") waits++;
		for (const auto& t : fs2.timing) CHECK(t != "wait_tick"); // the unbounded wait is not used
		CHECK(waits >= 1);
		Shutdown();
		glue::SetFront(nullptr);
	}
	// keelreview 12-13: a label completion the renderer still holds at Shutdown runs after it without touching freed memory
	// (run under ASan: CPFLAGS=-fsanitize=address; the old Shutdown deleted the EngineCore the completion points at).
	{
		Fake::State fs3; Fake::g = &fs3; fs3.schedule = Fake::Schedule::NLate; fs3.late = 100; // nothing completes on its own
		static std::atomic<int> labels {0};
		glue::Front lf; lf.run_slice = [](void*, sched::Submission&, glue::Runtime& rt) -> sched::SliceResult {
			back::LabelWrite w; w.dst = 0x7000; w.value = 0x77; w.bytes = 4; w.tick = 1;
			if (rt.core->Write(*rt.back, w)) labels++;
			return {sched::SliceEnd::Complete, true, 0};
		};
		glue::SetFront(&lf);
		Config lc; lc.mode = Mode::Keel; lc.cp_seq = false;
		CHECK(Start(Fake::Table(), Fake::PortsTable(), lc));
		CHECK(Submit(0, 0x4000, 8, 0) != 0);
		for (int i = 0; i < 2000 && labels.load() < 1; i++) usleep(1000);
		CHECK_EQ(labels.load(), 1);
		Shutdown();
		CHECK(!Running());
		Fake::CompleteAll(); // the renderer runs what it held: the label lands
		CHECK_EQ(Fake::Rd(0x7000, 4), uint64_t {0x77});
		glue::SetFront(nullptr);
	}
	return Finish("cp_glue_test");
}
