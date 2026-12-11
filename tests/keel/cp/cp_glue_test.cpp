// SPDX-License-Identifier: GPL-2.0-only
// cp.cpp glue: Start refuses without a front or incomplete renderer/ports (the process stays on Kyty's CP), runs a registered
// front's slices, Submit/FrameEnd/Post reach the scheduler, Shutdown is safe twice. Owner: lead. Fake renderer: fake_renderer.h.
#include "../check.h"
#include "keel/cp.h"
#include "keel/cp/cp_glue.h"
#include "fake_renderer.h"

#include <atomic>

static std::atomic<int> g_slices {0};
static Keel::Cp::sched::SliceResult Slice(void*, Keel::Cp::sched::Submission&, Keel::Cp::glue::Runtime& rt) {
	g_slices++;
	CHECK(rt.back != nullptr && rt.sched != nullptr && rt.core != nullptr);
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
	return Finish("cp_glue_test");
}
