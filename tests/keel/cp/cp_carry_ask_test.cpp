// SPDX-License-Identifier: GPL-2.0-only
// KEEL_CP_CARRY_ASK (keeldrain 12-14): a graphics submission that ended inside a pass leaves its recording "carried". When
// something must end the carry (a compute queue's first slice, an idle or blocked recorder), Kyty's FlushCarry submits through
// CommandScheduler::Flush, i.e. the slice rule with the pass still open (usually Hold), and only while the carried tick is the
// open one (SubmitDefer::CarryPending). Off: Back::FlushCarry ends the pass and forces a commit (byte-identical to before).
// Synthetic only.
#include <algorithm>
#include <memory>
#include <string>

#include "../check.h"
#include "fake_renderer.h"
#include "keel/cp.h"
#include "keel/cp/back.h"
#include "keel/cp/stats.h"

using namespace Keel;
using namespace Keel::Cp;
using namespace Keel::Cp::back;

namespace {
size_t Count(const Fake::State& st, const char* prefix) {
	return static_cast<size_t>(std::count_if(st.timing.begin(), st.timing.end(), [&](const std::string& t) { return t.rfind(prefix, 0) == 0; }));
}
uint64_t Ctr(stats::Ctr c) { return stats::Global().Get(c); }

struct Rig {
	Fake::State st;
	Renderer rend;
	bool pass = false;
	uint64_t serial = 0;
	StreamLink link;
	std::unique_ptr<Back> back;
	int ended = 0;
	static Rig* cur;
	explicit Rig(bool ask) {
		Fake::g = &st; cur = this;
		rend = *Fake::Table();
		rend.end_rendering = [] { cur->ended++; cur->pass = false; };
		Options o; o.idle_flush_draws = 0; o.gfx_slice_draws = 0; o.carry_ask = ask;
		back = std::make_unique<Back>(&rend, Fake::PortsTable(), o);
		link.tick = &st.link_tick; link.gpu_tick = &st.gpu_tick; link.pass_open = &pass; link.pass_serial = &serial;
		back->SetLink(&link);
	}
	~Rig() { back.reset(); Fake::g = nullptr; cur = nullptr; }
	void SubmitEndingInPass() { back->BeginSubmission(); pass = true; back->EndSubmission(); }
};
Rig* Rig::cur = nullptr;

// Off: the carry ends the pass and forces a commit, whatever the renderer would answer.
void TestOffForces() {
	Rig r(false);
	r.st.slice_answer = FlushAnswer::Hold;
	r.SubmitEndingInPass();
	CHECK(r.back->CarryPending());
	r.back->FlushCarry();
	CHECK_EQ(Count(r.st, "flush force"), size_t {1});
	CHECK_EQ(r.ended, 1);
	CHECK(r.st.slice_idle_asked.empty());
	CHECK(!r.back->CarryPending());
}

// Off: a commit made since (the renderer's own) does not end the carry; the forced commit still comes (the old behaviour).
void TestOffStaleStillForces() {
	Rig r(false);
	r.SubmitEndingInPass();
	r.st.tick++; r.st.link_tick = r.st.tick; // someone committed
	CHECK(r.back->CarryPending());
	r.back->FlushCarry();
	CHECK_EQ(Count(r.st, "flush force"), size_t {1});
}

// On: the slice rule is asked with the pass open; Hold commits nothing, keeps the pass and the carry (asked again later).
void TestOnHold() {
	Rig r(true);
	r.st.slice_answer = FlushAnswer::Hold;
	const uint64_t asks = Ctr(stats::Ctr::CarryAsks);
	r.SubmitEndingInPass();
	r.back->FlushCarry();
	CHECK_EQ(r.st.flushes, uint64_t {0});
	CHECK_EQ(r.ended, 0);
	CHECK(r.pass);
	CHECK_EQ(r.st.slice_idle_asked.size(), size_t {1});
	CHECK(!r.st.slice_idle_asked[0]); // first question: not idle
	CHECK(r.back->HeldFlushPending());
	CHECK(r.back->CarryPending());
	CHECK_EQ(Ctr(stats::Ctr::CarryAsks), asks + 1);
	// Asked again with nothing recorded since: idle (HoldTracker), and the renderer commits.
	r.st.slice_answer = FlushAnswer::Commit;
	r.back->FlushCarry();
	CHECK_EQ(r.st.slice_idle_asked.size(), size_t {2});
	CHECK(r.st.slice_idle_asked[1]);
	CHECK_EQ(Count(r.st, "flush force"), size_t {0}); // the renderer's slice rule commits by itself (psm SliceEnd)
	CHECK(!r.back->CarryPending());
}

// On: Commit answer (the renderer's slice rule commits by itself) -> no forced commit from the back, carry gone.
void TestOnCommit() {
	Rig r(true);
	r.SubmitEndingInPass();
	r.back->FlushCarry();
	CHECK_EQ(r.st.slice_idle_asked.size(), size_t {1});
	CHECK_EQ(Count(r.st, "flush force"), size_t {0});
	CHECK(!r.back->CarryPending());
	r.back->FlushCarry(); // nothing left
	CHECK_EQ(r.st.slice_idle_asked.size(), size_t {1});
	CHECK_EQ(r.st.flushes, uint64_t {0});
}

// On: Wait answer -> nothing committed, the carry stays (the recorder asks again; psm runs on or waits for progress).
void TestOnWait() {
	Rig r(true);
	r.st.slice_answer = FlushAnswer::Wait;
	r.SubmitEndingInPass();
	r.back->FlushCarry();
	CHECK_EQ(r.st.flushes, uint64_t {0});
	CHECK(r.back->CarryPending());
	CHECK(!r.back->HeldFlushPending());
}

// On: a commit since the carry began (any cause) took the recording: not pending, nothing asked, nothing committed.
void TestOnStale() {
	Rig r(true);
	const uint64_t stale = Ctr(stats::Ctr::CarryStale);
	r.SubmitEndingInPass();
	CHECK(r.back->CarryPending());
	r.st.tick++; r.st.link_tick = r.st.tick;
	CHECK(!r.back->CarryPending());
	r.back->FlushCarry();
	CHECK_EQ(r.st.flushes, uint64_t {0});
	CHECK(r.st.slice_idle_asked.empty());
	CHECK_EQ(Ctr(stats::Ctr::CarryStale), stale + 1);
	CHECK(!r.back->CarryPending());
}

// Both: a submission that ends outside a pass carries nothing.
void TestNoPassNoCarry(bool ask) {
	Rig r(ask);
	r.back->BeginSubmission(); r.back->EndSubmission();
	CHECK(!r.back->CarryPending());
	r.back->FlushCarry();
	CHECK_EQ(r.st.flushes, uint64_t {0});
	CHECK(r.st.slice_idle_asked.empty());
}

// Both: a slice-end Commit clears the carry (unchanged path).
void TestSliceCommitClears(bool ask) {
	Rig r(ask);
	r.SubmitEndingInPass();
	(void)r.back->SliceEnd();
	CHECK(!r.back->CarryPending());
}

const char* GetOff(const char* n) { return std::string(n) == "KEEL_CP" ? "1" : nullptr; }
const char* GetOn(const char* n) { const std::string k(n); return (k == "KEEL_CP" || k == "KEEL_CP_CARRY_ASK") ? "1" : nullptr; }
void ConfigWord() {
	const auto off = Keel::Cp::ConfigFromGetter(&GetOff);
	CHECK(!off.carry_ask);
	const auto on = Keel::Cp::ConfigFromGetter(&GetOn);
	CHECK(on.carry_ask);
	CHECK(Options::From(on).carry_ask);
	CHECK(!Options::From(off).carry_ask);
}
} // namespace

int main() {
	TestOffForces();
	TestOffStaleStillForces();
	TestOnHold();
	TestOnCommit();
	TestOnWait();
	TestOnStale();
	TestNoPassNoCarry(false);
	TestNoPassNoCarry(true);
	TestSliceCommitClears(false);
	TestSliceCommitClears(true);
	ConfigWord();
	return Finish("cp_carry_ask_test");
}
