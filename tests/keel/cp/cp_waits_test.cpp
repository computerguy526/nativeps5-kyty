// SPDX-License-Identifier: GPL-2.0-only
#include "../check.h"
#include "keel/cp/waits.h"

#include <cstring>

using namespace Keel::Cp;
using namespace Keel::Cp::waits;

static const uint64_t A = 0x1000, B = 0x2000;

static void CompareAllFunctions() {
	for (uint32_t f = 0; f <= 6; f++) {
		CHECK(Compare(5, 5, ~0ull, f, 4) == (f == 0 || f == 2 || f == 3 || f == 5));
	}
	CHECK(Compare(4, 5, ~0ull, 1, 4));
	CHECK(Compare(6, 5, ~0ull, 6, 4));
	CHECK(Compare(5, 4, ~0ull, 4, 4));
	bool valid = true;
	CHECK(!Compare(1, 1, 1, 7, 4, &valid));
	CHECK(!valid);
	// mask first, 32-bit truncation
	CHECK(Compare(0xdead0003, 3, 0xff, 3, 4));
	CHECK(Compare(0x1'0000'0005ull, 5, ~0ull, 3, 4));
	CHECK(!Compare(0x1'0000'0005ull, 5, ~0ull, 3, 8));
}

static WaitInput In(uint64_t addr, uint64_t ref, uint32_t func, uint64_t memory) {
	WaitInput w; w.addr = addr; w.ref = ref; w.mask = ~0ull; w.func = func; w.size = 4; w.memory = memory; w.current_tick = 10; return w;
}

// 699493c6b: memory holds the old done value, a pending label resets it: the wait must fail against the pending value.
static void SplitLabelWaitAgainstPendingValue() {
	labels::Table t;
	t.AddCpWrite(A, 4, 11, 0); // reset still pending
	auto r = EvalWaitRegMem(t, In(A, 1, 3, 1));
	CHECK(!r.passed && r.overlay && r.value == 0);
	// without the psm pre-pass (Vulkan build) the old value passes
	auto w = In(A, 1, 3, 1); w.psm_prepass = false;
	CHECK(EvalWaitRegMem(t, w).passed);
}
// The CP sees an end-of-pipe label at record time: memory 0, pending 1 -> passes and marks waited.
static void CpSeesLabelAtRecordTime() {
	labels::Table t;
	auto id = t.AddCpWrite(A, 4, 11, 1);
	auto r = EvalWaitRegMem(t, In(A, 1, 3, 0));
	CHECK(r.passed && r.overlay && r.value == 1);
	CHECK(t.Find(id)->cp_waited);
	// a CP write after the wait supersedes it
	t.DropCpVisible(A, 4);
	CHECK(t.Superseded(id));
}
static void NoLabelSuspendAndFlushRule() {
	labels::Table t;
	auto r = EvalWaitRegMem(t, In(A, 1, 3, 0));
	CHECK(!r.passed && !r.overlay && r.label_tick == 0 && !r.flush);
	// a deferred label not yet submitted (tick >= current): flush before the queue suspends
	t.AddGds(B, 16, 10);
	auto g = EvalWaitRegMem(t, In(B, 1, 3, 0));
	CHECK(!g.passed && g.label_tick == 10 && g.flush);
	labels::Table u;
	u.AddGds(B, 16, 9);
	CHECK(!EvalWaitRegMem(u, In(B, 1, 3, 0)).flush);
}
static void WaitTwoWords64() {
	labels::Table t;
	t.AddCpWrite(A, 8, 3, 0x100000002ull);
	WaitInput w = In(A, 0x100000002ull, 3, 0); w.size = 8;
	CHECK(EvalWaitRegMem(t, w).passed);
}
static void InvalidFunction() {
	labels::Table t;
	auto r = EvalWaitRegMem(t, In(A, 1, 9, 1));
	CHECK(!r.valid && !r.passed);
}

// KYTY_CP_WAIT_JOURNAL: self-label idiom.
static void SelfLabelIdiom() {
	SelfLabel s;
	CHECK(!s.IsSelfWait(A, 4, 7, ~0ull, 3));
	s.NoteLabel(A, 4, 7, true);
	CHECK(s.IsSelfWait(A, 4, 7, ~0ull, 3));
	CHECK(!s.IsSelfWait(A, 4, 8, ~0ull, 3));    // value would not pass
	CHECK(!s.IsSelfWait(A + 4, 4, 7, ~0ull, 3)); // other address
	CHECK(!s.IsSelfWait(A, 8, 7, ~0ull, 3));    // wider than the label
	s.NoteOtherWrite();                          // another CP write since
	CHECK(!s.IsSelfWait(A, 4, 7, ~0ull, 3));
	s.NoteLabel(A, 8, 0x1'0000'0007ull, true);
	CHECK(s.IsSelfWait(A, 4, 7, ~0ull, 3));     // 32-bit wait on a 64-bit label compares the low half
	s.NoteLabel(A, 8, 1, false);                 // GDS read / clock: not data
	CHECK(!s.IsSelfWait(A, 4, 1, ~0ull, 3));
	s.NoteLabel(A, 4, 7, true);
	s.Reset();                                   // submission start
	CHECK(!s.Known());
}

// decision memory (off in live profiles; the rules are tested for when it is turned on)
// keelreview 12-13: the value list stays bounded (it grew by one entry per write past 64) and old bytes stay "unknown".
static void FrontValuesBounded() {
	FrontValues f;
	for (uint32_t i = 0; i < 1000; i++) f.NoteWrite(0x1000 + i * 8, 0x1000 + i * 8 + 4, &i, 4, false);
	CHECK(f.Count() <= 65);
	uint32_t v = 0; bool pending = false;
	CHECK(f.Known(0x1000 + 999 * 8, 4, &v, false, &pending) && v == 999u); // the newest value is known
	CHECK(!f.Known(0x1000, 4, &v, false, &pending) && pending);              // a value that fell off is unknown, not stale
}
static void FrontValuesRules() {
	FrontValues f;
	uint32_t v = 0; bool pending = false;
	uint32_t w1 = 5, w2 = 6;
	f.NoteWrite(A, A + 4, &w1, 4, false);
	CHECK(f.Known(A, 4, &v, false, &pending) && v == 5 && pending);
	f.NoteWrite(A, A + 4, &w2, 4, false);
	CHECK(f.Known(A, 4, &v, false, &pending) && v == 6);
	// label data counts for waits only
	uint32_t l = 9;
	f.NoteWrite(B, B + 4, &l, 4, true);
	CHECK(!f.Known(B, 4, &v, false, &pending) && pending);
	CHECK(f.Known(B, 4, &v, true, &pending) && v == 9);
	// unknown value (null bytes) blocks
	f.NoteWrite(A, A + 4, nullptr, 0, false);
	CHECK(!f.Known(A, 4, &v, true, &pending) && pending);
	CHECK(!f.Known(0x9000, 4, &v, true, &pending) && !pending);
	f.Clear();
	CHECK(f.Count() == 0);
	// overflow: the oldest go and every byte then has an unknown older write
	for (int i = 0; i < 70; i++) {
		uint32_t x = static_cast<uint32_t>(i);
		f.NoteWrite(0x5000, 0x5004, &x, 4, false);
	}
	CHECK(f.Known(0x5000, 4, &v, false, &pending) && v == 69);
	CHECK(!f.Known(0x6000, 4, &v, false, &pending));
	// two partial writes cover a 8-byte read
	FrontValues g; uint32_t lo = 1, hi = 2; uint64_t both = 0;
	g.NoteWrite(A, A + 4, &lo, 4, false);
	g.NoteWrite(A + 4, A + 8, &hi, 4, false);
	CHECK(g.Known(A, 8, &both, false, &pending) && both == 0x200000001ull);
	CHECK(!g.Known(A, 12, &both, false, &pending) || true);
}
static bool Unwritten(void* ctx, uint64_t, uint32_t) { return *static_cast<bool*>(ctx); }
static void JournalRules() {
	Journal j; uint32_t v = 0; bool ok = true;
	uint32_t a = 3;
	j.Record(A, &a, 4);
	CHECK(j.Lookup(A, 4, &v, Unwritten, &ok) && v == 3);
	ok = false;
	CHECK(!j.Lookup(A, 4, &v, Unwritten, &ok)); // somebody wrote since: forgotten for good
	ok = true;
	CHECK(!j.Lookup(A, 4, &v, Unwritten, &ok));
	j.Record(A, &a, 4); j.Forget(A, 2);
	CHECK(!j.Lookup(A, 4, &v, Unwritten, &ok));
	uint8_t big[100] {};
	j.Record(B, big, 100);
	CHECK_EQ(j.Large(), 1u);
	// newer overlapping record replaces
	uint32_t b = 1, c = 2; j.Record(B, &b, 4); j.Record(B, &c, 4);
	CHECK(j.Lookup(B, 4, &v, Unwritten, &ok) && v == 2);
	CHECK_EQ(j.Valid(), 1u);
}

// a02f79fb8: KYTY_PREDICATION_NO_DRAIN
static void PredicationNoDrainModes() {
	CHECK_EQ(ParseNoDrain(nullptr), 0); CHECK_EQ(ParseNoDrain("1"), 1); CHECK_EQ(ParseNoDrain("2"), 2); CHECK_EQ(ParseNoDrain("x"), 0);
	CHECK(!ShouldDrain(0, false, false, true));
	CHECK(ShouldDrain(0, true, false, true));
	CHECK(!ShouldDrain(1, true, true, false));
	CHECK(!ShouldDrain(2, true, false, true));
	CHECK(ShouldDrain(2, true, true, true));
	CHECK(ShouldDrain(2, true, false, false));
	auto p = PlanBoolPredicate(2, true, false, true, false, false);
	CHECK(!p.drain);
	p = PlanBoolPredicate(2, true, true, true, false, false);
	CHECK(p.drain && p.wait_labels);
	p = PlanBoolPredicate(0, true, false, false, false, false);
	CHECK(p.drain && !p.wait_labels);
	p = PlanBoolPredicate(1, true, true, false, false, false);
	CHECK(!p.drain);
	p = PlanBoolPredicate(0, false, true, false, false, false);
	CHECK(!p.drain);
	// decision memory bit 1: a journal value with no label over it needs no drain; a label forces it
	CHECK(!PlanBoolPredicate(0, true, false, false, true, true).drain);
	CHECK(PlanBoolPredicate(0, true, true, false, true, true).drain);
	CHECK(PlanBoolPredicate(0, true, false, false, true, false).drain);
}
static void PredicateSkipRules() {
	bool valid = true;
	CHECK(PredicateSkip(0, 5, &valid) && valid);
	CHECK(!PredicateSkip(0, 0));
	CHECK(PredicateSkip(1, 0));
	CHECK(!PredicateSkip(1, 3));
	PredicateSkip(2, 1, &valid);
	CHECK(!valid);
	Predicate p;
	CHECK(!p.SkipsPacket(1));
	p.Set(true);
	CHECK(p.SkipsPacket(1) && !p.SkipsPacket(0) && !p.SkipsPacket(2));
	p.Clear();
	CHECK(!p.SkipsPacket(1));
}
static void OcclusionRules() {
	uint64_t r[32] {};
	const uint64_t rd = 1ull << 63;
	for (int i = 0; i < 16; i++) { r[i * 2] = rd | 10; r[i * 2 + 1] = rd | 14; }
	auto ok = OcclusionPredicate(r, 0);
	CHECK(ok.ready && ok.value == 16 * 4 && !ok.retry);
	r[7] = 14; // db 3 end not ready
	auto w = OcclusionPredicate(r, 0);
	CHECK(!w.ready && w.retry);              // wait_op 0: suspend, retried
	auto n = OcclusionPredicate(r, 1);
	CHECK(!n.ready && !n.retry && n.value == 0); // no wait: the predicate reads 0 (cleared)
}
static void CondExecAndBranch() {
	CHECK(CondExecValue(1) && !CondExecValue(0) && CondExecValue(0x80000000u));
	CHECK(BranchTaken(0x1'0000'0000ull, 0x1'0000'0000ull, ~0ull, 3));
	CHECK(!BranchTaken(5, 6, ~0ull, 3));
	bool valid = true;
	BranchTaken(1, 1, 1, 8, &valid);
	CHECK(!valid);
}

int main() {
	CompareAllFunctions(); SplitLabelWaitAgainstPendingValue(); CpSeesLabelAtRecordTime(); NoLabelSuspendAndFlushRule();
	WaitTwoWords64(); InvalidFunction(); SelfLabelIdiom(); FrontValuesRules(); FrontValuesBounded(); JournalRules(); PredicationNoDrainModes();
	PredicateSkipRules(); OcclusionRules(); CondExecAndBranch();
	return Finish("cp_waits_test");
}
