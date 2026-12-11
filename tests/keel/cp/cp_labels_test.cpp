// SPDX-License-Identifier: GPL-2.0-only
// Labels core: one named case per rule / fix (source: Kyty graphicsRun.cpp, psm_seam_sync.mm, psm_labels.h).
#include "../check.h"
#include "keel/cp/labels.h"

#include <cstring>

using namespace Keel::Cp::labels;

static const uint64_t A = 0x1000, B = 0x2000;

// graphicsRun.cpp 914-1040: CpVisibleLabelValue overlays oldest first; a newer label's bytes win.
static void CpVisibleOverlayOrder() {
	Table t;
	t.AddCpWrite(A, 4, 1, 0x11111111);
	t.AddCpWrite(A, 4, 2, 0x22222222);
	uint32_t v = 0;
	CHECK(t.CpVisibleValue(A, 4, &v));
	CHECK_EQ(v, 0x22222222u);
	CHECK(!t.CpVisibleValue(B, 4, &v));
	// partial overlap: 8-byte label, 4-byte read of the upper half
	Table u;
	u.AddCpWrite(A, 8, 1, 0xAAAAAAAABBBBBBBBull);
	uint32_t hi = 0;
	CHECK(u.CpVisibleValue(A + 4, 4, &hi));
	CHECK_EQ(hi, 0xAAAAAAAAu);
}
// size > 8 is never CP-visible (AddDeferredLabel: cp_visible && size <= sizeof(value)).
static void LargeLabelNotVisible() {
	Table t;
	t.AddCpWrite(A, 16, 1, 5);
	CHECK(!t.CpVisibleOverlaps(A, 4));
	CHECK(t.Pending());
}
// Split labels: guest write at completion, not before; completion removes.
static void CompletionWritesGuest() {
	Table t;
	auto id = t.AddCpWrite(A, 4, 1, 7);
	CHECK(t.Pending());
	auto c = t.Complete(id);
	CHECK(c.found && c.write_guest && c.wake && c.value == 7);
	CHECK(!t.Pending());
	CHECK(!t.Complete(id).found);
}
// DropCpVisibleLabels: a CP write over a pending label; supersede only if a CP wait passed on it (85a... 699493c6b era).
static void SupersedeOnlyIfWaited() {
	Table t;
	auto kept = t.AddCpWrite(A, 4, 1, 1);
	auto skip = t.AddCpWrite(B, 4, 1, 1);
	t.NoteWaited(B, 4);
	CHECK_EQ(t.DropCpVisible(A, 4), 1u);
	CHECK_EQ(t.DropCpVisible(B, 4), 1u);
	CHECK(!t.CpVisibleOverlaps(A, 4));
	CHECK(!t.Superseded(kept));
	CHECK(t.Superseded(skip));
	auto ck = t.Complete(kept);
	CHECK(ck.write_guest && ck.wake);
	auto cs = t.Complete(skip);
	CHECK(!cs.write_guest && !cs.wake);
	CHECK(cs.notify_progress); // RemoveDeferredLabel unblocks queues even then
}
// A dropped label is no longer overlaid for waits.
static void DroppedNotOverlaid() {
	Table t;
	t.AddCpWrite(A, 4, 1, 9);
	t.DropCpVisible(A, 4);
	uint32_t v = 0;
	CHECK(!t.CpVisibleValue(A, 4, &v));
	CHECK(t.NewestTick(A, 4) == 1); // still pending for ticks
}
static void NewestTick() {
	Table t;
	t.AddCpWrite(A, 4, 3, 0);
	t.AddCpWrite(A, 4, 9, 0);
	t.AddGds(B, 16, 5);
	CHECK_EQ(t.NewestTick(A, 4), 9u);
	CHECK_EQ(t.NewestTick(A + 4, 4), 0u);
	CHECK_EQ(t.NewestTick(B + 8, 8), 5u);
}
// Timeline labels (RegisterLabel): completion only wakes; GDS: write snapshot, no wake, never visible.
static void KindsAtCompletion() {
	Table t;
	auto tl = t.AddTimeline(A, 4, 1, 1);
	auto gd = t.AddGds(B, 16, 1);
	CHECK(t.CpVisibleOverlaps(A, 4));
	CHECK(!t.CpVisibleOverlaps(B, 16));
	auto c1 = t.Complete(tl);
	CHECK(!c1.write_guest && c1.wake);
	auto c2 = t.Complete(gd);
	CHECK(c2.write_guest && !c2.wake);
}
// f23136581: CpuLabelPending = a non-timeline label overlaps (GPU write now would land before it). GDS counts.
static void CpuLabelPendingRule() {
	Table t;
	t.AddTimeline(A, 4, 1, 1);
	CHECK(!t.CpuLabelPending(A, 4));
	t.AddCpWrite(A, 4, 2, 2);
	CHECK(t.CpuLabelPending(A, 4));
	CHECK(!t.CpuLabelPending(B, 4));
	t.AddGds(B, 8, 3);
	CHECK(t.CpuLabelPending(B, 4));
}
// Write order per address: completing out of order is counted.
static void WriteOrder() {
	Table t;
	auto a = t.AddCpWrite(A, 4, 1, 1);
	auto b = t.AddCpWrite(A, 4, 2, 2);
	t.Complete(a);
	t.Complete(b);
	CHECK_EQ(t.OrderInversions(), 0u);
	Table u;
	auto x = u.AddCpWrite(A, 4, 1, 1);
	auto y = u.AddCpWrite(A, 4, 2, 2);
	u.Complete(y);
	CHECK_EQ(u.OrderInversions(), 1u);
	u.Complete(x);
	// different addresses are independent
	Table w;
	auto p = w.AddCpWrite(A, 4, 1, 1);
	auto q = w.AddCpWrite(B, 4, 2, 2);
	w.Complete(q);
	w.Complete(p);
	CHECK_EQ(w.OrderInversions(), 0u);
}
// Two labels with the same address and tick are told apart (Kyty's first-match find would not).
static void SameAddressSameTick() {
	Table t;
	auto a = t.AddCpWrite(A, 4, 5, 1);
	auto b = t.AddCpWrite(A, 4, 5, 2);
	t.NoteWaited(A, 4);
	t.DropCpVisible(A, 4);
	CHECK(t.Superseded(a) && t.Superseded(b));
	CHECK(t.Complete(a).value == 1);
	CHECK(t.Complete(b).value == 2);
}

// ---- policy: psm_labels_test cases ----
static StreamWrite W(uint64_t a, uint64_t v, uint32_t s, bool gpu = false, uint64_t mem = 0) {
	StreamWrite w; w.address = a; w.value = v; w.size = s; w.gpu_written = gpu; w.memory = mem; return w;
}
// Split mode: 1 behind, 2 gpu written, 3 timeline pending, then (reset_now) 5, then 6.
static void SplitRules() {
	Engine e(Mode::Split, false);
	CHECK(e.Decide(W(A, 1, 4)) == Action::Timeline);
	CHECK(e.Decide(W(A, 0, 4)) == Action::Timeline); // reset stays on the timeline without reset_now
	e.OnEndOfPipe(B, 4, 1, 5);
	CHECK(e.Decide(W(B, 0, 4)) == Action::BehindLabel); // f23136581
	Engine r(Mode::Split, true);
	CHECK(r.Decide(W(A, 0, 4)) == Action::CpNow); // NPS5_PSM_LABEL_RESET=1
	CHECK(r.Decide(W(A, 1, 4)) == Action::Timeline);
}
static void GpuWrittenAndTimelinePending() {
	Engine e(Mode::Auto, false);
	CHECK(e.Decide(W(A, 0, 4, true)) == Action::Timeline); // rule 2 beats the reset rule
	e.OnTimelineFill(B, 4, 1, 3);
	CHECK(e.Decide(W(B, 0, 4)) == Action::Timeline); // rule 3: order kept behind the pending timeline write
}
// 56578f371: Auto: a reset is CpNow; a word the CPU also writes: every stream write CpNow.
static void AutoRules() {
	Engine e(Mode::Auto, false);
	CHECK(e.Decide(W(A, 0, 4)) == Action::CpNow);
	// word learns values 1, 2 from the stream; memory then holds 9 the stream never wrote -> the CPU writes it
	CHECK(e.Decide(W(B, 1, 4, false, 0)) == Action::Timeline);
	bool fresh = false;
	CHECK(e.Decide(W(B, 2, 4, false, 1), &fresh) == Action::Timeline);
	CHECK(!fresh);
	CHECK(e.Decide(W(B, 2, 4, false, 9), &fresh) == Action::CpNow);
	CHECK(fresh);
	CHECK(e.policy().Class(B) == Writer::Cpu);
	CHECK_EQ(e.policy().Stats().cpu_words, 1u);
}
// An end-of-pipe word is never taken for a CPU-written one (values may be clocks).
static void EopWordNeverCpu() {
	Engine e(Mode::Auto, false);
	e.OnEndOfPipe(A, 4, 1, 5);
	e.table().Complete(1);
	CHECK(e.Decide(W(A, 6, 4, false, 77)) == Action::Timeline);
	CHECK(e.policy().Class(A) == Writer::Stream);
}
// WantsMemory: only when nothing is pending and memory is not GPU-written.
static void WantsMemoryRule() {
	Engine e(Mode::Auto);
	CHECK(e.WantsMemory(A, 4, false));
	CHECK(!e.WantsMemory(A, 4, true));
	e.OnEndOfPipe(A, 4, 1, 1);
	CHECK(!e.WantsMemory(A, 4, false));
}
// acedaad55: the word table is bounded; Cpu words are never forgotten; a forgotten word is first sight.
static void BoundedTable() {
	Policy p(Mode::Auto);
	p.SetLimit(8);
	p.OnStreamWrite(A, 4, 1, 0, false, false, false);
	p.OnStreamWrite(A, 4, 2, 1, false, false, false);
	bool fresh = false;
	p.OnStreamWrite(A, 4, 2, 9, false, false, false, &fresh);
	CHECK(fresh && p.Class(A) == Writer::Cpu);
	for (uint64_t i = 0; i < 1000; i++) {
		p.OnEndOfPipe(0x100000 + i * 4, 4, i);
	}
	CHECK(p.Words() <= 9);
	CHECK(p.Stats().forgotten > 0);
	CHECK(p.Class(A) == Writer::Cpu);
	CHECK(p.Class(0x100000) == Writer::Unknown);
}
// 3d50169b3 / d92bf9536: WRITE_DATA timeline: the CP's view of older labels drops now, the new label is registered at the
// next tick boundary only.
static void QueuedTimelineWrite() {
	Engine e;
	auto id = e.OnEndOfPipe(A, 4, 1, 5);
	(void)id;
	e.table().NoteWaited(A, 4);
	e.QueueTimelineWrite(A, 4, 0);
	CHECK(e.HasQueued());
	CHECK(!e.table().CpVisibleOverlaps(A, 4)); // dropped; nothing visible until registered
	CHECK(e.table().Superseded(id));
	LabelId ids[2] {};
	CHECK_EQ(e.RegisterQueued(7, ids, 2), 1u);
	CHECK(!e.HasQueued());
	uint32_t v = 99;
	CHECK(e.table().CpVisibleValue(A, 4, &v));
	CHECK_EQ(v, 0u);
	CHECK_EQ(e.table().NewestTick(A, 4), 7u);
}
// cc8444b76 era: WRITE_DATA that did not take the timeline defers behind an overlapping visible label (<= 8 bytes), else is written now.
static void WriteDataDefersBehind() {
	Engine e;
	CHECK(!e.WriteDataDefersBehind(A, 4));
	e.OnEndOfPipe(A, 4, 1, 1);
	CHECK(e.WriteDataDefersBehind(A, 4));
	CHECK(!e.WriteDataDefersBehind(A, 4, false)); // KYTY_LABEL_SPLIT_WRITE_DATA=0
	CHECK(!e.WriteDataDefersBehind(A, 12));
	CHECK(!e.WriteDataDefersBehind(B, 4));
}
// Sequence of a frame: eop label; CP waits pass at record time (overlay); reset write after the wait supersedes the label.
static void FrameSequenceSupersede() {
	Engine e;
	auto id = e.OnEndOfPipe(A, 4, 1, 1);
	e.table().NoteWaited(A, 4);       // a CP wait passed on it
	e.OnCpWrite(A, 4);                // the CP then resets the word
	auto c = e.table().Complete(id);
	CHECK(!c.write_guest);            // so the late label write must not undo the reset
}

// DeferFlipLabel (G 6325): split flips defer the 4-byte label, CP sees it at once, guest at completion; off / null dst: not deferred.
static void FlipLabelDeferral() {
	Engine e;
	auto f = DeferFlipLabel(e, A, 3, true, 5);
	CHECK(f.deferred && f.id != 0);
	uint32_t v = 0;
	CHECK(e.table().CpVisibleValue(A, 4, &v) && v == 3);
	CHECK(e.table().CpuLabelPending(A, 4));
	auto c = e.table().Complete(f.id);
	CHECK(c.write_guest && c.wake && c.size == 4 && c.value == 3);
	CHECK(!DeferFlipLabel(e, 0, 3, false, 5).deferred);
	CHECK(!DeferFlipLabel(e, A, 3, false, 5, false).deferred);
	CHECK(!e.table().Pending());
	// a CP wait passed on the flip label, then a reset: the late write is skipped
	auto g = DeferFlipLabel(e, B, 1, false, 6);
	e.table().NoteWaited(B, 4);
	e.OnCpWrite(B, 4);
	CHECK(!e.table().Complete(g.id).write_guest);
}

int main() {
	FlipLabelDeferral();
	CpVisibleOverlayOrder(); LargeLabelNotVisible(); CompletionWritesGuest(); SupersedeOnlyIfWaited(); DroppedNotOverlaid();
	NewestTick(); KindsAtCompletion(); CpuLabelPendingRule(); WriteOrder(); SameAddressSameTick(); SplitRules();
	GpuWrittenAndTimelinePending(); AutoRules(); EopWordNeverCpu(); WantsMemoryRule(); BoundedTable(); QueuedTimelineWrite();
	WriteDataDefersBehind(); FrameSequenceSupersede();
	return Finish("cp_labels_test");
}
