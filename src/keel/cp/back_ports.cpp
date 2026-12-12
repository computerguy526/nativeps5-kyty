// SPDX-License-Identifier: GPL-2.0-only
#include "keel/cp/back_ports.h"
#include "keel/cp/stats.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <memory>

namespace Keel::Cp::back {

namespace {
struct CompleteArg { EngineCore* core; labels::LabelId id; bool interrupt; int event_id; uint32_t context; };
void RunComplete(void* a) {
	std::unique_ptr<CompleteArg> c(static_cast<CompleteArg*>(a));
	c->core->Complete(c->id, c->interrupt, c->event_id, c->context);
}
} // namespace

namespace {
using FlipUser = EngineCore::FlipUser;
bool HookDeferLabel(void* user, uint64_t dst, uint32_t value, bool interrupt) {
	auto* u = static_cast<FlipUser*>(user);
	const uint64_t tick = u->back->Rend()->current_tick != nullptr ? u->back->Rend()->current_tick() : 0;
	labels::FlipLabel fl;
	{ std::lock_guard<std::mutex> g(u->core->Mu()); fl = labels::DeferFlipLabel(u->core->Engine(), dst, value, interrupt, tick, true); }
	if (!fl.deferred) return false;
	auto* a = new CompleteArg {u->core, fl.id, interrupt, u->back->EventId(), 0};
	u->back->Rend()->defer_priority(&RunComplete, a, interrupt ? DeferKind::EopInterrupt : DeferKind::Generic);
	return true;
}
void HookWriteNow(void* user, uint64_t dst, uint32_t value) { static_cast<FlipUser*>(user)->back->CpWrite(dst, &value, 4); }
void HookFlush(void* user, bool suspending) { static_cast<FlipUser*>(user)->back->MaybeFlush(FlushCause::Other, suspending); }
// After the flip's flush, as Kyty's ExecFlip runs CpFlipHooks after GetScheduler().Flush().
void HookAfterFlip(void* user) {
	const Ports* p = static_cast<FlipUser*>(user)->back->Prt();
	if (p != nullptr && p->after_flip != nullptr) p->after_flip();
}
FlipHooks MakeHooks(FlipUser* u, bool flip_hooks) {
	FlipHooks h; h.user = u; h.defer_label = HookDeferLabel; h.write_label_now = HookWriteNow; h.flush = HookFlush;
	if (flip_hooks) h.after_flip = HookAfterFlip;
	return h;
}
} // namespace

EngineCore::EngineCore(Back& back, const CoreOptions& o)
    : m_back(back), m_o(o), m_engine(labels::Mode::Split), m_user {this, &back},
      m_flip(back.Rend(), back.Prt(), FlipConfig {o.split_flips, o.flip_watermark, 100000}, MakeHooks(&m_user, o.flip_hooks)) {}

void EngineCore::Complete(labels::LabelId id, bool interrupt, int event_id, uint32_t context) {
	const Ports* p = m_back.Prt();
	labels::Completion c;
	{
		// The guest write is inside the lock: a wait on the recorder thread sees the label pending or the word written, never
		// neither. p->write is a store through the alias, it does not wait for the GPU.
		std::lock_guard<std::mutex> g(m_mu);
		c = m_engine.table().Complete(id);
		if (c.found) NoteEvent('c', c.address, static_cast<uint32_t>(c.size), c.value, 0);
		if (c.found && c.write_guest && c.size != 0) {
			const uint64_t v = c.value;
			p->write(c.address, &v, static_cast<uint64_t>(c.size));
		}
		m_completions.fetch_add(1, std::memory_order_relaxed);
	}
	if (c.found && c.wake && p->wake_address != nullptr) p->wake_address(c.address);
	if (c.notify_progress && m_o.notify_progress != nullptr) m_o.notify_progress();
	if (interrupt) p->interrupt(event_id, context);
}

bool EngineCore::Write(Back& b, const LabelWrite& w) {
	const Renderer* r = b.Rend();
	labels::LabelId id = 0;
	{
		std::lock_guard<std::mutex> g(m_mu);
		if (w.source == LabelSource::WriteData) id = m_engine.OnBehind(w.dst, w.bytes, w.tick, w.value);
		else id = m_engine.OnEndOfPipe(w.dst, w.bytes, w.tick, w.value);
		NoteEvent(id == 0 ? 'x' : (w.source == LabelSource::WriteData ? 'w' : 'e'), w.dst, w.bytes, w.value, w.tick);
	}
	if (id == 0) return false;
	stats::Global().Add(stats::Ctr::Labels);
	auto* a = new CompleteArg {this, id, w.interrupt, w.event_id, w.interrupt_context};
	r->defer_priority(&RunComplete, a, w.interrupt ? DeferKind::EopInterrupt : DeferKind::Generic);
	return true;
}
bool EngineCore::PendingOverlaps(uint64_t addr, uint64_t size) { std::lock_guard<std::mutex> g(m_mu); return m_engine.WriteDataDefersBehind(addr, size, m_o.split_write_data); }
void EngineCore::NoteCpWrite(uint64_t addr, uint64_t size) { std::lock_guard<std::mutex> g(m_mu); NoteEvent('p', addr, static_cast<uint32_t>(size), 0, 0); m_engine.OnCpWrite(addr, size); m_journal.Forget(addr, size); }
void EngineCore::DropCpVisible(uint64_t addr, uint64_t size) { std::lock_guard<std::mutex> g(m_mu); NoteEvent('d', addr, static_cast<uint32_t>(size), 0, 0); m_engine.OnCpWrite(addr, size); }
void EngineCore::NoteTimelineWrite(uint64_t addr, const void* data, uint64_t size) {
	std::lock_guard<std::mutex> g(m_mu);
	uint64_t v = 0; if (data != nullptr) std::memcpy(&v, data, size < 8 ? size : 8);
	NoteEvent('t', addr, static_cast<uint32_t>(size), v, 0);
	if (m_o.journal) m_journal.Record(addr, data, size);
}

bool EngineCore::ReadValue(Back& b, uint64_t addr, uint32_t size, uint64_t* value, bool now) {
	*value = 0;
	if (m_o.journal) { std::lock_guard<std::mutex> g(m_mu); if (m_journal.Lookup(addr, size, value, nullptr, nullptr)) return true; }
	if (now) return b.ReadGuestNow(addr, value, size);
	return b.ReadGuestForCp(addr, value, size); // may settle GPU work: never under the lock
}

Result EngineCore::WaitRegMem(Back& b, const WaitRegMemOp& op) {
	waits::WaitInput in;
	in.addr = op.addr; in.ref = op.ref; in.mask = op.mask; in.func = op.func; in.size = op.size == 8 ? 8 : 4;
	in.current_tick = b.Rend()->current_tick != nullptr ? b.Rend()->current_tick() : 0;
	waits::WaitEval ev;
	Result r;
	// The word is read outside the lock (the read may settle GPU work). A label that completed between the read and the
	// evaluation left the table and its value is in memory, not in what was read: evaluate again (bounded; a failed wait is
	// retried by the scheduler anyway).
	for (int attempt = 0;; attempt++) {
		const uint64_t gen = Completions();
		ReadValue(b, op.addr, in.size, &in.memory, m_o.wait_now); // KEEL_CP_WAIT_NOW: no settle, the wait is asked again
		std::lock_guard<std::mutex> g(m_mu);
		ev = waits::EvalWaitRegMem(m_engine.table(), in);
		if (ev.passed) { for (auto& st: m_stuck) if (st.addr == op.addr) st = StuckSlot {}; m_engine.table().NoteWaited(op.addr, in.size); return r; }
		if (Completions() == gen || attempt >= 3) break;
	}
	// KEEL_CP_WAIT_NOW: a word the GPU still owes goes to the GPU (the slice rule decides; nothing waits for it here), so a retry
	// sees it once the GPU is done, as Kyty's idle loop commits what a suspended queue waits for.
	if (!ev.flush && m_o.wait_now && b.Rend()->gpu_write_pending != nullptr && b.Rend()->gpu_write_pending(op.addr, in.size)) {
		stats::Global().Add(stats::Ctr::WaitNowFlushes);
		ev.flush = true;
	}
	if (ev.flush) b.MaybeFlush(FlushCause::Other, true);
	ReportStuck(b, op, in, ev);
	r.suspended = true;
	return r;
}

void EngineCore::NoteEvent(char kind, uint64_t addr, uint32_t bytes, uint64_t value, uint64_t tick) {
	m_events[m_event_count++ % 256] = LabelEvent {kind, static_cast<uint8_t>(bytes > 255 ? 255 : bytes), addr, value, tick};
}

// A wait that nothing answers for 2 s is a fault somewhere (the writer of the word is missing, or the word is not where we read):
// say once per address what is waited for and what we know of the word. At most 8 lines a run.
void EngineCore::ReportStuck(Back& b, const WaitRegMemOp& op, const waits::WaitInput& in, const waits::WaitEval& ev) {
	const Ports* p = b.Prt();
	const uint64_t now = p != nullptr && p->now_ns != nullptr ? p->now_ns() : 0;
	StuckSlot* slot = nullptr;
	for (auto& st: m_stuck) if (st.addr == op.addr) { slot = &st; break; }
	if (slot == nullptr) {
		for (auto& st: m_stuck) if (st.addr == 0) { slot = &st; break; }
		if (slot != nullptr) { slot->addr = op.addr; slot->since_ns = now; slot->said = false; }
		return;
	}
	if (slot->said || m_stuck_reports >= 8 || now - slot->since_ns < 2'000'000'000ull) return;
	slot->said = true; ++m_stuck_reports;
	std::lock_guard<std::mutex> g(m_mu);
	const Renderer* r = b.Rend();
	std::fprintf(stderr, "[keel-cp] wait stuck 2 s: WAIT_REG_MEM%d addr 0x%" PRIx64 " func %u ref 0x%" PRIx64 " mask 0x%" PRIx64 ": memory 0x%" PRIx64
	             ", seen by the cp 0x%" PRIx64 "%s, newest pending label tick %" PRIu64 ", open tick %" PRIu64 ", gpu tick %" PRIu64 ", flush asked %d, journal %d\n",
	             in.size * 8, op.addr, op.func, static_cast<uint64_t>(op.ref), static_cast<uint64_t>(op.mask), in.memory, ev.value, ev.overlay ? " (label overlay)" : "",
	             ev.label_tick, in.current_tick, r != nullptr && r->known_gpu_tick != nullptr ? r->known_gpu_tick() : 0, ev.flush ? 1 : 0, m_o.journal ? 1 : 0);
	const uint64_t n = m_event_count < 256 ? m_event_count : 256;
	for (uint64_t i = 0; i < n; i++) {
		const LabelEvent& e = m_events[(m_event_count - n + i) % 256];
		const bool hit = e.addr < op.addr + in.size && op.addr < e.addr + (e.bytes != 0 ? e.bytes : 1);
		if (!hit && i + 12 < n) continue; // every event on the word, and the last 12 of any
		std::fprintf(stderr, "[keel-cp] wait stuck:   %s%c addr 0x%" PRIx64 "+%u value 0x%" PRIx64 " tick %" PRIu64 "\n", hit ? "* " : "  ", e.kind, e.addr, e.bytes, e.value, e.tick);
	}
	std::fprintf(stderr, "[keel-cp] wait stuck:   (kinds: e end-of-pipe label, w write-data label, x label write not deferred, c label completed, p cp write, d visible labels dropped, t gpu-timeline write; * = on the waited word; %" PRIu64 " events in all)\n", m_event_count);
}

Result EngineCore::Predication(Back& b, const PredicationOp& op) {
	Result r;
	uint64_t value = 0;
	const Renderer* rd = b.Rend();
	if (op.op == 1) { // occlusion: 16 DBs, begin/end pairs, bit 63 = ready
		if (op.address == 0) return r;
		uint64_t res[32] {};
		b.ReadGuestForCp(op.address, res, sizeof(res));
		const waits::OcclusionResult o = waits::OcclusionPredicate(res, op.wait_op);
		if (!o.ready) { r.suspended = o.retry; return r; }
		value = o.value;
	} else if (op.op == 3) { // boolean
		if (op.address == 0) return r;
		bool label = false;
		{ std::lock_guard<std::mutex> g(m_mu); label = m_engine.table().NewestTick(op.address, 8) != 0; }
		// KYTY_PREDICATION_NO_DRAIN=2 (Kyty ExecPredication): the drain is skipped only when no deferred label covers the predicate and
		// the 8 bytes are clean. Clean here: the renderer says no GPU work still owes them (Kyty's strict clean read). Without this
		// answer every boolean predicate drained (SAROS: ~23 forced submits and GPU waits a frame). KEEL_CP_PRED_CLEAN=0: as before.
		bool clean = false;
		if (m_o.predication_clean && m_o.predication_no_drain == 2 && op.wait_op != 0 && !label && rd->gpu_write_pending != nullptr)
			clean = !rd->gpu_write_pending(op.address, 8);
		if (clean) stats::Global().Add(stats::Ctr::PredicationClean);
		const waits::BoolPredicate plan = waits::PlanBoolPredicate(m_o.predication_no_drain, op.wait_op != 0, label, clean, false, m_o.journal);
		if (plan.drain) {
			b.MaybeFlush(FlushCause::Other, true);
			if (rd->current_tick != nullptr && rd->wait_tick != nullptr) rd->wait_tick(rd->current_tick() - 1);
			if (plan.wait_labels && rd->drain_priority != nullptr) rd->drain_priority();
		}
		ReadValue(b, op.address, 8, &value);
	} else {
		return r; // unknown predication op: Kyty EXITs; here ignored (counted by the caller's op counter)
	}
	bool valid = true;
	const bool skip = waits::PredicateSkip(op.condition, value, &valid);
	m_predicate.Set(valid && skip);
	r.value = (valid && skip) ? 1u : 0u;
	return r;
}
Result EngineCore::CondExec(Back& b, const CondExecOp& op) {
	uint64_t v = 0; ReadValue(b, op.address, 4, &v);
	Result r; r.value = waits::CondExecValue(static_cast<uint32_t>(v)) ? 1u : 0u; return r;
}
Result EngineCore::Branch(Back& b, const BranchOp& op) {
	uint64_t v = 0; ReadValue(b, op.compare_addr, 8, &v);
	bool valid = true;
	Result r; r.value = waits::BranchTaken(v, op.reference, op.mask, op.function, &valid) ? 1u : 0u; return r;
}

void EngineCore::Flip(Back& b, const FlipOp& op) { (void)m_flip.ExecFlip(op, b.EventId()); }
Result EngineCore::WaitFlipDone(Back&, const WaitFlipDoneOp& op) {
	Result r; r.suspended = !m_flip.ExecWaitFlipDone(op, m_flip_wait); return r;
}
void EngineCore::PrepareCpuFlip(Back&, uint64_t id) { (void)m_flip.ExecCpuFlip(id); }

} // namespace Keel::Cp::back
