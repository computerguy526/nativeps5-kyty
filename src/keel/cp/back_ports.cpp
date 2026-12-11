// SPDX-License-Identifier: GPL-2.0-only
#include "keel/cp/back_ports.h"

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
	const auto fl = labels::DeferFlipLabel(u->core->Engine(), dst, value, interrupt, tick, true);
	if (!fl.deferred) return false;
	auto* a = new CompleteArg {u->core, fl.id, interrupt, u->back->EventId(), 0};
	u->back->Rend()->defer_priority(&RunComplete, a, interrupt ? DeferKind::EopInterrupt : DeferKind::Generic);
	return true;
}
void HookWriteNow(void* user, uint64_t dst, uint32_t value) { static_cast<FlipUser*>(user)->back->CpWrite(dst, &value, 4); }
void HookFlush(void* user, bool suspending) { static_cast<FlipUser*>(user)->back->MaybeFlush(FlushCause::Other, suspending); }
FlipHooks MakeHooks(FlipUser* u) {
	FlipHooks h; h.user = u; h.defer_label = HookDeferLabel; h.write_label_now = HookWriteNow; h.flush = HookFlush; return h;
}
} // namespace

EngineCore::EngineCore(Back& back, const CoreOptions& o)
    : m_back(back), m_o(o), m_engine(labels::Mode::Split), m_user {this, &back},
      m_flip(back.Rend(), back.Prt(), FlipConfig {o.split_flips, o.flip_watermark, 100000}, MakeHooks(&m_user)) {}

void EngineCore::Complete(labels::LabelId id, bool interrupt, int event_id, uint32_t context) {
	const Ports* p = m_back.Prt();
	const labels::Completion c = m_engine.table().Complete(id);
	if (c.found && c.write_guest && c.size != 0) {
		const uint64_t v = c.value;
		p->write(c.address, &v, static_cast<uint64_t>(c.size));
	}
	if (c.found && c.wake && p->wake_address != nullptr) p->wake_address(c.address);
	if (c.notify_progress && m_o.notify_progress != nullptr) m_o.notify_progress();
	if (interrupt) p->interrupt(event_id, context);
}

bool EngineCore::Write(Back& b, const LabelWrite& w) {
	const Renderer* r = b.Rend();
	labels::LabelId id = 0;
	if (w.source == LabelSource::WriteData) id = m_engine.OnBehind(w.dst, w.bytes, w.tick, w.value);
	else id = m_engine.OnEndOfPipe(w.dst, w.bytes, w.tick, w.value);
	if (id == 0) return false;
	stats::Global().Add(stats::Ctr::Labels);
	auto* a = new CompleteArg {this, id, w.interrupt, w.event_id, w.interrupt_context};
	r->defer_priority(&RunComplete, a, w.interrupt ? DeferKind::EopInterrupt : DeferKind::Generic);
	return true;
}
bool EngineCore::PendingOverlaps(uint64_t addr, uint64_t size) { return m_engine.WriteDataDefersBehind(addr, size, m_o.split_write_data); }
void EngineCore::NoteCpWrite(uint64_t addr, uint64_t size) { m_engine.OnCpWrite(addr, size); m_journal.Forget(addr, size); }
void EngineCore::DropCpVisible(uint64_t addr, uint64_t size) { m_engine.OnCpWrite(addr, size); }
void EngineCore::NoteTimelineWrite(uint64_t addr, const void* data, uint64_t size) { if (m_o.journal) m_journal.Record(addr, data, size); }

bool EngineCore::ReadValue(Back& b, uint64_t addr, uint32_t size, uint64_t* value) {
	*value = 0;
	if (m_o.journal && m_journal.Lookup(addr, size, value, nullptr, nullptr)) return true;
	return b.ReadGuestForCp(addr, value, size);
}

Result EngineCore::WaitRegMem(Back& b, const WaitRegMemOp& op) {
	waits::WaitInput in;
	in.addr = op.addr; in.ref = op.ref; in.mask = op.mask; in.func = op.func; in.size = op.size == 8 ? 8 : 4;
	in.current_tick = b.Rend()->current_tick != nullptr ? b.Rend()->current_tick() : 0;
	ReadValue(b, op.addr, in.size, &in.memory);
	const waits::WaitEval ev = waits::EvalWaitRegMem(m_engine.table(), in);
	Result r;
	if (ev.passed) { m_engine.table().NoteWaited(op.addr, in.size); return r; }
	if (ev.flush) b.MaybeFlush(FlushCause::Other, true);
	r.suspended = true;
	return r;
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
		const bool label = m_engine.table().NewestTick(op.address, 8) != 0;
		const waits::BoolPredicate plan = waits::PlanBoolPredicate(m_o.predication_no_drain, op.wait_op != 0, label, false, false, m_o.journal);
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
