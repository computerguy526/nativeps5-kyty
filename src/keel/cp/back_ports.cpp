// SPDX-License-Identifier: GPL-2.0-only
#include "keel/cp/back_ports.h"
#include "keel/cp/stats.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>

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
	uint64_t inversions = 0;
	auto* tr = waits::ActiveWaitTrace();
	{
		std::lock_guard<std::mutex> g(u->core->Mu());
		fl = labels::DeferFlipLabel(u->core->Engine(), dst, value, interrupt, tick, true);
		if (fl.deferred) {
			u->core->RetireJournalLocked(dst, sizeof(uint32_t)); // as EngineCore::Write: the label is newer
			if (tr != nullptr) [[unlikely]] {
				const auto& ctx = waits::CurrentWaitTraceContext();
				u->core->Engine().table().SetProducer(fl.id, ctx.q, ctx.sub, ctx.packet);
				inversions = u->core->Engine().table().OrderInversions();
			}
		}
	}
	if (!fl.deferred) return false;
	if (tr != nullptr) [[unlikely]] {
		const auto& ctx = waits::CurrentWaitTraceContext();
		waits::WaitTraceEntry e {};
		e.q = ctx.q; e.sub = ctx.sub; e.packet = ctx.packet;
		e.op = waits::WaitTraceOp::LabelReg;
		e.addr = dst; e.value = value; e.label_id = fl.id; e.tick = tick;
		e.frame_fence = ctx.frame_fence; e.oldest_inflight = ctx.oldest_inflight;
		e.inversions = inversions; e.aux = static_cast<uint8_t>(LabelSource::Flip);
		tr->Record(e);
	}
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
    : m_back(back), m_o(o), m_engine(o.labels_auto ? labels::Mode::Auto : labels::Mode::Split, o.label_reset, o.label_order), m_user {this, &back},
      m_flip(back.Rend(), back.Prt(), FlipConfig {o.split_flips, o.flip_watermark, 100000}, MakeHooks(&m_user, o.flip_hooks)) {
	Stall::SetDebtProvider(0, &EngineCore::DebtThunk, this);
}

EngineCore::~EngineCore() {
	Stall::ClearDebtProvider(0, this);
	for (auto& st: m_stuck) Stall::End(st.stall);
}

// The oldest pending label (the supervisor asks only while frames have stopped; never waits for the lock).
bool EngineCore::DebtThunk(void* ctx, Stall::Debt& out) {
	auto* core = static_cast<EngineCore*>(ctx);
	std::unique_lock<std::mutex> g(core->m_mu, std::try_to_lock);
	if (!g.owns_lock()) return false;
	for (const auto& e: core->m_engine.table().Entries()) {
		if (out.id == 0 || e.tick < out.tick) out = {e.id, e.tick, e.address};
	}
	return out.id != 0;
}

void EngineCore::Complete(labels::LabelId id, bool interrupt, int event_id, uint32_t context) {
	const Ports* p = m_back.Prt();
	labels::Completion c;
	uint32_t prod_q = UINT32_MAX;
	uint64_t prod_sub = 0, prod_pkt = 0, entry_tick = 0, inversions = 0;
	auto*    tr = waits::ActiveWaitTrace();
	{
		// The guest write is inside the lock: a wait on the recorder thread sees the label pending or the word written, never
		// neither. p->write is a store through the alias, it does not wait for the GPU.
		std::lock_guard<std::mutex> g(m_mu);
		// NPS5_STALL_INJECT label / labellate (tests): the next completion of a label the CP writes is dropped, or comes late.
		if (Stall::Inject::g_where.load(std::memory_order_relaxed) != 0) [[unlikely]] {
			const auto* en = m_engine.table().Find(id);
			if (en != nullptr && en->kind == labels::Kind::CpWrite) {
				if (Stall::Inject::Take(Stall::Inject::Where::Label)) {
					std::fprintf(stderr, "[keel-cp] NPS5_STALL_INJECT label: the completion of label 0x%" PRIx64 " (tick %" PRIu64 ") is dropped (test)\n",
					             en->address, en->tick);
					if (interrupt) p->interrupt(event_id, context);
					return;
				}
				if (Stall::Inject::Take(Stall::Inject::Where::LabelLate)) {
					const uint64_t ms = Stall::Inject::DelayMs();
					std::fprintf(stderr, "[keel-cp] NPS5_STALL_INJECT labellate: label 0x%" PRIx64 " completes %" PRIu64 " ms late (test)\n", en->address, ms);
					std::thread([this, id, interrupt, event_id, context, ms] {
						Stall::Inject::Hold(ms);
						Complete(id, interrupt, event_id, context);
					}).detach();
					return;
				}
			}
		}
		if (tr != nullptr) [[unlikely]] {
			if (const auto* en = m_engine.table().Find(id)) {
				prod_q     = en->producer_q;
				prod_sub   = en->producer_sub;
				prod_pkt   = en->producer_packet;
				entry_tick = en->tick;
			}
		}
		c = m_engine.table().Complete(id);
		if (c.found) NoteEvent('c', c.address, static_cast<uint32_t>(c.size), c.value, 0);
		if (c.found && c.write_guest && c.size != 0 && !GuestWindow(c.address, static_cast<uint64_t>(c.size))) [[unlikely]] {
			// A label address no guest mapping can have (a corrupt or misread packet): the write would fault in the host.
			// The label completes (its waits and interrupt still happen); the write and the wake are left out.
			const uint64_t n = m_refused_writes.fetch_add(1, std::memory_order_relaxed);
			if (n < 8) {
				std::fprintf(stderr,
				             "[keel-cp] label 0x%" PRIx64 " (size %u, value 0x%" PRIx64 ", kind %u) is outside the guest window: "
				             "completed without its guest write (%" PRIu64 " so far)\n",
				             c.address, static_cast<unsigned>(c.size), c.value, static_cast<unsigned>(c.kind), n + 1);
			}
			c.write_guest = false;
			c.wake        = false;
		}
		if (c.found && c.write_guest && c.size != 0) {
			const uint64_t v = c.value;
			p->write(c.address, &v, static_cast<uint64_t>(c.size));
			// No journal Forget here: Write retired the values older than this label; a value journaled since (a later
			// GPU-timeline WRITE_DATA over the word) is newer than the label and stays the answer.
		}
		if (tr != nullptr) [[unlikely]] inversions = m_engine.table().OrderInversions();
		m_completions.fetch_add(1, std::memory_order_relaxed);
	}
	if (tr != nullptr && c.found) [[unlikely]] {
		waits::WaitTraceEntry e {};
		e.q = prod_q; e.sub = prod_sub; e.packet = prod_pkt;
		e.op = waits::WaitTraceOp::LabelComplete;
		e.addr = c.address; e.value = c.value; e.label_id = id; e.tick = entry_tick;
		e.write_guest = c.write_guest ? 1u : 0u;
		e.inversions  = inversions;
		e.aux         = static_cast<uint8_t>(c.kind);
		tr->Record(e);
	}
	if (c.found && c.wake && p->wake_address != nullptr) p->wake_address(c.address);
	if (c.notify_progress && m_o.notify_progress != nullptr) m_o.notify_progress();
	if (interrupt) p->interrupt(event_id, context);
}

bool EngineCore::Write(Back& b, const LabelWrite& w) {
	const Renderer* r = b.Rend();
	labels::LabelId id = 0;
	uint64_t        inversions = 0;
	auto*           tr = waits::ActiveWaitTrace();
	{
		std::lock_guard<std::mutex> g(m_mu);
		if (w.source == LabelSource::WriteData) id = m_engine.OnBehind(w.dst, w.bytes, w.tick, w.value);
		else id = m_engine.OnEndOfPipe(w.dst, w.bytes, w.tick, w.value);
		// A journal value under a label is final no longer: while the label is pending the overlay answers waits, once it
		// completed the word in memory is the label's (a journal hit would keep a WAIT_REG_MEM on the old value forever).
		if (id != 0) {
			RetireJournalLocked(w.dst, w.bytes);
			if (tr != nullptr) [[unlikely]] {
				const auto& ctx = waits::CurrentWaitTraceContext();
				m_engine.table().SetProducer(id, ctx.q, ctx.sub, ctx.packet);
			}
		}
		if (tr != nullptr) [[unlikely]] inversions = m_engine.table().OrderInversions();
		NoteEvent(id == 0 ? 'x' : (w.source == LabelSource::WriteData ? 'w' : 'e'), w.dst, w.bytes, w.value, w.tick);
	}
	if (tr != nullptr) [[unlikely]] {
		const auto& ctx = waits::CurrentWaitTraceContext();
		waits::WaitTraceEntry e {};
		e.q = ctx.q; e.sub = ctx.sub; e.packet = ctx.packet;
		e.op = waits::WaitTraceOp::LabelReg;
		e.addr = w.dst; e.value = w.value; e.label_id = id; e.tick = w.tick;
		e.held = b.HeldFlushPending() ? 1u : 0u; e.carry = b.CarryPending() ? 1u : 0u;
		e.frame_fence = ctx.frame_fence; e.oldest_inflight = ctx.oldest_inflight;
		e.inversions = inversions; e.aux = static_cast<uint8_t>(w.source);
		tr->Record(e);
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

// DecideLabel (psm_seam_sync.mm 575): where a stream write of one word goes. The guest bytes are read without a fault and
// outside the lock; the engine ignores them when a label is pending over the word or the GPU wrote it.
labels::Action EngineCore::Decide(Back& b, uint64_t addr, uint32_t size, uint64_t value) {
	const Renderer* r = b.Rend();
	const Ports*    p = b.Prt();
	labels::StreamWrite w;
	w.address = addr; w.size = size; w.value = value;
	w.gpu_written = (r->is_mapped != nullptr && !r->is_mapped(addr, size)) || (r->is_gpu_written != nullptr && r->is_gpu_written(addr, size));
	if (!w.gpu_written && p->copy_out != nullptr && !p->copy_out(addr, &w.memory, size)) w.memory = 0;
	bool new_cpu_word = false;
	labels::PolicyStats s;
	uint64_t n = 0;
	labels::Action a;
	{
		std::lock_guard<std::mutex> g(m_mu);
		a = m_engine.Decide(w, &new_cpu_word);
		n = ++m_decides;
		if ((n & 0x3fffu) == 0) s = m_engine.policy().Stats();
	}
	if ((n & 0x3fffu) == 0)
		std::fprintf(stderr, "[keel-cp] labels: %s | record-time resets %llu, record-time class writes %llu, timeline %llu, behind end-of-pipe %llu | words the game's CPU writes %llu, timeline writes over such a word %llu\n",
		             m_o.labels_auto ? "auto" : "split", static_cast<unsigned long long>(s.cpu_now_reset), static_cast<unsigned long long>(s.cpu_now_class),
		             static_cast<unsigned long long>(s.timeline), static_cast<unsigned long long>(s.behind), static_cast<unsigned long long>(s.cpu_words), static_cast<unsigned long long>(s.late_risk));
	(void)new_cpu_word;
	return a;
}

// RegisterLabel (psm_seam_sync.mm 389): the GPU writes the word itself; the CP sees the value at once, sleepers on the word wake
// when the tick that carries the write completed. A WRITE_DATA first drops the CP's view of older labels there (ExecWriteData).
void EngineCore::AddTimeline(Back& b, uint64_t addr, uint32_t size, uint64_t value, bool drop_visible) {
	const Renderer* r = b.Rend();
	const uint64_t  tick = r->current_tick != nullptr ? r->current_tick() : 0;
	labels::LabelId id = 0;
	uint64_t        inversions = 0;
	auto*           tr = waits::ActiveWaitTrace();
	{
		std::lock_guard<std::mutex> g(m_mu);
		if (drop_visible) m_engine.OnCpWrite(addr, size);
		id = m_engine.OnTimelineFill(addr, size, tick, value);
		if (tr != nullptr) [[unlikely]] {
			if (id != 0) {
				const auto& ctx = waits::CurrentWaitTraceContext();
				m_engine.table().SetProducer(id, ctx.q, ctx.sub, ctx.packet);
			}
			inversions = m_engine.table().OrderInversions();
		}
		NoteEvent('T', addr, size, value, tick);
	}
	if (tr != nullptr) [[unlikely]] {
		const auto& ctx = waits::CurrentWaitTraceContext();
		waits::WaitTraceEntry e {};
		e.q = ctx.q; e.sub = ctx.sub; e.packet = ctx.packet;
		e.op = waits::WaitTraceOp::LabelReg;
		e.addr = addr; e.value = value; e.label_id = id; e.tick = tick;
		e.held = b.HeldFlushPending() ? 1u : 0u; e.carry = b.CarryPending() ? 1u : 0u;
		e.frame_fence = ctx.frame_fence; e.oldest_inflight = ctx.oldest_inflight;
		e.inversions = inversions; e.aux = static_cast<uint8_t>(labels::Kind::Timeline);
		tr->Record(e);
	}
	stats::Global().Add(stats::Ctr::LabelTimeline);
	if (id == 0) return;
	auto* a = new CompleteArg {this, id, false, 0, 0};
	r->defer_priority(&RunComplete, a, DeferKind::Generic);
}

// FillLabel (psm_seam_sync.mm 641).
bool EngineCore::Fill(Back& b, uint64_t addr, uint64_t size, uint32_t value) {
	if (size > 8 || (size & 3u) != 0 || size == 0) return false;
	const Renderer* r = b.Rend();
	const uint32_t  bytes = static_cast<uint32_t>(size);
	const uint64_t  wide = uint64_t {value} | (uint64_t {value} << 32u);
	switch (Decide(b, addr, bytes, wide)) {
		case labels::Action::CpNow: {
			if (r->log_guest_write != nullptr) r->log_guest_write("a label at record time", addr, bytes);
			(void)b.CpWrite(addr, &wide, bytes);
			if (value != 0 && b.Prt()->wake_address != nullptr) b.Prt()->wake_address(addr);
			stats::Global().Add(stats::Ctr::LabelCpuNow);
			return true;
		}
		case labels::Action::BehindLabel: {
			LabelWrite w;
			w.dst = addr; w.bytes = bytes; w.source = LabelSource::WriteData; w.value = bytes == 8 ? wide : value;
			w.tick = r->current_tick != nullptr ? r->current_tick() : 0;
			if (!Write(b, w)) (void)b.CpWrite(addr, &wide, bytes);
			stats::Global().Add(stats::Ctr::LabelBehind);
			return true;
		}
		case labels::Action::Timeline: break;
	}
	if (r->label_fill == nullptr || !r->label_fill(addr, bytes, value)) return false;
	AddTimeline(b, addr, bytes, bytes == 8 ? wide : value, false);
	return true;
}

// TryWriteDataGpu's label half and WriteLabel (psm_seam_sync.mm 679, 723).
LabelsPort::Word EngineCore::WriteWord(Back& b, uint64_t addr, const uint32_t* data, uint32_t size) {
	if (size != 4 && size != 8) return Word::Gpu;
	const Renderer* r = b.Rend();
	uint64_t value = 0;
	std::memcpy(&value, data, size);
	const labels::Action a = Decide(b, addr, size, value);
	if (a != labels::Action::Timeline) {
		stats::Global().Add(a == labels::Action::CpNow ? stats::Ctr::LabelCpuNow : stats::Ctr::LabelBehind);
		return Word::Cpu; // behind the visible label over it (Back::WriteData), else written now
	}
	if (r->label_fill == nullptr || !r->label_fill(addr, 4, data[0]) || (size == 8 && !r->label_fill(addr + 4, 4, data[1]))) return Word::Gpu;
	AddTimeline(b, addr, size, value, true);
	return Word::Done;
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
	auto*  tr = waits::ActiveWaitTrace();
	uint64_t inversions = 0;
	// The word is read outside the lock (the read may settle GPU work). A label that completed between the read and the
	// evaluation left the table and its value is in memory, not in what was read: evaluate again (bounded; a failed wait is
	// retried by the scheduler anyway).
	for (int attempt = 0;; attempt++) {
		const uint64_t gen = Completions();
		ReadValue(b, op.addr, in.size, &in.memory, m_o.wait_now); // KEEL_CP_WAIT_NOW: no settle, the wait is asked again
		std::lock_guard<std::mutex> g(m_mu);
		ev = waits::EvalWaitRegMem(m_engine.table(), in);
		if (tr != nullptr) [[unlikely]] inversions = m_engine.table().OrderInversions();
		if (ev.passed) {
			for (auto& st: m_stuck) if (st.addr == op.addr) { Stall::End(st.stall); st = StuckSlot {}; }
			m_engine.table().NoteWaited(op.addr, in.size);
			if (stats::TimingOn()) NoteSuspension(op.addr, 0, true);
			if (tr != nullptr) [[unlikely]] {
				ClearTraceWaitFail(op.addr);
				const auto& ctx = waits::CurrentWaitTraceContext();
				waits::WaitTraceEntry e {};
				e.q = ctx.q; e.sub = ctx.sub; e.packet = ctx.packet;
				e.op = waits::WaitTraceOp::WaitPass;
				e.addr = op.addr; e.value = ev.value; e.ref = op.ref; e.tick = in.current_tick;
				e.held = b.HeldFlushPending() ? 1u : 0u; e.carry = b.CarryPending() ? 1u : 0u;
				e.frame_fence = ctx.frame_fence; e.oldest_inflight = ctx.oldest_inflight;
				e.inversions = inversions;
				tr->Record(e);
			}
			return r;
		}
		if (Completions() == gen || attempt >= 3) break;
	}
	// KEEL_CP_WAIT_NOW: a word the GPU still owes goes to the GPU (the slice rule decides; nothing waits for it here), so a retry
	// sees it once the GPU is done, as Kyty's idle loop commits what a suspended queue waits for.
	const bool label_flush = ev.flush;
	bool       owed = false;
	if (!ev.flush && m_o.wait_now && b.Rend()->gpu_write_pending != nullptr && b.Rend()->gpu_write_pending(op.addr, in.size)) {
		owed = true;
		if (!m_o.wait_ask) {
			stats::Global().Add(stats::Ctr::WaitNowFlushes);
			ev.flush = true;
		}
	}
	// KEEL_CP_WAIT_ASK: a wait on a label of the open tick or on a word the GPU owes commits nothing here; its slice ends with the
	// slice rule's question (Kyty: a blocked slice reaches CommandScheduler::Flush, no commit at the wait; psm holds inside a pass, and
	// sched releases a held recording before it parks with every queue waiting).
	const bool ask_requested = m_o.wait_ask && (label_flush || owed);
	if (ask_requested) {
		stats::Global().Add(stats::Ctr::WaitAsks);
		b.RequestAsk();
		ev.flush = false;
	}
	// keeldrain diagnostics: failed evaluations by class (a label in flight, a word the GPU owes, neither)
	stats::Global().Add(ev.label_tick != 0 ? stats::Ctr::WaitFailLabel : owed ? stats::Ctr::WaitFailOwed : stats::Ctr::WaitFailPlain);
	if (stats::TimingOn()) NoteSuspension(op.addr, ev.label_tick != 0 ? 1 : owed ? 2 : 3, false);
	if (ev.flush) {
		stats::Global().Add(label_flush ? stats::Ctr::FlushForcedWaitLabel : stats::Ctr::FlushForcedOwed);
		b.MaybeFlush(FlushCause::Other, true);
	}
	if (tr != nullptr) [[unlikely]] {
		const auto& ctx = waits::CurrentWaitTraceContext();
		waits::WaitTraceEntry e {};
		e.q = ctx.q; e.sub = ctx.sub; e.packet = ctx.packet;
		e.op = waits::WaitTraceOp::WaitFail;
		e.addr = op.addr; e.value = ev.value; e.ref = op.ref;
		e.tick = ev.label_tick != 0 ? ev.label_tick : in.current_tick;
		e.owed = owed ? 1u : 0u; e.ask = ask_requested ? 1u : 0u;
		e.held = b.HeldFlushPending() ? 1u : 0u; e.carry = b.CarryPending() ? 1u : 0u;
		e.frame_fence = ctx.frame_fence; e.oldest_inflight = ctx.oldest_inflight;
		e.inversions = inversions;
		if (ShouldTraceWaitFail(e)) tr->Record(e);
	}
	ReportStuck(b, op, in, ev, ev.label_tick != 0 ? ev.label_tick : owed ? in.current_tick : 0);
	r.suspended = true;
	return r;
}

// keeldrain diagnostics (KEEL_CP_STATS): a suspension runs from a word's first failed evaluation to its pass; its time goes to the
// class of the first failure. cls 1 label, 2 owed, 3 plain; passed: close the word's open suspension (if any).
void EngineCore::NoteSuspension(uint64_t addr, int cls, bool passed) {
	SuspSlot* slot = nullptr;
	for (auto& s : m_susp) if (s.addr == addr && s.cls != 0) { slot = &s; break; }
	if (passed) {
		if (slot == nullptr) return;
		const stats::Tm t = slot->cls == 1 ? stats::Tm::SuspLabel : slot->cls == 2 ? stats::Tm::SuspOwed : stats::Tm::SuspPlain;
		stats::GlobalTimers().Add(t, stats::NowNs() - slot->since);
		*slot = SuspSlot {};
		return;
	}
	if (slot != nullptr) return; // still the first failure's class
	for (auto& s : m_susp) if (s.cls == 0) { s.addr = addr; s.cls = cls; s.since = stats::NowNs(); return; }
}

bool EngineCore::ShouldTraceWaitFail(const waits::WaitTraceEntry& e) noexcept {
	WaitTraceLast* free_slot = nullptr;
	for (auto& s : m_last_wait_fail) {
		if (s.valid && s.q == e.q && s.addr == e.addr) {
			if (s.sub == e.sub && s.packet == e.packet && s.value == e.value && s.ref == e.ref && s.tick == e.tick &&
			    s.owed == e.owed && s.ask == e.ask && s.held == e.held && s.carry == e.carry && s.inversions == e.inversions) {
				return false; // unchanged retry: preserve pre-hang producer trace in the ring
			}
			s = {e.q, e.sub, e.packet, e.addr, e.value, e.ref, e.tick, e.inversions, e.owed, e.ask, e.held, e.carry, true};
			return true;
		}
		if (!s.valid && free_slot == nullptr) free_slot = &s;
	}
	WaitTraceLast& dst = free_slot != nullptr ? *free_slot : m_last_wait_fail[0];
	dst = {e.q, e.sub, e.packet, e.addr, e.value, e.ref, e.tick, e.inversions, e.owed, e.ask, e.held, e.carry, true};
	return true;
}

void EngineCore::ClearTraceWaitFail(uint64_t addr) noexcept {
	for (auto& s : m_last_wait_fail) {
		if (s.valid && s.addr == addr) s.valid = false;
	}
}

void EngineCore::NoteEvent(char kind, uint64_t addr, uint32_t bytes, uint64_t value, uint64_t tick) {
	m_events[m_event_count++ % 256] = LabelEvent {kind, static_cast<uint8_t>(bytes > 255 ? 255 : bytes), addr, value, tick};
}

// A wait that nothing answers for 2 s is a fault somewhere (the writer of the word is missing, or the word is not where we read):
// say once per address what is waited for and what we know of the word. At most 8 lines a run.
void EngineCore::ReportStuck(Back& b, const WaitRegMemOp& op, const waits::WaitInput& in, const waits::WaitEval& ev, uint64_t owed_tick) {
	const Ports* p = b.Prt();
	const uint64_t now = p != nullptr && p->now_ns != nullptr ? p->now_ns() : 0;
	StuckSlot* slot = nullptr;
	for (auto& st: m_stuck) if (st.addr == op.addr) { slot = &st; break; }
	if (slot == nullptr) {
		for (auto& st: m_stuck) if (st.addr == 0) { slot = &st; break; }
		if (slot != nullptr) {
			slot->addr = op.addr; slot->since_ns = now; slot->said = false;
			slot->stall = Stall::On() ? Stall::Begin(Stall::Site::Label, op.addr, op.ref) : -1; // one wait until it passes
			Stall::SetOwed(slot->stall, owed_tick);
		}
		return;
	}
	Stall::SetOwed(slot->stall, owed_tick);
	if (slot->said || m_stuck_reports >= 8 || now - slot->since_ns < 2'000'000'000ull) return;
	slot->said = true; ++m_stuck_reports;
	const bool do_trace = m_o.wait_trace || waits::WaitTraceEnabled();
	{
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
		if (do_trace) [[unlikely]] {
			const auto& entries = m_engine.table().Entries();
			std::fprintf(stderr, "[keel-cp] wait trace: pending labels=%zu inversions=%" PRIu64 " suppressed=%" PRIu64 " order=%d\n",
			             entries.size(), m_engine.table().OrderInversions(), m_engine.table().OrderSuppressed(),
			             m_engine.table().OrderWrites() ? 1 : 0);
			for (const auto& pe : entries) {
				const bool hit = pe.address < op.addr + in.size && op.addr < pe.address + (pe.size != 0 ? pe.size : 1);
				std::fprintf(stderr, "[keel-cp] wait trace:   %slid=%" PRIu64 " kind=%u addr=0x%" PRIx64 "+%" PRIu64 " val=0x%" PRIx64
				             " tick=%" PRIu64 " vis=%d sup=%d mask=0x%x prod_q=0x%x prod_sub=%" PRIu64 " prod_pkt=%" PRIu64 "\n",
				             hit ? "* " : "  ", pe.id, static_cast<unsigned>(pe.kind), pe.address, pe.size, pe.value, pe.tick,
				             pe.cp_visible ? 1 : 0, pe.superseded ? 1 : 0, static_cast<unsigned>(pe.superseded_mask),
				             pe.producer_q, pe.producer_sub, pe.producer_packet);
			}
			if (auto* tr = waits::ActiveWaitTrace()) {
				std::vector<waits::WaitTraceEntry> snap(256);
				const size_t cnt = tr->Snapshot(snap.data(), snap.size());
				std::fprintf(stderr, "[keel-cp] wait trace: ring %zu/%zu (total %" PRIu64 ")\n", cnt, tr->Capacity(), tr->TotalRecorded());
				char line[320];
				for (size_t i = 0; i < cnt; ++i) {
					const auto& te = snap[i];
					const bool  hit = te.addr != 0 && te.addr < op.addr + in.size && op.addr < te.addr + 8u;
					if (!hit && i + 32 < cnt) continue;
					(void)waits::FormatWaitTraceEntry(te, line, sizeof(line));
					std::fprintf(stderr, "[keel-cp] wait trace:   %s%s\n", hit ? "* " : "  ", line);
				}
			}
		}
	}
	if (do_trace && m_o.dump_stuck != nullptr) [[unlikely]] {
		m_o.dump_stuck(m_o.dump_stuck_ctx, op.addr, in.size);
	}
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
