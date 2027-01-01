// SPDX-License-Identifier: GPL-2.0-only
// keel_cp back (design 2.3, 3.2, 4.1, 4.4): executes ops through keel/render.h and keel/cp_ports.h. One Back per queue stream
// owner (the graphics queue and every compute queue share one Back: submission id, instance state, flush batching are the
// recorder's, not per queue). Runs on the recorder thread only, except ReadGuestForCp which the front may call under lockstep.
//
// What lives elsewhere and is reached through the ports below (agreed by message with keel-cp-labels / keel-cp-flip):
//   LabelsPort  labels.h  : split-label table (CP-visible values, write order, supersede)
//   WaitsPort   waits.h   : WAIT_REG_MEM compare + journal, predication, COND_EXEC, branch
//   FlipsPort   flip.h    : R_FLIP forms, WAIT_FLIP_DONE, CPU flip preparation
// Back owns the glue and the order of effects; the three cores own the rules. Until a core lands the NullXxx defaults keep the
// back testable (a label is written plainly at tick completion, a wait passes, a flip is submitted and completed).
#ifndef KEEL_CP_BACK_H_
#define KEEL_CP_BACK_H_

#include <atomic>
#include <cstdint>
#include <vector>

#include "keel/cp.h"
#include "keel/cp/ops.h"
#include "keel/cp/stats.h"
#include "keel/front_eop.h"
#include "keel/front_hold.h"

namespace Keel::Cp::back {

// The guest window: guest addresses are below 1 TiB (the runtime reserves [bias, bias + 2^40) and nothing else). A CP write
// to a guest address outside it lands in host memory that is not the guest's: a label whose packet carried such an address
// (pg-drr 12-15: two 'psm completion' SIGSEGVs in KWrite at guest 0x21d889136280 and 0x48662001e1a0, Rayman, Keel CP) is
// completed without its guest write. size 0 is never a write.
inline constexpr uint64_t GuestWindowLimit = uint64_t {1} << 40u;
[[nodiscard]] inline constexpr bool GuestWindow(uint64_t addr, uint64_t size) noexcept {
	return addr != 0 && size != 0 && addr < GuestWindowLimit && size <= GuestWindowLimit - addr;
}

class Back;

enum class LabelSource : uint8_t { Eop, Flip, WriteData };

// A label word the CP produced. `tick` is the renderer tick the producing work belongs to (current_tick() at record time).
struct LabelWrite {
	uint64_t    dst = 0, value = 0;
	uint32_t    bytes = 4; // 4 or 8
	uint64_t    tick = 0;
	LabelSource source = LabelSource::Eop;
	bool        interrupt = false;       // raise the queue's EOP interrupt (context below) after the guest-visible write
	uint32_t    interrupt_context = 0;
	int         event_id = 0;            // the queue's interrupt event id
	bool        clock = false;           // value is a reference-clock sample (cbtime)
};

class LabelsPort {
public:
	virtual ~LabelsPort() = default;
	// CP-visible at once; the guest-visible write (and the interrupt when asked) is the port's job, through Back::DeferGuestWrite
	// at completion of `tick`. true: deferred, interrupt included. false: nothing done; Back writes now and runs the interrupt plan.
	virtual bool Write(Back&, const LabelWrite&) = 0;
	// WRITE_DATA split rule: true when a pending label overlaps [addr, addr+size) (the write is then deferred like a label).
	virtual bool PendingOverlaps(uint64_t addr, uint64_t size) = 0;
	// A CP write landed on the bytes (supersedes pending labels there).
	virtual void NoteCpWrite(uint64_t addr, uint64_t size) = 0;
	// The same bytes went onto the GPU timeline (renderer->write_data accepted them): the wait journal's food.
	virtual void NoteTimelineWrite(uint64_t addr, const void* data, uint64_t size) { (void)addr; (void)data; (void)size; }
	// A GPU-timeline write took the bytes: drop CP-visible labels over them.
	virtual void DropCpVisible(uint64_t addr, uint64_t size) = 0;
	// The label policy for stream writes of one word (psm_seam_sync.mm FillLabel / TryWriteDataGpu + WriteLabel).
	// Fill: a DMA fill of 4 or 8 bytes. true: done (written at record time, deferred behind a pending label, or filled on the
	// GPU timeline as a label). false: the caller sends the renderer's general fill.
	virtual bool Fill(Back&, uint64_t addr, uint64_t size, uint32_t value) { (void)addr; (void)size; (void)value; return false; }
	// WriteWord: a WRITE_DATA of 4 or 8 bytes. Done: on the timeline as a label. Cpu: the caller's CPU path (behind a visible
	// label, else written now). Gpu: the caller asks Renderer::write_data, as for any other size.
	enum class Word : uint8_t { Gpu, Cpu, Done };
	virtual Word WriteWord(Back&, uint64_t addr, const uint32_t* data, uint32_t size) { (void)addr; (void)data; (void)size; return Word::Gpu; }
};
class WaitsPort {
public:
	virtual ~WaitsPort() = default;
	virtual Result WaitRegMem(Back&, const WaitRegMemOp&)  = 0;
	virtual Result Predication(Back&, const PredicationOp&) = 0;
	virtual Result CondExec(Back&, const CondExecOp&)       = 0;
	virtual Result Branch(Back&, const BranchOp&)           = 0;
};
class FlipsPort {
public:
	virtual ~FlipsPort() = default;
	virtual void   Flip(Back&, const FlipOp&)            = 0; // present at the packet, label by the split-flip rule, deferred completion
	virtual Result WaitFlipDone(Back&, const WaitFlipDoneOp&) = 0;
	virtual void   PrepareCpuFlip(Back&, uint64_t request_id) = 0;
};

struct Deps {
	LabelsPort* labels = nullptr; // null: NullLabels (plain write at completion)
	WaitsPort*  waits  = nullptr; // null: NullWaits (every wait passes, predication 0)
	FlipsPort*  flips  = nullptr; // null: NullFlips
};

struct Options {
	uint32_t eop_flush_batch  = 64;   // KYTY_EOP_FLUSH_BATCH
	uint32_t eop_flush_packets = 256; // KYTY_EOP_FLUSH_PACKETS (ops since the last flush, at an EOP)
	uint32_t idle_flush_draws = 8;    // KYTY_IDLE_FLUSH_DRAWS (0 = off)
	uint32_t gfx_slice_draws  = 128;  // KYTY_GFX_SLICE_DRAWS (0 = off)
	bool     occlusion_always_visible = true; // EVENT_WRITE 0x39 without a renderer query path: publish "visible"
	bool     lod_stats_gpu    = false;
	bool     bundle_compact   = false;
	bool     stream_labels = true;     // KEEL_CP_STREAM_LABELS: 4/8-byte DMA fills and WRITE_DATA ask LabelsPort::Fill / WriteWord first
	bool     indirect_threads = true;  // KEEL_CP_INDIRECT_THREADS: DISPATCH_INDIRECT with thread counts -> CP read + direct dispatch
	bool     draw_stage       = false; // KEEL_CP_DRAW_STAGE: Renderer::draw_packet before every op (DrawPacketFence)
	bool     flush_ask        = false; // KEEL_CP_FLUSH_ASK: an optional submit asks Renderer::slice_end (psm's hold / dry rule), as Kyty's
	                                   // BufferFlush does (CommandScheduler::Flush under psm); off: it commits (Renderer::flush)
	bool     carry_ask        = false; // KEEL_CP_CARRY_ASK: FlushCarry asks the slice rule (pass open) while the carried tick is open
	bool     slice_drain      = false; // KEEL_CP_SLICE_DRAIN: SliceEnd drains the renderer's draw stage (drain_draws) before it asks
	                                   // slice_end, as Kyty's CommandScheduler::Flush does under psm. Without it psm answers from a pass
	                                   // state the stage has not reached yet (queued draws), commits, and its Flush then records the
	                                   // queued draws and cuts the pass at the commit (a store + load of every target).
	bool     query_order      = false; // KEEL_CP_QUERY_ORDER: EVENT_WRITE 0x39 asks Renderer::query_result first (the answer on the
	                                   // GPU timeline, batched) and a WRITE_DATA of zeros over query memory asks queue_query_clear
	                                   // before draw_packet (queued: the stage is not drained); Kyty graphicsRun ExecEventWrite /
	                                   // ExecuteOp under psm. Off: the CP writes both at once.
	bool     queue_indirect   = false; // NPS5_PSM_QUEUE_INDIRECT: keep the draw stage open (kDrawPacketKeeps) for GPU-read indirect
	                                   // draws (native indirect, no count_addr, valid args/count); re-fence if draw_indirect refuses.
	bool     ask_cache        = false; // KEEL_CP_ASK_CACHE: reuse a Hold once within an unchanged queue and submission.
	static Options From(const Config&) noexcept;
};

// NPS5_PSM_QUEUE_INDIRECT (default off) && NPS5_PSM_NATIVE_INDIRECT (default on), matching psm_draw.mm QueueIndirect().
[[nodiscard]] bool QueueIndirectFromGetter(const char* (*get)(const char*)) noexcept;
// KEEL_CP_ASK_CACHE (default off).
[[nodiscard]] bool AskCacheFromGetter(const char* (*get)(const char*)) noexcept;
// True when a DrawIndirect / DrawIndirectMulti op is eligible for the queued GPU indirect path without a pre-fence.
[[nodiscard]] bool IndirectOpCanKeepFence(OpKind k, const DrawIndirectOp& op, bool has_regs, bool has_draw_indirect) noexcept;

// Pure cache-reuse rule for KEEL_CP_ASK_CACHE: matches psm_flush.h AskFlush idle thresholds so a cached Hold never
// suppresses a Commit when the GPU runs dry (backlog < 1 in pass, < lazy outside pass) or state changes.
struct HoldAskState {
	bool     valid     = false;
	bool     pass_open = false;
	uint64_t activity  = 0;
	uint64_t tick      = 0;
	uint64_t gpu_tick  = 0;
	uint64_t op_seq    = 0;
	uint64_t pass_serial = 0;
};
[[nodiscard]] constexpr uint64_t AskCacheBacklog(uint64_t tick, uint64_t gpu_tick) noexcept {
	return (tick > 0 && tick - 1u > gpu_tick) ? (tick - 1u - gpu_tick) : 0u;
}
[[nodiscard]] constexpr uint64_t AskCacheMinBacklog(bool pass_open, int64_t lazy_lead) noexcept {
	if (pass_open) return 1u;
	return lazy_lead > 0 ? static_cast<uint64_t>(lazy_lead) : 2u;
}
[[nodiscard]] constexpr bool AskCacheCanReuse(const HoldAskState& c, bool held, bool pass_open, uint64_t activity,
                                              uint64_t tick, uint64_t gpu_tick, uint64_t op_seq,
                                              int64_t lazy_lead) noexcept {
	if (!c.valid || !held || lazy_lead <= 0) return false;
	if (c.op_seq != op_seq || c.activity != activity || c.tick != tick || c.gpu_tick != gpu_tick || c.pass_open != pass_open)
		return false;
	return AskCacheBacklog(tick, gpu_tick) >= AskCacheMinBacklog(pass_open, lazy_lead);
}
[[nodiscard]] constexpr bool OpInvalidatesAskCache(OpKind k) noexcept {
	switch (k) {
		case OpKind::WaitRegMem: case OpKind::ReadCheck: case OpKind::StreamBegin: case OpKind::StreamEnd:
		case OpKind::LockstepRead: case OpKind::Count:
			return false;
		default:
			return true;
	}
}

// What an op touches, for the renderer's draw stage (psm_stage.h DrawPacket; port of CommandProcessor::ExecuteOp's rule):
// kDrawPacketKeeps: queued draws may stay queued (direct draws; waits, whose reads settle by themselves; events, whose
// barriers go with the next draw; ops that do nothing). kDrawPacketLabel: an end-of-pipe label. Anything else: 32 + kind,
// the stage records its queued draws first. Without the call on the recording thread psm queues no draw at all.
inline constexpr uint32_t kDrawPacketKeeps = 0xffu, kDrawPacketLabel = 93u;
[[nodiscard]] constexpr uint32_t DrawPacketFence(OpKind k) noexcept {
	switch (k) {
		case OpKind::DrawIndex: case OpKind::DrawAuto: case OpKind::WaitRegMem: case OpKind::EventWrite:
		case OpKind::ReadCheck: case OpKind::StreamBegin: case OpKind::StreamEnd: case OpKind::LockstepRead:
		case OpKind::Count:
			return kDrawPacketKeeps;
		case OpKind::EndOfPipe: case OpKind::ReleaseMem: return kDrawPacketLabel;
		default: return 32u + static_cast<uint32_t>(k);
	}
}

struct Env { // what the recorder tells Back per op beyond the op itself
	const Regs* regs = nullptr; // the draw/dispatch snapshot (op.header->snapshot resolved by sched), null otherwise
	bool        async_queue = false;
	bool        other_queue_runnable = false; // sched: another queue has runnable work (slice yield rule)
	int         event_id = 0;                 // the queue's interrupt event id (EOP interrupts)
};

struct Outcome {
	Result result {};
	bool   yield_slice = false; // the graphics slice should end after this packet
};

// Pure flush bookkeeping (no renderer): the batching rules of design 4.4 / Kyty's BufferFlushForEop, MaybeFlushIdleGpu, MaybeYieldSlice.
class FlushPolicy {
public:
	explicit FlushPolicy(const Options& o) : m_o(o) {}
	// An EOP request was made; true: take a flush now (caller still checks pass_open).
	bool OnEop() noexcept;
	void OnFlushTaken() noexcept { m_eop_requests = 0; }
	// A draw (dispatch = false) or dispatch was recorded. `tick` = renderer current tick, `gpu_tick` = newest completed tick.
	// true: submit early (the GPU is idle and the recording has enough work).
	bool OnDraw(bool dispatch, uint64_t tick, uint64_t gpu_tick, bool in_pass) noexcept;
	bool OnSliceDraw(bool other_runnable) noexcept; // true: yield
	void ResetSlice() noexcept { m_slice = 0; }
private:
	Options  m_o;
	uint32_t m_eop_requests = 0, m_idle_draws = 0, m_slice = 0;
	uint64_t m_idle_tick = ~0ull;
};

// Pure decode of an end-of-pipe packet (Kyty's WriteAtEndOfPipe<T> selector tables). ok = false: a form Kyty EXITs on.
struct EopDecision {
	enum class Kind : uint8_t { Label, Gds, InterruptOnly } kind = Kind::Label;
	bool     ok = false;
	uint8_t  bytes = 0;     // label size 4 or 8
	bool     clock = false; // value = reference clock sample
	bool     writeback = false;
	bool     interrupt = false;
	bool     dropped = false; // INT_SEL=1 on the graphics queue: the "dropped label" form (no barrier, label carries the interrupt)
	uint32_t gds_offset = 0, gds_dwords = 0;
	Keel::Front::EopVariant variant = Keel::Front::EopVariant::Write32;
};
[[nodiscard]] EopDecision DecodeEop(const EndOfPipeOp&, bool async_queue) noexcept;
// RELEASE_MEM body -> the EndOfPipeOp the handler produced (after its barrier/interrupt-only forms). barrier: emit ComputeRelease.
struct ReleaseMemPlan {
	enum class Form : uint8_t { InterruptOnly, DroppedLabel, EndOfPipe } form = Form::InterruptOnly;
	bool       barrier = false;
	bool       flush_after = false; // BufferFlushForEop after it
	EndOfPipeOp eop {};             // Form::EndOfPipe
	uint32_t   data_sel = 0, interrupt_selector = 0, context = 0;
	uint64_t   dst = 0, value = 0;
	bool       ok = true;
};
[[nodiscard]] ReleaseMemPlan DecodeReleaseMem(const ReleaseMemOp&) noexcept;

class Back {
public:
	Back(const Renderer* r, const Ports* p, const Options& o, const Deps& d = {});
	~Back();
	Back(const Back&)            = delete;
	Back& operator=(const Back&) = delete;

	// One op, in stream order. Transport ops (StreamBegin/End) are handled by sched, not here.
	Outcome Execute(const OpView& op, const Env& env);

	// Submission start/end bookkeeping (sched calls these around a submission's ops).
	void BeginSubmission() noexcept; // new submission id
	void EndSubmission() noexcept;  // a submission that ends inside an open pass carries its recording to the next graphics slice

	// Slice end (design 3.2 rule 4): renderer->slice_end(idle) -> Commit / Hold / Wait, remembered by HoldTracker. idle: nothing was
	// recorded since the last held answer (activity unchanged). Regression: slice end in a pass holds its flush (10cc20d71 family).
	FlushAnswer SliceEnd() noexcept;
	// Held flush (HoldTracker): a flush was held at a slice end; sched releases it before the recorder sleeps.
	[[nodiscard]] bool HeldFlushPending() const noexcept { return m_hold.held; }
	void               ReleaseHeld() noexcept;   // ReleaseHeldFlush: submit the held recording now
	// Carry: a submission ended inside a pass (e289d19e5): the next graphics slice goes on recording it; a compute slice (or an
	// idle recorder) first ends the carry with FlushCarry.
	// KEEL_CP_CARRY_ASK: pending only while the carried tick is still the open one (Kyty SubmitDefer::CarryPending): a commit
	// made since (any cause, the renderer's own included) took the carried recording.
	[[nodiscard]] bool CarryPending() const noexcept { return m_carry && (!m_o.carry_ask || CarryTickOpen()); }
	void               FlushCarry() noexcept;
	uint64_t SubmissionId() const noexcept { return m_submit_id; }
	// KEEL_CP_WAIT_ASK: a suspended wait asks that its slice end with SliceEnd even without progress. Take: read and clear.
	void RequestAsk() noexcept { m_ask = true; m_ask_cache.valid = false; }
	[[nodiscard]] bool TakeAsk() noexcept { const bool a = m_ask; m_ask = false; return a; }

	void SetDeps(const Deps& d) noexcept { m_d = d; if (!m_d.labels) m_d.labels = m_null_labels; if (!m_d.waits) m_d.waits = m_null_waits; if (!m_d.flips) m_d.flips = m_null_flips; }
	// design 2.2: renderer->on_cpu_read (settle what the GPU owes), then ports->copy_out. false: not readable.
	bool ReadGuestForCp(uint64_t addr, void* dst, uint64_t size);
	template <typename T> T ReadGuestForCp(uint64_t addr) { T v {}; ReadGuestForCp(addr, &v, sizeof(T)); return v; }
	// Reads without settling what the GPU owes there (Kyty ReadGuestNow): for WAIT_REG_MEM, which is asked again until the value
	// is there (KEEL_CP_WAIT_NOW).
	bool ReadGuestNow(uint64_t addr, void* dst, uint64_t size);

	// Writes through ports->write (tells the renderer) and notes the labels port.
	bool CpWrite(uint64_t addr, const void* data, uint64_t size);
	// "when the tick completed, write these bytes, then wake the address": the guest-visible half of a split label.
	// interrupt: after the write, ports->interrupt(event_id, context). Runs on the renderer's completion runner via defer_priority.
	void DeferGuestWrite(uint64_t addr, uint64_t value, uint32_t bytes, bool interrupt = false, int event_id = 0, uint32_t context = 0);
	// Reconnecting the same link is also a reset. For an in-place renderer reset without
	// reconnecting, the owner must notify us even if all mirrored counters were restored.
	void SetLink(const StreamLink* l) noexcept { m_link = l; OnRendererReset(); }
	void OnRendererReset() noexcept { InvalidateAskCache(); }
	// Called after every flush the back took (MaybeFlush, ReleaseHeld, FlushCarry, a Commit answer of SliceEnd): the lead bound hook.
	void SetFlushHook(void (*fn)(void*), void* ctx) noexcept { m_flush_hook = fn; m_flush_hook_ctx = ctx; }

	// The EOP effects of one decoded plan (see keel/front_eop.h); public so flips reuse it for their completion.
	void EndOfPipeEffects(Keel::Front::EopVariant v, int event_id, uint32_t context_id, uint64_t flip_request);

	int             EventId() const noexcept { return m_event_id; } // the queue's interrupt event of the op being executed
	const Renderer* Rend() const noexcept { return m_r; }
	const Ports*    Prt() const noexcept { return m_p; }
	uint32_t        NumInstances() noexcept;          // instance state (Kyty NumInstances)
	uint32_t        InstancesKnown() const noexcept { return m_num_instances; }
	const FlushPolicy& Flush() const noexcept { return m_flush; }
	// Flush once if the recording is not inside a pass; returns whether a flush happened.
	bool            MaybeFlush(FlushCause c, bool force) noexcept;

	struct Pending { uint64_t args_addr; uint32_t stride, max_count; uint64_t count_addr; };

private:
	Outcome DrawIndex(const OpView&, const Env&);
	Outcome DrawAuto(const OpView&, const Env&);
	void    DrawIndirect(const OpView&, const Env&, bool multi, bool fence_kept);
	void    CpuIndirectOne(const DrawIndirectOp&, const Env&, uint64_t args_addr);
	void    Dispatch(const OpView&, const Env&);
	void    EndOfPipe(const EndOfPipeOp&, const Env&);
	void    ReleaseMem(const ReleaseMemOp&, const Env&);
	void    EventWrite(const EventWriteOp&, const Env&);
	void    WriteData(const WriteDataOp&, const uint32_t* src);
	bool    QueueQueryClear(const WriteDataOp&, const uint32_t* src); // KEEL_CP_QUERY_ORDER
	void    ReferenceClock(const ReferenceClockOp&);
	void    DmaData(const DmaDataOp&);
	void    LodStats(const LodStatsOp&);
	void    BundleCompact(const BundleCompactOp&); // KYTY_BUNDLE_COMPACT: the compaction kernel's dispatch, done by the CPU
	void    AfterDraw(bool dispatch, const Env&, Outcome&);
	bool    PassOpen() const noexcept;

	const Renderer* m_r;
	const Ports*    m_p;
	Options         m_o;
	Deps            m_d;
	FlushPolicy     m_flush;
	Keel::Front::HoldTracker m_hold;
	uint32_t                 m_held_checks = 0; // KEEL_CP_FLUSH_ASK: draws (dispatches x4) since the held submit was last looked at
	uint64_t        m_submit_id = 0;
	int             m_event_id = 0;
	OpKind          m_cur_kind = OpKind::Count; // the op being executed (Count: none, e.g. a front read); KEEL_CP_READ_LOG
	bool            m_carry = false;
	uint64_t        m_carry_tick = 0; // KEEL_CP_CARRY_ASK: the open tick when the carry began
	[[nodiscard]] uint64_t OpenTick() const noexcept {
		if (m_link != nullptr && m_link->tick != nullptr) return m_link->tick->load(std::memory_order_relaxed);
		return m_r->current_tick != nullptr ? m_r->current_tick() : 0;
	}
	[[nodiscard]] uint64_t GpuTick() const noexcept {
		if (m_link != nullptr && m_link->gpu_tick != nullptr) return m_link->gpu_tick->load(std::memory_order_relaxed);
		return m_r->known_gpu_tick != nullptr ? m_r->known_gpu_tick() : 0;
	}
	[[nodiscard]] bool HasAskCacheSources() const noexcept {
		const bool has_cur = (m_link != nullptr && m_link->tick != nullptr) || m_r->current_tick != nullptr;
		const bool has_gpu = (m_link != nullptr && m_link->gpu_tick != nullptr) || m_r->known_gpu_tick != nullptr;
		const bool has_pass = m_link != nullptr && m_link->pass_open != nullptr;
		return has_cur && has_gpu && has_pass && m_r->activity != nullptr;
	}
	[[nodiscard]] bool CarryTickOpen() const noexcept { return OpenTick() == m_carry_tick; }
	[[nodiscard]] uint64_t PassSerial() const noexcept {
		return m_link && m_link->pass_serial ? *m_link->pass_serial : 0;
	}
	bool            m_ask = false; // KEEL_CP_WAIT_ASK
	// Only the recorder reads/writes the cached answer (including valid) and sequence.
	// A front-thread settle posts an invalidation. Consume it before lookup, never after
	// slice_end, so a settle during an ask survives publication of the new Hold.
	void InvalidateAskCache() noexcept {
		if (m_o.ask_cache) m_ask_invalidated.store(true, std::memory_order_release);
	}
	std::atomic<bool> m_ask_invalidated {false};
	HoldAskState    m_ask_cache;
	uint64_t        m_ask_op_seq = 0;
	uint32_t        m_ask_queue = 0;
	bool            m_ask_async = false, m_ask_other_runnable = false;
	uint32_t        m_num_instances = 1;
	std::vector<Pending> m_pending;
	uint64_t        m_synthetic_occlusion = 0;
	uint32_t        m_bundle_lines = 0; // log lines printed by BundleCompact (at most 16 a run)
	const StreamLink* m_link = nullptr;
	void (*m_flush_hook)(void*) = nullptr; void* m_flush_hook_ctx = nullptr;
	void NoteFlushed() noexcept { if (m_flush_hook != nullptr) m_flush_hook(m_flush_hook_ctx); }
	// default ports
	LabelsPort* m_null_labels; WaitsPort* m_null_waits; FlipsPort* m_null_flips;
};

} // namespace Keel::Cp::back

#endif // KEEL_CP_BACK_H_
