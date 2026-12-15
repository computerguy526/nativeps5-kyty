// SPDX-License-Identifier: GPL-2.0-only
// keel_cp back: the real LabelsPort / WaitsPort / FlipsPort, built on the pure cores (labels.h, waits.h, flip.h). Part back.
// One EngineCore per CP (all queues): it owns the label engine, the wait journal, the predicate and the flip part, and is what
// Back::Deps points at.
#ifndef KEEL_CP_BACK_PORTS_H_
#define KEEL_CP_BACK_PORTS_H_

#include <atomic>
#include <mutex>

#include "keel/cp/back.h"
#include "keel/cp/flip.h"
#include "keel/cp/labels.h"
#include "keel/cp/waits.h"
#include "keel/stall.h"

namespace Keel::Cp::back {

struct CoreOptions {
	bool journal = true;            // KYTY_CP_WAIT_JOURNAL
	bool split_write_data = true;   // KYTY_LABEL_SPLIT_WRITE_DATA
	bool split_flips = true;        // KYTY_LABEL_SPLIT_FLIPS
	bool flip_watermark = false;    // KYTY_FLIP_WATERMARK
	int  predication_no_drain = 0;  // KYTY_PREDICATION_NO_DRAIN
	bool labels_auto = false;       // NPS5_PSM_LABELS=auto (else the split policy)
	bool label_reset = false;       // NPS5_PSM_LABEL_RESET
	bool predication_clean = true;  // KEEL_CP_PRED_CLEAN: mode 2 asks Renderer::gpu_write_pending for the "clean read" half of its rule
	bool flip_hooks = true;
	bool wait_ask = false;          // KEEL_CP_WAIT_ASK: a failed wait on an open-tick label / owed word asks at the slice end (Back::RequestAsk), no forced commit
	bool wait_now = false;          // KEEL_CP_WAIT_NOW: WAIT_REG_MEM reads the word without settling GPU work (Kyty ReadGuestNow)         // KEEL_CP_FLIP_HOOKS: Ports::after_flip at every flip's frame boundary
	bool label_order = false;       // KEEL_CP_LABEL_ORDER: deferred label writes to the same address apply in registration order
	bool wait_trace = false;        // KEEL_CP_WAIT_TRACE: bounded wait/producer trace ring + full stuck dump
	void (*notify_progress)() = nullptr; // sched's NotifyProgress: a label completed, a suspended queue may run
	void (*dump_stuck)(void* ctx, uint64_t wait_addr, uint32_t wait_size) = nullptr; // KEEL_CP_WAIT_TRACE: dump queue heads + pending producers
	void* dump_stuck_ctx = nullptr;
};

// Threads: the ports are called on the CP's recorder thread; Complete runs on the renderer's completion runner (another thread
// under psm). The label table, the word policy and the journal are plain containers, so every use of them is under Mu()
// (Kyty's table sat under m_queue_mutex). The lock is never held across a renderer or port call that may wait for the GPU.
class EngineCore final : public LabelsPort, public WaitsPort, public FlipsPort {
public:
	struct FlipUser { EngineCore* core; Back* back; };
	EngineCore(Back& back, const CoreOptions& o);
	~EngineCore();
	Deps AsDeps() noexcept { return {this, this, this}; }
	labels::Engine& Engine() noexcept { return m_engine; } // callers on a second thread hold Mu()
	std::mutex&     Mu() noexcept { return m_mu; }
	// A label recorded over [addr, addr+size): the wait-journal values under it are older than it (caller holds Mu()).
	void RetireJournalLocked(uint64_t addr, uint64_t size) { m_journal.Forget(addr, size); }
	[[nodiscard]] uint64_t Completions() const noexcept { return m_completions.load(std::memory_order_relaxed); }
	// Label completions whose guest write was refused: the address lies outside the guest window (GuestWindow).
	[[nodiscard]] uint64_t RefusedWrites() const noexcept { return m_refused_writes.load(std::memory_order_relaxed); }
	class Keel::Cp::Flip& FlipPart() noexcept { return m_flip; }

	// LabelsPort
	bool Write(Back&, const LabelWrite&) override;
	bool PendingOverlaps(uint64_t addr, uint64_t size) override;
	void NoteCpWrite(uint64_t addr, uint64_t size) override;
	void DropCpVisible(uint64_t addr, uint64_t size) override;
	void NoteTimelineWrite(uint64_t addr, const void* data, uint64_t size) override;
	bool Fill(Back&, uint64_t addr, uint64_t size, uint32_t value) override;
	Word WriteWord(Back&, uint64_t addr, const uint32_t* data, uint32_t size) override;
	// WaitsPort
	Result WaitRegMem(Back&, const WaitRegMemOp&) override;
	Result Predication(Back&, const PredicationOp&) override;
	Result CondExec(Back&, const CondExecOp&) override;
	Result Branch(Back&, const BranchOp&) override;
	// FlipsPort
	void   Flip(Back&, const FlipOp&) override;
	Result WaitFlipDone(Back&, const WaitFlipDoneOp&) override;
	void   PrepareCpuFlip(Back&, uint64_t request_id) override;

	// Completion of a table label on the completion runner (public for tests).
	void Complete(labels::LabelId id, bool interrupt, int event_id, uint32_t context);
	// Register the timeline writes queued during the last tick at a tick boundary (sched calls it at flush).
	void OnTickBoundary(uint64_t tick) { std::lock_guard<std::mutex> g(m_mu); m_engine.RegisterQueued(tick); }

	// Diagnostic: the label events of late (a ring), printed when a WAIT_REG_MEM stays unanswered for 2 s ("[keel-cp] wait stuck").
	struct LabelEvent { char kind; uint8_t bytes; uint64_t addr, value, tick; };
	[[nodiscard]] uint64_t StuckReports() const noexcept { return m_stuck_reports; }
	// The stall supervisor's question (try-lock): the oldest label owed to the game (public for tests).
	static bool DebtThunk(void* ctx, Stall::Debt& out);

private:
	labels::Action Decide(Back&, uint64_t addr, uint32_t size, uint64_t value);
	void AddTimeline(Back&, uint64_t addr, uint32_t size, uint64_t value, bool drop_visible);
	uint64_t m_decides = 0; // under Mu()
	bool ReadValue(Back&, uint64_t addr, uint32_t size, uint64_t* value, bool now = false);
	void NoteEvent(char kind, uint64_t addr, uint32_t bytes, uint64_t value, uint64_t tick);
	void ReportStuck(Back&, const WaitRegMemOp&, const waits::WaitInput&, const waits::WaitEval&, uint64_t owed_tick);
	void NoteSuspension(uint64_t addr, int cls, bool passed); // keeldrain diagnostics (recorder thread only)
	struct SuspSlot { uint64_t addr = 0; int cls = 0; uint64_t since = 0; };
	SuspSlot m_susp[16] {};
	struct StuckSlot { uint64_t addr = 0, since_ns = 0; bool said = false; int stall = -1; }; // stall: the supervisor's slot (KEEL_STALL_WATCH)
	struct WaitTraceLast {
		uint32_t q = UINT32_MAX;
		uint64_t sub = 0, packet = 0, addr = 0, value = 0, ref = 0, tick = 0, inversions = 0;
		uint8_t  owed = 0, ask = 0, held = 0, carry = 0;
		bool     valid = false;
	};
	bool            ShouldTraceWaitFail(const waits::WaitTraceEntry& e) noexcept;
	void            ClearTraceWaitFail(uint64_t addr) noexcept;
	LabelEvent      m_events[256] {};
	uint64_t        m_event_count = 0;
	StuckSlot       m_stuck[8] {};   // one per waited word (several queues wait at once)
	WaitTraceLast   m_last_wait_fail[8] {};
	uint64_t        m_stuck_reports = 0;
	Back&           m_back;
	CoreOptions     m_o;
	std::mutex      m_mu;            // m_engine, m_journal, the diagnostic ring
	std::atomic<uint64_t> m_refused_writes {0};
	std::atomic<uint64_t> m_completions {0}; // labels completed so far (a wait that failed across one evaluates again)
	labels::Engine  m_engine;
	waits::Journal  m_journal;
	waits::Predicate m_predicate;

	FlipUser m_user;
	class Keel::Cp::Flip m_flip;
	FlipWaitState   m_flip_wait;
};

} // namespace Keel::Cp::back
#endif
