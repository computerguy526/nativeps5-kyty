// SPDX-License-Identifier: GPL-2.0-only
// keel_cp back: the real LabelsPort / WaitsPort / FlipsPort, built on the pure cores (labels.h, waits.h, flip.h). Part back.
// One EngineCore per CP (all queues): it owns the label engine, the wait journal, the predicate and the flip part, and is what
// Back::Deps points at.
#ifndef KEEL_CP_BACK_PORTS_H_
#define KEEL_CP_BACK_PORTS_H_

#include "keel/cp/back.h"
#include "keel/cp/flip.h"
#include "keel/cp/labels.h"
#include "keel/cp/waits.h"

namespace Keel::Cp::back {

struct CoreOptions {
	bool journal = true;            // KYTY_CP_WAIT_JOURNAL
	bool split_write_data = true;   // KYTY_LABEL_SPLIT_WRITE_DATA
	bool split_flips = true;        // KYTY_LABEL_SPLIT_FLIPS
	bool flip_watermark = false;    // KYTY_FLIP_WATERMARK
	int  predication_no_drain = 0;  // KYTY_PREDICATION_NO_DRAIN
	void (*notify_progress)() = nullptr; // sched's NotifyProgress: a label completed, a suspended queue may run
};

class EngineCore final : public LabelsPort, public WaitsPort, public FlipsPort {
public:
	struct FlipUser { EngineCore* core; Back* back; };
	EngineCore(Back& back, const CoreOptions& o);
	Deps AsDeps() noexcept { return {this, this, this}; }
	labels::Engine& Engine() noexcept { return m_engine; }
	class Keel::Cp::Flip& FlipPart() noexcept { return m_flip; }

	// LabelsPort
	bool Write(Back&, const LabelWrite&) override;
	bool PendingOverlaps(uint64_t addr, uint64_t size) override;
	void NoteCpWrite(uint64_t addr, uint64_t size) override;
	void DropCpVisible(uint64_t addr, uint64_t size) override;
	void NoteTimelineWrite(uint64_t addr, const void* data, uint64_t size) override;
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
	void OnTickBoundary(uint64_t tick) { m_engine.RegisterQueued(tick); }

private:
	bool ReadValue(Back&, uint64_t addr, uint32_t size, uint64_t* value);
	Back&           m_back;
	CoreOptions     m_o;
	labels::Engine  m_engine;
	waits::Journal  m_journal;
	waits::Predicate m_predicate;

	FlipUser m_user;
	class Keel::Cp::Flip m_flip;
	FlipWaitState   m_flip_wait;
};

} // namespace Keel::Cp::back
#endif
