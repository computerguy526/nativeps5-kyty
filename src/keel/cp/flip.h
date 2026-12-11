// SPDX-License-Identifier: GPL-2.0-only
#ifndef KEEL_CP_FLIP_H_
#define KEEL_CP_FLIP_H_

// keel_cp flip part (design 4.4, 4.5, 3.2 rule 5): the R_FLIP packet forms, WAIT_FLIP_DONE, CPU flip preparation
// (sceVideoOutSubmitFlip) and the flip watermark. Pure logic over keel/cp_ports.h and keel/render.h; no Kyty header.
// The end-of-pipe composition is keel/front_eop.h (EopPlanFor): this file runs the flip rows of that table, it does not
// restate them. Behaviour reference: CommandProcessor::ExecFlip / ExecWaitFlipDone / PrepareCpuFlip and
// Sync::PrepareVideoOutFlip in the live configuration (KYTY_LABEL_SPLIT_FLIPS=1, KYTY_FLIP_WAIT_MODE=suspend).
//
// Threading: everything here runs on the recorder (the thread that records render.h calls). The completion closures run
// on the renderer's completion runner. SubmitIntake() is the one function a game thread calls.

#include <cstdint>

#include "keel/cp/ops.h"
#include "keel/cp_ports.h"
#include "keel/render.h"

namespace Keel::Cp {

inline constexpr uint64_t kNoWatermark = UINT64_MAX;
inline constexpr int      kVideoOutErrorFlipQueueFull = -2144796654; // SCE_VIDEO_OUT_ERROR_FLIP_QUEUE_FULL 0x80290012

// R_FLIP body (5 dwords after the header) -> {handle, index, mode, arg}.
struct FlipInfo { int32_t handle = 0, index = 0, mode = 0; int64_t arg = 0; };
[[nodiscard]] FlipInfo DecodeFlipBody(const uint32_t* body5) noexcept;

// Per recorder queue state of WAIT_FLIP_DONE (Kyty: m_flip_wait_suspended).
struct FlipWaitState { bool suspended = false; };

// What the back lends the flip part. Callbacks take `user`. Any may be null where noted.
struct FlipHooks {
	void* user = nullptr;
	// The flip's label by the split-flip rule: true = deferred (written on completion, the interrupt after it when
	// `interrupt`); false = the caller writes it now. Null = never deferred. Back wires labels.cpp here.
	bool (*defer_label)(void* user, uint64_t dst, uint32_t value, bool interrupt) = nullptr;
	// Write the label now through ports->write and tell the renderer (CP-visible at once). Required for Label forms.
	void (*write_label_now)(void* user, uint64_t dst, uint32_t value) = nullptr;
	// Submit what is recorded (scheduler Flush) ; `suspending`: a WAIT_FLIP_DONE that really suspends (fix 6bd9ebf5d).
	void (*flush)(void* user, bool suspending) = nullptr;
	// The frame-boundary hooks after a flip (live switches, scene skip, decision stats, page manager, rt kernels).
	void (*after_flip)(void* user) = nullptr;
	// Statistics / flight-recorder notes.
	void (*note)(void* user, const char* what, uint64_t a, uint64_t b) = nullptr;
};

struct FlipConfig {
	bool split_flips      = true;  // KYTY_LABEL_SPLIT_FLIPS
	bool watermark        = false; // KYTY_FLIP_WATERMARK
	uint32_t queue_full_retries = 100000; // a bound where Kyty loops forever; exceeded -> FlipStatus::QueueStuck
};

enum class FlipStatus : uint8_t { Ok, BadEopEvent, SubmitFailed, QueueStuck, NoRenderer };

struct FlipResult { FlipStatus status = FlipStatus::Ok; uint64_t request_id = 0; int sce_error = 0; uint32_t queue_full_waits = 0; };

class Flip {
public:
	Flip(const Renderer* renderer, const Ports* ports, const FlipConfig& cfg, const FlipHooks& hooks) noexcept
	    : m_r(renderer), m_p(ports), m_cfg(cfg), m_h(hooks) {}

	// The flip watermark of a graphics submission, taken on the submitting thread: the id the next request will get, or
	// kNoWatermark when disabled. Any thread.
	[[nodiscard]] uint64_t TakeWatermark() const;

	// R_FLIP, the three forms. Recorder thread, at the packet.
	// interrupt_event_id: the queue's interrupt event (Kyty m_interrupt_event_id), used by the flip+interrupt form.
	FlipResult ExecFlip(const FlipOp& op, int interrupt_event_id = 0);

	// CPU flip (SubmitFlipPreparation), at its admission position on queue 0.
	FlipResult ExecCpuFlip(uint64_t request_id);

	// WAIT_FLIP_DONE: true = passed, false = the queue suspends (the packet is parsed again later).
	bool ExecWaitFlipDone(const WaitFlipDoneOp& op, FlipWaitState& state);

	// reserve + prepare of a GPU flip with the queue-full policy (ports->flip_wait_slot, retry). Exposed for tests.
	FlipResult SubmitFlipRequest(int handle, int index, int mode, int64_t arg);

private:
	void RunPlanTail(uint64_t request_id, bool flip, bool interrupt, int event_id, uint32_t context_id, bool eop_kind);
	void FrameBoundary();
	const Renderer*  m_r;
	const Ports*     m_p;
	FlipConfig       m_cfg;
	FlipHooks        m_h;
};

} // namespace Keel::Cp

#endif // KEEL_CP_FLIP_H_
