// SPDX-License-Identifier: GPL-2.0-only
// keel_cp front glue (part front): the slice runner the scheduler calls (parse with Front, execute with Back, answer lockstep ops,
// suspend on a failed wait) and the shadow FrontRef adapter. RegisterFront() installs both: call it before Keel::Cp::Start.
#ifndef KEEL_CP_FRONT_GLUE_H_
#define KEEL_CP_FRONT_GLUE_H_

#include "keel/cp/cp_glue.h"
#include "keel/cp/shadow.h"

namespace Keel::Cp {
// glue::SetFront(the slice runner) and shadow::SetFrontRefFactory(the FrontRef adapter). Idempotent.
using RegsHasher = shadow::RegsDigest (*)(const Libs::Graphics::HW::Context&, const Libs::Graphics::HW::UserConfig&, const Libs::Graphics::HW::Shader&);
// `hasher`: shadow::HashRegs (shadow_kyty.cpp, keel_gpu only) for the KEEL_CP=2 reference; null: the register digest is not filled.
void RegisterFront(RegsHasher hasher = nullptr);
// Guest memory is host memory at guest + bias (nativeps5: 2^40; 0 where guest == host, the default). Every address keel_cp is
// handed is a GUEST address: Submit()'s buffers, the addresses inside packets. The front turns the ones it parses from (the
// submission's root buffer, INDIRECT_BUFFER / COND_EXEC callees) into host pointers with this bias; everything else goes through
// the ports as guest addresses. Call before the first Submit and before the first shadow stream (the owner of the guest space
// knows the bias; keel_cp never asks Kyty).
// The GPU tick a finished submission notes for FrameEnd's wait (sched m_consumed_ticks). With KEEL_CP_FRAME_TICK (default on)
// and a renderer that knows (Renderer::recorded_tick): the newest tick with recorded work, as Kyty's Psm::Sync::RecordedTick,
// which first records the draws the submission queued for the draw stage. That is the point: the game takes a frame's memory
// back when FrameEnd returns, so every draw of the frame must be recorded in a tick FrameEnd waits for. Word off / no hook: the
// open tick, with draws possibly still queued behind it (the stage can commit that tick and record them into the next one). After a slice end that committed, the open tick is empty; waiting for it made the game's thread
// ask for a commit of the next frame's first work and wait for that.
[[nodiscard]] uint64_t CompletedTick(const glue::Runtime& rt) noexcept;
void SetGuestBias(uint64_t bias) noexcept;
[[nodiscard]] uint64_t GuestBias() noexcept;
// Tests: the runner without the scheduler (one submission, one slice).
sched::SliceResult RunFrontSlice(sched::Submission& s, glue::Runtime& rt);
// Tests: drop the per-queue fronts and the in-flight submission states (a new Runtime starts clean).
void ResetFrontGlue();
// KEEL_CP_WAIT_TRACE: dump all queue heads and pending producer/wait packets from active + queued submissions.
void DumpQueueHeadsAndProducers(sched::Scheduler* sched, uint64_t wait_addr, uint32_t wait_size) noexcept;
} // namespace Keel::Cp

#endif
