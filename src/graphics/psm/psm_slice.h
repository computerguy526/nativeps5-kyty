#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_SLICE_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_SLICE_H_

// The slice-end decision of the guest's command processor (was inline in CommandScheduler::Flush, psm_seam_sync.mm): asks the flush
// rule (psm_flush.h), and holds, waits a little for the GPU, goes on to another queue (NPS5_PSM_RUN_ON) or commits the slice.
// Used by the seam (kyty_gpu_psm) and by psm_keel.mm (keel_gpu): one body, so the two libraries cannot drift.

#include "graphics/psm/psm_flush.h"

#include <cstdint>

namespace Libs::Graphics::Psm {

// The flush question as the front end's hold rules see it: Sync::FlushState() plus the open pass and a flip in the open tick.
[[nodiscard]] FlushQuestion CurrentFlushQuestion();

// `idle`: nothing was recorded since the flush was held (the GPU thread's idle loop asks, or a queue waits). Recording thread.
// Commit: the slice was submitted. Hold / Wait: it was not.
[[nodiscard]] FlushAnswer SliceEnd(bool idle);

// What the front end's own hold rules are told of the backlog (BacklogFor(CurrentFlushQuestion())).
[[nodiscard]] uint64_t SliceBacklog();

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_SLICE_H_
