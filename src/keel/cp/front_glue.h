// SPDX-License-Identifier: GPL-2.0-only
// keel_cp front glue (part front): the slice runner the scheduler calls (parse with Front, execute with Back, answer lockstep ops,
// suspend on a failed wait) and the shadow FrontRef adapter. RegisterFront() installs both: call it before Keel::Cp::Start.
#ifndef KEEL_CP_FRONT_GLUE_H_
#define KEEL_CP_FRONT_GLUE_H_

#include "keel/cp/cp_glue.h"

namespace Keel::Cp {
// glue::SetFront(the slice runner) and shadow::SetFrontRefFactory(the FrontRef adapter). Idempotent.
void RegisterFront();
// Tests: the runner without the scheduler (one submission, one slice).
sched::SliceResult RunFrontSlice(sched::Submission& s, glue::Runtime& rt);
// Tests: drop the per-queue fronts and the in-flight submission states (a new Runtime starts clean).
void ResetFrontGlue();
} // namespace Keel::Cp

#endif
