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
// Tests: the runner without the scheduler (one submission, one slice).
sched::SliceResult RunFrontSlice(sched::Submission& s, glue::Runtime& rt);
// Tests: drop the per-queue fronts and the in-flight submission states (a new Runtime starts clean).
void ResetFrontGlue();
} // namespace Keel::Cp

#endif
