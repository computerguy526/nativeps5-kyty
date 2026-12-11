// SPDX-License-Identifier: GPL-2.0-only
#ifndef KEEL_FRONT_EOP_H_
#define KEEL_FRONT_EOP_H_

// Design note: end-of-pipe / flip / labels behind render.h.
//
// The twelve Sync::WriteAtEndOfPipe* functions of the front end are not renderer work. Each is a composition of three things:
//   1. a GFX end-of-pipe barrier noted behind the queued draws            -> Renderer::barrier(BarrierKind::GfxEop)  (routed)
//   2. optionally an interrupt, delivered to the game's event queues      -> front end (Kyty's event queue), deferred with
//   3. optionally the completion of a VideoOut flip request                  Renderer::defer_priority (routed), in the order below.
// (The label word itself is written by the command processor: TryDeferLabel / FillLabel, via label_fill / defer_priority.)
// So no `end_of_pipe` entry is needed in the table: what the renderer provides (barrier, defer_priority, label_fill) already is
// the whole interface, and the variants differ only in which of 1-3 they do. EopPlanFor() states that as data; psm_seam_sync.mm
// runs the plan (RunEop). The table `EopAction` in render.h stays a description for a future command processor.
//
// Behaviour reference: the twelve functions as they were before this table (psm_seam_sync.mm), transcribed in the test.
// Pure, no Kyty types.

#include <cstdint>

namespace Keel::Front {

enum class EopVariant : uint8_t {
	Write32, Write64, WriteGds32,
	WriteBack32, WriteBack64,
	Interrupt32, Interrupt64, InterruptWriteBack32, InterruptWriteBack64,
	OnlyFlip, Flip32, InterruptWriteBackFlip32,
	Count
};

enum class EopLog : uint8_t { None, Eop, EopInt }; // the label-log tag (NPS5_PSM_LABEL_LOG)

struct EopPlan {
	EopLog   log          = EopLog::None;
	uint8_t  log_bytes    = 0;     // 4 or 8 when the label is logged
	bool     barrier      = false; // GfxEop barrier now
	bool     interrupt    = false; // deliver the interrupt when the tick completed
	bool     flip         = false; // complete the flip request when the tick completed
	bool     eop_kind     = false; // the deferred operation is an EopInterrupt-kind one (only the plain interrupt variants)
	bool     interrupt_before_flip_ctx0 = false; // flip+interrupt variant: flip first, then interrupt with context 0
};

[[nodiscard]] constexpr EopPlan EopPlanFor(EopVariant v) noexcept {
	switch (v) {
		case EopVariant::Write32:
		case EopVariant::WriteBack32: return {EopLog::Eop, 4, true, false, false, false, false};
		case EopVariant::Write64:
		case EopVariant::WriteBack64: return {EopLog::Eop, 8, true, false, false, false, false};
		case EopVariant::WriteGds32: return {EopLog::None, 0, true, false, false, false, false};
		case EopVariant::Interrupt32:
		case EopVariant::InterruptWriteBack32: return {EopLog::EopInt, 4, true, true, false, true, false};
		case EopVariant::Interrupt64:
		case EopVariant::InterruptWriteBack64: return {EopLog::EopInt, 8, true, true, false, true, false};
		case EopVariant::OnlyFlip:
		case EopVariant::Flip32: return {EopLog::None, 0, false, false, true, false, false};
		case EopVariant::InterruptWriteBackFlip32: return {EopLog::None, 0, false, true, true, false, true};
		case EopVariant::Count: break;
	}
	return {};
}

} // namespace Keel::Front

#endif // KEEL_FRONT_EOP_H_
