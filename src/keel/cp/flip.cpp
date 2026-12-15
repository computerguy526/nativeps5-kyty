// SPDX-License-Identifier: GPL-2.0-only
#include "keel/cp/flip.h"
#include "keel/stall.h"

#include <cstdio>
#include <new>

#include "keel/front_eop.h"

namespace Keel::Cp {

FlipInfo DecodeFlipBody(const uint32_t* b) noexcept {
	FlipInfo f;
	f.handle = static_cast<int32_t>(b[0]);
	f.index  = static_cast<int32_t>(b[1]);
	f.mode   = static_cast<int32_t>(b[2]);
	f.arg    = static_cast<int64_t>(b[3] | (static_cast<uint64_t>(b[4]) << 32u));
	return f;
}

namespace {
// The deferred completion: flip first, then (flip+interrupt form) the interrupt with context 0. Runs once on the
// renderer's completion runner and frees itself; at shutdown the renderer drops it (one small leak, by contract).
struct Completion {
	const Ports* ports;
	uint64_t     request_id;
	bool         interrupt;
	int          event_id;
	uint32_t     context_id;
};
void RunCompletion(void* p) {
	auto* c = static_cast<Completion*>(p);
	if (c->request_id != 0) {
		c->ports->flip_complete(c->request_id);
	}
	if (c->interrupt) {
		c->ports->interrupt(c->event_id, c->context_id);
	}
	delete c;
}
} // namespace

uint64_t Flip::TakeWatermark() const {
	if (!m_cfg.watermark || m_p == nullptr || m_p->flip_next_request_id == nullptr) {
		return kNoWatermark;
	}
	return m_p->flip_next_request_id();
}

FlipResult Flip::SubmitFlipRequest(int handle, int index, int mode, int64_t arg) {
	FlipResult r;
	if (m_p == nullptr || m_p->flip_submit == nullptr) {
		r.status = FlipStatus::NoRenderer;
		return r;
	}
	if (Stall::Inject::Take(Stall::Inject::Where::FlipSlot)) [[unlikely]] {
		Stall::Scope stall(Stall::Site::FlipSlot, static_cast<uint64_t>(handle), 1);
		std::fprintf(stderr, "[keel-cp] NPS5_STALL_INJECT flipslot: the flip queue stays full, the slot wait does not come back (test)\n");
		Stall::Inject::Hold();
	}
	Stall::LazyScope full; // the whole wait for a slot, all its retries
	for (uint32_t tries = 0;; ++tries) {
		uint64_t id  = 0;
		const int rc = m_p->flip_submit(handle, index, mode, arg, &id);
		if (rc >= 0) {
			if (id == 0) { // a successful submit must hand out a request id
				r.status = FlipStatus::SubmitFailed;
				return r;
			}
			r.request_id = id;
			return r;
		}
		if (rc != kVideoOutErrorFlipQueueFull) {
			r.status    = FlipStatus::SubmitFailed;
			r.sce_error = rc;
			return r;
		}
		if (tries >= m_cfg.queue_full_retries) {
			r.status    = FlipStatus::QueueStuck;
			r.sce_error = rc;
			return r;
		}
		++r.queue_full_waits;
		if (m_p->flip_wait_slot != nullptr) {
			full.Note(Stall::Site::FlipSlot, static_cast<uint64_t>(handle), 0);
			m_p->flip_wait_slot(handle);
		}
	}
}

// The tail of a flip row of keel/front_eop.h: a barrier (none for flips) and the deferred completion.
void Flip::RunPlanTail(uint64_t request_id, bool flip, bool interrupt, int event_id, uint32_t context_id, bool eop_kind) {
	if (m_r == nullptr || m_r->defer_priority == nullptr) {
		return;
	}
	if (flip || interrupt) {
		auto* c = new (std::nothrow) Completion {m_p, flip ? request_id : 0, interrupt, event_id, context_id};
		if (c != nullptr) {
			m_r->defer_priority(&RunCompletion, c, eop_kind ? DeferKind::EopInterrupt : DeferKind::Generic);
		}
	}
}

void Flip::FrameBoundary() {
	if (m_h.flush != nullptr) {
		m_h.flush(m_h.user, false);
	}
	if (m_h.after_flip != nullptr) {
		m_h.after_flip(m_h.user);
	}
}

FlipResult Flip::ExecFlip(const FlipOp& op, int interrupt_event_id) {
	using Keel::Front::EopPlanFor;
	using Keel::Front::EopVariant;
	FlipResult res;
	if (m_r == nullptr || m_r->defer_priority == nullptr) {
		res.status = FlipStatus::NoRenderer;
		return res;
	}
	Keel::Front::EopPlan plan;
	switch (static_cast<FlipVariant>(op.variant)) {
		case FlipVariant::Plain: plan = EopPlanFor(EopVariant::OnlyFlip); break;
		case FlipVariant::Label:
			// The label first (deferred by the split-flip rule, else written now), then the request.
			if (!(m_cfg.split_flips && m_h.defer_label != nullptr && op.dst != 0 &&
			      m_h.defer_label(m_h.user, op.dst, op.value, false)) &&
			    m_h.write_label_now != nullptr) {
				m_h.write_label_now(m_h.user, op.dst, op.value);
			}
			plan = EopPlanFor(EopVariant::Flip32);
			break;
		case FlipVariant::LabelInterrupt: {
			if (op.eop_event_type != 0x4u || op.cache_action != 0x38u) {
				res.status = FlipStatus::BadEopEvent; // Kyty: EXIT("unknown event type")
				return res;
			}
			if (m_cfg.split_flips && m_h.defer_label != nullptr && op.dst != 0 &&
			    m_h.defer_label(m_h.user, op.dst, op.value, true)) {
				plan = EopPlanFor(EopVariant::Flip32); // the deferred label raises the interrupt after its write
			} else {
				if (m_h.write_label_now != nullptr) {
					m_h.write_label_now(m_h.user, op.dst, op.value);
				}
				plan = EopPlanFor(EopVariant::InterruptWriteBackFlip32);
			}
			break;
		}
		default: res.status = FlipStatus::SubmitFailed; return res;
	}
	res = SubmitFlipRequest(op.handle, op.index, op.flip_mode, op.flip_arg);
	if (res.status != FlipStatus::Ok) {
		return res;
	}
	if (plan.barrier && m_r->barrier != nullptr) {
		m_r->barrier(BarrierKind::GfxEop);
	}
	RunPlanTail(res.request_id, plan.flip, plan.interrupt, interrupt_event_id, 0, plan.eop_kind);
	FrameBoundary();
	return res;
}

FlipResult Flip::ExecCpuFlip(uint64_t request_id) {
	FlipResult res;
	res.request_id = request_id;
	if (m_r == nullptr || m_r->defer_priority == nullptr || m_p == nullptr || m_p->flip_prepare == nullptr) {
		res.status = FlipStatus::NoRenderer;
		return res;
	}
	m_p->flip_prepare(request_id);
	RunPlanTail(request_id, true, false, 0, 0, false);
	FrameBoundary();
	return res;
}

bool Flip::ExecWaitFlipDone(const WaitFlipDoneOp& op, FlipWaitState& state) {
	const int  h = static_cast<int>(op.video_out_handle), i = static_cast<int>(op.display_buffer_index);
	bool pending = false;
	if (m_p != nullptr) {
		if (m_p->flip_pending != nullptr) {
			pending = m_p->flip_pending(h, i, op.flip_watermark);
		} else if (m_p->flip_done != nullptr) {
			pending = !m_p->flip_done(h, i);
		}
	}
	if (pending) {
		if (!state.suspended && m_h.flush != nullptr) {
			m_h.flush(m_h.user, true); // once, only when the queue really suspends
		}
		if (!state.suspended && m_h.note != nullptr) {
			m_h.note(m_h.user, "flip-wait", op.video_out_handle, op.display_buffer_index);
		}
		state.suspended = true;
		return false;
	}
	state.suspended = false;
	return true;
}

} // namespace Keel::Cp
