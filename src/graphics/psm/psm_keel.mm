// SPDX-License-Identifier: GPL-2.0-only
// psm_keel.mm: fills Keel::Renderer (keel/render.h) from psm's public headers. No Kyty header is included here: the
// front end's types never reach this file (keel/front_convert.h does that marshalling on the other side of the table).
// Behaviour reference: the same calls made inline by psm_seam.mm / psm_seam_sync.mm before the table existed.
#include <cstdint>

#include "keel/render.h"
#include "graphics/psm/psm_keel_convert.h"
#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_draw.h"
#include "graphics/psm/psm.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_sync.h"
#include "graphics/psm/psm_texture.h"

namespace {
namespace P = Libs::Graphics::Psm;

void ApiShutdown() { P::ShutdownDevice(); }

void ApiDrawAuto(uint64_t, const Keel::Regs& r, const Keel::DrawAuto& a) {
	(void)P::Draw(*r.ctx, *r.uc, *r.sh, Keel::Convert::ToPsm(a));
}
void ApiDrawIndex(uint64_t, const Keel::Regs& r, const Keel::DrawIndex& a) {
	(void)P::Draw(*r.ctx, *r.uc, *r.sh, Keel::Convert::ToPsm(a));
}
bool ApiDrawIndirect(uint64_t, const Keel::Regs& r, const Keel::DrawIndirect& a) {
	static const bool native = P::EnvBool("NPS5_PSM_NATIVE_INDIRECT", true);
	if (!native) {
		return false;
	}
	return P::Draw(*r.ctx, *r.uc, *r.sh, Keel::Convert::ToPsm(a));
}
void ApiDispatch(uint64_t submit_id, const Keel::Regs& r, const Keel::Dispatch& a) {
	P::Compute::Dispatch(*r.ctx, *r.sh, Keel::Convert::ToPsm(a, submit_id));
}

void ApiFill(uint64_t dst, uint64_t bytes, uint32_t value, bool dst_gds) { P::Sync::FillBuffer(dst, bytes, value, dst_gds); }
void ApiCopy(uint64_t dst, uint64_t src, uint64_t bytes, bool dst_gds, bool src_gds) {
	P::Sync::CopyBuffer(dst, src, bytes, dst_gds, src_gds);
}
bool ApiWriteData(uint64_t dst, const void* data, uint64_t bytes) { return P::Sync::TryWriteDataGpu(dst, data, bytes); }
void ApiReadGds(uint32_t* dst, uint32_t dw_offset, uint32_t dw_count) { P::Sync::ReadGds(dst, dw_offset, dw_count); }

void ApiOnMap(uint64_t addr, uint64_t size) { P::Memory::OnMap(addr, size); }
void ApiOnUnmap(uint64_t addr, uint64_t size) {
	P::TextureUnmap(addr, size);
	P::Memory::OnUnmap(addr, size);
}
bool ApiHandleFault(uint64_t addr, bool is_write) { return P::Memory::HandleFault(addr, is_write); }
bool ApiNoteCpuWrite(uint64_t addr, uint64_t size) { return P::Memory::NoteCpuWrite(addr, size); }
bool ApiIsMapped(uint64_t addr, uint64_t size) { return P::Memory::IsMapped(addr, size); }
bool ApiOnCpuRead(uint64_t addr, uint64_t size) { return P::Sync::OnCpuRead(addr, size); }
bool ApiGpuWritePending(uint64_t addr, uint64_t size) { return P::Sync::GpuWritePending(addr, size); }

void ApiWaitIdle(Keel::WaitReason reason) {
	switch (reason) {
		case Keel::WaitReason::Unmap: P::Sync::WaitIdle(P::Sync::WaitReason::Unmap); break;
		default: P::Sync::WaitIdle(P::Sync::WaitReason::Idle); break;
	}
}

// Recording thread, at the flip packet (as Presenter::PrepareFrame did): the open tick holds the flip, the frame is shown,
// and when that committed it the tick that tells the game of the flip is the one after it.
void ApiPresent(const Keel::PresentInfo& info) {
	P::Sync::NoteFlip();
	P::PresentGuestBuffer(info.address, info.width, info.height, info.pitch, info.format, info.swap_rb, info.hdr);
	if (P::Sync::FlipNow()) {
		P::Sync::NoteFlip();
	}
}

const Keel::Renderer kPsm = [] {
	Keel::Renderer r;
	r.shutdown          = ApiShutdown;
	r.draw_auto         = ApiDrawAuto;
	r.draw_index        = ApiDrawIndex;
	r.draw_indirect     = ApiDrawIndirect;
	r.dispatch          = ApiDispatch;
	r.fill              = ApiFill;
	r.copy              = ApiCopy;
	r.write_data        = ApiWriteData;
	r.read_gds          = ApiReadGds;
	r.on_map            = ApiOnMap;
	r.on_unmap          = ApiOnUnmap;
	r.handle_fault      = ApiHandleFault;
	r.note_cpu_write    = ApiNoteCpuWrite;
	r.is_mapped         = ApiIsMapped;
	r.on_cpu_read       = ApiOnCpuRead;
	r.gpu_write_pending = ApiGpuWritePending;
	r.wait_idle         = ApiWaitIdle;
	r.present           = ApiPresent;
	return r;
}();
// The table is installed when the library loads, before the host starts the GPU (psm is keel_gpu's only renderer).
const bool kInstalled = (Keel::SetRenderer(&kPsm), true);
} // namespace

namespace Keel {
const Renderer* PsmRenderer() noexcept { return &kPsm; }
} // namespace Keel
