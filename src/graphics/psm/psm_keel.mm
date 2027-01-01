// SPDX-License-Identifier: GPL-2.0-only
// psm_keel.mm: fills Keel::Renderer (keel/render.h) from psm's public headers. No Kyty header is included here: the
// front end's types never reach this file (keel/front_convert.h does that marshalling on the other side of the table).
// Behaviour reference: the same calls made inline by psm_seam.mm / psm_seam_sync.mm before the table existed.
#include <chrono>
#include <cstdint>

#include "keel/render.h"
#include "graphics/psm/psm_keel_convert.h"
#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_draw.h"
#include "graphics/psm/psm.h"
#include "graphics/psm/psm_lodstats.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_merge.h"
#include "graphics/psm/psm_pass.h"
#include "graphics/psm/psm_slice.h"
#include "graphics/psm/psm_stage.h"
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
		static const bool queue_indirect = P::EnvBool("NPS5_PSM_QUEUE_INDIRECT", false);
		if (queue_indirect) {
			P::DrainDraws();
		}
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

// ---- stream control: the sync / flush / defer group (behaviour reference: psm_seam_sync.mm before the table) ----
bool (*g_front_recording)() = nullptr;
bool IsRecordingThread() { return (g_front_recording != nullptr && g_front_recording()) || P::StageQueue::OnStage(); }

void ApiConnect(const Keel::StreamLink& link) {
	g_front_recording = link.front_is_recording_thread;
	P::Sync::SetTickMirror(link.tick, link.gpu_tick);
	P::Sync::SetPassMirror(link.pass_open, link.pass_serial);
	P::Sync::SetRecordingThreadCheck(IsRecordingThread);
	P::Sync::SetDrawDrain([] { P::DrainDraws(); });
}
void ApiDisconnect() {
	P::Sync::SetTickMirror(nullptr, nullptr);
	P::Sync::SetPassMirror(nullptr, nullptr);
}
uint64_t ApiCurrentTick() { return P::Sync::CurrentTick(); }
uint64_t ApiKnownGpuTick() { return P::Sync::KnownGpuTick(); }
uint64_t ApiActivity() { return P::Sync::Activity(); }
int64_t  ApiLazyLead() { return P::Sync::FlushState().lazy; }
void     ApiWaitTick(uint64_t tick) { P::Sync::Wait(tick, P::Sync::WaitReason::Tick); }
uint64_t ApiFlush(Keel::FlushCause cause, bool force) {
	return P::Sync::Flush(cause == Keel::FlushCause::SliceEnd ? P::Sync::FlushCause::SliceEnd : P::Sync::FlushCause::Other, force);
}
Keel::FlushAnswer ApiSliceEnd(bool idle) {
	switch (P::SliceEnd(idle)) {
		case P::FlushAnswer::Hold: return Keel::FlushAnswer::Hold;
		case P::FlushAnswer::Wait: return Keel::FlushAnswer::Wait;
		default: return Keel::FlushAnswer::Commit;
	}
}
uint64_t ApiBacklog() { return P::SliceBacklog(); }
void     ApiNoteFlushHeld() { P::Sync::NoteFlushHeld(); }
void     ApiSetProgressHook(void (*hook)(void*), void* ctx) { P::Sync::SetProgressHook(hook, ctx); }
void ApiDeferPriority(void (*fn)(void*), void* arg, Keel::DeferKind kind) {
	P::Sync::DeferPriorityOperation([fn, arg] { fn(arg); },
	                                kind == Keel::DeferKind::EopInterrupt ? P::Sync::OpKind::EopInterrupt : P::Sync::OpKind::Generic);
}
void ApiDefer(void (*fn)(void*), void* arg) { P::Sync::DeferOperation([fn, arg] { fn(arg); }); }
void ApiPopReady() { P::Sync::PopReadyOperations(); }
void ApiPopPending() { P::Sync::PopPendingOperations(); }
void ApiDrainPriority() { P::Sync::DrainPriorityOperations(); }
void ApiWaitPriority(uint64_t tick) { P::Sync::WaitPriorityOperations(tick); }
void ApiDrainDraws() { P::DrainDraws(); }
void ApiDrainDrawsForLabel() { P::DrainDrawsForLabel(); }
void ApiEndRendering() {
	P::DrainDraws();
	if (P::PassOpen()) {
		P::EndPass(P::EndReason::Other);
	}
}
void ApiBarrier(Keel::BarrierKind kind) {
	P::Sync::BarrierKind k = P::Sync::BarrierKind::GfxEop;
	switch (kind) {
		case Keel::BarrierKind::GfxEop: k = P::Sync::BarrierKind::GfxEop; break;
		case Keel::BarrierKind::ComputeRelease: k = P::Sync::BarrierKind::ComputeRelease; break;
		case Keel::BarrierKind::AcquireMem: k = P::Sync::BarrierKind::AcquireMem; break;
		case Keel::BarrierKind::CsPartialFlush: k = P::Sync::BarrierKind::CsPartialFlush; break;
		case Keel::BarrierKind::PsPartialFlush: k = P::Sync::BarrierKind::PsPartialFlush; break;
	}
	P::DrawBarrier(static_cast<uint32_t>(k)); // behind the queued draws
}
bool     ApiLabelFill(uint64_t dst, uint64_t bytes, uint32_t value) { return P::Sync::LabelFill(dst, bytes, value); }
bool     ApiTakeQueryClear(uint64_t dst, uint64_t bytes) { return P::Sync::TakeQueryClear(dst, bytes); }
bool     ApiIsGpuWritten(uint64_t addr, uint64_t size) { return P::Memory::IsGpuWritten(addr, size); }
void     ApiLogGuestWrite(const char* what, uint64_t addr, uint64_t size) { P::Memory::LogGuestWrite(what, addr, size); }
uint64_t ApiPresents() { return P::GetCounters().presents.load(std::memory_order_relaxed); }

// ABI 4: polls the GPU's progress in 100 us slices; never flushes the open tick.
bool ApiWaitTickFor(uint64_t tick, uint64_t timeout_ns) {
	const auto start = std::chrono::steady_clock::now();
	while (!P::Sync::IsFree(tick)) {
		if (static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count()) >= timeout_ns) {
			return P::Sync::IsFree(tick);
		}
		P::Sync::WaitProgress(100);
	}
	return true;
}
void ApiLodReport(uint64_t dst, uint32_t size, uint32_t control) { P::LodReport(dst, size, control); }

// ABI 3
void ApiDrawPacket(uint32_t fence) { P::DrawPacket(fence); }
bool ApiQueryResult(uint64_t address, uint64_t value) { return P::Sync::QueryResult(address, value); }
bool ApiQueueQueryClear(uint64_t dst, const void* data, uint64_t bytes) { return P::Sync::QueueQueryClear(dst, data, bytes); }
void ApiFlushQueryResults() { P::Sync::FlushQueryResults(); }
const uint8_t* ApiSnapshotGds(uint32_t dw_offset, uint32_t dw_count) { return P::Sync::SnapshotGds(dw_offset, dw_count); }
void ApiReleaseGds(const uint8_t* data) { P::Sync::ReleaseGds(data); }

// KYTY_DISPATCH_MERGE (psm_merge.h): whatever else reaches the renderer on the recording thread encodes a held run of
// merged dispatches first (Merge::FlushRun: nothing when none is held or on another thread). Not the queries, not
// draw_packet (sent before every op, the dispatches too: the op behind it comes here itself).
#define KPSM_FLUSHED(fn, cause)                                                                    \
	[](auto... a) -> decltype(fn(a...)) {                                                          \
		P::Merge::FlushRun(cause);                                                                 \
		return fn(a...);                                                                           \
	}

const Keel::Renderer kPsm = [] {
	Keel::Renderer r;
	r.shutdown          = ApiShutdown;
	r.draw_auto         = KPSM_FLUSHED(ApiDrawAuto, "draw");
	r.draw_index        = KPSM_FLUSHED(ApiDrawIndex, "draw");
	r.draw_indirect     = KPSM_FLUSHED(ApiDrawIndirect, "draw");
	r.dispatch          = ApiDispatch;
	r.fill              = KPSM_FLUSHED(ApiFill, "fill");
	r.copy              = KPSM_FLUSHED(ApiCopy, "copy");
	r.write_data        = KPSM_FLUSHED(ApiWriteData, "write data");
	r.read_gds          = KPSM_FLUSHED(ApiReadGds, "gds");
	r.on_map            = ApiOnMap;
	r.on_unmap          = KPSM_FLUSHED(ApiOnUnmap, "unmap");
	r.handle_fault      = [](uint64_t a, bool w) { P::Merge::FlushRunIfMeets(a, 1, true, "fault"); return ApiHandleFault(a, w); };
	r.note_cpu_write    = [](uint64_t a, uint64_t n) { P::Merge::FlushRunIfMeets(a, n, true, "cpu write"); return ApiNoteCpuWrite(a, n); };
	r.is_mapped         = ApiIsMapped;
	r.on_cpu_read       = [](uint64_t a, uint64_t n) { P::Merge::FlushRunIfMeets(a, n, false, "cpu read"); return ApiOnCpuRead(a, n); };
	r.gpu_write_pending = ApiGpuWritePending;
	r.wait_idle         = KPSM_FLUSHED(ApiWaitIdle, "wait idle");
	r.present           = KPSM_FLUSHED(ApiPresent, "present");
	r.connect = ApiConnect; r.disconnect = ApiDisconnect; r.current_tick = ApiCurrentTick; r.known_gpu_tick = ApiKnownGpuTick;
	r.activity = ApiActivity; r.lazy_lead = ApiLazyLead; r.wait_tick = KPSM_FLUSHED(ApiWaitTick, "wait"); r.flush = KPSM_FLUSHED(ApiFlush, "flush"); r.slice_end = KPSM_FLUSHED(ApiSliceEnd, "slice end");
	r.backlog = ApiBacklog; r.note_flush_held = ApiNoteFlushHeld; r.set_progress_hook = ApiSetProgressHook;
	r.defer_priority = KPSM_FLUSHED(ApiDeferPriority, "defer"); r.defer = KPSM_FLUSHED(ApiDefer, "defer"); r.pop_ready = KPSM_FLUSHED(ApiPopReady, "pop"); r.pop_pending = KPSM_FLUSHED(ApiPopPending, "pop");
	r.drain_priority = KPSM_FLUSHED(ApiDrainPriority, "drain"); r.wait_priority = KPSM_FLUSHED(ApiWaitPriority, "wait"); r.drain_draws = KPSM_FLUSHED(ApiDrainDraws, "drain");
	r.drain_draws_for_label = KPSM_FLUSHED(ApiDrainDrawsForLabel, "label"); r.end_rendering = KPSM_FLUSHED(ApiEndRendering, "end rendering"); r.barrier = KPSM_FLUSHED(ApiBarrier, "barrier");
	r.label_fill = KPSM_FLUSHED(ApiLabelFill, "label"); r.take_query_clear = KPSM_FLUSHED(ApiTakeQueryClear, "query"); r.is_gpu_written = ApiIsGpuWritten;
	r.log_guest_write = ApiLogGuestWrite; r.presents = ApiPresents;
	r.wait_tick_for = KPSM_FLUSHED(ApiWaitTickFor, "wait");
	r.recorded_tick = [] { return P::Sync::RecordedTick(); };
	r.gpu_written_newest = P::Memory::PendingNewestWord(); r.gpu_done_tick = P::Sync::CompletedTickWord();
	r.lod_report = KPSM_FLUSHED(ApiLodReport, "lod report");
	r.draw_packet = ApiDrawPacket; r.query_result = KPSM_FLUSHED(ApiQueryResult, "query"); r.flush_query_results = KPSM_FLUSHED(ApiFlushQueryResults, "query");
	r.queue_query_clear = KPSM_FLUSHED(ApiQueueQueryClear, "query");
	r.snapshot_gds = KPSM_FLUSHED(ApiSnapshotGds, "gds"); r.release_gds = ApiReleaseGds;
	return r;
}();
// The table is installed when the library loads, before the host starts the GPU (psm is keel_gpu's only renderer).
const bool kInstalled = (Keel::SetRenderer(&kPsm), true);
} // namespace

namespace Keel {
const Renderer* PsmRenderer() noexcept { return &kPsm; }
} // namespace Keel
