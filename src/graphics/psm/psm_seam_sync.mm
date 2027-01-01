// psmetal seam (sync half, owner: psmsync): the host_gpu classes the kept front end (guest_gpu, videoOut, window, kernel) talks
// to, defined on top of the psm packages. The real host_gpu headers are used (same layouts as the
// front end's objects); their Vulkan-backed members are never constructed: the stubs in
// psm_seam_stubs.S stand in for every constructor/method not defined here and count their calls.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <shared_mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "keel/stall.h"

#import <AppKit/AppKit.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

#include <SDL3/SDL.h>

#define private public
#define protected public
#include "common/guestAddress.h"
#include "common/liveSwitch.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/psm/psm_gpu_instances.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/eopTimestamps.h"
#include "graphics/host_gpu/renderer/gpuTiming.h"
#include "graphics/host_gpu/renderer/nativeRayTracing.h"
#include "graphics/host_gpu/renderer/gpuOpProfiler.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/sync.h"
#include "graphics/presentation/presenter.h"
#include "graphics/presentation/videoOut.h"
#include "graphics/presentation/window/windowInternal.h"
#include "kernel/eventQueue.h"
#include "kernel/eventQueueFilters.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"
#include "kernel/syncOnAddress.h"
#include "libs/errno.h"
#undef private
#undef protected

#if defined(KEEL_GPU)
#include "keel/render.h"
#endif
#include "keel/front_eop.h"
#include "keel/front_hold.h"
#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_draw.h"
#include "graphics/psm/psm_flush.h"
#include "graphics/psm/psm_labels.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_pass.h"
#include "graphics/psm/psm_runon.h"
#include "graphics/psm/psm_slice.h"
#include "graphics/psm/psm_stage.h"
#include "graphics/psm/psm_sync.h"
#include "graphics/psm/psm_target.h"
#include "graphics/psm/psm_texture.h"

#if defined(KEEL_GPU)
namespace {
const Keel::Renderer& KR() { return *Keel::Current(); } // keel/render.h: psm_keel.mm fills it
} // namespace
#endif


// Fx: what this file needs of the renderer besides the draws. KEEL_GPU: through keel/render.h (stream control, psm_keel.mm);
// otherwise psm directly (kyty_gpu_psm). Same names, same behaviour: the two libraries share this file.
namespace Psm = Libs::Graphics::Psm;
namespace Fx {
#if defined(KEEL_GPU)
using BarrierKind = Keel::BarrierKind;
using FlushCause  = Keel::FlushCause;
using FlushAnswer = Keel::FlushAnswer;
using DeferKind   = Keel::DeferKind;
inline uint64_t CurrentTick() { return KR().current_tick(); }
inline uint64_t KnownGpuTick() { return KR().known_gpu_tick(); }
inline uint64_t Activity() { return KR().activity(); }
inline int64_t  LazyLead() { return KR().lazy_lead(); }
inline void     WaitTick(uint64_t tick) { KR().wait_tick(tick); }
inline uint64_t Flush(FlushCause cause, bool force) { return KR().flush(cause, force); }
inline FlushAnswer SliceEnd(bool idle) { return KR().slice_end(idle); }
inline uint64_t Backlog() { return KR().backlog(); }
inline void     NoteFlushHeld() { KR().note_flush_held(); }
inline void     SetProgressHook(void (*hook)(void*), void* ctx) { KR().set_progress_hook(hook, ctx); }
inline void     Run(void* box) {
	auto* op = static_cast<Common::UniqueFunction<void>*>(box);
	(*op)();
	delete op;
}
inline void DeferPriority(Common::UniqueFunction<void>&& op, DeferKind kind) {
	KR().defer_priority(Run, new Common::UniqueFunction<void>(std::move(op)), kind);
}
inline void Defer(Common::UniqueFunction<void>&& op) { KR().defer(Run, new Common::UniqueFunction<void>(std::move(op))); }
inline void PopReady() { KR().pop_ready(); }
inline void PopPending() { KR().pop_pending(); }
inline void DrainPriority() { KR().drain_priority(); }
inline void WaitPriority(uint64_t tick) { KR().wait_priority(tick); }
inline void DrainDraws() { KR().drain_draws(); }
inline void DrainDrawsForLabel() { KR().drain_draws_for_label(); }
inline void EndRendering() { KR().end_rendering(); }
inline void Barrier(BarrierKind kind) { KR().barrier(kind); }
inline bool LabelFill(uint64_t dst, uint64_t bytes, uint32_t value) { return KR().label_fill(dst, bytes, value); }
inline bool TakeQueryClear(uint64_t dst, uint64_t bytes) { return KR().take_query_clear(dst, bytes); }
inline bool IsGpuWritten(uint64_t addr, uint64_t size) { return KR().is_gpu_written(addr, size); }
inline void LogGuestWrite(const char* what, uint64_t addr, uint64_t size) { KR().log_guest_write(what, addr, size); }
inline uint64_t Presents() { return KR().presents(); }
inline bool IsMapped(uint64_t addr, uint64_t size) { return KR().is_mapped(addr, size); }
inline bool NoteCpuWrite(uint64_t addr, uint64_t size) { return KR().note_cpu_write(addr, size); }
inline void Connect(Libs::Graphics::MasterSemaphore& m, bool* pass_open, uint64_t* pass_serial, bool (*recording)()) {
	Keel::StreamLink link;
	link.tick = &m.m_current_tick;
	link.gpu_tick = &m.m_gpu_tick;
	link.pass_open = pass_open;
	link.pass_serial = pass_serial;
	link.front_is_recording_thread = recording;
	KR().connect(link);
}
inline void Disconnect() { KR().disconnect(); }
#else
using BarrierKind = Psm::Sync::BarrierKind;
using FlushCause  = Psm::Sync::FlushCause;
using FlushAnswer = Psm::FlushAnswer;
using DeferKind   = Psm::Sync::OpKind;
inline uint64_t CurrentTick() { return Psm::Sync::CurrentTick(); }
inline uint64_t KnownGpuTick() { return Psm::Sync::KnownGpuTick(); }
inline uint64_t Activity() { return Psm::Sync::Activity(); }
inline int64_t  LazyLead() { return Psm::Sync::FlushState().lazy; }
inline void     WaitTick(uint64_t tick) { Psm::Sync::Wait(tick, Psm::Sync::WaitReason::Tick); }
inline uint64_t Flush(FlushCause cause, bool force) { return Psm::Sync::Flush(cause, force); }
inline FlushAnswer SliceEnd(bool idle) { return Psm::SliceEnd(idle); }
inline uint64_t Backlog() { return Psm::SliceBacklog(); }
inline void     NoteFlushHeld() { Psm::Sync::NoteFlushHeld(); }
inline void     SetProgressHook(void (*hook)(void*), void* ctx) { Psm::Sync::SetProgressHook(hook, ctx); }
inline void DeferPriority(Common::UniqueFunction<void>&& op, DeferKind kind) { Psm::Sync::DeferPriorityOperation(std::move(op), kind); }
inline void Defer(Common::UniqueFunction<void>&& op) { Psm::Sync::DeferOperation(std::move(op)); }
inline void PopReady() { Psm::Sync::PopReadyOperations(); }
inline void PopPending() { Psm::Sync::PopPendingOperations(); }
inline void DrainPriority() { Psm::Sync::DrainPriorityOperations(); }
inline void WaitPriority(uint64_t tick) { Psm::Sync::WaitPriorityOperations(tick); }
inline void DrainDraws() { Psm::DrainDraws(); }
inline void DrainDrawsForLabel() { Psm::DrainDrawsForLabel(); }
inline void EndRendering() {
	Fx::DrainDraws();
	if (Psm::PassOpen()) {
		Psm::EndPass(Psm::EndReason::Other);
	}
}
inline void Barrier(BarrierKind kind) { Psm::DrawBarrier(static_cast<uint32_t>(kind)); } // behind the queued draws
inline bool LabelFill(uint64_t dst, uint64_t bytes, uint32_t value) { return Psm::Sync::LabelFill(dst, bytes, value); }
inline bool TakeQueryClear(uint64_t dst, uint64_t bytes) { return Psm::Sync::TakeQueryClear(dst, bytes); }
inline bool IsGpuWritten(uint64_t addr, uint64_t size) { return Psm::Memory::IsGpuWritten(addr, size); }
inline void LogGuestWrite(const char* what, uint64_t addr, uint64_t size) { Psm::Memory::LogGuestWrite(what, addr, size); }
inline uint64_t Presents() { return Psm::GetCounters().presents.load(std::memory_order_relaxed); }
inline bool IsMapped(uint64_t addr, uint64_t size) { return Psm::Memory::IsMapped(addr, size); }
inline bool NoteCpuWrite(uint64_t addr, uint64_t size) { return Psm::Memory::NoteCpuWrite(addr, size); }
inline void Connect(Libs::Graphics::MasterSemaphore& m, bool* pass_open, uint64_t* pass_serial, bool (*recording)()) {
	// The front end reads CurrentTick()/KnownGpuTick() inline from these two.
	Psm::Sync::SetTickMirror(&m.m_current_tick, &m.m_gpu_tick);
	Psm::Sync::SetPassMirror(pass_open, pass_serial);
	static bool (*front)() = nullptr;
	front                  = recording;
	Psm::Sync::SetRecordingThreadCheck([] { return front() || Psm::StageQueue::OnStage(); });
	Psm::Sync::SetDrawDrain([] { Psm::DrainDraws(); });
}
inline void Disconnect() {
	Psm::Sync::SetTickMirror(nullptr, nullptr);
	Psm::Sync::SetPassMirror(nullptr, nullptr);
}
#endif
} // namespace Fx

namespace Libs::Graphics {

// ---- CommandBuffer ----------------------------------------------------------------------------------
CommandBuffer::CommandBuffer(CommandScheduler& scheduler)
    : m_context(scheduler.Context()), m_graphics(scheduler.Graphics()) {}
bool              CommandBuffer::IsInvalid() const { return false; }
vk::CommandBuffer CommandBuffer::Handle() const { return nullptr; }
void              CommandBuffer::EndRendering() const { Fx::EndRendering(); }
void CommandBuffer::SetDebugInfo(uint32_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                 uint64_t) {}
void CommandBuffer::RequestMemoryBarrier(vk::PipelineStageFlags2, vk::AccessFlags2,
                                         vk::PipelineStageFlags2, vk::AccessFlags2,
                                         BarrierOrigin) const {}
static void GuestBarrier(Fx::BarrierKind kind) { Fx::Barrier(kind); }
void CommandBuffer::NoteGuestBarrierKind(GuestBarrierKind kind) const {
	switch (kind) {
		case GuestBarrierKind::CsPartialFlush:
			GuestBarrier(Fx::BarrierKind::CsPartialFlush);
			break;
		case GuestBarrierKind::GfxPartialFlush:
			GuestBarrier(Fx::BarrierKind::PsPartialFlush);
			break;
		case GuestBarrierKind::ReleaseMem:
			GuestBarrier(Fx::BarrierKind::ComputeRelease);
			break;
		case GuestBarrierKind::CbDbWriteback:
		case GuestBarrierKind::MetaWriteback:
			GuestBarrier(Fx::BarrierKind::AcquireMem); // (noted only)
			break;
		default: break;
	}
}
GuestBarrierMode GuestBarrierScope(GuestBarrierKind) { return GuestBarrierMode::Full; }
// Guest barriers come through RequestMemoryBarrier/NoteGuestBarrierKind (false would record a
// Vulkan barrier on the null handle).
bool BarrierBatchEnabled() { return true; }
bool GuestSyncBarriersEnabled() { return false; }

// Members of the scheduler: real constructors, not stubs (Apple's arm64 ABI returns `this` from a
// constructor, so a stub that returns 0 makes the caller initialize the rest at address 0).
MasterSemaphore::MasterSemaphore(GraphicContext& graphics, bool): m_graphics(graphics) {}
MasterSemaphore::~MasterSemaphore() {}
CommandScheduler::CommandPool::CommandPool(GraphicContext& graphics, MasterSemaphore& master)
    : m_graphics(graphics), m_master(master) {}
CommandScheduler::CommandPool::~CommandPool() {}

// ---- lazy submits ------------------------------------------------------------------------------------
// A submission of the guest (a "slice") ends in a flush, and each flush is a command buffer that
// cuts the open render pass (a full load and store of its targets). While the GPU still has at
// least `lead` command buffers to run, a flush now starts nothing sooner: the recording stays open
// (KYTY_FLUSH_DEFER, the front end's own hold) and goes when the GPU is down to its last buffer, or
// with any other flush. Labels of the held tick wait for the same GPU work either way, so they do
// not decline the hold (upstream's rule): m_priority_tick stays 0.
// NPS5_PSM_LAZY_SUBMIT=<lead> (default 2, 0: every slice submits). NPS5_PSM_FLUSH_HOLD=<n> (off):
// outside passes too, for every kind of flush but a flip's, while n are left (psm_flush.h).
namespace {
int64_t LazyLead() { return Fx::LazyLead(); }
uint64_t g_held_activity = 0; // Sync::Activity() when the flush was held

} // namespace
static CommandScheduler* g_guest_scheduler = nullptr;
static bool              HasPendingLabels();
static void              RegisterPendingLabels();
static void              NoteEndOfPipeLabel();

// The stall supervisor's question while frames have stopped: the oldest deferred label of the Kyty command processor (try-lock only).
static bool KytyLabelDebt(void* /*ctx*/, Keel::Stall::Debt& out) {
	if (g_guest_scheduler == nullptr) return false;
	auto& gpu = g_guest_scheduler->Context().GetGpu();
	if (!gpu.HasDeferredLabels() || !gpu.m_queue_mutex.TryLock()) return false;
	for (const auto& label: gpu.m_deferred_labels) {
		if (out.id == 0 || label.tick < out.tick) out = {(label.address ^ (label.tick << 20u)) | 1u, label.tick, label.address};
	}
	gpu.m_queue_mutex.Unlock();
	return out.id != 0;
}

// ---- CommandScheduler -------------------------------------------------------------------------------
CommandScheduler::CommandScheduler(RenderContext& context, GraphicContext& graphics, Role role)
    : m_master(graphics, false), m_context(context), m_graphics(graphics),
      m_command_pool(graphics, m_master), m_command(*this) {
	g_guest_scheduler = this;
	Keel::Stall::SetDebtProvider(1, &KytyLabelDebt, nullptr);
	// KYTY_EOP_TIMESTAMPS=cbtime on psm (NPS5_PSM_EOP_CBTIME, psm_eop_clock.mm), as the Vulkan scheduler makes it.
	// (Keel: the tick mirror is set in Fx::Connect.)
	if (role == Role::Guest && EopTimestamps::CbTimeEnabled()) {
		EopCompletionClock::CreateGuest(graphics, m_master.Handle());
	}
	if (LazyLead() > 0) {
		setenv("KYTY_FLUSH_DEFER", std::to_string(LazyLead()).c_str(), 0);
		(void)Live::ReloadFromEnvironment("KYTY_FLUSH_DEFER");
	}
	// Vulkan calls on the null device: the CP lead bound (vkWaitSemaphores; Sync::Flush bounds the
	// lead instead).
	setenv("KYTY_CP_LEAD_MAX_MS", "0", 1);
	(void)Live::ReloadFromEnvironment("KYTY_CP_LEAD_MAX_MS");
	// Never an idle flush inside a render pass.
	setenv("KYTY_IDLE_FLUSH_PASS", "1", 0);
	(void)Live::ReloadFromEnvironment("KYTY_IDLE_FLUSH_PASS");
	Fx::Connect(m_master, &m_command.m_rendering, &m_command.m_rendering_serial, [] { return GuestGpu::IsGpuThread(); });
}
CommandScheduler::~CommandScheduler() { Fx::Disconnect(); }

void CommandScheduler::Begin(HW::Context& registers, HW::UserConfig& user_config,
                             HW::Shader& shaders) {
	m_command.Bind(registers, user_config, shaders);
}
CommandBuffer& CommandScheduler::Current() {
	if (HasPendingLabels()) {
		RegisterPendingLabels();
	}
	return m_command;
}
CommandBuffer& CommandScheduler::BeginCommand() { return m_command; }
void           CommandScheduler::EndRendering() { m_command.EndRendering(); }
void           CommandScheduler::Flush() {
	Fx::DrainDraws();
	const auto activity = Fx::Activity();
	// Nothing was recorded since the hold: the GPU thread's idle loop asks (or a queue waits).
	Keel::Front::HoldTracker hold {m_flush_held, g_held_activity};
	hold.OnAnswer(Fx::SliceEnd(hold.Idle(activity)), activity);
	m_flush_held    = hold.held;
	g_held_activity = hold.held_activity;
}
void CommandScheduler::FlushAndWait() {
	m_flush_held = false;
#if defined(KEEL_GPU)
	KR().wait_idle(Keel::WaitReason::Idle);
#else
	Psm::Sync::WaitIdle(Psm::Sync::WaitReason::Idle);
#endif
}
void CommandScheduler::Finish() {
	m_flush_held = false;
#if defined(KEEL_GPU)
	KR().wait_idle(Keel::WaitReason::Idle); // the registers stay bound
#else
	Psm::Sync::WaitIdle(Psm::Sync::WaitReason::Idle); // the registers stay bound
#endif
}
uint64_t CommandScheduler::Submit(SubmitInfo, bool) {
	const auto tick = Fx::Flush(Fx::FlushCause::Other, true);
	return tick;
}
void CommandScheduler::Wait(uint64_t tick) { Fx::WaitTick(tick); }
void     CommandScheduler::WaitRecorded(uint64_t, bool) {}
uint64_t CommandScheduler::Backlog() {
	// The slice-end rule (hold while the GPU has work) and the release of a held flush ask this.
	return Fx::Backlog();
}
void CommandScheduler::HoldFlush() { // KYTY_FLUSH_DEFER: a slice ended while the GPU is busy
	Fx::DrainDraws();
	m_flush_held    = true;
	g_held_activity = Fx::Activity();
	Fx::NoteFlushHeld();
}
void CommandScheduler::SetProgressHook(ProgressHook hook, void* context) {
	Fx::SetProgressHook(hook, context);
}
void CommandScheduler::DeferPriorityOperation(Common::UniqueFunction<void>&& operation,
                                              PriorityOperationKind                kind) {
	Fx::DrainDrawsForLabel(); // it belongs to the tick of what the packets before it recorded
	NoteEndOfPipeLabel();
	Fx::DeferPriority(std::move(operation),
	                  kind == PriorityOperationKind::EopInterrupt ? Fx::DeferKind::EopInterrupt : Fx::DeferKind::Generic);
	if (LazyLead() <= 0) {
		m_priority_tick.store(Fx::CurrentTick(), std::memory_order_relaxed);
	}
}
void CommandScheduler::DeferOperation(Common::UniqueFunction<void>&& operation) {
	Fx::DrainDraws();
	Fx::Defer(std::move(operation));
}
void CommandScheduler::PopPendingOperations() {
	Fx::DrainDraws();
	Fx::PopPending();
}
void CommandScheduler::PopReadyOperations() {
	Fx::DrainDraws();
	Fx::PopReady();
}
void CommandScheduler::DrainPriorityOperations() { Fx::DrainPriority(); }
void CommandScheduler::WaitPriorityOperations(uint64_t tick) {
	Fx::WaitPriority(tick);
}
void MasterSemaphore::Refresh() {
	m_current_tick.store(Fx::CurrentTick(), std::memory_order_release);
	m_gpu_tick.store(Fx::KnownGpuTick(), std::memory_order_release);
}
void MasterSemaphore::Wait(uint64_t tick) {
	Fx::WaitTick(tick);
	Refresh();
}

// ---- BufferCache: CP memory packets ---------------------------------------------------------------------
// A DMA_DATA fill of a label with CP-visible labels: the command processor sees the value at once
// (a deferred label entry), guest threads when the GPU reaches it (Sync::LabelFill).
static bool SplitLabels() {
	static const bool split = [] {
		const char* mode = std::getenv("KYTY_LABEL_MODE");
		return mode != nullptr && std::strcmp(mode, "split") == 0;
	}();
	return split && g_guest_scheduler != nullptr;
}

// The labels RegisterLabel added (address, tick): writes the GPU itself makes.
static std::mutex                                 g_gpu_labels_mutex;
static std::vector<std::pair<uint64_t, uint64_t>> g_gpu_labels;

// The command processor sees `value` at once; the entry goes when the tick that carries the write
// completed (guest threads sleeping on the word wake up then).
static void RegisterLabel(uint64_t vaddr, uint64_t size, uint64_t value) {
	auto&      gpu  = g_guest_scheduler->Context().GetGpu();
	const auto tick = Fx::CurrentTick();
	{
		std::lock_guard lock(g_gpu_labels_mutex);
		g_gpu_labels.emplace_back(vaddr, tick);
	}
	gpu.AddDeferredLabel(vaddr, static_cast<uint32_t>(size), tick, value, true);
	g_guest_scheduler->DeferPriorityOperation([&gpu, vaddr, size, tick] {
		LibKernel::SyncOnAddress::WakeAfterEmulatorWrite(
		    reinterpret_cast<volatile void*>(vaddr), size);
		gpu.RemoveDeferredLabel(vaddr, tick);
		std::lock_guard lock(g_gpu_labels_mutex);
		const auto      it = std::find(g_gpu_labels.begin(), g_gpu_labels.end(),
		                               std::pair<uint64_t, uint64_t> {vaddr, tick});
		if (it != g_gpu_labels.end()) {
			g_gpu_labels.erase(it);
		}
	});
}

// An end-of-pipe label over the range is still to be written by the CPU (after its tick). A write
// on the GPU timeline now would land BEFORE it, although the packets say after: the label would keep
// its old "done" value and the next wait on it would pass a frame too early.
static bool CpuLabelPending(uint64_t vaddr, uint64_t size) {
	auto& gpu = g_guest_scheduler->Context().GetGpu();
	if (!gpu.HasDeferredLabels()) {
		return false;
	}
	std::vector<std::pair<uint64_t, uint64_t>> pending;
	{
		Common::LockGuard lock(gpu.m_queue_mutex);
		for (const auto& label: gpu.m_deferred_labels) {
			if (label.address < vaddr + size && vaddr < label.address + label.size) {
				pending.emplace_back(label.address, label.tick);
			}
		}
	}
	if (pending.empty()) {
		return false;
	}
	std::lock_guard lock(g_gpu_labels_mutex);
	for (const auto& label: pending) {
		if (std::count(pending.begin(), pending.end(), label) >
		    std::count(g_gpu_labels.begin(), g_gpu_labels.end(), label)) {
			return true;
		}
	}
	return false;
}

// Behind the end-of-pipe labels written so far, the same way (CommandProcessor::TryDeferLabel).
static void DeferLabelWrite(uint64_t vaddr, uint64_t size, uint64_t value) {
	auto&      gpu  = g_guest_scheduler->Context().GetGpu();
	const auto tick = Fx::CurrentTick();
	gpu.AddDeferredLabel(vaddr, static_cast<uint32_t>(size), tick, value, true);
	g_guest_scheduler->DeferPriorityOperation([&gpu, vaddr, size, value, tick] {
		const bool sent = gpu.TrySendCommand([&gpu, vaddr, size, value, tick] {
			if (!gpu.DeferredLabelSuperseded(vaddr, tick)) {
				std::memcpy(Guest::Ptr<void>(vaddr), &value, size);
				LibKernel::SyncOnAddress::WakeAfterEmulatorWrite(
				    reinterpret_cast<volatile void*>(vaddr), size);
			}
			gpu.RemoveDeferredLabel(vaddr, tick);
		});
		if (!sent) { // shutdown
			(void)LibKernel::Memory::TryWriteBacking(vaddr, &value, size);
			gpu.RemoveDeferredLabel(vaddr, tick);
		}
	});
	static std::atomic<uint64_t> count {0};
	const auto                   n = count.fetch_add(1, std::memory_order_relaxed) + 1;
	if (n <= 16 || (n & 0xfffu) == 0) {
		PSM_LOG("label 0x%llx = 0x%llx written behind its end-of-pipe label (%llu so far)",
		        static_cast<unsigned long long>(vaddr), static_cast<unsigned long long>(value),
		        static_cast<unsigned long long>(n));
	}
}

// NPS5_PSM_LABEL_LOG=<lines> (off), from present NPS5_PSM_LABEL_LOG_AT (900) on: every label-sized
// write of the command processor, when recorded, with what the word holds then ("mem"); and every
// change of such a word seen since: "ours" when a logged write had that value, else "CPU" (the game
// wrote it). To compare the label modes. Addresses and values only.
static bool LabelLogOn() {
	static const int64_t lines = Psm::EnvInt("NPS5_PSM_LABEL_LOG", 0);
	if (lines <= 0) {
		return false;
	}
	static const int64_t at = Psm::EnvInt("NPS5_PSM_LABEL_LOG_AT", 900);
	return static_cast<int64_t>(
	           Fx::Presents()) >= at;
}

static void LogLabel(const char* who, uint64_t vaddr, uint64_t size, uint64_t value) {
	if (!LabelLogOn()) [[likely]] {
		return;
	}
	struct Word {
		uint32_t                seen = 0;
		std::array<uint32_t, 8> ours {};
		uint32_t                count = 0;
	};
	static std::mutex                             mutex;
	static std::unordered_map<uint64_t, Word>     words;
	static int64_t                                left = Psm::EnvInt("NPS5_PSM_LABEL_LOG", 0);
	std::lock_guard                               lock(mutex);
	if (left <= 0 || vaddr == 0 || (vaddr & 3u) != 0) {
		return;
	}
	const auto present =
	    static_cast<unsigned long long>(Fx::Presents());
	const auto tick = static_cast<unsigned long long>(Fx::CurrentTick());
	const auto done = static_cast<unsigned long long>(Fx::KnownGpuTick());
	const auto read = [](uint64_t address, uint32_t& out) {
		if (!Fx::IsMapped(address, 4)) {
			return false;
		}
		out = *Guest::Ptr<const volatile uint32_t>(address);
		return true;
	};
	for (auto& [address, word]: words) {
		uint32_t now = 0;
		if (left > 0 && read(address, now) && now != word.seen) {
			const bool ours = std::find(word.ours.begin(),
			                            word.ours.begin() + std::min<size_t>(word.count, 8), now) !=
			                  word.ours.begin() + std::min<size_t>(word.count, 8);
			PSM_LOG("labellog f%llu t%llu/%llu change 0x%llx %x -> %x %s", present, tick, done,
			        static_cast<unsigned long long>(address), word.seen, now, ours ? "ours" : "CPU");
			word.seen = now;
			left--;
		}
	}
	for (uint64_t at = 0; at + 4 <= size && at < 8; at += 4) {
		uint32_t now = 0;
		if (!read(vaddr + at, now)) {
			continue;
		}
		const auto [it, fresh] = words.try_emplace(vaddr + at);
		if (fresh) {
			it->second.seen = now;
		}
		const auto wanted = static_cast<uint32_t>(value >> (at * 8u));
		it->second.ours[it->second.count++ % 8] = wanted;
		PSM_LOG("labellog f%llu t%llu/%llu %s 0x%llx = %x (mem %x)", present, tick, done, who,
		        static_cast<unsigned long long>(vaddr + at), wanted, now);
		left--;
	}
}

// NPS5_PSM_LABEL_RESET=1 (off): a label RESET (a write of 0) is made at record time, as Kyty does,
// unless a recorded write of that word is still to come. A reset on the GPU timeline lands up to two
// frames late, over what the game's CPU wrote meanwhile. Early is harmless for a reset: the game
// sees "not done yet".
//
// NPS5_PSM_LABELS=auto (psm_labels.h): the same for every reset, and for every stream write of a
// word that the game's CPU writes too (found out from memory holding a value the stream never
// wrote). Everything else as in split. Log: "[psm] labels: ..." (LabelStatsLine).
//
// NPS5_PSM_LABEL_WAITED=1 (off): record-time writes only for words that a WAIT_REG_MEM has named (psm_labels.h): a
// label-sized 0 that resets GPU-written data stays in the stream's order.
static Psm::Labels::Policy& LabelPolicy() {
	static Psm::Labels::Policy policy(Psm::Labels::ParseMode(std::getenv("NPS5_PSM_LABELS")) ==
	                                          Psm::Labels::Mode::Auto
	                                      ? Psm::Labels::Mode::Auto
	                                      : Psm::Labels::Mode::Split,
	                                  Psm::EnvBool("NPS5_PSM_LABEL_RESET", false));
	static const bool waited = [] {
		const bool on = Psm::EnvBool("NPS5_PSM_LABEL_WAITED", false);
		policy.SetWaitedOnly(on);
		if (on) {
			PSM_LOG("labels: record-time writes only for words a wait has named (NPS5_PSM_LABEL_WAITED=1)");
		}
		return on;
	}();
	(void)waited;
	return policy;
}

namespace Psm::Labels {
void NoteWait(uint64_t address) noexcept {
	static const bool on = Psm::EnvBool("NPS5_PSM_LABEL_WAITED", false);
	if (on) [[unlikely]] {
		LabelPolicy().OnWait(address);
	}
}
} // namespace Psm::Labels

static void LabelStatsLine(bool force) {
	static std::atomic<uint64_t> calls {0};
	const auto                   n = calls.fetch_add(1, std::memory_order_relaxed) + 1;
	if (!force && (n & 0x3fffu) != 0) {
		return;
	}
	const auto stats = LabelPolicy().GetStats();
	PSM_LOG("labels: %s | record-time resets %llu, record-time class writes %llu, timeline %llu, "
	        "behind end-of-pipe %llu | words the game's CPU writes %llu, timeline writes over such "
	        "a word %llu | kept on the timeline, no wait names the word %llu%s",
	        LabelPolicy().GetMode() == Psm::Labels::Mode::Auto ? "auto" : "split",
	        static_cast<unsigned long long>(stats.cpu_now_reset),
	        static_cast<unsigned long long>(stats.cpu_now_class),
	        static_cast<unsigned long long>(stats.timeline),
	        static_cast<unsigned long long>(stats.behind),
	        static_cast<unsigned long long>(stats.cpu_words),
	        static_cast<unsigned long long>(stats.late_risk),
	        static_cast<unsigned long long>(stats.unwaited), LabelPolicy().WaitedOnly() ? "" : " (rule off)");
}

// Where a stream write (WRITE_DATA, DMA fill) of the label word goes.
static Psm::Labels::Action DecideLabel(uint64_t vaddr, uint64_t size, uint64_t value) {
	const bool eop         = CpuLabelPending(vaddr, size);
	const bool gpu_written = !Fx::IsMapped(vaddr, size) ||
	                         Fx::IsGpuWritten(vaddr, size);
	const bool timeline =
	    !eop && g_guest_scheduler->Context().GetGpu().DeferredLabelTick(vaddr, size) != 0;
	uint64_t memory = 0;
	if (!eop && !gpu_written && !timeline) {
		std::memcpy(&memory, Guest::Ptr<const void>(vaddr), size);
	}
	bool       new_cpu_word = false;
	const auto action = LabelPolicy().OnStreamWrite(vaddr, static_cast<uint32_t>(size), value,
	                                                memory, eop, gpu_written, timeline,
	                                                &new_cpu_word);
	if (new_cpu_word) {
		static std::atomic<uint32_t> lines {0};
		if (lines.fetch_add(1, std::memory_order_relaxed) < 64) {
			PSM_LOG("labels: 0x%llx is written by the game's CPU too (memory 0x%llx, stream "
			        "writes 0x%llx)",
			        static_cast<unsigned long long>(vaddr), static_cast<unsigned long long>(memory),
			        static_cast<unsigned long long>(value));
			LabelStatsLine(true);
		}
	}
	LabelStatsLine(false);
	return action;
}

// The front end deferred an end-of-pipe label (AddDeferredLabel, then DeferPriorityOperation): the
// policy learns the word. Entries of RegisterLabel are ours, not end-of-pipe labels.
static void NoteEndOfPipeLabel() {
	if (g_guest_scheduler == nullptr || LabelPolicy().GetMode() != Psm::Labels::Mode::Auto) {
		return;
	}
	auto& gpu = g_guest_scheduler->Context().GetGpu();
	if (!gpu.HasDeferredLabels()) {
		return;
	}
	uint64_t address = 0;
	uint64_t tick    = 0;
	uint64_t value   = 0;
	uint32_t size    = 0;
	{
		Common::LockGuard lock(gpu.m_queue_mutex);
		if (gpu.m_deferred_labels.empty()) {
			return;
		}
		const auto& label = gpu.m_deferred_labels.back();
		address           = label.address;
		tick              = label.tick;
		value             = label.value;
		size              = static_cast<uint32_t>(label.size);
	}
	if (size != 4u && size != 8u) {
		return;
	}
	{
		std::lock_guard lock(g_gpu_labels_mutex);
		if (std::find(g_gpu_labels.begin(), g_gpu_labels.end(),
		              std::pair<uint64_t, uint64_t> {address, tick}) != g_gpu_labels.end()) {
			return;
		}
	}
	LabelPolicy().OnEndOfPipe(address, size, value);
}

static bool FillLabel(uint64_t vaddr, uint64_t size, uint32_t value) {
	if (size > 8u || (size & 3u) != 0 || size == 0) {
		return false;
	}
	const auto wide = uint64_t {value} | (uint64_t {value} << 32u);
	LogLabel("fill", vaddr, size, wide);
	if (!SplitLabels()) {
		return false;
	}
	switch (DecideLabel(vaddr, size, wide)) {
		case Psm::Labels::Action::CpuNow:
			Fx::LogGuestWrite("a label at record time", vaddr, size);
			(void)Fx::NoteCpuWrite(vaddr, size);
			std::memcpy(Guest::Ptr<void>(vaddr), &wide, size);
			if (value != 0) {
				LibKernel::SyncOnAddress::WakeAfterEmulatorWrite(
				    reinterpret_cast<volatile void*>(vaddr), size);
			}
			return true;
		case Psm::Labels::Action::BehindLabel: DeferLabelWrite(vaddr, size, wide); return true;
		case Psm::Labels::Action::Timeline: break;
	}
	if (!Fx::LabelFill(vaddr, size, value)) {
		return false;
	}
	RegisterLabel(vaddr, size, wide);
	return true;
}

// WRITE_DATA of a label: the same. With CP-visible labels the CP has passed the wait before it at
// record time, so a write to guest memory now would tell the game's CPU that the GPU is done (it
// then reuses the constants of draws that did not run yet). The caller drops the CP's view of the
// label after TryWriteDataGpu; the new one is registered at the next CommandScheduler::Current().
struct PendingLabel {
	uint64_t address = 0, size = 0, value = 0;
};
static std::vector<PendingLabel> g_pending_labels; // the GPU thread's

static bool WriteLabel(uint64_t vaddr, const uint32_t* data, uint64_t size) {
	if ((size != 4u && size != 8u) || !SplitLabels() || !Fx::LabelFill(vaddr, 4u, data[0]) ||
	    (size == 8u && !Fx::LabelFill(vaddr + 4u, 4u, data[1]))) {
		return false;
	}
	uint64_t value = 0;
	std::memcpy(&value, data, size);
	g_pending_labels.push_back({vaddr, size, value});
	static uint32_t logged = 0;
	if (logged++ < 24) {
		PSM_LOG("write-data label 0x%llx = 0x%llx (%llu bytes)", static_cast<unsigned long long>(vaddr),
		        static_cast<unsigned long long>(value), static_cast<unsigned long long>(size));
	}
	return true;
}

static bool HasPendingLabels() { return !g_pending_labels.empty(); }

static void RegisterPendingLabels() {
	auto labels = std::move(g_pending_labels);
	g_pending_labels.clear();
	for (const auto& label: labels) {
		RegisterLabel(label.address, label.size, label.value);
	}
}

void BufferCache::FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds, bool) {
	if (!is_gds && FillLabel(vaddr, size, value)) {
		return;
	}
#if defined(KEEL_GPU)
	KR().fill(vaddr, size, value, is_gds);
#else
	Psm::Sync::FillBuffer(vaddr, size, value, is_gds);
#endif
}
void BufferCache::CopyBuffer(uint64_t dst, uint64_t src, uint64_t size, bool dst_gds,
                             bool src_gds) {
#if defined(KEEL_GPU)
	KR().copy(dst, src, size, dst_gds, src_gds);
#else
	Psm::Sync::CopyBuffer(dst, src, size, dst_gds, src_gds);
#endif
}
bool BufferCache::TryWriteDataGpu(uint64_t vaddr, const uint32_t* data, uint64_t size) {
	if (Fx::TakeQueryClear(vaddr, size)) {
		return true;
	}
	if (size == 4u || size == 8u) {
		uint64_t value = 0;
		std::memcpy(&value, data, size);
		LogLabel("write-data", vaddr, size, value);
		if (SplitLabels() &&
		    DecideLabel(vaddr, size, value) != Psm::Labels::Action::Timeline) {
			return false; // the caller defers it behind that label (CpVisibleLabelOverlaps), or writes it
		}
	}
	#if defined(KEEL_GPU)
	return WriteLabel(vaddr, data, size) || KR().write_data(vaddr, data, size);
#else
	return WriteLabel(vaddr, data, size) || Psm::Sync::TryWriteDataGpu(vaddr, data, size);
#endif
}
void BufferCache::ReadMemory(uint64_t vaddr, uint64_t size, bool, bool) {
#if defined(KEEL_GPU)
	(void)KR().on_cpu_read(vaddr, size);
#else
	(void)Psm::Sync::OnCpuRead(vaddr, size);
#endif
}
// "GPU dirty": uncompleted GPU work writes the bytes (guest memory is zero copy: once the tick
// completed they are in it). The CP then waits for it (SynchronizeGpuBackingForRead) or lets the
// GPU read them (indirect arguments).
bool BufferCache::HasGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
#if defined(KEEL_GPU)
	return KR().gpu_write_pending(vaddr, size);
#else
	return Psm::Sync::GpuWritePending(vaddr, size);
#endif
}
bool BufferCache::IsRegionGpuModified(uint64_t vaddr, uint64_t size) {
#if defined(KEEL_GPU)
	return KR().gpu_write_pending(vaddr, size);
#else
	return Psm::Sync::GpuWritePending(vaddr, size);
#endif
}
bool BufferCache::IsRegionGpuModifiedRelaxed(uint64_t vaddr, uint64_t size) const {
#if defined(KEEL_GPU)
	return KR().gpu_write_pending(vaddr, size);
#else
	return Psm::Sync::GpuWritePending(vaddr, size);
#endif
}
bool BufferCache::HasPendingBackingPublication(uint64_t, uint64_t) const { return false; }
void BufferCache::WaitBackingPublications(uint64_t, uint64_t) {}
bool BufferCache::GpuDirtyMirrorMatches(uint64_t, uint64_t) { return true; }
void BufferCache::InplaceBeforeCpWrite(uint64_t, uint64_t) {}
void BufferCache::IssueEagerReadbacks() {}
bool BufferCache::TakeEagerFlushRequest(bool) { return false; }
void BufferCache::AdvanceFrame() noexcept {}
bool BufferCache::CpWriteThroughEnabled() { return false; }
bool BufferCache::TryCpWriteThrough(uint64_t, const void*, uint64_t) { return false; }
bool BufferCache::CpValueUnwritten(uint64_t, uint64_t) { return false; }
bool BufferCache::BdaLazyLabelMustDefer() { return false; }
bool BufferCache::BdaFenceFlipGateMode() { return false; }
void BufferCache::BdaLazyAtFlip() {}

bool TextureCache::IsRegionGpuModified(uint64_t, uint64_t) { return false; }
bool TextureCache::IsRegionGpuOwnedForRead(uint64_t, uint64_t) { return false; }

namespace StreamCopyDefer {
bool LabelWaitsForHostCopies() { return false; }
void NoteGuestWrite(uint64_t, uint64_t) {}
void NoteGpuOnlyWrite(uint64_t, uint64_t) {}
void NoteFrameBoundary() {}
} // namespace StreamCopyDefer

// ---- RenderMutex -------------------------------------------------------------------------------------
void RenderMutex::BecomeOwner() {
	m_mutex.Lock();
	m_owner_exists = true;
	m_asymmetric   = false; // every owner acquisition takes the mutex
	m_owner_depth  = 0;
	m_owner_locked = false;
	t_owner        = true;
	m_mutex.Unlock();
}
void RenderMutex::ResignOwner() {
	m_mutex.Lock();
	t_owner        = false;
	m_owner_exists = false;
	m_mutex.Unlock();
}
void RenderMutex::OwnerLockSlow() {
	m_busy.store(0, std::memory_order_release);
	m_mutex.Lock();
	m_owner_locked = true;
}
void RenderMutex::OwnerUnlockSlow() {
	m_owner_locked = false;
	m_mutex.Unlock();
}
void RenderMutex::RequesterLock() {
	if (t_requester_depth++ == 0) {
		m_mutex.Lock();
	}
}
void RenderMutex::RequesterUnlock() {
	if (--t_requester_depth == 0) {
		m_mutex.Unlock();
	}
}

// ---- Sync: end-of-pipe events, flips, interrupts (host_gpu/renderer/sync.cpp) --------------------------
// Labels themselves are written by the command processor (TryDeferLabel: at the tick's completion
// with KYTY_LABEL_MODE=completion/split); these add the interrupt or the flip behind them, on the
// completion runner of the recording tick.
namespace Sync {

uint64_t ReadReferenceClock() {
	const auto host_frequency = LibKernel::KernelGetTscFrequency();
	const auto host_ticks     = LibKernel::KernelReadTsc();
	uint64_t   value          = 0;
	if (!ScaleReferenceClock(host_ticks, host_frequency, value)) {
		EXIT("cannot scale host clock, ticks=0x%016" PRIx64 " frequency=%" PRIu64 "\n", host_ticks,
		     host_frequency);
	}
	return value;
}

void TriggerEopEventAtEndOfPipe(CommandBuffer& buffer, int event_id, uint32_t context_id) {
	GuestBarrier(Fx::BarrierKind::GfxEop);
	auto& renderer = buffer.GetContext();
	renderer.GetCommandScheduler().DeferPriorityOperation(
	    [&renderer, event_id, context_id] { renderer.TriggerInterrupt(event_id, context_id); },
	    CommandScheduler::PriorityOperationKind::EopInterrupt);
}

static uint64_t At(const void* label) { return reinterpret_cast<uint64_t>(label); }

// The twelve variants are one thing: what they do is data (keel/front_eop.h, EopPlanFor): a GFX end-of-pipe barrier now, then
// on the completion runner of the tick an interrupt and/or the completion of a flip request.
void CompleteFlipFromRunner(RenderContext& renderer, uint64_t request_id);
static void RunEop(Keel::Front::EopVariant variant, CommandBuffer& buffer, uint64_t label, uint64_t value, int event_id,
                   uint32_t context_id, uint64_t request_id) {
	const auto plan = Keel::Front::EopPlanFor(variant);
	if (plan.log != Keel::Front::EopLog::None) {
		LogLabel(plan.log == Keel::Front::EopLog::Eop ? "eop" : "eop-int", label, plan.log_bytes, value);
	}
	if (plan.barrier) {
		GuestBarrier(Fx::BarrierKind::GfxEop);
	}
	auto& renderer = buffer.GetContext();
	if (plan.flip && plan.interrupt) { // flip first, then the interrupt (context 0)
		renderer.GetCommandScheduler().DeferPriorityOperation([&renderer, event_id, request_id] {
			CompleteFlipFromRunner(renderer, request_id);
			renderer.TriggerInterrupt(event_id, 0);
		});
	} else if (plan.flip) {
		renderer.GetCommandScheduler().DeferPriorityOperation(
		    [&renderer, request_id] { CompleteFlipFromRunner(renderer, request_id); });
	} else if (plan.interrupt) {
		renderer.GetCommandScheduler().DeferPriorityOperation(
		    [&renderer, event_id, context_id] { renderer.TriggerInterrupt(event_id, context_id); },
		    CommandScheduler::PriorityOperationKind::EopInterrupt);
	}
}

using Keel::Front::EopVariant;
void WriteAtEndOfPipe32(uint64_t, CommandBuffer& b, uint32_t* dst, uint32_t value) {
	RunEop(EopVariant::Write32, b, At(dst), value, 0, 0, 0);
}
void WriteAtEndOfPipe64(uint64_t, CommandBuffer& b, uint64_t* dst, uint64_t value) {
	RunEop(EopVariant::Write64, b, At(dst), value, 0, 0, 0);
}
void WriteAtEndOfPipeGds32(uint64_t, CommandBuffer& b, uint32_t*, uint32_t, uint32_t) {
	RunEop(EopVariant::WriteGds32, b, 0, 0, 0, 0, 0);
}
void WriteAtEndOfPipeWithWriteBack32(uint64_t, CommandBuffer& b, uint32_t* dst, uint32_t value) {
	RunEop(EopVariant::WriteBack32, b, At(dst), value, 0, 0, 0);
}
void WriteAtEndOfPipeWithWriteBack64(uint64_t, CommandBuffer& b, uint64_t* dst, uint64_t value) {
	RunEop(EopVariant::WriteBack64, b, At(dst), value, 0, 0, 0);
}
void WriteAtEndOfPipeWithInterrupt32(uint64_t, CommandBuffer& b, uint32_t* dst, uint32_t value, int event_id,
                                     uint32_t context_id) {
	RunEop(EopVariant::Interrupt32, b, At(dst), value, event_id, context_id, 0);
}
void WriteAtEndOfPipeWithInterrupt64(uint64_t, CommandBuffer& b, uint64_t* dst, uint64_t value, int event_id,
                                     uint32_t context_id) {
	RunEop(EopVariant::Interrupt64, b, At(dst), value, event_id, context_id, 0);
}
void WriteAtEndOfPipeWithInterruptWriteBack32(uint64_t, CommandBuffer& b, uint32_t* dst, uint32_t value, int event_id,
                                              uint32_t context_id) {
	RunEop(EopVariant::InterruptWriteBack32, b, At(dst), value, event_id, context_id, 0);
}
void WriteAtEndOfPipeWithInterruptWriteBack64(uint64_t, CommandBuffer& b, uint64_t* dst, uint64_t value, int event_id,
                                              uint32_t context_id) {
	RunEop(EopVariant::InterruptWriteBack64, b, At(dst), value, event_id, context_id, 0);
}

void ServiceBdaFenceFlips(RenderContext&) {}

void CompleteFlipFromRunner(RenderContext& renderer, uint64_t request_id) {
	renderer.GetVideoOut().CompleteFlip(request_id);
}

uint64_t PrepareVideoOutFlip(CommandBuffer& buffer, int handle, int index, int flip_mode,
                             int64_t flip_arg) {
	if (Keel::Stall::Inject::Take(Keel::Stall::Inject::Where::FlipSlot)) [[unlikely]] {
		Keel::Stall::Scope stall(Keel::Stall::Site::FlipSlot, static_cast<uint64_t>(handle), 1);
		PSM_LOG("NPS5_STALL_INJECT flipslot: the flip queue stays full, the slot wait does not come back (test)");
		Keel::Stall::Inject::Hold();
	}
	Keel::Stall::LazyScope full; // the whole wait for a slot, all its retries
	for (;;) {
		uint64_t   request_id = 0;
		auto&      video_out  = buffer.GetContext().GetVideoOut();
		const auto result =
		    video_out.SubmitFlipFromGpu(buffer, handle, index, flip_mode, flip_arg, request_id);
		if (result == OK) {
			EXIT_IF(request_id == 0);
			return request_id;
		}
		if (result != VideoOut::VIDEO_OUT_ERROR_FLIP_QUEUE_FULL) {
			EXIT("GPU flip submission failed, result=%d handle=%d index=%d mode=%d arg=%" PRId64
			     "\n",
			     result, handle, index, flip_mode, flip_arg);
		}
		full.Note(Keel::Stall::Site::FlipSlot, static_cast<uint64_t>(handle), 0);
		video_out.WaitForSubmitSlot(handle);
	}
}

void WriteAtEndOfPipeOnlyFlip(uint64_t, CommandBuffer& buffer, int, int, int, int64_t, uint64_t request_id) {
	RunEop(EopVariant::OnlyFlip, buffer, 0, 0, 0, 0, request_id);
}
void WriteAtEndOfPipeWithFlip32(uint64_t, CommandBuffer& buffer, uint32_t*, uint32_t, int, int, int, int64_t,
                                uint64_t request_id) {
	RunEop(EopVariant::Flip32, buffer, 0, 0, 0, 0, request_id);
}
void WriteAtEndOfPipeWithInterruptWriteBackFlip32(uint64_t, CommandBuffer& buffer, uint32_t*, uint32_t, int, int, int,
                                                  int64_t, uint64_t request_id, int event_id) {
	RunEop(EopVariant::InterruptWriteBackFlip32, buffer, 0, 0, event_id, 0, request_id);
}

static void InterruptEventResetFunc(LibKernel::EventQueue::KernelEqueueEvent* event) {
	EXIT_IF(event == nullptr);
	event->triggered    = false;
	event->event.fflags = 0;
	event->event.data   = 0;
}

// Interrupts the guest has not consumed yet merge into its pending event.
static void InterruptEventTriggerFunc(LibKernel::EventQueue::KernelEqueueEvent* event,
                                      void*                                     trigger_data) {
	EXIT_IF(event == nullptr);
	LibKernel::EventQueue::KernelEqueueApplyTrigger(
	    event, LibKernel::EventQueue::GraphicsInterruptNextState(
	               event->event, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(trigger_data))));
}

int AddEqEvent(RenderContext& renderer, LibKernel::EventQueue::KernelEqueue eq, int id,
               void* udata) {
	LibKernel::EventQueue::KernelEqueueEvent event;
	event.triggered           = false;
	event.event.ident         = static_cast<uintptr_t>(id);
	event.event.filter        = LibKernel::EventQueue::KERNEL_EVFILT_GRAPHICS;
	event.event.udata         = udata;
	event.event.fflags        = 0;
	event.event.data          = id;
	event.filter.reset_func   = InterruptEventResetFunc;
	event.filter.trigger_func = InterruptEventTriggerFunc;

	const int result = LibKernel::EventQueue::KernelAddEvent(eq, event);
	if (result == 0) {
		renderer.AddInterruptEq(eq, id);
	}
	return result;
}

int DeleteEqEvent(RenderContext& renderer, LibKernel::EventQueue::KernelEqueue eq, int id) {
	const int result = LibKernel::EventQueue::KernelDeleteEvent(
	    eq, static_cast<uintptr_t>(id), LibKernel::EventQueue::KERNEL_EVFILT_GRAPHICS);
	if (result == OK || result == LibKernel::KERNEL_ERROR_ENOENT) {
		renderer.DeleteInterruptEq(eq, id);
	}
	return result;
}

void ReadGds(const Buffer&, uint32_t* dst, uint32_t dw_offset, uint32_t dw_size) {
	// dst is the packet's: a guest address.
#if defined(KEEL_GPU)
	(void)KR().note_cpu_write(reinterpret_cast<uint64_t>(dst), uint64_t {dw_size} * 4u);
	KR().read_gds(Guest::Host(dst), dw_offset, dw_size);
#else
	(void)Psm::Memory::NoteCpuWrite(reinterpret_cast<uint64_t>(dst), uint64_t {dw_size} * 4u);
	Psm::Sync::ReadGds(Guest::Host(dst), dw_offset, dw_size);
#endif
}

} // namespace Sync

} // namespace Libs::Graphics

// ---- functions of left-out features the front end calls for every packet, read or flip -------------------
// "off" (0), without the generated stubs' accounting (a lock and a hash lookup per call): by their
// link names, so that their headers are not needed.
#define PSM_OFF(id, name)                                                                          \
	extern "C" uint64_t psm_off_##id() __asm__(name);                                             \
	extern "C" uint64_t psm_off_##id() { return 0; }
PSM_OFF(0, "__ZN4Libs8Graphics11RepeatTrace7EnabledEv")
PSM_OFF(1, "__ZN4Libs8Graphics8DrawPrep16PacketHookActiveEv")
PSM_OFF(2, "__ZN4Libs8Graphics10LowLatency14AfterDcbSubmitEv")
PSM_OFF(3, "__ZN4Libs8Graphics14RenderExecutor17SyncBindlessHeapsEv")
PSM_OFF(4, "__ZN4Libs8Graphics10LowLatency14NoteFlipPacketEv")
PSM_OFF(5, "__ZN4Libs8Graphics13NoteCubeFrameEv")
PSM_OFF(6, "__ZN4Libs8Graphics9MovieLean6ActiveEv")
PSM_OFF(7, "__ZN4Libs8Graphics8DrawPrep13UntouchedModeEv")
// 8 EopTimestamps::GetMode: psm_eop_clock.mm (NPS5_PSM_EOP_CBTIME)
PSM_OFF(9, "__ZN4Libs8Graphics14GpuBreadcrumbs10NoteShaderEyy")
PSM_OFF(10, "__ZN4Libs8Graphics9MovieLean10NoteShaderEyy")
PSM_OFF(11, "__ZN4Libs8Graphics11BufferCache22FinishBdaLazyCompletedEb")
PSM_OFF(12, "__ZN4Libs8Graphics8DrawPrep7GetModeEv")
PSM_OFF(13, "__ZN4Libs8Graphics9MovieLean11OnFrontFlipEv")
PSM_OFF(14, "__ZN4Libs8Graphics9MovieLean10ConfiguredEv")
PSM_OFF(15, "__ZN4Libs8Graphics10LowLatency17OnGpuFlipReservedEv")
PSM_OFF(16, "__ZN4Libs8Graphics13PipelineCache19WaitRtKernelsAtFlipEv")
PSM_OFF(17, "__ZN4Libs8Graphics28PerformanceOverlayRecordFlipEjj")
PSM_OFF(18, "__ZN4Libs8Graphics10LowLatency19SetNextPresentFrameEy")
PSM_OFF(19, "__ZN4Libs8Graphics20RenderDocOnGuestFlipERNS0_13RenderContextE")
PSM_OFF(20, "__ZN4Libs8Graphics13GpuOpProfiler11OnGuestFlipEv")
PSM_OFF(21, "__ZN4Libs8Graphics9GpuTiming11OnGuestFlipEv")
PSM_OFF(22, "__ZN4Libs8Graphics13EopTimestamps11OnGuestFlipEv")
// 23 RenderExecutor::GpuInstanceCountEnabled: below (NPS5_PSM_GPU_INSTANCES)
PSM_OFF(24, "__ZN4Libs8Graphics8ImageOps8ValidateERKNS0_9ImageInfoE")
#undef PSM_OFF
// NPS5_PSM_GPU_INSTANCES=1/2 (psm_gpu_instances.h; default off as before): the front end hands a draw that inherits a native
// indirect draw's instance count the count's guest address, and psm reads it on the GPU (keel_gpu too: psm_keel_convert.h carries the address).
extern "C" uint64_t psm_gpu_instance_count_enabled() __asm__("__ZN4Libs8Graphics14RenderExecutor23GpuInstanceCountEnabledEv");
extern "C" uint64_t psm_gpu_instance_count_enabled() {
	static const uint64_t on = Libs::Graphics::Psm::GpuInstances::ParseWord(std::getenv("NPS5_PSM_GPU_INSTANCES")) != 0 ? 1u : 0u;
	return on;
}
