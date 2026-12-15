// SPDX-License-Identifier: GPL-2.0-only
// Owner: part flip. keel/cp_ports.h filled from Kyty's VideoOut / EventQueue / Memory until keel_vout / keel_gmem land. Built into
// keel_gpu only (one of the two files of keel_cp that include Kyty headers, with shadow_kyty.cpp).
//
// Behaviour reference: Sync::PrepareVideoOutFlip / CompleteFlipFromRunner (psm_seam_sync.mm), CommandProcessor::ExecWaitFlipDone and
// PrepareCpuFlip, NoteCpWrite (graphicsRun.cpp). The memory ports keep the shape of keel/gmem.h (keel_gmem_read_ptr / copy_out /
// write) so keel_gmem replaces them by assignment (KEEL_GMEM=1) without a change in the CP.
#include "keel/cp_ports.h"
#include "keel/cp.h"
#include "keel/cp/back.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <execinfo.h>
#include <pthread.h>
#include <unistd.h>

#include "common/fatalHook.h"
#include "common/guestAddress.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "common/liveSwitch.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/sceneSkip.h"
#include "graphics/host_gpu/renderer/sync.h"
#include "graphics/presentation/videoOut.h"
#include "kernel/memory.h"
#include "kernel/syncOnAddress.h"
#include "libs/errno.h"

namespace Keel::Cp {
namespace {

using Libs::Graphics::CommandBuffer;
using Libs::Graphics::RenderContext;

struct Bound {
	std::atomic<RenderContext*> renderer {nullptr};
	// Kyty's flip queue wants the recording command buffer (the present is prepared into it). The binder (the hook in the CP bridge)
	// says how to get the current one on the recorder thread; null = none.
	std::atomic<CommandBuffer& (*)()> current_buffer {nullptr};
};
Bound g_b;

RenderContext& R() { return *g_b.renderer.load(std::memory_order_acquire); }
auto&          VO() { return R().GetVideoOut(); }

void KInterrupt(int event_id, uint32_t context_id) { R().TriggerInterrupt(event_id, context_id); }

// Kyty's ExecFlip / PrepareCpuFlip frame boundary (graphicsRun.cpp CpFlipHooks, then PageManager::NoteCpFlip). CpDecide::Report
// (Kyty CP statistics) and the Vulkan pipeline cache's WaitRtKernelsAtFlip have no part under Keel's CP.
void KAfterFlip() {
	::Live::OnCpFlip();
	Libs::Graphics::SceneSkip::OnCpFlip();
	Libs::Graphics::PageManager::NoteCpFlip();
}

void KWake(uint64_t addr) {
	Libs::LibKernel::SyncOnAddress::WakeAfterEmulatorWrite(Guest::Ptr<volatile void>(addr), sizeof(uint32_t));
}

int KFlipSubmit(int handle, int index, int mode, int64_t arg, uint64_t* request_id) {
	auto* get = g_b.current_buffer.load(std::memory_order_acquire);
	if (get == nullptr) {
		return Libs::VideoOut::VIDEO_OUT_ERROR_INVALID_HANDLE;
	}
	return VO().SubmitFlipFromGpu(get(), handle, index, mode, arg, *request_id);
}
void KFlipWaitSlot(int handle) { VO().WaitForSubmitSlot(handle); }
void KFlipComplete(uint64_t id) { VO().CompleteFlip(id); }
void KFlipPrepare(uint64_t id) {
	if (auto* get = g_b.current_buffer.load(std::memory_order_acquire)) {
		VO().PrepareFlip(id, get());
	}
}
bool     KFlipPending(int handle, int index, uint64_t before) { return VO().IsFlipPending(handle, index, before); }
bool     KFlipDone(int handle, int index) { return !VO().IsFlipPending(handle, index, UINT64_MAX); }
uint64_t KFlipNextId() { return VO().NextFlipRequestId(); }

const uint8_t* KReadPtr(uint64_t addr, uint64_t size) {
	return addr == 0 ? nullptr : static_cast<const uint8_t*>(Libs::LibKernel::Memory::GuestReadPtr(addr, size));
}
bool KCopyOut(uint64_t addr, void* dst, uint64_t size) {
	return addr != 0 && Libs::LibKernel::Memory::GuestReadCopyNoFault(dst, addr, size);
}
bool KWrite(uint64_t addr, const void* src, uint64_t size) {
	if (!Keel::Cp::back::GuestWindow(addr, size)) { // outside the guest window: host memory that is not the guest's (pg-drr 12-15)
		return false;
	}
	std::memcpy(Guest::Ptr<void>(addr), src, size);
	Libs::Graphics::NoteCpWrite(addr, size); // the renderer and the decision journal hear about it once
	return true;
}
uint64_t KRefClock() { return Libs::Graphics::Sync::ReadReferenceClock(); }
uint64_t KNowNs() {
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

// A fatal error (EXIT / EXIT_IF) under Keel's CP says where it happened: the failing thread's name, the command processor's
// counters, and the return addresses (the report itself has no stack on macOS). The Rayman TNT1 rc 65 of 12-13 ("unknown RDNA2
// instruction family", keel_ry1) left nothing to tell which draw or which thread decoded the bad program. Chains to the hook that
// was installed before (the refused-program record).
std::atomic<Common::FatalHookFn> g_prev_fatal {nullptr};
void KFatalContext(std::string_view text) {
	static std::atomic<bool> once {false};
	if (!once.exchange(true)) {
		char name[64] = {};
		(void)pthread_getname_np(pthread_self(), name, sizeof name);
		char line[700] = {};
		(void)Keel::Cp::FormatStats(line, sizeof line);
		std::fprintf(stderr, "[keel-cp] fatal on thread '%s'%s | %s\n", name, Keel::Cp::IsRecordingThread() ? " (the recorder)" : "", line);
		void*     frames[40];
		const int n = backtrace(frames, 40);
		std::fflush(stderr);
		backtrace_symbols_fd(frames, n, STDERR_FILENO);
	}
	if (const auto prev = g_prev_fatal.load(std::memory_order_acquire); prev != nullptr && prev != &KFatalContext) prev(text);
}

} // namespace

// Called by the bridge hook before Keel::Cp::Start: the Kyty render context and the way to reach the recording command buffer.
void BindKytyPorts(Libs::Graphics::RenderContext* renderer, Libs::Graphics::CommandBuffer& (*current_buffer)()) {
	g_b.current_buffer.store(current_buffer, std::memory_order_release);
	g_b.renderer.store(renderer, std::memory_order_release);
	if (const auto prev = Common::SetFatalHook(&KFatalContext); prev != &KFatalContext) g_prev_fatal.store(prev, std::memory_order_release);
}

void FillKytyPorts(Ports* p) {
	*p                      = Ports {};
	p->size                 = sizeof(Ports);
	p->interrupt            = KInterrupt;
	p->wake_address         = KWake;
	p->flip_submit          = KFlipSubmit;
	p->flip_wait_slot       = KFlipWaitSlot;
	p->flip_complete        = KFlipComplete;
	p->flip_done            = KFlipDone;
	p->flip_prepare         = KFlipPrepare;
	p->flip_pending         = KFlipPending;
	p->flip_next_request_id = KFlipNextId;
	p->read_ptr             = KReadPtr;
	p->copy_out             = KCopyOut;
	p->write                = KWrite;
	p->reference_clock      = KRefClock;
	p->now_ns               = KNowNs;
	p->after_flip           = KAfterFlip;
}

} // namespace Keel::Cp
