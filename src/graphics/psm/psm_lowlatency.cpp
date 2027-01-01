// psm: the guest side of Libs::Graphics::LowLatency (graphics/presentation/window/lowLatency.h) for the Metal renderer.
//
// The Vulkan renderer numbers guest frames for NVIDIA's low-latency mode (VK_NV_low_latency2, ASTROHYBRID_LOW_LATENCY=1) and for
// frame generation (DLSS-G). Neither exists on Apple's GPUs, so on Metal the mode is always unavailable and its frame counter is
// off: exactly the Vulkan renderer's own behaviour when the device lacks the extension (Counting() false there). Every call
// below returns what that path returns: frame 0 = "no latency frame", nothing marked, nothing slept.
//
// Before this file these calls were generated stubs (psm_seam_stubs.S) that returned the same 0 but logged
// "[psm] unsupported: stub ..." once each. Titles that flip from the CPU (sceVideoOutSubmitFlip: Unity titles such as
// PPSA28997) called BeginCpuFlip / TakeCpuFlipFrame / EndCpuFlip at their first flip, and the Metal gate counted them as stubs.
// The CPU-flip calls are here; NoteFlipPacket, AfterDcbSubmit, OnGpuFlipReserved and SetNextPresentFrame are psm_seam_sync.mm's
// PSM_OFF rows (0, no accounting); the device, swapchain and present calls are Vulkan-only and never linked into psm.
//
// Test: tests/psm/psm_lowlatency_test.cpp.

#include "graphics/presentation/window/lowLatency.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace Libs::Graphics::LowLatency {

namespace {

// The thread's frame between BeginCpuFlip and the reservation's TakeCpuFlipFrame (as the Vulkan side keeps it).
thread_local uint64_t t_cpu_flip_frame = 0;

// Counting is never on here: no low-latency driver mode and no frame generation on Metal.
constexpr bool Counting() {
	return false;
}

} // namespace

bool Requested() {
	static const bool requested = [] {
		const char* v = std::getenv("ASTROHYBRID_LOW_LATENCY");
		const bool  on = v != nullptr && *v != 0 && std::strcmp(v, "0") != 0;
		if (on) {
			std::printf("LowLatency: requested but unavailable on the Metal renderer (no VK_NV_low_latency2): off\n");
		}
		return on;
	}();
	return requested;
}

bool WantExtensions(bool /*has_low_latency2*/, bool /*has_present_id*/) {
	return false;
}

bool Enabled() {
	return false;
}

uint64_t BeginCpuFlip() {
	(void)Requested(); // the one "unavailable" line, at the first CPU flip, when it was asked for
	static_assert(!Counting(), "Metal has no low-latency mode and no frame generation");
	t_cpu_flip_frame = 0;
	return 0;
}

uint64_t TakeCpuFlipFrame() {
	const auto frame = t_cpu_flip_frame;
	t_cpu_flip_frame = 0;
	return frame;
}

void EndCpuFlip(uint64_t /*frame*/) {}

} // namespace Libs::Graphics::LowLatency
