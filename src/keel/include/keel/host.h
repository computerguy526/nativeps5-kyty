#ifndef KEEL_HOST_H_
#define KEEL_HOST_H_

// Keel host shell (workstream C): window, pads, haptics, present pacing, cards. Public header: plain types only.
// KEEL_HOST=0|1 (default 0, read once at start): 0 = Kyty's own shell, 1 = Keel's. Exists only on keel/*.

#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace Keel {

// What the renderer needs from the window: handed to the renderer at start (keel/render.h `start`).
struct HostWindow {
	void*    ns_window   = nullptr; // NSWindow*
	void*    metal_layer = nullptr; // CAMetalLayer*
	uint32_t pixel_w     = 0;
	uint32_t pixel_h     = 0;
	double   refresh_hz  = 0.0; // 0: unknown
	bool     adaptive    = false;
};

namespace Host {

enum class Impl : uint8_t { Kyty = 0, Keel = 1 };

// "1" selects Keel's shell; everything else (unset, "0", junk) keeps Kyty's.
inline Impl ParseSelected(const char* value) {
	return value != nullptr && value[0] == '1' && value[1] == '\0' ? Impl::Keel : Impl::Kyty;
}
inline Impl Selected() {
	static const Impl impl = ParseSelected(std::getenv("KEEL_HOST"));
	return impl;
}

// The present plan (src/keel/host/pace.h PresentPlan), as the renderer and the flip throttle read it. One writer (the pace
// thread, PublishPlan), any reader (CurrentPlan); each field is its own relaxed atomic, a reader may see fields of two
// neighbouring plans for one frame, which is harmless (they only ever differ by one interval step).
struct PlanSnapshot {
	double throttle_s     = 0.0; // guest throttle; 0 = none
	double min_duration_s = 0.0; // presentDrawable:afterMinimumDuration:; 0 = show when done
	int    drawables      = 2;
};
namespace Detail {
struct PlanCell {
	std::atomic<double> throttle {0.0}, min_duration {0.0};
	std::atomic<int>    drawables {2};
};
inline PlanCell& Cell() {
	static PlanCell c;
	return c;
}
} // namespace Detail
inline void PublishPlan(const PlanSnapshot& p) {
	auto& c = Detail::Cell();
	c.throttle.store(p.throttle_s, std::memory_order_relaxed);
	c.min_duration.store(p.min_duration_s, std::memory_order_relaxed);
	c.drawables.store(p.drawables, std::memory_order_relaxed);
}
inline PlanSnapshot CurrentPlan() {
	auto& c = Detail::Cell();
	return {c.throttle.load(std::memory_order_relaxed), c.min_duration.load(std::memory_order_relaxed),
	        c.drawables.load(std::memory_order_relaxed)};
}

// The auto pacer's interval (KYTY_PACER=1): the front end's one controller (videoOut.cpp PacerTick) publishes it; the renderer side
// reads it (PresentPlan::Tick via PaceInputs::auto_interval_s). 0 = none. One controller, two readers: no second estimator.
namespace Detail {
inline std::atomic<double>& AutoPacerCell() {
	static std::atomic<double> t {0.0};
	return t;
}
} // namespace Detail
inline void   SetAutoPacerInterval(double s) { Detail::AutoPacerCell().store(s, std::memory_order_relaxed); }
inline double AutoPacerInterval() { return Detail::AutoPacerCell().load(std::memory_order_relaxed); }

// The window the host made, for the renderer's start(const HostWindow*) (psm_keel.mm): published once by the window code,
// read by anyone. An all-zero window = none yet.
namespace Detail {
inline HostWindow& WindowCell() {
	static HostWindow w;
	return w;
}
inline std::atomic<bool>& WindowReady() {
	static std::atomic<bool> r {false};
	return r;
}
} // namespace Detail
inline void PublishWindow(const HostWindow& w) {
	Detail::WindowCell() = w;
	Detail::WindowReady().store(true, std::memory_order_release);
}
// nullptr until PublishWindow ran (the pointer stays valid for the process's life).
inline const HostWindow* CurrentWindow() {
	return Detail::WindowReady().load(std::memory_order_acquire) ? &Detail::WindowCell() : nullptr;
}

// The capture key '=' (host-level): a consumer registers its function; with none registered '=' is the game's key.
using CaptureFn = void (*)();
namespace Detail {
inline std::atomic<CaptureFn>& CaptureCell() {
	static std::atomic<CaptureFn> fn {nullptr};
	return fn;
}
} // namespace Detail
inline void      SetCaptureHandler(CaptureFn fn) { Detail::CaptureCell().store(fn, std::memory_order_release); }
inline CaptureFn CaptureHandler() { return Detail::CaptureCell().load(std::memory_order_acquire); }

} // namespace Host
} // namespace Keel

#endif
