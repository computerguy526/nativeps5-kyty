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

} // namespace Host
} // namespace Keel

#endif
