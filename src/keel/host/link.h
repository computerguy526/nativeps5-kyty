#ifndef KEEL_HOST_LINK_H_
#define KEEL_HOST_LINK_H_

// KEEL_PACE=link (only with KEEL_HOST=1; anything else = off, the default): the present path aims frames at the display's own
// refreshes (CADisplayLink timestamps -> VsyncGrid -> presentDrawable:atTime:). LinkClock is the process-wide, thread-safe holder:
// the display-link callback (main thread) feeds it, the renderer's present path asks it. Not ready (too few samples, stale, adaptive
// screen, link not running) = it answers 0 and the caller keeps today's afterMinimumDuration path.

#include "keel/host.h"
#include "keel/host/rate.h"
#include "keel/host/vsync.h"

#include <cstdlib>
#include <cstring>
#include <mutex>

namespace Keel::Host {

enum class PaceMode { Off, Link, Adaptive };
// KEEL_PACE=link: aim presents at the display's refreshes. KEEL_PACE=adaptive: that, plus on an adaptive-refresh panel ask the system
// for the rate that divides the interval in force (rate.h). Anything else: off.
inline PaceMode ParsePaceMode(const char* v) {
	if (v == nullptr) return PaceMode::Off;
	if (std::strcmp(v, "link") == 0) return PaceMode::Link;
	if (std::strcmp(v, "adaptive") == 0) return PaceMode::Adaptive;
	return PaceMode::Off;
}
inline bool ParseLink(const char* v) { return ParsePaceMode(v) != PaceMode::Off; }
inline PaceMode Mode() {
	static const PaceMode m = Selected() == Impl::Keel ? ParsePaceMode(std::getenv("KEEL_PACE")) : PaceMode::Off;
	return m;
}
inline bool LinkEnabled() { return Mode() != PaceMode::Off; }
inline bool AdaptiveEnabled() { return Mode() == PaceMode::Adaptive; }

class LinkClock {
public:
	static LinkClock& Get() {
		static LinkClock c;
		return c;
	}
	void Feed(double timestamp, double target, double duration) {
		std::lock_guard l(m_mutex);
		m_grid.Feed(timestamp, target, duration);
		m_feeds++;
	}
	void SetAdaptive(bool a) {
		std::lock_guard l(m_mutex);
		m_grid.SetAdaptive(a);
	}
	// presentDrawable:atTime: argument, or 0 (use the other path).
	double PresentTime(double now, double last_shown, double interval) {
		std::lock_guard l(m_mutex);
		const double t = m_grid.PresentTime(now, last_shown, interval);
		(t > 0.0 ? m_used : m_fallback)++;
		return t;
	}
	// KEEL_PACE=adaptive: the interval in force (renderer side, each frame) and the panel; Control() is ticked from the link callback.
	void SetInterval(double s) { std::lock_guard l(m_mutex); m_interval = s; }
	void SetPanel(const PanelRange& p) { std::lock_guard l(m_mutex); m_panel = p; }
	// True when the request to the display link changed; `out` is the new request (set=false: release).
	bool Control(double now, FrameRange* out) {
		std::lock_guard l(m_mutex);
		if (!m_rate.Tick(now, m_interval, m_panel)) return false;
		*out = m_rate.Current();
		return true;
	}
	double   Period() { std::lock_guard l(m_mutex); return m_grid.Period(); }
	unsigned Used() { std::lock_guard l(m_mutex); return m_used; }
	unsigned Fallbacks() { std::lock_guard l(m_mutex); return m_fallback; }
	unsigned Feeds() { std::lock_guard l(m_mutex); return m_feeds; }
	void     Reset() { std::lock_guard l(m_mutex); m_grid = VsyncGrid(); m_rate = RateController(); m_interval = 0.0; m_used = m_fallback = m_feeds = 0; }

private:
	std::mutex m_mutex;
	VsyncGrid  m_grid;
	RateController m_rate;
	PanelRange     m_panel;
	double         m_interval = 0.0;
	unsigned   m_used = 0, m_fallback = 0, m_feeds = 0;
};

} // namespace Keel::Host

#endif
