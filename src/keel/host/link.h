#ifndef KEEL_HOST_LINK_H_
#define KEEL_HOST_LINK_H_

// KEEL_PACE=link (only with KEEL_HOST=1; anything else = off, the default): the present path aims frames at the display's own
// refreshes (CADisplayLink timestamps -> VsyncGrid -> presentDrawable:atTime:). LinkClock is the process-wide, thread-safe holder:
// the display-link callback (main thread) feeds it, the renderer's present path asks it. Not ready (too few samples, stale, adaptive
// screen, link not running) = it answers 0 and the caller keeps today's afterMinimumDuration path.

#include "keel/host.h"
#include "keel/host/vsync.h"

#include <cstdlib>
#include <cstring>
#include <mutex>

namespace Keel::Host {

inline bool ParseLink(const char* v) { return v != nullptr && std::strcmp(v, "link") == 0; }
inline bool LinkEnabled() {
	static const bool on = Selected() == Impl::Keel && ParseLink(std::getenv("KEEL_PACE"));
	return on;
}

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
	double   Period() { std::lock_guard l(m_mutex); return m_grid.Period(); }
	unsigned Used() { std::lock_guard l(m_mutex); return m_used; }
	unsigned Fallbacks() { std::lock_guard l(m_mutex); return m_fallback; }
	unsigned Feeds() { std::lock_guard l(m_mutex); return m_feeds; }
	void     Reset() { std::lock_guard l(m_mutex); m_grid = VsyncGrid(); m_used = m_fallback = m_feeds = 0; }

private:
	std::mutex m_mutex;
	VsyncGrid  m_grid;
	unsigned   m_used = 0, m_fallback = 0, m_feeds = 0;
};

} // namespace Keel::Host

#endif
