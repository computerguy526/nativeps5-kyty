#ifndef KEEL_HOST_RATE_H_
#define KEEL_HOST_RATE_H_

// KEEL_PACE=adaptive: on an adaptive-refresh (ProMotion) panel the system picks the refresh rate from what it sees; a game that is
// paced to an interval T (the words / the auto pacer: whole steps of 1/120 s) is shown evenly only if the panel runs at a rate that
// divides T. This turns T into the CADisplayLink preferredFrameRateRange the game asks for (min = max = preferred = 1/T, or the
// smallest whole multiple of it the panel supports), with a debounce and a minimum hold so the request never flaps.
// No interval in force = no request (the system's own choice, as today). Pure; tests/keel/KeelRateTests.cpp.

#include <algorithm>
#include <cmath>

namespace Keel::Host {

struct PanelRange {
	double min_hz = 60.0; // lowest rate the panel runs
	double max_hz = 60.0; // highest
	bool   Adaptive() const { return max_hz > min_hz + 0.5; }
};

struct FrameRange {
	bool  set       = false; // false: no request
	float min       = 0.0f;
	float max       = 0.0f;
	float preferred = 0.0f;
	bool  Same(const FrameRange& o) const {
		return set == o.set && (!set || (std::fabs(preferred - o.preferred) < 0.25f && std::fabs(min - o.min) < 0.25f && std::fabs(max - o.max) < 0.25f));
	}
};

// interval_s: the interval in force (0: none).
inline FrameRange PickRange(double interval_s, const PanelRange& panel) {
	if (!(interval_s > 0.0) || !panel.Adaptive()) return {};
	double fps = 1.0 / interval_s;
	if (fps < panel.min_hz) fps *= std::ceil(panel.min_hz / fps - 1e-9); // a whole multiple the panel can run
	fps = std::min(fps, panel.max_hz);
	fps = std::max(fps, panel.min_hz);
	const auto f = static_cast<float>(fps);
	return {true, f, f, f};
}

class RateController {
public:
	static constexpr double kDebounceS = 0.5; // a new request must stand this long
	static constexpr double kHoldS     = 2.0; // and no change within this long of the last
	static constexpr double kReleaseS  = 2.0; // no interval for this long: the request is released

	// Returns true when the request to the display link changed (read Current()).
	bool Tick(double now, double interval_s, const PanelRange& panel) {
		const FrameRange want = PickRange(interval_s, panel);
		if (want.Same(m_current)) {
			m_pending = false;
			return false;
		}
		if (!m_pending || !want.Same(m_want)) {
			m_pending = true;
			m_want    = want;
			m_since   = now;
		}
		const double need = want.set ? kDebounceS : kReleaseS;
		if (now - m_since < need) return false;
		if (m_changed_at > 0.0 && now - m_changed_at < kHoldS) return false;
		m_current    = want;
		m_changed_at = now;
		m_pending    = false;
		m_changes++;
		return true;
	}
	const FrameRange& Current() const { return m_current; }
	int               Changes() const { return m_changes; }

private:
	FrameRange m_current, m_want;
	bool       m_pending    = false;
	double     m_since      = 0.0;
	double     m_changed_at = 0.0;
	int        m_changes    = 0;
};

} // namespace Keel::Host

#endif
