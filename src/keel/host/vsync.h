#ifndef KEEL_HOST_VSYNC_H_
#define KEEL_HOST_VSYNC_H_

// Keel vsync grid: the display's own refresh times (CADisplayLink callbacks: timestamp, targetTimestamp, duration) as a clock the
// present path can aim at: presentDrawable:atTime: with a time inside the refresh before the wanted slot, so a frame lands on
// exactly the refresh the plan says, not "about an interval after the last one, rounded by the compositor".
// Rules (same spirit as psm_pacing.h): a frame that is late is shown at the next refresh and never held; a hold is at most the
// interval; with no interval the next refresh after the frame is done; an adaptive (ProMotion) screen has no grid and returns 0
// (the caller falls back to afterMinimumDuration). Pure: no clock, no objc. tests/keel/KeelVsyncTests.cpp.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace Keel::Host {

class VsyncGrid {
public:
	static constexpr size_t kMinSamples = 8;
	static constexpr size_t kKeep       = 32;
	static constexpr double kStaleS     = 1.0; // no callback for this long: the grid is not trusted

	// One display-link callback. timestamp: the refresh this callback is for; target: the next one (0: unknown); duration: the
	// link's nominal frame duration (0: unknown). All seconds on one clock (CACurrentMediaTime).
	void Feed(double timestamp, double target, double duration) {
		if (!(timestamp > 0.0)) return;
		if (!m_ts.empty() && timestamp <= m_ts.back()) return; // out of order / repeated
		if (!m_ts.empty() && m_period > 0.0) {
			const double gap = timestamp - m_ts.back();
			// a refresh rate change: far from a whole number of periods
			const double n = std::round(gap / m_period);
			if (n < 1.0 || std::fabs(gap - n * m_period) > 0.25 * m_period) Reset();
		}
		m_ts.push_back(timestamp);
		if (m_ts.size() > kKeep) m_ts.erase(m_ts.begin());
		m_last = timestamp;
		(void)target;
		Estimate(duration);
	}
	void SetAdaptive(bool a) { m_adaptive = a; }
	void Reset() {
		m_ts.clear();
		m_period = 0.0;
	}

	double Period() const { return m_period; }
	bool   Ready(double now) const {
		return !m_adaptive && m_period > 0.0 && m_ts.size() >= kMinSamples && now - m_last < kStaleS;
	}

	// The first refresh at or after t (seconds); 0 when not ready.
	double SlotAtOrAfter(double now, double t) const {
		if (!Ready(now)) return 0.0;
		const double k = std::ceil((t - m_last) / m_period - 1e-9);
		return m_last + k * m_period;
	}
	// Index of the refresh nearest to t (relative to the latest callback).
	double SlotIndex(double t) const { return std::round((t - m_last) / m_period); }

	// The time to hand presentDrawable:atTime: for a frame done at `now`; `last_shown`: when the previous frame was on the screen
	// (0: unknown); `interval`: the plan's interval (0: none). 0: no grid, use the other path.
	double PresentTime(double now, double last_shown, double interval) const {
		if (!Ready(now)) return 0.0;
		const double lead = std::min(0.25 * m_period, 0.004);
		double       slot = SlotAtOrAfter(now, now + 0.001); // the next refresh a present now can still make (1 ms of margin)
		if (interval > 0.0 && last_shown > 0.0) {
			// whole refreshes, as many as fit (one more would be a lower rate than the game's)
			const double steps = std::max(1.0, std::floor(interval / m_period + 0.05));
			const double want  = m_last + (SlotIndex(last_shown) + steps) * m_period;
			if (want > slot) slot = want; // early: held for its place, never beyond the interval
		}
		return slot - lead;
	}

private:
	void Estimate(double duration) {
		if (m_ts.size() < 2) {
			if (duration > 0.0 && m_period == 0.0) m_period = duration;
			return;
		}
		std::vector<double> d;
		for (size_t i = 1; i < m_ts.size(); ++i) {
			double g = m_ts[i] - m_ts[i - 1];
			const double base = m_period > 0.0 ? m_period : (duration > 0.0 ? duration : g);
			const double n    = std::max(1.0, std::round(g / base)); // a missed callback spans n periods
			d.push_back(g / n);
		}
		std::nth_element(d.begin(), d.begin() + static_cast<std::ptrdiff_t>(d.size() / 2), d.end());
		m_period = d[d.size() / 2];
	}

	std::vector<double> m_ts;
	double              m_period   = 0.0;
	double              m_last     = 0.0;
	bool                m_adaptive = false;
};

} // namespace Keel::Host

#endif
