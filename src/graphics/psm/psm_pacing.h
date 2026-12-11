#ifndef KYTY_GRAPHICS_PSM_PACING_H_
#define KYTY_GRAPHICS_PSM_PACING_H_

// psm: even frames on the screen, under the pacing words of the shipped stack. The front end's flip
// thread throttles the game to the interval of KYTY_FPS_LIMIT_MILLI (a number, or auto = AutoCap),
// KYTY_FPS_LIMIT or KYTY_PACER (videoOut.cpp); this renderer shows a frame when its GPU work is
// done, so frames that took longer or shorter reached the screen uneven. With an interval in force
// each frame is presented "not sooner than that interval after the one before"
// (presentDrawable:afterMinimumDuration:):
//  - a frame that is early waits, at most one interval, for its place;
//  - a frame that is late is shown at once, and the next one counts from there: a slow game is never
//    slowed down further (a pacer that held late frames locked a title at 25-40 fps);
//  - no interval (no word, or a screen rate AutoCap does not cap): as before, at once.
// Pure: tests/psm/psm_pacing_test.cpp.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace Libs::Graphics::Psm::Pacing {

struct Words {
	int64_t  limit_milli = 0; // KYTY_FPS_LIMIT_MILLI: milli-fps, -1 = auto, 0 = none
	uint32_t auto_milli  = 0; // what auto is now (0 = no cap)
	int64_t  limit       = 0; // KYTY_FPS_LIMIT
	int64_t  pacer       = 0; // KYTY_PACER: 0 off, 1 auto, else the fps
};

// The interval the front end throttles the game to, in seconds; 0: none. The order of the words is
// videoOut.cpp's (LimitMilli, then KYTY_FPS_LIMIT). KYTY_PACER=1 picks its interval inside the front
// end: not known here, so it is not paced on the screen.
[[nodiscard]] inline double IntervalOf(const Words& w) {
	const int64_t milli = w.limit_milli < 0   ? w.auto_milli
	                      : w.limit_milli > 0 ? w.limit_milli
	                      : w.pacer >= 10     ? w.pacer * 1000
	                      : w.limit >= 10     ? w.limit * 1000
	                                          : 0;
	return milli > 0 ? 1000.0 / static_cast<double>(milli) : 0.0;
}

// What presentDrawable:afterMinimumDuration: gets for an interval: a bit less, so that a frame due
// on a refresh is not rounded to the one after it. refresh_hz: the screen's (0: not known).
[[nodiscard]] inline double MinimumDuration(double interval, double refresh_hz) {
	if (!(interval > 0.0)) {
		return 0.0;
	}
	const double refresh = refresh_hz >= 24.0 ? 1.0 / refresh_hz : 1.0 / 60.0;
	return std::max(interval - std::min(0.25 * refresh, 0.004), 0.0);
}

// NPS5_PSM_PACING=2: with no interval in force, or one the game does not keep, the frames' own: one that is done
// sooner than the last ones came waits for the place they would give it. The interval is a bit less than what they
// took on average, and a frame waits for nothing while the ones before it are behind: so that frames cannot pile up,
// which would slow the game down.
class Rhythm {
public:
	static constexpr size_t Frames = 8;

	// A frame's GPU work has completed (seconds; in order).
	void Done(double at) {
		if (m_last > 0.0 && at > m_last) {
			m_gaps[m_count++ % Frames] = at - m_last;
		}
		m_last = at;
	}
	// A frame that was done at `done` was on the screen at `shown` (0: never).
	void Shown(double done, double shown) {
		m_lag = done > 0.0 && shown > done ? shown - done : 0.0;
	}
	// What presentDrawable:afterMinimumDuration: gets for the next frame, seconds; 0: shown when it is done.
	// adaptive: the screen shows a frame at any time, not at a refresh of its own.
	[[nodiscard]] double Duration(double refresh_hz, bool adaptive) const {
		const double refresh = refresh_hz >= 24.0 ? 1.0 / refresh_hz : 1.0 / 60.0;
		if (m_count < Frames || m_lag > std::max(1.5 * refresh, 0.012)) {
			return 0.0;
		}
		// (Without the longest and the shortest.)
		double sum = 0.0, least = m_gaps[0], most = m_gaps[0];
		for (const double gap: m_gaps) {
			sum += gap;
			least = std::min(least, gap);
			most  = std::max(most, gap);
		}
		const double mean = (sum - least - most) / static_cast<double>(Frames - 2);
		if (mean > 0.15) {
			return 0.0; // a loading screen
		}
		if (adaptive) {
			return mean * 0.98;
		}
		// Whole refreshes, as many as fit: one more would be a lower frame rate than the game's.
		const double steps = std::floor(mean / refresh + 0.05);
		return steps >= 1.0 ? MinimumDuration(steps * refresh, refresh_hz) : 0.0;
	}

private:
	double m_gaps[Frames] {};
	size_t m_count = 0;
	double m_last = 0.0, m_lag = 0.0;
};

// The times frames were on the screen, for the log.
class ShownStats {
public:
	// Seconds of the screen's clock; 0: the frame was never shown.
	void Add(double shown, double interval) {
		if (!(shown > 0.0)) {
			dropped++;
			return;
		}
		if (m_last > 0.0 && shown > m_last && shown - m_last < 1.0) {
			gaps.push_back(shown - m_last);
			if (interval > 0.0 && shown - m_last > interval * 1.25) {
				late++;
			}
		}
		m_last = shown;
	}
	[[nodiscard]] bool Due(size_t frames) const { return gaps.size() >= frames; }
	// "shown 300: p50 33.3 p95 33.4 max 50.0 ms, spread 1.2, late 3, not shown 0, step 0.4"; starts over.
	// step: how much longer or shorter each frame was than the one before it, on average.
	int Take(char* out, size_t size) {
		double step = 0.0;
		for (size_t i = 1; i < gaps.size(); i++) {
			step += std::fabs(gaps[i] - gaps[i - 1]);
		}
		step_ms = gaps.size() < 2 ? 0.0 : 1000.0 * step / static_cast<double>(gaps.size() - 1);
		std::sort(gaps.begin(), gaps.end());
		const auto at = [&](double q) {
			return gaps.empty() ? 0.0
			                    : 1000.0 * gaps[static_cast<size_t>(q * static_cast<double>(gaps.size() - 1))];
		};
		double mean = 0.0, sq = 0.0;
		for (const double g: gaps) {
			mean += g;
		}
		mean /= gaps.empty() ? 1.0 : static_cast<double>(gaps.size());
		for (const double g: gaps) {
			sq += (g - mean) * (g - mean);
		}
		spread_ms = gaps.empty() ? 0.0 : 1000.0 * std::sqrt(sq / static_cast<double>(gaps.size()));
		const int n = std::snprintf(out, size, "shown %zu: p50 %.1f p95 %.1f max %.1f ms, spread %.1f, late %u, not shown %u, step %.1f",
		                            gaps.size(), at(0.5), at(0.95), at(1.0), spread_ms, late, dropped, step_ms);
		gaps.clear();
		late = dropped = 0;
		return n;
	}

	std::vector<double> gaps;
	uint32_t            late = 0, dropped = 0;
	double              spread_ms = 0.0, step_ms = 0.0; // of the last Take

private:
	double m_last = 0.0;
};

} // namespace Libs::Graphics::Psm::Pacing

#endif // KYTY_GRAPHICS_PSM_PACING_H_
