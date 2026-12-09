#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_PACER_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_PACER_H_

// nps5 frame pacer, stage 1 (KYTY_PACER=off|0 | 1 | 30 | 60, live, default off).
//
// Present-when-ready shows every cost wobble on the glass (a 57 +- 6 ms frame is held 2, 3 or 4
// refreshes in a random mix). The pacer first chooses a target interval T the title sustains, then
// holds each finished frame to an even due time:
//  - T = the smallest candidate >= the p90 of the per-frame cost over the last 2 s (margin 2 %).
//    Candidates are k / R (k = 1, 2, 3 ...; R = the screen's maximum refresh, an adaptive screen is
//    treated as fixed at its maximum) down to the floor (default 12 fps, KYTY_PACER_MIN). While a
//    full-screen movie plays (movie hint) the candidates are m / film_fps (33.3 / 66.7 ms for 30).
//  - a longer T after 0.5 s in which >= 40 % of the flips missed their due time (or the p90 cost is
//    clearly above T); a shorter T after 3 s of headroom (p90 < 0.9 x the shorter candidate, no
//    miss), with a doubling back-off (max 8x) after a probe that failed within 30 s.
//  - cost above the largest candidate (floor): no pacing (present when ready), re-checked at once.
//  - KYTY_PACER=30|60 (or another 10..240 value) pins T; no adaptation.
//  - due times: NextDue() carries timer overshoot of <= 1 ms and re-anchors after a late frame
//  (never
//    a catch-up burst), exactly like the existing limiter path.
// Pure (no SDL / no objc / no clock): tests/PacerTests.cpp compiles it standalone.

#include "autoCap.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <utility>
#include <vector>

namespace Pacer {

enum class Kind { Off, Auto, Fixed };

struct Mode {
	Kind   kind      = Kind::Off;
	double fixed_fps = 0.0;
	bool   On() const { return kind != Kind::Off; }
};

// unset / "" / 0 / off / false / no / anything unparseable = off; 1 / on / auto = choose;
// 10..240 (30, 60 ...) = pinned fps. Live::Switch value: 0 off, 1 auto, else the fps.
inline int64_t ParseSwitchValue(const char* v) {
	if (v == nullptr || v[0] == '\0') return 0;
	if (!std::strcmp(v, "off") || !std::strcmp(v, "false") || !std::strcmp(v, "no")) return 0;
	if (!std::strcmp(v, "on") || !std::strcmp(v, "auto")) return 1;
	char*      end = nullptr;
	const auto d   = std::strtod(v, &end);
	if (end == v || *end != '\0') return 0;
	if (d == 1.0) return 1;
	return d >= 10.0 && d <= 240.0 ? static_cast<int64_t>(d + 0.5) : 0;
}
inline Mode ModeFromValue(int64_t v) {
	Mode m;
	if (v == 1) {
		m.kind = Kind::Auto;
	} else if (v >= 10) {
		m.kind      = Kind::Fixed;
		m.fixed_fps = static_cast<double>(v);
	}
	return m;
}
inline Mode ParseMode(const char* v) {
	return ModeFromValue(ParseSwitchValue(v));
}

constexpr double kDefaultFloorFps = 12.0;
constexpr double kFilmFps         = 30.0;
constexpr double kPickMargin      = 1.02;

// Screen rate used for the candidates: its (maximum) refresh; adaptive screens count as fixed at
// that rate; unknown = fallback.
inline double RefreshOf(const AutoCap::Screen& s, double fallback_hz = 60.0) {
	return s.refresh_hz > 0.0 ? s.refresh_hz : fallback_hz;
}

// Candidate intervals (s), ascending, none below floor_fps. film_fps > 0: 1 / film_fps joins the
// screen grid and replaces every screen step at or below it.
inline std::vector<double> Candidates(double refresh_hz, double floor_fps, double film_fps) {
	std::vector<double> c;
	if (refresh_hz <= 0.0 && film_fps <= 0.0) return c;
	// film grid only for the one step that matters (every film frame shown once, T = 1 / film);
	// slower than that, whole film frames (m / film) would skip 33.3 / 66.7 and make a 44 ms title
	// 15 fps on a screen that offers 50 ms, so the screen grid applies above it
	const double first = film_fps > 0.0 ? 1.0 / film_fps : 0.0;
	if (first > 0.0 && 1.0 / first >= floor_fps - 1e-9) c.push_back(first);
	if (refresh_hz <= 0.0) return c;
	for (int k = 1; k < 1000; k++) {
		const double T = k / refresh_hz;
		if (1.0 / T < floor_fps - 1e-9) break;
		if (T > first + 1e-6) c.push_back(T);
	}
	return c;
}

// Smallest candidate >= p90 * margin. 0 = none (cost above the floor interval: do not pace).
inline double PickInterval(double p90_cost_s, double refresh_hz, double floor_fps,
                           double film_fps) {
	for (double T: Candidates(refresh_hz, floor_fps, film_fps)) {
		if (T + 1e-9 >= p90_cost_s * kPickMargin) return T;
	}
	return 0.0;
}
// Next longer / shorter candidate than T (0 = none).
inline double NextLonger(double T, double refresh_hz, double floor_fps, double film_fps) {
	for (double c: Candidates(refresh_hz, floor_fps, film_fps))
		if (c > T * 1.0001) return c;
	return 0.0;
}
inline double NextShorter(double T, double refresh_hz, double floor_fps, double film_fps) {
	double best = 0.0;
	for (double c: Candidates(refresh_hz, floor_fps, film_fps))
		if (c < T * 0.9999) best = c;
	return best;
}

// ---- due-time scheduling ---------------------------------------------------------------------
constexpr double kOnCadenceTolS = 0.001; // timer overshoot carried forward without accumulating
constexpr double kMissAbsS      = 0.002; // lateness below this is scheduler noise, not a miss
constexpr double kMissRatioT    = 0.10;  // ... or below this share of T
constexpr double kHitchS        = 0.25;  // a longer stall is a hitch: re-anchored, not a miss

// The due time of the flip after the one presented at `now` (seconds). prev_due 0 = none yet.
inline double NextDue(double now, double prev_due, double T, double tol = kOnCadenceTolS) {
	const bool on_cadence = prev_due != 0.0 && now - prev_due <= tol;
	return (on_cadence ? prev_due : now) + T;
}

struct FlipClass {
	bool   held_early = false; // ready before its due time, held to it
	bool   missed     = false; // not ready at its due time and presented late (not a hitch)
	bool   hitch      = false;
	double late_s     = 0.0;
};
// prev_due = the due time this flip was held to (0 = first / unpaced); ready = when the frame
// finished (0 = unknown).
inline FlipClass Classify(double now, double prev_due, double ready, double T) {
	FlipClass r;
	if (prev_due == 0.0) return r;
	r.late_s     = now - prev_due;
	r.held_early = ready > 0.0 && ready <= prev_due;
	if (!r.held_early) {
		r.hitch  = r.late_s > std::max(kHitchS, 3.0 * T);
		r.missed = !r.hitch && r.late_s > std::max(kMissAbsS, kMissRatioT * T);
	}
	return r;
}

// ---- windowed samples ------------------------------------------------------------------------
class Window {
public:
	explicit Window(double keep_s = 10.0): m_keep(keep_s) {}
	void Clear() { m_q.clear(); }
	void Push(double t, double v) {
		m_q.push_back({t, v});
		while (!m_q.empty() && t - m_q.front().t > m_keep)
			m_q.pop_front();
	}
	// p-quantile (0..1) of the samples newer than win_s; count out.
	double Quantile(double t, double win_s, double q, size_t& count) const {
		std::vector<double> v;
		for (auto it = m_q.rbegin(); it != m_q.rend() && t - it->t <= win_s; ++it)
			v.push_back(it->v);
		count = v.size();
		if (v.empty()) return 0.0;
		const size_t k = static_cast<size_t>(q * static_cast<double>(v.size() - 1) + 0.5);
		std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(k), v.end());
		return v[k];
	}

	template <class F>
	void ForEach(double t, double win_s, F f) const {
		for (auto it = m_q.rbegin(); it != m_q.rend() && t - it->t <= win_s; ++it)
			f(it->v);
	}

private:
	struct S {
		double t, v;
	};
	double        m_keep;
	std::deque<S> m_q;
};

// ---- target controller -----------------------------------------------------------------------
class Controller {
public:
	static constexpr double kCostWindowS = 2.0;
	static constexpr double kHeadroomS   = 3.0;
	static constexpr double kMissWindowS = 1.0;
	static constexpr double kMissShare   = 0.5;
	static constexpr double kHeadroom    = 0.9;
	static constexpr double kCostOverT   = 1.10; // p90 cost this far above T = clearly too short
	static constexpr double kProbeFailS =
	    10.0; // a step down that is undone within this long is a failed probe
	static constexpr double kMaxGapS            = 0.25; // cost samples above this are stalls
	static constexpr double kSettleS            = 1.0;
	static constexpr size_t kMinSamples         = 20;
	static constexpr size_t kMinMissFrames      = 8;
	static constexpr size_t kMinHeadroomSamples = 30; // 3 s at the floor interval (83 ms) = 36
	static constexpr int    kMaxBackoff         = 4;
	static constexpr double kBackoffDecayS      = 20.0;
	static constexpr double kMovieHoldS =
	    1.5; // the movie hint must be false this long to count as off

	explicit Controller(Mode mode = Mode(), double floor_fps = kDefaultFloorFps)
	    : m_mode(mode), m_floor(floor_fps) {
		Reset(0.0);
	}

	void SetMode(Mode m, double t) {
		m_mode = m;
		Reset(t);
	}
	void SetRefresh(double hz, double t) {
		if (std::fabs(hz - m_r) > 0.01) {
			m_r = hz;
			Reset(t);
		}
	}
	// A full-screen movie plays (hint): candidates become whole film frames. Re-picks at once.
	// The hint is debounced (on at once, off after kMovieHoldS): a player that drops the flag
	// between clips must not re-pick the target each time.
	void   SetMovie(bool playing) { m_movie_raw = playing; }
	bool   Movie() const { return m_movie; }
	Mode   GetMode() const { return m_mode; }
	double T() const { return m_t; }
	bool   Changed() const { return m_changed; }
	int    Steps() const { return m_steps; }
	int    Backoff() const { return m_backoff; }

	void OnCost(double t, double cost_s) {
		if (cost_s > 0.0 && cost_s <= kMaxGapS) m_cost.Push(t, cost_s);
	}
	// One flip; missed / hitch from Classify().
	void OnFlip(double t, bool missed, bool hitch) {
		if (hitch) return; // a stall is neither a miss nor a frame
		m_flips.Push(t, missed ? 1.0 : 0.0);
	}

	// Returns T in seconds (0 = unpaced). Changed() tells whether it moved on this call.
	double Tick(double t) {
		m_changed = false;
		if (m_mode.kind == Kind::Off) {
			if (m_t != 0.0) Apply(0.0, t, false);
			return m_t;
		}
		if (m_mode.kind == Kind::Fixed) {
			const double want = 1.0 / m_mode.fixed_fps;
			if (std::fabs(m_t - want) > 1e-9) Apply(want, t, false);
			return m_t;
		}
		if (t < m_settle || t < m_next_eval) return m_t;
		m_next_eval = t + 0.1;
		if (m_movie_raw) m_movie_true = t;
		const bool movie_eff = m_movie_raw || t - m_movie_true < kMovieHoldS;
		if (movie_eff != m_movie) {
			m_movie  = movie_eff;
			m_repick = true;
		}
		if (t - m_last_change > kBackoffDecayS && m_backoff > 1) m_backoff = 1;
		const double film = m_movie ? kFilmFps : 0.0;
		size_t       n2 = 0, n3 = 0;
		const double p90 = m_cost.Quantile(t, kCostWindowS, 0.9, n2);
		if (m_repick) {
			m_repick = false;
			if (n2 >= kMinSamples) {
				const double pick = PickInterval(p90, m_r, m_floor, film);
				if (std::fabs(pick - m_t) > 1e-9) Apply(pick, t, false);
			} else if (m_t != 0.0 && film > 0.0) {
				// no fresh samples: snap the current T to the film grid (longer), never shorter
				const double pick = NextLonger(m_t - 1e-6, m_r, m_floor, film);
				if (pick > 0.0 && std::fabs(pick - m_t) > 1e-9) Apply(pick, t, false);
			}
			return m_t;
		}
		if (m_t == 0.0) {
			if (n2 >= kMinSamples &&
			    t - m_last_change >= kHeadroomS * (m_last_up_fail ? m_backoff : 1)) {
				const double pick = PickInterval(p90, m_r, m_floor, film);
				if (pick > 0.0) Apply(pick, t, false);
			}
			return m_t;
		}
		const auto   mc = Counts(t, kMissWindowS);
		const size_t nm = mc.first;
		const double miss =
		    nm == 0 ? 0.0 : static_cast<double>(mc.second) / static_cast<double>(nm);
		const bool too_short = (nm >= kMinMissFrames && miss >= kMissShare) ||
		                       (n2 >= kMinSamples && p90 > kCostOverT * m_t);
		if (too_short) {
			double nt = NextLonger(m_t, m_r, m_floor, film);
			if (n2 >= kMinSamples) {
				const double pick = PickInterval(p90, m_r, m_floor, film);
				if (pick == 0.0)
					nt = 0.0; // above the floor: stop pacing
				else if (pick > nt && nt != 0.0)
					nt = pick;
			}
			if (t - m_last_up < kProbeFailS && m_backoff < kMaxBackoff) m_backoff *= 2;
			m_last_up_fail = nt == 0.0;
			Apply(nt, t, false);
			return m_t;
		}
		if (t - m_last_change >= kHeadroomS * m_backoff) {
			const double p90h = m_cost.Quantile(t, kHeadroomS, 0.9, n3);
			const double sh   = NextShorter(m_t, m_r, m_floor, film);
			if (sh > 0.0 && n3 >= kMinHeadroomSamples && MissCountWindow(t, kHeadroomS) == 0 &&
			    p90h < kHeadroom * sh) {
				Apply(sh, t, true);
			}
		}
		return m_t;
	}

private:
	size_t MissCountWindow(double t, double win) const { return Counts(t, win).second; }
	// (frames, misses) newer than win_s
	std::pair<size_t, size_t> Counts(double t, double win) const {
		size_t total = 0, miss = 0;
		m_flips.ForEach(t, win, [&](double v) {
			total++;
			if (v > 0.0) miss++;
		});
		return {total, miss};
	}

	void Reset(double t) {
		m_t            = 0.0;
		m_backoff      = 1;
		m_last_up      = -1e9;
		m_last_change  = t;
		m_settle       = t + kSettleS;
		m_next_eval    = 0.0;
		m_changed      = false;
		m_repick       = false;
		m_movie        = false;
		m_movie_raw    = false;
		m_movie_true   = -1e9;
		m_last_up_fail = false;
		m_cost.Clear();
		m_flips.Clear();
	}
	void Apply(double T, double t, bool up) {
		const bool changed = std::fabs(T - m_t) > 1e-9;
		m_t                = T;
		m_changed          = changed;
		if (changed) m_steps++;
		m_last_change = t;
		if (up) m_last_up = t;
		m_cost.Clear();
		m_flips.Clear();
		m_settle = t + 0.5;
	}

	Mode   m_mode;
	double m_floor;
	double m_r       = 60.0;
	double m_t       = 0.0;
	double m_last_up = -1e9, m_last_change = 0.0, m_settle = 0.0, m_next_eval = 0.0;
	int    m_backoff      = 1;
	int    m_steps        = 0;
	bool   m_changed      = false;
	bool   m_movie        = false;
	bool   m_movie_raw    = false;
	double m_movie_true   = -1e9;
	bool   m_repick       = false;
	bool   m_last_up_fail = false;
	Window m_cost {10.0}, m_flips {10.0};
};

// ---- 10 s summary ----------------------------------------------------------------------------
struct Summary {
	size_t n         = 0;
	double target_ms = 0, p50 = 0, p90 = 0, p99 = 0, sd = 0; // intervals, ms
	size_t held_early = 0, missed = 0, gaps = 0;
};

class Stats {
public:
	void OnFlip(double now_s, const FlipClass& c) {
		if (m_last >= 0.0) {
			const double dt = now_s - m_last;
			if (dt > 0.0 && dt <= 0.5)
				m_iv.push_back(dt * 1000.0);
			else if (dt > 0.5)
				m_gaps++;
		}
		m_last = now_s;
		if (c.held_early) m_held++;
		if (c.missed) m_missed++;
	}
	bool Due(double now_s, double period_s = 10.0) {
		if (m_next == 0.0) m_next = now_s + period_s;
		return now_s >= m_next;
	}
	// Computes the window and starts the next one.
	Summary Take(double now_s, double target_s, double period_s = 10.0) {
		Summary s;
		s.target_ms  = target_s * 1000.0;
		s.n          = m_iv.size();
		s.held_early = m_held;
		s.missed     = m_missed;
		s.gaps       = m_gaps;
		if (!m_iv.empty()) {
			std::vector<double> v = m_iv;
			std::sort(v.begin(), v.end());
			const auto q = [&](double p) {
				return v[static_cast<size_t>(p * static_cast<double>(v.size() - 1) + 0.5)];
			};
			s.p50       = q(0.5);
			s.p90       = q(0.9);
			s.p99       = q(0.99);
			double mean = 0, sq = 0;
			for (double x: v)
				mean += x;
			mean /= static_cast<double>(v.size());
			for (double x: v)
				sq += (x - mean) * (x - mean);
			s.sd = std::sqrt(sq / static_cast<double>(v.size()));
		}
		m_iv.clear();
		m_held = m_missed = m_gaps = 0;
		m_next                     = now_s + period_s;
		return s;
	}
	static std::string Format(const Summary& s, const char* mode, bool movie, int steps) {
		char b[320];
		std::snprintf(b, sizeof b,
		              "Pacer 10s: mode=%s target=%.2fms n=%zu iv_p50=%.2f iv_p90=%.2f iv_p99=%.2f "
		              "iv_sd=%.2f held_early=%zu missed=%zu gaps=%zu movie=%d steps=%d",
		              mode, s.target_ms, s.n, s.p50, s.p90, s.p99, s.sd, s.held_early, s.missed,
		              s.gaps, movie ? 1 : 0, steps);
		return b;
	}

private:
	std::vector<double> m_iv;
	size_t              m_held = 0, m_missed = 0, m_gaps = 0;
	double              m_last = -1.0, m_next = 0.0;
};

} // namespace Pacer

#endif
