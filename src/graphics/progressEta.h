#pragma once

// nps5: the time that is left of shader, pipeline and kernel builds, and the rules of the card and the box that show it,
// in one header for both renderers (the Vulkan one: presentation/systemOverlay.cpp over progressOverlay.h; the Metal
// one: psm/psm_cache_card.mm). Pure: no GPU, no window, no clock of its own; tests/ProgressEtaTests.cpp.
//
//   Weights    what a shader, a pipeline and a kernel cost, against each other: the bar and the time count weighted work.
//   Estimator  "about 2 min left": from the rate of the last ~10 s, nothing in the first few seconds, no jumps, seconds
//              only under a minute, "almost done" at the end, nothing while the work stands still.
//   BoxGate    when the small box in the corner shows: after some need that lasts, and for a while after it.
//   CardPlace  the card in the middle until the game's first picture; the box in the corner after it.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace Libs::Graphics::ProgressEta {

// Builds of the three kinds, as they are counted by the callers.
struct Work {
	uint64_t shaders_done = 0, shaders_total = 0;
	uint64_t pipelines_done = 0, pipelines_total = 0;
	uint64_t kernels_done = 0, kernels_total = 0;

	[[nodiscard]] bool Any() const { return shaders_total + pipelines_total + kernels_total != 0; }
};

// Relative cost of one build of each kind (a Metal library of one shader is the unit). Rough: set from the builds of the
// title lists; the time shown corrects itself from the rate that is measured, these only say how a pipeline weighs in the
// bar against a shader.
struct Weights {
	double shader = 1.0, pipeline = 2.0, kernel = 3.0;
};
inline constexpr Weights kWeights {};

[[nodiscard]] inline double WeightedDone(const Work& w, const Weights& k = kWeights) {
	return static_cast<double>(w.shaders_done) * k.shader + static_cast<double>(w.pipelines_done) * k.pipeline +
	       static_cast<double>(w.kernels_done) * k.kernel;
}
[[nodiscard]] inline double WeightedTotal(const Work& w, const Weights& k = kWeights) {
	return static_cast<double>(w.shaders_total) * k.shader + static_cast<double>(w.pipelines_total) * k.pipeline +
	       static_cast<double>(w.kernels_total) * k.kernel;
}
// The bar: 0..1 of the weighted work (1 when there is none).
[[nodiscard]] inline double Fraction(const Work& w, const Weights& k = kWeights) {
	const double total = WeightedTotal(w, k);
	return total > 0 ? std::clamp(WeightedDone(w, k) / total, 0.0, 1.0) : 1.0;
}

// What the time left is rounded to, in seconds, for the words below: 0 = "almost done".
//   90 s and more: whole minutes; 57 to 90 s: 1 minute; under that: steps of 5 s, 10 s at least; under 8 s: done.
[[nodiscard]] inline uint32_t Quantise(double seconds) {
	if (!(seconds >= 8.0)) {
		return 0;
	}
	if (seconds >= 90.0) {
		return static_cast<uint32_t>(std::lround(seconds / 60.0)) * 60u;
	}
	if (seconds >= 57.0) {
		return 60u;
	}
	return std::max(10u, static_cast<uint32_t>(std::lround(seconds / 5.0)) * 5u);
}
// "about 2 min left", "about 30 s left", "almost done".
inline size_t FormatLeft(char* out, size_t size, uint32_t quantised) {
	if (quantised == 0) {
		return static_cast<size_t>(std::snprintf(out, size, "almost done"));
	}
	if (quantised >= 60) {
		return static_cast<size_t>(std::snprintf(out, size, "about %u min left", quantised / 60));
	}
	return static_cast<size_t>(std::snprintf(out, size, "about %u s left", quantised));
}

class Estimator {
public:
	static constexpr uint64_t QuietMs      = 5000;  // nothing is shown in the first seconds of the work
	static constexpr uint64_t WindowMs     = 10000; // the rate of the last ten seconds
	static constexpr uint64_t MinSpanMs    = 3000;  // ... from at least this much of them
	static constexpr uint64_t StallMs      = 6000;  // no progress for this long: the time is not known
	static constexpr uint64_t SampleMs     = 250;
	static constexpr double   SmoothS      = 6.0;   // the shown time follows the measured one with this time constant
	static constexpr double   RiseAt       = 1.2;   // a longer time is shown only when it is this much longer than the shown

	struct Left {
		bool     known = false;
		uint32_t quantised = 0; // seconds, see Quantise; 0 = almost done
		double   seconds = 0;   // smoothed, unrounded
	};

	// now_ms: a clock that only goes on. done, total: weighted work (Weighted*). Called at any rate (the card's tick).
	Left Update(uint64_t now_ms, double done, double total) {
		if (!(total > 0) || done >= total) { // finished
			Reset();
			return {};
		}
		if (m_started && (done < m_last_done || now_ms < m_last_ms)) { // another round of work
			Reset();
		}
		if (!m_started) {
			m_started  = true;
			m_start_ms = m_progress_ms = m_sample_ms = now_ms;
			m_have_sample = false;
		}
		if (done > m_last_done) {
			m_progress_ms = now_ms;
		}
		m_last_done = done;
		const uint64_t dt_ms = now_ms > m_last_ms ? now_ms - m_last_ms : 0;
		m_last_ms           = now_ms;
		if (!m_have_sample || now_ms - m_sample_ms >= SampleMs) {
			Push(now_ms, done);
		}
		if (now_ms - m_start_ms < QuietMs) {
			return {};
		}
		if (now_ms - m_progress_ms >= StallMs) { // a pause: no time, and none that jumps when it goes on
			m_have        = false;
			m_count       = 0; // and what the window knew is not what comes after the pause
			m_first       = 0;
			m_have_sample = false;
			return {};
		}
		const Sample& old = m_samples[m_first];
		const Sample& cur = m_samples[(m_first + m_count - 1) % Size];
		if (cur.at_ms - old.at_ms < MinSpanMs || cur.done <= old.done) {
			return m_have ? Shown() : Left {};
		}
		const double rate = (cur.done - old.done) / (static_cast<double>(cur.at_ms - old.at_ms) / 1000.0);
		const double raw  = (total - done) / rate;
		if (!m_have) {
			m_have = true;
			m_secs = raw;
			m_text = Quantise(raw);
		} else {
			const double dt = static_cast<double>(dt_ms) / 1000.0;
			const double predicted = std::max(0.0, m_secs - dt); // the clock runs down
			m_secs = predicted + (raw - predicted) * (1.0 - std::exp(-dt / SmoothS));
			const uint32_t q = Quantise(m_secs);
			if (q < m_text || (q > m_text && m_secs > static_cast<double>(m_text) * RiseAt)) {
				m_text = q;
			}
		}
		return Shown();
	}

	void Reset() { *this = Estimator {}; }

private:
	static constexpr size_t Size = 48; // samples: ten seconds at 250 ms, and some
	struct Sample {
		uint64_t at_ms = 0;
		double   done  = 0;
	};
	void Push(uint64_t now_ms, double done) {
		m_sample_ms   = now_ms;
		m_have_sample = true;
		if (m_count == Size) {
			m_first = (m_first + 1) % Size;
			m_count--;
		}
		m_samples[(m_first + m_count) % Size] = {now_ms, done};
		m_count++;
		while (m_count > 2 && now_ms - m_samples[m_first].at_ms > WindowMs) {
			m_first = (m_first + 1) % Size;
			m_count--;
		}
	}
	[[nodiscard]] Left Shown() const { return {true, m_text, m_secs}; }

	Sample   m_samples[Size] {};
	size_t   m_first = 0, m_count = 0;
	bool     m_started = false, m_have_sample = false, m_have = false;
	uint64_t m_start_ms = 0, m_progress_ms = 0, m_sample_ms = 0, m_last_ms = 0;
	double   m_last_done = 0, m_secs = 0;
	uint32_t m_text = 0;
};

// The box in the corner: needed for kShowAfterMs without a break to show, then on for at least kHoldMs after the need goes
// (no flicker for the short builds of a moment).
class BoxGate {
public:
	static constexpr uint64_t kShowAfterMs = 300, kHoldMs = 1000;
	bool                      Tick(uint64_t now_ms, bool need) {
        if (need) {
            if (!m_need) {
                m_need       = true;
                m_need_since = now_ms;
            }
            if (!m_shown && now_ms - m_need_since >= kShowAfterMs) {
                m_shown = true;
            }
            if (m_shown) {
                m_hold_until = now_ms + kHoldMs;
            }
        } else {
            m_need = false;
            if (m_shown && now_ms >= m_hold_until) {
                m_shown = false;
            }
        }
        return m_shown;
	}

private:
	bool     m_need = false, m_shown = false;
	uint64_t m_need_since = 0, m_hold_until = 0;
};

// Where the progress shows: in the middle of the window as long as the prepare holds the game's first draw (preparing),
// whatever the game has shown meanwhile (a title shows empty frames before it draws: they are no picture of the game); the
// small box in the corner after it, while something is built behind the game or the game waits for a build. picture_seen:
// the game has drawn; it says nothing about the place since the rule above (kept for the callers).
enum class Place : uint8_t { None, Centre, Corner };
[[nodiscard]] inline Place PlaceOf(bool picture_seen, bool preparing, bool background, bool game_waits) {
	(void)picture_seen;
	if (preparing) {
		return Place::Centre;
	}
	return background || game_waits ? Place::Corner : Place::None;
}
// When the prepare holds the first draw for longer than its limit, the game goes on: the card says so for this long, in the
// middle, before the box in the corner takes the rest of the builds over. gave_up_ms: when that was (0: never).
inline constexpr uint64_t kGaveUpNoticeMs = 10000;
[[nodiscard]] inline bool GaveUpNotice(uint64_t gave_up_ms, uint64_t now_ms) {
	return gave_up_ms != 0 && now_ms >= gave_up_ms && now_ms - gave_up_ms < kGaveUpNoticeMs;
}
// The box also gives the time, when it is known and more than this.
inline constexpr uint32_t kBoxMinLeftS = 5;

} // namespace Libs::Graphics::ProgressEta
