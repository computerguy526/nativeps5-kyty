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

// The bar, the percent and the count line are ONE unit: the builds themselves (done / total of every kind); the weights only
// serve the time left (the estimator). 1 when there is no work.
[[nodiscard]] inline double CountFraction(const Work& w) {
	const uint64_t total = w.shaders_total + w.pipelines_total + w.kernels_total;
	const uint64_t done  = w.shaders_done + w.pipelines_done + w.kernels_done;
	return total > 0 ? std::clamp(static_cast<double>(done) / static_cast<double>(total), 0.0, 1.0) : 1.0;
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

// ---- one dialog for everything that is built ------------------------------------------------------------------------------
// One source (the sum of every kind and every phase: journal, list, kernels, what the game asks for), one bar that never goes
// back while the work goes on (more work found only slows it), and a dialog that stays when a phase ends and the next starts.
class Bar {
public:
	// fraction 0..1 of the whole; finished or no work: the next work starts a new bar.
	// done: builds finished so far (all kinds); fewer than before means other work has begun (a new session): a new bar.
	double Update(double fraction, bool work, uint64_t done = 0) {
		if (!work || done < m_done) {
			m_shown = 0;
		}
		m_done = done;
		if (!work) {
			return 0;
		}
		m_shown = std::max(m_shown, std::clamp(fraction, 0.0, 1.0));
		return m_shown;
	}

private:
	double   m_shown = 0;
	uint64_t m_done  = 0;
};

// What is on the screen: the card stays kCardGraceMs after the work it shows looked over (a phase that ends and one that starts
// a moment later is the same dialog), then goes; the box has its own gate. Tick every 100 ms with the place that is wanted.
class Presence {
public:
	static constexpr uint64_t kCardGraceMs = 1500;
	Place Tick(uint64_t now_ms, Place wanted) {
		if (wanted == Place::Centre) {
			m_centre_until = now_ms + kCardGraceMs;
			m_now          = Place::Centre;
		} else if (m_now == Place::Centre && wanted == Place::None && now_ms < m_centre_until) {
			// still the card
		} else {
			m_now = wanted;
		}
		return m_now;
	}

private:
	Place    m_now = Place::None;
	uint64_t m_centre_until = 0;
};

// The last few builds of a list may never finish (an entry nothing can build, a build that waits for the game): a card or a box
// that stays for them says "100 %" for minutes. What is left is a tail, and no work to show, when it is at most this many
// builds or this share of the whole (the game that really waits for one is the box, by `waits`).
inline constexpr uint64_t kTailMin = 3, kTailPerMille = 10; // 3 builds, 1 %
[[nodiscard]] inline bool IsTail(uint64_t done, uint64_t total) {
	if (done >= total) {
		return true;
	}
	const uint64_t left = total - done;
	return left <= std::max<uint64_t>(kTailMin, total * kTailPerMille / 1000);
}

// A tail is only a tail when it STANDS: a few builds that go on (the live builds of a level in play: 2 of 5,526) are work to
// show, in the box; the same few that have not moved for kTailStallMs are the ones that never finish. done >= total: none.
class TailWatch {
public:
	static constexpr uint64_t kTailStallMs = 6000; // (the estimator's StallMs: the same "it stands")
	bool Tick(uint64_t now_ms, uint64_t done, uint64_t total) {
		if (done >= total) {
			m_have = false;
			return true;
		}
		if (!m_have || done != m_done || total != m_total) {
			m_have  = true;
			m_done  = done;
			m_total = total;
			m_since = now_ms;
		}
		return IsTail(done, total) && now_ms - m_since >= kTailStallMs;
	}

private:
	bool     m_have = false;
	uint64_t m_done = 0, m_total = 0, m_since = 0;
};

// One dialog from the first build to the last: while the game is held (preparing) the card is in the middle; when the first
// draw is let go and the list is not built yet, the SAME card stays in the middle (bar, count and time going on) until it is
// built, so that the card never turns into a box in the middle of the list. Only when what is left is long (more than
// kStayMaxLeftS by the estimate, or kStayMaxMs after the release) is it handed to the box in the corner, once, and then it stays
// the box. A game that waits for a build is the box. Pure; call every tick.
class CardHold {
public:
	static constexpr uint64_t kStayMaxMs    = 90000;
	static constexpr double   kStayMaxLeftS = 45.0;
	// preparing: the first draw is held; background: queued builds are not done; waits: the game waits for a build.
	// left_known / left_s: the estimate of what is left (from the estimator), unknown counts as short.
	Place Tick(uint64_t now_ms, bool preparing, bool background, bool waits, bool left_known, double left_s) {
		if (preparing) {
			m_released = 0;
			m_handed   = false;
			m_card     = true;
			return Place::Centre;
		}
		if (!background && !waits) { // everything is built
			m_released = 0;
			m_handed   = false;
			m_card     = false;
			return Place::None;
		}
		if (m_released == 0) {
			m_released = now_ms;
		}
		if (m_card && !m_handed && background && !waits && now_ms - m_released < kStayMaxMs && !(left_known && left_s > kStayMaxLeftS)) {
			return Place::Centre;
		}
		m_handed = true;
		return Place::Corner;
	}

private:
	uint64_t m_released = 0;
	bool     m_handed   = false;
	bool     m_card     = false; // the card has been up in this stretch of work (builds that come up in play are the box)
};

// The card's time line is never blank once it has been up for a few seconds: "estimating..." until the rate is known.
inline constexpr uint64_t kEstimatingAfterMs = 3000;
[[nodiscard]] inline bool ShowEstimating(bool time_known, uint64_t card_shown_ms) {
	return !time_known && card_shown_ms >= kEstimatingAfterMs;
}
inline constexpr const char* kEstimatingText = "estimating...";

// The box also gives the time, when it is known and more than this.
inline constexpr uint32_t kBoxMinLeftS = 5;

// ---- the look: the geometry of v1.5's card and corner box (presentation/systemOverlay.cpp), so that the Metal renderer's
// layers sit where the Vulkan renderer's drawing does. y grows downward, in the window's own units; f = max(0.5, height / 720).
// Colours (r, g, b, a of 255): panel 15 18 23 247; bar track 56 61 74; bar and spinner arc 255 199 51; box 15 18 23 235 with a
// white edge of alpha 28; text white, the second box line 176 180 192.
[[nodiscard]] inline float Scale(float height) {
	return std::max(0.5f, height / 720.0f);
}
struct Rect {
	float x = 0, y = 0, w = 0, h = 0;
};
struct CardGeometry {
	float title_size = 0, small_size = 0, spinner_radius = 0, spinner_thickness = 0;
	float spinner_cx = 0, spinner_cy = 0;
	float title_y = 0; // top of the title line
	Rect  bar;
	float counts_y = 0; // top of the "N / M" and percent line (the time line is one line below)
	float left_y = 0;   // the time line
	float lines_gap = 0;
};
[[nodiscard]] inline CardGeometry CardOf(float width, float height) {
	const float f = Scale(height);
	CardGeometry g;
	g.title_size = 28.0f * f;
	g.small_size = 14.0f * f;
	const float gap = 18.0f * f, bar_h = std::max(6.0f, 12.0f * f), bar_w = std::min(400.0f * f, width * 0.75f);
	g.spinner_radius = 16.0f * f;
	g.spinner_thickness = std::max(2.0f, 3.0f * f);
	g.lines_gap = gap * 0.5f;
	const float block = g.spinner_radius * 2.0f + gap + g.title_size + gap + bar_h + gap + g.small_size + gap * 0.5f + g.small_size;
	float       y     = std::max(0.0f, (height - block) * 0.5f);
	g.spinner_cx = width * 0.5f;
	g.spinner_cy = y + g.spinner_radius;
	y += g.spinner_radius * 2.0f + gap;
	g.title_y = y;
	y += g.title_size + gap;
	g.bar = {(width - bar_w) * 0.5f, y, bar_w, bar_h};
	y += bar_h + gap;
	g.counts_y = y;
	g.left_y   = y + g.small_size + gap * 0.5f;
	return g;
}
struct BoxGeometry {
	Rect  box;
	float size = 0, extra_size = 0, radius = 0, spinner_radius = 0, spinner_thickness = 0;
	float spinner_cx = 0, spinner_cy = 0, text_x = 0, text_y = 0, extra_y = 0, extra_step = 0;
};
// text_w: width of the first line, extra_w: of the widest further line; extras: how many further lines (0..2).
[[nodiscard]] inline BoxGeometry BoxOf(float width, float height, float text_w, float extra_w, int extras) {
	(void)width;
	const float f = Scale(height);
	BoxGeometry g;
	g.size = 14.0f * f;
	g.extra_size = g.size * 0.85f;
	const float pad = 10.0f * f, r = 8.0f * f, margin = 16.0f * f;
	g.extra_step = g.extra_size + 2.0f * f;
	const float h = pad * 2.0f + (extras > 0 ? g.size + g.extra_step * static_cast<float>(extras) : std::max(g.size, r * 2.0f));
	const float w = pad * 3.0f + r * 2.0f + std::max(text_w, extra_w);
	g.box = {margin, height - margin - h, w, h};
	g.radius = std::min(h * 0.5f, 14.0f * f);
	g.spinner_radius = r;
	g.spinner_thickness = std::max(2.0f, 2.0f * f);
	g.spinner_cx = g.box.x + pad + r;
	g.spinner_cy = g.box.y + h * 0.5f;
	g.text_x = g.box.x + pad * 2.0f + r * 2.0f;
	g.text_y = extras > 0 ? g.box.y + pad : g.box.y + (h - g.size) * 0.5f;
	g.extra_y = g.box.y + pad + g.size + 2.0f * f;
	return g;
}
// What the box says: v1's "COMPILING n" (n: builds in flight or still to do), "DRAW WAITING" when the game waits, and under it
// the time left when it is known and more than kBoxMinLeftS.


} // namespace Libs::Graphics::ProgressEta
