#ifndef KEEL_HOST_PACE_H_
#define KEEL_HOST_PACE_H_

// Keel present pacing: one plan from the words, the screen and the frame costs (design: work/research/keel-host-2026-12-11.md,
// section 1). Composes graphics/presentation/pacer.h, autoCap.h and graphics/psm/psm_pacing.h unchanged; fixes the one missing
// link: the interval KYTY_PACER=1 chose reaches the screen side as well as the guest throttle.
// Pure: no clock, no SDL, no objc. tests/keel/KeelPaceTests.cpp.

#include "keel/host.h"
#include "graphics/presentation/pacer.h"
#include "graphics/psm/psm_pacing.h"

#include <cstdint>
#include <cstdio>

namespace Keel::Host {

namespace PsmPacing = Libs::Graphics::Psm::Pacing;

enum class PaceSource : uint8_t { None, LimitMilli, PacerFixed, Limit, PacerAuto, Rhythm };

inline const char* PaceSourceName(PaceSource s) {
	switch (s) {
		case PaceSource::LimitMilli: return "limit_milli";
		case PaceSource::PacerFixed: return "pacer_fixed";
		case PaceSource::Limit: return "limit";
		case PaceSource::PacerAuto: return "pacer_auto";
		case PaceSource::Rhythm: return "rhythm";
		default: return "none";
	}
}

struct PaceInputs {
	PsmPacing::Words words;             // the numeric words (pacer: 0 off, 1 auto, else fps)
	double           refresh_hz = 60.0; // screen
	bool             adaptive   = false;
	bool             rhythm_on  = false; // NPS5_PSM_PACING=2
	// The interval of the front end's auto pacer (KYTY_PACER=1), when it runs one (0: none / not known here). With it, rule 2 uses
	// this instead of an own Controller (one estimator for the process).
	double           auto_interval_s = 0.0;
};

struct PacePlan {
	double     throttle_s     = 0.0; // guest throttle (front end flip thread); 0 = none
	double     min_duration_s = 0.0; // presentDrawable:afterMinimumDuration:; 0 = show when done
	int        drawables      = 2;
	PaceSource source         = PaceSource::None;
	bool       operator==(const PacePlan&) const = default;
};

class PresentPlan {
public:
	// Cost sample: a frame was ready at `ready_s` after `cost_s` of work (stalls above kMaxGapS are dropped inside).
	void OnCost(double ready_s, double cost_s) {
		m_ctl.OnCost(ready_s, cost_s);
	}
	// A frame's GPU work completed (for Rhythm), and a frame was shown (for Rhythm's lag).
	void OnDone(double at_s) { m_rhythm.Done(at_s); }
	void OnShown(double done_s, double shown_s) { m_rhythm.Shown(done_s, shown_s); }
	void SetMovie(bool playing) { m_ctl.SetMovie(playing); }
	// One flip as classified by Pacer::Classify (feeds the controller's miss counter).
	void OnFlip(double now_s, const Pacer::FlipClass& c) { m_ctl.OnFlip(now_s, c.missed, c.hitch); }

	// Advances the controllers and returns the plan. A change of source or interval is reported by Changed().
	PacePlan Tick(double now_s, const PaceInputs& in) {
		m_changed = false;
		const Pacer::Mode mode = Pacer::ModeFromValue(in.words.pacer);
		if (mode.kind != m_mode.kind || mode.fixed_fps != m_mode.fixed_fps) {
			m_mode = mode;
			m_ctl.SetMode(mode, now_s);
		}
		m_ctl.SetRefresh(in.refresh_hz, now_s);
		const double auto_T = in.auto_interval_s > 0.0 ? in.auto_interval_s : m_ctl.Tick(now_s);

		PacePlan plan;
		// Rule 1: the numeric words, in videoOut's order.
		const double numeric = PsmPacing::IntervalOf(in.words);
		if (numeric > 0.0) {
			plan.throttle_s = numeric;
			plan.source     = in.words.limit_milli != 0 ? PaceSource::LimitMilli
			                  : in.words.pacer >= 10    ? PaceSource::PacerFixed
			                                            : PaceSource::Limit;
		} else if (mode.kind == Pacer::Kind::Auto && auto_T > 0.0) {
			// Rule 2: the auto pacer's T. The same number goes to the screen.
			plan.throttle_s = auto_T;
			plan.source     = PaceSource::PacerAuto;
		}
		if (plan.throttle_s > 0.0) {
			plan.min_duration_s = PsmPacing::MinimumDuration(plan.throttle_s, in.refresh_hz);
		} else if (in.rhythm_on) {
			// Rule 3: the frames' own rhythm (screen side only; the guest is not throttled).
			plan.min_duration_s = m_rhythm.Duration(in.refresh_hz, in.adaptive);
			if (plan.min_duration_s > 0.0) plan.source = PaceSource::Rhythm;
		}
		plan.drawables = plan.min_duration_s > 0.0 ? 3 : 2;
		if (plan != m_last) {
			m_changed = true;
			m_last    = plan;
		}
		return plan;
	}

	// Tick() then make the result the process-wide plan (Keel::Host::CurrentPlan()).
	PacePlan TickAndPublish(double now_s, const PaceInputs& in) {
		const PacePlan p = Tick(now_s, in);
		PublishPlan({p.throttle_s, p.min_duration_s, p.drawables});
		return p;
	}
	bool           Changed() const { return m_changed; }
	const PacePlan& Last() const { return m_last; }
	const Pacer::Controller& Controller() const { return m_ctl; }

	// "[keel-pace] source=pacer_auto interval=33.33ms min=29.33ms drawables=3"
	static int Format(char* out, size_t size, const PacePlan& p) {
		return std::snprintf(out, size, "[keel-pace] source=%s interval=%.2fms min=%.2fms drawables=%d",
		                     PaceSourceName(p.source), p.throttle_s * 1000.0, p.min_duration_s * 1000.0, p.drawables);
	}

private:
	Pacer::Controller  m_ctl;
	Pacer::Mode        m_mode;
	PsmPacing::Rhythm  m_rhythm;
	PacePlan           m_last;
	bool               m_changed = false;
};

} // namespace Keel::Host

#endif
