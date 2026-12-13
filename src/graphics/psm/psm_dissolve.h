#ifndef KYTY_GRAPHICS_PSM_DISSOLVE_H_
#define KYTY_GRAPHICS_PSM_DISSOLVE_H_

// CPU policy for the opt-in debris draw. All times are this pass's fragment stage, in ms.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace Libs::Graphics::Psm::Dissolve {

[[nodiscard]] inline double Threshold(const char* enable, const char* ms) {
	if (enable == nullptr || std::strcmp(enable, "1") != 0) return 0;
	if (ms == nullptr || *ms == '\0') return 12;
	char* end = nullptr;
	const auto n = std::strtod(ms, &end);
	return *end == '\0' && std::isfinite(n) && n > 0 ? n : 0;
}

inline constexpr uint32_t MinInstances = 8192;
inline constexpr uint32_t DefaultTailBudget = 3000;

// Zero selects the legacy cutoff. Keep at least one instance per bin and
// bound the knee (budget * stride) for the shared 32-bit Metal arithmetic.
[[nodiscard]] inline uint32_t TailBudget(const char* enabled, const char* word) {
	if (!enabled || std::strcmp(enabled, "1")) return 0;
	uint32_t value = 0;
	for (; word && *word; ++word) {
		if (*word < '0' || *word > '9') return DefaultTailBudget;
		value = value * 10 + (*word - '0');
		if (value > MinInstances) return DefaultTailBudget;
	}
	return value >= 16 ? value : DefaultTailBudget;
}

[[nodiscard]] constexpr uint32_t Minimum(uint32_t budget) {
	return budget ? budget + 1 : MinInstances;
}

// An explicit low-res selection takes precedence over cap/stride/skip. Never stack low-res with them.
struct Options {
	double   ms      = 0;
	uint32_t divisor = 0;     // low-res divisor: 0 (off), 2, or 4
	uint32_t stride  = 1;     // instance stride: 1 (off) or 2..8
	uint32_t skip    = 1;     // frame skip period: 1 (off) or 2..3 (draw 1 of every skip frames)
	uint32_t passes  = 2;     // consecutive over-threshold passes to arm: 1 or 2
	bool     always  = false; // apply reduction to every qualifying pass regardless of GPU time
	uint32_t tail_budget = 0;
};
[[nodiscard]] inline Options Select(const char* cap, const char* lowres, const char* ms,
                                    const char* stride = nullptr, const char* skip = nullptr,
                                    const char* passes = nullptr, const char* always = nullptr,
                                    const char* tail = nullptr, const char* budget = nullptr) {
	const auto factor = [](const char* s, char max) -> uint32_t {
		return s && *s >= '2' && *s <= max && !s[1] ? static_cast<uint32_t>(*s - '0') : 1u;
	};
	const uint32_t divisor = lowres && !std::strcmp(lowres, "2") ? 2u :
	                         lowres && !std::strcmp(lowres, "4") ? 4u : 0u;
	const uint32_t n       = divisor ? 1u : factor(stride, '8');
	const uint32_t period  = divisor ? 1u : factor(skip, '3');
	const uint32_t need    = passes && !std::strcmp(passes, "1") ? 1u : 2u;
	const bool     force   = always && !std::strcmp(always, "1");
	const bool     enabled = divisor > 0 || n > 1 || period > 1;
	return {Threshold(enabled ? "1" : cap, ms), divisor, n, period, need, force, n > 1 ? TailBudget(tail, budget) : 0u};
}
[[nodiscard]] inline const Options& Config() {
	static const auto options = Select(std::getenv("NPS5_PSM_DISSOLVE"), std::getenv("NPS5_PSM_DISSOLVE_LOWRES"),
	                                   std::getenv("NPS5_PSM_DISSOLVE_MS"), std::getenv("NPS5_PSM_DISSOLVE_STRIDE"),
	                                   std::getenv("NPS5_PSM_DISSOLVE_SKIP"), std::getenv("NPS5_PSM_DISSOLVE_PASSES"),
	                                   std::getenv("NPS5_PSM_DISSOLVE_ALWAYS"), std::getenv("NPS5_PSM_DISSOLVE_TAIL"),
	                                   std::getenv("NPS5_PSM_DISSOLVE_TAIL_BUDGET"));
	return options;
}

[[nodiscard]] constexpr size_t Reduced(size_t n, uint32_t divisor) {
	return divisor ? n / divisor + (n % divisor != 0) : n;
}
struct Span {
	size_t origin, length;
};
[[nodiscard]] constexpr Span ReduceSpan(size_t origin, size_t length, uint32_t divisor) {
	// Round out, but keep empty scissors empty.
	if (!divisor) return {origin, length};
	return {origin / divisor, length ? Reduced(origin + length, divisor) - origin / divisor : 0};
}

// Guest program hashes and register values from draw f1453, not Metal pipeline keys.
inline constexpr uint64_t Vertex = 0x4e555b0ebf3b53f8ull, Pixel = 0xee4a30dd74f51f5full;

struct Draw {
	uint64_t vs, ps;
	uint32_t width, height, format, samples, mask;
	uint32_t primitive, count, instances;
	bool     blend;
	uint32_t src, op, dst;
	bool     test, write, stencil;
	uint32_t func;
	bool     side_effects;
};

[[nodiscard]] inline bool MatchesState(const Draw& d) {
	return d.vs == Vertex && d.ps == Pixel && d.width == 1280 && d.height == 720 &&
	       d.format == 115 && d.samples == 1 && d.mask == 7 && d.primitive == 1 &&
	       d.blend && d.src == 4 && d.op == 0 && d.dst == 1 &&
	       d.test && d.write && !d.stencil && d.func == 3 && !d.side_effects;
}

[[nodiscard]] inline bool Matches(const Draw& d, uint32_t budget = 0) {
	return MatchesState(d) && d.count == 1 && d.instances >= Minimum(budget);
}

// Two simultaneous CPU (ns) / GPU (ticks) readings bracket the GPU stage interval.
// Only the interval inside the pass counts, even when the command buffer ran much longer.
struct Clocks {
	uint64_t cpu, gpu;
};

[[nodiscard]] inline double FragmentMs(Clocks before, Clocks after, uint64_t start, uint64_t end) {
	if (before.cpu == 0 || before.gpu == 0 || after.cpu <= before.cpu || after.gpu <= before.gpu ||
	    start < before.gpu || end <= start || end > after.gpu || end == UINT64_MAX) return 0;
	return static_cast<double>(end - start) / static_cast<double>(after.gpu - before.gpu) *
	       static_cast<double>(after.cpu - before.cpu) / 1e6;
}

struct Sample {
	uint64_t frame, serial;
	bool     capped;
	uint32_t divisor = 0;
	uint32_t stride  = 1;
};

// Compile these helpers directly on CPU and insert the same definitions in MSL.
// Freeze centered runs at the knee. As the input shrinks, slide only runs
// that must move to fit the remaining output, packing them against the end.
#define PSM_DISSOLVE_MATH \
	inline uint StrideKept(uint n, uint stride, uint budget) { \
		const uint regular = n / stride + uint(n % stride != 0); \
		return regular >= budget ? regular : (n < budget ? n : budget); \
	} \
	inline uint RunStart(uint n, uint stride, uint budget, uint bins, uint slot, \
	                     uint first, uint end, uint emitted, uint count) { \
		const uint knee = budget * stride; \
		if (n >= knee) return first + (end - first - count) / 2u; \
		if (n <= budget) return emitted; \
		const uint left = knee * slot / bins; \
		const uint right = knee * (slot + 1u) / bins; \
		const uint anchor = left + (right - left - count) / 2u; \
		const uint latest = n - budget + emitted; \
		return anchor < latest ? anchor : latest; \
	}

using uint = uint32_t;
PSM_DISSOLVE_MATH
#define PSM_DISSOLVE_TEXT_IMPL(...) #__VA_ARGS__
#define PSM_DISSOLVE_TEXT(...) PSM_DISSOLVE_TEXT_IMPL(__VA_ARGS__)
inline constexpr char MetalMath[] = PSM_DISSOLVE_TEXT(PSM_DISSOLVE_MATH);
#undef PSM_DISSOLVE_TEXT
#undef PSM_DISSOLVE_TEXT_IMPL
#undef PSM_DISSOLVE_MATH

struct Decision {
	bool     cap = false, engaged = false;
	double   ms = 0; // the full-resolution sample that armed the lever
	uint32_t divisor = 0; // low-res divisor (0, 2, or 4)
	uint32_t stride  = 1; // instance stride (1 = none, 2..8 = spread across bins)
	bool     skip    = false;
	uint32_t tail_budget = 0;

	[[nodiscard]] uint32_t Instances(uint32_t count) const {
		if (skip) return 0;
		if (stride > 1) return StrideKept(count, stride, tail_budget);
		return cap ? count / 2 : count;
	}

	// Partition both the input and the kept count. Center one contiguous run
	// in each bin, preserving order and bounding encoder work independently of total.
	template <class Issue>
	void IssueRanges(uint32_t total, Issue&& issue) const {
		const uint32_t kept = Instances(total);
		const bool     spread = stride > 1;
		const uint32_t bins = spread ? std::min(16u, kept) : 1;
		uint32_t       first = 0, emitted = 0;
		for (uint32_t i = 1; i <= bins && kept; ++i) {
			const auto end   = static_cast<uint32_t>(static_cast<uint64_t>(total) * i / bins);
			const auto next  = static_cast<uint32_t>(static_cast<uint64_t>(kept) * i / bins);
			const auto count = next - emitted;
			const auto start = spread ? RunStart(total, stride, tail_budget, bins, i - 1, first, end, emitted, count) : first;
			issue(start, count);
			first   = end;
			emitted = next;
		}
	}
};

// One allowlisted draw per present. Serialize Plan (encoder) and Complete (Metal callback).
// Intentional skips advance the present sequence without submitting a timing sample.
class Governor {
public:
	explicit Governor(double ms = 0, uint32_t passes = 2, bool always = false)
	    : m_ms(ms), m_passes(passes == 1 ? 1u : 2u), m_always(always) {}
	explicit Governor(const Options& opt)
	    : m_ms(opt.ms), m_stride(opt.stride), m_skip(opt.skip), m_tail_budget(opt.tail_budget),
	      m_passes(opt.passes == 1 ? 1u : 2u), m_always(opt.always) {}

	[[nodiscard]] Decision Plan(uint64_t frame, uint64_t serial, uint32_t draws, uint32_t divisor = 0) {
		const bool valid = draws == 1 && m_ms > 0;
		if (!valid || !m_seen || frame != m_frame + 1 ||
		    (!m_always && m_last != 0 && frame - m_sample > 4)) {
			// Invalidate outstanding callbacks too. A new burst must earn its own samples.
			m_floor = serial;
			Reset();
		}
		m_seen  = valid;
		m_frame = frame;
		const bool active  = valid && (m_always || m_hot);
		const bool engaged = active && !m_applied;
		if (engaged) m_phase = frame;
		m_applied = active;
		if (!active) return {};
		if (divisor) return {false, engaged, m_trigger, divisor, 1, false};
		const bool cap  = m_stride == 1 && m_skip == 1;
		const bool skip = m_skip > 1 && (frame - m_phase) % m_skip != 0;
		return {cap, engaged, m_trigger, 0, m_stride, skip, m_tail_budget};
	}

	void Complete(Sample s, double ms) {
		if (m_always || !m_seen || s.serial < m_floor || s.serial <= m_completed || s.frame > m_frame) return;
		m_completed = s.serial;
		if (!std::isfinite(ms) || ms <= 0 || m_frame - s.frame >= 4) {
			Reset();
			return;
		}
		const uint64_t step = m_hot ? m_skip : 1;
		if (m_last != 0 && (s.frame <= m_sample || s.frame - m_sample > step)) Reset();
		m_sample = s.frame;
		m_last   = ms;
		// Reduced work may sustain an active lever but can never arm one.
		// Scale the 80% release floor by the fraction of work retained.
		const double work = s.capped ? 0.5 : s.divisor ? 1.0 / (s.divisor * s.divisor) :
		                    s.stride > 1 ? 1.0 / s.stride : 1.0;
		if (m_hot) {
			if (ms < m_ms * 0.8 * work) Reset();
		} else {
			const bool over = !s.capped && !s.divisor && s.stride <= 1 && ms > m_ms;
			m_hot  = over && (m_passes == 1 || m_over);
			if (m_hot) m_trigger = ms;
			m_over = over;
		}
	}

private:
	void Reset() {
		m_last = m_trigger = 0;
		m_hot = m_over = m_applied = false;
	}
	double   m_ms, m_last = 0, m_trigger = 0;
	uint32_t m_stride = 1, m_skip = 1, m_tail_budget = 0, m_passes = 2;
	uint64_t m_frame = 0, m_sample = 0, m_completed = 0, m_floor = 0, m_phase = 0;
	bool     m_always = false, m_seen = false, m_hot = false, m_over = false, m_applied = false;
};

} // namespace Libs::Graphics::Psm::Dissolve
#endif // KYTY_GRAPHICS_PSM_DISSOLVE_H_
