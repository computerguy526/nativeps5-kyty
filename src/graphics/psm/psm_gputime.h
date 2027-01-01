#ifndef KYTY_GRAPHICS_PSM_GPUTIME_H_
#define KYTY_GRAPHICS_PSM_GPUTIME_H_

// psm: GPU time of every encoder of one frame, from Metal counter samples at stage boundaries
// (NPS5_PSM_GPU_TS=1, off by default; psm_device.mm). The capture frame's render passes get a sample at the
// start of their vertex stage and the end of their fragment stage, compute and blit encoders at their start and
// end; MetalFX and other work encoded without an encoder of ours shows as the gap before the next encoder.
//
// USER 12-13 (as Rayman's KYTY_GPU_OP_PROFILE mitigation): at most ONE capture every 4 s, at most 40 captures a
// run, one small counter sample buffer made once and reused (no counter exhaustion). The limits are enforced
// here, whatever the words ask (Clamp). Boxes only: never on the laptop (a kernel panic from counter
// exhaustion was seen there on the old path), never GTA. The launch scripts keep it so.
//
// No Metal in here: tests/psm/psm_gputime_test.cpp.
//
// Words: NPS5_PSM_GPU_TS=1, NPS5_PSM_GPU_TS_EVERY_MS (4000, never less), NPS5_PSM_GPU_TS_MAX (40, never more),
// NPS5_PSM_GPU_TS_SAMPLES (2048, at most 4096), NPS5_PSM_GPU_TS_FROM_S (first capture not before this many
// seconds after the first frame, default 20), NPS5_PSM_GPU_TS_SKIP (0: the first this many encoders of a capture frame get
// no samples and the next samples/2 do, so a frame longer than the pool can be measured in parts over several
// captures; the `enc` index stays the encoder's index in the frame). A list (`0,2048`, at most 4) is used in turn, one
// entry a capture, so neighbouring captures cover a whole long frame between them.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <span>
#include <array>
#include <string>
#include <vector>

namespace Libs::Graphics::Psm::GpuTime {

constexpr uint64_t MinIntervalNs = 4'000'000'000ull;
constexpr uint32_t MaxCaptures   = 40;
constexpr uint32_t MaxSamples    = 4096;
constexpr uint32_t NoSample      = 0xffffffffu;
constexpr uint64_t BadValue      = ~0ull; // MTLCounterErrorValue

struct Limits {
	uint64_t interval_ns = MinIntervalNs;
	uint32_t captures    = MaxCaptures;
	uint32_t samples     = 2048;
	uint64_t from_ns     = 20'000'000'000ull;
	uint32_t skip        = 0; // encoders before this index are not sampled (the first of `skips`)
	std::array<uint32_t, 4> skips {};
	uint32_t                skip_count = 1;
	// The skip of capture `n` (1-based, Schedule::Taken() after its Begin): the list in turn.
	[[nodiscard]] uint32_t SkipFor(uint32_t n) const { return skips[(n == 0 ? 0 : n - 1) % std::max<uint32_t>(skip_count, 1)]; }
};

// What the words ask, inside the USER's limits.
[[nodiscard]] inline Limits Clamp(int64_t every_ms, int64_t captures, int64_t samples, int64_t from_s, int64_t skip = 0) {
	Limits l;
	l.interval_ns = std::max<uint64_t>(MinIntervalNs, every_ms > 0 ? static_cast<uint64_t>(every_ms) * 1'000'000ull : 0);
	l.captures    = static_cast<uint32_t>(std::clamp<int64_t>(captures, 0, MaxCaptures));
	l.samples     = static_cast<uint32_t>(std::clamp<int64_t>(samples, 2, MaxSamples)) & ~1u;
	l.from_ns     = from_s > 0 ? static_cast<uint64_t>(from_s) * 1'000'000'000ull : 0;
	l.skip        = static_cast<uint32_t>(std::clamp<int64_t>(skip, 0, 1'000'000));
	l.skips[0]    = l.skip;
	return l;
}

// NPS5_PSM_GPU_TS_SKIP's text: one number or a comma list of at most 4 (more are ignored); bad or negative entries are 0.
inline void SetSkips(Limits& l, const char* text) {
	l.skips      = {};
	l.skip_count = 1;
	if (text == nullptr || *text == 0) {
		l.skip = 0;
		return;
	}
	uint32_t n = 0;
	const char* p = text;
	while (n < l.skips.size()) {
		char*           end = nullptr;
		const long long v   = std::strtoll(p, &end, 10);
		l.skips[n++]        = end == p ? 0u : static_cast<uint32_t>(std::clamp<long long>(v, 0, 1'000'000));
		p = end != nullptr ? end : p;
		while (*p != 0 && *p != ',') {
			p++;
		}
		if (*p != ',') {
			break;
		}
		p++;
	}
	l.skip_count = n;
	l.skip       = l.skips[0];
}

// Which frames are captured. Begin() at each frame start (after a present): true = this frame is.
class Schedule {
public:
	explicit Schedule(Limits limits) : limits_(limits) {}
	// `idle`: the previous capture's samples have been read (the one sample buffer is free).
	[[nodiscard]] bool Begin(uint64_t now_ns, bool idle) {
		if (first_ns_ == 0) {
			first_ns_ = now_ns == 0 ? 1 : now_ns;
		}
		if (!idle || taken_ >= limits_.captures || now_ns < first_ns_ + limits_.from_ns) {
			return false;
		}
		if (taken_ != 0 && now_ns < last_ns_ + limits_.interval_ns) {
			return false;
		}
		last_ns_ = now_ns;
		taken_++;
		return true;
	}
	[[nodiscard]] uint32_t Taken() const { return taken_; }
	[[nodiscard]] const Limits& Get() const { return limits_; }

private:
	Limits   limits_;
	uint64_t first_ns_ = 0, last_ns_ = 0;
	uint32_t taken_ = 0;
};

enum class Kind : uint8_t { Render, Compute, Blit };

struct Encoder {
	std::string label;
	std::string note; // what was encoded before it without an encoder of ours (MetalFX)
	Kind        kind  = Kind::Render;
	std::vector<std::array<uint64_t, 3>> progs; // compute: (shader hash, dispatches, thread groups) in first-seen order
	uint32_t    first = NoSample; // its samples: first (start), first + 1 (end); with `vf`: first + 2 (end of vertex), first + 3 (start of fragment)
	bool        vf    = false;    // NPS5_PSM_GPU_TS_VF=1: a render pass with four samples
};

// One capture frame's encoders, in encode order (the queue's order). Add() hands out sample pairs, from encoder
// `skip` on, until the buffer is full; earlier and later encoders are counted, not sampled.
class Frame {
public:
	// `vf` (NPS5_PSM_GPU_TS_VF): render encoders get four samples (start of vertex, end of fragment, end of vertex, start of fragment).
	explicit Frame(uint32_t samples = 0, uint32_t skip = 0, bool vf = false) : samples_(samples), skip_(skip), vf_(vf) {}
	uint32_t Add(Kind kind, std::string label) {
		Encoder e;
		e.kind  = kind;
		e.label = std::move(label);
		e.note  = std::move(pending_note_);
		pending_note_.clear();
		const uint32_t slots = vf_ && kind == Kind::Render ? 4u : 2u;
		if (encoders_.size() < skip_) {
			unsampled_++;
			skipped_++;
		} else if (next_ + slots <= samples_) {
			e.first = next_;
			e.vf    = slots == 4u;
			next_ += slots;
		} else {
			unsampled_++;
		}
		encoders_.push_back(std::move(e));
		return encoders_.back().first;
	}
	// A dispatch of program `hash` went into the newest encoder (a compute one): who is inside a long encoder.
	void Dispatch(uint64_t hash, uint64_t groups) {
		if (encoders_.empty() || encoders_.back().kind != Kind::Compute) {
			return;
		}
		auto& v = encoders_.back().progs;
		for (auto& p: v) {
			if (p[0] == hash) {
				p[1]++;
				p[2] += groups;
				return;
			}
		}
		v.push_back({hash, 1, groups});
	}
	// The newest encoder's label (a draw put in its own encoder names itself: NPS5_PSM_DRAW_APART_TS).
	void Relabel(const std::string& label) {
		if (!encoders_.empty()) {
			encoders_.back().label = label;
		}
	}
	void Note(const char* what) {
		if (!pending_note_.empty()) {
			pending_note_ += "+";
		}
		pending_note_ += what;
	}
	[[nodiscard]] uint32_t Used() const { return next_; }
	[[nodiscard]] uint32_t Unsampled() const { return unsampled_; } // skipped ones included
	[[nodiscard]] uint32_t Skipped() const { return skipped_; }
	[[nodiscard]] const std::vector<Encoder>& Encoders() const { return encoders_; }

private:
	uint32_t             samples_ = 0, skip_ = 0, next_ = 0, unsampled_ = 0, skipped_ = 0;
	bool                 vf_ = false;
	std::string          pending_note_;
	std::vector<Encoder> encoders_;
};

// "render 812 p3002 320x180 c0fmt 115 z 0" -> "render 320x180 c"; "render .. 1280x720 c0fmt 0 z 1" -> "render 1280x720 z";
// compute / blit / others: their first word.
[[nodiscard]] inline std::string Family(const std::string& label) {
	const auto space = label.find(' ');
	const std::string first = label.substr(0, space);
	if (first != "render") {
		return first;
	}
	std::string size;
	size_t      at = 0;
	while ((at = label.find(' ', at)) != std::string::npos) {
		at++;
		const auto end  = label.find(' ', at);
		const auto word = label.substr(at, end == std::string::npos ? std::string::npos : end - at);
		if (word.find('x') != std::string::npos && !word.empty() && word[0] >= '0' && word[0] <= '9') {
			size = word;
			break;
		}
	}
	const bool colour = label.find("c0fmt 0 ") == std::string::npos;
	const bool depth  = label.find(" z 1") != std::string::npos;
	return "render " + (size.empty() ? std::string("?") : size) + (colour ? " c" : "") + (depth ? " z" : "");
}

struct Line {
	const Encoder* encoder = nullptr;
	double         start_ms = 0, took_ms = 0, alone_ms = 0, gap_ms = 0; // gap: GPU time between the last end and its start
	bool           sampled  = false;
	// NPS5_PSM_GPU_TS_VF: the vertex stage (start of vertex .. end of vertex), the fragment stage (start of fragment .. end of
	// fragment) and how long the two overlapped (fragment started before the vertex stage ended).
	bool           vf = false;
	double         vert_ms = 0, frag_ms = 0, overlap_ms = 0;
};
struct VfSum {
	double   vert_ms = 0, frag_ms = 0, overlap_ms = 0, took_ms = 0;
	uint32_t n = 0;
};
struct Report {
	std::vector<Line>                        lines;
	double                                   span_ms = 0, busy_ms = 0, gaps_ms = 0; // first start .. last end; sum alone; sum gaps
	uint32_t                                 bad = 0;                           // encoders with an error value or end < start
	std::map<std::string, std::pair<double, uint32_t>> families;                // alone ms, encoders
	std::map<std::string, VfSum>             vf_families;                       // render families with a vertex/fragment split
};

// `ticks`: the resolved samples (Frame::Used() of them); ns_per_tick: from two (cpu, gpu) clock pairs.
[[nodiscard]] inline Report Attribute(const Frame& frame, std::span<const uint64_t> ticks, double ns_per_tick) {
	Report  r;
	bool    any   = false;
	uint64_t first = 0, last_end = 0;
	for (const auto& e: frame.Encoders()) {
		Line line;
		line.encoder = &e;
		if (e.first != NoSample && e.first + 1 < ticks.size()) {
			const uint64_t a = ticks[e.first], b = ticks[e.first + 1];
			if (a == BadValue || b == BadValue || a == 0 || b < a) {
				r.bad++;
			} else {
				if (!any) {
					first    = a;
					last_end = a;
					any      = true;
				}
				line.sampled  = true;
				line.start_ms = static_cast<double>(a - first) * ns_per_tick / 1e6;
				line.took_ms  = static_cast<double>(b - a) * ns_per_tick / 1e6;
				line.alone_ms = b > std::max(a, last_end) ? static_cast<double>(b - std::max(a, last_end)) * ns_per_tick / 1e6 : 0;
				line.gap_ms   = a > last_end ? static_cast<double>(a - last_end) * ns_per_tick / 1e6 : 0;
				last_end      = std::max(last_end, b);
				r.busy_ms += line.alone_ms;
				r.gaps_ms += line.gap_ms;
				auto& f = r.families[Family(e.label)];
				f.first += line.alone_ms;
				f.second++;
				if (e.vf && e.first + 3 < ticks.size()) {
					const uint64_t ve = ticks[e.first + 2], fs = ticks[e.first + 3];
					if (ve != BadValue && fs != BadValue && ve >= a && fs >= a && b >= fs && b >= ve) {
						line.vf         = true;
						line.vert_ms    = static_cast<double>(ve - a) * ns_per_tick / 1e6;
						line.frag_ms    = static_cast<double>(b - fs) * ns_per_tick / 1e6;
						line.overlap_ms = ve > fs ? static_cast<double>(ve - fs) * ns_per_tick / 1e6 : 0;
						auto& v         = r.vf_families[Family(e.label)];
						v.vert_ms += line.vert_ms;
						v.frag_ms += line.frag_ms;
						v.overlap_ms += line.overlap_ms;
						v.took_ms += line.took_ms;
						v.n++;
					}
				}
			}
		}
		r.lines.push_back(line);
	}
	if (any) {
		r.span_ms = static_cast<double>(last_end - first) * ns_per_tick / 1e6;
	}
	return r;
}

// ns a GPU tick from two clock pairs (cpu in ns, gpu in ticks); 0 when they cannot tell.
[[nodiscard]] inline double NsPerTick(uint64_t cpu0_ns, uint64_t gpu0, uint64_t cpu1_ns, uint64_t gpu1) {
	if (gpu1 <= gpu0 || cpu1_ns <= cpu0_ns) {
		return 0;
	}
	return static_cast<double>(cpu1_ns - cpu0_ns) / static_cast<double>(gpu1 - gpu0);
}

} // namespace Libs::Graphics::Psm::GpuTime

#endif // KYTY_GRAPHICS_PSM_GPUTIME_H_
