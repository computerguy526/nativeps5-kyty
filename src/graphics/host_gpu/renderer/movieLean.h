#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MOVIELEAN_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MOVIELEAN_H_

// KYTY_MOVIE_LEAN (default off; nps5 rymovie P4, "movie lean mode"): while a full-screen movie
// plays, the command processor does not record the hidden 3D frame graph the title keeps rendering
// behind it.
//
// Signal. The recomp runtime exports `uint64_t nps5_host_movie_state(void)` (nps5_vp9host.c,
// NPS5_MOVIE_STATE=1), resolved once with dlsym(RTLD_DEFAULT); a missing symbol keeps the feature
// off. The word (MovieWord):
//   bit 0       a decoder delivered >= 3 frames through get_frame within the last 250 ms (probes,
//   one frame then
//               destroy, never qualify; destroy clears it at once)
//   bits 8..23  that stream's frame width, bits 24..39 its height
//   bits 40..63 its delivered-frame serial (wraps)
// The graphics front polls it once per FLIP packet (Gate::OnFlip). A flip qualifies when the word
// is active, the stream size is listed (KYTY_MOVIE_LEAN_STREAMS, default 3840x2160: the stage-1
// rule "a listed stream size is full-screen") and the serial advanced within
// KYTY_MOVIE_LEAN_STALE_MS (default 100 ms; the runtime's own window is 250 ms, the movie's end is
// noticed sooner this way). Lean starts after KYTY_MOVIE_LEAN_ENTER_FLIPS (default 3) consecutive
// qualifying flips and stops at the first flip that does not qualify; the frames after that run the
// whole graph again (the title's own temporal history warms up as after a load).
//
// What is skipped. Decided at the front, where the PM4 draw/dispatch packet becomes an op: a
// skipped draw or dispatch never becomes an op, so no draw-prep slot is published, no program is
// prepared, no target is looked up and no rendering instance is begun for it (cut before
// BeginRendering: a per-draw skip after BeginRendering left empty passes that cost more than the
// draws, ryintro R2b). The title emits no debug markers, so a pass is recognised by its colour
// targets, as KYTY_CP_PASS_STATS names them ("1920x1080 c1 color0=37"):
//   draws (DecideDraw)       a VS or PS hash on KYTY_MOVIE_LEAN_KEEP keeps the draw; else a VS or
//   PS hash on
//                            KYTY_MOVIE_LEAN_DROP drops it; else a bound colour target matching
//                            KYTY_MOVIE_LEAN_KEEP_RT (WxH[:vkformat],...) keeps it; every other
//                            draw is dropped (depth-only passes included).
//   dispatches (DecideDispatch) a CS hash on KEEP runs; on DROP is dropped; a CS whose hash is not
//   known yet (never
//                            prepared) runs; otherwise KYTY_MOVIE_LEAN=1 runs it and
//                            KYTY_MOVIE_LEAN=2 (whitelist) drops it.
// Everything else is untouched: end-of-pipe / RELEASE_MEM / EVENT_WRITE labels and interrupts,
// WRITE_DATA, DMA_DATA, waits, predication, flips, register state, memory maps. The guest's fences
// keep completing; only GPU work goes. Not handled (title-gated for that reason): a kept shader
// that waits on memory a dropped shader would write (counted: "waits suspended"), and the CPU
// reading GPU results of dropped work (stale values).
//
// Lean exit settle (cache/supersededImages.h). The dropped passes are the ones that rewrite, disown
// or free the images the title renders into; while they do not run, the title's CPU reuses some of
// that memory (per-draw constants), and the stale GPU-modified images over it, though superseded by
// those CPU writes, keep the clean-for-a-backing-read predicate refusing the bytes. Every draw
// reading them then failed its prepared-slot certificate ("certunclean") for the rest of the run
// (~600 draws/frame on the serial path, +5 ms/frame in game after the movie). So from the first
// lean exit on, at the exit flip and then every KYTY_MOVIE_LEAN_SETTLE_MS (default 1000; 0 = off)
// of flips while not lean, the resolver releases the GPU ownership of every superseded image
// (TextureCache::ReleaseSupersededGpuOwnership; at a flip, on the GPU thread).
// KYTY_MOVIE_LEAN_SETTLE_READS=1 (default 0, EXPERIMENTAL): the same sweep also publishes the reads
// that failed a certificate since the last sweep on buffer GPU-dirty bytes or a pending publication
// (KYTY_MOVIE_LEAN=2 leaves such ranges: per-draw constants GPU-dirty for minutes with no GPU
// writer) through RenderContext::SynchronizeGpuBackingForRead, the command processor's own read
// path; at most 64 ranges (4 KiB pages) a sweep. Off by default: both title runs with it (mode 2)
// ended at the cinematic's start in an image upload from unmapped guest memory (an EXIT and a
// SIGBUS in BufferCache::ObtainBufferForImage), a failure seen in 1 of 60 runs without it. Counted
// in the 10 s line ("settle").
//
// Buffer settle (cache/settleBufferBytes.h; KYTY_MOVIE_LEAN_SETTLE_BUFFERS=0|1|2, default 0 = off;
// 2 is the fix for KYTY_MOVIE_LEAN=2, opt-in until an in-game A/B shows it neutral: the one
// complete title run with it, n=1, had the residue gone but in-game frames slower for reasons not
// attributed). KYTY_MOVIE_LEAN=2 also leaves buffer bytes GPU-dirty: a compute shader binds a whole
// per-draw-constant buffer writable (every byte marked, written or not), and the window around
// constants the CPU wrote once is published only when a later CPU fault or command-processor read
// drains it; the dispatches whose reads did that while the movie played are dropped, so after the
// movie those constants stay GPU-dirty to the end of the run and every draw reading them fails its
// certificate. From the first lean flip on, the draw-prep commit notes the 4 KiB pages of refused
// reads (UncleanReads, at most 64 per interval); each sweep then drops the GPU-dirty marks of a
// refused page the CPU owns (1 and 2), and (2) queues a GPU-owned refused page that the previous
// sweep kept and no GPU write touched since, whose writer has completed and over which no
// publication, readback, address writer or GPU-modified image is pending, for an eager readback at
// the next submission (BufferCache::SettleRefusedPages / IssueEagerReadbacks): the copy the dropped
// reader's drain made, without its GPU wait. Counted in the 10 s line ("buffers:"). nps5 rylean3: a
// drain publishes the whole 512 KiB window around the byte it reads, not only the refused page;
// KYTY_SETTLE_WINDOW_KB=512 (cache/settleBufferBytes.h SweepWindows, default off) makes the settle
// take a stuck refused page's window in too (KYTY_CERT_SETTLE's sweep or this one, whichever runs).
//
// Switches (all read once): KYTY_MOVIE_LEAN=0|1|2, KYTY_MOVIE_LEAN_STREAMS=WxH[,..] (empty = any
// size), KYTY_MOVIE_LEAN_KEEP_RT, KYTY_MOVIE_LEAN_KEEP, KYTY_MOVIE_LEAN_DROP (hex hashes, comma
// separated), KYTY_MOVIE_LEAN_ENTER_FLIPS, KYTY_MOVIE_LEAN_STALE_MS, KYTY_MOVIE_LEAN_TRACE=N (N
// lean frames, each the 10th of a lean period, printed pass by pass: "MovieLeanTrace" lines; for
// building keep lists). With neither KEEP_RT nor KEEP set the mode does not arm (it would drop the
// movie too). Every 10 s with the mode on: "MovieLean 10s:" (stdout).
//
// This header is the switch-independent logic (tests/MovieLeanTests.cpp, synthetic command
// streams); movieLean.cpp holds the process state, the runtime symbol, the shader hash table and
// the log.

#include <algorithm>
#include <array>
#include <cctype>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace Libs::Graphics::HW {
class Context;
class Shader;
} // namespace Libs::Graphics::HW

namespace Libs::Graphics::MovieLean {

// ---- the runtime's movie state word ----
struct MovieWord {
	bool     active = false;
	uint32_t width  = 0;
	uint32_t height = 0;
	uint32_t serial = 0; // 24 bits
};

[[nodiscard]] constexpr MovieWord DecodeWord(uint64_t word) noexcept {
	MovieWord m;
	m.active = (word & 1u) != 0;
	m.width  = static_cast<uint32_t>((word >> 8u) & 0xffffu);
	m.height = static_cast<uint32_t>((word >> 24u) & 0xffffu);
	m.serial = static_cast<uint32_t>((word >> 40u) & 0xffffffu);
	return m;
}

[[nodiscard]] constexpr uint64_t EncodeWord(const MovieWord& m) noexcept {
	return (m.active ? 1u : 0u) | (uint64_t {m.width & 0xffffu} << 8u) |
	       (uint64_t {m.height & 0xffffu} << 24u) | (uint64_t {m.serial & 0xffffffu} << 40u);
}

// ---- configuration ----
enum class Mode : uint8_t { Off = 0, Draws = 1, Whitelist = 2 };

struct Size {
	uint32_t w = 0;
	uint32_t h = 0;
};

// A kept pass: a bound colour target of this size (and VkFormat number, 0 = any).
struct RtRule {
	uint32_t w      = 0;
	uint32_t h      = 0;
	uint32_t format = 0;
};

// Sorted 64-bit shader hashes (at most MaxEntries).
class HashSet {
public:
	static constexpr size_t MaxEntries = 4096;

	// "a,b,c" in hex (optional 0x, spaces ignored). Returns false (and keeps nothing) on a
	// malformed list.
	bool Parse(const char* text) {
		m_hashes.clear();
		if (text == nullptr) {
			return true;
		}
		const char* p = text;
		while (*p != '\0') {
			while (*p == ' ' || *p == ',' || *p == '\t') {
				p++;
			}
			if (*p == '\0') {
				break;
			}
			if (p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) {
				p += 2;
			}
			uint64_t value  = 0;
			int      digits = 0;
			while (std::isxdigit(static_cast<unsigned char>(*p)) != 0) {
				const auto c = static_cast<unsigned char>(*p);
				value = (value << 4u) |
				        static_cast<uint64_t>(std::isdigit(c) != 0 ? c - '0'
				                                                   : (std::tolower(c) - 'a' + 10));
				digits++;
				p++;
			}
			if (digits == 0 || digits > 16 ||
			    (*p != '\0' && *p != ',' && *p != ' ' && *p != '\t') ||
			    m_hashes.size() >= MaxEntries) {
				m_hashes.clear();
				return false;
			}
			m_hashes.push_back(value);
		}
		std::sort(m_hashes.begin(), m_hashes.end());
		m_hashes.erase(std::unique(m_hashes.begin(), m_hashes.end()), m_hashes.end());
		return true;
	}
	[[nodiscard]] bool Contains(uint64_t hash) const noexcept {
		return hash != 0 && std::binary_search(m_hashes.begin(), m_hashes.end(), hash);
	}
	[[nodiscard]] bool   Empty() const noexcept { return m_hashes.empty(); }
	[[nodiscard]] size_t Size() const noexcept { return m_hashes.size(); }

private:
	std::vector<uint64_t> m_hashes;
};

namespace Detail {
inline bool ParseU32(const char*& p, uint32_t& out) {
	if (std::isdigit(static_cast<unsigned char>(*p)) == 0) {
		return false;
	}
	uint64_t v = 0;
	while (std::isdigit(static_cast<unsigned char>(*p)) != 0) {
		v = v * 10u + static_cast<uint64_t>(*p - '0');
		if (v > 0xffffffffu) {
			return false;
		}
		p++;
	}
	out = static_cast<uint32_t>(v);
	return true;
}
} // namespace Detail

// "WxH[:fmt],WxH[:fmt]" -> rules; `allow_format` false for stream sizes. False (and nothing kept)
// when malformed.
inline bool ParseRtList(const char* text, std::vector<RtRule>& out, bool allow_format = true) {
	out.clear();
	if (text == nullptr) {
		return true;
	}
	const char* p = text;
	while (*p != '\0') {
		while (*p == ' ' || *p == ',') {
			p++;
		}
		if (*p == '\0') {
			break;
		}
		RtRule r;
		if (!Detail::ParseU32(p, r.w) || (*p != 'x' && *p != 'X')) {
			out.clear();
			return false;
		}
		p++;
		if (!Detail::ParseU32(p, r.h) || r.w == 0 || r.h == 0) {
			out.clear();
			return false;
		}
		if (*p == ':') {
			p++;
			if (!allow_format || !Detail::ParseU32(p, r.format)) {
				out.clear();
				return false;
			}
		}
		if (*p != '\0' && *p != ',' && *p != ' ') {
			out.clear();
			return false;
		}
		out.push_back(r);
	}
	return true;
}

inline bool ParseSizeList(const char* text, std::vector<Size>& out) {
	std::vector<RtRule> rules;
	out.clear();
	if (!ParseRtList(text, rules, false)) {
		return false;
	}
	for (const auto& r: rules) {
		out.push_back({r.w, r.h});
	}
	return true;
}

struct Config {
	Mode                mode = Mode::Off;
	std::vector<Size>   streams {{3840u, 2160u}};
	std::vector<RtRule> keep_rt;
	HashSet             keep;
	HashSet             drop;
	uint32_t            enter_flips = 3;
	uint32_t            stale_ms    = 100;
	uint32_t            trace       = 0;
	uint32_t            settle_ms   = 1000; // 0: no lean exit settle
	uint32_t settle_reads = 0; // 1: the sweep also publishes refused buffer reads (experimental)
	// The buffer settle (cache/settleBufferBytes.h): 0 off (default until an A/B shows it neutral
	// in game), 1 drop the GPU-dirty marks of CPU-owned pages, 2 also publish stuck GPU-owned pages
	// through an eager readback.
	uint32_t settle_buffers = 0;
	// Why the mode stays off although asked for (nullptr: fine).
	const char* refused = nullptr;

	// Something to keep: without a keep rule every draw and the movie with it would go.
	[[nodiscard]] bool Armed() const noexcept {
		return mode != Mode::Off && (!keep_rt.empty() || !keep.Empty());
	}
};

// `getenv`-like lookup, so tests run without the process environment.
using EnvFn = const char* (*)(const char*);

inline Config ParseConfig(EnvFn env) {
	Config      cfg;
	const char* mode = env("KYTY_MOVIE_LEAN");
	if (mode == nullptr || mode[0] == '\0' || (mode[0] == '0' && mode[1] == '\0')) {
		return cfg;
	}
	if (mode[1] == '\0' && (mode[0] == '1' || mode[0] == '2')) {
		cfg.mode = mode[0] == '1' ? Mode::Draws : Mode::Whitelist;
	} else {
		cfg.refused = "KYTY_MOVIE_LEAN must be 0, 1 or 2";
		return cfg;
	}
	if (const char* v = env("KYTY_MOVIE_LEAN_STREAMS");
	    v != nullptr && !ParseSizeList(v, cfg.streams)) {
		cfg.refused = "KYTY_MOVIE_LEAN_STREAMS is not a WxH list";
	}
	if (const char* v = env("KYTY_MOVIE_LEAN_KEEP_RT"); !ParseRtList(v, cfg.keep_rt)) {
		cfg.refused = "KYTY_MOVIE_LEAN_KEEP_RT is not a WxH[:format] list";
	}
	if (!cfg.keep.Parse(env("KYTY_MOVIE_LEAN_KEEP"))) {
		cfg.refused = "KYTY_MOVIE_LEAN_KEEP is not a hex hash list";
	}
	if (!cfg.drop.Parse(env("KYTY_MOVIE_LEAN_DROP"))) {
		cfg.refused = "KYTY_MOVIE_LEAN_DROP is not a hex hash list";
	}
	const auto number = [&](const char* name, uint32_t& out, uint32_t lo, uint32_t hi) {
		const char* v = env(name);
		if (v == nullptr || v[0] == '\0') {
			return;
		}
		uint32_t    n = 0;
		const char* p = v;
		if (!Detail::ParseU32(p, n) || *p != '\0' || n < lo || n > hi) {
			cfg.refused = "a KYTY_MOVIE_LEAN_* number is out of range";
			return;
		}
		out = n;
	};
	number("KYTY_MOVIE_LEAN_ENTER_FLIPS", cfg.enter_flips, 1, 600);
	number("KYTY_MOVIE_LEAN_STALE_MS", cfg.stale_ms, 1, 10000);
	number("KYTY_MOVIE_LEAN_TRACE", cfg.trace, 0, 16);
	number("KYTY_MOVIE_LEAN_SETTLE_MS", cfg.settle_ms, 0, 600000);
	number("KYTY_MOVIE_LEAN_SETTLE_READS", cfg.settle_reads, 0, 1);
	number("KYTY_MOVIE_LEAN_SETTLE_BUFFERS", cfg.settle_buffers, 0, 2);
	if (cfg.refused == nullptr && !cfg.Armed()) {
		cfg.refused = "no keep rule (KYTY_MOVIE_LEAN_KEEP_RT or KYTY_MOVIE_LEAN_KEEP)";
	}
	if (cfg.refused != nullptr) {
		cfg.mode = Mode::Off;
	}
	return cfg;
}

// ---- the gate (graphics front, once per flip) ----
enum class Phase : uint8_t { Off, Arming, Lean };

struct GateStep {
	bool lean      = false; // the next frame is parsed lean
	bool qualifies = false; // this flip met every condition
	bool entered   = false;
	bool exited    = false;
};

class Gate {
public:
	GateStep OnFlip(const Config& cfg, uint64_t word, uint64_t now_ns) {
		const auto m = DecodeWord(word);
		if (!m.active) {
			m_seen = false;
		} else if (!m_seen || m.serial != m_serial) {
			m_seen        = true;
			m_serial      = m.serial;
			m_last_change = now_ns;
		}
		const bool fresh =
		    m.active && m_seen && now_ns - m_last_change <= uint64_t {cfg.stale_ms} * 1'000'000u;
		bool size_ok = cfg.streams.empty();
		for (const auto& s: cfg.streams) {
			size_ok = size_ok || (s.w == m.width && s.h == m.height);
		}
		GateStep step;
		step.qualifies = cfg.Armed() && fresh && size_ok;
		if (!step.qualifies) {
			step.exited = m_phase == Phase::Lean;
			m_phase     = Phase::Off;
			m_streak    = 0;
			return step;
		}
		m_streak++;
		if (m_phase != Phase::Lean && m_streak >= cfg.enter_flips) {
			m_phase      = Phase::Lean;
			step.entered = true;
		} else if (m_phase == Phase::Off) {
			m_phase = Phase::Arming;
		}
		step.lean = m_phase == Phase::Lean;
		return step;
	}
	[[nodiscard]] Phase    GetPhase() const noexcept { return m_phase; }
	[[nodiscard]] uint32_t Streak() const noexcept { return m_streak; }

private:
	Phase    m_phase       = Phase::Off;
	uint32_t m_streak      = 0;
	bool     m_seen        = false;
	uint32_t m_serial      = 0;
	uint64_t m_last_change = 0;
};

// ---- lean exit settle (front, once per flip) ----
// True when a settle sweep is due at this flip: the flip that ends a lean period, then every
// settle_ms while not lean.
class Settle {
public:
	bool OnFlip(const Config& cfg, const GateStep& step, uint64_t now_ns) {
		if (cfg.settle_ms == 0) {
			return false;
		}
		if (step.exited) {
			m_armed = true;
			m_last  = now_ns;
			return true;
		}
		if (!m_armed || step.lean || now_ns - m_last < uint64_t {cfg.settle_ms} * 1'000'000u) {
			return false;
		}
		m_last = now_ns;
		return true;
	}
	[[nodiscard]] bool Armed() const noexcept { return m_armed; }

private:
	bool     m_armed = false;
	uint64_t m_last  = 0;
};

// The reads a sweep publishes: distinct 4 KiB pages of certificate reads refused for buffer
// GPU-dirty bytes or a pending publication since the last sweep (GPU thread only).
class UncleanReads {
public:
	static constexpr size_t Capacity = 64;
	struct Range {
		uint64_t begin = 0;
		uint64_t size  = 0;
	};
	void Add(uint64_t begin, uint64_t size) {
		if (size == 0 || m_count >= Capacity) {
			return;
		}
		for (size_t i = 0; i < m_count; i++) {
			if ((m_ranges[i].begin >> 12u) == (begin >> 12u)) {
				return;
			}
		}
		m_ranges[m_count++] = {begin, size};
	}
	// The pending ranges, oldest first; the set is empty afterwards.
	template <typename Fn>
	void Take(Fn&& fn) {
		const auto count = m_count;
		m_count          = 0;
		for (size_t i = 0; i < count; i++) {
			fn(m_ranges[i].begin, m_ranges[i].size);
		}
	}
	[[nodiscard]] size_t Count() const noexcept { return m_count; }

private:
	std::array<Range, Capacity> m_ranges {};
	size_t                      m_count = 0;
};

// ---- per-op decisions (front) ----
struct Target {
	uint32_t w      = 0;
	uint32_t h      = 0;
	uint32_t format = 0; // VkFormat number, 0 unknown
};

constexpr uint32_t MaxColorTargets = 8;

struct DrawFacts {
	std::array<Target, MaxColorTargets> colors {};
	uint32_t                            color_count = 0;
	uint64_t                            vs          = 0; // 0: unknown
	uint64_t                            ps          = 0;
};

enum class Why : uint8_t {
	KeepHash,   // a shader on KYTY_MOVIE_LEAN_KEEP
	DropHash,   // a shader on KYTY_MOVIE_LEAN_DROP
	KeepTarget, // a colour target on KYTY_MOVIE_LEAN_KEEP_RT
	NoTarget,   // no kept colour target (depth-only passes too)
	CsDefault,  // a dispatch not on a list, KYTY_MOVIE_LEAN=1
	CsUnknown,  // a dispatch whose program was never prepared (hash unknown): runs
	CsNotKept,  // a dispatch not on KEEP, KYTY_MOVIE_LEAN=2
};

struct Decision {
	bool keep = true;
	Why  why  = Why::CsDefault;
};

[[nodiscard]] inline bool TargetMatches(const RtRule& rule, const Target& t) noexcept {
	return rule.w == t.w && rule.h == t.h && (rule.format == 0 || rule.format == t.format);
}

[[nodiscard]] inline Decision DecideDraw(const Config& cfg, const DrawFacts& f) {
	if (cfg.keep.Contains(f.vs) || cfg.keep.Contains(f.ps)) {
		return {true, Why::KeepHash};
	}
	if (cfg.drop.Contains(f.vs) || cfg.drop.Contains(f.ps)) {
		return {false, Why::DropHash};
	}
	for (uint32_t i = 0; i < f.color_count && i < MaxColorTargets; i++) {
		for (const auto& rule: cfg.keep_rt) {
			if (TargetMatches(rule, f.colors[i])) {
				return {true, Why::KeepTarget};
			}
		}
	}
	return {false, Why::NoTarget};
}

[[nodiscard]] inline Decision DecideDispatch(const Config& cfg, uint64_t cs) {
	if (cfg.keep.Contains(cs)) {
		return {true, Why::KeepHash};
	}
	if (cfg.drop.Contains(cs)) {
		return {false, Why::DropHash};
	}
	if (cs == 0) {
		return {true, Why::CsUnknown};
	}
	return cfg.mode == Mode::Whitelist ? Decision {false, Why::CsNotKept}
	                                   : Decision {true, Why::CsDefault};
}

// The bound colour targets of the front's register state as the pass signature sees them: every
// slot with a base address, a valid format (`probe.Bound(rt)`) and a non-zero CB_TARGET_MASK
// nibble; extent ATTRIB2 + 1; `probe.Format(rt)` the host format number (0 when it has none, never
// an exit). `Ctx` is HW::Context (a test passes a stand-in of the same shape).
template <typename Ctx, typename Probe>
uint32_t CollectTargets(const Ctx& ctx, const Probe& probe, DrawFacts& facts) {
	facts.color_count = 0;
	const auto mask   = ctx.GetRenderTargetMask();
	for (uint32_t slot = 0; slot < MaxColorTargets; slot++) {
		const auto& rt = ctx.GetRenderTarget(slot);
		if (rt.base.addr == 0 || ((mask >> (slot * 4u)) & 0xfu) == 0 || !probe.Bound(rt)) {
			continue;
		}
		auto& t  = facts.colors[facts.color_count++];
		t.w      = rt.attrib2.width + 1u;
		t.h      = rt.attrib2.height + 1u;
		t.format = probe.Format(rt);
	}
	return facts.color_count;
}

// A pass key for the tally: the first bound colour target's address, else the depth target's.
struct PassTally {
	uint64_t kept    = 0; // pass segments with at least one kept draw
	uint64_t skipped = 0; // pass segments whose every draw was dropped (no rendering begun)

	void Note(uint64_t key, bool draw_kept) {
		if (!m_open || key != m_key) {
			Close();
			m_open     = true;
			m_key      = key;
			m_any_kept = false;
		}
		m_any_kept = m_any_kept || draw_kept;
	}
	void Close() {
		if (m_open) {
			(m_any_kept ? kept : skipped)++;
			m_open = false;
		}
	}

private:
	uint64_t m_key      = 0;
	bool     m_open     = false;
	bool     m_any_kept = false;
};

// ---- the 10 s line ----
struct Counters {
	// gate (front, per flip)
	uint64_t flips      = 0;
	uint64_t lean_flips = 0;
	uint64_t enters     = 0;
	uint64_t exits      = 0;
	// front decisions while lean
	uint64_t draws_kept         = 0;
	uint64_t draws_dropped      = 0;
	uint64_t dispatches_kept    = 0;
	uint64_t dispatches_dropped = 0;
	uint64_t passes_kept        = 0;
	uint64_t passes_skipped     = 0;
	uint64_t cs_unknown         = 0;
	// resolver: ops executed while lean (the fences, labels and waits that still run)
	uint64_t eop                 = 0;
	uint64_t release_mem         = 0;
	uint64_t event_write         = 0;
	uint64_t write_data          = 0;
	uint64_t dma                 = 0;
	uint64_t waits               = 0;
	uint64_t waits_suspended     = 0;
	uint64_t flips_executed      = 0;
	uint64_t draws_executed      = 0;
	uint64_t dispatches_executed = 0;
	// lean exit settle (resolver)
	uint64_t settle_sweeps = 0;
	uint64_t settle_images = 0;
	uint64_t settle_bytes  = 0;
	uint64_t settle_reads  = 0; // refused reads published
	// buffer settle (cache/settleBufferBytes.h)
	uint64_t settle_buffer_pages  = 0; // refused pages the sweeps looked at
	uint64_t settle_buffer_drops  = 0; // pages whose GPU-dirty marks went (CPU-owned)
	uint64_t settle_buffer_bytes  = 0; // those marks' bytes
	uint64_t settle_buffer_queued = 0; // stuck GPU-owned pages queued for an eager readback
	uint64_t settle_buffer_copies =
	    0; // of them issued (copied, published when the recording completes)
};

[[nodiscard]] inline const char* PhaseName(Phase p) noexcept {
	switch (p) {
		case Phase::Off: return "off";
		case Phase::Arming: return "arming";
		case Phase::Lean: return "lean";
	}
	return "?";
}

// "MovieLean <label>: ..." (no newline).
inline int FormatLine(char* out, size_t cap, const char* label, const MovieWord& movie, Phase phase,
                      const Counters& c) {
	const double lf = c.lean_flips != 0 ? static_cast<double>(c.lean_flips) : 1.0;
	return std::snprintf(
	    out, cap,
	    "MovieLean %s: movie %s %ux%u (%s), flips %" PRIu64 " lean %" PRIu64 " enter %" PRIu64
	    " exit %" PRIu64 " | draws kept %" PRIu64 " dropped %" PRIu64
	    " (%.1f / %.1f per lean flip) | dispatches kept %" PRIu64 " dropped %" PRIu64
	    " (%.1f / %.1f) unknown %" PRIu64 " | passes kept %" PRIu64 " skipped %" PRIu64
	    " | while lean: labels eop %" PRIu64 " release_mem %" PRIu64 " event_write %" PRIu64
	    " write_data %" PRIu64 " dma %" PRIu64 ", waits %" PRIu64 " (suspended %" PRIu64
	    "), flips %" PRIu64 ", draws run %" PRIu64 " dispatches run %" PRIu64
	    " | settle sweeps %" PRIu64 " released %" PRIu64 " images (%" PRIu64
	    " KiB), published %" PRIu64 " reads | buffers: refused pages %" PRIu64 ", dropped %" PRIu64
	    " (%" PRIu64 " KiB), queued %" PRIu64 ", copied %" PRIu64,
	    label, movie.active ? "on" : "off", movie.width, movie.height, PhaseName(phase), c.flips,
	    c.lean_flips, c.enters, c.exits, c.draws_kept, c.draws_dropped,
	    static_cast<double>(c.draws_kept) / lf, static_cast<double>(c.draws_dropped) / lf,
	    c.dispatches_kept, c.dispatches_dropped, static_cast<double>(c.dispatches_kept) / lf,
	    static_cast<double>(c.dispatches_dropped) / lf, c.cs_unknown, c.passes_kept,
	    c.passes_skipped, c.eop, c.release_mem, c.event_write, c.write_data, c.dma, c.waits,
	    c.waits_suspended, c.flips_executed, c.draws_executed, c.dispatches_executed,
	    c.settle_sweeps, c.settle_images, c.settle_bytes >> 10u, c.settle_reads,
	    c.settle_buffer_pages, c.settle_buffer_drops, c.settle_buffer_bytes >> 10u,
	    c.settle_buffer_queued, c.settle_buffer_copies);
}

// ---- process glue (movieLean.cpp) ----
// The resolver's op classes counted while lean.
enum class ResolverOp : uint8_t {
	EndOfPipe,
	ReleaseMem,
	EventWrite,
	WriteData,
	Dma,
	Wait,
	WaitSuspended,
	Flip,
	Draw,
	Dispatch,
	Other,
};

// KYTY_MOVIE_LEAN set to 1 or 2 and armed (cheap after the first call).
[[nodiscard]] bool Configured();
// Lean now (one relaxed load while off; the front's last flip must be under a second old).
[[nodiscard]] bool Active();
// The graphics front parsed a FLIP packet (real fronts only: not the prefetch or reference front).
void OnFrontFlip();
// A program prepared from the guest shader at `address` got `hash` (shader.cpp GetShaderParams).
void NoteShader(uint64_t address, uint64_t hash) noexcept;
// The hash of the last program prepared from `address`, 0 when none is known.
[[nodiscard]] uint64_t HashAt(uint64_t address) noexcept;
// Front decisions while Active(): true = drop. `real_front` false (the prefetch or reference front,
// which parse the same packets again): the same decision, not counted or traced.
[[nodiscard]] bool DropDraw(const HW::Context& ctx, const HW::Shader& shaders, bool async_queue,
                            bool real_front);
[[nodiscard]] bool DropDispatch(const HW::Shader& shaders, uint32_t x, uint32_t y, uint32_t z,
                                bool indirect, bool async_queue, bool real_front);
// The resolver executed an op of this class while Active().
void NoteResolverOp(ResolverOp op) noexcept;
// Lean exit settle (resolver, GPU thread, at a flip): true once per sweep the front asked for since
// the last call.
[[nodiscard]] bool SettleDue() noexcept;
// The sweep's result (TextureCache::ReleaseSupersededGpuOwnership, reads published), for the 10 s
// line.
void NoteSettle(uint64_t images, uint64_t bytes, uint64_t reads) noexcept;
// The buffer settle's part of a sweep (BufferCache::SettleRefusedPages); `copies_total`: eager
// readbacks it issued so far.
void NoteSettleBuffers(uint64_t pages, uint64_t drops, uint64_t drop_bytes, uint64_t queued,
                       uint64_t copies_total) noexcept;
// KYTY_MOVIE_LEAN_SETTLE_BUFFERS (0 when the mode is off).
[[nodiscard]] uint32_t SettleBuffersMode() noexcept;
// Refused reads are noted (one relaxed load): KYTY_MOVIE_LEAN_SETTLE_READS=1 after the first lean
// exit, or the buffer settle on from the first lean entry (the pages refused while lean are the
// first sweep's).
[[nodiscard]] bool SettleArmed() noexcept;
// A certificate read refused for buffer GPU-dirty bytes / a pending publication (commit, GPU
// thread).
void NoteUncleanRead(uint64_t begin, uint64_t size) noexcept;
// The sweep (GPU thread): every noted read, then the set is empty.
void TakeUncleanReads(void (*fn)(uint64_t begin, uint64_t size, void* user), void* user) noexcept;

} // namespace Libs::Graphics::MovieLean

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_MOVIELEAN_H_
