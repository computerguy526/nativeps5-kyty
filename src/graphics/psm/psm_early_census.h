#ifndef KYTY_GRAPHICS_PSM_EARLY_CENSUS_H_
#define KYTY_GRAPHICS_PSM_EARLY_CENSUS_H_

// NPS5_PSM_EARLY_CENSUS=1 (diagnosis, default off): how many draws of a frame could use early depth/stencil tests if a kill-enabled
// pixel program (a program with a discard) that samples bindless textures declared [[early_fragment_tests]] in the draws where that is
// exact: draws that write neither depth nor stencil (a discarded fragment then writes nothing, so testing first changes nothing; the
// bindless feedback of a fragment that fails the depth test is not recorded, as in FEEDBACK_EARLY=1). A draw that writes depth or
// stencil must stay late (the discard decides what the test may write), and so must one with alpha-to-coverage. FEEDBACK_EARLY=1
// already covers programs without a discard. wolvdiag 12-23 microbench (M4 Pro and M6, 8 layers, EQUAL after a prepass): discard + store
// ~7.8 layers shaded, early + discard + store 1.04-1.07. The census counts draws per class a frame (perf line) and, with
// NPS5_PSM_DRAW_APART_TS=1 (every encoder of a GPU_TS capture frame is one draw), names the class in the encoder label (" ec=<name>") so the
// GPU time of each class can be summed from the capture's `enc` lines. Pure: tests/psm/psm_early_census_test.cpp.

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <string>

namespace Libs::Graphics::Psm::EarlyCensus {

enum class Class : uint8_t {
	NoPixel = 0,      // no pixel stage
	NoDepth,          // no depth/stencil buffer bound: nothing to test
	GuestEarly,       // the program declares early tests already
	NoFeedback,       // no bindless sample: no store of ours (Metal tests early unless the guest writes memory)
	NoKill,           // bindless feedback but no discard: FEEDBACK_EARLY=1
	KillDepthExport,  // discard + a depth export: stays late
	KillDepthWrite,   // discard, the draw writes depth: stays late
	KillStencilWrite, // discard, the draw writes stencil: stays late
	KillCoverage,     // discard, alpha-to-coverage: stays late
	Eligible,         // discard + bindless feedback, no depth or stencil write: FEEDBACK_EARLY=2 candidate
	Count
};

[[nodiscard]] constexpr const char* Name(Class c) {
	constexpr const char* names[] = {"no-pixel", "no-depth", "guest-early", "no-feedback", "no-kill", "kill-depth-export",
	                                 "kill-depth-write", "kill-stencil-write", "kill-coverage", "eligible"};
	return static_cast<uint32_t>(c) < static_cast<uint32_t>(Class::Count) ? names[static_cast<uint32_t>(c)] : "?";
}

struct Draw {
	bool has_pixel = false, depth_bound = false;
	bool early_tests = false, uses_bindless = false, has_discard = false, writes_depth_export = false;
	bool depth_write = false, stencil_write = false, alpha_to_coverage = false;
	// FEEDBACK_EARLY=2 only (the census does not split them out): the encoder clears depth / stencil in the draw (psm_pass.h
	// ActivePass::*_clear_in_draw; reserved, always false today), and the GPU counts samples that pass the tests for an occlusion
	// query (a Metal visibility result; psm answers the guest's ZPASS_DONE queries without the GPU, so nothing counts today). With
	// early tests a fragment that passes them and then discards is counted (late: it is not), so either keeps the draw late.
	bool clear_in_draw = false, gpu_occlusion_counter = false;
};

[[nodiscard]] constexpr Class Classify(const Draw& d) {
	if (!d.has_pixel) return Class::NoPixel;
	if (!d.depth_bound) return Class::NoDepth;
	if (d.early_tests) return Class::GuestEarly;
	if (!d.uses_bindless) return Class::NoFeedback;
	if (!d.has_discard) return Class::NoKill;
	if (d.writes_depth_export) return Class::KillDepthExport;
	if (d.depth_write) return Class::KillDepthWrite;
	if (d.stencil_write) return Class::KillStencilWrite;
	if (d.alpha_to_coverage) return Class::KillCoverage;
	return Class::Eligible;
}

// NPS5_PSM_FEEDBACK_EARLY=2: this draw takes its pixel program's ShaderFlagKillEarly variant. Exact: a draw that writes neither depth
// nor stencil leaves the same colours whether the tests run before or after the discard (same program, same inputs, only fragments
// that fail the tests are not run, and those write nothing in either order); the one side effect that differs is our own bindless
// feedback of fragments that fail the tests (not recorded: as =1, as a feedback-free program). The SPIR-V side
// (psm_feedback_early.h KillEarlyOk) leaves a program with other writes or a depth / mask export as it is.
[[nodiscard]] constexpr bool TakesKillEarly(const Draw& d) {
	return Classify(d) == Class::Eligible && !d.clear_in_draw && !d.gpu_occlusion_counter;
}

// FEEDBACK_EARLY=2 draws a frame (perf line): eligible ones that took the variant, waited for it (its pipeline not built yet: drawn
// with the plain one), were in an off window of NPS5_PSM_FEEDBACK_EARLY_TURNS, or kept the plain program because the converter found
// the variant not eligible (KillEarlyOk: other writes, an export).
enum class Took : uint8_t { Early = 0, Pending, TurnOff, Kept, Count };
class Applied {
public:
	void Note(Took t) { n_[static_cast<size_t>(t)].fetch_add(1, std::memory_order_relaxed); }
	[[nodiscard]] std::string Take(double frames) {
		char out[160];
		const auto e = n_[0].exchange(0), p = n_[1].exchange(0), o = n_[2].exchange(0), k = n_[3].exchange(0);
		std::snprintf(out, sizeof(out), "early %.1f, pending %.1f, turn-off %.1f, kept %.1f", static_cast<double>(e) / frames,
		              static_cast<double>(p) / frames, static_cast<double>(o) / frames, static_cast<double>(k) / frames);
		return out;
	}

private:
	std::array<std::atomic<uint64_t>, static_cast<size_t>(Took::Count)> n_ {};
};
inline Applied& TheApplied() {
	static Applied applied;
	return applied;
}

class Counters {
public:
	void Note(Class c) { n_[static_cast<size_t>(c)].fetch_add(1, std::memory_order_relaxed); }
	// "class draws/frame ..." of the nonzero classes, and a reset.
	[[nodiscard]] std::string Take(double frames) {
		std::string out;
		char        one[96];
		for (size_t i = 0; i < n_.size(); i++) {
			const uint64_t n = n_[i].exchange(0);
			if (n == 0) continue;
			std::snprintf(one, sizeof(one), "%s%s %.1f", out.empty() ? "" : ", ", Name(static_cast<Class>(i)), static_cast<double>(n) / frames);
			out += one;
		}
		return out;
	}

private:
	std::array<std::atomic<uint64_t>, static_cast<size_t>(Class::Count)> n_ {};
};

inline Counters& The() {
	static Counters counters;
	return counters;
}

} // namespace Libs::Graphics::Psm::EarlyCensus

#endif // KYTY_GRAPHICS_PSM_EARLY_CENSUS_H_
