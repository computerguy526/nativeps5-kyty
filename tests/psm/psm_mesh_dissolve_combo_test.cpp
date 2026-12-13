// Focused unit tests for v2rc3-mesh dissolve + mesh bypass + mesh dissolve + records:
//   1. OFF = UNCHANGED golden defaults when all new env words are unset
//   2. COMBINATION of playtest words (MESH_BYPASS=2 DISSOLVE_STRIDE=4 ALWAYS=1 TAIL=1):
//      bypass enter/extend/exit, tail kept-count continuity across bypass transitions, CPU vs GPU parity
//   3. Edge cases: 0 instances, below/at/above 8192, huge counts, strides 1..8,
//      tail budgets 0/1/3000, malformed env values.
// Pure C++20, CPU only (builds and runs directly under tests/psm/run.sh).

#include "graphics/psm/psm_dissolve.h"
#include "graphics/psm/psm_mesh_bypass.h"
#include "graphics/psm/psm_mesh_dissolve.h"
#include "graphics/psm/psm_records.h"
#include "psm_test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

using namespace Libs::Graphics::Psm;

namespace {

constexpr Dissolve::Draw MakeDraw(uint32_t instances, uint32_t count = 1) {
	return {Dissolve::Vertex, Dissolve::Pixel, 1280, 720, 115, 1, 7, 1, count, instances,
	        true, 4, 0, 1, true, true, false, 3, false};
}

MeshBypassInfo MatchingBypassInfo(bool dissolve_on = true) {
	MeshBypassInfo info;
	info.dissolve_on   = dissolve_on;
	info.vertex_hash   = Dissolve::Vertex;
	info.dissolve_hash = Dissolve::Vertex;
	info.point_list    = true;
	info.blend_enable  = true;
	info.blend_bypass  = false;
	info.color_mask    = 1u;
	info.layers        = 1u;
	info.depth_bound   = true;
	info.depth_clear   = false;
	info.stencil_clear = false;
	info.stencil_write = false;
	return info;
}

void CheckCpuGpuParity(uint32_t n, uint32_t base, uint32_t count, const Dissolve::Decision& decision,
                       bool empty_groups = false) {
	const auto draw    = MakeDraw(n, count);
	const bool matches = !empty_groups && Dissolve::Matches(draw, decision.tail_budget);
	const auto cpu_dec = matches ? decision : Dissolve::Decision {};

	std::vector<uint32_t> cpu_ids;
	if (!empty_groups) {
		cpu_dec.IssueRanges(n, [&](uint32_t offset, uint32_t length) {
			for (uint32_t i = 0; i < length; ++i) {
				cpu_ids.push_back(base + offset + i);
			}
		});
	}

	std::array<uint32_t, 36> src {empty_groups ? 0u : (n ? 1u : 0u), n, 1, 0, count, 17, base, 4, 0x50, 0x19};
	for (size_t i = 10; i < src.size(); ++i) {
		src[i] = static_cast<uint32_t>(100 + i);
	}

	const auto            selection = MeshDissolve::Select(decision);
	std::vector<uint32_t> gpu_ids;
	for (uint32_t i = 0; i < selection.runs; ++i) {
		auto dst = src;
		if (selection.reduced) {
			dst.fill(0);
			MeshDissolve::Record(src.data(), dst.data(), {decision.stride, Dissolve::Minimum(decision.tail_budget)},
			                     selection.first + i, decision.tail_budget != 0);
		}
		for (size_t k = 0; k < src.size(); ++k) {
			if (k != 1 && k != 6) {
				PSM_EQ(dst[k], src[k]);
			}
		}
		if (dst[0] != 0) {
			for (uint32_t j = 0; j < dst[1]; ++j) {
				gpu_ids.push_back(dst[6] + j);
			}
		}
	}
	PSM_CHECK(cpu_ids == gpu_ids);
}

} // namespace

// 1. OFF = UNCHANGED: pin every default output as a golden value with all migrated words unset.
PSM_TEST(off_defaults_unchanged_golden) {
	// Ensure clean unset environment before reading static Config()/Enabled() caches.
	for (const char* name:
	     {"NPS5_PSM_DISSOLVE", "NPS5_PSM_DISSOLVE_LOWRES", "NPS5_PSM_DISSOLVE_MS", "NPS5_PSM_DISSOLVE_STRIDE",
	      "NPS5_PSM_DISSOLVE_SKIP", "NPS5_PSM_DISSOLVE_PASSES", "NPS5_PSM_DISSOLVE_ALWAYS", "NPS5_PSM_DISSOLVE_TAIL",
	      "NPS5_PSM_DISSOLVE_TAIL_BUDGET", "NPS5_PSM_MESH_DISSOLVE", "NPS5_PSM_MESH_BYPASS"}) {
		unsetenv(name);
	}

	// Dissolve golden defaults.
	PSM_CHECK(Dissolve::Threshold(nullptr, nullptr) == 0.0);
	PSM_EQ(Dissolve::MinInstances, 8192u);
	PSM_EQ(Dissolve::DefaultTailBudget, 3000u);
	PSM_EQ(Dissolve::TailBudget(nullptr, nullptr), 0u);
	PSM_EQ(Dissolve::Minimum(0), 8192u);

	const auto selected = Dissolve::Select(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
	PSM_CHECK(selected.ms == 0.0);
	PSM_EQ(selected.divisor, 0u);
	PSM_EQ(selected.stride, 1u);
	PSM_EQ(selected.skip, 1u);
	PSM_EQ(selected.passes, 2u);
	PSM_CHECK(!selected.always);
	PSM_EQ(selected.tail_budget, 0u);

	const auto& cfg = Dissolve::Config();
	PSM_CHECK(cfg.ms == 0.0 && cfg.divisor == 0u && cfg.stride == 1u && cfg.skip == 1u && cfg.passes == 2u &&
	          !cfg.always && cfg.tail_budget == 0u);

	// Governor with default options never caps, skips, strides, or scales regardless of GPU time.
	Dissolve::Governor gov(cfg);
	for (uint64_t f = 0; f < 20; ++f) {
		const auto dec = gov.Plan(f, f + 1, 1);
		PSM_CHECK(!dec.cap && !dec.engaged && dec.ms == 0.0 && dec.divisor == 0u && dec.stride == 1u && !dec.skip &&
		          dec.tail_budget == 0u);
		gov.Complete({f, f + 1, dec.cap, dec.divisor, dec.stride}, 120.0);
	}

	// Default Decision / IssueDissolve counts: 0 -> 0 calls, N > 0 -> single full range (0, N).
	const Dissolve::Decision off_dec {};
	uint32_t                 zero_calls = 0;
	PSM_EQ(off_dec.Instances(0), 0u);
	off_dec.IssueRanges(0, [&](uint32_t, uint32_t) { ++zero_calls; });
	PSM_EQ(zero_calls, 0u);
	for (uint32_t n: {1u, 16u, 2999u, 3000u, 3001u, 8191u, 8192u, 8193u, 16894u, 65535u}) {
		PSM_EQ(off_dec.Instances(n), n);
		uint32_t calls = 0;
		off_dec.IssueRanges(n, [&](uint32_t start, uint32_t count) {
			PSM_EQ(start, 0u);
			PSM_EQ(count, n);
			++calls;
		});
		PSM_EQ(calls, 1u);
	}

	// Low-res helpers with divisor=0 are identity.
	PSM_EQ(Dissolve::Reduced(1280, 0), size_t {1280});
	PSM_EQ(Dissolve::Reduced(720, 0), size_t {720});
	const auto span = Dissolve::ReduceSpan(13, 57, 0);
	PSM_EQ(span.origin, size_t {13});
	PSM_EQ(span.length, size_t {57});

	// MeshBypass golden defaults.
	PSM_CHECK(ParseMeshBypass(nullptr) == MeshBypassMode::Off);
	PSM_CHECK(!MeshBypassMatches(MeshBypassMode::Off, MatchingBypassInfo(true)));
	PSM_CHECK(!MeshBypassMatches(MeshBypassMode::Off, MatchingBypassInfo(false)));
	MeshDissolveGate gate;
	PSM_EQ(MeshDissolveGate::DefaultHoldFrames, 60u);
	PSM_CHECK(!gate.ShouldBypass(0));
	PSM_CHECK(!gate.ShouldBypass(1000));
	PSM_EQ(gate.Triggers(), 0u);
	PSM_EQ(gate.BypassUntil(), 0u);

	// MeshDissolve golden defaults.
	PSM_CHECK(!MeshDissolve::Enabled());
	const auto sel = MeshDissolve::Select(off_dec);
	PSM_CHECK(!sel.reduced);
	PSM_EQ(sel.first, 0u);
	PSM_EQ(sel.runs, 1u);
	const MeshDissolve::Params p {1u};
	PSM_EQ(p.minimum, 8192u);
	PSM_EQ(p.bins, 16u);

	// Records golden defaults.
	PSM_EQ(Records::HoldDefault, 300u);
	PSM_EQ(Records::HoldLeast, 32u);
	PSM_EQ(Records::HoldLead, 10u);
	PSM_EQ(Records::HoldFrames(nullptr), 300u);
	PSM_EQ(Records::Start::Pause, uint64_t {2'000'000'000});
	const auto hold = Records::HoldAt(100, 0, 0, Records::HoldDefault);
	PSM_CHECK(!hold.waits && hold.converts);
}

// 2a. COMBINATION (playtest words): bypass window enter / extend / exit / re-enter across frames.
PSM_TEST(playtest_combo_options_and_bypass_window) {
	// Playtest config: MESH_BYPASS=2 DISSOLVE_STRIDE=4 ALWAYS=1 TAIL=1
	const auto opt = Dissolve::Select(nullptr, nullptr, nullptr, "4", nullptr, nullptr, "1", "1", nullptr);
	PSM_CHECK(opt.ms == 12.0);
	PSM_EQ(opt.divisor, 0u);
	PSM_EQ(opt.stride, 4u);
	PSM_EQ(opt.skip, 1u);
	PSM_EQ(opt.passes, 2u);
	PSM_CHECK(opt.always);
	PSM_EQ(opt.tail_budget, 3000u);
	PSM_EQ(Dissolve::Minimum(opt.tail_budget), 3001u);

	const auto bypass = ParseMeshBypass("2");
	PSM_CHECK(bypass == MeshBypassMode::Demand);
	PSM_CHECK(MeshBypassMatches(bypass, MatchingBypassInfo(opt.ms > 0)));

	// Simulate Mode4ProbeHarvest + direct_dissolve_frame + 2-frame GPU probe latency with default 60-frame hold.
	MeshDissolveGate   gate; // DefaultHoldFrames == 60
	Dissolve::Governor gov(opt);
	uint64_t           direct_dissolve_frame = 0; // frame + 1, matching Mode4::direct_dissolve_frame
	struct Probe {
		uint64_t ready_frame;
		uint32_t groups;
		uint32_t instances;
	};
	std::vector<Probe> inflight;

	const auto harvest = [&](uint64_t frame) {
		if (direct_dissolve_frame != 0) {
			gate.NoteDirectDissolve(direct_dissolve_frame - 1u);
		}
		for (auto it = inflight.begin(); it != inflight.end();) {
			if (it->ready_frame <= frame) {
				gate.NoteGpuResult(it->groups, it->instances, frame);
				it = inflight.erase(it);
			} else {
				++it;
			}
		}
	};

	// Phase 1: 50 quiet frames (n=0) -> stays on GPU, zero triggers.
	for (uint64_t f = 0; f < 50; ++f) {
		harvest(f);
		PSM_CHECK(!gate.ShouldBypass(f));
		inflight.push_back({f + 2, 0, 0});
	}
	PSM_EQ(gate.Triggers(), 0u);

	// Phase 2: Burst starts at frame 50 (n=16894). Frames 50..51 run on GPU while probe is in flight;
	// frame 52 harvests frame 50's non-empty GPU probe and enters the 60-frame bypass window [52, 112).
	for (uint64_t f = 50; f < 52; ++f) {
		harvest(f);
		PSM_CHECK(!gate.ShouldBypass(f));
		inflight.push_back({f + 2, 1, 16894});
	}
	harvest(52);
	PSM_CHECK(gate.ShouldBypass(52));
	PSM_EQ(gate.Triggers(), 1u);
	PSM_EQ(gate.BypassUntil(), 112u);

	// Phase 3: Active debris above tail_budget (n >= 3001) for frames 52..150 (> 60 frames).
	// Each direct dissolve draw extends bypass_until to f + 60, keeping bypass active with Triggers()==1.
	for (uint64_t f = 52; f <= 150; ++f) {
		if (f > 52) harvest(f);
		PSM_CHECK(gate.ShouldBypass(f));
		const uint32_t n = static_cast<uint32_t>(16894 - (f - 52) * 140);
		PSM_CHECK(n >= 3001u);
		PSM_CHECK(Dissolve::Matches(MakeDraw(n), opt.tail_budget));
		const auto dec = gov.Plan(f, f + 1, 1);
		PSM_EQ(dec.stride, 4u);
		PSM_EQ(dec.tail_budget, 3000u);
		direct_dissolve_frame = f + 1u;
	}
	PSM_EQ(gate.Triggers(), 1u);
	harvest(151);
	PSM_EQ(gate.BypassUntil(), 210u); // extended by frame 150 -> 150 + 60

	// Phase 4: Debris falls below tail_budget (n <= 3000) from frame 151 onward (no direct_dissolve_frame update).
	// Bypass stays active through frame 209, then exits at frame 210 even though debris (n=1200) remains.
	for (uint64_t f = 151; f < 210; ++f) {
		if (f > 151) harvest(f);
		PSM_CHECK(gate.ShouldBypass(f));
		const uint32_t n = 2000;
		PSM_CHECK(!Dissolve::Matches(MakeDraw(n), opt.tail_budget));
	}
	harvest(210);
	PSM_CHECK(!gate.ShouldBypass(210)); // 60-frame window ended while debris remains

	// Frame 210 & 211 run on GPU with remaining debris (n=1200); probe completes at frame 212 -> re-enters bypass.
	inflight.push_back({212, 1, 1200});
	harvest(211);
	PSM_CHECK(!gate.ShouldBypass(211));
	inflight.push_back({213, 1, 1100});
	harvest(212);
	PSM_CHECK(gate.ShouldBypass(212));
	PSM_EQ(gate.Triggers(), 2u);
	PSM_EQ(gate.BypassUntil(), 272u);

	// Phase 5: Frame 213 harvests frame 211's in-flight probe (extending BypassUntil to 273 without a new trigger).
	// Debris finishes (n=0); window expires cleanly at frame 273 and stays on GPU afterward.
	harvest(213);
	PSM_CHECK(gate.ShouldBypass(213));
	PSM_EQ(gate.Triggers(), 2u);
	PSM_EQ(gate.BypassUntil(), 273u);
	for (uint64_t f = 214; f < 274; ++f) {
		harvest(f);
		if (f < 273) {
			PSM_CHECK(gate.ShouldBypass(f));
		} else {
			PSM_CHECK(!gate.ShouldBypass(f));
			inflight.push_back({f + 2, 0, 0});
		}
	}
	for (uint64_t f = 274; f < 340; ++f) {
		harvest(f);
		PSM_CHECK(!gate.ShouldBypass(f));
		inflight.push_back({f + 2, 0, 0});
	}
	PSM_EQ(gate.Triggers(), 2u);
}

// 2b. COMBINATION: tail kept-count continuity during bypass transitions (no jumps when 60-frame window ends
// while debris remains) + negative control with TAIL=0 showing the legacy jump at 8192 -> 8191.
PSM_TEST(playtest_combo_tail_continuity_across_bypass_transitions) {
	// Build a full debris lifecycle: ramp up 0 -> 20000, hold, decay 20000 -> 0 with slow tail (< 3000 for 150 frames
	// so the 60-frame bypass window expires multiple times while debris still remains).
	std::vector<uint32_t> counts;
	for (int i = 0; i < 10; ++i) counts.push_back(0);
	for (uint32_t n = 500; n <= 20000; n += 500) counts.push_back(n);
	const size_t decay_start = counts.size();
	for (int n = 20000; n >= 3100; n -= 50) counts.push_back(static_cast<uint32_t>(n));
	for (int n = 3090; n >= 0; n -= 20) counts.push_back(static_cast<uint32_t>(n));
	counts.push_back(0);

	auto simulate = [&](bool tail_on, uint32_t& exits_with_debris, uint32_t& max_upward_jump_in_decay) {
		const auto opt = Dissolve::Select(nullptr, nullptr, nullptr, "4", nullptr, nullptr, "1", tail_on ? "1" : "0", nullptr);
		MeshDissolveGate   gate; // 60-frame window
		Dissolve::Governor gov(opt);
		uint64_t           direct_dissolve_frame = 0;
		struct Probe {
			uint64_t ready;
			uint32_t groups;
			uint32_t instances;
		};
		std::vector<Probe>    probes;
		std::vector<uint32_t> kept_seq;
		bool                  prev_bypass = false;
		exits_with_debris                 = 0;
		max_upward_jump_in_decay          = 0;

		for (size_t f = 0; f < counts.size(); ++f) {
			if (direct_dissolve_frame != 0) {
				gate.NoteDirectDissolve(direct_dissolve_frame - 1u);
			}
			for (auto it = probes.begin(); it != probes.end();) {
				if (it->ready <= f) {
					gate.NoteGpuResult(it->groups, it->instances, f);
					it = probes.erase(it);
				} else {
					++it;
				}
			}

			const uint32_t n      = counts[f];
			const bool     bypass = gate.ShouldBypass(f);
			if (prev_bypass && !bypass && n > 0) {
				exits_with_debris++;
			}
			prev_bypass = bypass;

			uint32_t kept = n;
			if (!bypass) {
				// GPU Mode 4 path: draws all n instances and probes the converted record.
				probes.push_back({f + 2, n > 0 ? 1u : 0u, n});
			} else {
				// CPU bypass path: Dissolve governor applies if Matches(draw, tail_budget).
				const bool matches = Dissolve::Matches(MakeDraw(n), opt.tail_budget);
				if (matches) {
					direct_dissolve_frame = f + 1u;
					const auto dec        = gov.Plan(f, f + 1, 1);
					kept                  = dec.Instances(n);
				}
			}

			if (f > decay_start) {
				const uint32_t prev_kept = kept_seq.back();
				if (kept > prev_kept) {
					max_upward_jump_in_decay = std::max(max_upward_jump_in_decay, kept - prev_kept);
				}
				if (tail_on) {
					// Strictly non-increasing and never drops faster than raw instance decay.
					PSM_CHECK(kept <= prev_kept);
					PSM_CHECK(prev_kept - kept <= counts[f - 1] - n);
					// Below tail budget, kept == n identically on BOTH CPU bypass and GPU paths.
					if (n <= opt.tail_budget) {
						PSM_EQ(kept, n);
					}
				}
			}
			kept_seq.push_back(kept);
		}
		return kept_seq;
	};

	uint32_t tail_exits = 0, tail_jump = 0;
	const auto tail_kept = simulate(true, tail_exits, tail_jump);
	PSM_CHECK(tail_exits >= 2u); // 60-frame window actually expired while debris remained
	PSM_EQ(tail_jump, 0u);       // zero upward jumps across all transitions
	PSM_EQ(tail_kept.back(), 0u);

	// Negative control: with TAIL=0, dropping across 8192 -> 8191 causes a ~4x upward jump (2048 -> 8150+).
	uint32_t legacy_exits = 0, legacy_jump = 0;
	(void)simulate(false, legacy_exits, legacy_jump);
	PSM_CHECK(legacy_jump > 6000u);
}

// 2c. COMBINATION: CPU vs GPU selection parity under playtest config and all reduction modes.
PSM_TEST(playtest_combo_cpu_vs_gpu_selection_parity) {
	const auto playtest_opt = Dissolve::Select(nullptr, nullptr, nullptr, "4", nullptr, nullptr, "1", "1", nullptr);
	Dissolve::Governor gov(playtest_opt);
	const auto         playtest_dec = gov.Plan(1, 1, 1);
	PSM_EQ(playtest_dec.stride, 4u);
	PSM_EQ(playtest_dec.tail_budget, 3000u);

	const uint32_t test_counts[] = {0u,     1u,     15u,    16u,    17u,    2999u,  3000u,  3001u,
	                                8191u,  8192u,  8193u,  11999u, 12000u, 12001u, 16894u, 32768u,
	                                65535u};
	for (uint32_t base: {0u, 17u, UINT32_MAX - 100u}) {
		for (uint32_t n: test_counts) {
			CheckCpuGpuParity(n, base, 1, playtest_dec);
			CheckCpuGpuParity(n, base, 2, playtest_dec); // count != 1: no thinning on either path
			CheckCpuGpuParity(n, base, 1, playtest_dec, true); // groups == 0: empty on both paths
			CheckCpuGpuParity(n, base, 1, {});                 // off
			CheckCpuGpuParity(n, base, 1, {.cap = true});
			CheckCpuGpuParity(n, base, 1, {.stride = 4, .skip = true});
			CheckCpuGpuParity(n, base, 1, {.stride = 4, .skip = true, .tail_budget = 3000});
		}
	}
}

// 4a. Edge case: 0 instances everywhere.
PSM_TEST(edge_zero_instances) {
	PSM_CHECK(!Dissolve::Matches(MakeDraw(0), 0));
	PSM_CHECK(!Dissolve::Matches(MakeDraw(0), 3000));
	PSM_CHECK(!Dissolve::Matches(MakeDraw(0), 8192));

	for (uint32_t stride = 1; stride <= 8; ++stride) {
		for (uint32_t budget: {0u, 1u, 16u, 3000u, 8192u}) {
			PSM_EQ(Dissolve::StrideKept(0, stride, budget), 0u);
			const Dissolve::Decision d {false, true, 20.0, 0, stride, false, budget};
			PSM_EQ(d.Instances(0), 0u);
			uint32_t calls = 0;
			d.IssueRanges(0, [&](uint32_t, uint32_t) { ++calls; });
			PSM_EQ(calls, 0u);
		}
	}
	const Dissolve::Decision cap {true, true, 20.0, 0, 1, false, 0};
	PSM_EQ(cap.Instances(0), 0u);
	const Dissolve::Decision skip {false, true, 20.0, 0, 4, true, 3000};
	PSM_EQ(skip.Instances(0), 0u);

	// GPU record with 0 instances (both groups=0 and groups=1) stays 0 across all 17 slots.
	for (uint32_t groups: {0u, 1u}) {
		std::array<uint32_t, 36> src {groups, 0u, 1, 0, 1, 0, 55};
		for (bool tail: {false, true}) {
			for (uint32_t slot = 0; slot <= MeshDissolve::Bins; ++slot) {
				std::array<uint32_t, 36> dst {};
				MeshDissolve::Record(src.data(), dst.data(), {4u, Dissolve::Minimum(tail ? 3000u : 0u)}, slot, tail);
				PSM_EQ(dst[1], 0u);
				PSM_EQ(dst[6], 55u);
			}
		}
	}

	// Bypass gate ignores 0 instances (even if groups > 0).
	MeshDissolveGate gate;
	gate.NoteGpuResult(0, 0, 10);
	gate.NoteGpuResult(1, 0, 11);
	gate.NoteGpuResult(16, 0, 12);
	PSM_CHECK(!gate.ShouldBypass(12));
	PSM_EQ(gate.Triggers(), 0u);
}

// 4b. Edge case: below / at / above 8192 (legacy cutoff, tail=3000, tail=8192).
PSM_TEST(edge_around_8192) {
	// Legacy (tail_budget == 0): threshold is 8192.
	PSM_CHECK(!Dissolve::Matches(MakeDraw(8191), 0));
	PSM_CHECK(Dissolve::Matches(MakeDraw(8192), 0));
	PSM_CHECK(Dissolve::Matches(MakeDraw(8193), 0));

	const Dissolve::Decision cap_dec {true, true, 20.0, 0, 1, false, 0};
	PSM_EQ(cap_dec.Instances(8192), 4096u);
	PSM_EQ(cap_dec.Instances(8193), 4096u);

	// Legacy skip slot (slot 16) must draw sub-threshold (8191) and drop >= 8192.
	for (uint32_t n: {8191u, 8192u, 8193u}) {
		std::array<uint32_t, 36> src {1, n, 1, 0, 1, 0, 10}, dst {};
		MeshDissolve::Record(src.data(), dst.data(), {4u, Dissolve::Minimum(0)}, MeshDissolve::Bins, false);
		PSM_EQ(dst[1], n < 8192u ? n : 0u);
		CheckCpuGpuParity(n, 10, 1, {.stride = 4, .skip = true, .tail_budget = 0});
	}

	// Default tail (tail_budget == 3000): 8191, 8192, 8193 all match and sit smoothly on the 3000 plateau for stride=4,
	// while for stride=2 (knee=6000) they thin smoothly to ceil(n/2) = 4096, 4096, 4097.
	for (uint32_t n: {8191u, 8192u, 8193u}) {
		PSM_CHECK(Dissolve::Matches(MakeDraw(n), 3000));
		PSM_EQ(Dissolve::StrideKept(n, 4, 3000), 3000u);
		PSM_EQ(Dissolve::StrideKept(n, 2, 3000), (n + 1u) / 2u);
		CheckCpuGpuParity(n, 10, 1, {.stride = 4, .tail_budget = 3000});
		CheckCpuGpuParity(n, 10, 1, {.stride = 2, .tail_budget = 3000});
	}

	// Max tail budget (8192): Minimum(8192) == 8193 -> 8191 and 8192 do NOT match, 8193 DOES match (and keeps 8192).
	PSM_EQ(Dissolve::Minimum(8192), 8193u);
	PSM_CHECK(!Dissolve::Matches(MakeDraw(8191), 8192));
	PSM_CHECK(!Dissolve::Matches(MakeDraw(8192), 8192));
	PSM_CHECK(Dissolve::Matches(MakeDraw(8193), 8192));
	PSM_EQ(Dissolve::StrideKept(8193, 4, 8192), 8192u);
	CheckCpuGpuParity(8191, 10, 1, {.stride = 4, .tail_budget = 8192});
	CheckCpuGpuParity(8192, 10, 1, {.stride = 4, .tail_budget = 8192});
	CheckCpuGpuParity(8193, 10, 1, {.stride = 4, .tail_budget = 8192});
}

// 4c. Edge case: huge counts (no 32-bit overflow in Dissolve or Records::Fits).
PSM_TEST(edge_huge_counts) {
	const uint32_t huge[] = {65535u, 65536u, 1'000'000u, 100'000'000u, UINT32_MAX - 1u, UINT32_MAX};
	for (uint32_t stride = 1; stride <= 8; ++stride) {
		for (uint32_t budget: {0u, 3000u, 8192u}) {
			const Dissolve::Decision d {false, true, 20.0, 0, stride, false, budget};
			for (uint32_t n: huge) {
				const uint64_t expected_reg  = (uint64_t {n} + stride - 1u) / stride;
				const uint32_t expected_kept = stride == 1
				                                   ? n
				                                   : static_cast<uint32_t>(std::max<uint64_t>(expected_reg, budget));
				PSM_EQ(d.Instances(n), expected_kept);

				uint64_t sum = 0, last = 0;
				uint32_t calls = 0;
				d.IssueRanges(n, [&](uint32_t start, uint32_t count) {
					PSM_CHECK(count > 0);
					PSM_CHECK(start >= last);
					PSM_CHECK(uint64_t {start} + count <= n);
					last = uint64_t {start} + count;
					sum += count;
					++calls;
				});
				PSM_EQ(sum, uint64_t {expected_kept});
				PSM_EQ(calls, stride > 1 ? 16u : 1u);
			}
		}
	}

	// Records::Fits must reject huge counts and 32-bit first+count wrap-around.
	const auto entry = Records::EntryOf(true, 1024, Records::Enough, 1024);
	const uint32_t ok_rec[5]         = {512, 1, 512, 0, 0};
	const uint32_t over_elem[5]      = {513, 1, 512, 0, 0};
	const uint32_t wrap_first[5]     = {10, 1, UINT32_MAX - 5u, 0, 0};
	const uint32_t huge_inst[5]      = {1, 65537, 0, 0, 0};
	const uint32_t huge_total[5]     = {1024, 65536, 0, 0, 0}; // 67M > LeastTotal (262144)
	const uint32_t huge_verts[5]     = {UINT32_MAX, 1, 0, 0, 0};
	PSM_CHECK(Records::Fits(entry, ok_rec));
	PSM_CHECK(!Records::Fits(entry, over_elem));
	PSM_CHECK(!Records::Fits(entry, wrap_first));
	PSM_CHECK(!Records::Fits(entry, huge_inst));
	PSM_CHECK(!Records::Fits(entry, huge_total));
	PSM_CHECK(!Records::Fits(entry, huge_verts));
}

// 4d. Edge case: stride 1..8 (selection, governor scaled release floor, CPU vs GPU parity).
PSM_TEST(edge_strides_1_through_8) {
	// Stride "1" does NOT opt in; strides "2".."8" opt in with exact stride.
	const auto s1 = Dissolve::Select(nullptr, nullptr, "10", "1", nullptr, nullptr, nullptr, "1", nullptr);
	PSM_CHECK(s1.ms == 0.0 && s1.stride == 1u && s1.tail_budget == 0u);

	for (uint32_t s = 2; s <= 8; ++s) {
		char buf[2] = {static_cast<char>('0' + s), '\0'};
		const auto opt = Dissolve::Select(nullptr, nullptr, "10", buf, nullptr, "1", nullptr, "1", nullptr);
		PSM_CHECK(opt.ms == 10.0);
		PSM_EQ(opt.stride, s);
		PSM_EQ(opt.tail_budget, 3000u);

		// Governor scaled release floor is ms * 0.8 / s.
		Dissolve::Governor gov(opt);
		PSM_EQ(gov.Plan(0, 1, 1).stride, 1u);
		gov.Complete({0, 1, false, 0, 1}, 11.0); // arms (passes=1)
		const auto active = gov.Plan(1, 2, 1);
		PSM_CHECK(active.engaged && active.stride == s && active.tail_budget == 3000u);
		const double floor_ms = 10.0 * 0.8 / static_cast<double>(s);
		gov.Complete({1, 2, false, 0, s}, floor_ms + 0.05);
		PSM_EQ(gov.Plan(2, 3, 1).stride, s); // stays hot above scaled floor
		gov.Complete({2, 3, false, 0, s}, floor_ms - 0.05);
		PSM_EQ(gov.Plan(3, 4, 1).stride, 1u); // releases below scaled floor

		// CPU vs GPU parity at key boundaries (below/at/above budget, 8192, knee, 65535).
		const uint32_t knee = 3000u * s;
		for (uint32_t n: {0u, 3000u, 3001u, 8191u, 8192u, knee - 1u, knee, knee + 1u, 65535u}) {
			CheckCpuGpuParity(n, 23, 1, {.stride = s, .tail_budget = 0});
			CheckCpuGpuParity(n, 23, 1, {.stride = s, .tail_budget = 3000});
		}
	}

	// Direct Decision with stride=1 (no cap, no skip) acts as full passthrough on CPU and GPU.
	CheckCpuGpuParity(16894, 23, 1, {.stride = 1, .tail_budget = 0});
}

// 4e. Edge case: tail budget 0 / 1 / 3000 (parsing boundaries and direct arithmetic).
PSM_TEST(edge_tail_budgets_0_1_3000) {
	// Parsing: unset or non-"1" tail switch -> 0.
	PSM_EQ(Dissolve::TailBudget(nullptr, "0"), 0u);
	PSM_EQ(Dissolve::TailBudget(nullptr, "1"), 0u);
	PSM_EQ(Dissolve::TailBudget(nullptr, "3000"), 0u);
	PSM_EQ(Dissolve::TailBudget("0", "3000"), 0u);

	// Parsing with TAIL="1": < 16 (including 0, 1, 15) and > 8192 fall back to DefaultTailBudget (3000).
	PSM_EQ(Dissolve::TailBudget("1", nullptr), 3000u);
	PSM_EQ(Dissolve::TailBudget("1", "0"), 3000u);
	PSM_EQ(Dissolve::TailBudget("1", "1"), 3000u);
	PSM_EQ(Dissolve::TailBudget("1", "15"), 3000u);
	PSM_EQ(Dissolve::TailBudget("1", "16"), 16u);
	PSM_EQ(Dissolve::TailBudget("1", "3000"), 3000u);
	PSM_EQ(Dissolve::TailBudget("1", "8192"), 8192u);
	PSM_EQ(Dissolve::TailBudget("1", "8193"), 3000u);

	// Minimum(): 0 -> 8192 (legacy cutoff); non-zero -> budget + 1.
	PSM_EQ(Dissolve::Minimum(0), 8192u);
	PSM_EQ(Dissolve::Minimum(1), 2u);
	PSM_EQ(Dissolve::Minimum(16), 17u);
	PSM_EQ(Dissolve::Minimum(3000), 3001u);

	// Direct StrideKept & IssueRanges checks for budget 0, 1, 16, 3000.
	for (uint32_t budget: {0u, 1u, 16u, 3000u}) {
		const Dissolve::Decision d {false, true, 12.0, 0, 4, false, budget};
		for (uint32_t n: {0u, 1u, 2u, 3u, 4u, 15u, 16u, 17u, 64u, 2999u, 3000u, 3001u, 12000u, 16894u}) {
			const uint32_t reg  = n / 4u + (n % 4u != 0 ? 1u : 0u);
			const uint32_t want = reg >= budget ? reg : std::min(n, budget);
			PSM_EQ(d.Instances(n), want);

			uint32_t sum = 0, last = 0, calls = 0;
			d.IssueRanges(n, [&](uint32_t start, uint32_t count) {
				PSM_CHECK(count > 0 && start >= last && start + count <= n);
				last = start + count;
				sum += count;
				++calls;
			});
			PSM_EQ(sum, want);
			PSM_EQ(calls, std::min(16u, want));
		}
	}

	// Tail budget >= 16 guarantees CPU and GPU share identical bins==16 and match instance-for-instance.
	for (uint32_t budget: {16u, 3000u}) {
		for (uint32_t n: {0u, budget - 1u, budget, budget + 1u, budget * 4u - 1u, budget * 4u, budget * 4u + 1u}) {
			CheckCpuGpuParity(n, 0, 1, {.stride = 4, .tail_budget = budget});
		}
	}
}

// 4f. Edge case: malformed env values across Dissolve, MeshBypass, and Records.
PSM_TEST(edge_malformed_env_values) {
	// Dissolve::Threshold malformed values.
	const char* const bad_en_list[] = {nullptr, "", "0", "2", "-1", "true", "yes", "1 ", " 1", "01", "1x"};
	for (const char* bad_en: bad_en_list) {
		PSM_CHECK(Dissolve::Threshold(bad_en, "10") == 0.0);
	}
	for (const char* bad_ms: {"0", "-0", "-5", "12ms", "12 ", "abc", "nan", "NaN", "inf", "-inf", "1e309"}) {
		PSM_CHECK(Dissolve::Threshold("1", bad_ms) == 0.0);
	}

	// Dissolve::Select malformed values never opt in and always fall back safely.
	const char* const bad_lr_list[] = {nullptr, "", "0", "1", "3", "5", "8", "-2", "2x", " 2", "2 ", "two"};
	for (const char* bad_lr: bad_lr_list) {
		PSM_EQ(Dissolve::Select(nullptr, bad_lr, nullptr).divisor, 0u);
	}
	const char* const bad_stride_list[] = {nullptr, "", "0", "1", "9", "16", "-4", "4x", " 4", "4 ", "04", "abc"};
	for (const char* bad_stride: bad_stride_list) {
		const auto o = Dissolve::Select(nullptr, nullptr, nullptr, bad_stride);
		PSM_EQ(o.stride, 1u);
		PSM_CHECK(o.ms == 0.0);
	}
	const char* const bad_skip_list[] = {nullptr, "", "0", "1", "4", "9", "-2", "2x", " 2", "2 ", "02", "abc"};
	for (const char* bad_skip: bad_skip_list) {
		const auto o = Dissolve::Select(nullptr, nullptr, nullptr, nullptr, bad_skip);
		PSM_EQ(o.skip, 1u);
		PSM_CHECK(o.ms == 0.0);
	}
	const char* const bad_passes_list[] = {nullptr, "", "0", "2", "3", "-1", "1x", " 1", "1 ", "01", "one"};
	for (const char* bad_passes: bad_passes_list) {
		PSM_EQ(Dissolve::Select("1", nullptr, nullptr, nullptr, nullptr, bad_passes).passes, 2u);
	}
	const char* const bad_always_list[] = {nullptr, "", "0", "2", "-1", "true", "1x", " 1", "1 ", "01"};
	for (const char* bad_always: bad_always_list) {
		PSM_CHECK(!Dissolve::Select("1", nullptr, nullptr, nullptr, nullptr, nullptr, bad_always).always);
	}
	const char* const bad_tail_list[] = {nullptr, "", "0", "2", "-1", "true", "1x", " 1", "1 ", "01"};
	for (const char* bad_tail: bad_tail_list) {
		PSM_EQ(Dissolve::TailBudget(bad_tail, "3000"), 0u);
	}
	for (const char* bad_budget: {"", "0", "1", "15", "-1", "-3000", "3000x", " 3000", "3000 ", "8193",
	                              "99999999999999999999", "abc", "0x100"}) {
		PSM_EQ(Dissolve::TailBudget("1", bad_budget), 3000u);
	}

	// ParseMeshBypass malformed values.
	const char* const bad_bypass_list[] = {nullptr, "", "0", "off", "-1", "4", "99", "99999999999999999999", "1x",
	                                       "2 ", "DISSOLVE", "Demand", "POINTS", "0x2", "true", "junk"};
	for (const char* bad_bypass: bad_bypass_list) {
		PSM_CHECK(ParseMeshBypass(bad_bypass) == MeshBypassMode::Off);
	}

	// Records::HoldFrames malformed & out-of-range values.
	const char* const bad_hold_list[] = {nullptr, "", "0", "-1", "-32", "32x", "32 ", "abc", "0x"};
	for (const char* bad_hold: bad_hold_list) {
		PSM_EQ(Records::HoldFrames(bad_hold), Records::HoldDefault);
	}
	PSM_EQ(Records::HoldFrames("1"), Records::HoldLeast);
	PSM_EQ(Records::HoldFrames("31"), Records::HoldLeast);
	PSM_EQ(Records::HoldFrames("32"), 32u);
	PSM_EQ(Records::HoldFrames("60"), 60u);
	PSM_EQ(Records::HoldFrames("300"), 300u);
	PSM_EQ(Records::HoldFrames("301"), Records::HoldDefault);
	PSM_EQ(Records::HoldFrames("99999999999999999999"), Records::HoldDefault);
}

PSM_TEST_MAIN()
