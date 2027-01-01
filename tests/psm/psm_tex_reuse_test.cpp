// psm_tex_reuse.h & psm_mem_growth.h: synthetic tests for GI-probe texture reuse/eviction,
// GPU-completion safety (never freeing in-flight textures or views), and NPS5_PSM_MEM_GROWTH
// allocation-class delta tracking.
#include "graphics/psm/psm_mem_growth.h"
#include "graphics/psm/psm_tex_reuse.h"
#include "psm_test.h"

#include <cstdint>
#include <string>
#include <vector>

using namespace Libs::Graphics::Psm;

namespace {
constexpr uint64_t MiB = uint64_t {1} << 20u;
} // namespace

PSM_TEST(defaults_are_strictly_off) {
	const auto r0 = TexReuse::FromEnv(nullptr, nullptr, nullptr);
	PSM_CHECK(!r0.AnyOn());
	PSM_CHECK(!r0.compare_nondepth);
	PSM_EQ(r0.addr_cap, 0u);
	PSM_EQ(r0.view_cap, 0u);

	const auto r_zero = TexReuse::FromEnv("0", "0", "0");
	PSM_CHECK(!r_zero.AnyOn());

	const auto r_on = TexReuse::FromEnv("1", "4", "32");
	PSM_CHECK(r_on.AnyOn());
	PSM_CHECK(r_on.compare_nondepth);
	PSM_EQ(r_on.addr_cap, 4u);
	PSM_EQ(r_on.view_cap, 32u);

	// Out-of-range values clamp cleanly.
	const auto r_clamp = TexReuse::FromEnv("1", "99999", "-5");
	PSM_EQ(r_clamp.addr_cap, 1024u);
	PSM_EQ(r_clamp.view_cap, 0u);

	const auto g0 = MemGrowth::FromEnv(nullptr, nullptr);
	PSM_CHECK(!g0.enabled);
	const auto g_zero = MemGrowth::FromEnv("0", "30");
	PSM_CHECK(!g_zero.enabled);
	const auto g1 = MemGrowth::FromEnv("1", nullptr);
	PSM_CHECK(g1.enabled);
	PSM_EQ(g1.every_frames, 60u);
	const auto g_inline = MemGrowth::FromEnv("120", nullptr);
	PSM_CHECK(g_inline.enabled);
	PSM_EQ(g_inline.every_frames, 120u);
	const auto g_override = MemGrowth::FromEnv("1", "30");
	PSM_CHECK(g_override.enabled);
	PSM_EQ(g_override.every_frames, 30u);
}

// Reproduces the worldmap GI-probe 10240x320x2 RGBA16Float leak:
// When a shader uses depth_compare on a non-depth format (w.format.depth == false),
// the original predicate (fix_nondepth == false) rejects BOTH the live target AND every
// read-only surface NewSurface creates (since they all have is_depth == false), leaking
// one 50 MiB texture per miss. With fix_nondepth == true, it matches the live target
// directly while keeping real depth formats strictly depth-only.
PSM_TEST(depth_compare_nondepth_repro_and_fix) {
	// Original behavior (byte-identical when off):
	PSM_CHECK(TexReuse::DepthCompareMismatch(false, true, false, false));  // rejects RGBA16F
	PSM_CHECK(TexReuse::DepthCompareMismatch(false, true, true, false));   // rejects non-depth for D32F
	PSM_CHECK(!TexReuse::DepthCompareMismatch(false, true, true, true));   // accepts D32F
	PSM_CHECK(!TexReuse::DepthCompareMismatch(false, false, false, false));

	// Fixed behavior (NPS5_PSM_TEX_COMPARE_NONDEPTH=1):
	PSM_CHECK(!TexReuse::DepthCompareMismatch(true, true, false, false));  // non-depth T# matches RGBA16F target
	PSM_CHECK(TexReuse::DepthCompareMismatch(true, true, true, false));    // real depth T# STILL rejects color target
	PSM_CHECK(!TexReuse::DepthCompareMismatch(true, true, true, true));    // real depth T# matches depth target
	PSM_CHECK(!TexReuse::DepthCompareMismatch(true, false, false, false));

	// Synthetic 100-frame worldmap probe loop at 0x5547b0000 (10240x320x2 RGBA16F = 50 MiB):
	struct SynthSurface {
		bool     is_depth    = false;
		bool     is_target   = false;
		bool     gpu_written = false;
		uint64_t bytes       = 50 * MiB;
	};
	const auto run_sim = [](bool fix_nondepth) {
		std::vector<SynthSurface> list;
		// Live GPU-written GI probe target at 0x5547b0000 (RGBA16F, not depth).
		list.push_back({false, true, true, 50 * MiB});
		uint64_t extra_allocs = 0;
		for (uint64_t frame = 1; frame <= 100; frame++) {
			bool matched = false;
			for (const auto& s: list) {
				if (TexReuse::DepthCompareMismatch(fix_nondepth, true, /*format_is_depth=*/false, s.is_depth)) {
					continue;
				}
				matched = true;
				break;
			}
			if (!matched) {
				// NewSurface creates an RGBA16F read-only surface (is_depth = false).
				list.push_back({false, false, false, 50 * MiB});
				extra_allocs++;
			}
		}
		return extra_allocs;
	};
	PSM_EQ(run_sim(false), 100ull); // off: leaks 100 x 50 MiB = 5000 MiB in 100 frames
	PSM_EQ(run_sim(true), 0ull);    // on:  0 leaks, reuses the live target every frame
}

// GPU-completion safety and LRU ordering for NPS5_PSM_TEX_ADDR_CAP.
PSM_TEST(addr_cap_never_frees_inflight_or_targets) {
	std::vector<TexReuse::AddrSlot> slots = {
	    // idx 0: live GPU target (must NEVER be evicted even if very old & GPU-completed)
	    {0, true, true, false, 1, 1, 50 * MiB},
	    // idx 1: read-only, old frame 10, GPU-completed (tick 20 <= 50) -> EVICTABLE (oldest)
	    {1, true, false, false, 10, 20, 25 * MiB},
	    // idx 2: read-only, old frame 10, GPU-completed (tick 20 <= 50), LARGER -> EVICTABLE FIRST (tie-break)
	    {2, true, false, false, 10, 20, 50 * MiB},
	    // idx 3: read-only, old frame 15, STILL IN FLIGHT on GPU (tick 55 > 50) -> MUST NOT EVICT
	    {3, true, false, false, 15, 55, 50 * MiB},
	    // idx 4: read-only, used in CURRENT frame 20 (tick 50 <= 50) -> MUST NOT EVICT
	    {4, true, false, false, 20, 50, 50 * MiB},
	    // idx 5: read-only, frame 18, GPU-completed (tick 45 <= 50) -> EVICTABLE (newer than idx 1/2)
	    {5, true, false, false, 18, 45, 50 * MiB},
	};
	// live_ro = 5 (indices 1,2,3,4,5), cap = 2 -> want 3 evictions; 3 candidates are safe (2, 1, 5).
	std::vector<size_t> evict;
	const size_t        n = TexReuse::SelectAddrEvictions(slots, /*cap=*/2, /*current_frame=*/20, /*completed_tick=*/50, evict);
	PSM_EQ(n, size_t {3});
	PSM_EQ(evict[0], size_t {2}); // oldest frame 10, largest 50 MiB first
	PSM_EQ(evict[1], size_t {1}); // oldest frame 10, 25 MiB second
	PSM_EQ(evict[2], size_t {5}); // frame 18 third
	// Indices 0 (target), 3 (in-flight GPU tick 55 > 50), and 4 (current frame 20) MUST NOT appear!
	for (const size_t idx: evict) {
		PSM_CHECK(idx != 0 && idx != 3 && idx != 4);
	}

	// If cap = 1, want 4 evictions, but only 3 are safe (idx 3 still in flight, idx 4 current frame):
	// must stop at 3 and NEVER evict idx 3 or idx 4.
	const size_t n2 = TexReuse::SelectAddrEvictions(slots, /*cap=*/1, /*current_frame=*/20, /*completed_tick=*/50, evict);
	PSM_EQ(n2, size_t {3});
	for (const size_t idx: evict) {
		PSM_CHECK(idx != 0 && idx != 3 && idx != 4);
	}

	// Once GPU completes tick 55 (completed_tick = 55), idx 3 becomes safely evictable!
	const size_t n3 = TexReuse::SelectAddrEvictions(slots, /*cap=*/1, /*current_frame=*/20, /*completed_tick=*/55, evict);
	PSM_EQ(n3, size_t {4});
	PSM_EQ(evict[2], size_t {3}); // frame 15 < frame 18, so idx 3 comes before idx 5

	// cap = 0 (off): never evicts anything.
	PSM_EQ(TexReuse::SelectAddrEvictions(slots, 0, 100, 1000, evict), size_t {0});
}

// Synthetic 120-frame probe-pool descriptor-churn simulation with 3-frame GPU latency:
// Every frame creates a new 50 MiB read-only descriptor variant at the same address (e.g. changing
// array layers/extents). Verifies live memory stays strictly bounded and NO in-flight texture is
// ever evicted before its GPU tick completes.
PSM_TEST(addr_cap_bounds_churn_with_gpu_latency) {
	struct Entry {
		bool     live      = true;
		uint64_t use_frame = 0;
		uint64_t use_tick  = 0;
		uint64_t bytes     = 50 * MiB;
	};
	constexpr uint32_t kCap        = 4;
	constexpr uint64_t kGpuLatency = 3; // GPU completes tick T at frame T + 3
	std::vector<Entry> entries;
	uint64_t           peak_live = 0;
	uint64_t           evicted   = 0;
	for (uint64_t frame = 1; frame <= 120; frame++) {
		const uint64_t current_tick   = frame * 10;
		const uint64_t completed_tick = frame > kGpuLatency ? (frame - kGpuLatency) * 10 : 0;
		// New variant allocated this frame.
		entries.push_back({true, frame, current_tick, 50 * MiB});

		std::vector<TexReuse::AddrSlot> slots;
		slots.reserve(entries.size());
		for (size_t i = 0; i < entries.size(); i++) {
			slots.push_back({i, entries[i].live, false, false, entries[i].use_frame, entries[i].use_tick, entries[i].bytes});
		}
		std::vector<size_t> evict;
		TexReuse::SelectAddrEvictions(slots, kCap, frame, completed_tick, evict);
		for (const size_t idx: evict) {
			// Invariant: NEVER free anything the GPU has not completed or used this frame!
			PSM_CHECK(entries[idx].live);
			PSM_CHECK(entries[idx].use_frame < frame);
			PSM_CHECK(entries[idx].use_tick <= completed_tick);
			entries[idx].live = false;
			evicted++;
		}
		uint64_t live_now = 0;
		for (const auto& e: entries) {
			live_now += e.live ? 1 : 0;
		}
		peak_live = std::max(peak_live, live_now);
	}
	// With cap=4 and 3 frames of GPU flight latency, live count is strictly bounded by cap (4),
	// because once 4 frames have passed, the oldest variant is already GPU-completed!
	PSM_CHECK(peak_live <= kCap);
	PSM_EQ(evicted, 120ull - kCap);
}

PSM_TEST(stale_mirror_eviction_rules) {
	// Disabled: always false.
	PSM_CHECK(!TexReuse::IsStaleMirror(false, true, 10, 50, 10, 100, true, 99, 5));
	// Not a mirror: always false.
	PSM_CHECK(!TexReuse::IsStaleMirror(true, false, 10, 50, 10, 100, true, 99, 5));
	// Not old enough (use_frame >= stale_cutoff): false.
	PSM_CHECK(!TexReuse::IsStaleMirror(true, true, 50, 50, 10, 100, true, 99, 5));
	// Still in flight on GPU (use_tick > completed_tick): MUST be false!
	PSM_CHECK(!TexReuse::IsStaleMirror(true, true, 10, 50, 105, 100, true, 99, 5));
	// Parent target still holds the exact copied write_serial: still fresh -> false.
	PSM_CHECK(!TexReuse::IsStaleMirror(true, true, 10, 50, 10, 100, true, 5, 5));
	// Parent target was rewritten (serial 6 != 5) and GPU completed -> STALE!
	PSM_CHECK(TexReuse::IsStaleMirror(true, true, 10, 50, 10, 100, true, 6, 5));
	// Parent target was dropped (!mirror_alive) and GPU completed -> STALE!
	PSM_CHECK(TexReuse::IsStaleMirror(true, true, 10, 50, 10, 100, false, 0, 5));
}

PSM_TEST(view_cap_respects_gpu_completion_and_lru) {
	std::vector<TexReuse::ViewSlot> views = {
	    {0, 5, 10},  // oldest, completed
	    {1, 8, 25},  // still in flight (25 > 20) -> MUST NOT evict
	    {2, 6, 12},  // second oldest, completed
	    {3, 10, 20}, // used in current frame 10 -> MUST NOT evict
	    {4, 7, 15},  // third oldest, completed
	};
	std::vector<size_t> evict_desc;
	// cap = 2, 5 views -> want 3 evictions; 3 are safe (0, 2, 4). Returned in descending index order.
	const size_t n = TexReuse::SelectViewEvictions(views, /*cap=*/2, /*current_frame=*/10, /*completed_tick=*/20, evict_desc);
	PSM_EQ(n, size_t {3});
	PSM_EQ(evict_desc[0], size_t {4});
	PSM_EQ(evict_desc[1], size_t {2});
	PSM_EQ(evict_desc[2], size_t {0});
	// Off when cap == 0:
	PSM_EQ(TexReuse::SelectViewEvictions(views, 0, 10, 20, evict_desc), size_t {0});
}

PSM_TEST(dead_shell_pruning_keeps_targets_and_accounting) {
	std::vector<TexReuse::AddrSlot> slots;
	// Below threshold (16 for cap=4): nothing pruned.
	for (size_t i = 0; i < 16; i++) {
		slots.push_back({i, false, false, false, 1, 1, 0});
	}
	std::vector<size_t> prunes;
	PSM_EQ(TexReuse::SelectDeadShellPrunes(slots, 4, prunes), size_t {0});

	// Add 1 live texture, 1 target, 1 drop-accounting shell -> size 19 > 16.
	slots.push_back({16, true, false, false, 10, 10, 50 * MiB}); // live ro: keep
	slots.push_back({17, false, true, false, 5, 5, 0});          // target: keep
	slots.push_back({18, false, false, true, 5, 5, 0});          // drop accounting: keep
	const size_t n = TexReuse::SelectDeadShellPrunes(slots, 4, prunes);
	PSM_EQ(n, size_t {16});
	PSM_EQ(prunes.front(), size_t {15}); // descending order
	PSM_EQ(prunes.back(), size_t {0});
}

// Synthetic test of NPS5_PSM_MEM_GROWTH=1 matching the psm20_gi_on worldmap spike.
PSM_TEST(mem_growth_tracks_deltas_and_identifies_culprit) {
	MemGrowth::Tracker tracker(MemGrowth::FromEnv("1", "60"));
	PSM_CHECK(!tracker.ShouldSample(0));
	PSM_CHECK(!tracker.ShouldSample(59));
	PSM_CHECK(tracker.ShouldSample(60));
	PSM_CHECK(tracker.ShouldSample(120));

	MemGrowth::Snapshot s1;
	s1.frame                                                      = 60;
	s1.time_ns                                                    = 1'000'000'000ull;
	s1.footprint_bytes                                            = 5400 * MiB;
	s1.device_bytes                                               = 5410 * MiB;
	s1.mirrored_count                                             = 31;
	s1.mirrored_bytes                                             = 1550 * MiB;
	s1.compare_nondepth_lookups                                   = 31;
	s1.classes[static_cast<size_t>(MemGrowth::ClassId::Targets)]  = {40, 693 * MiB};
	s1.classes[static_cast<size_t>(MemGrowth::ClassId::Textures)] = {183, 1805 * MiB};
	s1.classes[static_cast<size_t>(MemGrowth::ClassId::Views)]    = {144, 0};
	s1.classes[static_cast<size_t>(MemGrowth::ClassId::Heaps)]    = {10, 121 * MiB};
	s1.classes[static_cast<size_t>(MemGrowth::ClassId::Windows)]  = {99, 1805 * MiB};
	s1.addrs.push_back({0x5547b0000ull, 1600 * MiB, 32, 31, 1, 31, 10240, 320, 2, 115});
	s1.addrs.push_back({0x537620000ull, 26 * MiB, 1, 0, 1, 0, 2432, 1368, 1, 115});
	const auto r1 = tracker.Step(s1);
	PSM_EQ(r1.delta_frames, 0ull);
	PSM_CHECK(r1.summary_line.find("mem-growth f60") != std::string::npos);

	// 100 frames (1.67 s) later: textures grew +5025 MiB (+198), windows shrank -470 MiB (-28),
	// targets flat (693 MiB), views flat (144).
	MemGrowth::Snapshot s2                                        = s1;
	s2.frame                                                      = 160;
	s2.time_ns                                                    = 2'670'000'000ull;
	s2.footprint_bytes                                            = 10425 * MiB;
	s2.device_bytes                                               = 9914 * MiB;
	s2.mirrored_count                                             = 131;
	s2.mirrored_bytes                                             = 6550 * MiB;
	s2.compare_nondepth_lookups                                   = 131;
	s2.classes[static_cast<size_t>(MemGrowth::ClassId::Targets)]  = {40, 693 * MiB};
	s2.classes[static_cast<size_t>(MemGrowth::ClassId::Textures)] = {381, 6830 * MiB};
	s2.classes[static_cast<size_t>(MemGrowth::ClassId::Views)]    = {144, 0};
	s2.classes[static_cast<size_t>(MemGrowth::ClassId::Heaps)]    = {8, 71 * MiB};
	s2.classes[static_cast<size_t>(MemGrowth::ClassId::Windows)]  = {71, 1335 * MiB};
	s2.addrs.clear();
	s2.addrs.push_back({0x5547b0000ull, 6600 * MiB, 132, 131, 1, 131, 10240, 320, 2, 115});
	s2.addrs.push_back({0x537620000ull, 26 * MiB, 1, 0, 1, 0, 2432, 1368, 1, 115});

	const auto r2 = tracker.Step(s2);
	PSM_EQ(r2.delta_frames, 100ull);
	PSM_EQ(r2.delta_cmp_nd, 100ull);
	PSM_CHECK(r2.top_bytes_grower.id == MemGrowth::ClassId::Textures);
	PSM_EQ(r2.top_bytes_grower.delta_bytes, static_cast<int64_t>(5025 * MiB));
	PSM_EQ(r2.top_bytes_grower.delta_count, int64_t {198});
	PSM_CHECK(r2.top_count_grower.id == MemGrowth::ClassId::Textures);
	PSM_CHECK(r2.by_bytes[0].id == MemGrowth::ClassId::Textures);
	PSM_CHECK(r2.by_bytes[1].id == MemGrowth::ClassId::Windows);
	PSM_CHECK(r2.by_bytes[2].id == MemGrowth::ClassId::Targets);
	PSM_CHECK(!r2.top_addrs.empty());
	PSM_EQ(r2.top_addrs[0].now.address, 0x5547b0000ull);
	PSM_EQ(r2.top_addrs[0].delta_bytes, static_cast<int64_t>(5000 * MiB));
	PSM_EQ(r2.top_addrs[0].delta_live, int64_t {100});
	PSM_CHECK(r2.summary_line.find("top-bytes: textures (+5025.0MB +198)") != std::string::npos);
	PSM_CHECK(r2.summary_line.find("cmp_nondepth +100") != std::string::npos);
	PSM_CHECK(r2.addrs_line.find("0x5547b0000=6600.0MB(+5000.0)") != std::string::npos);
	PSM_CHECK(r2.addrs_line.find("10240x320x2 pf115") != std::string::npos);
}

PSM_TEST_MAIN()
