#pragma once
// Memory pressure for psm's own caches (NPS5_PSM_GOVERN=1, off by default). The front end's footprint
// governor (hybrid/footprintGovernor.h, KYTY_FOOTPRINT_GOVERNOR=1) watches the process footprint and
// publishes a budget factor in permille (1000: none). The shipped renderer scales its GPU collectors
// by it; psm had no reader, so the word did nothing. This is the reader's arithmetic, free of Metal:
// what each of psm's caches may keep while the factor is below 1000, never below a floor, never above
// what it was given. Tests: tests/psm/psm_memgov_test.cpp.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <malloc/malloc.h>
#include <mach/mach.h>
#include <utility>
#include <vector>

namespace Libs::Graphics::Psm::MemGov {

struct Limits {
	uint64_t texture_budget = 0; // bytes of textures that may stay (the oldest go first above it)
	uint64_t idle_ns        = 0; // a texture unused this long is dropped (0: never)
	uint64_t stale_ns       = 0; // ... and one whose guest bytes changed meanwhile, this long
	uint64_t spare_frames   = 0; // a spare texture of a renamed surface stays this many frames
	uint64_t staging_keep   = 0; // idle upload staging chunks kept, bytes
	uint64_t age_frames     = 0; // above the budget, a texture unused this many frames may go
	uint64_t target_idle_ns = 0; // an idle target whose memory is gone/rewritten leaves after this long (0: never)
	uint64_t target_snap_ns = 0; // ... its page counters are first taken after this long
};

// A value times permille/1000, not below `floor` (or the value itself when that is smaller), never above it.
[[nodiscard]] constexpr uint64_t Scale(uint64_t value, uint32_t permille, uint64_t floor) noexcept {
	if (permille >= 1000 || value == 0) {
		return value;
	}
	const uint64_t scaled = value / 1000 * permille + value % 1000 * permille / 1000;
	return std::min(value, std::max(scaled, std::min(value, floor)));
}

// The factor in force: the lower of the footprint governor's and the level release's (0 = not published
// = none), within 1..1000.
[[nodiscard]] constexpr uint32_t Combine(uint32_t footprint_permille, uint32_t level_permille) noexcept {
	const auto clean = [](uint32_t p) { return p == 0 || p > 1000 ? 1000u : p; };
	return std::min(clean(footprint_permille), clean(level_permille));
}

[[nodiscard]] constexpr Limits Under(const Limits& base, uint32_t permille) noexcept {
	constexpr uint64_t MiB = uint64_t {1} << 20u;
	Limits             l   = base;
	l.texture_budget       = Scale(base.texture_budget, permille, 256 * MiB);
	l.idle_ns              = Scale(base.idle_ns, permille, 1'000'000'000u);
	l.stale_ns             = Scale(base.stale_ns, permille, 500'000'000u);
	l.spare_frames         = Scale(base.spare_frames, permille, 8);
	l.staging_keep         = Scale(base.staging_keep, permille, 4 * MiB);
	l.age_frames           = Scale(base.age_frames, permille, 30);
	l.target_idle_ns       = Scale(base.target_idle_ns, permille, 3'000'000'000u);
	l.target_snap_ns       = Scale(base.target_snap_ns, permille, 1'000'000'000u);
	return l;
}

// How many bytes of [begin, end) the ranges (begin, end) cover together. Sorts them.
[[nodiscard]] inline uint64_t CoveredBytes(uint64_t begin, uint64_t end, std::vector<std::pair<uint64_t, uint64_t>>& ranges) {
	std::sort(ranges.begin(), ranges.end());
	uint64_t covered = 0;
	for (const auto& [from, to]: ranges) {
		const uint64_t lo = std::max(from, begin), hi = std::min(to, end);
		if (hi > lo) {
			covered += hi - lo;
			begin = hi;
		}
	}
	return covered;
}

// True when every page's counter is higher than in the snapshot taken before (same pages, same order): each page of the
// memory was stored to since. An empty or different-sized pair is never "all changed".
[[nodiscard]] inline bool AllPagesChanged(const std::vector<uint64_t>& before, const std::vector<uint64_t>& now) {
	if (before.empty() || before.size() != now.size()) {
		return false;
	}
	for (size_t i = 0; i < before.size(); i++) {
		if (now[i] <= before[i]) {
			return false;
		}
	}
	return true;
}

// NPS5_PSM_TARGET_KEEP_PARTIAL: an image the GPU wrote whose guest pages changed afterwards. Guest memory never got the
// GPU's texels, so reading the image back from memory is right only when a store has reached every page of it (the
// game replaced it); when stores reached some pages only (something next to it, one level or face, a pool's bookkeeping),
// the pages they did not reach still hold what was there before the GPU drew: the image keeps its texels. `before`: the
// page counters at the GPU write, `now`: today's. False without a comparable snapshot (the old behaviour).
[[nodiscard]] inline size_t PagesChanged(const std::vector<uint64_t>& before, const std::vector<uint64_t>& now) {
	size_t n = 0;
	for (size_t i = 0; i < before.size() && i < now.size(); i++) {
		n += now[i] != before[i] ? 1u : 0u;
	}
	return n;
}
[[nodiscard]] inline bool KeepsWrittenTexels(const std::vector<uint64_t>& before, const std::vector<uint64_t>& now) {
	return !before.empty() && before.size() == now.size() && PagesChanged(before, now) < now.size();
}

// NPS5_PSM_TARGET_REACHED: does the image [other, +other_size), drawn later, take a part of [base, +size) away from the image
// there? Yes when the two share more than a slack (64 KiB, and a sixteenth of the smaller one: sizes are computed with padding,
// neighbours in a heap may seem to touch) and the later one also has that much outside: it is another image placed across
// this one, not one of its levels, slices or a smaller extent at its address (those lie inside it).
[[nodiscard]] constexpr bool ReachedFromOutside(uint64_t base, uint64_t size, uint64_t other, uint64_t other_size) noexcept {
	if (size == 0 || other_size == 0 || other >= base + size || base >= other + other_size) {
		return false;
	}
	const uint64_t lo = std::max(base, other), hi = std::min(base + size, other + other_size);
	const uint64_t slack   = std::max<uint64_t>(65536, std::min(size, other_size) / 16);
	const uint64_t shared  = hi - lo;
	const uint64_t outside = other_size - shared;
	return shared > slack && outside > slack;
}

// A one-shot flush (the governor just activated): everything idle for this long goes now.
constexpr uint64_t FlushIdleNs = 1'000'000'000u;

// The process footprint (what the memory guard counts), bytes.
[[nodiscard]] inline uint64_t Footprint() noexcept {
	task_vm_info_data_t    info {};
	mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
	return task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS
	           ? info.phys_footprint
	           : 0;
}

// NPS5_PSM_RELIEF=1 (off by default): hand freed heap pages back to the system. Translation of shaders
// and pipelines leaves the allocator's zones holding what they freed (the high-water of the preparing
// stays in the footprint); the call returns it. Nothing live is touched. Logs the footprint before and
// after, and returns the bytes it freed.
inline uint64_t Relieve(const char* why) noexcept {
	const char* on = std::getenv("NPS5_PSM_RELIEF");
	if (on == nullptr || *on == 0 || *on == '0') {
		return 0;
	}
	const uint64_t before = Footprint();
	(void)malloc_zone_pressure_relief(nullptr, 0);
	const uint64_t after = Footprint();
	std::fprintf(stderr, "[psm] memory relief (%s): footprint %llu MB -> %llu MB\n", why,
	             static_cast<unsigned long long>(before >> 20u), static_cast<unsigned long long>(after >> 20u));
	return before > after ? before - after : 0;
}

} // namespace Libs::Graphics::Psm::MemGov
