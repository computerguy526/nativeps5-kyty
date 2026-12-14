#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_TEX_REUSE_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_TEX_REUSE_H_

// psm: texture variant reuse and bounded eviction policies for GI-probe / per-address churn.
// Pure C++ (no Metal / Objective-C) so all eviction and GPU-completion safety rules are unit-tested
// standalone (tests/psm/psm_tex_reuse_test.cpp).
//
// All switches are default OFF (byte-identical behavior when unset or 0):
//   NPS5_PSM_TEX_COMPARE_NONDEPTH=1   In ResolveSurface, only reject non-depth surfaces for a
//                                     use.depth_compare T# when the T# format actually maps to a
//                                     Metal depth format (w.format.depth). Without this, a shader
//                                     sampling a non-depth format (e.g. RGBA16Float probe atlas)
//                                     with depth_compare skips both live targets and its own
//                                     newly created surfaces, leaking one MTLTexture per miss.
//   NPS5_PSM_TEX_ADDR_CAP=<n>         Cap live read-only (!target && !gpu_written) textures per
//                                     guest address to <n> (0 = off; e.g. 4). Older variants are
//                                     evicted LRU only once unused in the current frame AND their
//                                     last GPU tick has completed (use_tick <= completed_tick).
//                                     Also allows stale mirrored read-only surfaces (version == 0)
//                                     whose parent target moved on to be reclaimed by DropIdle.
//   NPS5_PSM_VIEW_CAP=<n>             Cap cached MTLTexture views per surface to <n> (0 = off;
//                                     e.g. 32). Evicts oldest views unused in the current frame
//                                     whose last GPU tick has completed (caller defers release and
//                                     advances surface->serial).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace Libs::Graphics::Psm::TexReuse {

struct Config {
	bool     compare_nondepth = false; // NPS5_PSM_TEX_COMPARE_NONDEPTH
	uint32_t addr_cap         = 0;     // NPS5_PSM_TEX_ADDR_CAP (0 = off)
	uint32_t view_cap         = 0;     // NPS5_PSM_VIEW_CAP (0 = off)

	[[nodiscard]] constexpr bool AnyOn() const noexcept {
		return compare_nondepth || addr_cap != 0 || view_cap != 0;
	}
};

namespace Detail {
[[nodiscard]] inline int64_t ParseInt(const char* text, int64_t fallback) noexcept {
	if (text == nullptr || *text == 0) {
		return fallback;
	}
	char*      end = nullptr;
	const auto v   = std::strtoll(text, &end, 0);
	return end != text ? v : fallback;
}
} // namespace Detail

[[nodiscard]] inline Config FromEnv(const char* compare_nondepth, const char* addr_cap,
                                    const char* view_cap) noexcept {
	Config c;
	c.compare_nondepth = Detail::ParseInt(compare_nondepth, 0) != 0;
	c.addr_cap         = static_cast<uint32_t>(std::clamp<int64_t>(Detail::ParseInt(addr_cap, 0), 0, 1024));
	c.view_cap         = static_cast<uint32_t>(std::clamp<int64_t>(Detail::ParseInt(view_cap, 0), 0, 4096));
	return c;
}

[[nodiscard]] inline Config FromEnv() noexcept {
	return FromEnv(std::getenv("NPS5_PSM_TEX_COMPARE_NONDEPTH"),
	               std::getenv("NPS5_PSM_TEX_ADDR_CAP"),
	               std::getenv("NPS5_PSM_VIEW_CAP"));
}

// Whether a candidate surface must be skipped because of use.depth_compare.
// Default (fix_nondepth == false): exact original predicate `use_depth_compare && !surface_is_depth`.
// Enabled (fix_nondepth == true): only require a depth surface when the decoded format is actually a
// Metal depth format (`format_is_depth`); otherwise a non-depth format (e.g. RGBA16Float) matches
// non-depth targets and read-only surfaces instead of failing its own fixed point on every lookup.
[[nodiscard]] constexpr bool DepthCompareMismatch(bool fix_nondepth, bool use_depth_compare,
                                                  bool format_is_depth,
                                                  bool surface_is_depth) noexcept {
	if (!use_depth_compare) {
		return false;
	}
	if (fix_nondepth && !format_is_depth) {
		return false;
	}
	return !surface_is_depth;
}

struct AddrSlot {
	size_t   index                = 0;
	bool     live_texture         = false;
	bool     is_target_or_written = false;
	bool     has_dropped_kind     = false; // kept for drop_sampled / drop_redrawn accounting
	uint64_t use_frame            = 0;
	uint64_t use_tick             = 0;
	uint64_t bytes                = 0;
};

// Selects read-only live surfaces at one guest address to drop (DropContents) when their count
// exceeds `cap`. Never evicts targets/GPU-written surfaces, surfaces used in `current_frame`, or
// surfaces whose last GPU tick has not completed (`use_tick > completed_tick`).
// Returns the number of selected indices (also written to `out_indices`).
inline size_t SelectAddrEvictions(const std::vector<AddrSlot>& slots, uint32_t cap,
                                  uint64_t current_frame, uint64_t completed_tick,
                                  std::vector<size_t>& out_indices) {
	out_indices.clear();
	if (cap == 0) {
		return 0;
	}
	uint32_t live_ro = 0;
	std::vector<const AddrSlot*> candidates;
	for (const auto& s: slots) {
		if (!s.live_texture || s.is_target_or_written) {
			continue;
		}
		live_ro++;
		// Strict safety: never evict anything used this frame or still in flight on the GPU.
		if (s.use_frame < current_frame && s.use_tick <= completed_tick) {
			candidates.push_back(&s);
		}
	}
	if (live_ro <= cap || candidates.empty()) {
		return 0;
	}
	const size_t want = std::min<size_t>(live_ro - cap, candidates.size());
	std::sort(candidates.begin(), candidates.end(), [](const AddrSlot* a, const AddrSlot* b) {
		if (a->use_frame != b->use_frame) {
			return a->use_frame < b->use_frame; // oldest frame first (LRU)
		}
		if (a->use_tick != b->use_tick) {
			return a->use_tick < b->use_tick; // oldest GPU tick first
		}
		if (a->bytes != b->bytes) {
			return a->bytes > b->bytes; // tie-break: reclaim largest first
		}
		return a->index < b->index;
	});
	out_indices.reserve(want);
	for (size_t i = 0; i < want; i++) {
		out_indices.push_back(candidates[i]->index);
	}
	return out_indices.size();
}

// Read-only mirrored surfaces (s.mirror_uid != 0) have s.version == 0 and are skipped by the normal
// `stale_ns` check in DropIdle. When `enabled` (NPS5_PSM_TEX_ADDR_CAP > 0), a mirrored surface unused
// since before `stale_cutoff_frame` whose GPU work has completed is stale if its mirror target is gone
// or has been written with a newer write_serial.
[[nodiscard]] constexpr bool IsStaleMirror(bool enabled, bool is_mirror, uint64_t use_frame,
                                           uint64_t stale_cutoff_frame, uint64_t use_tick,
                                           uint64_t completed_tick, bool mirror_alive,
                                           uint64_t mirror_write_serial,
                                           uint64_t copied_mirror_serial) noexcept {
	if (!enabled || !is_mirror || stale_cutoff_frame == 0) {
		return false;
	}
	if (use_frame >= stale_cutoff_frame || use_tick > completed_tick) {
		return false;
	}
	return !mirror_alive || mirror_write_serial != copied_mirror_serial;
}

// Selects dead empty read-only surface shells at one address for erasure (in descending index order)
// when the address vector has grown past max(cap * 4, 16) entries. Never touches live textures,
// targets, or drop-accounting shells.
inline size_t SelectDeadShellPrunes(const std::vector<AddrSlot>& slots, uint32_t cap,
                                    std::vector<size_t>& out_indices_desc) {
	out_indices_desc.clear();
	if (cap == 0) {
		return 0;
	}
	const size_t threshold = std::max<size_t>(size_t {cap} * 4u, 16u);
	if (slots.size() <= threshold) {
		return 0;
	}
	for (size_t i = slots.size(); i-- > 0;) {
		const auto& s = slots[i];
		if (!s.live_texture && !s.is_target_or_written && !s.has_dropped_kind) {
			out_indices_desc.push_back(s.index);
		}
	}
	return out_indices_desc.size();
}

struct ViewSlot {
	size_t   index     = 0;
	uint64_t use_frame = 0;
	uint64_t use_tick  = 0;
};

// Selects cached texture views on a single surface to evict when views.size() > cap.
// Never evicts views used in `current_frame` or still referenced by an uncompleted GPU tick.
// Returns selected indices in descending order so the caller can erase safely.
inline size_t SelectViewEvictions(const std::vector<ViewSlot>& views, uint32_t cap,
                                  uint64_t current_frame, uint64_t completed_tick,
                                  std::vector<size_t>& out_indices_desc) {
	out_indices_desc.clear();
	if (cap == 0 || views.size() <= cap) {
		return 0;
	}
	std::vector<const ViewSlot*> candidates;
	for (const auto& v: views) {
		if (v.use_frame < current_frame && v.use_tick <= completed_tick) {
			candidates.push_back(&v);
		}
	}
	if (candidates.empty()) {
		return 0;
	}
	const size_t want = std::min<size_t>(views.size() - cap, candidates.size());
	std::sort(candidates.begin(), candidates.end(), [](const ViewSlot* a, const ViewSlot* b) {
		if (a->use_frame != b->use_frame) {
			return a->use_frame < b->use_frame;
		}
		if (a->use_tick != b->use_tick) {
			return a->use_tick < b->use_tick;
		}
		return a->index < b->index;
	});
	out_indices_desc.reserve(want);
	for (size_t i = 0; i < want; i++) {
		out_indices_desc.push_back(candidates[i]->index);
	}
	std::sort(out_indices_desc.begin(), out_indices_desc.end(), std::greater<size_t> {});
	return out_indices_desc.size();
}

} // namespace Libs::Graphics::Psm::TexReuse

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_TEX_REUSE_H_
