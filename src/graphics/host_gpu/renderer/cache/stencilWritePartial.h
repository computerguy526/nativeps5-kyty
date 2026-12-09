#pragma once

// KYTY_STENCIL_WRITE_PARTIAL=1 (default off): a GPU buffer write into PART of a stencil plane whose
// depth image holds that plane refreshes only the written block rows of the depth image's stencil
// aspect.
//
// A depth/stencil image's stencil aspect is the native copy of the plane its last binding used (the
// association record of that plane, TextureCache::AssociateStencil). Draws write stencil into the
// aspect only: Kyty never writes the aspect back to guest memory, so the plane's buffer/guest bytes
// keep what the last fill or CPU write left there. A GPU buffer write into the plane's range (a
// compute fill of a few rows of the plane, or of another resource of a transient pool that overlaps
// them) marks the record buffer-modified, and its next depth binding rebuilt the WHOLE aspect from
// those buffer bytes: every stencil value the draws wrote outside the written rows was lost. On the
// console the plane memory is the stencil itself, so only the written bytes change. (Seen as an
// object-class stencil, tested with stencil EQUAL by a later highlight-mask pass, that a fill of a
// few bottom rows of the plane between the class writes and that pass zeroed everywhere.)
//
// With the switch, while the depth image holds the record's plane (the record is its last
// associated plane, no plane swap machinery, single sample, fully resident, the record not
// CPU-dirty and never written through itself), the write's ranges are recorded, and the refresh
// rebuilds only the block rows over them (the existing partial path,
// TextureCache::UploadGpuWrittenRanges); a write over (nearly) all of the plane, an overflow of the
// range list, a CPU write or any of the conditions failing still rebuilds the whole aspect as
// before.
//
// The decisions are here (pure, CPU-tested: tests/StencilWritePartialTests.cpp); the texture cache
// supplies the facts.

#include <cstdlib>

namespace Libs::Graphics::StencilWritePartial {

[[nodiscard]] constexpr bool ParseSwitch(const char* value) {
	return value != nullptr && value[0] == '1';
}

[[nodiscard]] inline bool Enabled() {
	static const bool on = ParseSwitch(std::getenv("KYTY_STENCIL_WRITE_PARTIAL"));
	return on;
}

// What the texture cache knows about a stencil plane record and its depth image.
struct Facts {
	bool gate        = false; // KYTY_STENCIL_WRITE_PARTIAL
	bool record      = false; // the image is a stencil association record (depth_id set)
	bool depth_alive = false; // its depth image exists
	bool holder = false; // the depth image's stencil aspect holds this record's plane (its last
	                     // associated plane)
	bool plane_swaps =
	    false; // KYTY_PRESERVE_STENCIL (planes swapped through saved copies): not handled here
	bool registered = false; // the record is registered, with a range
	bool resident   = false; // fully resident
	bool single_sample =
	    false;              // the record and the depth image (info and backing) are single-sampled
	bool cpu_dirty = false; // a CPU write reached the plane since the last refresh
	bool self_written =
	    false; // the GPU wrote through the record itself (storage view): refreshed whole
	bool uploaded = false; // the record was refreshed at least once (the first refresh is whole)
};

// Whether a GPU buffer write into the record's range may be tracked (its ranges recorded) instead
// of making the next refresh whole.
[[nodiscard]] constexpr bool TrackEligible(const Facts& f) {
	return f.gate && f.record && f.depth_alive && f.holder && !f.plane_swaps && f.registered &&
	       f.resident && f.single_sample && !f.cpu_dirty && !f.self_written && f.uploaded;
}

// Whether the refresh may rebuild only the tracked ranges: still eligible, buffer-modified, the
// tracking still active (no overflow, no untracked write since) and at least one range recorded.
[[nodiscard]] constexpr bool PartialRefresh(const Facts& f, bool buffer_modified,
                                            bool tracking_active, bool has_ranges) {
	return TrackEligible(f) && buffer_modified && tracking_active && has_ranges;
}

} // namespace Libs::Graphics::StencilWritePartial
