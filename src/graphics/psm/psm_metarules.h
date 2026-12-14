#pragma once
// psm_metarules.h (rayflick 12-13): the Vulkan path's transient-memory rules for metadata ranges and armed fills, for psm's
// g_meta / g_surface_fills (psm_target.mm). Pure decisions, no state; each behind one env word, default off:
//   NPS5_PSM_META_SIZE_RULE=1        old KYTY_HTILE_SIZE_RULE + KYTY_META_SIZE_RULE_COLOR: a write at a metadata range's base that
//                                    is larger than that range is an ordinary write (of an image laid over stale metadata), not
//                                    a clear: the range is dropped, nothing is armed.
//   NPS5_PSM_META_DROP_COVERED=1     old KYTY_META_DROP_COVERED (metaReadState.h MetaKeyStale, reused as is): an HTILE range that
//                                    lies inside a write (a fill from below its base, or an image's GPU write) and whose depth
//                                    target was not bound in this or the previous frame is stale: dropped, not armed.
//   NPS5_PSM_ALIAS_WRITE_SUPERSEDES=1 old KYTY_ALIAS_WRITE_SUPERSEDES, psm side: an image's GPU write ends the armed surface fills
//                                    of the other images inside its memory (those bytes are older than the write).
//   (v2ray 12-14, the surface-fill side the rayport audit found missing; ConsumeSurfaceFill / g_surface_fills):
//   NPS5_PSM_FILL_SIZE_RULE=1        a fill at a metadata range's base, larger than it, is an ordinary buffer write for the
//                                    surfaces too: nothing is armed and it is not consumed; and a fill arms no clear of another
//                                    target inside it (not at its base) that a pass bound in this or the previous frame.
//   NPS5_PSM_META_DROP_COVERED_ALL=1 META_DROP_COVERED for CMASK and DCC ranges too (owner idle >= 2 frames), not only HTILE.
//   NPS5_PSM_FILL_WRITE_SUPERSEDES=1 a fill ends the older armed fills it overlaps (their bytes are older than it); it re-arms
//                                    only what it arms itself.
//   NPS5_PSM_META_KIND_KEEP=1        (rayflick4 12-13) a metadata range whose memory becomes another kind's (an HTILE where a DCC
//                                    range was keyed) keeps the clear its last write armed when that word clears for the new
//                                    kind and the write covered the new slices (CoveredSlices); without it the clear is dropped.
#include "graphics/host_gpu/renderer/metaReadState.h"

#include <cstdint>

namespace Libs::Graphics::Psm::MetaRules {

// META_SIZE_RULE: a write starting exactly at a metadata range's base, larger than the range.
[[nodiscard]] constexpr bool OversizedAtBase(uint64_t write_address, uint64_t write_size, uint64_t base,
                                             uint64_t range_size) noexcept {
	return range_size != 0 && write_address == base && write_size > range_size;
}

// META_DROP_COVERED: an HTILE range whose base lies inside a write that does not start at it (a fill over several images'
// memory, or another image's GPU write), its depth target not bound this frame or the last (Vulkan MetaKeyStale).
[[nodiscard]] constexpr bool CoveredStale(bool htile, uint64_t write_address, uint64_t write_size, uint64_t base,
                                          uint64_t use_frame, uint64_t frame) noexcept {
	return base > write_address && base < write_address + write_size &&
	       ::Libs::Graphics::MetaReadState::MetaKeyStale(htile, true, use_frame, frame);
}

// ALIAS_WRITE_SUPERSEDES (psm side): an armed fill of another image (other base) that overlaps the written image's memory.
[[nodiscard]] constexpr bool FillSuperseded(uint64_t fill_base, uint64_t fill_size, uint64_t image_address,
                                            uint64_t image_size) noexcept {
	return fill_base != image_address && fill_base < image_address + image_size && image_address < fill_base + fill_size;
}

// FILL_SIZE_RULE, liveness: a target inside a fill that does not start at it, bound this frame or the last, is live
// (Vulkan MetaKeyStale's other side: its next clear may come before its next bind; the fill is another resource's).
[[nodiscard]] constexpr bool OtherTargetLive(uint64_t use_frame, uint64_t frame) noexcept {
	return use_frame != 0 && use_frame + 1u >= frame;
}

// META_DROP_COVERED_ALL: CoveredStale for any metadata kind.
[[nodiscard]] constexpr bool CoveredStaleAnyKind(uint64_t write_address, uint64_t write_size, uint64_t base,
                                                 uint64_t use_frame, uint64_t frame) noexcept {
	return CoveredStale(true, write_address, write_size, base, use_frame, frame);
}

// FILL_WRITE_SUPERSEDES: an older armed fill (its own extent) that the new fill overlaps, whatever its base.
[[nodiscard]] constexpr bool FillEndsOlderFill(uint64_t old_base, uint64_t old_extent, uint64_t fill_address,
                                               uint64_t fill_size) noexcept {
	return old_extent != 0 && fill_size != 0 && old_base < fill_address + fill_size && fill_address < old_base + old_extent;
}

// NPS5_PSM_PROVEN_FILL_TAKES_IMAGES (old TextureCache::InvalidateMemoryFromGPU, textureCache.cpp: every image a GPU buffer
// write overlaps takes the buffer's bytes at its next use, whatever the sizes): for a proven fill (a kernel known to write its
// whole range), a GPU-written single-sample colour image wholly inside the range takes its memory again. Partial overlaps keep
// today's cover rule (psm's memory outside the fill may be older than the image), as do depth and stencil. Only images the GPU
// wrote in an EARLIER frame (the old path drops GPU ownership of bytes the GPU owns; an image written in the fill's frame may be
// written after it in submission order: first rfpf run, one-time "explosions" with these marked too).
struct FillImage {
	uint64_t address = 0, size = 0;
	bool     gpu_written = false, single_sample = true, depth_or_stencil = false;
	bool     written_this_frame = false; // the GPU wrote it in the frame of the fill (its bytes may come after it)
};
[[nodiscard]] constexpr bool ProvenFillTakes(uint64_t fill_address, uint64_t fill_size, const FillImage& image) noexcept {
	return fill_size != 0 && image.size != 0 && image.gpu_written && !image.written_this_frame && image.single_sample &&
	       !image.depth_or_stencil &&
	       image.address >= fill_address && image.address + image.size <= fill_address + fill_size;
}

// The slices (one bit each, up to 64) of a metadata range that a write covers: at least half of a slice (the computed
// metadata size is padded to blocks; the game clears what it uses of it).
[[nodiscard]] constexpr uint64_t CoveredSlices(uint64_t base, uint64_t size, uint32_t slices, uint64_t write_address,
                                               uint64_t write_size) noexcept {
	const uint32_t n     = slices < 1u ? 1u : slices > 64u ? 64u : slices;
	const uint64_t slice = size / n > 0 ? size / n : 1;
	uint64_t       bits  = 0;
	for (uint32_t i = 0; write_size != 0 && i < n; i++) {
		const uint64_t begin = base + i * slice;
		const uint64_t end   = begin + slice;
		const uint64_t lo    = begin > write_address ? begin : write_address;
		const uint64_t hi    = end < write_address + write_size ? end : write_address + write_size;
		if (hi > lo && (hi - lo) * 2u >= slice) {
			bits |= uint64_t {1} << i;
		}
	}
	return bits;
}

} // namespace Libs::Graphics::Psm::MetaRules
