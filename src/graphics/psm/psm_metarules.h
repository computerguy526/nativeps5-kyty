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

} // namespace Libs::Graphics::Psm::MetaRules
