// SPDX-License-Identifier: GPL-2.0-only
// psm: segment pointers (keel-gmem A2, measured first by tests/psm/val/ptr_ab.mm). A text pass over the MSL of a kernel that
// reads guest pointers: get_bda_pointer first tests up to K affine segments (guest [lo, lo+span) = GPU [gpu, gpu+span), one
// subtract, one compare, one add each) and falls back to the page table, today's body, for every other address.
//
// No new binding: the segment block sits in the page table buffer behind its 2^26 entries (the table is indexed by
// guest >> 14 and guest addresses are below 2^40), three ulongs a segment: lo, span, gpu. span 0 = unused. The block is
// written by whoever builds the table (psm_memory), never by the shader. A segment must lie inside one buffer and its ends
// are 16 KiB aligned, so a read of at most 8 bytes at 4-byte alignment never straddles its end.
#pragma once

#include <cstdint>
#include <string>

namespace Libs::Graphics::Psm {

inline constexpr uint64_t SegmentBlockIndex = 1ull << 26; // entry index of segment 0's `lo` in the page table buffer
inline constexpr uint32_t SegmentWords      = 3;          // ulongs a segment
inline constexpr uint32_t SegmentMax        = 8;
inline constexpr uint32_t SegmentPointerCount = 4; // tested by SpirvToMsl with ShaderFlagSegmentPtr (one text variant; K = 1, 2 are for ptr_ab)

// Rewrites the definition of get_bda_pointer in `msl` (renames it psm_ptr_table, adds the wrapper with `segments` tests,
// 1..SegmentMax). Returns false and leaves the text alone when there is no such function of the expected form.
bool MslSegmentPointers(std::string& msl, uint32_t segments);

} // namespace Libs::Graphics::Psm
