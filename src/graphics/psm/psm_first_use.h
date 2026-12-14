#ifndef KYTY_GRAPHICS_PSM_FIRST_USE_H_
#define KYTY_GRAPHICS_PSM_FIRST_USE_H_

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_memgov.h"

#include <algorithm>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::Psm::FirstUse {

struct Options {
	bool targets         = false; // NPS5_PSM_ZERO_NEW_TARGETS
	bool short_uploads   = false; // NPS5_PSM_ZERO_SHORT_UPLOADS
	bool all_textures    = false; // NPS5_PSM_ZERO_NEW_TEXTURES (superset: also blit-zeroes non-RT private textures)
	bool alias_clear_all = false; // NPS5_PSM_ALIAS_CLEAR_ALL (partial/multi-target/sampled alias invalidation + full-subresource clear)
};

inline Options FromEnv() {
	return {EnvBool("NPS5_PSM_ZERO_NEW_TARGETS", false), EnvBool("NPS5_PSM_ZERO_SHORT_UPLOADS", false),
	        EnvBool("NPS5_PSM_ZERO_NEW_TEXTURES", false), EnvBool("NPS5_PSM_ALIAS_CLEAR_ALL", false)};
}

// Reusable shared zero buffer strip cap for non-renderable private textures (RGB9E5Float, BC*, ShaderRead-only).
constexpr uint64_t ZeroStripBytes = 1ull << 20u;

struct BlitZeroCopy {
	uint32_t level        = 0;
	uint32_t slice        = 0;
	uint32_t origin_y     = 0;
	uint32_t origin_z     = 0;
	uint32_t texel_width  = 0;
	uint32_t texel_height = 0;
	uint32_t row_bytes    = 0;
	uint32_t image_bytes  = 0;
};

// Plans strip-by-strip blit zero copies for every mip level and slice/depth plane of a non-MSAA texture.
// Strip origins are always block-aligned and heights are either block-aligned or reach the mip's edge.
// Returns the required zero-buffer byte size (0 on invalid inputs).
inline uint64_t BuildBlitZeroPlan(uint32_t width, uint32_t height, uint32_t depth, uint32_t layers,
                                  uint32_t levels, uint32_t element_bytes, uint32_t block, bool volume,
                                  uint64_t strip_bytes, std::vector<BlitZeroCopy>& out) {
	out.clear();
	if (width == 0 || height == 0 || depth == 0 || layers == 0 || levels == 0 || element_bytes == 0 ||
	    block == 0) {
		return 0;
	}
	const uint64_t strip = std::max<uint64_t>(strip_bytes, 1u);
	uint64_t       needed = 0;
	for (uint32_t mip = 0; mip < levels; ++mip) {
		const uint32_t tw = std::max(width >> mip, 1u);
		const uint32_t th = std::max(height >> mip, 1u);
		const uint32_t td = volume ? std::max(depth >> mip, 1u) : 1u;
		const uint32_t bw = (tw + block - 1u) / block;
		const uint32_t bh = (th + block - 1u) / block;
		const uint64_t row = uint64_t {bw} * element_bytes;
		if (row == 0 || row > UINT32_MAX) {
			out.clear();
			return 0;
		}
		const uint32_t max_rows = static_cast<uint32_t>(std::clamp<uint64_t>(strip / row, 1u, bh));
		const uint32_t slices   = volume ? td : layers;
		for (uint32_t s = 0; s < slices; ++s) {
			for (uint32_t by = 0; by < bh; by += max_rows) {
				const uint32_t strip_b = std::min(max_rows, bh - by);
				const uint32_t oy      = by * block;
				const uint32_t copy_th = std::min(strip_b * block, th - oy);
				const uint64_t img     = row * strip_b;
				if (img > UINT32_MAX) {
					out.clear();
					return 0;
				}
				needed = std::max(needed, img);
				out.push_back({mip, volume ? 0u : s, oy, volume ? s : 0u, tw, copy_th,
				               static_cast<uint32_t>(row), static_cast<uint32_t>(img)});
			}
		}
	}
	return needed;
}

struct TargetSpan {
	uint64_t uid          = 0;
	uint64_t address      = 0;
	uint64_t size         = 0;
	uint64_t write_serial = 0;
	uint32_t width = 0, height = 0, depth = 1, samples = 1, bytes = 0;
	bool     volume = false, is_depth_or_stencil = false, is_float = false;
};

enum class AliasAction : uint8_t { Keep, CopyReinterpret, Clear };

struct AliasResult {
	AliasAction action        = AliasAction::Keep;
	uint64_t    newest_serial = 0;
	uint64_t    copy_uid      = 0;
};

// Decides whether a GPU-written surface `s` has been superseded in guest memory by newer targets.
// strict == false matches the default single-target whole-cover rule (ResolveAlias).
// strict == true (NPS5_PSM_ALIAS_CLEAR_ALL) also catches cross-boundary partial overlap
// (MemGov::ReachedFromOutside) and multi-target full coverage (MemGov::CoveredBytes >= s.size),
// while never falsely invalidating a surface when a sub-mip/sub-slice target lies strictly inside it.
inline AliasResult EvaluateAlias(const TargetSpan& s, std::span<const TargetSpan> targets, bool strict) {
	if (s.size == 0) {
		return {};
	}
	const TargetSpan* newest_whole   = nullptr;
	const TargetSpan* newest_reached = nullptr;
	uint64_t          newest_any     = 0;
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	for (const auto& t: targets) {
		if (t.uid == s.uid || t.size == 0 || t.write_serial <= s.write_serial) {
			continue;
		}
		if (t.address >= s.address + s.size || s.address >= t.address + t.size) {
			continue;
		}
		const bool whole = t.address <= s.address && t.address + t.size >= s.address + s.size;
		if (whole) {
			if (newest_whole == nullptr || t.write_serial > newest_whole->write_serial) {
				newest_whole = &t;
			}
		}
		if (strict) {
			if (!whole && MemGov::ReachedFromOutside(s.address, s.size, t.address, t.size)) {
				if (newest_reached == nullptr || t.write_serial > newest_reached->write_serial) {
					newest_reached = &t;
				}
			}
			ranges.emplace_back(t.address, t.address + t.size);
			newest_any = std::max(newest_any, t.write_serial);
		}
	}
	if (!strict) {
		if (newest_whole == nullptr) {
			return {};
		}
		const bool same = newest_whole->address == s.address && newest_whole->bytes == s.bytes &&
		                  newest_whole->samples == s.samples && newest_whole->width == s.width &&
		                  newest_whole->height == s.height && newest_whole->volume == s.volume &&
		                  (!s.volume || newest_whole->depth == s.depth);
		if (!same || (newest_whole->is_float && s.is_float) || s.samples > 1 ||
		    s.is_depth_or_stencil || newest_whole->is_depth_or_stencil) {
			return {AliasAction::Clear, newest_whole->write_serial, 0};
		}
		return {AliasAction::CopyReinterpret, newest_whole->write_serial, newest_whole->uid};
	}
	const bool covered = newest_whole == nullptr && newest_reached == nullptr && !ranges.empty() &&
	                     MemGov::CoveredBytes(s.address, s.address + s.size, ranges) >= s.size;
	if (newest_whole == nullptr && newest_reached == nullptr && !covered) {
		return {};
	}
	const uint64_t serial = std::max({newest_whole != nullptr ? newest_whole->write_serial : uint64_t {0},
	                                  newest_reached != nullptr ? newest_reached->write_serial : uint64_t {0},
	                                  covered ? newest_any : uint64_t {0}});
	if (newest_whole != nullptr && newest_whole->write_serial == serial) {
		const bool same = newest_whole->address == s.address && newest_whole->bytes == s.bytes &&
		                  newest_whole->samples == s.samples && newest_whole->width == s.width &&
		                  newest_whole->height == s.height && newest_whole->volume == s.volume &&
		                  (!s.volume || newest_whole->depth == s.depth);
		if (same && !(newest_whole->is_float && s.is_float) && s.samples == 1 &&
		    !s.is_depth_or_stencil && !newest_whole->is_depth_or_stencil) {
			return {AliasAction::CopyReinterpret, newest_whole->write_serial, newest_whole->uid};
		}
	}
	return {AliasAction::Clear, serial, 0};
}

// Split a short first upload using EncodeRegions' guest bounds, even for transformed
// linear plans. Keep the staging offsets of valid regions. All missing regions can
// read the same zero bytes. Return the largest required span including row padding.
template <class Regions>
uint64_t SplitMissing(Regions& valid, Regions& missing, uint64_t available) {
	uint64_t bytes = 0;
	std::erase_if(valid, [&](const auto& r) {
		if (r.tiled_offset <= available && r.tiled_size <= available - r.tiled_offset) {
			return false;
		}
		missing.push_back(r);
		missing.back().linear_offset = 0;
		bytes = std::max(bytes, uint64_t {r.slice_bytes} * r.depth);
		return true;
	});
	return bytes;
}

#ifdef __OBJC__
inline void EncodeBlitZero(id<MTLBlitCommandEncoder> blit, id<MTLTexture> texture, id<MTLBuffer> zero_buffer,
                           const std::vector<BlitZeroCopy>& copies) {
	for (const auto& c: copies) {
		[blit copyFromBuffer:zero_buffer
		           sourceOffset:0
		      sourceBytesPerRow:c.row_bytes
		    sourceBytesPerImage:c.image_bytes
		             sourceSize:MTLSizeMake(c.texel_width, c.texel_height, 1)
		              toTexture:texture
		       destinationSlice:c.slice
		       destinationLevel:c.level
		      destinationOrigin:MTLOriginMake(0, c.origin_y, c.origin_z)];
	}
}

// A single layered pass per mip. An array keeps its layers at every mip,
// whereas a volume has fewer depth planes at coarser levels.
inline MTLRenderPassAttachmentDescriptor* ZeroAttachment(MTLRenderPassDescriptor* pass, MTLPixelFormat format,
                                                        NSUInteger mip, NSUInteger layers, NSUInteger depth) {
	pass.renderTargetArrayLength = std::max(layers, depth >> mip);
	MTLRenderPassAttachmentDescriptor* a;
	switch (format) {
		case MTLPixelFormatDepth16Unorm:
		case MTLPixelFormatDepth32Float:
			a = pass.depthAttachment;
			pass.depthAttachment.clearDepth = 0;
			break;
		case MTLPixelFormatStencil8:
			a = pass.stencilAttachment;
			pass.stencilAttachment.clearStencil = 0;
			break;
		default:
			a = pass.colorAttachments[0];
			pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
			break;
	}
	a.level       = mip;
	a.loadAction  = MTLLoadActionClear;
	a.storeAction = MTLStoreActionStore;
	return a;
}

// The upload command buffer runs before the main one. Clear before guest
// uploads and Recreate's overlap copy. Leave freshness and write tracking alone.
inline bool ClearTarget(id<MTLCommandBuffer> cb, id<MTLTexture> texture) {
	for (NSUInteger mip = 0; mip < texture.mipmapLevelCount; ++mip) {
		auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
		ZeroAttachment(pass, texture.pixelFormat, mip, texture.arrayLength, texture.depth).texture = texture;
		id<MTLRenderCommandEncoder> encoder = [cb renderCommandEncoderWithDescriptor:pass];
		if (encoder == nil) {
			return false;
		}
		[encoder endEncoding];
	}
	return true;
}
#endif

} // namespace Libs::Graphics::Psm::FirstUse
#endif
