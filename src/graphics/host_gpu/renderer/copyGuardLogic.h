#pragma once

// nps5 ryrtfault2 KYTY_COPY_GUARD (renderer/copyGuard.h): the bounds rules of transfer commands,
// pure logic (no Vulkan headers; tests/CopyGuardTests.cpp, synthetic values). Metal API validation
// in a PPSA34056 RT run (rp2, 12-08) saw a texture-to-buffer copy of 1,762,560 bytes into a
// 131,072-byte buffer, the buffer-to-buffer copy that read them back, a depth+stencil image copied
// with both aspects in one region, and blits 4 texels wide into 2-texel mips. On Metal such a copy
// writes or reads outside its allocation: other allocations' memory, or a GPU address fault when
// the bytes past it are not mapped. Vulkan forbids all of them
// (VUID-vkCmdCopyImageToBuffer-pRegions-00183, VUID-VkBufferImageCopy-aspectMask-00212,
// VUID-vkCmdCopyBuffer-size-00115 / -00116, ...-imageOffset-00197/-00198).

#include <algorithm>
#include <cstdint>

namespace Libs::Graphics::CopyGuardLogic {

enum class Violation : uint8_t {
	None,
	BufferOverrun, // the region's buffer footprint ends past the buffer
	ImageOutside,  // the image region leaves the mip level (offset + extent > level size) or the
	               // layers
	AspectMask,    // not exactly one aspect bit for a depth/stencil format (or no bit)
	SourceOverrun, // buffer copy: source range past the source buffer
	TargetOverrun, // buffer copy: destination range past the destination buffer
	StagingSlices, // image copy: KosmicKrisp's texture -> buffer -> texture path would copy more
	               // than one slice through a temporary buffer sized for one (see
	               // ThroughBufferSlices below)
	Count,
};

[[nodiscard]] constexpr const char* ViolationName(Violation v) noexcept {
	constexpr const char* names[] = {"none",          "buffer-overrun", "image-outside",
	                                 "aspect-mask",   "source-overrun", "target-overrun",
	                                 "staging-slices"};
	return static_cast<uint32_t>(v) < static_cast<uint32_t>(Violation::Count)
	           ? names[static_cast<uint32_t>(v)]
	           : "?";
}

// What the copy needs to know about the image (from its create info) and the copied aspect's texel
// block.
struct Image {
	uint32_t width = 1, height = 1, depth = 1; // level 0 texels
	uint32_t levels = 1, layers = 1;
	uint32_t block_w = 1, block_h = 1; // texel block of the copied aspect (4x4 for BC)
	uint32_t block_bytes =
	    0; // bytes of one block in the buffer for the copied aspect (0 = unknown)
	bool depth_stencil = false; // the format has a depth AND a stencil aspect
};

// VkBufferImageCopy, plain.
struct Region {
	uint64_t buffer_offset = 0;
	uint32_t row_length = 0, image_height = 0; // 0 = tightly packed
	uint32_t aspect_bits = 0;                  // VkImageAspectFlags
	uint32_t level = 0, base_layer = 0, layer_count = 1;
	int32_t  x = 0, y = 0, z = 0;
	uint32_t w = 0, h = 0, d = 0;
};

constexpr uint32_t AspectColor = 1u, AspectDepth = 2u, AspectStencil = 4u;

[[nodiscard]] constexpr uint32_t LevelSize(uint32_t base, uint32_t level) noexcept {
	return level >= 32u ? 1u : std::max<uint32_t>(base >> level, 1u);
}

// One past the last byte the region touches in the buffer (Vulkan "Buffer and Image Addressing").
[[nodiscard]] constexpr uint64_t BufferEnd(const Region& r, const Image& img) noexcept {
	if (r.w == 0 || r.h == 0 || r.d == 0 || r.layer_count == 0 || img.block_bytes == 0) {
		return r.buffer_offset;
	}
	const uint64_t bw         = std::max<uint32_t>(img.block_w, 1u);
	const uint64_t bh         = std::max<uint32_t>(img.block_h, 1u);
	const uint64_t row_texels = r.row_length != 0 ? r.row_length : r.w;
	const uint64_t rows_tex   = r.image_height != 0 ? r.image_height : r.h;
	const uint64_t row_blocks = (row_texels + bw - 1) / bw;
	const uint64_t img_rows   = (rows_tex + bh - 1) / bh;
	const uint64_t slices     = static_cast<uint64_t>(r.d) * r.layer_count;
	const uint64_t last_row   = (r.h + bh - 1) / bh;
	const uint64_t last_cols  = (r.w + bw - 1) / bw;
	const uint64_t blocks     = ((slices - 1) * img_rows + (last_row - 1)) * row_blocks + last_cols;
	return r.buffer_offset + blocks * img.block_bytes;
}

// A buffer <-> image region. buffer_size 0 = unknown buffer: only the image side is checked.
[[nodiscard]] constexpr Violation CheckBufferImage(const Region& r, uint64_t buffer_size,
                                                   const Image& img) noexcept {
	const uint32_t aspects = r.aspect_bits & (AspectColor | AspectDepth | AspectStencil);
	if (aspects == 0 || (img.depth_stencil && aspects != AspectDepth && aspects != AspectStencil)) {
		return Violation::AspectMask;
	}
	if (r.level >= img.levels || r.base_layer >= img.layers ||
	    r.layer_count > img.layers - r.base_layer) {
		return Violation::ImageOutside;
	}
	if (r.x < 0 || r.y < 0 || r.z < 0) return Violation::ImageOutside;
	const uint64_t lw = LevelSize(img.width, r.level), lh = LevelSize(img.height, r.level),
	               ld = LevelSize(img.depth, r.level);
	if (uint64_t(uint32_t(r.x)) + r.w > lw || uint64_t(uint32_t(r.y)) + r.h > lh ||
	    uint64_t(uint32_t(r.z)) + r.d > ld) {
		return Violation::ImageOutside;
	}
	if (buffer_size != 0 && BufferEnd(r, img) > buffer_size) return Violation::BufferOverrun;
	return Violation::None;
}

// KYTY_COPY_GUARD=2: an image region that leaves its level only by its extent (offset inside the
// level) is clamped to the level. For block formats the buffer rows stay the same blocks (ceil(w /
// block) does not change when only the rounded-up tail goes). Returns true when the clamped region
// is valid (`r` changed), false otherwise (`r` unchanged).
[[nodiscard]] constexpr bool ClampToLevel(Region& r, uint64_t buffer_size,
                                          const Image& img) noexcept {
	if (CheckBufferImage(r, buffer_size, img) != Violation::ImageOutside) return false;
	if (r.level >= img.levels || r.base_layer >= img.layers ||
	    r.layer_count > img.layers - r.base_layer)
		return false;
	if (r.x < 0 || r.y < 0 || r.z < 0) return false;
	const uint32_t lw = LevelSize(img.width, r.level), lh = LevelSize(img.height, r.level),
	               ld = LevelSize(img.depth, r.level);
	if (uint32_t(r.x) >= lw || uint32_t(r.y) >= lh || uint32_t(r.z) >= ld) return false;
	Region c = r;
	c.w      = std::min(r.w, lw - uint32_t(r.x));
	c.h      = std::min(r.h, lh - uint32_t(r.y));
	c.d      = std::min(r.d, ld - uint32_t(r.z));
	if (CheckBufferImage(c, buffer_size, img) != Violation::None) return false;
	r = c;
	return true;
}

// A buffer -> buffer region. Sizes 0 = unknown buffer (that side not checked).
[[nodiscard]] constexpr Violation CheckBufferCopy(uint64_t src_offset, uint64_t dst_offset,
                                                  uint64_t size, uint64_t src_size,
                                                  uint64_t dst_size) noexcept {
	if (src_size != 0 && (src_offset > src_size || size > src_size - src_offset))
		return Violation::SourceOverrun;
	if (dst_size != 0 && (dst_offset > dst_size || size > dst_size - dst_offset))
		return Violation::TargetOverrun;
	return Violation::None;
}

// ---- vkCmdCopyImage on KosmicKrisp's texture -> buffer -> texture path (ryrtfault3) ----
// KK (kk_cmd_copy.c, upstream mesa 03ac14a, not patched by us) copies an image region whose two
// images differ in format or sample count through a temporary buffer: kk_CmdCopyImage2 sizes it as
// ONE 2D slice per array layer (slice bytes * srcSubresource.layerCount, from a 128 KiB command
// upload BO when that fits), but copy_through_buffer then copies extent.depth slices of a 3D image
// (sourceSize.depth = extent.depth, bytesPerImage = slice bytes): a 3D region of depth D writes D -
// 1 slices PAST the temporary buffer (other command buffers' upload data, or unmapped memory) and
// reads them back. For 2D <-> 3D regions it passes sourceSize.depth = layers for a single 2D slice
// (KK TODO: "not handled"). Metal API validation, PPSA34056 RT run rp2 12-08:
// "totalBytesUsed(1762560) must be <= [destinationBuffer length](131072)". Fix (KYTY_COPY_SLICES=1,
// or KYTY_COPY_GUARD=2): such a region is recorded as one region per slice (depth 1, one layer); KK
// sizes and copies each of those correctly.

// VkImageCopy, plain. Layer count kRemainingLayers = VK_REMAINING_ARRAY_LAYERS.
struct ImageCopy {
	uint32_t src_aspect = 0, src_level = 0, src_base_layer = 0, src_layer_count = 1;
	uint32_t dst_aspect = 0, dst_level = 0, dst_base_layer = 0, dst_layer_count = 1;
	int32_t  src_x = 0, src_y = 0, src_z = 0;
	int32_t  dst_x = 0, dst_y = 0, dst_z = 0;
	uint32_t w = 0, h = 0, d = 1;
};

// What the split needs to know about each image (from its create info).
struct CopyImageSide {
	bool     is_3d   = false;
	uint32_t format  = 0; // VkFormat
	uint32_t samples = 1;
	uint32_t layers  = 1; // arrayLayers
};

constexpr uint32_t kRemainingLayers = 0xFFFFFFFFu;
constexpr uint32_t kMaxSlices       = 2048u; // Metal: max 3D depth and max array length

// KK takes the buffer path when the formats or the sample counts differ
// (can_do_image_to_image_copy; its 1D compressed case is not reached: Kyty creates no 1D images).
// Same-format copies go texture -> texture (correct).
[[nodiscard]] constexpr bool ThroughBuffer(const CopyImageSide& src,
                                           const CopyImageSide& dst) noexcept {
	return src.format != dst.format || src.samples != dst.samples;
}

[[nodiscard]] constexpr uint32_t ResolveLayers(uint32_t count, uint32_t base,
                                               uint32_t layers) noexcept {
	if (count != kRemainingLayers) return count;
	return base < layers ? layers - base : 0u;
}

// How many slices KK would push through its one-slice temporary buffer for this region: 1 = record
// as is (also for every region KK copies texture -> texture, and for empty or absurd regions, which
// are left to Vulkan).
[[nodiscard]] constexpr uint32_t ThroughBufferSlices(const ImageCopy& r, const CopyImageSide& src,
                                                     const CopyImageSide& dst) noexcept {
	if (!ThroughBuffer(src, dst) || r.w == 0 || r.h == 0) return 1;
	uint32_t n = 1;
	if (src.is_3d && dst.is_3d) {
		n = r.d;
	} else if (!src.is_3d && dst.is_3d) {
		n = ResolveLayers(r.src_layer_count, r.src_base_layer, src.layers); // 2D layers -> 3D depth
	} else if (src.is_3d && !dst.is_3d) {
		n = ResolveLayers(r.dst_layer_count, r.dst_base_layer, dst.layers); // 3D depth -> 2D layers
	}
	return n == 0 || n > kMaxSlices ? 1 : n;
}

// Slice i (< ThroughBufferSlices) of the region: depth 1, one layer on a 2D side, offsets / base
// layers advanced by i.
[[nodiscard]] constexpr ImageCopy ThroughBufferSlice(const ImageCopy& r, const CopyImageSide& src,
                                                     const CopyImageSide& dst,
                                                     uint32_t             i) noexcept {
	ImageCopy s = r;
	s.d         = 1;
	if (src.is_3d) {
		s.src_z = r.src_z + static_cast<int32_t>(i);
	} else {
		s.src_base_layer  = r.src_base_layer + i;
		s.src_layer_count = 1;
	}
	if (dst.is_3d) {
		s.dst_z = r.dst_z + static_cast<int32_t>(i);
	} else {
		s.dst_base_layer  = r.dst_base_layer + i;
		s.dst_layer_count = 1;
	}
	return s;
}

// KK's temporary buffer for the region (what it allocates) and what its blits use, in bytes, for a
// source texel block of block_bytes over block_w x block_h texels (report only; KK sizes with the
// plane's full format).
struct StagingBytes {
	uint64_t allocated = 0, used = 0;
};
[[nodiscard]] constexpr StagingBytes
ThroughBufferBytes(const ImageCopy& r, const CopyImageSide& src, const CopyImageSide& dst,
                   uint32_t block_w, uint32_t block_h, uint32_t block_bytes) noexcept {
	const uint64_t bw    = std::max<uint32_t>(block_w, 1u);
	const uint64_t bh    = std::max<uint32_t>(block_h, 1u);
	const uint64_t slice = ((r.w + bw - 1) / bw) * ((r.h + bh - 1) / bh) * block_bytes;
	const uint64_t src_layers =
	    src.is_3d ? 1u : ResolveLayers(r.src_layer_count, r.src_base_layer, src.layers);
	const uint32_t n = ThroughBufferSlices(r, src, dst);
	StagingBytes   b;
	b.allocated = slice * src_layers;
	b.used      = slice * (n > 1 ? n : src_layers);
	return b;
}

} // namespace Libs::Graphics::CopyGuardLogic
