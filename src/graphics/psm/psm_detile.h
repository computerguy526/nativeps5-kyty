#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_DETILE_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_DETILE_H_

// psmetal: guest (tiled or linear) texture memory -> linear regions -> a private MTLTexture.
//
// Every GFX10 block family of guest_gpu/tile.* is XOR-separable: the byte offset of element (x, y, z)
// in its block is X[x] ^ Y[y] ^ Z[z] (with the pipe/bank bits of the block coordinates folded in).
// So one kernel per element size and a table per (family, element size) detiles all of them, and the
// tables come from the CPU functions guest_gpu already has.

#include "graphics/guest_gpu/tile.h"
#include "graphics/psm/psm_format.h"

#include <cstdint>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::Psm {

struct TextureLayoutDesc {
	Prospero::BufferFormat format = Prospero::BufferFormat::kInvalid;
	Prospero::TileMode     tile   = Prospero::TileMode::kLinear;
	uint32_t               width = 1, height = 1;
	uint32_t               depth         = 1; // volume
	uint32_t               layers        = 1;
	uint32_t               layout_levels = 1; // levels the guest layout holds (T# MAX_MIP + 1)
	uint32_t               levels        = 1; // levels uploaded (<= layout_levels)
	bool                   volume        = false;
};

// One copy into the texture.
struct DetileRegion {
	uint64_t tiled_offset = 0; // from the surface base
	uint64_t tiled_size   = 0;
	uint64_t linear_offset = 0; // in the staging bytes; linear plans: in the surface itself
	uint32_t level = 0, slice = 0, z = 0;
	uint32_t width = 0, height = 0, depth = 1; // elements (4x4 blocks for BC)
	uint32_t texel_width = 0, texel_height = 0;
	uint32_t pitch_bytes = 0, slice_bytes = 0; // of the linear side
	uint32_t blocks_per_row = 0, surface_z = 0;
	uint32_t tail_x = 0, tail_y = 0;
	bool     tail = false;
};

struct DetilePlan {
	bool                      linear = false; // no detiling: the regions are copied from guest memory
	TileBlockLayout           block;
	uint32_t                  bytes         = 0; // per element
	uint64_t                  staging_bytes = 0;
	uint64_t                  guest_bytes   = 0; // all layers
	uint64_t                  slice_stride  = 0; // guest bytes from one array layer to the next
	uint32_t                  align         = 256; // guest base alignment
	std::vector<DetileRegion> regions;
};

// False: a layout the tiler does not know.
bool BuildDetilePlan(const TextureLayoutDesc& desc, DetilePlan& out);
// Keeps the levels from `first` on; they become levels 0, 1, ... of a texture that holds no finer
// ones. guest_bytes becomes the bytes from the surface's start that the rest reads (a chain is
// stored smallest level first). Single-layer 2D plans.
void TrimDetilePlan(DetilePlan& plan, uint32_t first);
// guest_bytes / align only (no regions).
bool TextureGuestSize(const TextureLayoutDesc& desc, uint64_t& bytes, uint32_t& align);

// Table layout: X[DetileTableX], Y[DetileTableX], Z[DetileTableZ]. Never freed. nullptr: no such
// family/size.
inline constexpr uint32_t DetileTableX = 16384;
inline constexpr uint32_t DetileTableZ = 8192;
const uint32_t* DetileTable(TileBlockFamily family, uint32_t bytes_per_element);

// CPU reference: staging must hold plan.staging_bytes.
void DetileCpu(const DetilePlan& plan, const uint8_t* tiled, uint8_t* staging);
// The inverse (tests).
void TileCpu(const DetilePlan& plan, const uint8_t* staging, uint8_t* tiled);

#ifdef __OBJC__
// Encodes plan's detile from src (guest bytes at src_offset, src_size valid ones) into dst at
// dst_offset (256-byte aligned). Regions past src_size are left out. Returns whether all fit.
bool EncodeDetile(id<MTLComputeCommandEncoder> encoder, const DetilePlan& plan, id<MTLBuffer> src,
                  uint64_t src_offset, uint64_t src_size, id<MTLBuffer> dst, uint64_t dst_offset,
                  UploadTransform transform);
// A linear plan with a transform (an identity copy through the kernel).
// Copies every region from `buffer` (staging at offset, or guest memory for linear plans) into the
// texture. first_layer: texture slice of the plan's layer 0.
bool EncodeTextureCopies(id<MTLBlitCommandEncoder> encoder, const DetilePlan& plan,
                         id<MTLBuffer> buffer, uint64_t offset, uint64_t size,
                         id<MTLTexture> texture);
// The other way: the texture's levels and slices into `buffer`, where EncodeTextureCopies takes
// them from.
bool EncodeTextureReads(id<MTLBlitCommandEncoder> encoder, const DetilePlan& plan,
                        id<MTLBuffer> buffer, uint64_t offset, uint64_t size,
                        id<MTLTexture> texture);
// EncodeDetile's inverse: the staging bytes at src_offset into the guest's tiled ones.
bool EncodeTile(id<MTLComputeCommandEncoder> encoder, const DetilePlan& plan, id<MTLBuffer> src,
                uint64_t src_offset, id<MTLBuffer> tiled, uint64_t tiled_offset,
                uint64_t tiled_size);
void DetileInit(id<MTLDevice> device);
#endif

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_DETILE_H_
