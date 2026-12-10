#include "graphics/psm/psm_detile.h"

#include "graphics/guest_gpu/gpu_format.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>

namespace Libs::Graphics::Psm {
namespace {

constexpr uint32_t FamilyCount = static_cast<uint32_t>(TileBlockFamily::Count);

uint64_t AlignUp(uint64_t value, uint64_t align) {
	return (value + align - 1) / align * align;
}

struct Tables {
	std::once_flag              once;
	std::unique_ptr<uint32_t[]> data;
};
Tables g_tables[FamilyCount][5];

void FillTable(Tables& table, TileBlockFamily family, uint32_t bytes) {
	TileBlockLayout block {};
	if (!TileGetBlockLayout(family, bytes, block)) {
		return;
	}
	auto data = std::make_unique<uint32_t[]>(2u * DetileTableX + DetileTableZ);
	const bool thick = block.block_depth > 1;
	for (uint32_t i = 0; i < DetileTableX; i++) {
		uint32_t in = 0, bank = 0;
		if (!TileGetBlockOffset(block, i % block.block_width, 0, 0, in) ||
		    !TileGetBlockXor(block, i / block.block_width, 0, 0, bank)) {
			return;
		}
		data[i] = in ^ bank;
		if (!TileGetBlockOffset(block, 0, i % block.block_height, 0, in) ||
		    !TileGetBlockXor(block, 0, i / block.block_height, 0, bank)) {
			return;
		}
		data[DetileTableX + i] = in ^ bank;
	}
	for (uint32_t i = 0; i < DetileTableZ; i++) {
		uint32_t value = 0;
		if (thick) {
			if (!TileGetBlockOffset(block, 0, 0, i % block.block_depth, value)) {
				return;
			}
		} else if (!TileGetBlockXor(block, 0, 0, i, value)) {
			return;
		}
		data[2u * DetileTableX + i] = value;
	}
	table.data = std::move(data);
}

uint32_t LevelDim(uint32_t base, uint32_t level) {
	return std::max(base >> level, 1u);
}

// Linear images: the level offsets of one slice.
bool LinearLayout(const TextureLayoutDesc& desc, TileSizeAlign& total, TileSizeOffset (&levels)[16],
                  TilePaddedSize (&padded)[16]) {
	TileTextureElementLayout element {};
	if (!TileGetTextureElementLayout(desc.format, element) || desc.layout_levels == 0 ||
	    desc.layout_levels > 16) {
		return false;
	}
	TileGetTextureSize(desc.format, desc.width, desc.height, desc.layout_levels,
	                   Prospero::TileMode::kLinear, &total, levels, padded);
	return total.size != 0;
}

bool TiledLayout(const TextureLayoutDesc& desc, TileSurfaceLayout& surface) {
	const TileSurfaceDescription description {
	    desc.format,
	    desc.tile,
	    desc.volume ? TileSurfaceDimension::Dim3D : TileSurfaceDimension::Dim2D,
	    desc.width,
	    desc.height,
	    desc.volume ? desc.depth : 1u,
	    desc.layout_levels,
	    desc.volume ? 1u : desc.layers,
	};
	return TileGetTiledTextureLayout(description, surface);
}

} // namespace

const uint32_t* DetileTable(TileBlockFamily family, uint32_t bytes) {
	const auto f = static_cast<uint32_t>(family);
	if (f >= FamilyCount || !std::has_single_bit(bytes) || bytes > 16) {
		return nullptr;
	}
	auto& table = g_tables[f][std::countr_zero(bytes)];
	std::call_once(table.once, [&] { FillTable(table, family, bytes); });
	return table.data.get();
}

bool TextureGuestSize(const TextureLayoutDesc& desc, uint64_t& bytes, uint32_t& align) {
	if (desc.tile == Prospero::TileMode::kLinear) {
		TileSizeAlign  total {};
		TileSizeOffset levels[16] {};
		TilePaddedSize padded[16] {};
		if (!LinearLayout(desc, total, levels, padded)) {
			return false;
		}
		bytes = static_cast<uint64_t>(total.size) * (desc.volume ? desc.depth : desc.layers);
		align = 256;
		return true;
	}
	TileSurfaceLayout surface {};
	if (!TiledLayout(desc, surface)) {
		return false;
	}
	bytes = surface.total_size;
	align = surface.texture.block.block_size;
	return true;
}

bool BuildDetilePlan(const TextureLayoutDesc& desc, DetilePlan& out) {
	out = {};
	if (desc.width == 0 || desc.height == 0 || desc.levels == 0 || desc.layout_levels == 0 ||
	    desc.layout_levels > 16 || desc.layers == 0 || desc.depth == 0 ||
	    desc.width > 16384 || desc.height > 16384 || desc.depth > 8192 || desc.layers > 8192) {
		return false;
	}
	const auto levels = std::min(desc.levels, desc.layout_levels);
	const auto slices = [&](uint32_t level) {
		return desc.volume ? LevelDim(desc.depth, level) : desc.layers;
	};

	if (desc.tile == Prospero::TileMode::kLinear) {
		TileTextureElementLayout element {};
		TileSizeAlign            total {};
		TileSizeOffset           level_sizes[16] {};
		TilePaddedSize           padded[16] {};
		if (!TileGetTextureElementLayout(desc.format, element) ||
		    !LinearLayout(desc, total, level_sizes, padded)) {
			return false;
		}
		out.linear       = true;
		out.bytes        = element.bytes;
		out.slice_stride = total.size;
		out.guest_bytes  = static_cast<uint64_t>(total.size) * (desc.volume ? desc.depth : desc.layers);
		for (uint32_t level = 0; level < levels; level++) {
			for (uint32_t slice = 0; slice < slices(level); slice++) {
				DetileRegion region {};
				region.tiled_offset = level_sizes[level].offset + uint64_t {slice} * total.size;
				region.linear_offset = region.tiled_offset;
				region.level         = level;
				region.slice         = desc.volume ? 0 : slice;
				region.z             = desc.volume ? slice : 0;
				region.texel_width   = LevelDim(desc.width, level);
				region.texel_height  = LevelDim(desc.height, level);
				region.width  = (region.texel_width + element.texel_width - 1) / element.texel_width;
				region.height = (region.texel_height + element.texel_height - 1) / element.texel_height;
				// Linear BC mips: the pitch floor of 32 texels is in padded_size.
				region.pitch_bytes = static_cast<uint32_t>(
				    AlignUp(std::max(padded[level].width / element.texel_width, 1u) * element.bytes,
				            element.bytes));
				region.slice_bytes = region.pitch_bytes * region.height;
				region.tiled_size =
				    uint64_t {region.pitch_bytes} * (region.height - 1) + region.width * element.bytes;
				out.regions.push_back(region);
			}
		}
		return true;
	}

	TileSurfaceLayout surface {};
	if (!TiledLayout(desc, surface)) {
		return false;
	}
	const auto& texture = surface.texture;
	const auto& block   = texture.block;
	if (DetileTable(block.family, block.bytes_per_element) == nullptr) {
		return false;
	}
	out.block        = block;
	out.bytes        = block.bytes_per_element;
	out.align        = block.block_size;
	out.guest_bytes  = surface.total_size;
	out.slice_stride = surface.block_slice_size;
	const uint32_t slices_per_copy = desc.volume ? block.block_depth : 1u;
	uint64_t       staging         = 0;
	for (uint32_t level = 0; level < levels; level++) {
		const auto& mip   = surface.mips[level];
		const auto  count = slices(level);
		for (uint32_t slice = 0; slice < count; slice += slices_per_copy) {
			DetileRegion region {};
			region.tiled_offset =
			    mip.offset + uint64_t {slice / slices_per_copy} * surface.block_slice_size;
			region.tiled_size   = mip.size;
			region.level        = level;
			region.slice        = desc.volume ? 0 : slice;
			region.z            = desc.volume ? slice : 0;
			region.texel_width  = LevelDim(desc.width, level);
			region.texel_height = LevelDim(desc.height, level);
			region.width  = (region.texel_width + texture.texel_width - 1) / texture.texel_width;
			region.height = (region.texel_height + texture.texel_height - 1) / texture.texel_height;
			region.depth  = desc.volume ? std::min(slices_per_copy, count - slice) : 1u;
			region.pitch_bytes    = region.width * block.bytes_per_element;
			region.slice_bytes    = region.pitch_bytes * region.height;
			region.linear_offset  = staging;
			region.tail           = level >= surface.first_tail_level;
			region.tail_x         = region.tail ? mip.tail_x : 0;
			region.tail_y         = region.tail ? mip.tail_y : 0;
			region.blocks_per_row = std::max(mip.padded_width / block.block_width, 1u);
			region.surface_z      = block.block_depth == 1 ? slice : 0;
			if (region.tail ? (region.tail_x + region.width > DetileTableX ||
			                   region.tail_y + region.height > DetileTableX)
			                : (region.width > mip.padded_width || region.height > mip.padded_height)) {
				return false;
			}
			staging += AlignUp(uint64_t {region.slice_bytes} * region.depth, 256);
			out.regions.push_back(region);
		}
	}
	out.staging_bytes = staging;
	return true;
}

void TrimDetilePlan(DetilePlan& plan, uint32_t first) {
	if (first == 0) {
		return;
	}
	std::erase_if(plan.regions, [&](const DetileRegion& r) { return r.level < first; });
	uint64_t staging = 0, end = 0;
	for (auto& r: plan.regions) {
		r.level -= first;
		end = std::max(end, r.tiled_offset + r.tiled_size);
		if (!plan.linear) { // a linear plan's are guest offsets
			r.linear_offset = staging;
			staging += AlignUp(uint64_t {r.slice_bytes} * r.depth, 256);
		}
	}
	if (!plan.linear) {
		plan.staging_bytes = staging;
	}
	plan.guest_bytes = std::min(plan.guest_bytes, end);
}

namespace {

template <bool Tile>
void RunCpu(const DetilePlan& plan, uint8_t* tiled, uint8_t* staging) {
	const auto* table = plan.linear ? nullptr : DetileTable(plan.block.family, plan.bytes);
	if (table == nullptr) {
		return;
	}
	const auto* tx = table;
	const auto* ty = table + DetileTableX;
	const auto* tz = table + 2u * DetileTableX;
	const auto  bw = static_cast<uint32_t>(std::countr_zero(plan.block.block_width));
	const auto  bh = static_cast<uint32_t>(std::countr_zero(plan.block.block_height));
	for (const auto& r: plan.regions) {
		for (uint32_t z = 0; z < r.depth; z++) {
			const uint32_t oz = tz[(z + r.surface_z) % DetileTableZ];
			for (uint32_t y = 0; y < r.height; y++) {
				const uint32_t oyz   = oz ^ ty[y + r.tail_y];
				auto*          line  = staging + r.linear_offset + uint64_t {z} * r.slice_bytes +
				                       uint64_t {y} * r.pitch_bytes;
				const uint64_t row = r.tail ? 0 : uint64_t {y >> bh} * r.blocks_per_row;
				for (uint32_t x = 0; x < r.width; x++) {
					const uint64_t block = r.tail ? 0 : row + (x >> bw);
					auto*          t = tiled + r.tiled_offset + block * plan.block.block_size +
					                   (oyz ^ tx[x + r.tail_x]);
					if constexpr (Tile) {
						std::memcpy(t, line + uint64_t {x} * plan.bytes, plan.bytes);
					} else {
						std::memcpy(line + uint64_t {x} * plan.bytes, t, plan.bytes);
					}
				}
			}
		}
	}
}

} // namespace

void DetileCpu(const DetilePlan& plan, const uint8_t* tiled, uint8_t* staging) {
	RunCpu<false>(plan, const_cast<uint8_t*>(tiled), staging);
}

void TileCpu(const DetilePlan& plan, const uint8_t* staging, uint8_t* tiled) {
	RunCpu<true>(plan, tiled, const_cast<uint8_t*>(staging));
}

// --- Metal ---------------------------------------------------------------------------------------

namespace {

NSString* const kSource = @R"(
#include <metal_stdlib>
using namespace metal;
struct P {
	uint dst, width, height, depth;
	uint surface_z, pitch, slice, bpr;
	uint tail_x, tail_y, tail, bw;
	uint bh, block_log2, transform, linear;
};
template <typename T> static inline T xform(T v, uint) { return v; }
template <> inline uint xform<uint>(uint v, uint t) {
	if (t == 1u) return (v >> 21u) | (((v >> 10u) & 0x7ffu) << 11u) | ((v & 0x3ffu) << 22u);
	if (t == 2u) return (v >> 2u) | (v << 30u);
	return v;
}
// Where element g is in the region's tiled bytes.
static inline uint tiled_offset(constant P& p, device const uint* tab, uint3 g) {
	uint3 s = g;
	uint block = 0u;
	if (p.tail != 0u) {
		s.xy += uint2(p.tail_x, p.tail_y);
	} else {
		block = (g.y >> p.bh) * p.bpr + (g.x >> p.bw);
	}
	const uint off = tab[s.x] ^ tab[16384u + s.y] ^ tab[32768u + ((s.z + p.surface_z) & 8191u)];
	return (block << p.block_log2) + off;
}
// src points at the region's tiled bytes.
template <typename T>
static inline void run(device const T* src, device T* dst, constant P& p, device const uint* tab,
                       uint3 g) {
	const uint lin = p.dst + g.z * p.slice + g.y * p.pitch + g.x * uint(sizeof(T));
	if (p.linear != 0u) {
		dst[lin / sizeof(T)] = xform<T>(src[(g.y * p.bpr) / sizeof(T) + g.x], p.transform);
		return;
	}
	dst[lin / sizeof(T)] = xform<T>(src[tiled_offset(p, tab, g) / sizeof(T)], p.transform);
}
#define K(NAME, T) kernel void NAME(device const T* src [[buffer(0)]], device T* dst [[buffer(1)]], \
	constant P& p [[buffer(2)]], device const uint* tab [[buffer(3)]], \
	uint3 g [[thread_position_in_grid]]) { run<T>(src, dst, p, tab, g); }
K(detile1, uchar)
K(detile2, ushort)
K(detile4, uint)
K(detile8, uint2)
K(detile16, uint4)
// The inverse, same arguments: buffer 0 stays the tiled side.
#define T(NAME, T) kernel void NAME(device T* tiled [[buffer(0)]], device const T* src [[buffer(1)]], \
	constant P& p [[buffer(2)]], device const uint* tab [[buffer(3)]], \
	uint3 g [[thread_position_in_grid]]) { \
	tiled[tiled_offset(p, tab, g) / sizeof(T)] = \
	    src[(p.dst + g.z * p.slice + g.y * p.pitch + g.x * uint(sizeof(T))) / sizeof(T)]; }
T(tile1, uchar)
T(tile2, ushort)
T(tile4, uint)
T(tile8, uint2)
T(tile16, uint4)
)";

struct Params {
	uint32_t dst, width, height, depth;
	uint32_t surface_z, pitch, slice, bpr;
	uint32_t tail_x, tail_y, tail, bw;
	uint32_t bh, block_log2, transform, linear;
};

id<MTLDevice>               g_device = nil;
id<MTLComputePipelineState> g_pipelines[5];
id<MTLComputePipelineState> g_tile_pipelines[5];
id<MTLBuffer>               g_table_buffers[FamilyCount][5];

} // namespace

void DetileInit(id<MTLDevice> device) {
	if (g_device != nil) {
		return;
	}
	g_device       = device;
	NSError* error = nil;
	id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
	if (library == nil) {
		std::fprintf(stderr, "[psm] detile library: %s\n", error.localizedDescription.UTF8String);
		return;
	}
	for (uint32_t i = 0; i < 5; i++) {
		id<MTLFunction> function =
		    [library newFunctionWithName:[NSString stringWithFormat:@"detile%u", 1u << i]];
		g_pipelines[i] = [device newComputePipelineStateWithFunction:function error:&error];
		if (g_pipelines[i] == nil) {
			std::fprintf(stderr, "[psm] detile pipeline %u: %s\n", 1u << i,
			             error.localizedDescription.UTF8String);
		}
		function = [library newFunctionWithName:[NSString stringWithFormat:@"tile%u", 1u << i]];
		g_tile_pipelines[i] = [device newComputePipelineStateWithFunction:function error:&error];
	}
}

// src: the tiled (guest) side, dst: the linear one; `pipelines` say which way the bytes go.
static bool EncodeRegions(const id<MTLComputePipelineState> __strong* pipelines,
                          id<MTLComputeCommandEncoder> encoder, const DetilePlan& plan,
                          id<MTLBuffer> src, uint64_t src_offset, uint64_t src_size,
                          id<MTLBuffer> dst, uint64_t dst_offset, UploadTransform transform) {
	if (!std::has_single_bit(plan.bytes) || plan.bytes > 16) {
		return false;
	}
	const auto log2 = static_cast<uint32_t>(std::countr_zero(plan.bytes));
	if (pipelines[log2] == nil || src == nil || dst == nil) {
		return false;
	}
	const auto family = static_cast<uint32_t>(plan.block.family);
	[encoder setComputePipelineState:pipelines[log2]];
	if (!plan.linear) {
		auto& buffer = g_table_buffers[family][log2];
		if (buffer == nil) {
			const auto* table = DetileTable(plan.block.family, plan.bytes);
			if (table == nullptr) {
				return false;
			}
			buffer = [g_device newBufferWithBytes:table
			                               length:(2u * DetileTableX + DetileTableZ) * sizeof(uint32_t)
			                              options:MTLResourceStorageModeShared];
			buffer.label = @"psm detile table";
		}
		[encoder setBuffer:buffer offset:0 atIndex:3];
	} else {
		[encoder setBuffer:src offset:src_offset atIndex:3]; // unused, must be bound
	}
	bool     all    = true;
	uint64_t linear = 0; // staging offset of linear plans
	for (const auto& r: plan.regions) {
		const uint64_t staging = plan.linear ? linear : r.linear_offset;
		const uint32_t pitch   = plan.linear ? r.width * plan.bytes : r.pitch_bytes;
		const uint32_t slice   = pitch * r.height;
		if (plan.linear) {
			linear += AlignUp(slice, 256);
		}
		if (r.tiled_offset + r.tiled_size > src_size) {
			all = false;
			continue;
		}
		const Params params {
		    0,
		    r.width,
		    r.height,
		    r.depth,
		    r.surface_z,
		    pitch,
		    slice,
		    plan.linear ? r.pitch_bytes : r.blocks_per_row,
		    r.tail_x,
		    r.tail_y,
		    r.tail ? 1u : 0u,
		    plan.linear ? 0u : static_cast<uint32_t>(std::countr_zero(plan.block.block_width)),
		    plan.linear ? 0u : static_cast<uint32_t>(std::countr_zero(plan.block.block_height)),
		    plan.linear ? 0u : static_cast<uint32_t>(std::countr_zero(plan.block.block_size)),
		    static_cast<uint32_t>(transform),
		    plan.linear ? 1u : 0u,
		};
		[encoder setBuffer:src offset:src_offset + r.tiled_offset atIndex:0];
		[encoder setBuffer:dst offset:dst_offset + staging atIndex:1];
		[encoder setBytes:&params length:sizeof(params) atIndex:2];
		[encoder dispatchThreads:MTLSizeMake(r.width, r.height, r.depth)
		    threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
	}
	return all;
}

bool EncodeDetile(id<MTLComputeCommandEncoder> encoder, const DetilePlan& plan, id<MTLBuffer> src,
                  uint64_t src_offset, uint64_t src_size, id<MTLBuffer> dst, uint64_t dst_offset,
                  UploadTransform transform) {
	return EncodeRegions(g_pipelines, encoder, plan, src, src_offset, src_size, dst, dst_offset,
	                     transform);
}

bool EncodeTile(id<MTLComputeCommandEncoder> encoder, const DetilePlan& plan, id<MTLBuffer> src,
                uint64_t src_offset, id<MTLBuffer> tiled, uint64_t tiled_offset,
                uint64_t tiled_size) {
	return !plan.linear && EncodeRegions(g_tile_pipelines, encoder, plan, tiled, tiled_offset,
	                                     tiled_size, src, src_offset, UploadTransform::None);
}

bool EncodeTextureReads(id<MTLBlitCommandEncoder> encoder, const DetilePlan& plan,
                        id<MTLBuffer> buffer, uint64_t offset, uint64_t size,
                        id<MTLTexture> texture) {
	bool all = true;
	for (const auto& r: plan.regions) {
		const uint64_t end = r.linear_offset + uint64_t {r.slice_bytes} * (r.depth - 1) +
		                     uint64_t {r.pitch_bytes} * (r.height - 1) + r.width * plan.bytes;
		if (end > size || r.level >= texture.mipmapLevelCount ||
		    r.slice >= texture.arrayLength) {
			all = false;
			continue;
		}
		[encoder copyFromTexture:texture
		             sourceSlice:r.slice
		             sourceLevel:r.level
		            sourceOrigin:MTLOriginMake(0, 0, r.z)
		              sourceSize:MTLSizeMake(r.texel_width, r.texel_height, r.depth)
		                toBuffer:buffer
		       destinationOffset:offset + r.linear_offset
		  destinationBytesPerRow:r.pitch_bytes
		destinationBytesPerImage:r.slice_bytes];
	}
	return all;
}

bool EncodeTextureCopies(id<MTLBlitCommandEncoder> encoder, const DetilePlan& plan,
                         id<MTLBuffer> buffer, uint64_t offset, uint64_t size,
                         id<MTLTexture> texture) {
	bool all = true;
	for (const auto& r: plan.regions) {
		const uint64_t end = r.linear_offset + uint64_t {r.slice_bytes} * (r.depth - 1) +
		                     uint64_t {r.pitch_bytes} * (r.height - 1) + r.width * plan.bytes;
		if (end > size || r.level >= texture.mipmapLevelCount) {
			all = false;
			continue;
		}
		[encoder copyFromBuffer:buffer
		           sourceOffset:offset + r.linear_offset
		      sourceBytesPerRow:r.pitch_bytes
		    sourceBytesPerImage:r.slice_bytes
		             sourceSize:MTLSizeMake(r.texel_width, r.texel_height, r.depth)
		              toTexture:texture
		       destinationSlice:r.slice
		       destinationLevel:r.level
		      destinationOrigin:MTLOriginMake(0, 0, r.z)];
	}
	return all;
}

} // namespace Libs::Graphics::Psm
