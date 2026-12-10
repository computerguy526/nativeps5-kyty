// psm_format / psm_detile: format table, swizzles, XOR separability of every block family, CPU
// detile round trips, and the GPU detile + blit against the CPU reference (generated patterns).
// psm-src: src/graphics/psm/psm_format.cpp
// psm-src: src/graphics/psm/psm_detile.mm
// psm-src: src/graphics/guest_gpu/gpu_format.cpp
// psm-flags: -DFMT_HEADER_ONLY=1
#include "psm_test.h"

#include "graphics/psm/psm_detile.h"
#include "graphics/psm/psm_format.h"

#include <string_view>

// --- stubs of what tile.cpp's error paths use ----------------------------------------------------
namespace Common {
[[noreturn]] void DbgExitHandler(char const* file, int line, std::string_view text) {
	std::fprintf(stderr, "EXIT %s:%d %.*s\n", file, line, int(text.size()), text.data());
	std::abort();
}
[[noreturn]] void DbgExitIfHandler(char const* expr, char const* file, int line) {
	DbgExitHandler(file, line, expr);
}
[[noreturn]] void DbgNotImplementedHandler(char const* expr, char const* file, int line) {
	DbgExitHandler(file, line, expr);
}
} // namespace Common

// The profiler needs a Tracy build: the tiler is compiled here without it.
#define KYTY_COMMON_PROFILER_H_
#define KYTY_PROFILER_FUNCTION(...)
#include "graphics/guest_gpu/tile.cpp"

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;
using Prospero::BufferFormat;
using Prospero::TileMode;

PSM_TEST(formats) {
	int known = 0;
	for (uint32_t i = 0; i <= static_cast<uint32_t>(BufferFormat::kBc7Srgb); i++) {
		const auto format = static_cast<BufferFormat>(i);
		const auto info   = Format(format);
		if (!info.IsValid()) {
			continue;
		}
		known++;
		const auto bytes = Prospero::NumBytesPerElement(format);
		const auto block = Prospero::BlockCompressedBytesPerBlock(format);
		if (bytes != 0) {
			PSM_EQ(info.bytes, bytes);
			PSM_EQ(info.block, 1u);
		} else if (block != 0) {
			PSM_EQ(info.bytes, block);
			PSM_EQ(info.block, 4u);
		}
		// A storage view is the texture's own format or its linear twin (R32Sint: the R32Uint view).
		PSM_CHECK(ViewCompatible(info.pixel_format, info.storage_format) ||
		          format == BufferFormat::k32SInt);
	}
	PSM_CHECK(known >= 70);
	PSM_EQ(Format(BufferFormat::k8_8_8_8UNorm).pixel_format, uint32_t(MTLPixelFormatRGBA8Unorm));
	PSM_EQ(Format(BufferFormat::kBc6UFloat).pixel_format, uint32_t(MTLPixelFormatBC6H_RGBUfloat));
	PSM_EQ(Format(BufferFormat::k32Float, true).pixel_format, uint32_t(MTLPixelFormatDepth32Float));
	PSM_EQ(Format(BufferFormat::k16UNorm, true).pixel_format, uint32_t(MTLPixelFormatDepth16Unorm));
	PSM_CHECK(!Format(BufferFormat::kInvalid).IsValid());
	// Targets keep the guest byte layout.
	const auto alt = TargetFormat(Prospero::ChannelLayout::k8_8_8_8, Prospero::ChannelType::kUNorm,
	                              Prospero::ChannelOrder::kAlt);
	PSM_EQ(alt.pixel_format, uint32_t(MTLPixelFormatRGBA8Unorm));
	PSM_CHECK(alt.mapping == Prospero::ColorMappingBgra);
	const auto std_ = TargetFormat(Prospero::ChannelLayout::k16_16_16_16,
	                               Prospero::ChannelType::kFloat, Prospero::ChannelOrder::kStandard);
	PSM_EQ(std_.pixel_format, uint32_t(MTLPixelFormatRGBA16Float));
	PSM_CHECK(std_.mapping.IsIdentity());
}

PSM_TEST(swizzles) {
	const uint32_t identity = 4u | (5u << 3u) | (6u << 6u) | (7u << 9u);
	PSM_CHECK(ViewSwizzle(identity, {}).IsIdentity());
	const uint32_t r001 = 4u | (0u << 3u) | (0u << 6u) | (1u << 9u);
	const auto     v    = ViewSwizzle(r001, {});
	PSM_CHECK(v.c[0] == 2 && v.c[1] == 0 && v.c[2] == 0 && v.c[3] == 1);
	const auto bgra = ViewSwizzle(identity, Prospero::ColorMappingBgra);
	PSM_CHECK(bgra.c[0] == 4 && bgra.c[1] == 3 && bgra.c[2] == 2 && bgra.c[3] == 5);
}

PSM_TEST(families_are_xor_separable) {
	for (uint32_t f = 0; f < static_cast<uint32_t>(TileBlockFamily::Count); f++) {
		for (uint32_t bytes = 1; bytes <= 16; bytes *= 2) {
			TileBlockLayout block {};
			if (!TileGetBlockLayout(static_cast<TileBlockFamily>(f), bytes, block)) {
				continue;
			}
			const auto* table = DetileTable(block.family, bytes);
			PSM_CHECK(table != nullptr);
			if (table == nullptr) {
				continue;
			}
			bool ok = true;
			for (uint32_t i = 0; i < 20000 && ok; i++) {
				const uint32_t x = (i * 2654435761u >> 7u) % 4096u, y = (i * 40503u + 17u) % 4096u;
				const uint32_t z = (i * 7919u) % block.block_depth;
				uint32_t       in = 0, bank = 0;
				ok = TileGetBlockOffset(block, x % block.block_width, y % block.block_height, z, in) &&
				     TileGetBlockXor(block, x / block.block_width, y / block.block_height, 0, bank) &&
				     (in ^ bank) == (table[x] ^ table[DetileTableX + y] ^
				                     (block.block_depth > 1 ? table[2 * DetileTableX + z] : 0));
			}
			if (!ok) {
				std::fprintf(stderr, "     family %u bytes %u\n", f, bytes);
			}
			PSM_CHECK(ok);
		}
	}
}

namespace {

struct TilingCase {
	const char*  name;
	TextureLayoutDesc desc;
};

std::vector<TilingCase> TilingCases() {
	std::vector<TilingCase> cases;
	const BufferFormat formats[] = {BufferFormat::k8UNorm, BufferFormat::k8_8UNorm,
	                                BufferFormat::k8_8_8_8UNorm, BufferFormat::k16_16_16_16Float,
	                                BufferFormat::k32_32_32_32Float, BufferFormat::kBc1UNorm,
	                                BufferFormat::kBc7UNorm};
	for (const auto tile: {TileMode::kStandard256B, TileMode::kStandard4KB, TileMode::kStandard64KB,
	                       TileMode::kPrt, TileMode::kRenderTarget}) {
		for (const auto format: formats) {
			TextureLayoutDesc d;
			d.format = format;
			d.tile   = tile;
			d.width  = 300;
			d.height = 180;
			d.layout_levels = d.levels = tile == TileMode::kStandard256B ? 4 : 9;
			cases.push_back({"2d mips", d});
			d.layers = 3;
			d.width = d.height = 128;
			d.layout_levels = d.levels = tile == TileMode::kStandard256B ? 1 : 8;
			cases.push_back({"array", d});
		}
	}
	for (const auto format: {BufferFormat::k16UNorm, BufferFormat::k32Float}) {
		TextureLayoutDesc d;
		d.format = format;
		d.tile   = TileMode::kDepth;
		d.width  = 333;
		d.height = 210;
		cases.push_back({"depth", d});
	}
	for (const auto tile: {TileMode::kStandard4KB, TileMode::kStandard64KB, TileMode::kPrt}) {
		for (const auto format: {BufferFormat::k8UNorm, BufferFormat::k8_8_8_8UNorm,
		                         BufferFormat::k16_16_16_16Float}) {
			TextureLayoutDesc d;
			d.format = format;
			d.tile   = tile;
			d.width = 40;
			d.height = 33;
			d.depth  = 37;
			d.volume = true;
			d.layout_levels = d.levels = 3;
			cases.push_back({"volume", d});
		}
	}
	return cases;
}

std::vector<uint8_t> Pattern(uint64_t bytes) {
	std::vector<uint8_t> data(bytes);
	uint32_t             state = 0x12345678u;
	for (auto& b: data) {
		state = state * 1664525u + 1013904223u;
		b     = static_cast<uint8_t>(state >> 24u);
	}
	return data;
}

} // namespace

PSM_TEST(cpu_round_trip) {
	for (const auto& c: TilingCases()) {
		DetilePlan plan;
		PSM_CHECK(BuildDetilePlan(c.desc, plan));
		const auto           linear = Pattern(plan.staging_bytes);
		std::vector<uint8_t> tiled(plan.guest_bytes, 0xcd), back(plan.staging_bytes, 0);
		TileCpu(plan, linear.data(), tiled.data());
		DetileCpu(plan, tiled.data(), back.data());
		bool ok = true;
		for (const auto& r: plan.regions) {
			ok &= r.tiled_offset + r.tiled_size <= plan.guest_bytes;
			const uint64_t end = r.linear_offset + uint64_t {r.slice_bytes} * r.depth;
			ok &= end <= plan.staging_bytes &&
			      std::memcmp(back.data() + r.linear_offset, linear.data() + r.linear_offset,
			                  r.slice_bytes * r.depth) == 0;
		}
		if (!ok) {
			std::fprintf(stderr, "     %s tile %u format %u\n", c.name, uint32_t(c.desc.tile),
			             uint32_t(c.desc.format));
		}
		PSM_CHECK(ok);
	}
}

// A chain without its finest levels: the same texels in fewer guest and staging bytes.
PSM_TEST(trimmed_chain) {
	uint32_t trimmed = 0;
	for (const auto& c: TilingCases()) {
		DetilePlan whole;
		PSM_CHECK(BuildDetilePlan(c.desc, whole));
		if (whole.linear || c.desc.volume || c.desc.layers != 1 || c.desc.levels < 2) {
			continue;
		}
		for (uint32_t first = 1; first < c.desc.levels; first++) {
			DetilePlan part = whole;
			TrimDetilePlan(part, first);
			trimmed++;
			const auto           tiled = Pattern(whole.guest_bytes);
			std::vector<uint8_t> a(whole.staging_bytes, 0), b(part.staging_bytes, 1);
			PSM_CHECK(part.guest_bytes <= whole.guest_bytes);
			PSM_CHECK(part.staging_bytes < whole.staging_bytes);
			const std::vector<uint8_t> prefix(tiled.begin(), tiled.begin() + ptrdiff_t(part.guest_bytes));
			DetileCpu(whole, tiled.data(), a.data());
			DetileCpu(part, prefix.data(), b.data());
			size_t at = 0;
			bool   ok = true;
			for (const auto& r: whole.regions) {
				if (r.level < first) {
					continue;
				}
				const auto& t = part.regions[at++];
				ok &= t.level + first == r.level && t.width == r.width && t.height == r.height &&
				      std::memcmp(a.data() + r.linear_offset, b.data() + t.linear_offset,
				                  uint64_t {r.slice_bytes} * r.depth) == 0;
			}
			ok &= at == part.regions.size();
			if (!ok) {
				std::fprintf(stderr, "     %s first %u\n", c.name, first);
			}
			PSM_CHECK(ok);
		}
	}
	PSM_CHECK(trimmed > 0);
}

// The same addresses as Kyty's own tiler for one known element (64 KiB standard, 32 bpp).
PSM_TEST(known_offsets) {
	const auto* table = DetileTable(TileBlockFamily::Standard64KB, 4);
	PSM_EQ(table[1], 4u);
	PSM_EQ(table[64], 0x8000u);
	PSM_EQ(table[DetileTableX + 1], 0x10u);
}

PSM_TEST(gpu_detile_matches_cpu) {
	if (PsmTest::Device() == nil) {
		return;
	}
	DetileInit(PsmTest::Device());
	for (const auto& c: TilingCases()) {
		DetilePlan plan;
		if (!BuildDetilePlan(c.desc, plan)) {
			continue;
		}
		const auto           tiled = Pattern(plan.guest_bytes);
		std::vector<uint8_t> cpu(plan.staging_bytes, 0);
		DetileCpu(plan, tiled.data(), cpu.data());
		id<MTLBuffer> src = PsmTest::Buffer(tiled.data(), tiled.size());
		id<MTLBuffer> dst = PsmTest::Buffer(nullptr, plan.staging_bytes);
		PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
			id<MTLComputeCommandEncoder> e =
			    [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
			EncodeDetile(e, plan, src, 0, tiled.size(), dst, 0, UploadTransform::None);
			[e endEncoding];
		}));
		const auto* gpu = static_cast<const uint8_t*>(dst.contents);
		bool        ok  = true;
		for (const auto& r: plan.regions) {
			ok &= std::memcmp(gpu + r.linear_offset, cpu.data() + r.linear_offset,
			                  uint64_t {r.slice_bytes} * r.depth) == 0;
		}
		if (!ok) {
			std::fprintf(stderr, "     %s tile %u format %u\n", c.name, uint32_t(c.desc.tile),
			             uint32_t(c.desc.format));
		}
		PSM_CHECK(ok);
	}
}

// Tiled bytes -> private texture -> read back: every mip and slice.
PSM_TEST(texture_upload) {
	if (PsmTest::Device() == nil) {
		return;
	}
	DetileInit(PsmTest::Device());
	for (const bool linear: {false, true}) {
		TextureLayoutDesc d;
		d.format        = BufferFormat::k8_8_8_8UNorm;
		d.tile          = linear ? TileMode::kLinear : TileMode::kStandard64KB;
		d.width         = 200;
		d.height        = 120;
		d.layers        = 2;
		d.layout_levels = d.levels = 4;
		DetilePlan plan;
		PSM_CHECK(BuildDetilePlan(d, plan));
		const auto    tiled = Pattern(plan.guest_bytes);
		id<MTLBuffer> src   = PsmTest::Buffer(tiled.data(), tiled.size());
		id<MTLBuffer> mid   = PsmTest::Buffer(nullptr, std::max<uint64_t>(plan.staging_bytes, 16));
		auto*         desc  = [MTLTextureDescriptor new];
		desc.textureType      = MTLTextureType2DArray;
		desc.pixelFormat      = static_cast<MTLPixelFormat>(Format(d.format).pixel_format);
		desc.width            = d.width;
		desc.height           = d.height;
		desc.arrayLength      = d.layers;
		desc.mipmapLevelCount = d.levels;
		desc.storageMode      = MTLStorageModePrivate;
		desc.usage            = MTLTextureUsageShaderRead;
		id<MTLTexture> texture = [PsmTest::Device() newTextureWithDescriptor:desc];
		id<MTLBuffer>  out     = PsmTest::Buffer(nullptr, 200 * 120 * 4);
		for (const auto& r: plan.regions) {
			PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
				if (!plan.linear) {
					id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
					EncodeDetile(e, plan, src, 0, tiled.size(), mid, 0, UploadTransform::None);
					[e endEncoding];
				}
				id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
				EncodeTextureCopies(b, plan, plan.linear ? src : mid, 0,
				                    plan.linear ? tiled.size() : plan.staging_bytes, texture);
				[b copyFromTexture:texture
				             sourceSlice:r.slice
				             sourceLevel:r.level
				            sourceOrigin:MTLOriginMake(0, 0, 0)
				              sourceSize:MTLSizeMake(r.texel_width, r.texel_height, 1)
				                toBuffer:out
				       destinationOffset:0
				  destinationBytesPerRow:r.texel_width * 4
				destinationBytesPerImage:r.texel_width * 4 * r.texel_height];
				[b endEncoding];
			}));
			const auto* texels = static_cast<const uint8_t*>(out.contents);
			const auto* bytes  = plan.linear ? tiled.data() : static_cast<const uint8_t*>(mid.contents);
			bool        ok     = true;
			for (uint32_t y = 0; y < r.texel_height; y++) {
				ok &= std::memcmp(texels + y * r.texel_width * 4,
				                  bytes + r.linear_offset + y * r.pitch_bytes, r.width * 4) == 0;
			}
			PSM_CHECK(ok);
		}
	}
}

PSM_TEST_MAIN()
