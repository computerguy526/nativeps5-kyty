#include "graphics/psm/psm_format.h"

#include <array>
#include <cstddef>

// psmetal: the format table (host_gpu's kFormatMappings / ResolveHostFormat / TextureGetComponentMapping
// with MTLPixelFormat instead of VkFormat).

namespace Libs::Graphics::Psm {
namespace {

using Prospero::BufferFormat;

// <Metal/MTLPixelFormat.h> values (psm_texture.mm static_asserts a few of them).
enum : uint32_t {
	R8Unorm = 10, R8Srgb = 11, R8Snorm = 12, R8Uint = 13, R8Sint = 14,
	R16Unorm = 20, R16Snorm = 22, R16Uint = 23, R16Sint = 24, R16Float = 25,
	RG8Unorm = 30, RG8Srgb = 31, RG8Snorm = 32, RG8Uint = 33, RG8Sint = 34,
	B5G6R5 = 40, A1BGR5 = 41, ABGR4 = 42, BGR5A1 = 43,
	R32Uint = 53, R32Sint = 54, R32Float = 55,
	RG16Unorm = 60, RG16Snorm = 62, RG16Uint = 63, RG16Sint = 64, RG16Float = 65,
	RGBA8Unorm = 70, RGBA8Srgb = 71, RGBA8Snorm = 72, RGBA8Uint = 73, RGBA8Sint = 74,
	BGRA8Unorm = 80, BGRA8Srgb = 81,
	RGB10A2Unorm = 90, RGB10A2Uint = 91, RG11B10Float = 92, RGB9E5Float = 93,
	RG32Uint = 103, RG32Sint = 104, RG32Float = 105,
	RGBA16Unorm = 110, RGBA16Snorm = 112, RGBA16Uint = 113, RGBA16Sint = 114, RGBA16Float = 115,
	RGBA32Uint = 123, RGBA32Sint = 124, RGBA32Float = 125,
	Bc1 = 130, Bc1Srgb = 131, Bc2 = 132, Bc2Srgb = 133, Bc3 = 134, Bc3Srgb = 135,
	Bc4Unorm = 140, Bc4Snorm = 141, Bc5Unorm = 142, Bc5Snorm = 143,
	Bc6Float = 150, Bc6Ufloat = 151, Bc7 = 152, Bc7Srgb = 153,
	Depth16 = 250, Depth32 = 252,
};

struct Entry {
	BufferFormat                    guest;
	uint32_t                        host;
	uint8_t                         bytes;
	uint8_t                         block = 1;
	Prospero::ColorComponentMapping mapping {};
	UploadTransform                 transform = UploadTransform::None;
};

constexpr Entry kTable[] = {
    {BufferFormat::k8UNorm, R8Unorm, 1},
    {BufferFormat::k8SNorm, R8Snorm, 1},
    // Scaled formats sample through the normalized format of the layout (the shader scales back).
    {BufferFormat::k8UScaled, R8Unorm, 1},
    {BufferFormat::k8SScaled, R8Snorm, 1},
    {BufferFormat::k8UInt, R8Uint, 1},
    {BufferFormat::k8SInt, R8Sint, 1},
    {BufferFormat::k16UNorm, R16Unorm, 2},
    {BufferFormat::k16SNorm, R16Snorm, 2},
    {BufferFormat::k16UScaled, R16Unorm, 2},
    {BufferFormat::k16SScaled, R16Snorm, 2},
    {BufferFormat::k16UInt, R16Uint, 2},
    {BufferFormat::k16SInt, R16Sint, 2},
    {BufferFormat::k16Float, R16Float, 2},
    {BufferFormat::k8_8UNorm, RG8Unorm, 2},
    {BufferFormat::k8_8SNorm, RG8Snorm, 2},
    {BufferFormat::k8_8UScaled, RG8Unorm, 2},
    {BufferFormat::k8_8SScaled, RG8Snorm, 2},
    {BufferFormat::k8_8UInt, RG8Uint, 2},
    {BufferFormat::k8_8SInt, RG8Sint, 2},
    {BufferFormat::k32UInt, R32Uint, 4},
    {BufferFormat::k32SInt, R32Sint, 4},
    {BufferFormat::k32Float, R32Float, 4},
    {BufferFormat::k16_16UNorm, RG16Unorm, 4},
    {BufferFormat::k16_16SNorm, RG16Snorm, 4},
    {BufferFormat::k16_16UScaled, RG16Unorm, 4},
    {BufferFormat::k16_16SScaled, RG16Snorm, 4},
    {BufferFormat::k16_16UInt, RG16Uint, 4},
    {BufferFormat::k16_16SInt, RG16Sint, 4},
    {BufferFormat::k16_16Float, RG16Float, 4},
    // Packed 11_11_10 integers: a raw word the shader decodes (RemapTextureFormat).
    {BufferFormat::k11_11_10UNorm, R32Uint, 4},
    {BufferFormat::k11_11_10UScaled, R32Uint, 4},
    {BufferFormat::k11_11_10UInt, R32Uint, 4},
    {BufferFormat::k11_11_10Float, RG11B10Float, 4},
    {BufferFormat::k10_11_11Float, RG11B10Float, 4, 1, Prospero::ColorMappingBgra,
     UploadTransform::Reverse10_11_11},
    {BufferFormat::k2_10_10_10UNorm, RGB10A2Unorm, 4, 1, {0x39u},
     UploadTransform::Rotate2_10_10_10},
    {BufferFormat::k2_10_10_10UInt, RGB10A2Uint, 4, 1, {0x39u}, UploadTransform::Rotate2_10_10_10},
    {BufferFormat::k10_10_10_2UNorm, RGB10A2Unorm, 4},
    {BufferFormat::k10_10_10_2UScaled, RGB10A2Unorm, 4},
    {BufferFormat::k10_10_10_2UInt, RGB10A2Uint, 4},
    {BufferFormat::k8_8_8_8UNorm, RGBA8Unorm, 4},
    {BufferFormat::k8_8_8_8SNorm, RGBA8Snorm, 4},
    {BufferFormat::k8_8_8_8UScaled, RGBA8Unorm, 4},
    {BufferFormat::k8_8_8_8SScaled, RGBA8Snorm, 4},
    {BufferFormat::k8_8_8_8UInt, RGBA8Uint, 4},
    {BufferFormat::k8_8_8_8SInt, RGBA8Sint, 4},
    {BufferFormat::k32_32UInt, RG32Uint, 8},
    {BufferFormat::k32_32SInt, RG32Sint, 8},
    {BufferFormat::k32_32Float, RG32Float, 8},
    {BufferFormat::k16_16_16_16UNorm, RGBA16Unorm, 8},
    {BufferFormat::k16_16_16_16SNorm, RGBA16Snorm, 8},
    {BufferFormat::k16_16_16_16UScaled, RGBA16Unorm, 8},
    {BufferFormat::k16_16_16_16SScaled, RGBA16Snorm, 8},
    {BufferFormat::k16_16_16_16UInt, RGBA16Uint, 8},
    {BufferFormat::k16_16_16_16SInt, RGBA16Sint, 8},
    {BufferFormat::k16_16_16_16Float, RGBA16Float, 8},
    {BufferFormat::k32_32_32_32UInt, RGBA32Uint, 16},
    {BufferFormat::k32_32_32_32SInt, RGBA32Sint, 16},
    {BufferFormat::k32_32_32_32Float, RGBA32Float, 16},
    // As Kyty: 8 and 8_8 sRGB stay UNorm, the shader decodes (KYTY_SRGB8_DECODE).
    {BufferFormat::k8Srgb, R8Unorm, 1},
    {BufferFormat::k8_8Srgb, RG8Unorm, 2},
    {BufferFormat::k8_8_8_8Srgb, RGBA8Srgb, 4},
    {BufferFormat::k9_9_9_5Float, RGB9E5Float, 4},
    {BufferFormat::k5_6_5UNorm, B5G6R5, 2, 1, Prospero::ColorMappingBgra},
    {BufferFormat::k5_5_5_1UNorm, BGR5A1, 2, 1, Prospero::ColorMappingBgra},
    {BufferFormat::k1_5_5_5UNorm, A1BGR5, 2, 1, Prospero::ColorMappingAbgr},
    {BufferFormat::k4_4_4_4UNorm, ABGR4, 2, 1, Prospero::ColorMappingAbgr},
    {BufferFormat::kBc1UNorm, Bc1, 8, 4},
    {BufferFormat::kBc1Srgb, Bc1Srgb, 8, 4},
    {BufferFormat::kBc2UNorm, Bc2, 16, 4},
    {BufferFormat::kBc2Srgb, Bc2Srgb, 16, 4},
    {BufferFormat::kBc3UNorm, Bc3, 16, 4},
    {BufferFormat::kBc3Srgb, Bc3Srgb, 16, 4},
    {BufferFormat::kBc4UNorm, Bc4Unorm, 8, 4},
    {BufferFormat::kBc4SNorm, Bc4Snorm, 8, 4},
    {BufferFormat::kBc5UNorm, Bc5Unorm, 16, 4},
    {BufferFormat::kBc5SNorm, Bc5Snorm, 16, 4},
    {BufferFormat::kBc6UFloat, Bc6Ufloat, 16, 4},
    {BufferFormat::kBc6SFloat, Bc6Float, 16, 4},
    {BufferFormat::kBc7UNorm, Bc7, 16, 4},
    {BufferFormat::kBc7Srgb, Bc7Srgb, 16, 4},
};

constexpr auto MakeLookup() {
	std::array<const Entry*, static_cast<size_t>(BufferFormat::kBc7Srgb) + 1> lookup {};
	for (const auto& entry: kTable) {
		lookup[static_cast<size_t>(entry.guest)] = &entry;
	}
	return lookup;
}
constexpr auto kLookup = MakeLookup();

const Entry* Find(BufferFormat format) {
	if (format == BufferFormat::k11_11_10UNorm && Prospero::Fmt30AsFloat()) {
		format = BufferFormat::k11_11_10Float;
	}
	const auto index = static_cast<size_t>(format);
	return index < kLookup.size() ? kLookup[index] : nullptr;
}

// host_gpu/renderer/image/textureCommon.cpp kRenderTargetColorMappings. Rows: channel order;
// columns: number of physical components minus one.
constexpr Prospero::ColorComponentMapping kOrderMappings[4][4] = {
    {Prospero::ColorMappingRgba, Prospero::ColorMappingRgba, Prospero::ColorMappingRgba,
     Prospero::ColorMappingRgba},
    {Prospero::ColorMappingGr, Prospero::ColorMappingRabg, Prospero::ColorMappingRgab,
     Prospero::ColorMappingBgra},
    {Prospero::ColorMappingBgra, Prospero::ColorMappingGr, Prospero::ColorMappingBgra,
     Prospero::ColorMappingAbgr},
    {Prospero::ColorMappingAgba, Prospero::ColorMappingArbg, Prospero::ColorMappingAgbr,
     Prospero::ColorMappingArgb},
};

} // namespace

uint32_t SrgbToLinear(uint32_t pixel_format) {
	switch (pixel_format) {
		case R8Srgb: return R8Unorm;
		case RG8Srgb: return RG8Unorm;
		case RGBA8Srgb: return RGBA8Unorm;
		case BGRA8Srgb: return BGRA8Unorm;
		case Bc1Srgb: return Bc1;
		case Bc2Srgb: return Bc2;
		case Bc3Srgb: return Bc3;
		case Bc7Srgb: return Bc7;
		default: return pixel_format;
	}
}

bool ViewCompatible(uint32_t a, uint32_t b) {
	return SrgbToLinear(a) == SrgbToLinear(b);
}

PixelFormatInfo Format(BufferFormat format, bool depth) {
	const auto* entry = Find(format);
	if (entry == nullptr) {
		return {};
	}
	PixelFormatInfo info;
	info.pixel_format    = entry->host;
	info.bytes           = entry->bytes;
	info.block           = entry->block;
	// As Kyty: a 32-bit SINT storage image is bound through its UINT view.
	info.storage_format = entry->host == R32Sint ? uint32_t {R32Uint} : SrgbToLinear(entry->host);
	info.numeric         = Prospero::SampledTextureNumericClass(format);
	info.host_to_storage = entry->mapping;
	info.transform       = entry->transform;
	if (depth) {
		if (format == BufferFormat::k16UNorm || format == BufferFormat::k16UInt) {
			info.pixel_format = info.storage_format = Depth16;
			info.depth                              = true;
		} else if (format == BufferFormat::k32Float || format == BufferFormat::k32UInt) {
			info.pixel_format = info.storage_format = Depth32;
			info.depth                              = true;
		}
	}
	return info;
}

TargetFormatInfo TargetFormat(Prospero::ChannelLayout layout, Prospero::ChannelType type,
                              Prospero::ChannelOrder order) {
	auto encoding = Prospero::ResolveRenderTargetFormat(layout, type);
	if (encoding.buffer_format == BufferFormat::k11_11_10UNorm && Prospero::Fmt30AsFloat()) {
		encoding.buffer_format = BufferFormat::k11_11_10Float;
	}
	if (!encoding.IsValid() || !encoding.SupportsOrder(order)) {
		return {};
	}
	const auto* entry = Find(encoding.buffer_format);
	const auto  bytes = Prospero::RenderTargetBytesPerElement(encoding.buffer_format);
	if (entry == nullptr || bytes == 0 || entry->block != 1) {
		return {};
	}
	const auto order_mapping = kOrderMappings[static_cast<size_t>(order)][encoding.components - 1u];
	return {entry->host, bytes, encoding.buffer_format, entry->mapping.Then(order_mapping)};
}

SwizzleInfo ViewSwizzle(uint32_t dst_sel, Prospero::ColorComponentMapping host_to_storage) {
	uint8_t storage[4] = {2, 3, 4, 5}; // MTLTextureSwizzle that reads each guest component
	for (uint32_t host = 0; host < 4; host++) {
		storage[host_to_storage.Map(host)] = static_cast<uint8_t>(2u + host);
	}
	SwizzleInfo out;
	for (uint32_t i = 0; i < 4; i++) {
		const auto sel = static_cast<Prospero::CompSwizzle>((dst_sel >> (i * 3u)) & 7u);
		switch (sel) {
			case Prospero::CompSwizzle::kOne: out.c[i] = 1; break;
			case Prospero::CompSwizzle::kRed: out.c[i] = storage[0]; break;
			case Prospero::CompSwizzle::kGreen: out.c[i] = storage[1]; break;
			case Prospero::CompSwizzle::kBlue: out.c[i] = storage[2]; break;
			case Prospero::CompSwizzle::kAlpha: out.c[i] = storage[3]; break;
			default: out.c[i] = 0; break; // zero, and selectors no texture has
		}
	}
	return out;
}

} // namespace Libs::Graphics::Psm
