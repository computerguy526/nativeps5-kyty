#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_FORMAT_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_FORMAT_H_

// psmetal: guest (GFX10) formats -> MTLPixelFormat. Plain C++ (MTLPixelFormat values as integers), so
// it can be unit-tested and included from .cpp files; psm_texture.h has the Objective-C types.

#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/gpu_format.h"

#include <cstdint>

namespace Libs::Graphics::Psm {

// Conversion of each 32-bit element when guest bytes are uploaded (the host has no format of the
// same bit layout).
enum class UploadTransform : uint8_t {
	None,
	Reverse10_11_11, // 10_11_11 float -> RG11B10Float with red and blue exchanged (mapping Bgra)
	Rotate2_10_10_10 // 2_10_10_10 -> RGB10A2 with the 2-bit component moved to the top
};

struct PixelFormatInfo {
	uint32_t pixel_format  = 0; // MTLPixelFormat; 0 = no Metal format (bind a null texture)
	uint32_t bytes         = 0; // per element (per 4x4 block for BC)
	uint32_t block         = 1; // texels per element in x and y (4 for BC)
	uint32_t storage_format = 0; // MTLPixelFormat of a storage view (sRGB -> the UNorm twin)
	Prospero::TextureNumericClass numeric = Prospero::TextureNumericClass::Unsupported;
	// Which guest component each host component holds (identity for almost every format). A sampled
	// view's swizzle and a render target's export mapping both go through it.
	Prospero::ColorComponentMapping host_to_storage;
	UploadTransform transform = UploadTransform::None;
	bool            depth     = false; // MTLPixelFormatDepth*
	[[nodiscard]] bool IsValid() const { return pixel_format != 0; }
	[[nodiscard]] bool IsBlock() const { return block != 1; }
};

// A T#'s unified BufferFormat. depth: the texture is a depth one (shader depth compare, or a T# of
// a depth target): k16UNorm -> Depth16Unorm, k32Float -> Depth32Float.
[[nodiscard]] PixelFormatInfo Format(Prospero::BufferFormat format, bool depth = false);

// CB_COLORn_INFO's FORMAT / NUMBER_TYPE / COMP_SWAP. The texture ALWAYS has the guest's own byte
// layout (kAlt 8_8_8_8 is RGBA8 + an export mapping, never BGRA8), so T#s of the same memory sample
// it without a pixel-format view (MTLTextureUsagePixelFormatView costs lossless compression).
// `mapping` goes into the pixel shader's key: physical colour component i receives logical export
// component mapping.Map(i); write masks through mapping.ApplyMask(mask).
struct TargetFormatInfo {
	uint32_t                        pixel_format = 0; // MTLPixelFormat; 0 = unsupported
	uint32_t                        bytes        = 0;
	Prospero::BufferFormat          guest_format = Prospero::BufferFormat::kInvalid;
	Prospero::ColorComponentMapping mapping;
	[[nodiscard]] bool              IsValid() const { return pixel_format != 0; }
};
[[nodiscard]] TargetFormatInfo TargetFormat(Prospero::ChannelLayout layout,
                                            Prospero::ChannelType type, Prospero::ChannelOrder order);

// MTLTextureSwizzle of each component (r, g, b, a), as 0 Zero, 1 One, 2 R, 3 G, 4 B, 5 A, for a
// T# DST_SEL (12 bits) over a host texture with `host_to_storage`.
struct SwizzleInfo {
	uint8_t            c[4] = {2, 3, 4, 5};
	[[nodiscard]] bool IsIdentity() const { return c[0] == 2 && c[1] == 3 && c[2] == 4 && c[3] == 5; }
	bool               operator==(const SwizzleInfo&) const = default;
};
[[nodiscard]] SwizzleInfo ViewSwizzle(uint32_t dst_sel, Prospero::ColorComponentMapping host_to_storage);

// Whether a texture of format a can be viewed as b without MTLTextureUsagePixelFormatView (equal,
// or the sRGB twin).
[[nodiscard]] bool ViewCompatible(uint32_t pixel_format_a, uint32_t pixel_format_b);
[[nodiscard]] uint32_t SrgbToLinear(uint32_t pixel_format);

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_FORMAT_H_
