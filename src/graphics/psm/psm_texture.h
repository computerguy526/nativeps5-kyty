#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_TEXTURE_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_TEXTURE_H_

// psmetal: guest textures (T#) and samplers (S#).
//
// Images the GPU writes (targets, storage images) are psmrt's target cache (psm_target.h): a T#
// asks it first. Everything else is a read-only MTLStorageModePrivate texture made here, without
// ShaderWrite/PixelFormatView usage, so it stays lossless-compressible; guest bytes reach it through
// a GPU detile (compute, guest buffer -> linear scratch) and a blit.
//
// Uploads of a command buffer are batched into one "upload" command buffer that is committed right
// before it, so a draw's textures never split a render pass:
//   psm_device: CommitUploads() right before [cb commit] of the main command buffer, and
//   BeginCommandBuffer(cb) right after a main command buffer is created (encodes the wait for the
//   uploads of it: an MTLEvent, the two cannot overlap on the GPU).
//
// All functions: recording (GPU/CP) thread.

#include "graphics/psm/psm_format.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/shaderBindings.h"

#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::Psm {

// How a shader uses a T#. ViewUseOf() fills it from the recompiler's image resource.
struct ViewUse {
	enum class Dim : uint8_t { D2, D2Array, D3, D2Ms, D2MsArray }; // MSL texture2d, texture2d_array, ...
	Dim  dim           = Dim::D2;
	bool storage       = false; // written (or read_write) image
	bool atomic        = false; // R32Uint view
	bool depth_compare = false; // MSL depth2d: a depth-format texture
	bool identity      = false; // no DST_SEL swizzle (storage, or the shader converts the format)
	bool r128          = false; // 4-dword T#
	bool mip_dynamic   = false; // IMAGE_STORE_MIP: the view keeps every level
	Prospero::TextureNumericClass numeric = Prospero::TextureNumericClass::Float;
	bool operator==(const ViewUse&) const = default;
};
[[nodiscard]] ViewUse ViewUseOf(const ShaderRecompiler::IR::ImageResource& resource);

struct TextureStats {
	uint64_t lookups = 0, hits = 0, textures = 0, texture_bytes = 0, views = 0, samplers = 0;
	uint64_t uploads = 0, upload_bytes = 0, upload_ns = 0, gpu_detiles = 0, linear_uploads = 0;
	uint64_t target_hits = 0, recreates = 0, null_binds = 0, unsupported = 0;
};
[[nodiscard]] TextureStats GetTextureStats() noexcept; // totals since start
// At a flip: frees textures unused for a long time, drops unmapped ranges.
void TextureFrameEnd();
// Guest memory unmapped: forget every surface in the range (any thread; applied at the next use).
void TextureUnmap(uint64_t address, uint64_t size);

#ifdef __OBJC__

struct TextureRef {
	id<MTLTexture> texture     = nil; // the view to bind (nil never: null textures are real 1x1 ones)
	uint64_t       resource_id = 0;   // texture.gpuResourceID._impl, for argument buffers
	id<MTLTexture> base        = nil; // the allocation (useResource / residency set)
	uint64_t       version     = 0;   // changes when the texture object for this T# is replaced
	bool           null        = false;
	bool           target      = false; // a render target / storage image of the GPU (hazards)
};

// The texture for a T# (8 dwords; 4 with use.r128). Uploads or re-uploads guest data when needed.
// Storage use: marks the surface as GPU-written by the current command buffer.
TextureRef GetTexture(const uint32_t* words, const ViewUse& use);
// The same for a recompiler resource + its descriptor value (StagePrep::resources.images[i]).
inline TextureRef GetTexture(const ShaderRecompiler::IR::ImageResource& resource,
                             const uint32_t*                            words) {
	return GetTexture(words, ViewUseOf(resource));
}

// A sampler for an S# (4 dwords). Created with supportArgumentBuffers; point: force point filtering
// (SamplerResource::force_point_filtering). Never nil, never freed.
id<MTLSamplerState> GetSampler(const uint32_t* words, bool point = false);
[[nodiscard]] inline uint64_t SamplerResourceId(id<MTLSamplerState> sampler) {
	return sampler.gpuResourceID._impl;
}

// --- command buffers (psm_device) -------------------------------------------------------------
// After psm_target/psm_memory exist (installs psmrt's SurfaceHooks).
void TextureInit(id<MTLDevice> device, id<MTLCommandQueue> queue);
// Right after a main command buffer is created.
void BeginCommandBuffer(id<MTLCommandBuffer> cb);
// Right before the main command buffer is committed: commits the upload command buffer, if any.
void CommitUploads();
// Residency: every texture allocation this module makes is added to / removed from this set, when
// given (psmmem's or psm_device's MTLResidencySet; the caller commits it when *dirty). nil: the
// binder calls useResource.
void SetTextureResidency(id<MTLResidencySet> set);
[[nodiscard]] bool TakeResidencyDirty();

#endif // __OBJC__

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_TEXTURE_H_
