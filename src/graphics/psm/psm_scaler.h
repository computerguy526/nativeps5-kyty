#ifndef KYTY_GRAPHICS_PSM_SCALER_H_
#define KYTY_GRAPHICS_PSM_SCALER_H_

// psm: MetalFX (spatial and temporal) and the contrast-adaptive sharpen, as plain Metal: nothing of
// a title in here (psm_upscale.h has the profile words and finds the pass). Recording thread.
//
// What the scaler reads was written by passes Metal does not track (argument buffers), so the caller
// gives the fences: Order's functions put the renderer's "after everything" / "before everything"
// fences on an encoder. The scaler itself waits for and updates a fence of its own between two such
// encoders.

#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::Psm::Scaler {

struct Stats {
	uint64_t temporal = 0, spatial = 0, sharpened = 0; // evaluations
	uint64_t refused = 0, resets = 0;
	uint32_t scalers = 0, textures = 0; // alive
	uint64_t bytes = 0;                 // of the scalers (measured when made) and textures alive
	uint64_t prewarm_taken = 0;         // scalers a frame took ready-made (NPS5_PSM_SCALER_PREWARM)
};
[[nodiscard]] Stats GetStats() noexcept;

#ifdef __OBJC__

struct Order {
	void (*blit_begin)(id<MTLBlitCommandEncoder>)       = nullptr;
	void (*blit_end)(id<MTLBlitCommandEncoder>)         = nullptr;
	void (*compute_begin)(id<MTLComputeCommandEncoder>) = nullptr;
	void (*compute_end)(id<MTLComputeCommandEncoder>)   = nullptr;
	void (*render_begin)(id<MTLRenderCommandEncoder>)   = nullptr;
	void (*render_end)(id<MTLRenderCommandEncoder>)     = nullptr;
};
void Init(id<MTLDevice> device, const Order& order);

struct TemporalJob {
	id<MTLTexture> color = nil, depth = nil, motion = nil, output = nil;
	// The pixels of the inputs in use (the top-left of the textures). content: they may be fewer in another frame, so the
	// scaler (and its history) is the same when all of them are.
	uint32_t in_w = 0, in_h = 0;
	bool     content = false;
	float    jitter[2] {};   // in input pixels
	float    mv_scale[2] {}; // the motion texture's values -> input pixels to the previous position
	float    mv_bias[2] {};  // taken off the motion texture's values first (the jitter in them)
	bool     depth_reversed = false;
	bool     reset          = false;
	bool     auto_exposure  = false;
	float    sharpen        = 0.0f; // the CAS strength, 0: none
};
struct SpatialJob {
	id<MTLTexture> color = nil, output = nil;
	uint32_t       in_w = 0, in_h = 0;
};

// Whether this GPU has MetalFX at all.
[[nodiscard]] bool SupportsTemporal();
[[nodiscard]] bool SupportsSpatial();

// Encodes into `cb` (no encoder open). False: nothing encoded (a format, size or usage MetalFX does
// not take: logged once); the caller keeps the game's own pass.
bool Temporal(id<MTLCommandBuffer> cb, const TemporalJob& job);
bool Spatial(id<MTLCommandBuffer> cb, const SpatialJob& job);
// Sharpens `texture` in place (a copy of it is read). RGBA16F or RG11B10F, RenderTarget or ShaderWrite.
bool Sharpen(id<MTLCommandBuffer> cb, id<MTLTexture> texture, float strength);

// `from`, made smaller (by up to 2), drawn over all of `to` (RGBA16F or RG11B10F, a render target).
bool Shrink(id<MTLCommandBuffer> cb, id<MTLTexture> from, id<MTLTexture> to);
// What was done to a smaller picture, done to the large one: output = detail + (changed - small), the latter two (of one
// size) stretched. Where that isn't a number: `changed`. The output: of the size of `detail`, RGBA16F, ShaderWrite.
struct DetailJob {
	id<MTLTexture> detail = nil, small = nil, changed = nil, output = nil;
};
bool Detail(id<MTLCommandBuffer> cb, const DetailJob& job);

// A private texture of the scaler, one for each format, size and usage (and slot); kept until it
// has not been asked for during 600 evaluations.
id<MTLTexture> Scratch(MTLPixelFormat format, NSUInteger width, NSUInteger height,
                       MTLTextureUsage usage, uint32_t slot);

#endif // __OBJC__

} // namespace Libs::Graphics::Psm::Scaler

#endif // KYTY_GRAPHICS_PSM_SCALER_H_
