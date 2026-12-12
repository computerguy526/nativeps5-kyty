// psm_scaler (MetalFX spatial, temporal, the sharpen: offscreen, on a real device) and
// psm_upscale_logic.h (which dispatches of a title's FSR3 MetalFX replaces: no GPU).
// Inputs are generated.
// psm-src: src/graphics/psm/psm_scaler.mm
// psm-flags: -framework MetalFX
#include "graphics/host_gpu/renderer/sharpenLogic.h"
#include "graphics/psm/psm_scaler.h"
#include "graphics/psm/psm_scaler_memo.h"
#include "graphics/psm/psm_upscale_logic.h"
#include "psm_test.h"

#include <bit>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;
using Upscale::ImageClass;
using Upscale::UeAction;
using Upscale::UeImage;

namespace {

// --- the renderer's fences, as psm_sync's ---------------------------------------------------------
id<MTLFence> g_all  = nil;
bool         g_seen = false;
void         Begin(id<MTLCommandEncoder> e) {
    if (g_seen) {
        if ([e conformsToProtocol:@protocol(MTLBlitCommandEncoder)]) {
            [(id<MTLBlitCommandEncoder>)e waitForFence:g_all];
        } else {
            [(id<MTLComputeCommandEncoder>)e waitForFence:g_all];
        }
    }
}
void End(id<MTLCommandEncoder> e) {
	g_seen = true;
	if ([e conformsToProtocol:@protocol(MTLBlitCommandEncoder)]) {
		[(id<MTLBlitCommandEncoder>)e updateFence:g_all];
	} else {
		[(id<MTLComputeCommandEncoder>)e updateFence:g_all];
	}
}
void BlitBegin(id<MTLBlitCommandEncoder> e) { Begin(e); }
void BlitEnd(id<MTLBlitCommandEncoder> e) { End(e); }
void ComputeBegin(id<MTLComputeCommandEncoder> e) { Begin(e); }
void ComputeEnd(id<MTLComputeCommandEncoder> e) { End(e); }

// NPS5_PSM_SCALER_PREWARM=1 with NPS5_PSM_SCALER_MEMO=<file> (the second run of this binary): the memo names the first
// temporal scaler temporal_settles_on_the_picture asks for, so that one is made ahead and taken; every other is made in
// its call as without the switch.
bool PrewarmRun() {
	const char* on = std::getenv("NPS5_PSM_SCALER_PREWARM");
	const char* at = std::getenv("NPS5_PSM_SCALER_MEMO");
	return on != nullptr && on[0] == '1' && at != nullptr && at[0] != 0;
}
ScalerMemo::Key FirstTemporalKey() {
	return {1, MTLPixelFormatRGBA16Float, MTLPixelFormatDepth32Float, MTLPixelFormatRG16Float, MTLPixelFormatRGBA16Float,
	        480, 270, 960, 540, 0, 0};
}

bool Ready() {
	if (PsmTest::Device() == nil) {
		return false;
	}
	if (g_all == nil) {
		if (PrewarmRun()) (void)ScalerMemo::Save(std::getenv("NPS5_PSM_SCALER_MEMO"), FirstTemporalKey());
		g_all = [PsmTest::Device() newFence];
		Scaler::Init(PsmTest::Device(), {BlitBegin, BlitEnd, ComputeBegin, ComputeEnd});
	}
	return true;
}

id<MTLTexture> Make(MTLPixelFormat format, NSUInteger w, NSUInteger h, MTLTextureUsage usage) {
	auto* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
	d.storageMode = MTLStorageModePrivate;
	d.usage       = usage;
	return [PsmTest::Device() newTextureWithDescriptor:d];
}
constexpr MTLTextureUsage Sampled = MTLTextureUsageShaderRead;
constexpr MTLTextureUsage Stored  = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
constexpr MTLTextureUsage Drawn   = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;

// RGBA16F texels of a texture.
std::vector<float> ReadBack(id<MTLTexture> t) {
	const NSUInteger   w = t.width, h = t.height;
	id<MTLBuffer>      buffer = PsmTest::Buffer(nullptr, w * h * 8);
	(void)PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
		Begin(blit);
		[blit copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
		           sourceSize:MTLSizeMake(w, h, 1) toBuffer:buffer destinationOffset:0
		    destinationBytesPerRow:w * 8 destinationBytesPerImage:w * h * 8];
		[blit endEncoding];
	});
	std::vector<float> out(w * h * 4);
	const auto*        half = static_cast<const __fp16*>(buffer.contents);
	for (size_t i = 0; i < out.size(); i++) {
		out[i] = static_cast<float>(half[i]);
	}
	return out;
}
void Upload(id<MTLCommandBuffer> cb, id<MTLTexture> t, const std::vector<float>& rgba) {
	std::vector<__fp16> half(rgba.size());
	for (size_t i = 0; i < rgba.size(); i++) {
		half[i] = static_cast<__fp16>(rgba[i]);
	}
	id<MTLBuffer>             buffer = PsmTest::Buffer(half.data(), half.size() * 2);
	id<MTLBlitCommandEncoder> blit   = [cb blitCommandEncoder];
	[blit copyFromBuffer:buffer sourceOffset:0 sourceBytesPerRow:t.width * 8 sourceBytesPerImage:t.width * t.height * 8
	          sourceSize:MTLSizeMake(t.width, t.height, 1) toTexture:t destinationSlice:0 destinationLevel:0
	   destinationOrigin:MTLOriginMake(0, 0, 0)];
	End(blit);
	[blit endEncoding];
}

// A smooth picture: red grows to the right, green downwards.
std::vector<float> Gradient(uint32_t w, uint32_t h, uint32_t content_w, uint32_t content_h) {
	std::vector<float> out(size_t {w} * h * 4);
	for (uint32_t y = 0; y < h; y++) {
		for (uint32_t x = 0; x < w; x++) {
			float* p      = &out[(size_t {y} * w + x) * 4];
			const bool in = x < content_w && y < content_h;
			p[0] = in ? 0.1f + 0.8f * (x + 0.5f) / content_w : 0.0f;
			p[1] = in ? 0.1f + 0.8f * (y + 0.5f) / content_h : 0.0f;
			p[2] = in ? 0.25f : 50.0f; // outside the content: must never be seen
			p[3] = 1.0f;
		}
	}
	return out;
}
// The largest error against the gradient over the picture without its border.
double Error(const std::vector<float>& got, uint32_t w, uint32_t h) {
	double worst = 0.0;
	for (uint32_t y = h / 8; y < h - h / 8; y += 3) {
		for (uint32_t x = w / 8; x < w - w / 8; x += 3) {
			const float* p = &got[(size_t {y} * w + x) * 4];
			worst = std::max(worst, std::fabs(p[0] - (0.1 + 0.8 * (x + 0.5) / w)));
			worst = std::max(worst, std::fabs(p[1] - (0.1 + 0.8 * (y + 0.5) / h)));
			worst = std::max(worst, std::fabs(p[2] - 0.25));
		}
	}
	return worst;
}

// Depth 0.5, no motion.
void Still(id<MTLCommandBuffer> cb, id<MTLTexture> depth, id<MTLTexture> motion) {
	auto* pass = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture     = motion;
	pass.colorAttachments[0].loadAction  = MTLLoadActionClear;
	pass.colorAttachments[0].clearColor  = MTLClearColorMake(0, 0, 0, 0);
	pass.colorAttachments[0].storeAction = MTLStoreActionStore;
	if (depth.pixelFormat == MTLPixelFormatDepth32Float) {
		pass.depthAttachment.texture     = depth;
		pass.depthAttachment.loadAction  = MTLLoadActionClear;
		pass.depthAttachment.clearDepth  = 0.5;
		pass.depthAttachment.storeAction = MTLStoreActionStore;
	} else {
		pass.colorAttachments[1].texture     = depth;
		pass.colorAttachments[1].loadAction  = MTLLoadActionClear;
		pass.colorAttachments[1].clearColor  = MTLClearColorMake(0.5, 0, 0, 0);
		pass.colorAttachments[1].storeAction = MTLStoreActionStore;
	}
	[[cb renderCommandEncoderWithDescriptor:pass] endEncoding];
}

// --- an FSR 3.1 block and its images --------------------------------------------------------------
MetalFx::Fsr3Frame Block(uint32_t index, float jx = 0.25f) {
	uint32_t w[36] {};
	float    f[36] {};
	w[0] = w[2] = w[8] = 1280;
	w[1] = w[3] = w[9] = 720;
	w[4] = w[6] = w[10] = 2560;
	w[5] = w[7] = w[11] = 1440;
	std::memcpy(f, w, sizeof(w));
	f[16] = jx;
	f[17] = -0.125f;
	f[18] = jx;
	f[19] = -0.125f;
	f[20] = f[21] = 1.0f;
	f[22] = f[23] = 0.5f;
	std::memcpy(w, f, sizeof(f));
	w[31] = index;
	MetalFx::Fsr3Frame out;
	PSM_CHECK(MetalFx::ParseFsr3Constants(w, sizeof(w), out));
	return out;
}
Upscale::UeSettings Words(std::map<std::string, std::string> words) {
	return Upscale::ParseUeSettings([&](const char* name) -> const char* {
		const auto it = words.find(name);
		return it != words.end() ? it->second.c_str() : nullptr;
	});
}
const std::vector<UeImage> First {{1, 1280, 720, ImageClass::Depth}, {2, 1280, 720, ImageClass::RG16F}};
const std::vector<UeImage> Middle {{9, 1280, 720, ImageClass::Other}};
const std::vector<UeImage> Last {{3, 1280, 720, ImageClass::HdrColor},
                                 {4, 2560, 1440, ImageClass::HdrColor},
                                 {5, 2560, 1440, ImageClass::HdrColor}};

} // namespace

namespace Libs::Graphics::Psm {
void Unsupported(const char*) {}
} // namespace Libs::Graphics::Psm

// --- the scaler ---------------------------------------------------------------------------------------

PSM_TEST(spatial_takes_a_picture_to_twice_its_size) {
	if (!Ready() || !Scaler::SupportsSpatial()) {
		PsmTest::Skipped() = true;
		return;
	}
	id<MTLTexture> in = Make(MTLPixelFormatRGBA16Float, 480, 270, Drawn), out = Make(MTLPixelFormatRGBA16Float, 960, 540, Stored | Drawn);
	__block bool ok = false;
	PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		Upload(cb, in, Gradient(480, 270, 480, 270));
		Scaler::SpatialJob job;
		job.color = in;
		job.output = out;
		job.in_w = 480;
		job.in_h = 270;
		ok = Scaler::Spatial(cb, job);
	});
	PSM_CHECK(ok);
	PSM_CHECK(Error(ReadBack(out), 960, 540) < 0.02);
	PSM_CHECK(Scaler::GetStats().spatial == 1 && Scaler::GetStats().scalers == 1);
}

PSM_TEST(temporal_settles_on_the_picture) {
	if (!Ready() || !Scaler::SupportsTemporal()) {
		PsmTest::Skipped() = true;
		return;
	}
	const auto taken_before = Scaler::GetStats().prewarm_taken;
	for (const bool r32: {false, true}) {
		id<MTLTexture> in = Make(MTLPixelFormatRGBA16Float, 480, 270, Drawn), out = Make(MTLPixelFormatRGBA16Float, 960, 540, Stored);
		id<MTLTexture> depth = Make(r32 ? MTLPixelFormatR32Float : MTLPixelFormatDepth32Float, 480, 270, Drawn);
		id<MTLTexture> motion = Make(MTLPixelFormatRG16Float, 480, 270, Drawn);
		const auto     before = Scaler::GetStats();
		for (int frame = 0; frame < 8; frame++) {
			__block bool ok = false;
			PsmTest::Run(^(id<MTLCommandBuffer> cb) {
				Upload(cb, in, Gradient(480, 270, 480, 270));
				Still(cb, depth, motion);
				Scaler::TemporalJob job;
				job.color = in;
				job.depth = depth;
				job.motion = motion;
				job.output = out;
				job.in_w = 480;
				job.in_h = 270;
				job.mv_scale[0] = -480;
				job.mv_scale[1] = -270;
				job.depth_reversed = true;
				ok = Scaler::Temporal(cb, job);
			});
			PSM_CHECK(ok);
		}
		const auto after = Scaler::GetStats();
		PSM_CHECK(Error(ReadBack(out), 960, 540) < 0.03);
		PSM_CHECK(after.temporal - before.temporal == 8);
		PSM_CHECK(after.resets - before.resets == 1); // the first frame of a scaler only
		PSM_CHECK(after.bytes > before.bytes);        // it is counted
		// The memo's scaler (the first) was taken ready-made and gives the same picture (the checks above); the second
		// (another depth format) was made here, and the memo now names it.
		PSM_CHECK(after.prewarm_taken - taken_before == (PrewarmRun() ? 1u : 0u));
		if (PrewarmRun()) {
			ScalerMemo::Key now {};
			PSM_CHECK(ScalerMemo::Load(std::getenv("NPS5_PSM_SCALER_MEMO"), now));
			PSM_CHECK((now == FirstTemporalKey()) == !r32);
		}
	}
}

// NPS5_PSM_MFX_DIRECT: a target with ShaderWrite takes MetalFX's output itself (no scratch, no copy); a target as psm
// makes it (RenderTarget|ShaderRead) gets it through the copy. The same bits either way, frame after frame.
PSM_TEST(temporal_into_the_target_itself_is_the_same_picture) {
	if (!Ready() || !Scaler::SupportsTemporal()) {
		PsmTest::Skipped() = true;
		return;
	}
	id<MTLTexture> in = Make(MTLPixelFormatRGBA16Float, 480, 270, Drawn);
	id<MTLTexture> depth = Make(MTLPixelFormatDepth32Float, 480, 270, Drawn);
	id<MTLTexture> motion = Make(MTLPixelFormatRG16Float, 480, 270, Drawn);
	id<MTLTexture> out[2] = {Make(MTLPixelFormatRGBA16Float, 960, 540, Drawn),
	                         Make(MTLPixelFormatRGBA16Float, 960, 540, Drawn | MTLTextureUsageShaderWrite)};
	std::vector<std::vector<float>> got[2];
	for (int arm = 0; arm < 2; arm++) {
		for (int frame = 0; frame < 4; frame++) {
			__block bool ok = false;
			id<MTLTexture> o = out[arm];
			PsmTest::Run(^(id<MTLCommandBuffer> cb) {
				Upload(cb, in, Gradient(480, 270, 480 - frame * 16, 270));
				Still(cb, depth, motion);
				Scaler::TemporalJob job;
				job.color = in;
				job.depth = depth;
				job.motion = motion;
				job.output = o;
				job.in_w = 480;
				job.in_h = 270;
				job.jitter[0] = frame % 2 == 0 ? 0.25f : -0.25f;
				job.jitter[1] = frame % 2 == 0 ? -0.25f : 0.25f;
				job.mv_scale[0] = -480;
				job.mv_scale[1] = -270;
				job.depth_reversed = true;
				job.reset = frame == 0;
				ok = Scaler::Temporal(cb, job);
			});
			PSM_CHECK(ok);
			got[arm].push_back(ReadBack(o));
		}
	}
	for (int frame = 0; frame < 4; frame++) {
		const auto& a = got[0][frame];
		const auto& b = got[1][frame];
		PSM_CHECK(a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
	}
}

PSM_TEST(temporal_reads_only_the_content_of_a_larger_texture) {
	if (!Ready() || !Scaler::SupportsTemporal()) {
		PsmTest::Skipped() = true;
		return;
	}
	for (const float sharpen: {0.0f, 0.4f}) {
		id<MTLTexture> in = Make(MTLPixelFormatRGBA16Float, 640, 360, Drawn), out = Make(MTLPixelFormatRGBA16Float, 960, 540, Stored);
		id<MTLTexture> depth = Make(MTLPixelFormatR32Float, 640, 360, Drawn), motion = Make(MTLPixelFormatRG16Float, 640, 360, Drawn);
		const auto     before = Scaler::GetStats();
		for (int frame = 0; frame < 4; frame++) {
			__block bool ok = false;
			PsmTest::Run(^(id<MTLCommandBuffer> cb) {
				Upload(cb, in, Gradient(640, 360, 480, 270));
				Still(cb, depth, motion);
				Scaler::TemporalJob job;
				job.color = in;
				job.depth = depth;
				job.motion = motion;
				job.output = out;
				job.in_w = 480;
				job.in_h = 270;
				job.sharpen = sharpen;
				ok = Scaler::Temporal(cb, job);
			});
			PSM_CHECK(ok);
		}
		PSM_CHECK(Error(ReadBack(out), 960, 540) < 0.03);
		PSM_CHECK(Scaler::GetStats().sharpened - before.sharpened == (sharpen > 0.0f ? 4u : 0u));
	}
}

// The game's dynamic resolution goes up to the output's size and down again: one scaler, whose history stays.
PSM_TEST(temporal_goes_on_at_the_outputs_size) {
	if (!Ready() || !Scaler::SupportsTemporal()) {
		PsmTest::Skipped() = true;
		return;
	}
	id<MTLTexture> in = Make(MTLPixelFormatRGBA16Float, 720, 405, Drawn), out = Make(MTLPixelFormatRGBA16Float, 720, 405, Stored);
	id<MTLTexture> depth = Make(MTLPixelFormatR32Float, 720, 405, Drawn), motion = Make(MTLPixelFormatRG16Float, 720, 405, Drawn);
	const auto     before = Scaler::GetStats();
	for (int frame = 0; frame < 8; frame++) {
		const uint32_t w = frame % 2 == 0 ? 640u : 720u, h = frame % 2 == 0 ? 360u : 405u;
		__block bool   ok = false;
		PsmTest::Run(^(id<MTLCommandBuffer> cb) {
			Upload(cb, in, Gradient(720, 405, w, h));
			Still(cb, depth, motion);
			Scaler::TemporalJob job;
			job.color = in;
			job.depth = depth;
			job.motion = motion;
			job.output = out;
			job.in_w = w;
			job.in_h = h;
			job.content = true;
			ok = Scaler::Temporal(cb, job);
		});
		PSM_CHECK(ok);
	}
	const auto after = Scaler::GetStats();
	PSM_CHECK(after.temporal - before.temporal == 8);
	PSM_CHECK(after.resets - before.resets == 1);
	PSM_CHECK(Error(ReadBack(out), 720, 405) < 0.03);
}

PSM_TEST(sharpen_is_the_shipped_kernel) {
	if (!Ready()) {
		return;
	}
	constexpr uint32_t W = 61, H = 37;
	std::vector<float> rgba(W * H * 4);
	uint32_t           seed = 12345;
	for (auto& v: rgba) {
		seed = seed * 1664525u + 1013904223u;
		v    = static_cast<float>((seed >> 16u) & 0x3ffu) / 64.0f; // 0..16, exact in a half
	}
	rgba[4 * 100] = rgba[4 * 100 + 1] = rgba[4 * 100 + 2] = 0.0f;
	rgba[4 * 500] = INFINITY; // copied, with its neighbours
	id<MTLTexture> t = Make(MTLPixelFormatRGBA16Float, W, H, Stored);
	__block bool   ok = false;
	PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		Upload(cb, t, rgba);
		ok = Scaler::Sharpen(cb, t, 0.4f);
	});
	PSM_CHECK(ok);
	const auto got = ReadBack(t), want = Sharpen::CasReference(rgba.data(), W, H, 0.4f);
	double     worst = 0.0, moved = 0.0;
	for (size_t i = 0; i < got.size(); i++) {
		if (std::isinf(want[i])) {
			PSM_CHECK(std::isinf(got[i]));
			continue;
		}
		worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]));
		moved = std::max(moved, std::fabs(static_cast<double>(rgba[i]) - want[i]));
	}
	PSM_CHECK(worst < 0.02); // a half near 16 steps by 1/128
	PSM_CHECK(moved > 1.0);
	// Not for a format or usage it cannot write.
	PSM_CHECK(!Scaler::Sharpen(nil, t, 0.4f));
	id<MTLTexture> plain = Make(MTLPixelFormatRGBA8Unorm, W, H, Stored), read_only = Make(MTLPixelFormatRGBA16Float, W, H, Sampled);
	PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		PSM_CHECK(!Scaler::Sharpen(cb, plain, 0.4f));
		PSM_CHECK(!Scaler::Sharpen(cb, read_only, 0.4f));
		PSM_CHECK(!Scaler::Sharpen(cb, t, 0.0f));
	});
}

// A render target (no ShaderWrite) is sharpened by a draw: the same picture.
PSM_TEST(sharpen_draws_over_a_target) {
	if (!Ready()) {
		return;
	}
	constexpr uint32_t W = 61, H = 37;
	std::vector<float> rgba(W * H * 4);
	uint32_t           seed = 777;
	for (auto& v: rgba) {
		seed = seed * 1664525u + 1013904223u;
		v    = static_cast<float>((seed >> 16u) & 0x3ffu) / 64.0f;
	}
	id<MTLTexture> t = Make(MTLPixelFormatRGBA16Float, W, H, Drawn);
	__block bool   ok = false;
	PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		Upload(cb, t, rgba);
		ok = Scaler::Sharpen(cb, t, 0.8f);
	});
	PSM_CHECK(ok);
	const auto got = ReadBack(t), want = Sharpen::CasReference(rgba.data(), W, H, 0.8f);
	double     worst = 0.0, moved = 0.0;
	for (size_t i = 0; i < got.size(); i++) {
		worst = std::max(worst, std::fabs(static_cast<double>(got[i]) - want[i]));
		moved = std::max(moved, std::fabs(static_cast<double>(rgba[i]) - want[i]));
	}
	PSM_CHECK(worst < 0.02);
	PSM_CHECK(moved > 1.0);
}

PSM_TEST(what_metalfx_does_not_take_is_refused) {
	if (!Ready()) {
		return;
	}
	id<MTLTexture> in = Make(MTLPixelFormatR32Uint, 480, 270, Sampled), out = Make(MTLPixelFormatRGBA16Float, 960, 540, Stored);
	id<MTLTexture> depth = Make(MTLPixelFormatR32Float, 480, 270, Sampled), motion = Make(MTLPixelFormatRG16Float, 480, 270, Sampled);
	const auto before = Scaler::GetStats().refused;
	PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		Scaler::TemporalJob job;
		job.depth = depth;
		job.motion = motion;
		job.output = out;
		job.in_w = 480;
		job.in_h = 270;
		PSM_CHECK(!Scaler::Temporal(cb, job)); // no colour
		job.color = depth;
		job.in_w = 481;
		PSM_CHECK(!Scaler::Temporal(cb, job)); // content larger than the texture
	});
	(void)in;
	PSM_CHECK(Scaler::GetStats().refused - before == 2);
}

PSM_TEST(what_is_not_used_is_freed) {
	if (!Ready() || !Scaler::SupportsSpatial()) {
		PsmTest::Skipped() = true;
		return;
	}
	(void)Scaler::Scratch(MTLPixelFormatRGBA16Float, 320, 200, Sampled, 7);
	PSM_CHECK(Scaler::GetStats().textures >= 1);
	id<MTLTexture> in = Make(MTLPixelFormatRGBA16Float, 96, 54, Drawn), out = Make(MTLPixelFormatRGBA16Float, 192, 108, Stored | Drawn);
	for (int batch = 0; batch < 7; batch++) {
		PsmTest::Run(^(id<MTLCommandBuffer> cb) {
			for (int i = 0; i < 100; i++) {
				Scaler::SpatialJob job;
				job.color = in;
				job.output = out;
				job.in_w = 96;
				job.in_h = 54;
				PSM_CHECK(Scaler::Spatial(cb, job));
			}
		});
	}
	PSM_CHECK(Scaler::GetStats().scalers == 1);
	PSM_CHECK(Scaler::GetStats().textures == 0);
}

// --- which dispatch is replaced -----------------------------------------------------------------------

PSM_TEST(off_without_the_words) {
	const auto none = Words({});
	PSM_CHECK(!none.log && !none.adapter && none.mode == MetalFx::Mode::Off && none.max_in_w == 1920);
	// The words of the titles' profiles.
	const auto u = Words({{"KYTY_METALFX", "temporal"}, {"KYTY_METALFX_UE", "fsr3"}, {"KYTY_METALFX_JITTER_SIGN", "-1"},
	                      {"KYTY_METALFX_DEPTH_REVERSED", "1"}});
	PSM_CHECK(u.adapter && !u.fsr30 && u.jitter_sign == -1.0f && u.depth_reversed && u.depth_reversed_set);
	const auto r = Words({{"KYTY_METALFX", "temporal"}, {"KYTY_METALFX_UE", "fsr30"},
	                      {"KYTY_METALFX_UE_ROLES", "color=a1:6,depth=a1:1,motion=a1:3:uv,output=b2:13,keep=a1"}, {"KYTY_METALFX_MV_SIGN", "-1"}});
	PSM_CHECK(r.adapter && r.fsr30 && r.mv_sign == -1.0f && r.roles.motion.uv);
	PSM_CHECK(!Words({{"KYTY_METALFX_UE", "fsr30"}, {"KYTY_METALFX_UE_ROLES", "color=a1"}}).adapter);
	uint64_t hash = 0;
	int      index = 0;
	PSM_CHECK(Upscale::ParseInputPass("67008a703cf06422:input", hash, index) && hash == 0x67008a703cf06422ull && index == -1);
	PSM_CHECK(Upscale::ParseInputPass("a1:input:3", hash, index) && index == 3);
	PSM_CHECK(!Upscale::ParseInputPass("a1:blit", hash, index) && !Upscale::ParseInputPass(nullptr, hash, index));
}

// --- a title's own upscale pass ------------------------------------------------------------------
PSM_TEST(the_pass_is_the_known_one_or_the_named_one) {
	using Upscale::TitleLayout;
	const auto known = Upscale::ParseTitlePass(nullptr);
	PSM_CHECK(known.Of(0x2936e5eca99d75e7ull) == TitleLayout::V1019 && known.Of(0x5a34b303576ee324ull) == TitleLayout::V1007);
	PSM_CHECK(known.Of(0xabc) == TitleLayout::None && known.Of(0) == TitleLayout::None);
	const auto named = Upscale::ParseTitlePass("abc:1019");
	PSM_CHECK(named.Of(0xabc) == TitleLayout::V1019 && named.Of(0x2936e5eca99d75e7ull) == TitleLayout::None);
	PSM_CHECK(Upscale::ParseTitlePass("abc").Of(0xabc) == TitleLayout::V1007);
	PSM_CHECK(Upscale::ParseTitlePass("2936e5eca99d75e7").Of(0x2936e5eca99d75e7ull) == TitleLayout::V1019);
	for (const char* other: {"abc:blit", "abc:input", "abc:playroom", "auto"}) {
		const auto pass = Upscale::ParseTitlePass(other);
		PSM_CHECK(pass.Of(0xabc) == TitleLayout::None && pass.Of(0x2936e5eca99d75e7ull) == TitleLayout::None);
	}
}

PSM_TEST(what_a_draw_of_the_pass_becomes) {
	using Upscale::TitleAction;
	using Upscale::TitleLayout;
	using MetalFx::Mode;
	uint32_t words[Upscale::TitleConstantBytes / 4] {};
	words[0] = std::bit_cast<uint32_t>(0.25f), words[3] = std::bit_cast<uint32_t>(-0.5f);
	words[4] = 1920, words[5] = 1080, words[6] = 1280, words[7] = 720, words[11] = 77, words[13] = 1;
	const auto f = Upscale::ParseTitleFrame(words);
	PSM_CHECK(f.out_w == 1920 && f.out_h == 1080 && f.in_w == 1280 && f.in_h == 720 && f.frame == 77 && f.motion);
	PSM_CHECK(f.jitter[0] == 0.25f && f.jitter[3] == -0.5f);
	const char* why  = nullptr;
	const auto  what = [&](TitleLayout l, Mode m, bool sharpen, const Upscale::TitleFrame& frame, bool constants = true, size_t images = 3) {
		return Upscale::DecideTitle(l, m, sharpen, frame, constants, images, 1920, why);
	};
	PSM_CHECK(what(TitleLayout::None, Mode::Spatial, true, f) == TitleAction::Draw && why == nullptr);
	PSM_CHECK(what(TitleLayout::V1019, Mode::Off, false, f) == TitleAction::Draw && why == nullptr);
	PSM_CHECK(what(TitleLayout::V1019, Mode::Off, true, {}, false) == TitleAction::Sharpen); // needs no constants
	PSM_CHECK(what(TitleLayout::V1007, Mode::Off, true, {}, false) == TitleAction::Sharpen);
	PSM_CHECK(what(TitleLayout::V1019, Mode::Spatial, true, f) == TitleAction::Scale);
	PSM_CHECK(what(TitleLayout::V1019, Mode::Temporal, false, f) == TitleAction::Scale);
	PSM_CHECK(what(TitleLayout::V1007, Mode::Spatial, false, f) == TitleAction::Draw && why != nullptr);
	PSM_CHECK(what(TitleLayout::V1019, Mode::Spatial, false, f, false) == TitleAction::Draw && why != nullptr);
	PSM_CHECK(what(TitleLayout::V1019, Mode::Spatial, false, f, true, 1) == TitleAction::Draw && why != nullptr);
	auto still = f;
	still.motion = false;
	PSM_CHECK(what(TitleLayout::V1019, Mode::Temporal, false, still) == TitleAction::Draw && why != nullptr);
	PSM_CHECK(what(TitleLayout::V1019, Mode::Spatial, false, still) == TitleAction::Scale);
	auto same = f;
	same.in_w = 1920, same.in_h = 1080; // a loading screen's 1:1 pass
	PSM_CHECK(what(TitleLayout::V1019, Mode::Spatial, false, same) == TitleAction::Draw && why != nullptr);
}

PSM_TEST(the_history_starts_again_at_a_gap_or_a_size) {
	Upscale::TitleHistory h;
	Upscale::TitleFrame   f;
	f.in_w = 1280, f.in_h = 720, f.out_w = 1920, f.out_h = 1080, f.frame = 10;
	PSM_CHECK(h.Observe(f));
	f.frame = 11;
	PSM_CHECK(!h.Observe(f));
	f.frame = 13;
	PSM_CHECK(h.Observe(f));
	f.frame = 14, f.in_w = 960, f.in_h = 540;
	PSM_CHECK(h.Observe(f));
	f.frame = 15;
	PSM_CHECK(!h.Observe(f));
	h.Reset();
	f.frame = 16;
	PSM_CHECK(h.Observe(f));
}

PSM_TEST(the_screen_is_found_by_the_pictures_size) {
	using Upscale::PictureImage;
	Upscale::FullSize f;
	uint32_t          w = 0, h = 0;
	const PictureImage images[] = {{1, 1, true}, {3840, 2160, true}, {2432, 1368, false}, {2432, 1368, true}};
	PSM_CHECK(!f.Waiting() && f.Pick(images, 3840, 2160) == -1 && !f.Full(1280, 720, 2432, 1368, w, h));
	f.Drawn(2432, 1368);
	PSM_CHECK(f.Waiting() && !f.Full(1280, 720, 2432, 1368, w, h));
	PSM_EQ(f.Pick(images, 3840, 2160), 3);
	PSM_EQ(f.Pick({images, 3}, 3840, 2160), -1); // (not a scene's colours)
	PSM_EQ(f.Pick(images, 2432, 1368), -1);      // an effect
	PSM_EQ(f.Pick(images, 4096, 2160), -1);      // another shape
	PSM_EQ(f.Pick(images, 1280, 720), -1);
	f.Found(3840, 2160);
	PSM_CHECK(!f.Waiting() && f.Pick(images, 3840, 2160) == -1); // once a frame
	f.Drawn(2432, 1368);
	PSM_CHECK(f.Full(1280, 720, 2432, 1368, w, h) && w == 3840 && h == 2160);
	PSM_CHECK(!f.Full(960, 540, 2432, 1368, w, h)); // four times the input
	PSM_CHECK(!f.Full(1280, 720, 1920, 1080, w, h));
	// Frames without that draw: the size is forgotten.
	for (uint32_t i = 0; i < Upscale::FullSize::MostMissed; i++) f.Drawn(2432, 1368);
	PSM_CHECK(f.Full(1280, 720, 2432, 1368, w, h));
	f.Drawn(2432, 1368);
	PSM_CHECK(!f.Full(1280, 720, 2432, 1368, w, h));
	f.Found(3840, 2160);
	f.Drawn(3840, 2160); // a loading screen
	PSM_CHECK(!f.Full(1280, 720, 3840, 2160, w, h) && f.Pick(images, 3840, 2160) == -1);
}

PSM_TEST(the_scene_is_moved_by_less_than_half_a_pixel) {
	Upscale::SceneJitter j;
	float                move[2] {7, 7};
	PSM_CHECK(!j.Of(1280, 720, move) && move[0] == 7);
	double sum[2] {}, least[2] {1, 1}, most[2] {-1, -1};
	std::vector<std::pair<float, float>> all;
	for (int i = 0; i < 72; i++) {
		j.Next(1280, 720, 3840);
		PSM_CHECK(j.Of(1280, 720, move) && !j.Of(1920, 1080, move));
		for (int k = 0; k < 2; k++) {
			sum[k] += static_cast<double>(move[k]);
			least[k] = std::min(least[k], static_cast<double>(move[k]));
			most[k]  = std::max(most[k], static_cast<double>(move[k]));
		}
		all.emplace_back(move[0], move[1]);
	}
	for (int k = 0; k < 2; k++) {
		PSM_CHECK(least[k] >= -0.5 && least[k] < -0.45 && most[k] < 0.5 && most[k] > 0.45 && std::fabs(sum[k] / 72) < 0.02);
	}
	std::sort(all.begin(), all.end());
	PSM_CHECK(std::adjacent_find(all.begin(), all.end()) == all.end()); // 72 places
	j.Stop();
	PSM_CHECK(!j.Of(1280, 720, move));
	j.Next(1280, 720, 3840); // and once more from the first
	PSM_CHECK(j.Of(1280, 720, move) && std::find(all.begin(), all.end(), std::pair<float, float> {move[0], move[1]}) != all.end());
}

// What an effect did to the small picture is on the large one, whose own detail stays; no number becomes the effect's.
PSM_TEST(the_detail_of_the_large_picture_stays) {
	if (!Ready()) {
		return;
	}
	constexpr uint32_t W = 24, H = 12, w = 16, h = 8;
	std::vector<float> large(W * H * 4), small(w * h * 4, 0.5f), changed(w * h * 4, 0.5f);
	for (uint32_t i = 0; i < W * H; i++) { // a checkerboard around 0.5, which the small one can't show
		for (uint32_t k = 0; k < 4; k++) large[i * 4 + k] = ((i % W) ^ (i / W)) & 1u ? 0.75f : 0.25f;
	}
	for (uint32_t i = 0; i < w * h; i++) changed[i * 4] = 1.5f; // the effect: one more in red
	large[(5 * W + 7) * 4 + 1] = std::numeric_limits<float>::infinity();
	Scaler::DetailJob job;
	job.detail  = Make(MTLPixelFormatRGBA16Float, W, H, Sampled);
	job.small   = Make(MTLPixelFormatRGBA16Float, w, h, Sampled);
	job.changed = Make(MTLPixelFormatRGBA16Float, w, h, Sampled);
	job.output  = Make(MTLPixelFormatRGBA16Float, W, H, Stored);
	__block bool ok = false;
	(void)PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		Upload(cb, job.detail, large);
		Upload(cb, job.small, small);
		Upload(cb, job.changed, changed);
		ok = Scaler::Detail(cb, job);
	});
	PSM_CHECK(ok);
	const auto out   = ReadBack(job.output);
	uint32_t   wrong = 0;
	for (uint32_t i = 0; i < W * H; i++) {
		const bool  inf = i == 5 * W + 7;
		const float d   = ((i % W) ^ (i / W)) & 1u ? 0.75f : 0.25f;
		wrong += std::fabs(out[i * 4] - (d + 1.0f)) > 0.01f || std::fabs(out[i * 4 + 1] - (inf ? 0.5f : d)) > 0.01f ? 1 : 0;
	}
	PSM_EQ(wrong, 0u);
	Scaler::DetailJob bad;
	PSM_CHECK(!Scaler::Detail(nil, bad));
}

PSM_TEST(the_accumulate_pass_of_fsr3_is_replaced) {
	Upscale::UeAdapter a(Words({{"KYTY_METALFX", "temporal"}, {"KYTY_METALFX_UE", "fsr3"}, {"KYTY_METALFX_JITTER_SIGN", "-1"},
	                            {"KYTY_METALFX_DEPTH_REVERSED", "1"}}));
	int skipped = 0, resets = 0;
	for (uint32_t flip = 1; flip <= 20; flip++) {
		const auto     block = Block(flip);
		Upscale::UeJob job;
		PSM_CHECK(a.OnDispatch(0x10, flip, &block, First, job) == UeAction::Run); // writes the motion vectors
		skipped += a.OnDispatch(0x11, flip, &block, Middle, job) == UeAction::Skip ? 1 : 0;
		PSM_CHECK(a.OnDispatch(0x12, flip, &block, Last, job) == UeAction::Scale);
		PSM_CHECK(job.color == 3 && job.depth == 1 && job.motion == 2 && job.output == 5);
		PSM_NEAR(job.jitter[0], -0.25, 1e-6);
		PSM_NEAR(job.jitter[1], 0.125, 1e-6);
		PSM_NEAR(job.mv_scale[0], -1280, 1e-3);
		PSM_NEAR(job.mv_scale[1], -720, 1e-3);
		PSM_CHECK(job.depth_reversed && !job.content);
		resets += job.reset ? 1 : 0;
		a.Done(flip, true);
	}
	PSM_CHECK(skipped == 12); // after 8 good frames
	PSM_CHECK(resets == 1);
	// A dispatch that is no part of it, and one without a block.
	Upscale::UeJob job;
	PSM_CHECK(a.OnDispatch(0x99, 21, nullptr, Last, job) == UeAction::Run);
}

PSM_TEST(a_refusal_gives_the_title_its_own_passes_back) {
	Upscale::UeAdapter a(Words({{"KYTY_METALFX", "temporal"}, {"KYTY_METALFX_UE", "fsr3"}}));
	uint32_t           flip = 1;
	const auto         frame = [&](bool ok) {
		const auto     block = Block(flip);
		Upscale::UeJob job;
		(void)a.OnDispatch(0x10, flip, &block, First, job);
		const auto middle = a.OnDispatch(0x11, flip, &block, Middle, job);
		if (a.OnDispatch(0x12, flip, &block, Last, job) == UeAction::Scale) {
			a.Done(flip, ok);
		}
		flip++;
		return middle;
	};
	for (int i = 0; i < 10; i++) {
		(void)frame(true);
	}
	PSM_CHECK(frame(false) == UeAction::Skip);
	for (int i = 0; i < 299; i++) {
		PSM_CHECK(frame(true) == UeAction::Run); // 300 flips
	}
	(void)frame(true);
	PSM_CHECK(frame(true) == UeAction::Skip);
	PSM_CHECK(a.failed == 1);
	// A frame without motion vectors, and no upscale at all.
	const auto     block = Block(flip + 1);
	Upscale::UeJob job;
	PSM_CHECK(a.OnDispatch(0x12, flip + 1, &block, Last, job) == UeAction::Run);
	Upscale::UeAdapter narrow(Words({{"KYTY_METALFX", "temporal"}, {"KYTY_METALFX_UE", "fsr3"}, {"KYTY_METALFX_MAX_IN_W", "1000"}}));
	(void)narrow.OnDispatch(0x10, 1, &block, First, job);
	PSM_CHECK(narrow.OnDispatch(0x12, 1, &block, Last, job) == UeAction::Run);
	// Spatial mode leaves these passes alone.
	Upscale::UeAdapter spatial(Words({{"KYTY_METALFX", "spatial"}, {"KYTY_METALFX_UE", "fsr3"}}));
	(void)spatial.OnDispatch(0x10, 1, &block, First, job);
	PSM_CHECK(spatial.OnDispatch(0x12, 1, &block, Last, job) == UeAction::Run);
}

PSM_TEST(roles_name_the_images_under_dynamic_resolution) {
	Upscale::UeAdapter a(Words({{"KYTY_METALFX", "temporal"}, {"KYTY_METALFX_UE", "fsr30"}, {"KYTY_METALFX_MV_SIGN", "-1"},
	                            {"KYTY_METALFX_UE_ROLES", "color=a1:2,depth=a1:0,motion=a1:1:uv,output=b2:1,keep=a1"}}));
	MetalFx::Fsr3Frame f;
	f.in_w = 1200, f.in_h = 675, f.max_w = f.out_w = 1440, f.max_h = f.out_h = 810;
	f.mv_scale[0] = 0.5f, f.mv_scale[1] = -0.5f;
	f.mv_cancel[0] = 0.001f; // for the raw vectors, not for these
	f.depth_inverted = true;
	f.has_prev_jitter = false;
	const std::vector<UeImage> inputs {{1, 1440, 810, ImageClass::R32F}, {2, 1440, 810, ImageClass::RG16F}, {3, 1440, 810, ImageClass::HdrColor}};
	const std::vector<UeImage> outputs {{0, 0, 0, ImageClass::Other}, {7, 1440, 810, ImageClass::HdrColor}};
	for (uint64_t flip = 1; flip <= 12; flip++) {
		Upscale::UeJob job;
		f.word31 = static_cast<uint32_t>(flip);
		PSM_CHECK(a.OnDispatch(0xa1, flip, &f, inputs, job) == UeAction::Run); // keep=
		const auto other = a.OnDispatch(0xc3, flip, &f, {}, job);
		PSM_CHECK(other == (flip <= 8 ? UeAction::Run : UeAction::Skip));
		PSM_CHECK(a.Shares(0xb2, flip) && !a.Shares(0xd4, flip) && !a.Shares(0xb2, flip + 1));
		PSM_CHECK(a.OnDispatch(0xb2, flip, nullptr, outputs, job) == UeAction::Scale); // by the frame's block
		PSM_CHECK(job.color == 3 && job.depth == 1 && job.motion == 2 && job.output == 7 && job.content && job.depth_reversed);
		PSM_NEAR(job.mv_scale[0], 1200, 1e-3); // UV vectors: the render size alone
		PSM_NEAR(job.mv_scale[1], 675, 1e-3);
		a.Done(flip, true);
	}
	// Last frame's images are not this frame's.
	Upscale::UeJob job;
	PSM_CHECK(a.OnDispatch(0xb2, 13, &f, outputs, job) == UeAction::Run);
}

// A level was black: its upscaler's last pass wrote the picture into a second image as well, which the frame goes on with.
// What the second one is may change from frame to frame.
PSM_TEST(a_pass_that_writes_its_picture_twice) {
	using MetalFx::SecondOutput;
	using MetalFx::SecondOutputOf;
	PSM_CHECK(SecondOutputOf(true, 1440, 810, 92, 1440, 810, 92) == SecondOutput::Copy);
	PSM_CHECK(SecondOutputOf(true, 4, 4, 70, 1440, 810, 92) == SecondOutput::None); // the stand-in
	PSM_CHECK(SecondOutputOf(true, 16, 16, 92, 1440, 810, 92) == SecondOutput::None);
	PSM_CHECK(SecondOutputOf(false, 1440, 810, 92, 1440, 810, 92) == SecondOutput::None); // only read
	PSM_CHECK(SecondOutputOf(true, 0, 0, 0, 1440, 810, 92) == SecondOutput::None);
	PSM_CHECK(SecondOutputOf(true, 1440, 810, 115, 1440, 810, 92) == SecondOutput::Own); // another format
	PSM_CHECK(SecondOutputOf(true, 1920, 1080, 92, 1440, 810, 92) == SecondOutput::Own); // another size
	PSM_CHECK(SecondOutputOf(true, 1440, 16, 92, 1440, 810, 92) == SecondOutput::Own);

	Upscale::UeAdapter a(Words({{"KYTY_METALFX", "temporal"}, {"KYTY_METALFX_UE", "fsr30"}, {"KYTY_METALFX_MV_SIGN", "-1"},
	                            {"KYTY_METALFX_UE_ROLES", "color=a1:2,depth=a1:0,motion=a1:1:uv,output=b2:1,keep=a1"}}));
	MetalFx::Fsr3Frame f;
	f.in_w = 1280, f.in_h = 720, f.max_w = f.out_w = 1440, f.max_h = f.out_h = 810;
	f.mv_scale[0] = f.mv_scale[1] = 1.0f;
	f.has_prev_jitter             = false;
	const std::vector<UeImage> inputs {{1, 1440, 810, ImageClass::R32F}, {2, 1440, 810, ImageClass::RG16F}, {3, 1440, 810, ImageClass::HdrColor}};
	const UeImage history {5, 1440, 810, ImageClass::HdrColor, 115, true}, output {7, 1440, 810, ImageClass::HdrColor, 92, true};
	const UeImage second {9, 1440, 810, ImageClass::HdrColor, 92, true}, dummy {8, 4, 4, ImageClass::Color, 70, true};
	const UeImage larger {10, 1920, 1080, ImageClass::HdrColor, 92, true}, other {11, 1440, 810, ImageClass::HdrColor, 115, true};
	struct Frame {
		UeAction             before; // what becomes of the passes before the last one
		std::vector<UeImage> images;
		UeAction             action;
		uint64_t             second = 0;
	};
	using enum UeAction;
	std::vector<Frame> frames;
	for (int i = 0; i < 12; i++) frames.push_back({i < 8 ? Run : Skip, {history, output, i % 2 != 0 ? second : dummy}, Scale, i % 2 != 0 ? 9u : 0u}); // in turns
	frames.push_back({Skip, {history, output}, Scale});            // nothing behind it
	frames.push_back({Skip, {history, output, output}, Scale});    // the same image again
	frames.push_back({Skip, {history, output, UeImage {}}, Scale}); // not bound
	frames.push_back({Skip, {history, output, larger}, Run});      // the title's own pass writes both
	frames.push_back({Run, {history, output, other}, Run});        // and from here on all of its passes run
	frames.push_back({Run, {history, output, second}, Scale, 9});  // the scaler at once again
	frames.push_back({Run, {history, output, second}, Scale, 9});
	uint64_t flip   = 0;
	bool     resets = true; // the history starts again after a frame without the scaler
	for (const auto& frame: frames) {
		f.word31 = static_cast<uint32_t>(++flip);
		Upscale::UeJob job;
		PSM_CHECK(a.OnDispatch(0xa1, flip, &f, inputs, job) == Run);
		PSM_CHECK(a.OnDispatch(0xc3, flip, &f, {}, job) == frame.before);
		PSM_CHECK(a.OnDispatch(0xb2, flip, nullptr, frame.images, job) == frame.action);
		if (frame.action == Scale) {
			PSM_EQ(job.output, 7u);
			PSM_EQ(job.second, frame.second);
			PSM_EQ(job.reset, resets);
			a.Done(flip, true);
		}
		resets = frame.action != Scale;
	}
}

PSM_TEST_MAIN()
