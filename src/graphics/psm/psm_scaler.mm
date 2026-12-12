// psm: MetalFX and the sharpen (psm_scaler.h). The settings of the scalers are those of the shipped
// stack's driver bridge (KosmicKrisp mtl_fx.m), without Metal 4.

#include "graphics/psm/psm_optime.h"
#include "graphics/psm/psm_scaler.h"

#include "graphics/psm/psm_scaler_memo.h"

#include <thread>
#include <optional>
#include <pthread.h>
#include <string>
#include <time.h>

#include "graphics/psm/psm.h"

#import <MetalFX/MetalFX.h>

#include <array>
#include <cstring>
#include <vector>

namespace Libs::Graphics::Psm::Scaler {

namespace {

constexpr uint64_t IdleCalls  = 600;
constexpr size_t   MaxScalers = 8;

struct Entry {
	std::array<NSUInteger, 11> key {};
	id<MTLFXTemporalScaler>    temporal = nil;
	id<MTLFXSpatialScaler>     spatial  = nil;
	bool                       fresh    = true;
	uint64_t                   last_use = 0, bytes = 0;
};
struct ScratchTexture {
	id<MTLTexture> texture  = nil;
	uint32_t       slot     = 0;
	uint64_t       last_use = 0;
};

struct State {
	id<MTLDevice>               device = nil;
	Order                       order;
	id<MTLFence>                fence = nil;
	id<MTLBuffer>               word  = nil; // what the ordering encoders write
	id<MTLComputePipelineState> cas   = nil;
	id<MTLComputePipelineState> bias  = nil;
	id<MTLRenderPipelineState>  cas_target[2] = {}; // RGBA16F, RG11B10F
	id<MTLRenderPipelineState>  shrink[2]     = {}; // the same
	id<MTLComputePipelineState> detail        = nil;
	bool                        full_failed   = false;
	bool                        cas_failed = false;
	std::vector<Entry>          entries;
	std::vector<ScratchTexture> scratch;
	uint64_t                    calls = 0;
	Stats                       stats;
};
State& S() {
	static auto* state = new State; // never destroyed
	return *state;
}

// NPS5_PSM_SCALER_PREWARM (psm_scaler_memo.h): the temporal scaler made ahead by a helper thread.
struct Prewarmed {
	id<MTLFXTemporalScaler> scaler = nil;
	uint64_t                bytes  = 0;
};
struct Prewarm {
	bool                         on = false;
	std::string                  path;
	std::vector<ScalerMemo::Size> also; // NPS5_PSM_SCALER_ALSO (psm_scaler_memo.h)
	ScalerMemo::Pool<Prewarmed>  pool;
};
Prewarm& W() {
	static auto* w = new Prewarm; // never destroyed
	return *w;
}

id<MTLFXTemporalScaler> MakeTemporal(id<MTLDevice> device, const std::array<NSUInteger, 11>& k) {
	auto* d                 = [MTLFXTemporalScalerDescriptor new];
	d.colorTextureFormat    = static_cast<MTLPixelFormat>(k[1]);
	d.depthTextureFormat    = static_cast<MTLPixelFormat>(k[2]);
	d.motionTextureFormat   = static_cast<MTLPixelFormat>(k[3]);
	d.outputTextureFormat   = static_cast<MTLPixelFormat>(k[4]);
	d.inputWidth            = k[5];
	d.inputHeight           = k[6];
	d.outputWidth           = k[7];
	d.outputHeight          = k[8];
	d.autoExposureEnabled   = k[9] != 0 ? YES : NO;
	d.requiresSynchronousInitialization = YES;
	if (k[10] != 0) {
		d.inputContentPropertiesEnabled = YES;
		d.inputContentMinScale = [MTLFXTemporalScalerDescriptor supportedInputContentMinScaleForDevice:device];
		d.inputContentMaxScale = [MTLFXTemporalScalerDescriptor supportedInputContentMaxScaleForDevice:device];
	}
	return [d newTemporalScalerWithDevice:device];
}

ScalerMemo::Key MemoKey(const std::array<NSUInteger, 11>& k) {
	ScalerMemo::Key out {};
	for (size_t i = 0; i < k.size(); i++) out[i] = k[i];
	return out;
}

// Once, when the device is known: the memo's scaler is made on a thread of its own.
void StartPrewarm(id<MTLDevice> device) {
	auto& w = W();
	w.on    = EnvInt("NPS5_PSM_SCALER_PREWARM", 0) != 0;
	if (const char* a = std::getenv("NPS5_PSM_SCALER_ALSO"); a != nullptr && *a != 0) {
		w.also = ScalerMemo::ParseAlso(a);
		PSM_LOG("metalfx: NPS5_PSM_SCALER_ALSO=%s: %s", a,
		        w.also.empty() ? "not understood (want <w>x<h>[,<w>x<h>...]): off"
		                       : "scalers of these input sizes are made ahead and kept");
	}
	if (!w.on) return;
	if (const char* p = std::getenv("NPS5_PSM_SCALER_MEMO"); p != nullptr && *p != 0) {
		w.path = p;
	} else if (const char* dir = std::getenv("NPS5_PSM_CACHE_DIR"); dir != nullptr && *dir != 0) {
		w.path = std::string(dir) + "/psm.scaler.memo";
	}
	ScalerMemo::Key memo {};
	if (!ScalerMemo::Load(w.path, memo)) {
		PSM_LOG("metalfx: scaler prewarm on, no memo yet (%s): the first scaler is made in its frame", w.path.c_str());
		return;
	}
	if (![MTLFXTemporalScalerDescriptor supportsDevice:device] || !w.pool.Begin(memo)) return;
	std::thread([device, memo] {
		pthread_setname_np("psm scaler prewarm");
		std::array<NSUInteger, 11> k {};
		for (size_t i = 0; i < k.size(); i++) k[i] = static_cast<NSUInteger>(memo[i]);
		const uint64_t start  = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
		const uint64_t before = device.currentAllocatedSize;
		Prewarmed      made;
		@autoreleasepool {
			made.scaler = MakeTemporal(device, k);
		}
		const uint64_t after = device.currentAllocatedSize;
		made.bytes           = made.scaler != nil && after > before ? after - before : 0;
		const bool ok        = made.scaler != nil;
		const bool kept      = W().pool.Finish(ok ? std::optional<Prewarmed>(made) : std::nullopt);
		PSM_LOG("metalfx: prewarm %s a temporal scaler %lux%lu -> %lux%lu off the frame in %.1f ms%s",
		        ok ? "made" : "COULD NOT make", (unsigned long)k[5], (unsigned long)k[6], (unsigned long)k[7],
		        (unsigned long)k[8], double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / 1e6,
		        ok && !kept ? " (the session asked for another: dropped)" : "");
	}).detach();
}

// NPS5_PSM_SCALER_ALSO: a scaler of a listed size is there; the other listed sizes are made by a helper thread (one at
// a time: the pool holds one), unless one is there already.
bool HaveTemporal(const std::array<NSUInteger, 11>& key);
void PrewarmAlso(id<MTLDevice> device, const std::array<NSUInteger, 11>& made) {
	auto& w = W();
	if (w.also.empty()) return;
	for (const auto& memo: ScalerMemo::AlsoKeys(MemoKey(made), w.also)) {
		std::array<NSUInteger, 11> k {};
		for (size_t i = 0; i < k.size(); i++) k[i] = static_cast<NSUInteger>(memo[i]);
		if (HaveTemporal(k) || !w.pool.Begin(memo)) continue;
		std::thread([device, k] {
			pthread_setname_np("psm scaler also");
			const uint64_t start  = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
			const uint64_t before = device.currentAllocatedSize;
			Prewarmed      made_ahead;
			@autoreleasepool {
				made_ahead.scaler = MakeTemporal(device, k);
			}
			const uint64_t after = device.currentAllocatedSize;
			made_ahead.bytes     = made_ahead.scaler != nil && after > before ? after - before : 0;
			const bool ok        = made_ahead.scaler != nil;
			const bool kept      = W().pool.Finish(ok ? std::optional<Prewarmed>(made_ahead) : std::nullopt);
			PSM_LOG("metalfx: also %s a temporal scaler %lux%lu -> %lux%lu off the frame in %.1f ms%s",
			        ok ? "made" : "COULD NOT make", (unsigned long)k[5], (unsigned long)k[6], (unsigned long)k[7],
			        (unsigned long)k[8], double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start) / 1e6,
			        ok && !kept ? " (the session asked for another: dropped)" : "");
		}).detach();
		return; // the pool holds one: the next listed size after this one is taken
	}
}

// The kernel of host_gpu/shaders/gpu_cas_sharpen.comp (its CPU reference: sharpenLogic.h CasTexel).
NSString* const g_cas_source =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "static float3 ToT(float3 x, float peak) { return 2.0f * x / (x + peak); }\n"
     "static float Max3(float3 v) { return max(v.r, max(v.g, v.b)); }\n"
     "static float Min3(float3 v) { return min(v.r, min(v.g, v.b)); }\n"
     "static float4 Cas(texture2d<float, access::read> src, float strength, uint2 p) {\n"
     "  const uint2 lim = uint2(src.get_width() - 1u, src.get_height() - 1u);\n"
     "  const float4 c4 = src.read(p);\n"
     "  const float3 c = c4.rgb;\n"
     "  const float3 n = src.read(uint2(p.x, p.y > 0u ? p.y - 1u : 0u)).rgb;\n"
     "  const float3 s = src.read(uint2(p.x, min(p.y + 1u, lim.y))).rgb;\n"
     "  const float3 e = src.read(uint2(min(p.x + 1u, lim.x), p.y)).rgb;\n"
     "  const float3 w = src.read(uint2(p.x > 0u ? p.x - 1u : 0u, p.y)).rgb;\n"
     "  const float3 lo = min(c, min(min(n, s), min(e, w)));\n"
     "  const float3 hi = max(c, max(max(n, s), max(e, w)));\n"
     "  const float peak = Max3(hi), low = Min3(lo);\n"
     "  const float3 sum = c + n + s + e + w;\n"
     "  const uint3 bits = as_type<uint3>(sum) & 0x7f800000u;\n" // the finite test, fast math or not
     "  if (!(peak > 0.0f && peak <= 65504.0f && low >= 0.0f) || any(bits == 0x7f800000u)) {\n"
     "    return c4; }\n"
     "  const float3 tc = ToT(c, peak), tn = ToT(n, peak), ts = ToT(s, peak), te = ToT(e, peak), tw = ToT(w, peak);\n"
     "  const float3 mn = min(tc, min(min(tn, ts), min(te, tw)));\n"
     "  const float3 mx = max(tc, max(max(tn, ts), max(te, tw)));\n"
     "  const float3 mean = (tn + ts + te + tw) * 0.25f;\n"
     "  const float3 gain = strength * 2.0f * (1.0f - (mx - mn));\n"
     "  const float3 tv = clamp(tc + gain * (tc - mean), mn, mx);\n"
     "  float3 v = clamp(peak * tv / (2.0f - tv), lo, hi);\n"
     "  v = select(v, c, tv == tc);\n"
     "  return float4(v, c4.a);\n"
     "}\n"
     "kernel void psm_cas(texture2d<float, access::read> src [[texture(0)]],\n"
     "                    texture2d<float, access::write> dst [[texture(1)]],\n"
     "                    constant float& strength [[buffer(0)]],\n"
     "                    uint2 p [[thread_position_in_grid]]) {\n"
     "  dst.write(Cas(src, strength, p), p);\n"
     "}\n"
     "kernel void psm_mv(texture2d<float, access::read> src [[texture(0)]],\n"
     "                   texture2d<float, access::write> dst [[texture(1)]],\n"
     "                   constant float2& bias [[buffer(0)]],\n"
     "                   uint2 p [[thread_position_in_grid]]) {\n"
     "  dst.write(float4(src.read(p).xy - bias, 0.0f, 0.0f), p);\n"
     "}\n"
     "vertex float4 psm_cas_vertex(uint i [[vertex_id]]) {\n"
     "  return float4(i == 1u ? 3.0f : -1.0f, i == 2u ? 3.0f : -1.0f, 0.0f, 1.0f);\n"
     "}\n"
     "fragment float4 psm_cas_fragment(float4 at [[position]],\n"
     "                                 texture2d<float, access::read> src [[texture(0)]],\n"
     "                                 constant float& strength [[buffer(0)]]) {\n"
     "  return Cas(src, strength, uint2(at.xy));\n"
     "}\n";

bool CasReady() {
	auto& s = S();
	if (s.cas == nil && !s.cas_failed) {
		NSError*           error   = nil;
		MTLCompileOptions* options = [MTLCompileOptions new];
		options.mathMode           = MTLMathModeSafe;
		id<MTLLibrary> library = [s.device newLibraryWithSource:g_cas_source options:options error:&error];
		id<MTLFunction> function = [library newFunctionWithName:@"psm_cas"];
		if (function != nil) {
			s.cas = [s.device newComputePipelineStateWithFunction:function error:&error];
		}
		function = [library newFunctionWithName:@"psm_mv"];
		s.bias   = function != nil ? [s.device newComputePipelineStateWithFunction:function error:&error] : nil;
		if (s.bias == nil) {
			s.cas = nil;
		}
		for (int i = 0; i < 2 && s.cas != nil; i++) {
			auto* d                            = [MTLRenderPipelineDescriptor new];
			d.label                            = @"sharpen";
			d.vertexFunction                   = [library newFunctionWithName:@"psm_cas_vertex"];
			d.fragmentFunction                 = [library newFunctionWithName:@"psm_cas_fragment"];
			d.colorAttachments[0].pixelFormat  = i == 0 ? MTLPixelFormatRGBA16Float : MTLPixelFormatRG11B10Float;
			s.cas_target[i] = [s.device newRenderPipelineStateWithDescriptor:d error:&error];
			if (s.cas_target[i] == nil) {
				s.cas = nil;
			}
		}
		if (s.cas == nil) {
			s.cas_failed = true;
			PSM_LOG("sharpen: no kernel (%s)", error != nil ? error.localizedDescription.UTF8String : "?");
		}
	}
	return s.cas != nil;
}

NSString* const g_full_source =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "constexpr sampler linear_edge(filter::linear, address::clamp_to_edge);\n"
     "vertex float4 psm_full_vertex(uint i [[vertex_id]]) {\n"
     "  return float4(i == 1u ? 3.0f : -1.0f, i == 2u ? 3.0f : -1.0f, 0.0f, 1.0f);\n"
     "}\n"
     "fragment float4 psm_shrink(float4 at [[position]], texture2d<float> src [[texture(0)]],\n"
     "                           constant float2& size [[buffer(0)]]) {\n"
     "  const float2 uv = at.xy / size, o = 0.25f / size;\n"
     "  return 0.25f * (src.sample(linear_edge, uv - o) + src.sample(linear_edge, uv + o) +\n"
     "                  src.sample(linear_edge, uv + float2(o.x, -o.y)) + src.sample(linear_edge, uv + float2(-o.x, o.y)));\n"
     "}\n"
     "kernel void psm_detail(texture2d<float, access::read> detail [[texture(0)]], texture2d<float> base [[texture(1)]],\n"
     "                       texture2d<float> changed [[texture(2)]], texture2d<float, access::write> dst [[texture(3)]],\n"
     "                       uint2 p [[thread_position_in_grid]]) {\n"
     "  const float2 uv = (float2(p) + 0.5f) / float2(dst.get_width(), dst.get_height());\n"
     "  const float4 c = changed.sample(linear_edge, uv, level(0.0f));\n"
     "  const float3 v = detail.read(p).rgb + (c.rgb - base.sample(linear_edge, uv, level(0.0f)).rgb);\n"
     "  const uint3 bits = as_type<uint3>(v) & 0x7f800000u;\n" // the finite test, fast math or not
     "  dst.write(float4(select(clamp(v, 0.0f, 65504.0f), c.rgb, bits == 0x7f800000u), c.a), p);\n"
     "}\n";

bool FullReady() {
	auto& s = S();
	if (s.detail == nil && !s.full_failed) {
		NSError*           error   = nil;
		MTLCompileOptions* options = [MTLCompileOptions new];
		options.mathMode           = MTLMathModeSafe;
		id<MTLLibrary>  library    = [s.device newLibraryWithSource:g_full_source options:options error:&error];
		id<MTLFunction> function   = [library newFunctionWithName:@"psm_detail"];
		id<MTLComputePipelineState> detail =
		    function != nil ? [s.device newComputePipelineStateWithFunction:function error:&error] : nil;
		for (int i = 0; i < 2 && detail != nil; i++) {
			auto* d                           = [MTLRenderPipelineDescriptor new];
			d.label                           = @"scaler: shrink";
			d.vertexFunction                  = [library newFunctionWithName:@"psm_full_vertex"];
			d.fragmentFunction                = [library newFunctionWithName:@"psm_shrink"];
			d.colorAttachments[0].pixelFormat = i == 0 ? MTLPixelFormatRGBA16Float : MTLPixelFormatRG11B10Float;
			s.shrink[i] = [s.device newRenderPipelineStateWithDescriptor:d error:&error];
			if (s.shrink[i] == nil) {
				detail = nil;
			}
		}
		s.detail = detail;
		if (detail == nil) {
			s.full_failed = true;
			PSM_LOG("metalfx: no kernels for NPS5_PSM_METALFX_4K (%s)", error != nil ? error.localizedDescription.UTF8String : "?");
		}
	}
	return s.detail != nil;
}

// Frees what no evaluation used for a long time (the sizes of a loading screen). The command buffers
// that use it hold it.
void Sweep() {
	auto& s = S();
	std::erase_if(s.entries, [&](const Entry& e) {
		if (s.calls - e.last_use <= IdleCalls ||
		    (e.key[0] == 1 && e.temporal != nil && ScalerMemo::Kept(MemoKey(e.key), W().also))) {
			return false; // NPS5_PSM_SCALER_ALSO: kept
		}
		s.stats.bytes -= e.bytes;
		return true;
	});
	std::erase_if(s.scratch, [&](const ScratchTexture& t) {
		if (s.calls - t.last_use <= IdleCalls) {
			return false;
		}
		s.stats.bytes -= t.texture.allocatedSize;
		return true;
	});
	s.stats.scalers  = static_cast<uint32_t>(s.entries.size());
	s.stats.textures = static_cast<uint32_t>(s.scratch.size());
}

bool HaveTemporal(const std::array<NSUInteger, 11>& key) {
	for (const auto& e: S().entries) {
		if (e.key == key && e.temporal != nil) return true;
	}
	return false;
}

Entry* Find(const std::array<NSUInteger, 11>& key) {
	auto& s = S();
	for (auto& e: s.entries) {
		if (e.key == key) {
			return &e;
		}
	}
	if (s.entries.size() >= MaxScalers) {
		return nullptr;
	}
	auto& e   = s.entries.emplace_back();
	e.key            = key;
	e.last_use       = s.calls;
	s.stats.scalers  = static_cast<uint32_t>(s.entries.size());
	return &e;
}

bool Flat(id<MTLTexture> t) {
	return t != nil && t.textureType == MTLTextureType2D && t.sampleCount == 1;
}

// An encoder after everything recorded so far; the scaler's fence follows it.
void Before(id<MTLCommandBuffer> cb) {
	auto&                     s    = S();
	id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
	blit.label                     = @"scaler: before";
	if (s.order.blit_begin != nullptr) {
		s.order.blit_begin(blit);
	}
	[blit fillBuffer:s.word range:NSMakeRange(0, 4) value:0];
	[blit updateFence:s.fence];
	if (s.order.blit_end != nullptr) {
		s.order.blit_end(blit);
	}
	[blit endEncoding];
}

// The encoder between the scaler and everything recorded later: copies `from` to `to` when given.
void After(id<MTLCommandBuffer> cb, id<MTLTexture> from, id<MTLTexture> to) {
	auto&                     s    = S();
	id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
	blit.label                     = @"scaler: after";
	[blit waitForFence:s.fence];
	if (from != nil && to != nil) {
		[blit copyFromTexture:from
		          sourceSlice:0
		          sourceLevel:0
		         sourceOrigin:MTLOriginMake(0, 0, 0)
		           sourceSize:MTLSizeMake(from.width, from.height, 1)
		            toTexture:to
		     destinationSlice:0
		     destinationLevel:0
		    destinationOrigin:MTLOriginMake(0, 0, 0)];
	} else {
		[blit fillBuffer:s.word range:NSMakeRange(4, 4) value:0];
	}
	if (s.order.blit_end != nullptr) {
		s.order.blit_end(blit);
	}
	[blit endEncoding];
}

// The sharpen, as the encoder between the scaler (or Before) and everything recorded later.
void EncodeCas(id<MTLCommandBuffer> cb, id<MTLTexture> from, id<MTLTexture> to, float strength) {
	auto&                        s       = S();
	id<MTLComputeCommandEncoder> compute = [cb computeCommandEncoder];
	compute.label                        = @"sharpen";
	[compute waitForFence:s.fence];
	[compute setComputePipelineState:s.cas];
	[compute setTexture:from atIndex:0];
	[compute setTexture:to atIndex:1];
	[compute setBytes:&strength length:sizeof(strength) atIndex:0];
	[compute dispatchThreads:MTLSizeMake(from.width, from.height, 1)
	   threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
	if (s.order.compute_end != nullptr) {
		s.order.compute_end(compute);
	}
	[compute endEncoding];
	s.stats.sharpened++;
}

bool SharpenFits(id<MTLTexture> t, MTLTextureUsage usage = MTLTextureUsageShaderWrite) {
	return Flat(t) && t.width >= 2 && t.height >= 2 && (t.usage & usage) != 0 &&
	       (t.pixelFormat == MTLPixelFormatRGBA16Float || t.pixelFormat == MTLPixelFormatRG11B10Float);
}

// The same over a render target (a texture without ShaderWrite, which keeps its compression).
void DrawCas(id<MTLCommandBuffer> cb, id<MTLTexture> from, id<MTLTexture> to, float strength) {
	auto& s                        = S();
	auto* rp                       = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].texture     = to;
	rp.colorAttachments[0].loadAction  = MTLLoadActionDontCare;
	rp.colorAttachments[0].storeAction = MTLStoreActionStore;
	id<MTLRenderCommandEncoder> encoder = [cb renderCommandEncoderWithDescriptor:rp];
	encoder.label                       = @"sharpen";
	if (s.order.render_begin != nullptr) {
		s.order.render_begin(encoder);
	}
	[encoder waitForFence:s.fence beforeStages:MTLRenderStageFragment];
	[encoder setRenderPipelineState:s.cas_target[to.pixelFormat == MTLPixelFormatRGBA16Float ? 0 : 1]];
	[encoder setFragmentTexture:from atIndex:0];
	[encoder setFragmentBytes:&strength length:sizeof(strength) atIndex:0];
	[encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	if (s.order.render_end != nullptr) {
		s.order.render_end(encoder);
	}
	[encoder endEncoding];
	s.stats.sharpened++;
}

// Where the scaler writes: `output` itself, or (no usage for it, or sharpened afterwards) a texture
// of its own.
id<MTLTexture> TargetOf(id<MTLTexture> output, MTLTextureUsage need, bool own) {
	if (!own && (output.usage & need) == need) {
		return output;
	}
	return Scratch(output.pixelFormat, output.width, output.height, need | MTLTextureUsageShaderRead, 0);
}

void NoteMade(Entry& e, const char* kind, uint64_t before, bool made) {
	auto& s = S();
	const auto& k = e.key;
	const uint64_t after = s.device.currentAllocatedSize;
	e.bytes = made && after > before ? after - before : 0;
	s.stats.bytes += e.bytes;
	PSM_LOG("metalfx: %s %s scaler %lux%lu -> %lux%lu, colour format %lu, depth %lu, motion %lu, "
	        "output %lu%s, %.1f MiB%s",
	        made ? "made a" : "REFUSED a", kind, (unsigned long)k[5], (unsigned long)k[6],
	        (unsigned long)k[7], (unsigned long)k[8], (unsigned long)k[1], (unsigned long)k[2],
	        (unsigned long)k[3], (unsigned long)k[4], k[10] != 0 ? ", dynamic content" : "",
	        static_cast<double>(e.bytes) / 1048576.0, made ? "" : ": the game's own pass stays");
}

bool Refuse() {
	S().stats.refused++;
	return false;
}

} // namespace

Stats GetStats() noexcept {
	return S().stats;
}

void Init(id<MTLDevice> device, const Order& order) {
	auto& s = S();
	s.device = device;
	s.order  = order;
	if (s.fence == nil) {
		s.fence       = [device newFence];
		s.fence.label = @"psm scaler";
		s.word        = [device newBufferWithLength:16 options:MTLResourceStorageModePrivate];
		s.word.label  = @"psm scaler order";
		StartPrewarm(device);
	}
}

bool SupportsTemporal() {
	return S().device != nil && [MTLFXTemporalScalerDescriptor supportsDevice:S().device];
}
bool SupportsSpatial() {
	return S().device != nil && [MTLFXSpatialScalerDescriptor supportsDevice:S().device];
}

id<MTLTexture> Scratch(MTLPixelFormat format, NSUInteger width, NSUInteger height,
                       MTLTextureUsage usage, uint32_t slot) {
	auto& s = S();
	for (auto& t: s.scratch) {
		if (t.slot == slot && t.texture.pixelFormat == format && t.texture.width == width &&
		    t.texture.height == height && (t.texture.usage & usage) == usage) {
			t.last_use = s.calls;
			return t.texture;
		}
	}
	auto* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
	                                                             width:width
	                                                            height:height
	                                                         mipmapped:NO];
	d.storageMode          = MTLStorageModePrivate;
	d.usage                = usage;
	OpTime::Scope  op(OpTime::Op::ScratchNew);
	id<MTLTexture> texture = [s.device newTextureWithDescriptor:d];
	if (texture != nil) {
		op.Bytes(texture.allocatedSize);
		texture.label = @"psm scaler";
		s.scratch.push_back({texture, slot, s.calls});
		s.stats.bytes += texture.allocatedSize;
		s.stats.textures = static_cast<uint32_t>(s.scratch.size());
	}
	return texture;
}

bool Temporal(id<MTLCommandBuffer> cb, const TemporalJob& job) {
	auto& s = S();
	if (cb == nil || s.fence == nil || !Flat(job.color) || !Flat(job.depth) || !Flat(job.motion) ||
	    !Flat(job.output) || job.in_w == 0 || job.in_h == 0 || job.in_w > job.color.width ||
	    job.in_h > job.color.height) {
		return Refuse();
	}
	s.calls++;
	Sweep();
	const bool content = job.content || job.in_w < job.color.width || job.in_h < job.color.height;
	auto*      e       = Find({1, job.color.pixelFormat, job.depth.pixelFormat, job.motion.pixelFormat,
	                           job.output.pixelFormat, job.color.width, job.color.height, job.output.width,
	                           job.output.height, job.auto_exposure ? NSUInteger {1} : NSUInteger {0},
	                           content ? NSUInteger {1} : NSUInteger {0}});
	if (e == nullptr) {
		return Refuse();
	}
	e->last_use = s.calls;
	if (e->fresh && e->temporal == nil) {
		const uint64_t before = s.device.currentAllocatedSize;
		auto&          w      = W();
		uint64_t       ahead  = 0;
		bool           taken  = false;
		if (w.on || !w.also.empty()) {
			if (auto made = w.pool.Take(MemoKey(e->key)); made.has_value() && made->scaler != nil) {
				e->temporal = made->scaler;
				ahead       = made->bytes;
				taken       = true;
				s.stats.prewarm_taken++;
			}
		}
		if (e->temporal == nil && SupportsTemporal()) {
			OpTime::Scope op(OpTime::Op::ScalerMake);
			e->temporal = MakeTemporal(s.device, e->key);
			if (w.on && e->temporal != nil) {
				const bool saved = ScalerMemo::Save(w.path, MemoKey(e->key));
				PSM_LOG("metalfx: scaler prewarm: made in the frame; memo %s (%s)", saved ? "written" : "NOT written",
				        w.path.c_str());
			}
		}
		NoteMade(*e, taken ? "temporal (prewarmed, taken)" : "temporal", before, e->temporal != nil);
		if (taken) {
			e->bytes = ahead;
			s.stats.bytes += ahead;
		}
		if (e->temporal != nil) {
			PrewarmAlso(s.device, e->key);
		}
	}
	auto scaler = e->temporal;
	if (scaler == nil) {
		e->fresh = false;
		return Refuse();
	}
	const auto lacks = [](id<MTLTexture> t, MTLTextureUsage need) { return (t.usage & need) != need; };
	if (lacks(job.color, scaler.colorTextureUsage) || lacks(job.depth, scaler.depthTextureUsage) ||
	    lacks(job.motion, scaler.motionTextureUsage)) {
		static bool once = false;
		if (!once) {
			once = true;
			PSM_LOG("metalfx: an input lacks a usage (colour 0x%lx needs 0x%lx, depth 0x%lx needs 0x%lx, "
			        "motion 0x%lx needs 0x%lx)",
			        (unsigned long)job.color.usage, (unsigned long)scaler.colorTextureUsage,
			        (unsigned long)job.depth.usage, (unsigned long)scaler.depthTextureUsage,
			        (unsigned long)job.motion.usage, (unsigned long)scaler.motionTextureUsage);
		}
		return Refuse();
	}
	const bool     biased = job.mv_bias[0] != 0.0f || job.mv_bias[1] != 0.0f;
	id<MTLTexture> motion = job.motion;
	if (biased) {
		motion = CasReady() ? Scratch(job.motion.pixelFormat, job.motion.width, job.motion.height,
		                              MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
		                                  scaler.motionTextureUsage,
		                              3)
		                    : nil;
		if (motion == nil) {
			return Refuse();
		}
	}
	const bool sharpen = job.sharpen > 0.0f && SharpenFits(job.output) && CasReady();
	id<MTLTexture> target = TargetOf(job.output, scaler.outputTextureUsage, sharpen);
	if (target == nil) {
		return Refuse();
	}
	Before(cb);
	if (biased) {
		id<MTLComputeCommandEncoder> compute = [cb computeCommandEncoder];
		compute.label                        = @"scaler: motion";
		[compute waitForFence:s.fence];
		[compute setComputePipelineState:s.bias];
		[compute setTexture:job.motion atIndex:0];
		[compute setTexture:motion atIndex:1];
		[compute setBytes:job.mv_bias length:sizeof(job.mv_bias) atIndex:0];
		[compute dispatchThreads:MTLSizeMake(motion.width, motion.height, 1)
		   threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
		[compute updateFence:s.fence];
		[compute endEncoding];
	}
	scaler.colorTexture       = job.color;
	scaler.depthTexture       = job.depth;
	scaler.motionTexture      = motion;
	scaler.outputTexture      = target;
	scaler.inputContentWidth  = job.in_w;
	scaler.inputContentHeight = job.in_h;
	scaler.motionVectorScaleX = job.mv_scale[0];
	scaler.motionVectorScaleY = job.mv_scale[1];
	scaler.jitterOffsetX      = job.jitter[0];
	scaler.jitterOffsetY      = job.jitter[1];
	scaler.preExposure        = 1.0f;
	scaler.depthReversed      = job.depth_reversed ? YES : NO;
	const bool reset          = job.reset || e->fresh;
	scaler.reset              = reset ? YES : NO;
	scaler.fence              = s.fence;
	{
		OpTime::Scope op(OpTime::Op::ScalerEncode);
		[scaler encodeToCommandBuffer:cb];
	}
	s.stats.resets += reset ? 1 : 0;
	scaler.colorTexture  = nil;
	scaler.depthTexture  = nil;
	scaler.motionTexture = nil;
	scaler.outputTexture = nil;
	e->fresh             = false;
	if (sharpen) {
		EncodeCas(cb, target, job.output, job.sharpen);
	} else {
		After(cb, target != job.output ? target : nil, job.output);
	}
	s.stats.temporal++;
	return true;
}

bool Spatial(id<MTLCommandBuffer> cb, const SpatialJob& job) {
	auto& s = S();
	if (cb == nil || s.fence == nil || !Flat(job.color) || !Flat(job.output) || job.in_w == 0 ||
	    job.in_h == 0 || job.in_w > job.color.width || job.in_h > job.color.height) {
		return Refuse();
	}
	s.calls++;
	Sweep();
	auto* e = Find({2, job.color.pixelFormat, 0, 0, job.output.pixelFormat, job.color.width,
	                job.color.height, job.output.width, job.output.height, 0, 0});
	if (e == nullptr) {
		return Refuse();
	}
	e->last_use = s.calls;
	if (e->fresh && e->spatial == nil) {
		const uint64_t before = s.device.currentAllocatedSize;
		if (SupportsSpatial()) {
			auto* d               = [MTLFXSpatialScalerDescriptor new];
			d.colorTextureFormat  = job.color.pixelFormat;
			d.outputTextureFormat = job.output.pixelFormat;
			d.inputWidth          = job.color.width;
			d.inputHeight         = job.color.height;
			d.outputWidth         = job.output.width;
			d.outputHeight        = job.output.height;
			d.colorProcessingMode = (job.color.pixelFormat == MTLPixelFormatRGBA16Float ||
			                         job.color.pixelFormat == MTLPixelFormatRG11B10Float)
			                            ? MTLFXSpatialScalerColorProcessingModeHDR
			                            : MTLFXSpatialScalerColorProcessingModePerceptual;
			e->spatial = [d newSpatialScalerWithDevice:s.device];
		}
		NoteMade(*e, "spatial", before, e->spatial != nil);
	}
	e->fresh    = false;
	auto scaler = e->spatial;
	if (scaler == nil || (job.color.usage & scaler.colorTextureUsage) != scaler.colorTextureUsage) {
		return Refuse();
	}
	id<MTLTexture> target = TargetOf(job.output, scaler.outputTextureUsage, false);
	if (target == nil) {
		return Refuse();
	}
	Before(cb);
	scaler.colorTexture       = job.color;
	scaler.outputTexture      = target;
	scaler.inputContentWidth  = job.in_w;
	scaler.inputContentHeight = job.in_h;
	scaler.fence              = s.fence;
	[scaler encodeToCommandBuffer:cb];
	scaler.colorTexture  = nil;
	scaler.outputTexture = nil;
	After(cb, target != job.output ? target : nil, job.output);
	s.stats.spatial++;
	return true;
}

bool Shrink(id<MTLCommandBuffer> cb, id<MTLTexture> from, id<MTLTexture> to) {
	auto& s = S();
	if (cb == nil || s.fence == nil || !Flat(from) || !SharpenFits(to, MTLTextureUsageRenderTarget) || !FullReady()) {
		return Refuse();
	}
	auto* rp                            = [MTLRenderPassDescriptor renderPassDescriptor];
	rp.colorAttachments[0].texture      = to;
	rp.colorAttachments[0].loadAction   = MTLLoadActionDontCare;
	rp.colorAttachments[0].storeAction  = MTLStoreActionStore;
	id<MTLRenderCommandEncoder> encoder = [cb renderCommandEncoderWithDescriptor:rp];
	encoder.label                       = @"scaler: shrink";
	if (s.order.render_begin != nullptr) {
		s.order.render_begin(encoder);
	}
	[encoder waitForFence:s.fence beforeStages:MTLRenderStageFragment];
	const float size[2] {static_cast<float>(to.width), static_cast<float>(to.height)};
	[encoder setRenderPipelineState:s.shrink[to.pixelFormat == MTLPixelFormatRGBA16Float ? 0 : 1]];
	[encoder setFragmentTexture:from atIndex:0];
	[encoder setFragmentBytes:size length:sizeof(size) atIndex:0];
	[encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	if (s.order.render_end != nullptr) {
		s.order.render_end(encoder);
	}
	[encoder endEncoding];
	return true;
}

bool Detail(id<MTLCommandBuffer> cb, const DetailJob& job) {
	auto& s = S();
	if (cb == nil || s.fence == nil || !Flat(job.detail) || !Flat(job.small) || !Flat(job.changed) || !Flat(job.output) ||
	    job.output.width != job.detail.width || job.output.height != job.detail.height ||
	    (job.output.usage & MTLTextureUsageShaderWrite) == 0 || !FullReady()) {
		return Refuse();
	}
	id<MTLComputeCommandEncoder> compute = [cb computeCommandEncoder];
	compute.label                        = @"scaler: detail";
	if (s.order.compute_begin != nullptr) {
		s.order.compute_begin(compute);
	}
	[compute waitForFence:s.fence];
	[compute setComputePipelineState:s.detail];
	[compute setTexture:job.detail atIndex:0];
	[compute setTexture:job.small atIndex:1];
	[compute setTexture:job.changed atIndex:2];
	[compute setTexture:job.output atIndex:3];
	[compute dispatchThreads:MTLSizeMake(job.output.width, job.output.height, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
	if (s.order.compute_end != nullptr) {
		s.order.compute_end(compute);
	}
	[compute endEncoding];
	return true;
}

bool Sharpen(id<MTLCommandBuffer> cb, id<MTLTexture> texture, float strength) {
	auto& s = S();
	const bool drawn = SharpenFits(texture, MTLTextureUsageRenderTarget);
	if (cb == nil || s.fence == nil || !(strength > 0.0f) || (!drawn && !SharpenFits(texture)) ||
	    !CasReady()) {
		return Refuse();
	}
	s.calls++;
	Sweep();
	id<MTLTexture> copy = Scratch(texture.pixelFormat, texture.width, texture.height,
	                              MTLTextureUsageShaderRead, 1);
	if (copy == nil) {
		return false;
	}
	id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
	blit.label                     = @"sharpen: copy";
	if (s.order.blit_begin != nullptr) {
		s.order.blit_begin(blit);
	}
	[blit copyFromTexture:texture
	          sourceSlice:0
	          sourceLevel:0
	         sourceOrigin:MTLOriginMake(0, 0, 0)
	           sourceSize:MTLSizeMake(texture.width, texture.height, 1)
	            toTexture:copy
	     destinationSlice:0
	     destinationLevel:0
	    destinationOrigin:MTLOriginMake(0, 0, 0)];
	[blit updateFence:s.fence];
	if (s.order.blit_end != nullptr) {
		s.order.blit_end(blit);
	}
	[blit endEncoding];
	if (drawn) {
		DrawCas(cb, copy, texture, strength);
	} else {
		EncodeCas(cb, copy, texture, strength);
	}
	return true;
}

} // namespace Libs::Graphics::Psm::Scaler
