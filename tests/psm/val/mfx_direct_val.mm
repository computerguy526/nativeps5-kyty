// mfx_direct_val: NPS5_PSM_MFX_DIRECT against today's path on CAPTURED scaler inputs (NPS5_PSM_MFX_CAPTURE files: a run's
// own colour, depth and motion textures and settings, frame after frame). Both arms run psm_scaler's Temporal over the whole
// sequence with a scaler of their own: A writes a target as psm makes it (RenderTarget|ShaderRead: MetalFX writes a scratch
// texture, After copies it in), B a target with ShaderWrite (MetalFX writes it itself). Every frame's output is compared
// word for word; the GPU time of each arm's command buffers is printed (median).
//   mfx_direct_val <capture dir> [frames]      exit 0: every frame the same bits
// Build (b1, from the tree's root):
//   xcrun clang++ -std=c++20 -fobjc-arc -O2 -DKYTY_PSM=1 -Isrc/compat/arm64 -Isrc -Itests/psm tests/psm/val/mfx_direct_val.mm \
//     src/graphics/psm/psm_scaler.mm -framework Foundation -framework Metal -framework MetalFX -o mfx_direct_val
// Captures are game data: they and this tool's output stay on the machine that holds the game.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "graphics/psm/psm_scaler.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace Libs::Graphics::Psm;

namespace Libs::Graphics::Psm {
void Unsupported(const char*) {}
} // namespace Libs::Graphics::Psm

namespace {

id<MTLDevice> g_dev;
id<MTLFence>  g_all;
bool          g_seen = false;
template <typename E>
void Begin(E e) {
	if (g_seen) {
		[e waitForFence:g_all];
	}
}
template <typename E>
void End(E e) {
	g_seen = true;
	[e updateFence:g_all];
}

struct Frame {
	unsigned long cf = 0, cw = 0, ch = 0, df = 0, dw = 0, dh = 0, mf = 0, mw = 0, mh = 0, of = 0, ow = 0, oh = 0, usage = 0;
	unsigned      in_w = 0, in_h = 0;
	float         jitter[2] {}, mv_scale[2] {}, mv_bias[2] {};
	int           reversed = 0, exposure = 0, reset = 0;
};

bool ReadFrame(const std::string& base, Frame& f) {
	FILE* in = std::fopen((base + ".txt").c_str(), "r");
	if (in == nullptr) {
		return false;
	}
	unsigned           k = 0;
	unsigned long long flip = 0;
	const int n = std::fscanf(in,
	                          "k %u flip %llu color %lu %lux%lu depth %lu %lux%lu motion %lu %lux%lu output %lu %lux%lu usage 0x%lx in %ux%u "
	                          "jitter %g %g mv_scale %g %g mv_bias %g %g reversed %d exposure %d reset %d",
	                          &k, &flip, &f.cf, &f.cw, &f.ch, &f.df, &f.dw, &f.dh, &f.mf, &f.mw, &f.mh, &f.of, &f.ow, &f.oh,
	                          &f.usage, &f.in_w, &f.in_h, &f.jitter[0], &f.jitter[1], &f.mv_scale[0], &f.mv_scale[1],
	                          &f.mv_bias[0], &f.mv_bias[1], &f.reversed, &f.exposure, &f.reset);
	std::fclose(in);
	return n == 26;
}

id<MTLTexture> Texture(unsigned long format, unsigned long w, unsigned long h, MTLTextureUsage usage) {
	auto* d        = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:static_cast<MTLPixelFormat>(format)
	                                                                    width:w
	                                                                   height:h
	                                                                mipmapped:NO];
	d.storageMode = MTLStorageModePrivate;
	d.usage       = usage;
	return [g_dev newTextureWithDescriptor:d];
}

// The raw file into the texture (through a shared buffer and a blit).
bool Upload(id<MTLCommandQueue> q, const std::string& path, id<MTLTexture> t) {
	FILE* in = std::fopen(path.c_str(), "rb");
	if (in == nullptr) {
		return false;
	}
	std::fseek(in, 0, SEEK_END);
	const long size = std::ftell(in);
	std::fseek(in, 0, SEEK_SET);
	id<MTLBuffer> b = [g_dev newBufferWithLength:static_cast<NSUInteger>(size) options:MTLResourceStorageModeShared];
	const bool    ok = std::fread(b.contents, 1, static_cast<size_t>(size), in) == static_cast<size_t>(size);
	std::fclose(in);
	if (!ok || size % static_cast<long>(t.height) != 0) {
		return false;
	}
	id<MTLCommandBuffer>      cb   = [q commandBuffer];
	id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
	[blit copyFromBuffer:b
	           sourceOffset:0
	      sourceBytesPerRow:static_cast<NSUInteger>(size) / t.height
	    sourceBytesPerImage:static_cast<NSUInteger>(size)
	             sourceSize:MTLSizeMake(t.width, t.height, 1)
	              toTexture:t
	       destinationSlice:0
	       destinationLevel:0
	      destinationOrigin:MTLOriginMake(0, 0, 0)];
	[blit endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	return cb.status == MTLCommandBufferStatusCompleted;
}

uint32_t TexelBytes(unsigned long f) {
	switch (static_cast<MTLPixelFormat>(f)) {
		case MTLPixelFormatRGBA16Float:
		case MTLPixelFormatRG32Float: return 8;
		case MTLPixelFormatRGBA32Float: return 16;
		default: return 4;
	}
}

} // namespace

int main(int argc, char** argv) {
	@autoreleasepool {
		if (argc < 2) {
			std::fprintf(stderr, "usage: mfx_direct_val <capture dir> [frames]\n");
			return 2;
		}
		const std::string dir    = argv[1];
		const int         frames = argc > 2 ? std::atoi(argv[2]) : 1 << 20;
		g_dev                    = MTLCreateSystemDefaultDevice();
		g_all                    = [g_dev newFence];
		Scaler::Init(g_dev, {[](id<MTLBlitCommandEncoder> e) { Begin(e); }, [](id<MTLBlitCommandEncoder> e) { End(e); },
		                     [](id<MTLComputeCommandEncoder> e) { Begin(e); }, [](id<MTLComputeCommandEncoder> e) { End(e); }, nullptr,
		                     nullptr});
		id<MTLCommandQueue> q = [g_dev newCommandQueue];
		Frame               f0;
		if (!ReadFrame(dir + "/mfx0", f0)) {
			std::fprintf(stderr, "no %s/mfx0.txt\n", dir.c_str());
			return 2;
		}
		const MTLTextureUsage in_usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
		id<MTLTexture>        color = Texture(f0.cf, f0.cw, f0.ch, in_usage), depth = Texture(f0.df, f0.dw, f0.dh, in_usage),
		               motion = Texture(f0.mf, f0.mw, f0.mh, in_usage);
		id<MTLTexture> out[2] = {Texture(f0.of, f0.ow, f0.oh, MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget),
		                         Texture(f0.of, f0.ow, f0.oh,
		                                 MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget | MTLTextureUsageShaderWrite)};
		const NSUInteger bytes = NSUInteger {TexelBytes(f0.of)} * f0.ow * f0.oh;
		id<MTLBuffer>    read[2] = {[g_dev newBufferWithLength:bytes options:MTLResourceStorageModeShared],
		                            [g_dev newBufferWithLength:bytes options:MTLResourceStorageModeShared]};
		std::printf("capture %s: colour %lu %lux%lu depth %lu motion %lu -> output %lu %lux%lu (the run's target usage 0x%lx)\n",
		            dir.c_str(), f0.cf, f0.cw, f0.ch, f0.df, f0.mf, f0.of, f0.ow, f0.oh, f0.usage);
		std::vector<double> ms[2];
		int                 compared = 0, differ = 0;
		// Temporal keeps one scaler per formats and sizes, so both arms share it: one pass over the sequence per arm,
		// each starting with a reset, keeps their histories apart.
		std::vector<std::vector<uint8_t>> first;
		for (int arm = 0; arm < 2; arm++) {
			for (int k = 0; k < frames; k++) {
				Frame          f;
				const auto     base = dir + "/mfx" + std::to_string(k);
				if (!ReadFrame(base, f)) {
					break;
				}
				if (!Upload(q, base + ".color", color) || !Upload(q, base + ".depth", depth) || !Upload(q, base + ".motion", motion)) {
					std::fprintf(stderr, "frame %d: inputs unreadable\n", k);
					return 3;
				}
				Scaler::TemporalJob job;
				job.color = color, job.depth = depth, job.motion = motion, job.output = out[arm];
				job.in_w = f.in_w, job.in_h = f.in_h;
				std::memcpy(job.jitter, f.jitter, sizeof(f.jitter));
				std::memcpy(job.mv_scale, f.mv_scale, sizeof(f.mv_scale));
				std::memcpy(job.mv_bias, f.mv_bias, sizeof(f.mv_bias));
				job.depth_reversed = f.reversed != 0;
				job.auto_exposure  = f.exposure != 0;
				job.reset          = f.reset != 0 || k == 0;
				id<MTLCommandBuffer> cb = [q commandBuffer];
				if (!Scaler::Temporal(cb, job)) {
					std::fprintf(stderr, "frame %d arm %d: MetalFX refused\n", k, arm);
					return 3;
				}
				[cb commit];
				[cb waitUntilCompleted];
				ms[arm].push_back((cb.GPUEndTime - cb.GPUStartTime) * 1000.0);
				id<MTLCommandBuffer>      rb   = [q commandBuffer];
				id<MTLBlitCommandEncoder> blit = [rb blitCommandEncoder];
				[blit copyFromTexture:out[arm]
				                 sourceSlice:0
				                 sourceLevel:0
				                sourceOrigin:MTLOriginMake(0, 0, 0)
				                  sourceSize:MTLSizeMake(f0.ow, f0.oh, 1)
				                    toBuffer:read[arm]
				           destinationOffset:0
				      destinationBytesPerRow:NSUInteger {TexelBytes(f0.of)} * f0.ow
				    destinationBytesPerImage:bytes];
				[blit endEncoding];
				[rb commit];
				[rb waitUntilCompleted];
				const auto* p = static_cast<const uint8_t*>(read[arm].contents);
				if (arm == 0) {
					first.emplace_back(p, p + bytes);
					continue;
				}
				compared++;
				const auto& a    = first[static_cast<size_t>(k)];
				size_t      diff = 0;
				for (NSUInteger i = 0; i < bytes; i += 4) {
					diff += std::memcmp(a.data() + i, p + i, 4) != 0 ? 1u : 0u;
				}
				differ += diff != 0 ? 1 : 0;
				std::printf("frame %d: %s (%zu of %lu words differ)\n", k, diff == 0 ? "SAME BITS" : "DIFFERENT", diff,
				            static_cast<unsigned long>(bytes / 4));
			}
		}
		for (auto& m: ms) {
			std::sort(m.begin(), m.end());
		}
		std::printf("%d frames compared, %d differ; GPU ms per frame, median: today %.3f, direct %.3f\n", compared, differ,
		            ms[0].empty() ? 0.0 : ms[0][ms[0].size() / 2], ms[1].empty() ? 0.0 : ms[1][ms[1].size() / 2]);
		return compared > 0 && differ == 0 ? 0 : 1;
	}
}
