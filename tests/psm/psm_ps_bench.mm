// psm_ps_bench: relative GPU cost of the converter's flag sets on a local corpus of pixel shaders,
// with made-up inputs (constants 0.5, noise textures): fullscreen draws, GPU time, best of N.
// Shaders with loops are left out (made-up inputs could spin them).
//   psm_ps_bench <dir> [--max N] [--words MIN MAX] flagset flagset ...     (hex flag sets)
#include "graphics/psm/psm_spirv.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;
namespace fs = std::filesystem;

static const char* kVertex = R"(
#include <metal_stdlib>
using namespace metal;
struct Out { float4 p [[position]]; float4 a0 [[user(locn0)]]; float4 a1 [[user(locn1)]]; float4 a2 [[user(locn2)]];
 float4 a3 [[user(locn3)]]; float4 a4 [[user(locn4)]]; float4 a5 [[user(locn5)]]; float4 a6 [[user(locn6)]]; float4 a7 [[user(locn7)]];
 float4 a8 [[user(locn8)]]; float4 a9 [[user(locn9)]]; float4 a10 [[user(locn10)]]; float4 a11 [[user(locn11)]]; };
vertex Out vs(uint v [[vertex_id]]) { Out o; float2 p = float2(v == 1 ? 3.0 : -1.0, v == 2 ? 3.0 : -1.0); o.p = float4(p, 0.5, 1.0);
 float4 a = float4(p * 4.0, 0.7, 1.0); o.a0 = a; o.a1 = a.yxzw; o.a2 = a * 0.5; o.a3 = float4(0.1, 0.2, 0.9, 1.0); o.a4 = o.a3; o.a5 = o.a3; o.a6 = a; o.a7 = a; o.a8 = a; o.a9 = a; o.a10 = a; o.a11 = a; return o; }
)";

int main(int argc, char** argv) {
	std::vector<uint32_t> sets;
	fs::path dir = argv[1];
	size_t   max = 24, lo = 0, hi = 60000;
	for (int i = 2; i < argc; i++) {
		const std::string a = argv[i];
		if (a == "--max") max = std::strtoul(argv[++i], nullptr, 0);
		else if (a == "--words") { lo = std::strtoul(argv[++i], nullptr, 0); hi = std::strtoul(argv[++i], nullptr, 0); }
		else sets.push_back(static_cast<uint32_t>(std::strtoul(a.c_str(), nullptr, 16)));
	}
	std::vector<fs::path> files;
	for (const auto& e: fs::directory_iterator(dir)) if (e.path().extension() == ".spv") files.push_back(e.path());
	std::ranges::sort(files);
	id<MTLDevice>       device = MTLCreateSystemDefaultDevice();
	id<MTLCommandQueue> queue  = [device newCommandQueue];
	NSError*            error  = nil;
	id<MTLFunction> vs = [[device newLibraryWithSource:@(kVertex) options:nil error:&error] newFunctionWithName:@"vs"];
	id<MTLBuffer> data = [device newBufferWithLength:1 << 20 options:MTLResourceStorageModeShared];
	for (uint32_t i = 0; i < (1u << 18); i++) static_cast<float*>(data.contents)[i] = 0.25f + 0.5f * float((i * 2654435761u) >> 24) / 255.0f;
	id<MTLBuffer> srt = [device newBufferWithLength:65536 options:MTLResourceStorageModeShared]; // shader data, SRT: zeros
	// (bit 15: GET_LOD_STATS' no-counter flag, in every shader data dword)
	if (std::getenv("BENCH_STATS") == nullptr) for (uint32_t i = 0; i < 16384; i++) static_cast<uint32_t*>(srt.contents)[i] = 0x8000u;
	const auto texture = [&](MTLTextureType type, MTLPixelFormat format) {
		MTLTextureDescriptor* d = [MTLTextureDescriptor new];
		d.textureType = type; d.pixelFormat = format; d.width = 64; d.height = 64; d.mipmapLevelCount = 1;
		if (type == MTLTextureType2DArray) d.arrayLength = 6;
		if (type == MTLTextureType3D) d.depth = 4;
		d.usage = MTLTextureUsageShaderRead | (format == MTLPixelFormatDepth32Float ? MTLTextureUsageRenderTarget : 0);
		d.storageMode = format == MTLPixelFormatDepth32Float ? MTLStorageModePrivate : MTLStorageModeShared;
		id<MTLTexture> t = [device newTextureWithDescriptor:d];
		if (format == MTLPixelFormatRGBA8Unorm) {
			std::vector<uint8_t> px(64 * 64 * 4 * 6);
			for (size_t i = 0; i < px.size(); i++) px[i] = uint8_t((i * 2654435761u) >> 25) + 100;
			const uint32_t slices = type == MTLTextureType2DArray ? 6 : 1;
			for (uint32_t s = 0; s < slices; s++) [t replaceRegion:MTLRegionMake3D(0, 0, 0, 64, 64, type == MTLTextureType3D ? 4 : 1) mipmapLevel:0 slice:s withBytes:px.data() bytesPerRow:256 bytesPerImage:16384];
		}
		return t;
	};
	id<MTLTexture> t2 = texture(MTLTextureType2D, MTLPixelFormatRGBA8Unorm), ta = texture(MTLTextureType2DArray, MTLPixelFormatRGBA8Unorm),
	               t3 = texture(MTLTextureType3D, MTLPixelFormatRGBA8Unorm), d2 = texture(MTLTextureType2D, MTLPixelFormatDepth32Float),
	               da = texture(MTLTextureType2DArray, MTLPixelFormatDepth32Float);
	MTLSamplerDescriptor* sd = [MTLSamplerDescriptor new];
	sd.supportArgumentBuffers = YES; sd.minFilter = sd.magFilter = MTLSamplerMinMagFilterLinear; sd.compareFunction = MTLCompareFunctionLess;
	sd.sAddressMode = sd.tAddressMode = MTLSamplerAddressModeRepeat;
	id<MTLSamplerState> s = [device newSamplerStateWithDescriptor:sd];
	MTLTextureDescriptor* rd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:1024 height:1024 mipmapped:NO];
	rd.usage = MTLTextureUsageRenderTarget; rd.storageMode = MTLStorageModePrivate;
	id<MTLTexture> rt[8];
	for (auto& r: rt) r = [device newTextureWithDescriptor:rd];
	std::vector<double> sum(sets.size(), 0.0), ratio(sets.size(), 0.0);
	size_t used = 0;
	for (const auto& f: files) {
		if (used >= max) break;
		@autoreleasepool {
			std::ifstream in(f, std::ios::binary);
			std::string b((std::istreambuf_iterator<char>(in)), {});
			std::vector<uint32_t> w(b.size() / 4);
			std::memcpy(w.data(), b.data(), w.size() * 4);
			if (w.size() < lo || w.size() > hi) continue;
			bool pixel = false;
			for (size_t i = 5; i < w.size() && (w[i] >> 16u) != 0; i += w[i] >> 16u) if ((w[i] & 0xffffu) == 15u) { pixel = w[i + 1] == 4; break; }
			if (!pixel) continue;
			std::vector<id<MTLRenderPipelineState>> psos;
			std::vector<id<MTLBuffer>> args;
			ShaderReflection refl;
			bool ok = true;
			for (const auto set: sets) {
				auto r = SpirvToMsl(w, ShaderType::Pixel, set);
				if (!r.ok || r.msl.find("psm_loop") != std::string::npos || r.refl.writes_memory) { ok = false; break; }
				MTLCompileOptions* o = [MTLCompileOptions new];
				o.languageVersion = MTLLanguageVersion3_2; o.mathMode = MTLMathModeRelaxed;
				id<MTLLibrary> lib = [device newLibraryWithSource:@(r.msl.c_str()) options:o error:&error];
				MTLRenderPipelineDescriptor* pd = [MTLRenderPipelineDescriptor new];
				pd.vertexFunction = vs; pd.fragmentFunction = [lib newFunctionWithName:@"main0"];
				for (uint32_t c = 0; c < 8; c++) if (r.refl.color_type[c] != OutputType::None) { if (r.refl.color_type[c] != OutputType::Float) ok = false; pd.colorAttachments[c].pixelFormat = MTLPixelFormatRGBA16Float; }
				if (!ok) break;
				id<MTLRenderPipelineState> p = [device newRenderPipelineStateWithDescriptor:pd error:&error];
				if (p == nil) { std::printf("%s: %s\n", f.stem().c_str(), error.localizedDescription.UTF8String); ok = false; break; }
				id<MTLBuffer> a = [device newBufferWithLength:65536 options:MTLResourceStorageModeShared];
				ArgWriter writer(r.refl, a.contents, a.gpuAddress);
				for (const auto& b: r.refl.bindings) for (uint32_t e = 0; e < b.count; e++) {
					const auto k = static_cast<uint32_t>(b.kind);
					if (b.cls == SlotClass::Buffer) writer.Buffer(b.slot + e, (k == 0 || k == 57) ? data.gpuAddress + e * 4096 : srt.gpuAddress, (k == 0 || k == 57) ? 65536 : 65536);
					else if (b.cls == SlotClass::Sampler) writer.Resource(b.slot + e, s.gpuResourceID);
					else { const uint32_t dim = k >= 22 && k <= 28 ? k - 22 : (k - 1) % 7; const bool depth = k >= 22 && k <= 28;
						id<MTLTexture> t = dim == 6 ? t3 : (dim == 1 || dim == 3) ? (depth ? da : ta) : (depth ? d2 : t2); writer.Resource(b.slot + e, t.gpuResourceID); }
				}
				psos.push_back(p); args.push_back(a); refl = r.refl;
			}
			if (!ok) continue;
			std::vector<double> best(sets.size(), 1e9);
			for (uint32_t n = 0; n < 5; n++) for (size_t i = 0; i < sets.size(); i++) {
				MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor new];
				for (uint32_t c = 0; c < 8; c++) if (refl.color_type[c] != OutputType::None) { pass.colorAttachments[c].texture = rt[c]; pass.colorAttachments[c].loadAction = MTLLoadActionDontCare; pass.colorAttachments[c].storeAction = MTLStoreActionDontCare; }
				id<MTLCommandBuffer> cb = [queue commandBuffer];
				id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
				[e setRenderPipelineState:psos[i]];
				[e setFragmentBuffer:args[i] offset:0 atIndex:ArgsBufferIndex];
				[e setFragmentBuffer:data offset:8192 atIndex:PushBufferIndex];
				[e useResource:data usage:MTLResourceUsageRead stages:MTLRenderStageFragment]; [e useResource:srt usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
				for (id<MTLTexture> t: {t2, ta, t3, d2, da}) [e useResource:t usage:MTLResourceUsageRead stages:MTLRenderStageFragment];
				for (uint32_t k = 0; k < 4; k++) [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
				[e endEncoding]; [cb commit]; [cb waitUntilCompleted];
				if (cb.error != nil) { std::printf("GPU error %s\n", cb.error.localizedDescription.UTF8String); return 1; }
				best[i] = std::min(best[i], (cb.GPUEndTime - cb.GPUStartTime) * 1e3);
			}
			used++;
			std::printf("%-28s %6zu", f.stem().c_str(), w.size());
			for (size_t i = 0; i < sets.size(); i++) { std::printf(" %7.3f", best[i]); sum[i] += best[i]; ratio[i] += std::log(best[i] / best[0]); }
			std::printf("\n");
			std::fflush(stdout);
		}
	}
	std::printf("shaders %zu\nset    sum_ms  vs_first(geo)\n", used);
	for (size_t i = 0; i < sets.size(); i++) std::printf("%04x %8.2f  %.3f\n", sets[i], sum[i], std::exp(ratio[i] / double(std::max<size_t>(used, 1))));
}
