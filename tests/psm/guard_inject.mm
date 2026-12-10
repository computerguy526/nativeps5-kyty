// psmetal guard fault injection (GPU; boxes only, NEVER the laptop). One case per process:
//   guard_inject <case> [iterations]
// cases: probe | calib | long_cs <iters> | long_ps <iters> | loop_cs | loop_ps | loop_vs | loop_ps_budget | loop_cs_budget |
//        instances | wild
// Exit: 0 completed, 3 completed after the guard stopped submitting, 86 error exit, 88 stall exit (guard),
//       97 the test's own failsafe (the guard FAILED). Prints one RESULT line.
// Build: clang++ -std=c++20 -fobjc-arc -O1 -I src src/graphics/psm/psm_guard.mm tests/psm/guard_inject.mm
//        -framework Metal -framework Foundation -o guard_inject
#include "graphics/psm/psm_guard.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <time.h>
#include <unistd.h>

namespace G = Libs::Graphics::Psm::Guard;

static double NowS() { return static_cast<double>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW)) / 1e9; }

static NSString* const Source =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "struct P { uint iters; uint stop; uint budget; uint pad; };\n"
     // Work the compiler cannot fold: depends on buffer contents.
     "static inline uint work(const device P* p, uint seed, uint budget_on) {\n"
     "  uint acc = seed; uint budget = p->budget; uint i = 0;\n"
     "  while (p->stop == 0u ? true : i < p->iters) {\n"
     "    if (budget_on != 0u) { if (budget == 0u) break; budget--; }\n"
     "    acc = acc * 1664525u + 1013904223u + i; i++;\n"
     "  }\n"
     "  return acc; }\n"
     "kernel void cs(uint2 id [[thread_position_in_grid]], const device P* p [[buffer(0)]], device uint* out [[buffer(1)]]) {\n"
     "  out[(id.y * 1024u + id.x) & 1048575u] = work(p, id.x ^ id.y, 0u); }\n"
     "kernel void cs_budget(uint2 id [[thread_position_in_grid]], const device P* p [[buffer(0)]], device uint* out [[buffer(1)]]) {\n"
     "  out[(id.y * 1024u + id.x) & 1048575u] = work(p, id.x ^ id.y, 1u); }\n"
     "struct V { float4 pos [[position]]; float v; };\n"
     "vertex V vs(uint vid [[vertex_id]], uint iid [[instance_id]]) {\n"
     "  V o; float2 q = float2(float((vid << 1) & 2), float(vid & 2));\n"
     "  o.pos = float4(q * 2.0 - 1.0, 0.0, 1.0); o.v = float(iid); return o; }\n"
     "vertex V vs_loop(uint vid [[vertex_id]], const device P* p [[buffer(0)]]) {\n"
     "  V o; float2 q = float2(float((vid << 1) & 2), float(vid & 2));\n"
     "  o.pos = float4(q * 2.0 - 1.0, 0.0, 1.0); o.v = float(work(p, vid, 0u) & 255u); return o; }\n"
     "fragment float4 ps(V in [[stage_in]]) { return float4(in.v, 0, 0, 1); }\n"
     "fragment float4 ps_loop(V in [[stage_in]], const device P* p [[buffer(0)]]) {\n"
     "  return float4(float(work(p, uint(in.pos.x), 0u) & 255u) / 255.0, 0, 0, 1); }\n"
     "fragment float4 ps_budget(V in [[stage_in]], const device P* p [[buffer(0)]]) {\n"
     "  return float4(float(work(p, uint(in.pos.x), 1u) & 255u) / 255.0, 0, 0, 1); }\n"
     "struct A { const device uint* ptr; };\n"
     "kernel void cs_wild(uint2 id [[thread_position_in_grid]], const device A* a [[buffer(0)]], device uint* out [[buffer(1)]]) {\n"
     "  out[id.x & 1023u] = a->ptr[id.x + id.y * 4096u]; }\n";

struct P {
	uint32_t iters, stop, budget, pad;
};

int main(int argc, char** argv) {
	@autoreleasepool {
		const std::string which = argc > 1 ? argv[1] : "probe";
		const uint32_t    iters = argc > 2 ? static_cast<uint32_t>(std::strtoul(argv[2], nullptr, 0)) : 64;
		id<MTLDevice>     device = MTLCreateSystemDefaultDevice();
		if (device == nil) {
			std::printf("RESULT %s no device\n", which.c_str());
			return 2;
		}
		G::Init(device);
		NSError*       error = nil;
		id<MTLLibrary> lib   = [device newLibraryWithSource:Source options:nil error:&error];
		if (lib == nil) {
			std::printf("RESULT %s compile failed: %s\n", which.c_str(), error.localizedDescription.UTF8String);
			return 2;
		}
		id<MTLCommandQueue> queue = [device newCommandQueue];
		id<MTLBuffer>       pbuf  = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
		id<MTLBuffer>       out   = [device newBufferWithLength:4 << 20 options:MTLResourceStorageModeShared];
		auto*               p     = static_cast<P*>(pbuf.contents);
		const bool endless = which.starts_with("loop_");
		// stop == 0: endless. Budgets as the library's: 4096 graphics, 262144 compute.
		*p = {iters, endless ? 0u : 1u, which == "loop_cs_budget" ? 262144u : 4096u, 0};

		id<MTLCommandBuffer> cb = [queue commandBuffer];
		const bool           render =
		    which == "loop_ps" || which == "loop_vs" || which == "loop_ps_budget" || which == "instances" ||
		    which == "long_ps";
		if (render) {
			MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
			                                                                               width:3840
			                                                                              height:2160
			                                                                           mipmapped:NO];
			td.usage       = MTLTextureUsageRenderTarget;
			td.storageMode = MTLStorageModePrivate;
			id<MTLTexture>               rt = [device newTextureWithDescriptor:td];
			MTLRenderPipelineDescriptor* pd = [MTLRenderPipelineDescriptor new];
			pd.vertexFunction   = [lib newFunctionWithName:which == "loop_vs" ? @"vs_loop" : @"vs"];
			pd.fragmentFunction = [lib newFunctionWithName:which == "loop_ps" || which == "long_ps" ? @"ps_loop"
			                                               : which == "loop_ps_budget" ? @"ps_budget" : @"ps"];
			pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
			id<MTLRenderPipelineState> pso = [device newRenderPipelineStateWithDescriptor:pd error:&error];
			if (pso == nil) {
				std::printf("RESULT %s pipeline failed: %s\n", which.c_str(), error.localizedDescription.UTF8String);
				return 2;
			}
			MTLRenderPassDescriptor* rp       = [MTLRenderPassDescriptor new];
			rp.colorAttachments[0].texture     = rt;
			rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
			rp.colorAttachments[0].storeAction = MTLStoreActionStore;
			id<MTLRenderCommandEncoder> enc    = [cb renderCommandEncoderWithDescriptor:rp];
			[enc setRenderPipelineState:pso];
			[enc setVertexBuffer:pbuf offset:0 atIndex:0];
			[enc setFragmentBuffer:pbuf offset:0 atIndex:0];
			uint32_t vertices = 3, instances = 1;
			if (which == "instances") {
				// A count as read from a garbage record: the guard's clamp is what the library applies.
				instances = 0xfffffff0u;
				if (!G::ClampDraw(vertices, instances)) return 2;
			}
			[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:vertices instanceCount:instances];
			[enc endEncoding];
			G::NoteShader(0x1111000000000001ull);
		} else {
			const bool wild = which == "wild";
			id<MTLComputePipelineState> pso = [device
			    newComputePipelineStateWithFunction:[lib newFunctionWithName:wild ? @"cs_wild"
			                                                                 : which == "loop_cs_budget" ? @"cs_budget" : @"cs"]
			                                  error:&error];
			if (pso == nil) {
				std::printf("RESULT %s pipeline failed: %s\n", which.c_str(), error.localizedDescription.UTF8String);
				return 2;
			}
			id<MTLBuffer> abuf = nil;
			if (wild) {
				// An address no buffer of ours backs (a guest pointer through a missing page-table entry).
				abuf = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
				const uint64_t address = 0x00000f0f12340000ull;
				std::memcpy(abuf.contents, &address, 8);
			}
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			[enc setComputePipelineState:pso];
			[enc setBuffer:wild ? abuf : pbuf offset:0 atIndex:0];
			[enc setBuffer:out offset:0 atIndex:1];
			uint32_t x = which == "probe" ? 1 : 1024, y = x, z = 1;
			if (!G::ClampDispatch(x, y, z)) return 2;
			[enc dispatchThreadgroups:MTLSizeMake(x / 16 + (x < 16), y / 16 + (y < 16), z) threadsPerThreadgroup:MTLSizeMake(x < 16 ? 1 : 16, y < 16 ? 1 : 16, 1)];
			[enc endEncoding];
			G::NoteShader(wild ? 0x2222000000000002ull : 0x1111000000000002ull);
		}
		const double start = NowS();
		// The test's own failsafe, independent of the guard: 4.5 s.
		std::thread([start, which] {
			while (NowS() - start < 4.5) usleep(50 * 1000);
			std::printf("RESULT %s FAILSAFE after %.2f s (the guard did not act)\n", which.c_str(), NowS() - start);
			std::fflush(stdout);
			_exit(97);
		}).detach();
		if (!G::Watch(cb)) return 2;
		[cb commit];
		while (cb.status != MTLCommandBufferStatusCompleted && cb.status != MTLCommandBufferStatusError) usleep(2000);
		usleep(20 * 1000); // the completion handler
		const auto stats = G::GetStats();
		std::printf("RESULT %s done wall %.3f s gpu %.3f s status %ld stopped %d clamps %llu max_stall %llu ms\n",
		            which.c_str(), NowS() - start, cb.GPUEndTime - cb.GPUStartTime, static_cast<long>(cb.status),
		            stats.stopped ? 1 : 0, static_cast<unsigned long long>(stats.clamps),
		            static_cast<unsigned long long>(stats.max_stall_ms));
		std::fflush(stdout);
		return stats.stopped ? 3 : 0;
	}
}
