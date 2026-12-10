// psm_drawval: one captured draw's vertex program, several texts, the same inputs: outputs and GPU time.
//   psm_drawval <job.json> [--time rounds]
// The job (made by a script from a local capture): "data" = file with the resources' bytes; "resources" = buffers
// {name, size, foff?, patch: [{offset, ref, add} | {offset, u32}]}, textures {name, w, h, pixfmt, bpp, foff}, samplers;
// "attrs" = [{loc, format, offset}], "stride", "vb" (a buffer's name), "count" = vertices;
// "texts" = [{tag, file, vertex, bind: [{index, res}], out: file or "", words}] ("out": the program stores `words`
// words per vertex in buffer 29). Vertex buffers are bound at 30.
// GPU safety: a 3-vertex run first; a command buffer that is not done after 3 s ends the process (exit 5).
// Captured inputs are game data: local only, never in git.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

[[noreturn]] void Stop(int code, const std::string& why) {
	std::printf("STOP %d %s\n", code, why.c_str());
	std::fflush(nullptr);
	_exit(code);
}

double Run(id<MTLCommandQueue> queue, void (^encode)(id<MTLCommandBuffer>)) {
	id<MTLCommandBuffer> cb   = [queue commandBuffer];
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	encode(cb);
	[cb addCompletedHandler:^(id<MTLCommandBuffer>) { dispatch_semaphore_signal(done); }];
	[cb commit];
	if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 3 * int64_t(NSEC_PER_SEC))) != 0) Stop(5, "timeout");
	if (cb.error != nil) Stop(4, cb.error.localizedDescription.UTF8String);
	return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
}

} // namespace

int main(int argc, char** argv) {
	@autoreleasepool {
		int rounds = 0;
		for (int i = 2; i + 1 < argc; i++) {
			if (std::strcmp(argv[i], "--time") == 0) rounds = std::min(std::atoi(argv[i + 1]), 60);
		}
		NSDictionary* job  = argc > 1 ? [NSJSONSerialization JSONObjectWithData:[NSData dataWithContentsOfFile:@(argv[1])] options:0 error:nil] : nil;
		NSData*       data = job != nil ? [NSData dataWithContentsOfFile:job[@"data"]] : nil;
		if (data == nil) Stop(2, "job");
		id<MTLDevice>       dev   = MTLCreateSystemDefaultDevice();
		id<MTLCommandQueue> queue = [dev newCommandQueue];
		NSMutableDictionary<NSString*, id<MTLBuffer>>*       buffers  = [NSMutableDictionary new];
		NSMutableDictionary<NSString*, id<MTLTexture>>*      textures = [NSMutableDictionary new];
		NSMutableDictionary<NSString*, id<MTLSamplerState>>* samplers = [NSMutableDictionary new];
		for (NSDictionary* r in job[@"resources"]) {
			NSString*    name = r[@"name"];
			const auto   foff = [r[@"foff"] unsignedLongLongValue];
			const auto*  from = static_cast<const uint8_t*>(data.bytes) + foff;
			if ([r[@"type"] isEqualToString:@"buffer"]) {
				const auto    size = [r[@"size"] unsignedLongLongValue];
				id<MTLBuffer> b    = [dev newBufferWithLength:size + 131072 options:MTLResourceStorageModeShared]; // (reads psm does not check stay inside)
				std::memset(b.contents, 0, b.length);
				if (r[@"foff"] != nil && foff + size <= data.length) std::memcpy(b.contents, from, size);
				buffers[name] = b;
			} else if ([r[@"type"] isEqualToString:@"texture"]) {
				MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormat([r[@"pixfmt"] intValue])
				                                                                             width:[r[@"w"] intValue] height:[r[@"h"] intValue] mipmapped:NO];
				d.storageMode    = MTLStorageModeShared;
				id<MTLTexture> t = [dev newTextureWithDescriptor:d];
				const auto     row = [r[@"w"] unsignedLongLongValue] * [r[@"bpp"] unsignedLongLongValue];
				if (foff + row * [r[@"h"] unsignedLongLongValue] <= data.length) {
					[t replaceRegion:MTLRegionMake2D(0, 0, d.width, d.height) mipmapLevel:0 withBytes:from bytesPerRow:row];
				}
				textures[name] = t;
			} else {
				MTLSamplerDescriptor* d  = [MTLSamplerDescriptor new];
				d.supportArgumentBuffers = YES;
				d.sAddressMode           = MTLSamplerAddressMode([r[@"u"] intValue]);
				d.tAddressMode           = MTLSamplerAddressMode([r[@"v"] intValue]);
				d.rAddressMode           = MTLSamplerAddressMode([r[@"w"] intValue]);
				d.minFilter              = MTLSamplerMinMagFilter([r[@"min"] intValue]);
				d.magFilter              = MTLSamplerMinMagFilter([r[@"mag"] intValue]);
				d.mipFilter              = MTLSamplerMipFilter([r[@"mip"] intValue]);
				samplers[name]           = [dev newSamplerStateWithDescriptor:d];
			}
		}
		for (NSDictionary* r in job[@"resources"]) {
			for (NSDictionary* p in r[@"patch"]) {
				auto*          at  = static_cast<uint8_t*>(buffers[r[@"name"]].contents) + [p[@"offset"] unsignedLongLongValue];
				NSString*      ref = p[@"ref"];
				const uint64_t add = [p[@"add"] unsignedLongLongValue];
				if (ref == nil) {
					const uint32_t v = [p[@"u32"] unsignedIntValue];
					std::memcpy(at, &v, 4);
				} else if (buffers[ref] != nil) {
					const uint64_t v = buffers[ref].gpuAddress + add;
					std::memcpy(at, &v, 8);
				} else if (textures[ref] != nil) {
					const auto id = textures[ref].gpuResourceID;
					std::memcpy(at, &id, 8);
				} else if (samplers[ref] != nil) {
					const auto id = samplers[ref].gpuResourceID;
					std::memcpy(at, &id, 8);
				} else {
					Stop(2, std::string("no resource ") + ref.UTF8String);
				}
			}
		}
		MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:16 height:16 mipmapped:NO];
		td.usage                 = MTLTextureUsageRenderTarget;
		td.storageMode           = MTLStorageModePrivate;
		id<MTLTexture> target    = [dev newTextureWithDescriptor:td];
		const auto     count     = [job[@"count"] unsignedIntValue];
		const NSUInteger texts   = [job[@"texts"] count];
		std::vector<std::vector<double>> times(texts);
		NSMutableArray* runs = [NSMutableArray new];
		for (NSDictionary* t in job[@"texts"]) {
			NSError*           error   = nil;
			MTLCompileOptions* options = [MTLCompileOptions new];
			options.languageVersion    = MTLLanguageVersion3_2;
			options.mathMode           = MTLMathModeRelaxed; // as psm compiles
			NSString*      source  = [NSString stringWithContentsOfFile:t[@"file"] encoding:NSUTF8StringEncoding error:nil];
			id<MTLLibrary> library = [dev newLibraryWithSource:source options:options error:&error];
			if (library == nil) Stop(3, std::string([t[@"tag"] UTF8String]) + ": " + [error.localizedDescription substringToIndex:MIN(600ul, error.localizedDescription.length)].UTF8String);
			MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
			d.vertexFunction               = [library newFunctionWithName:t[@"vertex"]];
			d.fragmentFunction             = [library newFunctionWithName:@"psm_sink"];
			d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
			if ([t[@"fetch"] boolValue]) {
				MTLVertexDescriptor* v = [MTLVertexDescriptor vertexDescriptor];
				for (NSDictionary* a in job[@"attrs"]) {
					auto* x       = v.attributes[[a[@"loc"] intValue]];
					x.format      = MTLVertexFormat([a[@"format"] intValue]);
					x.offset      = [a[@"offset"] intValue];
					x.bufferIndex = 30;
				}
				v.layouts[30].stride = [job[@"stride"] intValue];
				d.vertexDescriptor   = v;
			}
			id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:d error:&error];
			if (pso == nil) Stop(3, std::string([t[@"tag"] UTF8String]) + ": " + error.localizedDescription.UTF8String);
			const auto    words   = [t[@"words"] unsignedIntValue];
			id<MTLBuffer> capture = [dev newBufferWithLength:std::max<NSUInteger>(NSUInteger(words) * 4 * count, 16) options:MTLResourceStorageModeShared];
			std::memset(capture.contents, 0xee, capture.length);
			[runs addObject:^double(uint32_t vertices) {
				return Run(queue, ^(id<MTLCommandBuffer> cb) {
					MTLRenderPassDescriptor* pass       = [MTLRenderPassDescriptor new];
					pass.colorAttachments[0].texture    = target;
					pass.colorAttachments[0].loadAction = MTLLoadActionClear;
					id<MTLRenderCommandEncoder> e       = [cb renderCommandEncoderWithDescriptor:pass];
					[e setRenderPipelineState:pso];
					for (NSDictionary* b in t[@"bind"]) [e setVertexBuffer:buffers[b[@"res"]] offset:0 atIndex:[b[@"index"] intValue]];
					[e setVertexBuffer:buffers[job[@"vb"]] offset:0 atIndex:30];
					[e setVertexBuffer:capture offset:0 atIndex:29];
					for (NSString* k in buffers) [e useResource:buffers[k] usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
					for (NSString* k in textures) [e useResource:textures[k] usage:MTLResourceUsageRead stages:MTLRenderStageVertex];
					[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:vertices];
					[e endEncoding];
				});
			}];
			double (^run)(uint32_t) = runs.lastObject;
			const double probe      = run(3);
			if (probe > 100.0) Stop(6, "slow probe");
			const double all = run(count);
			std::printf("%s probe %.3f ms, %u vertices %.3f ms\n", [t[@"tag"] UTF8String], probe, count, all);
			if ([t[@"out"] length] != 0) [[NSData dataWithBytesNoCopy:capture.contents length:capture.length freeWhenDone:NO] writeToFile:t[@"out"] atomically:NO];
		}
		for (int k = 0; k < rounds; k++) {
			for (NSUInteger q = 0; q < texts; q++) {
				const NSUInteger which = (q + k) % texts;
				double (^run)(uint32_t) = runs[which];
				times[which].push_back(run(count));
			}
		}
		for (NSUInteger q = 0; rounds != 0 && q < texts; q++) {
			auto& v = times[q];
			std::ranges::sort(v);
			std::printf("TIME %s median %.4f min %.4f ms\n", [job[@"texts"][q][@"tag"] UTF8String], v[v.size() / 2], v.front());
		}
	}
	return 0;
}
