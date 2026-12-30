// psm-src: src/graphics/psm/psm_segptr.cpp
// psm shader tests on the local GPU (synthetic shaders): the argument buffer ABI (slots, sizes
// table, push constants), loop budgets, the unchecked variant, missing pixel inputs, rect lists.
// psm-src: src/graphics/psm/psm_spirv.cpp
// psm-src: src/graphics/psm/psm_shader.mm
// psm-src: src/graphics/psm/psm_cache.cpp
// psm-src: src/graphics/psm/psm_cache_run.cpp
// psm-flags: -DXXH_INLINE_ALL
// psm-flags: -I/opt/homebrew/opt/spirv-cross/include -DXXH_INLINE_ALL
// psm-flags: /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-msl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-glsl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-core.a
#include "graphics/psm/psm_guard.h"
#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_shader.h"

#include "psm_shader_spv.inc"

#import <Metal/Metal.h>

#include <algorithm>
#include <cstdio>
#include <initializer_list>
#include <cstring>
#include <vector>

namespace Libs::Graphics::Psm::Guard {
bool Denied(uint64_t) noexcept { // the learned deny list (psm_guard)
	return false;
}
} // namespace Libs::Graphics::Psm::Guard

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;
using Kind = ShaderRecompiler::IR::DescriptorBindingKind;

static int g_failures = 0;
#define CHECK(cond)                                                                                \
	do {                                                                                           \
		if (!(cond)) {                                                                             \
			std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #cond);                             \
			g_failures++;                                                                          \
		}                                                                                          \
	} while (0)

static void AbiTest(id<MTLDevice> device, id<MTLCommandQueue> queue, uint32_t flags) {
	auto* m = GetShaderModule(AbiComp, ShaderType::Compute, 1, flags, true);
	CHECK(m->state == ShaderState::Ready);
	if (m->state != ShaderState::Ready) return;
	const auto& r = m->refl;
	const auto* buffers = r.Find(Kind::Buffers);
	const auto* image   = r.Find(static_cast<Kind>(3));
	const auto* storage = r.Find(static_cast<Kind>(31));
	const auto* sampler = r.Find(Kind::Samplers);
	const auto* srt     = r.Find(Kind::FlattenedSrt);
	CHECK(buffers && image && storage && sampler && srt);
	if (!buffers || !image || !storage || !sampler || !srt) return;
	CHECK(buffers->count == 3 && image->count == 2 && sampler->count == 2 && r.uses_push && r.writes_memory);
	CHECK(r.workgroup[0] == 8 && r.workgroup[1] == 1);
	const bool unchecked = (flags & ShaderFlagUnchecked) != 0;
	CHECK((r.sizes_slot >= 0) == !unchecked);

	NSError* error = nil;
	id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:m->function error:&error];
	CHECK(pso != nil);
	if (pso == nil) return;
	id<MTLBuffer> data = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
	auto*         w    = static_cast<uint32_t*>(data.contents);
	std::memset(w, 0xee, 4096);
	w[256 + 2] = 1234;            // buffers[1] at +1024
	w[768 + 1] = 5678;            // flattened_srt at +3072
	MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
	                                                                              width:1 height:1 mipmapped:NO];
	td.usage       = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
	td.storageMode = MTLStorageModeShared;
	id<MTLTexture> t[3];
	for (uint32_t i = 0; i < 3; i++) {
		t[i] = [device newTextureWithDescriptor:td];
		const uint8_t px[4] = {10, uint8_t(20 + i), 30, 255};
		[t[i] replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:px bytesPerRow:4];
	}
	MTLSamplerDescriptor* sd   = [MTLSamplerDescriptor new];
	sd.supportArgumentBuffers  = YES;
	id<MTLSamplerState> s      = [device newSamplerStateWithDescriptor:sd];
	id<MTLBuffer>       args   = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
	ArgWriter           writer(r, args.contents, args.gpuAddress);
	writer.Buffer(buffers->slot + 0, data.gpuAddress, 64);
	writer.Buffer(buffers->slot + 1, data.gpuAddress + 1024, 256);
	writer.Buffer(buffers->slot + 2, data.gpuAddress + 2048, 500);
	writer.Buffer(srt->slot, data.gpuAddress + 3072, 64);
	writer.Resource(image->slot + 0, t[0].gpuResourceID);
	writer.Resource(image->slot + 1, t[1].gpuResourceID);
	writer.Resource(storage->slot, t[2].gpuResourceID);
	writer.Resource(sampler->slot + 0, s.gpuResourceID);
	writer.Resource(sampler->slot + 1, s.gpuResourceID);
	uint32_t push[32] = {};
	push[0]  = 1; // k += 2 never reaches 1: the loop budget ends it
	push[31] = 777;
	id<MTLCommandBuffer>         cb = [queue commandBuffer];
	id<MTLComputeCommandEncoder> e  = [cb computeCommandEncoder];
	[e setComputePipelineState:pso];
	[e setBuffer:args offset:0 atIndex:ArgsBufferIndex];
	[e setBytes:push length:sizeof(push) atIndex:PushBufferIndex];
	[e useResource:data usage:MTLResourceUsageRead | MTLResourceUsageWrite];
	[e useResource:args usage:MTLResourceUsageRead];
	for (auto& x: t) [e useResource:x usage:MTLResourceUsageRead | MTLResourceUsageWrite];
	[e dispatchThreadgroups:MTLSizeMake(1, 1, 1)
	    threadsPerThreadgroup:MTLSizeMake(r.workgroup[0], r.workgroup[1], r.workgroup[2])];
	[e endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	CHECK(cb.error == nil);
	CHECK(w[0] == (unchecked ? 0x40000000u : 16u));
	CHECK(w[1] == 1234);
	CHECK(w[2] == (unchecked ? 0x40000000u : 125u));
	CHECK(w[3] == 5678);
	CHECK(w[4] == 777);
	CHECK(w[5] == 21);
	CHECK(w[7] == 262144u);
	uint8_t px[4] = {};
	[t[2] getBytes:px bytesPerRow:4 fromRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0];
	CHECK(px[0] == 0 && px[1] == 255);
}

// The cheaper code (fast half exports, near reads unchecked, constant reads) computes the same.
static void OptTest(id<MTLDevice> device, id<MTLCommandQueue> queue) {
	const auto plain = SpirvToMsl(OptComp, ShaderType::Compute, 0);
	const auto fast  = SpirvToMsl(OptComp, ShaderType::Compute,
	                              ShaderFlagFastHalf | ShaderFlagNearUnchecked | ShaderFlagConstantReads);
	CHECK(plain.ok && fast.ok);
	const auto count = [](const std::string& text, const char* what) {
		size_t n = 0;
		for (size_t at = 0; (at = text.find(what, at)) != std::string::npos; at++) n++;
		return n;
	};
	CHECK(count(plain.msl, "31743u") == 2 && count(fast.msl, "31743u") == 0);
	CHECK(count(plain.msl, "half2(") == 0 && count(fast.msl, "half2(") == 1);
	CHECK(count(plain.msl, "BufferSize[") == 3 && count(fast.msl, "BufferSize[") == 1);
	CHECK(count(plain.msl, "device ") > 0 && count(fast.msl, "device ") == 0);
	uint32_t results[2][4] = {};
	for (uint32_t pass = 0; pass < 2; pass++) {
		auto* m = GetShaderModule(OptComp, ShaderType::Compute, 10 + pass,
		                          pass == 0 ? 0u : uint32_t(ShaderFlagUnchecked), true);
		CHECK(m->state == ShaderState::Ready);
		if (m->state != ShaderState::Ready) return;
		const auto& r       = m->refl;
		const auto* buffers = r.Find(Kind::Buffers);
		const auto* storage = r.Find(static_cast<Kind>(34));
		const auto* data    = r.Find(Kind::ShaderData);
		CHECK(buffers && storage && data);
		if (!buffers || !storage || !data) return;
		NSError* error = nil;
		id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:m->function error:&error];
		id<MTLBuffer> memory = [device newBufferWithLength:8192 options:MTLResourceStorageModeShared];
		auto*         w      = static_cast<uint32_t*>(memory.contents);
		w[2]         = 0x3f800000u;             // buffers[0]: 1.0 at byte 8
		w[256 + 4]   = 0xc0200000u;             // buffers[1] at +1024: -2.5 at byte 12 + prefix 4
		w[256 + 101] = 99;                      // ... and byte 400 + 4
		w[1024]      = 4u << 8u;                // shader data at +4096: base adjustments 0 and 4
		w[1024 + 1]  = pass == 0 ? 5000u : 3u;  // a far read: out of range in the checked module
		w[1024 + 2]  = 0x3f800000u;
		w[3]         = 4242;
		MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Uint
		                                                                              width:1 height:1 mipmapped:NO];
		td.usage       = MTLTextureUsageShaderWrite;
		td.storageMode = MTLStorageModeShared;
		id<MTLTexture> t    = [device newTextureWithDescriptor:td];
		id<MTLBuffer>  args = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
		ArgWriter      writer(r, args.contents, args.gpuAddress);
		writer.Buffer(buffers->slot, memory.gpuAddress, 64);
		writer.Buffer(buffers->slot + 1, memory.gpuAddress + 1024, 1024);
		writer.Buffer(data->slot, memory.gpuAddress + 4096, 64);
		writer.Resource(storage->slot, t.gpuResourceID);
		id<MTLCommandBuffer>         cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> e  = [cb computeCommandEncoder];
		[e setComputePipelineState:pso];
		[e setBuffer:args offset:0 atIndex:ArgsBufferIndex];
		[e useResource:memory usage:MTLResourceUsageRead];
		[e useResource:t usage:MTLResourceUsageWrite];
		[e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
		[e endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		CHECK(cb.error == nil);
		// The half conversion over the whole range, against the guest's (toward zero).
		const auto exact = [](uint32_t bits) {
			const uint32_t a = bits & 0x7fffffffu, sign = (bits >> 16u) & 0x8000u;
			if (a >= 0x7f800000u) return (((a >> 13u) & 0x7fffu) | (a > 0x7f800000u ? 0x200u : 0u)) | sign;
			if (a < 0x38800000u) return (((a & 0x7fffffu) | 0x800000u) >> std::min(126u - (a >> 23u), 31u)) | sign;
			return std::min((a >> 13u) - 114688u, 0x7bffu) | sign;
		};
		[t getBytes:results[pass] bytesPerRow:16 fromRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0];
		const auto first = w[256 + 4];
		for (const uint32_t bits: {0x00000000u, 0x80000000u, 0x3eaaaaabu, 0x38800000u, 0x387fffffu, 0x33800000u, 0x42f6e979u,
		                           0x477fe000u, 0x477fefffu, 0x477ff000u, 0x47800000u, 0xc7c35000u, 0x7f7fffffu, 0xff7fffffu,
		                           0x7f800000u, 0xff800000u, 0x7fc00000u}) {
			w[256 + 4] = bits;
			id<MTLCommandBuffer>         c2 = [queue commandBuffer];
			id<MTLComputeCommandEncoder> e2 = [c2 computeCommandEncoder];
			[e2 setComputePipelineState:pso];
			[e2 setBuffer:args offset:0 atIndex:ArgsBufferIndex];
			[e2 useResource:memory usage:MTLResourceUsageRead];
			[e2 useResource:t usage:MTLResourceUsageWrite];
			[e2 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
			[e2 endEncoding];
			[c2 commit];
			[c2 waitUntilCompleted];
			uint32_t px[4] = {};
			[t getBytes:px bytesPerRow:16 fromRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0];
			const uint32_t half = px[0] >> 16u, want = exact(bits), a = bits & 0x7fffffffu;
			const bool     ok   = a > 0x7f800000u   ? (half & 0x7c00u) == 0x7c00u && (half & 0x3ffu) != 0
			                      : a >= 0x477fe000u ? half == want
			                                         : half - want <= 1u; // (nearest is at most 1 above)
			if (!ok) std::printf("  half of %08x: %04x, exact %04x\n", bits, half, want);
			CHECK(ok);
		}
		w[256 + 4] = first;
		CHECK(results[pass][0] == 0xc1003c00u); // -2.5, 1.0
		CHECK(results[pass][1] == 0x3f800000u);
		CHECK(results[pass][3] == 99);
	}
	CHECK(results[0][2] == 7 && results[1][2] == 4242);
}

static void RectTest(id<MTLDevice> device, id<MTLCommandQueue> queue) {
	auto* vs = GetShaderModule(RectVert, ShaderType::Vertex, 2, ShaderFlagRectList, true);
	auto* ps = GetShaderModule(SumFrag, ShaderType::Pixel, 3, 0, true);
	CHECK(vs->state == ShaderState::Ready && ps->state == ShaderState::Ready);
	CHECK(vs->refl.output_locations == 1u && ps->refl.input_locations == 9u && vs->refl.attributes == 0);
	CHECK(ps->refl.color_type[0] == OutputType::Float && ps->refl.color_type[1] == OutputType::None);
	const auto missing = ps->refl.input_locations & ~vs->refl.output_locations;
	auto*      cut     = GetShaderModule(SumFrag, ShaderType::Pixel, 3, 0, true, missing);
	CHECK(cut != ps && cut->state == ShaderState::Ready);
	if (vs->state != ShaderState::Ready || cut->state != ShaderState::Ready) return;
	MTLRenderPipelineDescriptor* d       = [MTLRenderPipelineDescriptor new];
	d.vertexFunction                     = vs->function;
	d.fragmentFunction                   = cut->function;
	d.colorAttachments[0].pixelFormat    = MTLPixelFormatRGBA8Unorm;
	NSError*                   error     = nil;
	id<MTLRenderPipelineState> pso       = [device newRenderPipelineStateWithDescriptor:d error:&error];
	CHECK(pso != nil);
	if (pso == nil) {
		std::printf("  %s\n", error.localizedDescription.UTF8String);
		return;
	}
	MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
	                                                                              width:16 height:16 mipmapped:NO];
	td.usage          = MTLTextureUsageRenderTarget;
	td.storageMode    = MTLStorageModeShared;
	id<MTLTexture> rt = [device newTextureWithDescriptor:td];
	MTLRenderPassDescriptor* pass         = [MTLRenderPassDescriptor new];
	pass.colorAttachments[0].texture      = rt;
	pass.colorAttachments[0].loadAction   = MTLLoadActionClear;
	pass.colorAttachments[0].storeAction  = MTLStoreActionStore;
	pass.colorAttachments[0].clearColor   = MTLClearColorMake(0, 0, 1, 0);
	id<MTLCommandBuffer>        cb = [queue commandBuffer];
	id<MTLRenderCommandEncoder> e  = [cb renderCommandEncoderWithDescriptor:pass];
	[e setRenderPipelineState:pso];
	[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
	[e endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	CHECK(cb.error == nil);
	std::vector<uint8_t> px(16 * 16 * 4);
	[rt getBytes:px.data() bytesPerRow:64 fromRegion:MTLRegionMake2D(0, 0, 16, 16) mipmapLevel:0];
	uint32_t covered = 0;
	for (uint32_t i = 0; i < 256; i++) covered += px[i * 4 + 2] == 0 ? 1 : 0;
	CHECK(covered == 64); // the rectangle is one quadrant of the target
	// The made-up corner continues the parameters: x = y = 1 at the top right.
	const auto* corner = &px[15 * 4];
	CHECK(corner[0] > 230 && corner[1] > 230);
}

// One loop budget for the invocation: nested loops, a called function's loops and later loops all
// spend it. (Every loop here ends by itself, after at most a few million iterations.)
static void LoopTest(id<MTLDevice> device, id<MTLCommandQueue> queue) {
	constexpr uint32_t budget = 262144;
	auto*              m      = GetShaderModule(LoopComp, ShaderType::Compute, 30, 0, true);
	CHECK(m->state == ShaderState::Ready);
	if (m->state != ShaderState::Ready) return;
	NSError* error = nil;
	id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:m->function error:&error];
	const auto* buffers = m->refl.Find(Kind::Buffers);
	CHECK(pso != nil && buffers != nullptr);
	if (pso == nil || buffers == nullptr) return;
	const auto run = [&](std::initializer_list<uint32_t> loops, uint32_t out[3]) {
		id<MTLBuffer> data = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
		auto*         w    = static_cast<uint32_t*>(data.contents);
		for (uint32_t i = 0; i < 8; i++) w[16 + i] = 1;
		id<MTLBuffer> args = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
		ArgWriter     writer(m->refl, args.contents, args.gpuAddress);
		writer.Buffer(buffers->slot, data.gpuAddress, 256);
		uint32_t push[32] = {};
		std::copy(loops.begin(), loops.end(), push);
		id<MTLCommandBuffer>         cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> e  = [cb computeCommandEncoder];
		[e setComputePipelineState:pso];
		[e setBuffer:args offset:0 atIndex:ArgsBufferIndex];
		[e setBytes:push length:sizeof(push) atIndex:PushBufferIndex];
		[e useResource:data usage:MTLResourceUsageRead | MTLResourceUsageWrite];
		[e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
		[e endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		CHECK(cb.error == nil);
		std::memcpy(out, w, 12);
	};
	uint32_t out[3] = {};
	// Within the budget: nothing changes.
	run({100, 50, 30, 20, 40}, out);
	CHECK(out[0] == 5000 && out[1] == 600 && out[2] == 40);
	// Nested: 2048 x 2048 iterations asked for; the budget ends both loops, and the ones after them.
	run({2048, 2048, 30, 20, 40}, out);
	CHECK(out[0] > budget - 2048 && out[0] < budget);
	CHECK(out[1] == 0 && out[2] == 0);
	// A loop calling a function with a loop.
	run({0, 0, 2048, 2048, 40}, out);
	CHECK(out[0] == 0 && out[1] > budget - 2048 && out[1] < budget && out[2] == 0);
	// do ... while.
	run({1, 1, 1, 1, 4 * budget}, out);
	CHECK(out[2] > budget - 16 && out[2] < budget);
	// The smaller budget of the graphics stages is in their text.
	const auto vertex = SpirvToMsl(LoopComp, ShaderType::Vertex, 0);
	CHECK(vertex.msl.find("psm_budget = 4096u") != std::string::npos);
}

// ShaderFlagDispatchBudget: an endless loop in a large dispatch ends within the dispatch's bound, and the run goes on.
// 4,096 groups; the work ceiling is made tiny (100 iterations a thread), so that nothing can hang.
static void DispatchBudgetTest(id<MTLDevice> device, id<MTLCommandQueue> queue) {
	const auto text = SpirvToMsl(LoopComp, ShaderType::Compute, ShaderFlagDispatchBudget);
	CHECK(text.ok && text.refl.loop_words != 0 && text.msl.find("min(262144u, psm_dispatch_record.w)") != std::string::npos);
	CHECK(text.msl.find("constant uint4& psm_dispatch_record [[buffer(5)]]") != std::string::npos);
	const auto off = SpirvToMsl(LoopComp, ShaderType::Compute, 0);
	CHECK(off.refl.loop_words == 0 && off.msl.find("psm_dispatch_record") == std::string::npos); // off: nothing changes
	const auto reset = SpirvToMsl(LoopComp, ShaderType::Compute, ShaderFlagDispatchBudget | ShaderFlagLoopReset);
	CHECK(reset.refl.loop_words == 0); // (not with the per-nest reset)
	// Reflection round trip: the words are kept after the rest, and a cache without them reads as before.
	ShaderReflection back;
	CHECK(DecodeReflection(EncodeReflection(text.refl), back) && back.loop_words == text.refl.loop_words);
	ShaderReflection plain = text.refl;
	plain.loop_words = 0;
	ShaderReflection fresh;
	fresh.loop_words = 7; // (a stale value must not survive a decode without the words)
	CHECK(DecodeReflection(EncodeReflection(plain), fresh) && fresh.loop_words == 0);
	auto* m = GetShaderModule(LoopComp, ShaderType::Compute, 33, ShaderFlagDispatchBudget, true);
	CHECK(m->state == ShaderState::Ready && m->refl.loop_words != 0);
	if (m->state != ShaderState::Ready || m->refl.loop_words == 0) return;
	NSError* error = nil;
	id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:m->function error:&error];
	const auto* buffers = m->refl.Find(Kind::Buffers);
	CHECK(pso != nil && buffers != nullptr);
	if (pso == nil || buffers == nullptr) return;
	constexpr uint64_t groups = 4096;
	const uint64_t     tpg    = m->refl.workgroup[0] * m->refl.workgroup[1] * m->refl.workgroup[2];
	const auto         run    = [&](uint32_t loops, uint32_t cap, uint32_t* out) {
        const uint32_t budget = Libs::Graphics::Psm::Compute::DispatchLoopBudget(groups, tpg, m->refl.loop_words, groups * tpg * m->refl.loop_words * cap);
        id<MTLBuffer>  data   = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
        auto*          w      = static_cast<uint32_t*>(data.contents);
        for (uint32_t i = 0; i < 8; i++) w[16 + i] = 1;
        id<MTLBuffer> args = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
        ArgWriter     writer(m->refl, args.contents, args.gpuAddress);
        writer.Buffer(buffers->slot, data.gpuAddress, 256);
        uint32_t push[32] = {};
        push[0] = push[1] = loops; // two nested loops of `loops` iterations each: endless for 0xffffffff
        const uint32_t record[4] = {0, 0, 0, budget};
        id<MTLCommandBuffer>         cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e  = [cb computeCommandEncoder];
        [e setComputePipelineState:pso];
        [e setBuffer:args offset:0 atIndex:ArgsBufferIndex];
        [e setBytes:push length:sizeof(push) atIndex:PushBufferIndex];
        [e setBytes:record length:16 atIndex:DispatchBudgetBufferIndex];
        [e useResource:data usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(m->refl.workgroup[0], m->refl.workgroup[1], m->refl.workgroup[2])];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.error == nil);
        std::memcpy(out, w, 12);
        return budget;
	};
	uint32_t out[3] = {};
	CHECK(run(0xffffffffu, 100, out) == 100);
	CHECK(out[0] > 0 && out[0] <= 100); // the bound, not 262,144 and not the four billion asked for
	run(10, 100, out);                  // below it: nothing changes
	CHECK(out[0] == 100 || out[0] <= 100);
	// The pure rule: threads x iterations x words stay within the work; real sizes keep the converter's budget.
	namespace C = Libs::Graphics::Psm::Compute;
	CHECK(C::DispatchLoopBudget(100, 64, 0, C::DefaultDispatchWork) == C::UnboundedLoops);
	CHECK(C::DispatchLoopBudget(10, 64, 5000, C::DefaultDispatchWork) > C::SharedLoopBudget);
	CHECK(C::DispatchLoopBudget(4194304, 1024, 20000, C::DefaultDispatchWork) == 1);
	const uint32_t cut = C::DispatchLoopBudget(130560, 64, 4000, C::DefaultDispatchWork); // a 4K surface of 64-lane groups
	CHECK(cut >= 64 && uint64_t {130560} * 64 * 4000 * cut <= C::DefaultDispatchWork);
}

// ShaderFlagLoopCount: a thread that used up its budget says so, and the most iterations of any thread are kept; what the
// kernel computes stays the same.
static void LoopCountTest(id<MTLDevice> device, id<MTLCommandQueue> queue) {
	auto* m = GetShaderModule(LoopComp, ShaderType::Compute, 34, ShaderFlagDispatchBudget | ShaderFlagLoopCount, true);
	CHECK(m->state == ShaderState::Ready && m->refl.loop_words != 0);
	if (m->state != ShaderState::Ready || m->refl.loop_words == 0) return;
	NSError* error = nil;
	id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:m->function error:&error];
	const auto* buffers = m->refl.Find(Kind::Buffers);
	CHECK(pso != nil && buffers != nullptr);
	if (pso == nil || buffers == nullptr) return;
	constexpr uint32_t groups = 64;
	const uint64_t     tpg    = m->refl.workgroup[0] * m->refl.workgroup[1] * m->refl.workgroup[2];
	id<MTLBuffer>      hits   = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
	const auto*        counts = static_cast<const uint32_t*>(hits.contents);
	const auto         run    = [&](std::initializer_list<uint32_t> loops, uint32_t budget) {
        id<MTLBuffer> data = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
        auto*         w    = static_cast<uint32_t*>(data.contents);
        for (uint32_t i = 0; i < 8; i++) w[16 + i] = 1;
        id<MTLBuffer> args = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
        ArgWriter     writer(m->refl, args.contents, args.gpuAddress);
        writer.Buffer(buffers->slot, data.gpuAddress, 256);
        uint32_t push[32] = {};
        std::copy(loops.begin(), loops.end(), push);
        const uint32_t record[4] = {0, 0, 0, budget};
        std::memset(hits.contents, 0, 64);
        id<MTLCommandBuffer>         cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e  = [cb computeCommandEncoder];
        [e setComputePipelineState:pso];
        [e setBuffer:args offset:0 atIndex:ArgsBufferIndex];
        [e setBytes:push length:sizeof(push) atIndex:PushBufferIndex];
        [e setBytes:record length:16 atIndex:DispatchBudgetBufferIndex];
        [e setBuffer:hits offset:16 atIndex:LoopCountBufferIndex]; // (its place: the second)
        [e useResource:data usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(m->refl.workgroup[0], m->refl.workgroup[1], m->refl.workgroup[2])];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.error == nil);
        CHECK(counts[0] == 0 && counts[1] == 0 && counts[2] == 0 && counts[3] == 0 && counts[8] == 0); // (nobody else's place)
        return w[0];
	};
	// Within its budget: nobody ran out, and the most iterations are known: 10 rounds of 10 (and what ends the loops).
	CHECK(run({10, 10, 0, 0, 1}, 100000) == 100);
	CHECK(counts[4] == 0 && counts[5] == 0 && counts[6] >= 100 && counts[6] <= 130);
	// Two nested loops without an end: every thread ran out, after all it had.
	(void)run({0xffffffffu, 0xffffffffu, 0, 0, 1}, 1000);
	CHECK(counts[4] == groups * tpg && counts[6] == 1000);
}

// A lost compiler connection: retried, at most 3 times; an error in the shader itself is final.
static void RetryTest() {
	const auto before = GetShaderCounters();
	SetShaderFaultsForTest(2, 20);
	auto* waited = GetShaderModule(SumFrag, ShaderType::Pixel, 20, 0, true);
	CHECK(waited->state == ShaderState::Ready && waited->function != nil);
	SetShaderFaultsForTest(1, 20);
	auto* queued = GetShaderModule(SumFrag, ShaderType::Pixel, 21);
	CHECK(GetShaderModule(SumFrag, ShaderType::Pixel, 21, 0, true) == queued);
	CHECK(queued->state == ShaderState::Ready);
	SetShaderFaultsForTest(100, 20);
	auto* lost = GetShaderModule(SumFrag, ShaderType::Pixel, 22, 0, true);
	CHECK(lost->state == ShaderState::Failed && lost->function == nil);
	SetShaderFaultsForTest(0, 20);
	const uint32_t junk[] = {1, 2, 3};
	CHECK(GetShaderModule(junk, ShaderType::Pixel, 23, 0, true)->state == ShaderState::Failed);
	const auto after = GetShaderCounters();
	// The deny list: refused at once, by guest hash.
	CHECK(ShaderDenied(0x4a8a48db9945ef24ull) && !ShaderDenied(0x4a8a48db9945ef25ull) && !ShaderDenied(0));
	// Safe-math list: known relaxed-math NaN shaders keep MTLMathModeSafe.
	CHECK(ShaderSafeMath(0x8a83497a293619d2ull) && !ShaderSafeMath(0x8a83497a293619d3ull) && !ShaderSafeMath(0));
	CHECK(GetShaderModule(SumFrag, ShaderType::Pixel, 24, 0, true, 0, 0x4a8a48db9945ef24ull)->state ==
	      ShaderState::Failed);
	CHECK(GetShaderModule(SumFrag, ShaderType::Pixel, 25, 0, true, 0, 0x1234)->state == ShaderState::Ready);
	CHECK(after.ready - before.ready == 2 && after.failed - before.failed == 2 && after.pending == 0);
}

static void TextTest() {
	std::string msl = "struct main0_in\n{\n    float4 a [[user(locn0)]];\n"
	                  "    interpolant<float4, interpolation::perspective> b [[user(locn2)]];\n};\n\n"
	                  "fragment float4 main0(main0_in in [[stage_in]], uint x [[buffer(1)]])\n{\n"
	                  "    return in.a + in.b.interpolate_at_center() + in.ab;\n}\n";
	CHECK(MslDropInputs(msl, 4u));
	CHECK(msl.find("user(locn2)") == std::string::npos && msl.find("user(locn0)") != std::string::npos);
	CHECK(msl.find("psm_missing<float4>().interpolate_at_center() + in.ab") != std::string::npos);
	CHECK(MslDropInputs(msl, 1u));
	CHECK(msl.find("stage_in") == std::string::npos && msl.find("float4(0) + ") != std::string::npos);
	std::string no_vertex = "kernel void main0()\n{\n}\n";
	CHECK(!MslRectList(no_vertex));
	const uint32_t junk[] = {1, 2, 3};
	CHECK(!SpirvToMsl(junk, ShaderType::Pixel, 0).ok);
	// An 8-bit view of the buffers, read in the constant address space: its size table is declared.
	const auto bytes = SpirvToMsl(ByteComp, ShaderType::Compute, ShaderFlagConstantReads);
	CHECK(bytes.ok && bytes.msl.find("buffers_u8BufferSize[") != std::string::npos);
	CHECK(GetShaderModule(ByteComp, ShaderType::Compute, 40, 0, true)->state == ShaderState::Ready);
	// SPIRV-Cross writes a retry loop for a compare-and-swap: it gets the budget too.
	const auto swap = SpirvToMsl(AtomComp, ShaderType::Compute, 0);
	CHECK(swap.ok && swap.msl.find("psm_budget--") != std::string::npos);
	// ShaderFlagSwapCap: the retry loop of the swap counts its own retries (per execution), not the thread's budget.
	const auto capped = SpirvToMsl(AtomComp, ShaderType::Compute, ShaderFlagSwapCap);
	CHECK(capped.ok && capped.msl.find("uint psm_retry = 1024u;") != std::string::npos);
	CHECK(capped.msl.find("if (psm_retry == 0u) break;") != std::string::npos);
	CHECK(capped.msl.find("psm_budget--") == std::string::npos);
	// ShaderFlagSizedBudget (NPS5_PSM_SIZED_BUDGET_WORDS=1 in main): the least, 4,096 iterations; not without the flag.
	const auto sized = SpirvToMsl(LoopComp, ShaderType::Compute, ShaderFlagSizedBudget);
	CHECK(sized.ok && sized.msl.find("psm_budget = 4096u;") != std::string::npos);
	const auto unsized = SpirvToMsl(LoopComp, ShaderType::Compute, 0);
	CHECK(unsized.ok && unsized.msl.find("psm_budget = 262144u;") != std::string::npos);
	CHECK(swap.msl.find("atomic_fetch_add(") != std::string::npos);
}

// The options that are off by default (NPS5_PSM_SHADER_OPT): the steps on text, and their keys.
static void OptionTextTest() {
	// Two loop nests and a loop inside one: two resets, each half; a helper's loop keeps the budget.
	const std::string check = "if (psm_budget == 0u) break;\n";
	std::string msl = "void helper(thread uint& psm_budget)\n{\n    for (;;)\n    {\n        " + check +
	                  "        psm_budget--;\n    }\n}\n\n"
	                  "kernel void main0(uint x [[buffer(1)]])\n{\n    uint psm_budget = 4096u;\n"
	                  "    for (;;)\n    {\n        " + check + "        psm_budget--;\n"
	                  "        do\n        {\n            " + check + "            psm_budget--;\n"
	                  "        } while (x);\n    }\n"
	                  "    for (uint i = 0u; i < x; i++)\n    {\n        " + check + "        psm_budget--;\n    }\n}\n";
	const auto plain = msl;
	CHECK(MslResetLoopBudget(msl, 4096) == 2);
	const std::string reset = "    psm_budget = 2048u;\n";
	const auto        one   = msl.find(reset + "    for (;;)\n"), two = msl.find(reset + "    for (uint i");
	CHECK(one != std::string::npos && two != std::string::npos && one > msl.find("main0("));
	CHECK(msl.size() == plain.size() + 2 * reset.size());
	std::string single = "fragment float4 main0()\n{\n    for (;;)\n    {\n        " + check + "        psm_budget--;\n    }\n}\n";
	CHECK(MslResetLoopBudget(single, 4096) == 1 && single.find("    psm_budget = 4096u;\n    for (;;)") != std::string::npos);
	std::string none = "fragment float4 main0()\n{\n    return 0;\n}\n";
	CHECK(MslResetLoopBudget(none, 4096) == 0);
	// The loops of a real text.
	const auto loops = SpirvToMsl(LoopComp, ShaderType::Compute, ShaderFlagLoopReset);
	CHECK(loops.ok && loops.msl.find("psm_budget = 131072u;") != std::string::npos);
	const auto exits = SpirvToMsl(LoopComp, ShaderType::Compute, ShaderFlagLoopExit);
	CHECK(exits.ok && (exits.msl.find("psm_more(") != std::string::npos || exits.msl.find("psm_last(") != std::string::npos));
	// The default options' text and version do not depend on the new code; any other option has its own.
	const auto before = SpirvToMsl(LoopComp, ShaderType::Compute, ShaderOptDefault << ShaderOptShift);
	CHECK(before.ok && before.msl.find("psm_budget = 131072u;") == std::string::npos);
	CHECK(ConverterVersion(ShaderOptDefault << ShaderOptShift) == SpirvConverterVersion && ConverterVersion(0) == SpirvConverterVersion);
	CHECK(ConverterVersion(ShaderFlagFixupClipSpace | ShaderFlagRectList) == SpirvConverterVersion);
	for (uint32_t bit = 3; bit < 12; bit++) CHECK(ConverterVersion(1u << (bit + ShaderOptShift)) == SpirvOptionsVersion);
}

// A mesh function of `vertices` in the form SPIRV-Cross gives it: a strip over the whole target, four parameters, and
// two of them handed over once more by primitives (one ANDed, one for each corner).
static std::string MeshText(uint32_t vertices, uint32_t primitives) {
	const auto v = std::to_string(vertices), p = std::to_string(primitives);
	std::string t = "#include <metal_stdlib>\nusing namespace metal;\n\nconstant uint3 gl_WorkGroupSize [[maybe_unused]] = uint3(32, 1, 1);\n\n"
	                "struct spvPerVertex\n{\n    float4 gl_Position [[position]];\n";
	for (int k = 0; k < 4; k++) t += "    float4 out_param_" + std::to_string(k) + " [[user(locn" + std::to_string(k) + ")]];\n";
	t += "};\n\nstruct spvPerPrimitive\n{\n    uint4 out_param_1_prim [[user(locn17)]];\n    uint4 out_param_2_prim0 [[user(locn26)]];\n"
	     "    uint4 out_param_2_prim1 [[user(locn27)]];\n    uint4 out_param_2_prim2 [[user(locn28)]];\n    bool gl_CullPrimitiveEXT [[primitive_culled]];\n};\n\n"
	     "using spvMesh_t = mesh<spvPerVertex, spvPerPrimitive, " + v + ", " + p + ", topology::triangle>;\n\n"
	     "static inline __attribute__((always_inline))\nvoid _69(thread uint& gl_LocalInvocationIndex";
	struct Array {
		const char *type, *name;
		bool        primitive;
	};
	const Array arrays[] {{"float4", "gl_Position", false},        {"float4", "out_param_0", false},      {"float4", "out_param_1", false},
	                      {"float4", "_22", false},                {"uint4", "out_param_1_prim", true},   {"float4", "out_param_2", false},
	                      {"float4", "_30", false},                {"uint4", "out_param_2_prim0", true},  {"uint4", "out_param_2_prim1", true},
	                      {"uint4", "out_param_2_prim2", true},    {"float4", "out_param_3", false},      {"uint3", "gl_PrimitiveTriangleIndicesEXT", true},
	                      {"bool", "gl_CullPrimitiveEXT", true}};
	for (const auto& a: arrays) t += std::string(", threadgroup ") + a.type + " (&" + a.name + ")[" + (a.primitive ? p : v) + "]";
	t += ", threadgroup uint (&lds_dwords)[1024], threadgroup uint2& spvMeshSizes)\n{\n"
	     "    if (gl_LocalInvocationIndex == 0)\n    {\n        spvMeshSizes = uint2(" + v + "u, " + p + "u);\n    }\n"
	     "    lds_dwords[gl_LocalInvocationIndex * 32u] = gl_LocalInvocationIndex;\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
	     "    uint _5 = lds_dwords[((gl_LocalInvocationIndex + 1u) & 31u) * 32u];\n"
	     "    for (uint _6 = gl_LocalInvocationIndex; _6 < " + v + "u; _6 += 32u)\n    {\n"
	     "        _22[_6] = float4(float(_6 >> 2u), 3.0, float(_6 >> 1u), 5.0);\n        _30[_6] = float4(float(_6), float(_6) * 0.5, 7.0, float(_5) * 0.0);\n    }\n"
	     "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
	     "    for (uint _7 = gl_LocalInvocationIndex; _7 < " + v + "u; _7 += 32u)\n    {\n"
	     "        gl_Position[_7] = float4(float(_7 >> 1u) / " + std::to_string(vertices / 2 - 1) + ".0 * 2.0 - 1.0, (_7 & 1u) != 0u ? 1.0 : -1.0, 0.5, 1.0);\n"
	     "        out_param_0[_7] = float4(float(_7), 1.0, 2.0, 3.0);\n        out_param_1[_7] = _22[_7];\n        out_param_2[_7] = _30[_7];\n"
	     "        out_param_3[_7] = float4(float(_7) * 0.25, (_7 & 1u) != 0u ? 1.0 : 0.0, 0.0, 1.0);\n    }\n"
	     "    for (uint _8 = gl_LocalInvocationIndex; _8 < " + p + "u; _8 += 32u)\n    {\n"
	     "        uint _9 = _8 & 511u;\n        uint _10 = (_8 + 1u) & 511u;\n        uint _11 = (_8 + 2u) & 511u;\n"
	     "        gl_PrimitiveTriangleIndicesEXT[_8] = uint3(_9, _10, _11);\n        gl_CullPrimitiveEXT[_8] = (_8 % 7u) == 5u;\n"
	     "        out_param_1_prim[_8] = (as_type<uint4>(_22[_9]) & as_type<uint4>(_22[_10])) & as_type<uint4>(_22[_11]);\n"
	     "        out_param_2_prim0[_8] = as_type<uint4>(_30[_9]);\n        out_param_2_prim1[_8] = as_type<uint4>(_30[_10]);\n"
	     "        out_param_2_prim2[_8] = as_type<uint4>(_30[_11]);\n    }\n}\n\n"
	     "[[mesh]] void main0(uint gl_LocalInvocationIndex [[thread_index_in_threadgroup]], spvMesh_t spvMesh)\n{\n    threadgroup uint2 spvMeshSizes;\n";
	for (const auto& a: arrays) t += std::string("    threadgroup ") + a.type + " " + a.name + "[" + (a.primitive ? p : v) + "];\n";
	t += "    threadgroup uint lds_dwords[1024];\n    if (gl_LocalInvocationIndex == 0) spvMeshSizes.y = 0u;\n    _69(gl_LocalInvocationIndex";
	for (const auto& a: arrays) t += std::string(", ") + a.name;
	t += ", lds_dwords, spvMeshSizes);\n    threadgroup_barrier(mem_flags::mem_threadgroup);\n    if (spvMeshSizes.y == 0)\n    {\n        return;\n    }\n"
	     "    spvMesh.set_primitive_count(min(spvMeshSizes.y, " + p + "u));\n"
	     "    const uint spvThreadCount [[maybe_unused]] = (gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z);\n"
	     "    for (uint spvVI = gl_LocalInvocationIndex; spvVI < min(spvMeshSizes.x, " + v + "u); spvVI += spvThreadCount)\n    {\n        spvPerVertex spvV = {};\n"
	     "        spvV.gl_Position = gl_Position[spvVI];\n";
	for (int k = 0; k < 4; k++) t += "        spvV.out_param_" + std::to_string(k) + " = out_param_" + std::to_string(k) + "[spvVI];\n";
	t += "        spvMesh.set_vertex(spvVI, spvV);\n    }\n    for (uint spvPI = gl_LocalInvocationIndex; spvPI < min(spvMeshSizes.y, " + p + "u); spvPI += spvThreadCount)\n    {\n";
	for (int k = 0; k < 3; k++) {
		t += "        spvMesh.set_index(spvPI * 3u + " + std::to_string(k) + "u, gl_PrimitiveTriangleIndicesEXT[spvPI]." + "xyz"[k] + ");\n";
	}
	t += "        spvPerPrimitive spvP = {};\n";
	for (const char* name: {"out_param_1_prim", "out_param_2_prim0", "out_param_2_prim1", "out_param_2_prim2", "gl_CullPrimitiveEXT"}) {
		t += std::string("        spvP.") + name + " = " + name + "[spvPI];\n";
	}
	return t + "        spvMesh.set_primitive(spvPI, spvP);\n    }\n}\n\n";
}

// A mesh function over Metal's 32 KiB, with less to hand over: the pixel function gets the same.
static void FitMeshTest(id<MTLDevice> device, id<MTLCommandQueue> queue) {
	// All four of the primitives' values | the first one only.
	const std::string head = "#include <metal_stdlib>\nusing namespace metal;\n\nstruct main0_in\n{\n    float4 in_param_0 [[user(locn0), flat]];\n"
	                         "    float4 in_param_3 [[user(locn3)]];\n    uint4 in_param_1_prim0 [[user(locn17)]];\n";
	const std::string all  = head + "    uint4 in_param_2_prim0 [[user(locn26)]];\n    uint4 in_param_2_prim1 [[user(locn27)]];\n    uint4 in_param_2_prim2 [[user(locn28)]];\n};\n\n"
	                                "fragment float4 main0(main0_in in [[stage_in]])\n{\n    return float4(in.in_param_0.xy, in.in_param_3.xy) + as_type<float4>(in.in_param_1_prim0)"
	                                " + as_type<float4>(in.in_param_2_prim0) * 2.0 + as_type<float4>(in.in_param_2_prim1) * 4.0 + as_type<float4>(in.in_param_2_prim2).yxzw * 8.0;\n}\n";
	const std::string one  = head + "};\n\nfragment float4 main0(main0_in in [[stage_in]])\n{\n    return float4(in.in_param_0.xy, in.in_param_3.xy) + as_type<float4>(in.in_param_1_prim0);\n}\n";
	constexpr uint32_t One = 1u << 0u | 1u << 3u | 1u << 17u, All = One | 7u << 26u;
	const auto build = [&](const std::string& mesh, const std::string& pixel) -> id<MTLRenderPipelineState> {
		NSError*       error = nil;
		id<MTLLibrary> m = [device newLibraryWithSource:@(mesh.c_str()) options:nil error:&error], f = [device newLibraryWithSource:@(pixel.c_str()) options:nil error:&error];
		CHECK(m != nil && f != nil);
		if (m == nil || f == nil) {
			std::printf("%s\n", error.localizedDescription.UTF8String);
			return nil;
		}
		auto* d            = [MTLMeshRenderPipelineDescriptor new];
		d.meshFunction     = [m newFunctionWithName:@"main0"];
		d.fragmentFunction = [f newFunctionWithName:@"main0"];
		d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
		return [device newRenderPipelineStateWithMeshDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
	};
	const auto draw = [&](id<MTLRenderPipelineState> pso) {
		constexpr uint32_t    Size = 128;
		std::vector<uint32_t> out(Size * Size * 4);
		if (pso == nil) return out;
		auto* td       = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:Size height:Size mipmapped:NO];
		td.usage       = MTLTextureUsageRenderTarget;
		td.storageMode = MTLStorageModeShared;
		id<MTLTexture> target = [device newTextureWithDescriptor:td];
		auto*          rp     = [MTLRenderPassDescriptor new];
		rp.colorAttachments[0].texture     = target;
		rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
		rp.colorAttachments[0].storeAction = MTLStoreActionStore;
		id<MTLCommandBuffer>        cb = [queue commandBuffer];
		id<MTLRenderCommandEncoder> e  = [cb renderCommandEncoderWithDescriptor:rp];
		[e setRenderPipelineState:pso];
		[e drawMeshThreadgroups:MTLSizeMake(1, 1, 1) threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1) threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
		[e endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		CHECK(cb.error == nil);
		[target getBytes:out.data() bytesPerRow:Size * 16 fromRegion:MTLRegionMake2D(0, 0, Size, Size) mipmapLevel:0];
		return out;
	};
	const auto drawn = [](const std::vector<uint32_t>& picture) {
		return static_cast<size_t>(std::count_if(picture.begin(), picture.end(), [](uint32_t w) { return w != 0; }));
	};
	for (const auto& [pixel, inputs]: {std::pair {all, All}, {one, One}}) {
		// One that fits anyway: the same picture.
		const auto  small = MeshText(64, 62);
		std::string fit   = small;
		CHECK(MslFitMesh(fit, inputs));
		CHECK(fit.find("out_param_1 [[user(locn1)]]") == std::string::npos && fit.find("out_param_3 [[user(locn3)]]") != std::string::npos);
		CHECK((fit.find("out_param_2_prim1 [[user(locn27)]]") != std::string::npos) == (inputs == All));
		CHECK(fit.find("spvP.out_param_1_prim = (as_type<uint4>(_22[spvI.x]) & as_type<uint4>(_22[spvI.y])) & as_type<uint4>(_22[spvI.z]);") != std::string::npos);
		const auto before = draw(build(small, pixel)), after = draw(build(fit, pixel));
		CHECK(drawn(before) > 20000 && before == after);
		std::string again = fit;
		CHECK(!MslFitMesh(again, inputs) && again == fit);
		// One that Metal refuses.
		std::string large = MeshText(256, 254);
		CHECK(build(large, pixel) == nil);
		CHECK(MslFitMesh(large, inputs));
		id<MTLRenderPipelineState> pso = build(large, pixel);
		CHECK(pso != nil);
		CHECK(drawn(draw(pso)) > 20000);
	}
	// Left alone: a value that is not its vertices' alone, an array something else reads, another form.
	std::string own = MeshText(64, 62);
	own.replace(own.find("as_type<uint4>(_30[_10])"), 24, "as_type<uint4>(_30[_10]) + _8");
	CHECK(MslFitMesh(own, All) && own.find("out_param_2_prim1[_8] = ") != std::string::npos && own.find("out_param_2_prim0[_8] = ") == std::string::npos);
	std::string read = MeshText(64, 62);
	read.replace(read.find("_30[_7];\n"), 9, "_30[_7] + out_param_1[_7];\n");
	CHECK(MslFitMesh(read, All) && read.find("out_param_1 [[user(locn1)]]") != std::string::npos);
	CHECK(build(own, all) != nil && build(read, all) != nil);
	std::string other = "fragment float4 main0() { return 0; }\n";
	CHECK(!MslFitMesh(other, 0));
	// Without a pixel function's inputs one of the primitives' values stays (a structure needs a member).
	std::string depth = MeshText(64, 62);
	CHECK(MslFitMesh(depth, 0) && depth.find("out_param_0 [[user") == std::string::npos && depth.find("gl_CullPrimitiveEXT [[primitive_culled]]") != std::string::npos);
	CHECK(build(depth, "#include <metal_stdlib>\nusing namespace metal;\nfragment float4 main0(float4 p [[position]]) { return p; }\n") != nil);
}

// NPS5_PSM_SEEN: a pixel gets its triangle's number, and a vertex function for one instance.
static void SeenTest(id<MTLDevice> device, id<MTLCommandQueue> queue) {
	const std::string head   = "#include <metal_stdlib>\nusing namespace metal;\n\n";
	const std::string vertex = head + "struct main0_out\n{\n    float4 out_param_0 [[user(locn0)]];\n    float4 gl_Position [[position, invariant]];\n};\n\n"
	    "vertex main0_out main0(constant float4& push [[buffer(1)]], uint gl_VertexIndex [[vertex_id]], uint gl_InstanceIndex [[instance_id]], uint gl_BaseInstance [[base_instance]])\n{\n"
	    "    main0_out out = {};\n    float2 p = float2(float(gl_VertexIndex % 5u), float(gl_VertexIndex / 5u) + 4.0 * float(gl_InstanceIndex - gl_BaseInstance));\n"
	    "    out.gl_Position = float4(p / 8.0 - 1.0, 0.5, 1.0);\n    out.out_param_0 = push;\n    return out;\n}\n\n";
	const std::string in     = "struct main0_in\n{\n    float4 in_param_0 [[user(locn0)]];\n};\n\n";
	const std::string pixels[] = {
	    head + in + "fragment void main0(main0_in in [[stage_in]], float4 gl_FragCoord [[position]])\n{\n    if (in.in_param_0.x > 1.0)\n    {\n        discard_fragment();\n        return;\n    }\n"
	                "    if (gl_FragCoord.x < 1.0)\n    {\n        discard_fragment();\n    }\n}\n\n",
	    head + "fragment void main0(float4 gl_FragCoord [[position]])\n{\n    if (gl_FragCoord.x < 1.0)\n    {\n        discard_fragment();\n    }\n}\n\n",
	    head + "[[ early_fragment_tests ]] fragment void main0()\n{\n}\n\n",
	    head + "struct main0_out\n{\n    float4 c [[color(0)]];\n};\n\n" + in +
	        "fragment main0_out main0(main0_in in [[stage_in]], float4 gl_FragCoord [[position]])\n{\n    main0_out out = {};\n    out.c = in.in_param_0;\n"
	        "    if (gl_FragCoord.x < 1.0)\n    {\n        discard_fragment();\n        return out;\n    }\n    return out;\n}\n\n"};
	for (size_t n = 0; n < std::size(pixels); n++) {
		std::string vs = vertex, fs = pixels[n];
		CHECK(MslWriteIds(vs, fs));
		NSError*           error   = nil;
		MTLCompileOptions* options = [MTLCompileOptions new];
		options.preserveInvariance = YES;
		id<MTLLibrary> v = [device newLibraryWithSource:@(vs.c_str()) options:options error:&error];
		id<MTLLibrary> f = [device newLibraryWithSource:@(fs.c_str()) options:options error:&error];
		auto*          d = [MTLRenderPipelineDescriptor new];
		d.vertexFunction   = [v newFunctionWithName:@"main0"];
		d.fragmentFunction = [f newFunctionWithName:@"main0"];
		d.colorAttachments[7].pixelFormat = MTLPixelFormatR32Uint;
		id<MTLRenderPipelineState> pso = v != nil && f != nil ? [device newRenderPipelineStateWithDescriptor:d error:&error] : nil;
		CHECK(pso != nil);
		if (pso == nil) {
			std::printf("%zu: %s\n", n, error.localizedDescription.UTF8String);
			continue;
		}
		constexpr uint32_t Size = 16;
		auto* td       = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint width:Size height:Size mipmapped:NO];
		td.usage       = MTLTextureUsageRenderTarget;
		td.storageMode = MTLStorageModeShared;
		id<MTLTexture> target = [device newTextureWithDescriptor:td];
		auto* rp = [MTLRenderPassDescriptor new];
		rp.colorAttachments[7].texture     = target;
		rp.colorAttachments[7].loadAction  = MTLLoadActionClear;
		rp.colorAttachments[7].clearColor  = MTLClearColorMake(4294967295.0, 0, 0, 0);
		rp.colorAttachments[7].storeAction = MTLStoreActionStore;
		std::vector<uint16_t> indices; // four by four cells, two triangles each
		for (uint32_t y = 0; y < 4; y++) {
			for (uint32_t x = 0; x < 4; x++) {
				const uint32_t a = y * 5 + x;
				for (const uint32_t i: {a, a + 1, a + 5, a + 5, a + 1, a + 6}) indices.push_back(static_cast<uint16_t>(i));
			}
		}
		const uint32_t first[] = {1000, 64, 500, 0};
		const float    push[4] = {0, 0, 0, 0};
		id<MTLCommandBuffer>        cb = [queue commandBuffer];
		id<MTLRenderCommandEncoder> e  = [cb renderCommandEncoderWithDescriptor:rp];
		[e setRenderPipelineState:pso];
		[e setVertexBytes:push length:16 atIndex:1];
		[e setVertexBytes:first length:16 atIndex:5];
		id<MTLBuffer> ib = [device newBufferWithBytes:indices.data() length:indices.size() * 2 options:MTLResourceStorageModeShared];
		[e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:indices.size() indexType:MTLIndexTypeUInt16 indexBuffer:ib indexBufferOffset:0 instanceCount:4 baseVertex:0 baseInstance:7];
		[e endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		CHECK(cb.error == nil);
		std::vector<uint32_t> got(Size * Size);
		[target getBytes:got.data() bytesPerRow:Size * 4 fromRegion:MTLRegionMake2D(0, 0, Size, Size) mipmapLevel:0];
		uint32_t wrong = 0;
		for (uint32_t y = 0; y < Size; y++) { // a cell is a pixel; row 0 is at the top: the last instance's
			for (uint32_t x = 0; x < Size; x++) {
				const uint32_t up = Size - 1 - y, id = got[y * Size + x], cell = first[up / 4] + (up % 4 * 4 + x) * 2;
				const bool     none = x >= 4 || (x == 0 && n != 2);
				wrong += none ? id != UINT32_MAX : id != cell && id != cell + 1;
			}
		}
		CHECK(wrong == 0);
	}
	std::string one = vertex;
	CHECK(MslOneInstance(one) && one.find("[[instance_id]]") == std::string::npos);
	NSError* error = nil;
	CHECK([device newLibraryWithSource:@(one.c_str()) options:nil error:&error] != nil);
	std::string alike = vertex;
	alike.replace(alike.find(", uint gl_InstanceIndex [[instance_id]]"), 39, "");
	const auto before = alike;
	CHECK(MslOneInstance(alike) && alike == before);
	// Left alone: what it discards keeps its depth, another use of the slot, of the number or of the buffer, another form.
	const auto refused = [](std::string a, std::string b) {
		const auto a0 = a, b0 = b;
		return !MslWriteIds(a, b) && a == a0 && b == b0;
	};
	std::string early = pixels[0], slot = pixels[3], number = pixels[1], buffer = vertex;
	early.insert(early.find("fragment void"), "[[ early_fragment_tests ]] ");
	slot.replace(slot.find("color(0)"), 8, "color(7)");
	number.insert(number.find("float4 gl_FragCoord"), "uint gl_PrimitiveID [[primitive_id]], ");
	buffer.replace(buffer.find("buffer(1)"), 9, "buffer(5)");
	CHECK(refused(vertex, early) && refused(vertex, slot) && refused(vertex, number) && refused(buffer, pixels[0]) && refused(pixels[0], vertex) && refused("", ""));
	CHECK(!MslOneInstance(buffer));

	// NPS5_PSM_SPLIT_IN_PASS: two outputs change places.
	std::string two = head + "struct main0_out\n{\n    float4 out_mrt_0 [[color(0)]];\n    float4 out_mrt_1 [[color(1)]];\n    float4 out_mrt_2 [[color(2)]];\n};\n\n"
	                         "fragment main0_out main0()\n{\n    main0_out out = {};\n    out.out_mrt_1 = float4(1.0);\n    return out;\n}\n";
	const auto text = two;
	CHECK(MslSwapOutputs(two, 0, 1) && two.find("out_mrt_0 [[color(1)]]") != std::string::npos && two.find("out_mrt_1 [[color(0)]]") != std::string::npos && two.find("out_mrt_2 [[color(2)]]") != std::string::npos);
	CHECK([device newLibraryWithSource:@(two.c_str()) options:nil error:&error] != nil);
	CHECK(MslSwapOutputs(two, 0, 1) && two == text);
	CHECK(!MslSwapOutputs(two, 0, 3) && !MslSwapOutputs(two, 1, 1) && two == text);
	CHECK(MslSwapOutputs(two, 4, 2) && two.find("out_mrt_2 [[color(4)]]") != std::string::npos);
	std::string dual = text;
	dual.replace(dual.find("[[color(1)]]"), 12, "[[color(0), index(1)]]");
	CHECK(!MslSwapOutputs(dual, 0, 2));
}

// A pipeline's two texts cut down to what the pixel function reads: the same picture, fewer parameters.
static void LinkTest(id<MTLDevice> device, id<MTLCommandQueue> queue) {
	const std::string head = "#include <metal_stdlib>\nusing namespace metal;\n\n";
	const auto vertex_text = [&](const std::string& end) {
		std::string t = head + "struct main0_out\n{\n";
		for (int k = 0; k < 6; k++) t += "    float4 out_param_" + std::to_string(k) + " [[user(locn" + std::to_string(k == 5 ? 31 : k) + ")]];\n";
		t += "    float4 gl_Position [[position, invariant]];\n    float gl_ClipDistance [[clip_distance]] [1];\n};\n\n"
		     "vertex main0_out main0(uint gl_VertexIndex [[vertex_id]])\n{\n    main0_out out = {};\n"
		     "    float2 p = float2(gl_VertexIndex == 1u ? 3.0 : -1.0, gl_VertexIndex == 2u ? 3.0 : -1.0);\n"
		     "    out.gl_Position = float4(p * (1.0 + float(gl_VertexIndex)), 0.5, 1.0 + float(gl_VertexIndex));\n    out.gl_ClipDistance[0] = p.x - p.y + 2.5;\n";
		for (int k = 0; k < 6; k++) {
			t += "    out.out_param_" + std::to_string(k) + " = float4(p, p.yx * 0.3) * 0." + std::to_string(k + 3) + " + float4(0.1, 0.2, 0.3, 0.4);\n";
		}
		return t + end + "    return out;\n}\n\n";
	};
	const std::string vertex = vertex_text("");
	const std::string inputs = "struct main0_in\n{\n    float4 in_param_0 [[user(locn0), centroid_perspective]];\n    float4 in_param_1 [[user(locn1)]];\n"
	                           "    float4 in_param_2 [[user(locn2), flat]];\n    float4 in_param_3 [[user(locn3), center_no_perspective]];\n"
	                           "    float4 in_field_3_31 [[user(locn31)]];\n    float3 gl_BaryCoordEXT [[barycentric_coord, center_perspective]];\n};\n\n";
	const std::string pixel  = head + "struct main0_out\n{\n    float4 c [[color(0)]];\n    float4 d [[color(1)]];\n};\n\n" + inputs +
	                          "[[ early_fragment_tests ]] fragment main0_out main0(main0_in in [[stage_in]], float4 gl_FragCoord [[position]])\n{\n    main0_out out = {};\n"
	                          "    float4 whole = in.in_param_1;\n    uint _1 = as_type<uint>(in.in_param_0.y);\n"
	                          "    out.c = float4(in.in_param_0.xz, as_type<float>(_1), in.in_param_2.w) + whole * 0.5;\n"
	                          "    if (gl_FragCoord.x < 3.0)\n    {\n        discard_fragment();\n        return out;\n    }\n"
	                          "    out.d = float4(in.in_field_3_31.y, in.in_param_3.yx, in.in_field_3_31.w + in.gl_BaryCoordEXT.x);\n    return out;\n}\n";
	std::string vs = vertex, fs = pixel;
	LinkStats   stats;
	CHECK(MslLink(vs, fs, &stats));
	CHECK(stats.slots_before == 5 && stats.components_before == 20 && stats.components_after == 3 + 4 + 1 + 2 + 2);
	CHECK(stats.slots_after == 5); // (four ways of interpolating; the six components of one of them need two)
	CHECK(vs.find("user(locn") == std::string::npos && fs.find("user(locn") == std::string::npos);
	CHECK(fs.find("float psm_l") != std::string::npos && fs.find(", flat]]") != std::string::npos);

	std::vector<uint32_t> pictures[2];
	for (int side = 0; side < 2; side++) {
		NSError*           error   = nil;
		MTLCompileOptions* options = [MTLCompileOptions new];
		options.preserveInvariance = YES;
		id<MTLLibrary> v = [device newLibraryWithSource:@((side == 0 ? vertex : vs).c_str()) options:options error:&error];
		id<MTLLibrary> f = [device newLibraryWithSource:@((side == 0 ? pixel : fs).c_str()) options:options error:&error];
		CHECK(v != nil && f != nil);
		if (v == nil || f == nil) {
			std::printf("%s\n", error.localizedDescription.UTF8String);
			return;
		}
		auto* d            = [MTLRenderPipelineDescriptor new];
		d.vertexFunction   = [v newFunctionWithName:@"main0"];
		d.fragmentFunction = [f newFunctionWithName:@"main0"];
		d.colorAttachments[0].pixelFormat = d.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA32Float;
		id<MTLRenderPipelineState> pso = [device newRenderPipelineStateWithDescriptor:d error:&error];
		CHECK(pso != nil);
		if (pso == nil) {
			std::printf("%s\n", error.localizedDescription.UTF8String);
			return;
		}
		constexpr uint32_t Size = 64;
		auto* td       = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:Size height:Size mipmapped:NO];
		td.usage       = MTLTextureUsageRenderTarget;
		td.storageMode = MTLStorageModeShared;
		id<MTLTexture> targets[2] = {[device newTextureWithDescriptor:td], [device newTextureWithDescriptor:td]};
		auto* rp = [MTLRenderPassDescriptor new];
		for (int k = 0; k < 2; k++) {
			rp.colorAttachments[k].texture     = targets[k];
			rp.colorAttachments[k].loadAction  = MTLLoadActionClear;
			rp.colorAttachments[k].storeAction = MTLStoreActionStore;
		}
		id<MTLCommandBuffer>        cb = [queue commandBuffer];
		id<MTLRenderCommandEncoder> e  = [cb renderCommandEncoderWithDescriptor:rp];
		[e setRenderPipelineState:pso];
		[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[e endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		CHECK(cb.error == nil);
		for (int k = 0; k < 2; k++) {
			std::vector<uint32_t> bytes(Size * Size * 4);
			[targets[k] getBytes:bytes.data() bytesPerRow:Size * 16 fromRegion:MTLRegionMake2D(0, 0, Size, Size) mipmapLevel:0];
			pictures[side].insert(pictures[side].end(), bytes.begin(), bytes.end());
		}
	}
	uint32_t drawn = 0;
	for (const auto word: pictures[0]) drawn += word != 0;
	CHECK(drawn > 8192 && pictures[0] == pictures[1]);

	// Left alone: nothing to gain, an input nobody writes, a second way out, another vertex form.
	const auto refused = [](std::string a, std::string b) {
		const auto a0 = a, b0 = b;
		return !MslLink(a, b) && a == a0 && b == b0;
	};
	const std::string full = head + "struct main0_in\n{\n    float4 in_param_0 [[user(locn0)]];\n};\n\nfragment float4 main0(main0_in in [[stage_in]])\n{\n    return in.in_param_0;\n}\n";
	CHECK(refused(vertex, full));
	std::string other = pixel;
	other.replace(other.find("user(locn31)"), 12, "user(locn17)");
	CHECK(refused(vertex, other));
	CHECK(refused(vertex_text("    if (p.x > 7.0)\n    {\n        return out;\n    }\n"), pixel));
	std::string rects = vertex;
	CHECK(MslRectList(rects) && refused(rects, pixel));
	CHECK(refused(pixel, vertex) && refused("", ""));
	// An input that chooses its own place keeps its parameter whole.
	std::string chooses = pixel;
	chooses.replace(chooses.find("    float4 in_param_1 "), 22, "    interpolant<float4, interpolation::perspective> in_param_1 ");
	chooses.replace(chooses.find("in.in_param_1;"), 14, "in.in_param_1.interpolate_at_center();");
	vs = vertex;
	CHECK(MslLink(vs, chooses) && chooses.find("in_param_1 [[user(locn1)]]") != std::string::npos && vs.find("out_param_1 [[user(locn1)]]") != std::string::npos);
	for (const auto& t: {vs, chooses}) {
		NSError* error = nil;
		CHECK([device newLibraryWithSource:@(t.c_str()) options:nil error:&error] != nil);
		if (error != nil) std::printf("%s\n", error.localizedDescription.UTF8String);
	}
}

// Bounds-checked reads without a branch, and several in one load: the same dwords, inside the buffer, across
// its end and outside.
static void ReadTest(id<MTLDevice> device, id<MTLCommandQueue> queue) {
	const auto checked = [](int name, const std::string& index, const std::string& array, const std::string& dwords) {
		const auto v = "_" + std::to_string(name);
		return "    uint " + v + ";\n    if (" + index + " < " + dwords + ")\n    {\n        " + v + " = " + array + "[" + index + "];\n    }\n    else\n    {\n        " + v + " = 0u;\n    }\n";
	};
	std::string text = "#include <metal_stdlib>\nusing namespace metal;\nstruct B\n{\n    uint _m0[1];\n};\n"
	                   "struct Set\n{\n    constant B* buffers [[id(0)]][1];\n    constant uint* sizes [[id(1)]];\n};\n"
	                   "kernel void main0(constant Set& spvDescriptorSet0 [[buffer(0)]], device const uint* in [[buffer(1)]], device uint* out [[buffer(2)]], uint id [[thread_position_in_grid]])\n{\n"
	                   "    uint _1 = in[id * 2u];\n    uint _2 = in[id * 2u + 1u];\n    uint _3 = 8u;\n    uint _9 = (spvDescriptorSet0.sizes[0] - 0) / 4;\n";
	const std::string array = "spvDescriptorSet0.buffers[0u]->_m0";
	for (int k = 0; k < 4; k++) { // a row of four, indexed as the buffer loads with an offset of their own
		const auto a = "_" + std::to_string(10 + k), b = "_" + std::to_string(20 + k);
		text += "    uint " + a + " = ((_1 * 16u) + " + (k == 0 ? std::string("_3") : "(_3 + " + std::to_string(4 * k) + "u)") + ") + _2;\n";
		text += "    uint " + b + " = ((" + a + " >= _2) ? " + a + " : 4294967295u) >> 2u;\n" + checked(30 + k, b, array, "_9");
	}
	for (int k = 0; k < 3; k++) { // three, the other way round; then one that does not follow
		const auto b = "_" + std::to_string(40 + k);
		text += "    uint " + b + " = ((_1 + " + std::to_string(4 * k + 4) + "u) >> 2u) + (_2 >> 2u);\n" + checked(50 + k, b, array, "_9");
	}
	text += "    uint _60 = ((_1 + 64u) >> 2u) + (_2 >> 2u);\n" + checked(61, "_60", array, "(spvDescriptorSet0.sizes[0] - 0) / 4");
	for (int k = 0; k < 8; k++) text += "    out[id * 8u + " + std::to_string(k) + "u] = _" + std::to_string(k < 4 ? 30 + k : k < 7 ? 46 + k : 61) + ";\n";
	text += "}\n";
	std::string select = text, vector = text;
	CHECK(MslSelectReads(select) == 8 && select.find("if (_") == std::string::npos);
	CHECK(MslVectorReads(vector) == 2 && vector.find("psm_read4(") != std::string::npos && vector.find("psm_read3(") != std::string::npos);
	std::string both = vector;
	CHECK(MslSelectReads(both) == 1 && both.find("if (_") == std::string::npos);
	constexpr uint32_t    Dwords = 37, Cases = 4096;
	std::vector<uint32_t> in;
	for (uint32_t i = 0; i < Cases; i++) {
		in.push_back(i < 1024 ? i : i < 2048 ? 0x0fffff00u + i : 0x40000000u + i * 65537u);
		in.push_back(i % 3 == 0 ? 0u : i % 7);
	}
	std::vector<uint32_t> results[4];
	for (int side = 0; side < 4; side++) {
		NSError*       error   = nil;
		id<MTLLibrary> library = [device newLibraryWithSource:@((side == 0 ? text : side == 1 ? select : side == 2 ? vector : both).c_str()) options:nil error:&error];
		CHECK(library != nil);
		if (library == nil) return;
		id<MTLComputePipelineState> pso  = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"main0"] error:&error];
		id<MTLBuffer>               data = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
		for (uint32_t i = 0; i < 1024; i++) static_cast<uint32_t*>(data.contents)[i] = i < Dwords ? 1000 + i : 0xdeadbeefu;
		id<MTLBuffer> size = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
		*static_cast<uint32_t*>(size.contents) = Dwords * 4;
		id<MTLBuffer> args = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
		static_cast<uint64_t*>(args.contents)[0] = data.gpuAddress;
		static_cast<uint64_t*>(args.contents)[1] = size.gpuAddress;
		id<MTLBuffer>                list = [device newBufferWithBytes:in.data() length:in.size() * 4 options:MTLResourceStorageModeShared];
		id<MTLBuffer>                out  = [device newBufferWithLength:Cases * 32 options:MTLResourceStorageModeShared];
		id<MTLCommandBuffer>         cb   = [queue commandBuffer];
		id<MTLComputeCommandEncoder> e    = [cb computeCommandEncoder];
		[e setComputePipelineState:pso];
		[e setBuffer:args offset:0 atIndex:0];
		[e setBuffer:list offset:0 atIndex:1];
		[e setBuffer:out offset:0 atIndex:2];
		[e useResource:data usage:MTLResourceUsageRead];
		[e useResource:size usage:MTLResourceUsageRead];
		[e dispatchThreads:MTLSizeMake(Cases, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		[e endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		CHECK(cb.error == nil);
		results[side].assign(static_cast<uint32_t*>(out.contents), static_cast<uint32_t*>(out.contents) + Cases * 8);
	}
	CHECK(results[0] == results[1] && results[0] == results[2] && results[0] == results[3]);
	CHECK(std::ranges::count(results[0], 0xdeadbeefu) == 0 && std::ranges::count_if(results[0], [](uint32_t v) { return v >= 1000; }) > 100);
	// A row that begins inside and ends outside.
	bool partly = false;
	for (uint32_t i = 0; i < Cases; i++) partly |= results[0][i * 8] != 0 && results[0][i * 8 + 3] == 0;
	CHECK(partly);
}

// Grouped look-ups of the guest page table: the same pointers, and the same pages noted as missing, as
// the reads one by one; at every place a run of reads can have around a page's end.
static void PageGroupTest(id<MTLDevice> device, id<MTLCommandQueue> queue) {
	const std::string head =
	    "#include <metal_stdlib>\nusing namespace metal;\n"
	    "struct T\n{\n    ulong _m0[1];\n};\nstruct F\n{\n    uint _m0[1];\n};\n"
	    "struct Set\n{\n    device T* bda_pagetable [[id(0)]];\n    device F* fault_buffer [[id(1)]];\n};\n"
	    "static inline ulong get_bda_pointer(ulong a, device T& t, device F& f)\n{\n"
	    "    const ulong p = t._m0[a >> 14ul];\n"
	    "    if (p == 0ul) atomic_fetch_or_explicit((device atomic_uint*)&f._m0[a >> 19ul], 1u << (uint(a >> 14ul) & 31u), memory_order_relaxed);\n"
	    "    return p == 0ul ? t._m0[0] + (a & 16383ul) : p + (a & 16383ul);\n}\n"
	    "kernel void main0(constant Set& spvDescriptorSet0 [[buffer(0)]], device const ulong* bases [[buffer(1)]], device ulong* out [[buffer(2)]], uint id [[thread_position_in_grid]])\n{\n"
	    "    ulong _7 = bases[id];\n    uint2 _8 = as_type<uint2>(_7);\n    uint hit = 0u;\n";
	// The conservative matcher (v2rc4fix, 58_cx_pagegroups_fix) groups only a plain "IDENT + Nul" address whose result feeds nothing but
	// direct scalar loads, with nothing but those loads between the look-ups: so a read is the look-up and its load, the values are stored behind the run.
	const auto reads = [](const std::string& indent, int first, const std::vector<std::string>& offsets, const std::string& stop = "", int stop_after = -1) {
		std::string t, stores;
		for (size_t i = 0; i < offsets.size(); i++) {
			const auto v = "_" + std::to_string(first + int(i));
			t += indent + "ulong " + v + " = get_bda_pointer(_7 + " + offsets[i] + "ul, (*spvDescriptorSet0.bda_pagetable), (*spvDescriptorSet0.fault_buffer));\n";
			t += indent + "uint w" + v + " = *reinterpret_cast<device uint*>(" + v + ");\n";
			if (int(i) == stop_after) t += stop;
			stores += indent + "out[id * 8u + " + std::to_string(first + int(i) - 100) + "u] = ulong(w" + v + ");\n";
		}
		return t + stores;
	};
	// (offsets out of order, one far one; a group of two stays alone.)
	const std::string text = head + reads("    ", 100, {"0", "64", "8", "4096"}) + "    _7 = _7 + 4ul;\n" + reads("    ", 104, {"12", "8"}) + "    _7 = _7 + 4ul;\n" +
	                         reads("    ", 106, {"12", "8"}) + "}\n";
	auto grouped = text;
	CHECK(MslGroupPages(grouped) == 1);
	CHECK(grouped.find("psm_in_page(psm_first0, psm_last0, uint(psm_lo0) & 16383u, 4096u)") != std::string::npos);
	// A run ends where a read may be skipped, and where the base changes.
	for (const char* stop: {"    if (hit == 9u)\n    {\n        return;\n    }\n", "    _7 = _7 + 4ul;\n"}) {
		auto cut = head + reads("    ", 100, {"0", "4", "8", "12"}, stop, 1) + "}\n";
		CHECK(MslGroupPages(cut) == 0);
	}
	std::string nested = head;
	for (int i = 0; i < 3; i++) nested += "    if (hit == " + std::to_string(i) + "u)\n    {\n" + reads("        ", 100 + i, {std::to_string(4 * i)}) + "    }\n";
	nested += "}\n";
	CHECK(MslGroupPages(nested) == 0);
	// The holes of 52_cx_pagegroups_review: a run is NOT grouped when its address is stored through, kept as a pointer, or its base is reassigned inside it.
	{
		std::string stored = head + reads("    ", 100, {"0", "4", "8"}) + "    *reinterpret_cast<device uint*>(_101) = 1u;\n" + "}\n";
		CHECK(MslGroupPages(stored) == 0);
		std::string moved = head + "    ulong _100 = get_bda_pointer(_7 + 0ul, (*spvDescriptorSet0.bda_pagetable), (*spvDescriptorSet0.fault_buffer));\n    uint w_100 = *reinterpret_cast<device uint*>(_100);\n"
		                    "    _7 = _7 + 8ul;\n    ulong _101 = get_bda_pointer(_7 + 4ul, (*spvDescriptorSet0.bda_pagetable), (*spvDescriptorSet0.fault_buffer));\n    uint w_101 = *reinterpret_cast<device uint*>(_101);\n"
		                    "    ulong _102 = get_bda_pointer(_7 + 8ul, (*spvDescriptorSet0.bda_pagetable), (*spvDescriptorSet0.fault_buffer));\n    uint w_102 = *reinterpret_cast<device uint*>(_102);\n}\n";
		CHECK(MslGroupPages(moved) == 0);
	}

	constexpr uint32_t    Pages = 64, Bases = 4096;
	std::vector<uint64_t> bases;
	for (uint32_t i = 0; i < Bases; i++) {
		const uint32_t page = 1 + (i * 7) % (Pages - 3);
		bases.push_back(uint64_t(page) * 16384u + (i % 3 == 0 ? 16384u - 4 * (i % 40) - 4 : i % 3 == 1 ? 4096u * 3 - 64 + 4 * (i % 64) : 4 * (i % 2048)));
	}
	std::vector<uint64_t> results[2];
	std::vector<uint32_t> faults[2];
	for (int side = 0; side < 2; side++) {
		NSError*                    error   = nil;
		id<MTLLibrary>              library = [device newLibraryWithSource:@((side == 0 ? text : grouped).c_str()) options:nil error:&error];
		CHECK(library != nil);
		if (library == nil) return;
		id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"main0"] error:&error];
		id<MTLBuffer> table = [device newBufferWithLength:(Pages + 4) * 8 options:MTLResourceStorageModeShared];
		id<MTLBuffer> fault = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
		id<MTLBuffer> in    = [device newBufferWithBytes:bases.data() length:bases.size() * 8 options:MTLResourceStorageModeShared];
		id<MTLBuffer> out   = [device newBufferWithLength:Bases * 64 options:MTLResourceStorageModeShared];
		id<MTLBuffer> args  = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
		id<MTLBuffer> data  = [device newBufferWithLength:(Pages + 2) * 16384 options:MTLResourceStorageModeShared]; // what the guest pages hold; page 64 = the sentinel of a missing page
		for (uint32_t i = 0; i < (Pages + 2) * 16384 / 4; i++) static_cast<uint32_t*>(data.contents)[i] = i * 2654435761u + 1u;
		std::memset(fault.contents, 0, 64);
		for (uint32_t p = 0; p < Pages + 4; p++) static_cast<uint64_t*>(table.contents)[p] = p % 5 == 2 ? 0 : data.gpuAddress + uint64_t(p * 37 % 64) * 16384u;
		static_cast<uint64_t*>(table.contents)[0] = data.gpuAddress + uint64_t(Pages) * 16384u;
		static_cast<uint64_t*>(args.contents)[0] = table.gpuAddress;
		static_cast<uint64_t*>(args.contents)[1] = fault.gpuAddress;
		id<MTLCommandBuffer>         cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> e  = [cb computeCommandEncoder];
		[e setComputePipelineState:pso];
		[e setBuffer:args offset:0 atIndex:0];
		[e setBuffer:in offset:0 atIndex:1];
		[e setBuffer:out offset:0 atIndex:2];
		[e useResource:data usage:MTLResourceUsageRead];
		[e useResource:table usage:MTLResourceUsageRead];
		[e useResource:fault usage:MTLResourceUsageRead | MTLResourceUsageWrite];
		[e dispatchThreads:MTLSizeMake(Bases, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		[e endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		CHECK(cb.error == nil);
		results[side].assign(static_cast<uint64_t*>(out.contents), static_cast<uint64_t*>(out.contents) + Bases * 8);
		faults[side].assign(static_cast<uint32_t*>(fault.contents), static_cast<uint32_t*>(fault.contents) + 16);
	}
	CHECK(results[0] == results[1] && faults[0] == faults[1]);
	CHECK(std::ranges::count(results[0], results[0][0]) < Bases * 4); // (a missing page reads the sentinel page; both kinds of page are in the bases, the fault word below shows the missing ones)
	CHECK(faults[0][0] != 0);

	// NPS5_PSM_PAGE_GROUPS=verify: the reads keep their own values, the comparison is counted in the loop count slot's word 3;
	// a grouped form that is wrong across a page's end (the mutant) is caught.
	std::string verify = text;
	verify.replace(verify.find("[[buffer(2)]]"), 13, "[[buffer(3)]]");
	verify.replace(verify.find("{\n    ulong _7 = bases[id];"), 2, "{\n    uint psm_budget = 8u;\n");
	// NPS5_PSM_PAGE_GROUPS=strict: the same grouped text as the plain form where a budget line is (reads behind it), and no group at all without one.
	{
		auto strict = verify, plain = verify, none = text;
		CHECK(MslGroupPages(strict, false, true) == 1 && MslGroupPages(plain) == 1 && strict == plain);
		CHECK(strict.find("psm_page_check") == std::string::npos && strict.find("psm_in_page(") != std::string::npos);
		CHECK(MslGroupPages(none, false, true) == 0 && none == text);
	}
	auto unchecked = verify;
	CHECK(MslGroupPages(unchecked, true) == 1 && unchecked.find("psm_pages_checked += psm_page_check(psm_loop_hits, _101, ") != std::string::npos);
	CHECK(MslLoopCount(unchecked, nullptr, true) && unchecked.find("uint psm_pages_checked = 0u;") != std::string::npos &&
	      unchecked.find("psm_pages_ended(psm_loop_hits, psm_pages_checked);") != std::string::npos);
	CHECK(unchecked.find("ulong _101 = get_bda_pointer(") != std::string::npos); // (its own look-up stays)
	auto mutant = unchecked;
	const std::string pick = "const ulong page = offset + d < 16384u ? first : last;";
	mutant.replace(mutant.find(pick), pick.size(), "const ulong page = first;");
	for (int side = 0; side < 2; side++) {
		NSError*       error   = nil;
		id<MTLLibrary> library = [device newLibraryWithSource:@((side == 0 ? unchecked : mutant).c_str()) options:nil error:&error];
		CHECK(library != nil);
		if (library == nil) {
			std::printf("%s\n", error.localizedDescription.UTF8String);
			return;
		}
		id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"main0"] error:&error];
		id<MTLBuffer> table = [device newBufferWithLength:(Pages + 4) * 8 options:MTLResourceStorageModeShared];
		id<MTLBuffer> fault = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
		id<MTLBuffer> in    = [device newBufferWithBytes:bases.data() length:bases.size() * 8 options:MTLResourceStorageModeShared];
		id<MTLBuffer> out   = [device newBufferWithLength:Bases * 64 options:MTLResourceStorageModeShared];
		id<MTLBuffer> hits  = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
		id<MTLBuffer> args  = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
		id<MTLBuffer> data  = [device newBufferWithLength:(Pages + 2) * 16384 options:MTLResourceStorageModeShared]; // what the guest pages hold; page 64 = the sentinel of a missing page
		for (uint32_t i = 0; i < (Pages + 2) * 16384 / 4; i++) static_cast<uint32_t*>(data.contents)[i] = i * 2654435761u + 1u;
		std::memset(fault.contents, 0, 64);
		std::memset(hits.contents, 0, 16);
		for (uint32_t p = 0; p < Pages + 4; p++) static_cast<uint64_t*>(table.contents)[p] = p % 5 == 2 ? 0 : data.gpuAddress + uint64_t(p * 37 % 64) * 16384u;
		static_cast<uint64_t*>(table.contents)[0] = data.gpuAddress + uint64_t(Pages) * 16384u;
		static_cast<uint64_t*>(args.contents)[0] = table.gpuAddress;
		static_cast<uint64_t*>(args.contents)[1] = fault.gpuAddress;
		id<MTLCommandBuffer>         cb = [queue commandBuffer];
		id<MTLComputeCommandEncoder> e  = [cb computeCommandEncoder];
		[e setComputePipelineState:pso];
		[e setBuffer:args offset:0 atIndex:0];
		[e setBuffer:in offset:0 atIndex:1];
		[e setBuffer:hits offset:0 atIndex:2];
		[e setBuffer:out offset:0 atIndex:3];
		[e useResource:data usage:MTLResourceUsageRead];
		[e useResource:table usage:MTLResourceUsageRead];
		[e useResource:fault usage:MTLResourceUsageRead | MTLResourceUsageWrite];
		[e dispatchThreads:MTLSizeMake(Bases, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		[e endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		CHECK(cb.error == nil);
		const uint32_t pages = static_cast<uint32_t*>(hits.contents)[3];
		CHECK((pages & 0x7fffffffu) == Bases); // every thread compared
		CHECK(((pages & 0x80000000u) != 0) == (side == 1));
		if (side == 0) {
			std::vector<uint64_t> own(static_cast<uint64_t*>(out.contents), static_cast<uint64_t*>(out.contents) + Bases * 8);
			CHECK(own == results[0]); // the values are those without groups
		}
	}
}

// 64-bit atomics: result-less minimum and maximum on buffers and RG32Uint textures (Apple9), bitwise
// ones that touch one half; a module that reads a result is refused.
static void LongTest(id<MTLDevice> device, id<MTLCommandQueue> queue) {
	CHECK(SpirvToMsl(LongReadComp, ShaderType::Compute, 0).error == "64-bit atomic whose result is read");
	const auto text = SpirvToMsl(LongComp, ShaderType::Compute, 0);
	CHECK(text.ok && text.refl.writes_memory);
	CHECK(text.msl.find("texture2d<ulong, access::read_write>") != std::string::npos);
	CHECK(text.msl.find("].atomic_max(uint2(") != std::string::npos);
	if (![device supportsFamily:MTLGPUFamilyApple9]) {
		std::printf("no 64-bit atomics on this GPU: not run\n");
		return;
	}
	auto* m = GetShaderModule(LongComp, ShaderType::Compute, 50, 0, true);
	CHECK(m->state == ShaderState::Ready);
	if (m->state != ShaderState::Ready) return;
	const auto& r       = m->refl;
	const auto* buffers = r.Find(Kind::Buffers);
	const auto* image   = r.Find(static_cast<Kind>(46));
	CHECK(buffers && image);
	if (!buffers || !image) return;
	NSError*                    error = nil;
	id<MTLComputePipelineState> pso   = [device newComputePipelineStateWithFunction:m->function error:&error];
	CHECK(pso != nil);
	if (pso == nil) return;
	id<MTLBuffer> data = [device newBufferWithLength:64 options:MTLResourceStorageModeShared];
	id<MTLBuffer> args = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
	auto*         w    = static_cast<uint64_t*>(data.contents);
	w[1]               = ~0ull;
	w[4]               = 0x1122334455667788ull;
	MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Uint
	                                                                              width:2 height:1 mipmapped:NO];
	td.usage         = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageShaderAtomic;
	td.storageMode   = MTLStorageModeShared;
	id<MTLTexture> t = [device newTextureWithDescriptor:td];
	const uint32_t zero[4] = {};
	[t replaceRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:0 withBytes:zero bytesPerRow:16];
	ArgWriter writer(r, args.contents, args.gpuAddress);
	writer.Buffer(buffers->slot, data.gpuAddress, 64);
	writer.Resource(image->slot, t.gpuResourceID);
	id<MTLCommandBuffer>         cb = [queue commandBuffer];
	id<MTLComputeCommandEncoder> e  = [cb computeCommandEncoder];
	[e setComputePipelineState:pso];
	[e setBuffer:args offset:0 atIndex:ArgsBufferIndex];
	[e useResource:data usage:MTLResourceUsageRead | MTLResourceUsageWrite];
	[e useResource:t usage:MTLResourceUsageRead | MTLResourceUsageWrite];
	[e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 1, 1)];
	[e endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	CHECK(cb.error == nil);
	// Eight threads: (i + 1) in the upper half, 100 - i in the lower.
	CHECK(w[0] == (8ull << 32u | 93u));
	CHECK(w[1] == (1ull << 32u | 100u));
	CHECK(w[2] == 1ull << 40u);
	CHECK(w[3] == 0xffu);
	CHECK(w[4] == 0x1122334400000000ull);
	uint32_t px[4] = {};
	[t getBytes:px bytesPerRow:16 fromRegion:MTLRegionMake2D(0, 0, 2, 1) mipmapLevel:0];
	CHECK(px[0] == 0 && px[1] == 0 && px[2] == 93u && px[3] == 8u);
}

// The two texts of a shader with wave operations never take each other's place; others have one.
static void WaveTextTest() {
	constexpr uint32_t Other = ShaderFlagFastHalf, All = ShaderFlagWaveAll | ShaderFlagFastHalf;
	for (const char* plain: {"    if (a && spvSubgroupBallotBitExtract(uint4(as_type<uint2>((simd_vote::vote_t)simd_ballot(b))), c))\n",
	                         "    bool h = simd_is_helper_thread();\n    uint v = simd_shuffle(w, 3u);\n", "    uint v = quad_broadcast(w, 3u);\n"}) {
		CHECK(MslFits(plain, Other) && !MslFits(plain, All));
	}
	const char* all = "// wave operations in all lanes\n    uint v = simd_shuffle(w, 3u);\n";
	CHECK(MslFits(all, All) && !MslFits(all, Other));
	for (const char* none: {"    bool h = simd_is_helper_thread();\n", "    uint v = w + 3u;\n"}) {
		CHECK(MslFits(none, Other) && MslFits(none, All));
	}
}

// A NaN that is a marker (a BVH walk's 0xffffffff "no node", Playroom's light probes): KosmicKrisp printed such a constant as
// the canonical NAN (KK_NAN_BITS=1 cures it); psm goes through SPIR-V, whose constants are typed, and SPIRV-Cross keeps the bits.
// The text must name the bits, and the GPU's compare of the integer bits after a float select must still match (math mode relaxed).
static void NanBitsTest(id<MTLDevice> device, id<MTLCommandQueue> queue) {
	const auto text = SpirvToMsl(NanComp, ShaderType::Compute, 0);
	CHECK(text.ok);
	CHECK(text.msl.find("as_type<float>(0xffffffffu") != std::string::npos);
	CHECK(text.msl.find("as_type<float>(0x7fc01234u") != std::string::npos);
	CHECK(text.msl.find("NAN") == std::string::npos);
	auto* m = GetShaderModule(NanComp, ShaderType::Compute, 60, 0, true);
	CHECK(m->state == ShaderState::Ready);
	if (m->state != ShaderState::Ready) return;
	NSError* error = nil;
	id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:m->function error:&error];
	const auto* buffers = m->refl.Find(Kind::Buffers);
	CHECK(pso != nil && buffers != nullptr);
	if (pso == nil || buffers == nullptr) return;
	id<MTLBuffer> data = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
	std::memset(data.contents, 0xcc, 256);
	id<MTLBuffer> args = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
	ArgWriter     writer(m->refl, args.contents, args.gpuAddress);
	writer.Buffer(buffers->slot, data.gpuAddress, 256);
	uint32_t push[32] = {0xffffffffu};
	id<MTLCommandBuffer>         cb = [queue commandBuffer];
	id<MTLComputeCommandEncoder> e  = [cb computeCommandEncoder];
	[e setComputePipelineState:pso];
	[e setBuffer:args offset:0 atIndex:ArgsBufferIndex];
	[e setBytes:push length:sizeof(push) atIndex:PushBufferIndex];
	[e useResource:data usage:MTLResourceUsageRead | MTLResourceUsageWrite];
	[e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
	[e endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	CHECK(cb.error == nil);
	const auto* w = static_cast<const uint32_t*>(data.contents);
	for (uint32_t i = 0; i < 8; i++) {
		CHECK(w[i] == ((i & 1u) == 0u ? 1u : 0u));      // the marker comes back as the marker
		CHECK(w[8 + i] == ((i & 1u) == 0u ? 1u : 0u));  // and a constant NaN too
		CHECK(w[16 + i] == ((i & 1u) == 0u ? 0x7fc01234u : 0x3f800000u)); // a payload stays
	}
}

int main() {
	setenv("NPS5_PSM_SIZED_BUDGET_WORDS", "1", 1); // (ShaderFlagSizedBudget: the least budget, read once)
	WaveTextTest();
	@autoreleasepool {
		id<MTLDevice> device = MTLCreateSystemDefaultDevice();
		if (device == nil) {
			std::printf("no Metal device: skipped\n");
			return 0;
		}
		InitShaders(device, "");
		id<MTLCommandQueue> queue = [device newCommandQueue];
		AbiTest(device, queue, 0);
		AbiTest(device, queue, ShaderFlagUnchecked);
		OptTest(device, queue);
		RectTest(device, queue);
		LoopTest(device, queue);
		DispatchBudgetTest(device, queue);
		LoopCountTest(device, queue);
		RetryTest();
		TextTest();
		OptionTextTest();
		ReadTest(device, queue);
		LinkTest(device, queue);
		SeenTest(device, queue);
	SeenTest(device, queue);
		FitMeshTest(device, queue);
		PageGroupTest(device, queue);
		LongTest(device, queue);
		NanBitsTest(device, queue);
		ShutdownShaders();
	}
	std::printf(g_failures == 0 ? "psm_shader_test: ok\n" : "psm_shader_test: %d failures\n", g_failures);
	return g_failures == 0 ? 0 : 1;
}
