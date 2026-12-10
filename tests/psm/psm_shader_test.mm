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

int main() {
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
		RetryTest();
		TextTest();
		OptionTextTest();
		LongTest(device, queue);
		ShutdownShaders();
	}
	std::printf(g_failures == 0 ? "psm_shader_test: ok\n" : "psm_shader_test: %d failures\n", g_failures);
	return g_failures == 0 ? 0 : 1;
}
