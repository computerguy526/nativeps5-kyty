// psm-src: src/graphics/psm/psm_pipeline.mm
// psm-src: src/graphics/psm/psm_cache.cpp
// psm-src: src/graphics/psm/psm_cache_run.cpp
// psm-flags: -DXXH_INLINE_ALL -Wno-invalid-offsetof
// Render pipeline cache and the clip-space conventions of psm_draw (y-down clip space through a
// viewport of negative height, winding), on a hand-made shader pair and an offscreen target.

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/psm/psm.h"
#include "graphics/psm/psm_pipeline.h"
#include "psm_test.h"

#import <Metal/Metal.h>

namespace Libs::Graphics::Psm {
static id<MTLDevice> g_device;
id<MTLDevice>        Device() noexcept {
	return g_device;
}
void Unsupported(const char*) {}
LinkedFunctions LinkFunctions(const ShaderModule*, const ShaderModule*, const uint32_t*) { // (psm_shader.mm; off)
	return {};
}
LinkedFunctions VariantFunctions(const ShaderModule*, const ShaderModule*, uint32_t, const uint32_t*) {
	return {};
}
id<MTLFunction> AdaptFragmentFunction(const ShaderModule*, const uint32_t (&)[8]) {
	return nil;
}
id<MTLFunction> FitMeshFunction(const ShaderModule*, const ShaderModule*) {
	return nil;
}
} // namespace Libs::Graphics::Psm

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;

static NSString* const kSource = @R"(
#include <metal_stdlib>
using namespace metal;
struct VOut { float4 pos [[position]]; float4 c [[user(locn0)]]; };
vertex VOut vs(uint v [[vertex_id]]) {
  const float2 p[3] = {float2(-1,-1), float2(1,-1), float2(-1,1)};  // Vulkan: top left, top right, bottom left
  VOut o; o.pos = float4(p[v], 0.5, 1); o.c = float4(1, 0.5, 0.25, 1); return o;
}
struct FIn { float4 c [[user(locn0)]]; };
fragment float4 fs(FIn in [[stage_in]]) { return in.c; }
struct FIn2 { float4 c [[user(locn0)]]; float4 d [[user(locn5)]]; };
fragment float4 fs_missing(FIn2 in [[stage_in]]) { return in.c + in.d; }
struct FOut2 { float4 a [[color(0), index(0)]]; float4 b [[color(0), index(1)]]; };
fragment FOut2 fs_two(FIn in [[stage_in]]) { return {in.c, in.c}; }
fragment uint4 fs_integers(FIn in [[stage_in]]) { return uint4(in.c); }
struct VIn { float2 p [[attribute(3)]]; };
vertex VOut vs_in(VIn in [[stage_in]]) { VOut o; o.pos = float4(in.p, 0.5, 1); o.c = float4(0, 1, 0, 1); return o; }
)";

struct Fixture {
	id<MTLCommandQueue> queue;
	id<MTLLibrary>      library;
	id<MTLTexture>      target;
};

static Fixture& F() {
	static Fixture f = [] {
		Fixture f;
		g_device         = MTLCreateSystemDefaultDevice();
		f.queue          = [g_device newCommandQueue];
		NSError* error   = nil;
		f.library        = [g_device newLibraryWithSource:kSource options:nil error:&error];
		auto* d          = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                           width:64
                                                                          height:64
                                                                       mipmapped:NO];
		d.usage          = MTLTextureUsageRenderTarget;
		d.storageMode    = MTLStorageModeShared;
		f.target         = [g_device newTextureWithDescriptor:d];
		return f;
	}();
	return f;
}

static ShaderModule* MakeModule(NSString* name, ShaderType stage, uint64_t key) {
	auto* m     = new ShaderModule;
	m->function = [F().library newFunctionWithName:name];
	m->stage    = stage;
	m->key      = key;
	m->state    = ShaderState::Ready;
	return m;
}

static uint32_t Pixel(uint32_t x, uint32_t y) {
	uint32_t out = 0;
	[F().target getBytes:&out bytesPerRow:256 fromRegion:MTLRegionMake2D(x, y, 1, 1) mipmapLevel:0];
	return out;
}

template <typename Fn>
static void Render(Fn&& fn) {
	auto* pass                             = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture       = F().target;
	pass.colorAttachments[0].loadAction    = MTLLoadActionClear;
	pass.colorAttachments[0].storeAction   = MTLStoreActionStore;
	pass.colorAttachments[0].clearColor    = MTLClearColorMake(0, 0, 0, 0);
	id<MTLCommandBuffer>        cb      = [F().queue commandBuffer];
	id<MTLRenderCommandEncoder> encoder = [cb renderCommandEncoderWithDescriptor:pass];
	[encoder setViewport:MTLViewport {0, 64, 64, -64, 0, 1}];
	fn(encoder);
	[encoder endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
}

static PipelineKey BaseKey(uint64_t vs, uint64_t fs) {
	PipelineKey key {};
	key.vertex_key          = vs;
	key.fragment_key        = fs;
	key.color_format[0]     = MTLPixelFormatRGBA8Unorm;
	key.blend[0].write_mask = MTLColorWriteMaskAll;
	return key;
}

PSM_TEST(pipeline_orientation_and_cache) {
	(void)F();
	auto*         vs    = MakeModule(@"vs", ShaderType::Vertex, 1);
	auto*         fs    = MakeModule(@"fs", ShaderType::Pixel, 2);
	const auto    key   = BaseKey(1, 2);
	PipelineState state = PipelineState::Pending;
	auto          first = GetRenderPipeline(key, vs, fs, -1, state);
	PSM_CHECK(first != nil);
	PSM_CHECK(state == PipelineState::Ready);
	PSM_CHECK(GetRenderPipeline(BaseKey(1, 2), vs, fs, -1, state) == first);
	Render([&](id<MTLRenderCommandEncoder> e) {
		[e setRenderPipelineState:first];
		[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	});
	PSM_CHECK(Pixel(1, 1) == 0xff4080ffu);  // top left is covered
	PSM_CHECK(Pixel(62, 62) == 0u);         // bottom right is not
}

PSM_TEST(pipeline_winding) {
	auto*         vs    = MakeModule(@"vs", ShaderType::Vertex, 1);
	auto*         fs    = MakeModule(@"fs", ShaderType::Pixel, 2);
	PipelineState state = PipelineState::Pending;
	auto          p     = GetRenderPipeline(BaseKey(1, 2), vs, fs, -1, state);
	// The triangle runs clockwise on the screen: Vulkan's clockwise front face.
	for (int cw = 0; cw < 2; cw++) {
		Render([&](id<MTLRenderCommandEncoder> e) {
			[e setRenderPipelineState:p];
			[e setCullMode:MTLCullModeBack];
			[e setFrontFacingWinding:cw ? MTLWindingClockwise : MTLWindingCounterClockwise];
			[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		});
		PSM_CHECK((Pixel(1, 1) != 0u) == (cw == 1));
	}
}

PSM_TEST(pipeline_vertex_layout) {
	auto*       vs = MakeModule(@"vs_in", ShaderType::Vertex, 3);
	auto*       fs = MakeModule(@"fs", ShaderType::Pixel, 2);
	PipelineKey key = BaseKey(3, 2);
	key.attributes[3] = {.offset = 4, .format = MTLVertexFormatFloat2, .binding = 2};
	key.buffers[2]    = {.stride = 12, .step = MTLVertexStepFunctionPerVertex, .used = 1};
	PipelineState state = PipelineState::Pending;
	auto          p     = GetRenderPipeline(key, vs, fs, -1, state);
	PSM_CHECK(p != nil);
	const float data[] = {9, -1, -1, 9, 1, -1, 9, -1, 1};
	Render([&](id<MTLRenderCommandEncoder> e) {
		[e setRenderPipelineState:p];
		[e setVertexBytes:data length:sizeof(data) atIndex:VertexBufferTop - 2];
		[e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	});
	PSM_CHECK(Pixel(1, 1) == 0xff00ff00u);
}

// What Metal does with a fragment input the vertex function does not write (the reason for the
// missing-input pixel variant): the pipeline is refused, and the cache reports Failed.
PSM_TEST(pipeline_missing_input_fails) {
	auto*         vs    = MakeModule(@"vs", ShaderType::Vertex, 1);
	auto*         fs    = MakeModule(@"fs_missing", ShaderType::Pixel, 5);
	PipelineState state = PipelineState::Pending;
	PSM_CHECK(GetRenderPipeline(BaseKey(1, 5), vs, fs, -1, state) == nil);
	PSM_CHECK(state == PipelineState::Failed);
	PSM_CHECK(GetPipelineCounters().failed >= 1);
}

// Two blend sources with two colour targets: Metal would end the process; it is refused.
PSM_TEST(pipeline_of_two_sources_has_one_target) {
	auto*       vs  = MakeModule(@"vs", ShaderType::Vertex, 1);
	auto*       fs  = MakeModule(@"fs_two", ShaderType::Pixel, 6);
	PipelineKey key = BaseKey(1, 6);
	HW::BlendControl blend;
	blend.color_srcblend       = 1;
	blend.color_destblend      = 15; // the second source's colour
	blend.separate_alpha_blend = false;
	SetBlend(key.blend[0], blend, true);
	PipelineState state = PipelineState::Pending;
	PSM_CHECK(GetRenderPipeline(key, vs, fs, -1, state) != nil);
	key.color_format[1] = MTLPixelFormatRGBA16Float;
	PSM_CHECK(GetRenderPipeline(key, vs, fs, -1, state) == nil);
	PSM_CHECK(state == PipelineState::Failed);
}

// A shader that writes integers in a pass whose first target is none, with that target's writes off: Metal has no
// pipeline for it. The draw is known by its outputs and gets a pass of its own; one without a target is fine.
PSM_TEST(outputs_go_with_the_targets) {
	using enum OutputType;
	const OutputType integers[8] {Uint}, floats[8] {Float, None, Float}, none[8] {};
	PipelineKey      key = BaseKey(1, 7);
	key.color_format[0]  = MTLPixelFormatRG11B10Float;
	key.blend[0].write_mask = 0;
	PSM_CHECK(OutputsMismatch(key, integers) && !OutputsMismatch(key, floats) && !OutputsMismatch(key, none));
	auto*         vs    = MakeModule(@"vs", ShaderType::Vertex, 1);
	auto*         fs    = MakeModule(@"fs_integers", ShaderType::Pixel, 7);
	PipelineState state = PipelineState::Pending;
	PSM_CHECK(GetRenderPipeline(key, vs, fs, -1, state) == nil && state == PipelineState::Failed);
	key.color_format[0] = MTLPixelFormatR8Uint;
	PSM_CHECK(!OutputsMismatch(key, integers) && OutputsMismatch(key, floats) && !OutputsMismatch(key, none));
	PSM_CHECK(GetRenderPipeline(key, vs, fs, -1, state) != nil);
	key.color_format[0] = 0; // only depth, or a target in another slot
	key.color_format[1] = MTLPixelFormatRG11B10Float;
	PSM_CHECK(!OutputsMismatch(key, integers) && !OutputsMismatch(key, floats));
	PSM_CHECK(GetRenderPipeline(key, vs, fs, -1, state) != nil);
	key.color_format[2] = MTLPixelFormatR32Uint;
	PSM_CHECK(!OutputsMismatch(key, integers) && OutputsMismatch(key, floats));
}

PSM_TEST(pipeline_background) {
	auto*       vs  = MakeModule(@"vs", ShaderType::Vertex, 1);
	auto*       fs  = MakeModule(@"fs", ShaderType::Pixel, 2);
	PipelineKey key = BaseKey(1, 2);
	HW::BlendControl blend;
	blend.color_srcblend       = 4; // source alpha
	blend.color_destblend      = 5; // one minus source alpha
	blend.separate_alpha_blend = false;
	SetBlend(key.blend[0], blend, true);
	PSM_CHECK(key.blend[0].src == MTLBlendFactorSourceAlpha);
	PSM_CHECK(key.blend[0].adst == MTLBlendFactorOneMinusSourceAlpha);
	PipelineState state = PipelineState::Ready;
	(void)GetRenderPipeline(key, vs, fs, 0, state);
	auto p = GetRenderPipeline(key, vs, fs, 5000, state);
	PSM_CHECK(p != nil);
	PSM_CHECK(state == PipelineState::Ready);
}

// Asked for first without waiting, then with: the draw builds what nobody had started.
PSM_TEST(a_draw_that_must_wait_gets_its_pipeline) {
	auto*         vs  = MakeModule(@"vs", ShaderType::Vertex, 1);
	auto*         fs  = MakeModule(@"fs", ShaderType::Pixel, 2);
	PipelineKey   key = BaseKey(1, 2);
	for (uint32_t i = 0; i < 12; i++) {
		key.color_format[1]     = i % 2 != 0 ? MTLPixelFormatRGBA16Float : 0;
		key.blend[0].write_mask = static_cast<uint8_t>(i / 2 + 1);
		PipelineState state     = PipelineState::Ready;
		(void)GetRenderPipeline(key, vs, fs, 0, state);
		PSM_CHECK(GetRenderPipeline(key, vs, fs, -1, state) != nil && state == PipelineState::Ready);
	}
}

// Built ahead but not kept: the draw builds it again (from Metal's cache on disk).
PSM_TEST(a_pipeline_that_is_not_kept) {
	auto*       vs  = MakeModule(@"vs", ShaderType::Vertex, 1);
	auto*       fs  = MakeModule(@"fs", ShaderType::Pixel, 2);
	PipelineKey key = BaseKey(1, 2);
	key.depth_format = MTLPixelFormatDepth32Float;
	const auto before = GetPipelineCounters();
	PSM_CHECK(PreparePipeline(key, vs, fs, false));
	PSM_CHECK(GetPipelineCounters().ready == before.ready + 1);
	PipelineState state = PipelineState::Ready;
	(void)GetRenderPipeline(key, vs, fs, 0, state);
	PSM_CHECK(GetRenderPipeline(key, vs, fs, -1, state) != nil);
	PSM_CHECK(GetPipelineCounters().ready == before.ready + 2);
	PSM_CHECK(PreparePipeline(key, vs, fs, false)); // there already
	PSM_CHECK(GetPipelineCounters().ready == before.ready + 2);
}

PSM_TEST(depth_stencil_key) {
	HW::Context      ctx;
	HW::DepthControl dc;
	dc.z_enable       = true;
	dc.z_write_enable = true;
	dc.zfunc          = 6; // greater or equal
	ctx.SetDepthControl(dc);
	StencilRefs refs;
	auto        key = MakeDepthStencil(ctx, true, false, refs);
	PSM_CHECK(key.depth_func == MTLCompareFunctionGreaterEqual);
	PSM_CHECK(key.depth_write == 1);
	PSM_CHECK(GetDepthStencilState(key) != nil);
	PSM_CHECK(GetDepthStencilState(key) == GetDepthStencilState(key));
	key = MakeDepthStencil(ctx, false, false, refs);
	PSM_CHECK(key.depth_func == MTLCompareFunctionAlways && key.depth_write == 0);
	HW::RenderControl rc;
	rc.depth_clear_enable = true;
	ctx.SetRenderControl(rc);
	PSM_CHECK(MakeDepthStencil(ctx, true, false, refs).depth_write == 0);
}

PSM_TEST_MAIN()
