// Synthetic Metal compile + GPU pixel-readback tests for psm_output_adapt.h.

#include "graphics/psm/psm_output_adapt.h"
#include "psm_test.h"

#include <cmath>
#include <cstdint>
#include <string>

using namespace Libs::Graphics::Psm::OutputAdapt;

namespace {

const std::string kHead = "#include <metal_stdlib>\nusing namespace metal;\n\n";

id<MTLFunction> VertexTriangle(id<MTLDevice> device) {
	static NSString* const src =
	    @"#include <metal_stdlib>\n"
	     "using namespace metal;\n"
	     "struct VOut { float4 pos [[position]]; };\n"
	     "vertex VOut vs_tri(uint id [[vertex_id]]) {\n"
	     "    VOut o;\n"
	     "    o.pos = float4(id == 1 ? 3.0 : -1.0, id == 2 ? 3.0 : -1.0, 0.0, 1.0);\n"
	     "    return o;\n"
	     "}\n";
	NSError*       error = nil;
	id<MTLLibrary> lib   = [device newLibraryWithSource:src options:nil error:&error];
	return [lib newFunctionWithName:@"vs_tri"];
}

id<MTLRenderPipelineState> BuildPipeline(id<MTLDevice> device, id<MTLFunction> vs, const std::string& msl,
                                         const uint32_t (&fmts)[8], NSError** out_error = nil) {
	NSError*           error = nil;
	MTLCompileOptions* opts  = [MTLCompileOptions new];
	opts.languageVersion     = MTLLanguageVersion3_2;
	id<MTLLibrary> lib       = [device newLibraryWithSource:@(msl.c_str()) options:opts error:&error];
	if (lib == nil) {
		if (out_error != nil) *out_error = error;
		return nil;
	}
	id<MTLFunction> fs = [lib newFunctionWithName:@"main0"];
	if (fs == nil) return nil;
	auto* d          = [MTLRenderPipelineDescriptor new];
	d.vertexFunction = vs;
	d.fragmentFunction = fs;
	for (uint32_t i = 0; i < 8; i++) {
		if (fmts[i] != 0) {
			d.colorAttachments[i].pixelFormat = static_cast<MTLPixelFormat>(fmts[i]);
		}
	}
	return [device newRenderPipelineStateWithDescriptor:d error:out_error];
}

// Decodes an 11-bit (e5m6) or 10-bit (e5m5) unsigned float into float.
float DecodeUFloat(uint32_t bits, uint32_t mant_bits) {
	const uint32_t exp  = (bits >> mant_bits) & 0x1fu;
	const uint32_t mant = bits & ((1u << mant_bits) - 1u);
	if (exp == 0) return std::ldexp(static_cast<float>(mant), -14 - static_cast<int>(mant_bits));
	return std::ldexp(1.0f + std::ldexp(static_cast<float>(mant), -static_cast<int>(mant_bits)), static_cast<int>(exp) - 15);
}

} // namespace

// 1. uint4 -> RG11B10Float: fails before adaptation, builds and produces exact float/half values after.
PSM_TEST(gpu_uint4_to_rg11b10float) {
	id<MTLDevice> device = PsmTest::Device();
	if (device == nil) return;
	id<MTLFunction> vs = VertexTriangle(device);
	PSM_CHECK(vs != nil);

	std::string msl = kHead +
	                  "struct main0_out\n{\n    uint4 c0 [[color(0)]];\n};\n\n"
	                  "fragment main0_out main0()\n{\n    main0_out out = {};\n"
	                  "    out.c0 = uint4(0x3f800000u, 0x3f000000u, 0x4000u, 0u);\n" // f32 1.0, f32 0.5, f16 2.0
	                  "    return out;\n}\n";
	uint32_t fmts[8] {MTLPixelFormatRG11B10Float};
	NSError* err = nil;
	PSM_CHECK(BuildPipeline(device, vs, msl, fmts, &err) == nil); // raw uint4 fails on RG11B10Float
	PSM_CHECK(MslAdaptOutputs(msl, fmts));
	id<MTLRenderPipelineState> pso = BuildPipeline(device, vs, msl, fmts, &err);
	PSM_CHECK(pso != nil);
	if (pso == nil) return;

	auto* td     = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG11B10Float width:1 height:1 mipmapped:NO];
	td.usage     = MTLTextureUsageRenderTarget;
	td.storageMode = MTLStorageModeShared;
	id<MTLTexture> rt = [device newTextureWithDescriptor:td];
	PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		auto* rp = [MTLRenderPassDescriptor new];
		rp.colorAttachments[0].texture     = rt;
		rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
		rp.colorAttachments[0].storeAction = MTLStoreActionStore;
		id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
		[enc setRenderPipelineState:pso];
		[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[enc endEncoding];
	}));
	uint32_t word = 0;
	[rt getBytes:&word bytesPerRow:4 fromRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0];
	PSM_NEAR(DecodeUFloat(word & 0x7ffu, 6), 1.0f, 1e-3f);
	PSM_NEAR(DecodeUFloat((word >> 11u) & 0x7ffu, 6), 0.5f, 1e-3f);
	PSM_NEAR(DecodeUFloat((word >> 22u) & 0x3ffu, 5), 2.0f, 1e-3f);
}

// 2. float4 -> RG16Uint and RG32Uint: fails raw, builds and preserves exact bits after adaptation.
PSM_TEST(gpu_float4_to_rg16uint_and_rg32uint) {
	id<MTLDevice> device = PsmTest::Device();
	if (device == nil) return;
	id<MTLFunction> vs = VertexTriangle(device);
	PSM_CHECK(vs != nil);

	std::string msl = kHead +
	                  "struct main0_out\n{\n"
	                  "    float4 c0 [[color(0)]];\n"
	                  "    float4 c1 [[color(1)]];\n"
	                  "};\n\n"
	                  "fragment main0_out main0()\n{\n    main0_out out = {};\n"
	                  "    out.c0 = float4(1.0, as_type<float>(42u), 0.0, 0.0);\n"
	                  "    out.c1 = float4(as_type<float>(0x12345678u), 2.0, 0.0, 0.0);\n"
	                  "    return out;\n}\n";
	uint32_t fmts[8] {MTLPixelFormatRG16Uint, MTLPixelFormatRG32Uint};
	NSError* err = nil;
	PSM_CHECK(BuildPipeline(device, vs, msl, fmts, &err) == nil);
	PSM_CHECK(MslAdaptOutputs(msl, fmts));
	id<MTLRenderPipelineState> pso = BuildPipeline(device, vs, msl, fmts, &err);
	PSM_CHECK(pso != nil);
	if (pso == nil) return;

	const auto make_rt = [&](MTLPixelFormat f) {
		auto* td       = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:1 height:1 mipmapped:NO];
		td.usage       = MTLTextureUsageRenderTarget;
		td.storageMode = MTLStorageModeShared;
		return [device newTextureWithDescriptor:td];
	};
	id<MTLTexture> rt0 = make_rt(MTLPixelFormatRG16Uint);
	id<MTLTexture> rt1 = make_rt(MTLPixelFormatRG32Uint);
	PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		auto* rp = [MTLRenderPassDescriptor new];
		rp.colorAttachments[0].texture     = rt0;
		rp.colorAttachments[0].loadAction  = MTLLoadActionClear;
		rp.colorAttachments[0].storeAction = MTLStoreActionStore;
		rp.colorAttachments[1].texture     = rt1;
		rp.colorAttachments[1].loadAction  = MTLLoadActionClear;
		rp.colorAttachments[1].storeAction = MTLStoreActionStore;
		id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
		[enc setRenderPipelineState:pso];
		[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
		[enc endEncoding];
	}));
	uint16_t p0[2] {};
	uint32_t p1[2] {};
	[rt0 getBytes:p0 bytesPerRow:4 fromRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0];
	[rt1 getBytes:p1 bytesPerRow:8 fromRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0];
	PSM_EQ(p0[0], 0x3c00u);      // half(1.0)
	PSM_EQ(p0[1], 42u);          // raw low-16-bit integer bitcast to float
	PSM_EQ(p1[0], 0x12345678u);  // raw 32-bit bits
	PSM_EQ(p1[1], 0x40000000u);  // float(2.0) raw bits
}

// 3. Matrix of remaining format pairs compile cleanly to Metal render pipelines.
PSM_TEST(gpu_format_pair_matrix) {
	id<MTLDevice> device = PsmTest::Device();
	if (device == nil) return;
	id<MTLFunction> vs = VertexTriangle(device);
	PSM_CHECK(vs != nil);

	struct Case {
		const char* msl_type;
		uint32_t    format;
	};
	const Case cases[] = {
	    {"int4", MTLPixelFormatRG11B10Float},
	    {"uint4", MTLPixelFormatRGBA8Unorm},
	    {"int4", MTLPixelFormatRGBA8Snorm},
	    {"uint4", MTLPixelFormatRGBA16Unorm},
	    {"int4", MTLPixelFormatRGBA16Snorm},
	    {"uint4", MTLPixelFormatRGB10A2Unorm},
	    {"uint4", MTLPixelFormatR32Float},
	    {"uint4", MTLPixelFormatRGBA16Float},
	    {"float4", MTLPixelFormatR8Uint},
	    {"float4", MTLPixelFormatR8Sint},
	    {"float4", MTLPixelFormatRGB10A2Uint},
	    {"float4", MTLPixelFormatRG16Sint},
	    {"float4", MTLPixelFormatRG32Sint},
	    {"half4", MTLPixelFormatRG16Uint},
	    {"uint4", MTLPixelFormatRG16Sint},
	    {"int4", MTLPixelFormatRG32Uint},
	};
	for (const auto& c: cases) {
		std::string msl = kHead + "struct main0_out\n{\n    " + c.msl_type + " c0 [[color(0)]];\n};\n\n"
		                          "fragment main0_out main0()\n{\n    main0_out out = {};\n    return out;\n}\n";
		uint32_t fmts[8] {c.format};
		PSM_CHECK(MslAdaptOutputs(msl, fmts));
		NSError* err = nil;
		PSM_CHECK(BuildPipeline(device, vs, msl, fmts, &err) != nil);
	}
}

PSM_TEST_MAIN()
