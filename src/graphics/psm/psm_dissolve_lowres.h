#ifndef KYTY_GRAPHICS_PSM_DISSOLVE_LOWRES_H_
#define KYTY_GRAPHICS_PSM_DISSOLVE_LOWRES_H_

// Private to psm_pass.mm. One recording thread, ordered encoders on the psm queue.
#include "graphics/psm/psm_dissolve.h"
#import <Metal/Metal.h>

namespace Libs::Graphics::Psm::Dissolve {

inline constexpr char Shaders[] = R"metal(
#include <metal_stdlib>
using namespace metal;

vertex float4 dissolve_triangle(uint id [[vertex_id]]) {
    return float4(id == 1 ? 3.f : -1.f, id == 2 ? 3.f : -1.f, 0.f, 1.f);
}

struct Nearest {
    float before [[color(0)]];
    float z [[depth(any)]];
};

fragment Nearest dissolve_reduce(float4 pos [[position]], depth2d<float, access::read> scene [[texture(0)]],
                                 constant uint& scale [[buffer(0)]]) {
    uint2 base = uint2(pos.xy) * scale;
    float z = 1.f;
    for (uint y = 0; y < scale; ++y)
        for (uint x = 0; x < scale; ++x)
            z = min(z, scene.read(base + uint2(x, y)));
    return {z, z};
}

fragment float4 dissolve_add(float4 pos [[position]], texture2d<float> glow [[texture(0)]],
                             constant uint& scale [[buffer(0)]]) {
    constexpr sampler linearClamp(coord::pixel, filter::linear, address::clamp_to_edge);
    return glow.sample(linearClamp, pos.xy / float(scale));
}

// No change in the scratch depth means no depth write at all. In particular,
// never spread the scene's minimum across a block on a silhouette.
struct Depth { float z [[depth(any)]]; };
fragment Depth dissolve_restore(float4 pos [[position]], depth2d<float, access::read> after [[texture(0)]],
                                texture2d<float, access::read> before [[texture(1)]],
                                constant uint& scale [[buffer(0)]]) {
    uint2 p = uint2(pos.xy) / scale;
    float z = after.read(p);
    if (z >= before.read(p).r) discard_fragment();
    return {z};
}
)metal";

struct LowRes {
	uint32_t scale = 0;
	MTLPixelFormat depth = MTLPixelFormatInvalid, stencil = MTLPixelFormatInvalid;
	id<MTLDevice> device = nil;
	id<MTLTexture> glow = nil, z = nil, before = nil, stencil_plane = nil;
	id<MTLRenderPipelineState> reduce = nil, add = nil, restore = nil;
	id<MTLDepthStencilState> write = nil, test = nil, ignore = nil;
	MTLRenderPassDescriptor *down = nil, *particles = nil;
	bool ready = false;

	bool Prepare(MTLRenderPassDescriptor* scene, uint32_t divisor) {
		auto* c = scene.colorAttachments[0];
		auto* d = scene.depthAttachment;
		id<MTLTexture> source = d.texture;
		// Matches guarantees both dimensions divide exactly, one layer/sample and RGB writes.
		if (scene.renderTargetWidth != 1280 || scene.renderTargetHeight != 720 ||
		    c.texture.pixelFormat != MTLPixelFormatRGBA16Float ||
		    source.textureType != MTLTextureType2D || d.level || d.slice ||
		    source.width < scene.renderTargetWidth || source.height < scene.renderTargetHeight ||
		    (source.usage != MTLTextureUsageUnknown && !(source.usage & MTLTextureUsageShaderRead)) ||
		    (source.pixelFormat != MTLPixelFormatDepth32Float && source.pixelFormat != MTLPixelFormatDepth16Unorm))
			return false;
		const auto sf = scene.stencilAttachment.texture.pixelFormat;
		if (device == source.device && scale == divisor && depth == source.pixelFormat && stencil == sf)
			return ready;
		device = source.device;
		scale = divisor;
		depth = source.pixelFormat;
		stencil = sf;
		ready = Build(Reduced(scene.renderTargetWidth, scale), Reduced(scene.renderTargetHeight, scale));
		return ready;
	}

	bool Build(NSUInteger w, NSUInteger h) {
		const auto texture = [&](MTLPixelFormat format) {
			auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
			desc.storageMode = MTLStorageModePrivate;
			desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
			return [device newTextureWithDescriptor:desc];
		};
		glow = texture(MTLPixelFormatRGBA16Float);
		z = texture(depth);
		before = texture(MTLPixelFormatR32Float);
		// Stencil testing is disabled, but the guest PSO may still declare a stencil format.
		stencil_plane = stencil ? texture(stencil) : nil;
		if (!glow || !z || !before || (stencil && !stencil_plane)) return false;

		NSError* error = nil;
		id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithUTF8String:Shaders] options:nil error:&error];
		if (!lib) {
			NSLog(@"psm dissolve lowres library: %@", error);
			return false;
		}
		auto* p = [MTLRenderPipelineDescriptor new];
		p.vertexFunction = [lib newFunctionWithName:@"dissolve_triangle"];
		p.depthAttachmentPixelFormat = depth;
		auto* a = p.colorAttachments[0];
		a.pixelFormat = before.pixelFormat;
		p.fragmentFunction = [lib newFunctionWithName:@"dissolve_reduce"];
		reduce = [device newRenderPipelineStateWithDescriptor:p error:&error];
		p.stencilAttachmentPixelFormat = stencil;
		a.pixelFormat = glow.pixelFormat;
		a.writeMask = MTLColorWriteMaskNone;
		p.fragmentFunction = [lib newFunctionWithName:@"dissolve_restore"];
		restore = [device newRenderPipelineStateWithDescriptor:p error:&error];
		a.writeMask = MTLColorWriteMaskRed | MTLColorWriteMaskGreen | MTLColorWriteMaskBlue;
		a.blendingEnabled = YES;
		a.rgbBlendOperation = MTLBlendOperationAdd;
		a.sourceRGBBlendFactor = a.destinationRGBBlendFactor = MTLBlendFactorOne;
		p.fragmentFunction = [lib newFunctionWithName:@"dissolve_add"];
		add = [device newRenderPipelineStateWithDescriptor:p error:&error];
		if (!reduce || !restore || !add) {
			NSLog(@"psm dissolve lowres pipeline: %@", error);
			return false;
		}
		auto* ds = [MTLDepthStencilDescriptor new];
		ignore = [device newDepthStencilStateWithDescriptor:ds];
		ds.depthWriteEnabled = YES;
		ds.depthCompareFunction = MTLCompareFunctionAlways;
		write = [device newDepthStencilStateWithDescriptor:ds];
		ds.depthCompareFunction = MTLCompareFunctionLessEqual;
		test = [device newDepthStencilStateWithDescriptor:ds];

		down = [MTLRenderPassDescriptor renderPassDescriptor];
		down.renderTargetWidth = w;
		down.renderTargetHeight = h;
		down.colorAttachments[0].texture = before;
		down.colorAttachments[0].loadAction = MTLLoadActionDontCare;
		down.colorAttachments[0].storeAction = MTLStoreActionStore;
		down.depthAttachment.texture = z;
		down.depthAttachment.loadAction = MTLLoadActionDontCare;
		down.depthAttachment.storeAction = MTLStoreActionStore;
		particles = [MTLRenderPassDescriptor renderPassDescriptor];
		particles.renderTargetWidth = w;
		particles.renderTargetHeight = h;
		particles.colorAttachments[0].texture = glow;
		particles.colorAttachments[0].loadAction = MTLLoadActionClear;
		particles.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
		particles.colorAttachments[0].storeAction = MTLStoreActionStore;
		particles.depthAttachment.texture = z;
		particles.depthAttachment.loadAction = MTLLoadActionLoad;
		particles.depthAttachment.storeAction = MTLStoreActionStore;
		if (stencil) {
			particles.stencilAttachment.texture = stencil_plane;
			particles.stencilAttachment.loadAction = MTLLoadActionDontCare;
			particles.stencilAttachment.storeAction = MTLStoreActionDontCare;
		}
		return write && test && ignore;
	}

	void Reduce(id<MTLRenderCommandEncoder> encoder, id<MTLTexture> source) const {
		[encoder setRenderPipelineState:reduce];
		[encoder setDepthStencilState:write];
		[encoder setFragmentTexture:source atIndex:0];
		[encoder setFragmentBytes:&scale length:sizeof(scale) atIndex:0];
		[encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	}

	void Composite(id<MTLRenderCommandEncoder> encoder) const {
		[encoder setRenderPipelineState:add];
		[encoder setDepthStencilState:ignore];
		[encoder setFragmentTexture:glow atIndex:0];
		[encoder setFragmentBytes:&scale length:sizeof(scale) atIndex:0];
		[encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

		// Separate depth-only draw so discarding an unchanged Z cannot discard bilinear RGB.
		[encoder setRenderPipelineState:restore];
		[encoder setDepthStencilState:test];
		[encoder setFragmentTexture:z atIndex:0];
		[encoder setFragmentTexture:before atIndex:1];
		[encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	}
};

} // namespace Libs::Graphics::Psm::Dissolve
#endif
