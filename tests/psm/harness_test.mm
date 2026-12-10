// Self-test of the harness: one compute dispatch and one offscreen clear on generated data.
#include "psm_test.h"

PSM_TEST(compute_adds_one) {
	id<MTLDevice> device = PsmTest::Device();
	if (device == nil) {
		return;
	}
	id<MTLLibrary> library = PsmTest::Library(@"#include <metal_stdlib>\nusing namespace metal;\n"
	                                           "kernel void f(device uint* d [[buffer(0)]], uint i [[thread_position_in_grid]]) { d[i] += 1; }");
	id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"f"] error:nil];
	std::vector<uint32_t> data(256);
	for (uint32_t i = 0; i < 256; i++) {
		data[i] = i * 3;
	}
	id<MTLBuffer> buffer = PsmTest::Buffer(data.data(), data.size() * 4);
	PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		id<MTLComputeCommandEncoder> encoder = [cb computeCommandEncoder];
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:buffer offset:0 atIndex:0];
		[encoder dispatchThreads:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		[encoder endEncoding];
	}));
	const auto* out = static_cast<const uint32_t*>(buffer.contents);
	PSM_EQ(out[0], 1u);
	PSM_EQ(out[255], 255u * 3u + 1u);
}

PSM_TEST(clear_colour) {
	id<MTLDevice> device = PsmTest::Device();
	if (device == nil) {
		return;
	}
	MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];
	desc.usage       = MTLTextureUsageRenderTarget;
	desc.storageMode = MTLStorageModeShared;
	id<MTLTexture> texture = [device newTextureWithDescriptor:desc];
	PSM_CHECK(PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		MTLRenderPassDescriptor* pass   = [MTLRenderPassDescriptor renderPassDescriptor];
		pass.colorAttachments[0].texture     = texture;
		pass.colorAttachments[0].loadAction  = MTLLoadActionClear;
		pass.colorAttachments[0].storeAction = MTLStoreActionStore;
		pass.colorAttachments[0].clearColor  = MTLClearColorMake(1, 0.5, 0, 1);
		[[cb renderCommandEncoderWithDescriptor:pass] endEncoding];
	}));
	uint8_t px[4] = {};
	[texture getBytes:px bytesPerRow:4 fromRegion:MTLRegionMake2D(7, 7, 1, 1) mipmapLevel:0];
	PSM_EQ(px[0], 255);
	PSM_NEAR(px[1], 128, 1);
	PSM_EQ(px[2], 0);
}

PSM_TEST_MAIN()
