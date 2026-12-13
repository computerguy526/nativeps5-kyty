#ifndef KYTY_GRAPHICS_PSM_PSM_DUMP_COPY_H_
#define KYTY_GRAPHICS_PSM_PSM_DUMP_COPY_H_

// psm: the scaled copy a saved frame is read back through (psm_device's DumpFrame / NPS5_PSM_DUMP_SHOWN), in a pass of
// its own. `ordered`: the pass waits as the frame's own passes do (psmsync's fences, Sync::OnRenderEncoderBegin/End).
// That matters for a display buffer the frame wrote through an argument table (a kernel's storage image): Metal does not
// track such a write, so an unordered pass in a later command buffer may run before it lands and read the buffer's
// picture of two frames before (the "repeated frames" of all-frame captures, rayflick6 12-13).
// tests/psm/psm_sync_test.mm.

#ifdef __OBJC__
#import <Metal/Metal.h>

#include "graphics/psm/psm_sync.h"

#include <cstdint>

namespace Libs::Graphics::Psm {

// A w x h BGRA8 shared texture holding `source` drawn by `pipeline` (a full-screen triangle sampling texture(0) with
// sampler(0)), once `cb` completes; nil when it cannot be made.
inline id<MTLTexture> EncodeDumpCopy(id<MTLDevice> device, id<MTLCommandBuffer> cb, id<MTLTexture> source, uint32_t w,
                                     uint32_t h, id<MTLRenderPipelineState> pipeline, id<MTLSamplerState> sampler,
                                     bool ordered, const void* pipeline_bytes = nullptr, size_t pipeline_bytes_size = 0) {
	if (device == nil || cb == nil || source == nil || pipeline == nil) {
		return nil;
	}
	MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
	                                                                                width:w
	                                                                               height:h
	                                                                            mipmapped:NO];
	desc.usage                 = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
	desc.storageMode           = MTLStorageModeShared;
	id<MTLTexture> small       = [device newTextureWithDescriptor:desc];
	if (small == nil) {
		return nil;
	}
	MTLRenderPassDescriptor* pass        = [MTLRenderPassDescriptor renderPassDescriptor];
	pass.colorAttachments[0].texture     = small;
	pass.colorAttachments[0].loadAction  = MTLLoadActionDontCare;
	pass.colorAttachments[0].storeAction = MTLStoreActionStore;
	id<MTLRenderCommandEncoder> enc      = [cb renderCommandEncoderWithDescriptor:pass];
	if (ordered) {
		Sync::OnRenderEncoderBegin(enc);
	}
	[enc setRenderPipelineState:pipeline];
	if (pipeline_bytes != nullptr) {
		[enc setFragmentBytes:pipeline_bytes length:pipeline_bytes_size atIndex:0];
	}
	[enc setFragmentTexture:source atIndex:0];
	if (sampler != nil) {
		[enc setFragmentSamplerState:sampler atIndex:0];
	}
	[enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
	if (ordered) {
		Sync::OnRenderEncoderEnd(enc);
	}
	[enc endEncoding];
	return small;
}

} // namespace Libs::Graphics::Psm

#endif // __OBJC__

#endif // KYTY_GRAPHICS_PSM_PSM_DUMP_COPY_H_
