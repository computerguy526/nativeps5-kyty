#ifndef KYTY_GRAPHICS_PSM_GPUTIME_HOOKS_H_
#define KYTY_GRAPHICS_PSM_GPUTIME_HOOKS_H_

// psm: how encoders made outside psm_device.mm (the scaler's) join a GPU-time capture (psm_gputime.h). The device
// sets the hooks while a capture frame is open; without them (the default, and in the scaler's own tests) these
// are the plain Metal calls.

#import <Metal/Metal.h>

namespace Libs::Graphics::Psm::GpuTime {

struct Hooks {
	// Gives a sample pair to the encoder about to be made (label: its name in the report).
	void (*render)(MTLRenderPassDescriptor* descriptor, const char* label) = nullptr;
	id<MTLComputeCommandEncoder> (*compute)(id<MTLCommandBuffer> cb, MTLDispatchType type, const char* label) = nullptr;
	id<MTLBlitCommandEncoder> (*blit)(id<MTLCommandBuffer> cb, const char* label) = nullptr;
	// Work encoded without an encoder of ours (MetalFX): named in the gap before the next encoder.
	void (*note)(const char* what) = nullptr;
	// A dispatch of the program with this hash was encoded (groups: its thread groups).
	void (*dispatch)(uint64_t hash, uint64_t groups) = nullptr;
	// The newest encoder of the capture got a new name (a draw in an encoder of its own).
	void (*relabel)(const char* label) = nullptr;
};
inline Hooks& TheHooks() {
	static Hooks hooks;
	return hooks;
}

inline id<MTLRenderCommandEncoder> TsRender(id<MTLCommandBuffer> cb, MTLRenderPassDescriptor* d, const char* label) {
	auto& h = TheHooks();
	if (h.render != nullptr) {
		h.render(d, label);
	}
	id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:d];
	if (h.render != nullptr) {
		d.sampleBufferAttachments[0].sampleBuffer = nil; // a reused descriptor samples nothing later
	}
	return e;
}
inline id<MTLComputeCommandEncoder> TsCompute(id<MTLCommandBuffer> cb, const char* label,
                                              MTLDispatchType type = MTLDispatchTypeSerial) {
	auto& h = TheHooks();
	if (h.compute != nullptr) {
		return h.compute(cb, type, label);
	}
	return type == MTLDispatchTypeSerial ? [cb computeCommandEncoder] : [cb computeCommandEncoderWithDispatchType:type];
}
inline id<MTLBlitCommandEncoder> TsBlit(id<MTLCommandBuffer> cb, const char* label) {
	auto& h = TheHooks();
	return h.blit != nullptr ? h.blit(cb, label) : [cb blitCommandEncoder];
}
inline void TsNote(const char* what) {
	auto& h = TheHooks();
	if (h.note != nullptr) {
		h.note(what);
	}
}

inline void TsDispatch(uint64_t hash, uint64_t groups) {
	auto& h = TheHooks();
	if (h.dispatch != nullptr) {
		h.dispatch(hash, groups);
	}
}

} // namespace Libs::Graphics::Psm::GpuTime

#endif // KYTY_GRAPHICS_PSM_GPUTIME_HOOKS_H_
