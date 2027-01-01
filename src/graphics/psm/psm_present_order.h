#ifndef KYTY_GRAPHICS_PSM_PSM_PRESENT_ORDER_H_
#define KYTY_GRAPHICS_PSM_PSM_PRESENT_ORDER_H_

// psm: NPS5_PSM_PRESENT_AFTER_FRAME=1 (off by default). The present's command buffer starts on the GPU only once the
// frame's last command buffer has completed: a shared event signalled at the end of the one and waited for at the start
// of the other. The CPU does not wait. Rayman (PPSA34056, rayflick6 12-13): without it, one of the two display buffers
// was shown before the frame's kernel had written it, in 587 of 1500 frames (the buffer's picture of two frames before,
// or black where nothing had been written yet). The psmsync fence chain before the present pass did not order that
// write. With it, 0 of 1160. tests/psm/psm_sync_test.mm a_present_after_the_frame_shows_what_the_frame_wrote.

#ifdef __OBJC__
#import <Metal/Metal.h>

#include <cstdint>

namespace Libs::Graphics::Psm {

class FrameGate {
public:
	// device nil: off (both calls do nothing).
	explicit FrameGate(id<MTLDevice> device) : m_event(device != nil ? [device newSharedEvent] : nil) {}

	[[nodiscard]] bool On() const { return m_event != nil; }
	// At the end of the frame's last command buffer, before it is committed.
	void FrameEnd(id<MTLCommandBuffer> frame) {
		if (m_event != nil && frame != nil) {
			[frame encodeSignalEvent:m_event value:++m_value];
		}
	}
	// At the start of the present's command buffer, before its first encoder.
	void PresentStart(id<MTLCommandBuffer> present) {
		if (m_event != nil && present != nil && m_value != 0) {
			[present encodeWaitForEvent:m_event value:m_value];
		}
	}
	[[nodiscard]] uint64_t Value() const { return m_value; }

private:
	id<MTLSharedEvent> m_event = nil;
	uint64_t           m_value = 0;
};

} // namespace Libs::Graphics::Psm

#endif // __OBJC__

#endif // KYTY_GRAPHICS_PSM_PSM_PRESENT_ORDER_H_
