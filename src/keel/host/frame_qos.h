#ifndef KEEL_HOST_FRAME_QOS_H_
#define KEEL_HOST_FRAME_QOS_H_

#include <cstdlib>
#include <cstring>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

namespace Keel::Host {

enum class FrameThread { CommandProcessor, Render, Pad, PadInput, Audio, Loader };

// Only call at entry to an owned thread. GCD queues have their own QoS.
inline void ApplyFrameQos(FrameThread role) {
#if defined(__APPLE__)
	// The dedicated input worker exists only with KEEL_PAD_THREAD=1 and
	// always runs user-interactive. Leave all existing threads alone by default.
	if (role != FrameThread::PadInput) {
		const char* value = std::getenv("KEEL_QOS_TABLE");
		if (!value || std::strcmp(value, "1") != 0) return;
	}

	switch (role) {
		case FrameThread::CommandProcessor:
		case FrameThread::Render:
		case FrameThread::PadInput:
		case FrameThread::Pad:
			(void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
			break;
		case FrameThread::Loader:
			(void)pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
			break;
		case FrameThread::Audio: break;
	}
#else
	(void)role;
#endif
}

} // namespace Keel::Host

#endif
