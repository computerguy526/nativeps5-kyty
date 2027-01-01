// psm: NPS5_PSM_QOS_RT=1 (default off) registers psm's own feeding threads (the draw stage, the ahead thread of
// NPS5_PSM_THREADS=3, the completion runner and the MTLSharedEvent thread) in Kyty's Mach time-constraint governor
// (common/threadQos.h, NPS5_QOS_GPU=rt), which until now held the command-processor threads only. Without
// NPS5_QOS_GPU=rt the word does nothing: the threads keep QOS_CLASS_USER_INTERACTIVE as before. NPS5_QOS_GPU_PSM=0 takes
// the group out again. The task role is not touched (D78: forcing it was worse). Pure decision: tests/psm/psm_qos_test.cpp.
#ifndef KYTY_GRAPHICS_PSM_PSM_QOS_H_
#define KYTY_GRAPHICS_PSM_PSM_QOS_H_

#include "common/threadQos.h"

#include <cstdlib>
#include <cstring>

namespace Libs::Graphics::Psm::Qos {

// Whether a psm thread joins the governor: the word is "1" and the governor runs in rt mode (2).
[[nodiscard]] inline bool ShouldRegister(const char* word, int governor_mode) {
	return word != nullptr && std::strcmp(word, "1") == 0 && governor_mode == 2;
}

// On the thread itself, at its start (after its own QoS class is set).
inline void RegisterThread(const char* name) {
	static const bool on = ShouldRegister(std::getenv("NPS5_PSM_QOS_RT"), ThreadQos::Mode());
	if (on) {
		ThreadQos::Register(ThreadQos::Group::Psm, name);
	}
}

} // namespace Libs::Graphics::Psm::Qos

#endif // KYTY_GRAPHICS_PSM_PSM_QOS_H_
