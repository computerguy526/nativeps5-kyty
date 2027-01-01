// SPDX-License-Identifier: GPL-2.0-only
// KEEL_CP_HOST_THREADS: what a host gives keel_cp's own threads when they start (a RoleApplier, keel/cp/cp_threads.h). Kyty's
// command-processor threads give themselves, first thing (GuestGpu::ThreadRun, Sequencer::Run): the host priority
// (common/threads.cpp RaiseCurrentThreadPriority: KYTY_CP_PRIORITY and the ThreadQos registration that NPS5_QOS_GPU's governor
// acts on), the KEEL_QOS_ROLES role, then the CPU placement (KYTY_CPU_RESERVE). Without it keel:cp-rec, the thread that prepares
// every draw, runs on the default policy. Pure: the host fills the ops (libs/agc.cpp), tests fake them.
#ifndef KEEL_CP_HOST_THREADS_H_
#define KEEL_CP_HOST_THREADS_H_

#include "keel/threads.h"

namespace Keel::Cp {

struct HostThreadOps {
	void (*raise_priority)() = nullptr;                                     // Kyty: Common::RaiseCurrentThreadPriority
	void (*apply_role)(Keel::Threads::Role, const char* name) = nullptr;    // Keel::Threads::ApplyRole (KEEL_QOS_ROLES)
	void (*place_cp)() = nullptr;                                           // Kyty: PlaceCurrentThread(ThreadRole::Cp)
	void (*place_parser)() = nullptr;                                       // Kyty: PlaceCurrentThreadSequencer
};

// The calling thread is keel_cp's `role` thread: the steps in Kyty's order. Only the parser and the recorder are CP threads; any
// other role gets the role table alone. Null ops are skipped.
inline void ApplyHostThread(const HostThreadOps& ops, Keel::Threads::Role role, const char* name) {
	const bool parser = role == Keel::Threads::Role::Parser, recorder = role == Keel::Threads::Role::Recorder1;
	if ((parser || recorder) && ops.raise_priority != nullptr) ops.raise_priority();
	if (ops.apply_role != nullptr) ops.apply_role(role, name);
	if (recorder && ops.place_cp != nullptr) ops.place_cp();
	if (parser && ops.place_parser != nullptr) ops.place_parser();
}

} // namespace Keel::Cp

#endif // KEEL_CP_HOST_THREADS_H_
