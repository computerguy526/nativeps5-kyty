// SPDX-License-Identifier: GPL-2.0-only
// Keel thread-role table (design section 2.7): one place that says which thread runs at which QoS, so core placement and
// os_workgroup experiments change one table instead of five files. The defaults are today's behaviour; a change is a switch.
//
// The table is data plus one pure function (Policy); Apply() uses it on macOS and does nothing elsewhere. Roles whose
// threads the runtime makes (guest main / workers) are listed for completeness and are never applied from here.
#ifndef KEEL_THREADS_H_
#define KEEL_THREADS_H_

#include <cstdint>
#include <string>
#include <string_view>

namespace Keel::Threads {

enum class Role : uint8_t {
	GuestMain,   // the runtime's guest main thread
	GuestWorker, // guest pthreads made by ps4_threading.c
	AgcCaller,   // whichever guest thread calls an AGC export (not a thread of ours)
	Parser,      // CP front thread (FrontMode::Thread)
	Recorder1,   // the CP / GPU thread
	Recorder2,   // psm's second recording thread (NPS5_PSM_THREADS=2)
	Completion,  // psm_sync completion runner
	HostMain,    // the process main thread: window and event pump
	Compile,     // shader compile, prepare, cache I/O pools
	Diag,        // watchdog, statistics, live-switch poll, flight-recorder monitor
	Count
};

// The macOS classes by name; Unspecified: leave the thread as it is.
enum class Qos : uint8_t { Unspecified, Background, Utility, UserInitiated, UserInteractive };

struct RoleInfo {
	Role        role;
	const char* name;     // stable text: log lines and the NPS5_QOS_<ROLE> words
	Qos         qos;      // default class
	bool        applied;  // false: the thread is made elsewhere (runtime, caller); the row documents it
	const char* core;     // "P", "E", "any": where it should sit (documentation; placement is cpuPlacement's)
	const char* source;   // where the default comes from today
};

[[nodiscard]] const RoleInfo& Info(Role role) noexcept;
[[nodiscard]] const char*     QosName(Qos qos) noexcept;
[[nodiscard]] Qos             ParseQos(std::string_view text, Qos def) noexcept; // background|utility|initiated|interactive|default

// The class a role gets: its default, unless NPS5_THREAD_QOS=0 (kill switch: Unspecified for everything) or
// KEEL_QOS_<ROLE NAME UPPER>=<class> names another. get: environment reader (null: std::getenv).
using Getter = const char* (*)(const char*);
[[nodiscard]] Qos Policy(Role role, Getter get = nullptr);

// Sets the calling thread's class from Policy(role) and names it; true when something was set. macOS only.
bool Apply(Role role, const char* thread_name = nullptr);

// "role=qos" per row, one line, for the start-up log.
[[nodiscard]] std::string Describe(Getter get = nullptr);

} // namespace Keel::Threads

#endif // KEEL_THREADS_H_
