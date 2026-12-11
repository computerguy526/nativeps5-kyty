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
	Compile,     // shader compile, prepare pools
	Io,          // file and cache I/O (pipeline list, program cache, package reads)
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

// KEEL_QOS_ROLES=1 (default 0): the table drives Apple's mechanisms. With 0 nothing here touches a thread: no QoS call, no
// workgroup join, not even a name (so the switch off changes nothing). With 1:
//   * the calling thread's QoS class becomes Policy(role) (pthread_set_qos_class_self_np; Unspecified leaves it);
//   * the roles that work to the frame (Recorder1, Recorder2, Completion, Parser) join the frame workgroup, unless
//     KEEL_QOS_WORKGROUP=0. macOS has no public call that makes a workgroup, so the frame workgroup is the one the host hands
//     over (the display's, from the presentation layer) with SetFrameWorkgroup(); without one nothing is joined. The audio
//     device's workgroup (AudioDeviceWorkgroup()) is for audio threads only and is never joined by a frame role.
[[nodiscard]] bool RolesEnabled(Getter get = nullptr);

struct Applied {
	bool enabled = false;    // the switch was on
	bool qos     = false;    // a QoS class was set
	bool joined  = false;    // a workgroup was joined
	Qos  wanted  = Qos::Unspecified;
};
// Applies the role to the calling thread (macOS; elsewhere only the policy part is reported). thread_name: names the thread.
Applied ApplyRole(Role role, const char* thread_name = nullptr, Getter get = nullptr);
// The old form: true when a QoS class was set.
bool Apply(Role role, const char* thread_name = nullptr);
// The calling thread's current QoS class (Unspecified: default class or unknown).
[[nodiscard]] Qos CurrentQos();
// Leaves the workgroup the calling thread joined through ApplyRole (a thread must leave before it exits); false: none joined.
bool LeaveWorkgroup();
// True when the role joins the frame workgroup.
[[nodiscard]] bool JoinsFrameWorkgroup(Role role) noexcept;
// Hands over the workgroup the frame threads belong to (an os_workgroup_t, not owned: the host keeps it alive); null: none.
void SetFrameWorkgroup(void* os_workgroup);
[[nodiscard]] bool HasFrameWorkgroup();
// The default output device's IO workgroup (CoreAudio kAudioDevicePropertyIOThreadOSWorkgroup) as an os_workgroup_t, or null
// when there is no device or no such property. For audio threads; not retained here.
[[nodiscard]] void* AudioDeviceWorkgroup();

// KEEL_QOS_WORKGROUP: Off ("0"), Host (default: the workgroup the host handed over) or Audio ("audio", experimental: the default
// output device's IO workgroup, for the A/B only; its deadlines are the audio period's, so it is not a default).
enum class WorkgroupMode : uint8_t { Off, Host, Audio };
[[nodiscard]] WorkgroupMode WorkgroupModeOf(Getter get = nullptr);

// The first time a role is applied in the process one line says so, so a log proves the switch took effect:
//   [keel-qos] recorder1: user-interactive (was user-initiated), workgroup joined
// (workgroup none | joined | failed | off). log: where it goes (null: stderr).
void SetRoleLog(void (*log)(const std::string& line));

// The join and leave calls, replaceable so tests can count them on synthetic workgroups (null ops: the system's).
struct WorkgroupOps {
	int (*join)(void* workgroup, void* token)  = nullptr; // 0: joined
	void (*leave)(void* workgroup, void* token) = nullptr;
};
void SetWorkgroupOps(const WorkgroupOps* ops);

// "role=qos" per row, one line, for the start-up log.
[[nodiscard]] std::string Describe(Getter get = nullptr);

} // namespace Keel::Threads

#endif // KEEL_THREADS_H_
