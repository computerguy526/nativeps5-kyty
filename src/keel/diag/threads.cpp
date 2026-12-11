// SPDX-License-Identifier: GPL-2.0-only
#include "keel/threads.h"

#include "keel/cfg.h"

#include <atomic>
#include <cctype>
#include <cstdio>
#include <mutex>
#include <cstdlib>
#include <cstring>

#if defined(__APPLE__)
#include <pthread.h>
#include <CoreAudio/CoreAudio.h>
#include <mach/mach_time.h>
#include <pthread/qos.h>
#include <os/workgroup.h>
#include <os/workgroup_interval.h>
#endif

namespace Keel::Threads {

namespace {

// Defaults = what the code does today (design 2.7): src/common/threads.cpp 203 (level 2 interactive, 1 initiated), recomp
// ps4_threading.c 322 (main interactive, workers initiated), psm_sync.mm 274/298 and psm_stage.h 131 (interactive),
// psm_jobs.h 212 (initiated, utility for spare work), limiter.cpp 89 (background).
constexpr RoleInfo kRoles[] = {
    {Role::GuestMain, "guest-main", Qos::UserInteractive, false, "P", "recomp ps4_threading.c nps5_guest_thread_qos"},
    {Role::GuestWorker, "guest-worker", Qos::UserInitiated, false, "P", "recomp ps4_threading.c nps5_guest_thread_qos"},
    {Role::AgcCaller, "agc-caller", Qos::Unspecified, false, "P", "the calling guest thread"},
    {Role::Parser, "parser", Qos::UserInitiated, true, "P", "threads.cpp RaiseCurrentThreadPriorityLevel(1)"},
    {Role::Recorder1, "recorder1", Qos::UserInteractive, true, "P", "threads.cpp RaiseCurrentThreadPriorityLevel(2)"},
    {Role::Recorder2, "recorder2", Qos::UserInteractive, true, "P", "psm_stage.h"},
    {Role::Completion, "completion", Qos::UserInteractive, true, "P", "psm_sync.mm"},
    {Role::HostMain, "host-main", Qos::Unspecified, false, "P", "the process main thread, runtime serves the main queue"},
    {Role::Compile, "compile", Qos::Utility, true, "E", "psm_jobs.h spare work, shaderPrecompile.cpp"},
    {Role::Io, "io", Qos::Utility, true, "E", "pipelineCache.cpp / program cache I/O at utility"},
    {Role::Diag, "diag", Qos::Background, true, "E", "limiter.cpp, pipelineCache.cpp background threads"},
};
static_assert(sizeof(kRoles) / sizeof(kRoles[0]) == static_cast<size_t>(Role::Count), "one row per role");

const char* Env(const char* name) {
	return std::getenv(name);
}

} // namespace

const RoleInfo& Info(Role role) noexcept {
	return kRoles[static_cast<size_t>(role)];
}

const char* QosName(Qos qos) noexcept {
	switch (qos) {
		case Qos::Unspecified: return "default";
		case Qos::Background: return "background";
		case Qos::Utility: return "utility";
		case Qos::UserInitiated: return "initiated";
		case Qos::UserInteractive: return "interactive";
	}
	return "default";
}

Qos ParseQos(std::string_view text, Qos def) noexcept {
	if (text == "background") return Qos::Background;
	if (text == "utility") return Qos::Utility;
	if (text == "initiated") return Qos::UserInitiated;
	if (text == "interactive") return Qos::UserInteractive;
	if (text == "default") return Qos::Unspecified;
	return def;
}

Qos Policy(Role role, Getter get) {
	if (get == nullptr) {
		get = Env;
	}
	if (const char* k = get("NPS5_THREAD_QOS"); k != nullptr && std::strcmp(k, "0") == 0) {
		return Qos::Unspecified;
	}
	std::string word = "KEEL_QOS_";
	for (const char* p = Info(role).name; *p != 0; p++) {
		word += *p == '-' ? '_' : static_cast<char>(std::toupper(static_cast<unsigned char>(*p)));
	}
	if (const char* v = get(word.c_str()); v != nullptr && *v != 0) {
		return ParseQos(v, Info(role).qos);
	}
	return Info(role).qos;
}


namespace {

KEEL_CFG(KEEL_QOS_ROLES, Bool, "0", "1: the thread-role table drives QoS classes and the frame workgroup (default 0: nothing here touches a thread)");
KEEL_CFG(KEEL_QOS_WORKGROUP, Str, "1", "with KEEL_QOS_ROLES=1: 1 the frame roles join the host-provided workgroup, 0 QoS only, audio (experiment) the audio device workgroup");

#if defined(__APPLE__)
std::atomic<void*>          g_frame_wg {nullptr};
std::atomic<const WorkgroupOps*> g_ops {nullptr};
struct alignas(8) Token { char bytes[64]; };
thread_local Token t_token;
thread_local void* t_joined       = nullptr;
thread_local const WorkgroupOps* t_ops = nullptr; // the ops the join used, so the leave matches it

int RealJoin(void* wg, void* token) {
	return os_workgroup_join(static_cast<os_workgroup_t>(wg), static_cast<os_workgroup_join_token_t>(token));
}
void RealLeave(void* wg, void* token) {
	os_workgroup_leave(static_cast<os_workgroup_t>(wg), static_cast<os_workgroup_join_token_t>(token));
}
const WorkgroupOps kReal = {RealJoin, RealLeave};
static_assert(sizeof(os_workgroup_join_token_s) <= sizeof(Token));

qos_class_t ToApple(Qos q) {
	switch (q) {
		case Qos::Background: return QOS_CLASS_BACKGROUND;
		case Qos::Utility: return QOS_CLASS_UTILITY;
		case Qos::UserInitiated: return QOS_CLASS_USER_INITIATED;
		case Qos::UserInteractive: return QOS_CLASS_USER_INTERACTIVE;
		case Qos::Unspecified: break;
	}
	return QOS_CLASS_DEFAULT;
}
#endif

bool On(const char* word, Getter get, bool def) {
	const char* v = (get != nullptr ? get : Env)(word);
	return v == nullptr || *v == 0 ? def : Cfg::ParseBool(v, def);
}

} // namespace

namespace {
std::atomic<void (*)(const std::string&)> g_role_log {nullptr};
std::atomic<uint32_t>                     g_role_logged {0}; // one bit per role
const char* Long(Qos q) {
	switch (q) {
		case Qos::Background: return "background";
		case Qos::Utility: return "utility";
		case Qos::UserInitiated: return "user-initiated";
		case Qos::UserInteractive: return "user-interactive";
		case Qos::Unspecified: break;
	}
	return "default";
}
void LogRoleOnce(Role role, Qos wanted, Qos was, bool qos_set, bool joined, bool tried_join, WorkgroupMode mode, bool have_wg) {
	const uint32_t bit = 1u << static_cast<unsigned>(role);
	if ((g_role_logged.fetch_or(bit) & bit) != 0) {
		return;
	}
	const char* wg = mode == WorkgroupMode::Off ? "off" : joined ? "joined" : tried_join ? "failed" : have_wg ? "not for this role" : "none";
	std::string line = std::string("[keel-qos] ") + Info(role).name + ": " + (qos_set ? std::string(Long(wanted)) + " (was " + Long(was) + ")" : std::string("unchanged (") + Long(was) + ")") + ", workgroup " + wg + "\n";
	if (auto* fn = g_role_log.load()) {
		fn(line);
	} else {
		std::fwrite(line.data(), 1, line.size(), stderr);
	}
}
} // namespace

void SetRoleLog(void (*log)(const std::string& line)) {
	g_role_log.store(log);
	g_role_logged.store(0);
}

WorkgroupMode WorkgroupModeOf(Getter get) {
	const char* v = (get != nullptr ? get : Env)("KEEL_QOS_WORKGROUP");
	if (v == nullptr || *v == 0) return WorkgroupMode::Host;
	if (std::strcmp(v, "audio") == 0) return WorkgroupMode::Audio;
	return Cfg::ParseBool(v, true) ? WorkgroupMode::Host : WorkgroupMode::Off;
}

bool RolesEnabled(Getter get) {
	return On("KEEL_QOS_ROLES", get, false);
}

bool JoinsFrameWorkgroup(Role role) noexcept {
	return role == Role::Recorder1 || role == Role::Recorder2 || role == Role::Completion || role == Role::Parser;
}

Applied ApplyRole(Role role, const char* thread_name, Getter get) {
	Applied out;
	if (!RolesEnabled(get)) {
		return out; // the switch off changes nothing: no QoS call, no join, no name
	}
	out.enabled = true;
	out.wanted  = Policy(role, get);
#if defined(__APPLE__)
	if (thread_name != nullptr) {
		pthread_setname_np(thread_name);
	}
	const Qos was = CurrentQos();
	if (Info(role).applied && out.wanted != Qos::Unspecified) {
		out.qos = pthread_set_qos_class_self_np(ToApple(out.wanted), 0) == 0;
	}
	if (Info(role).applied && JoinsFrameWorkgroup(role) && WorkgroupModeOf(get) != WorkgroupMode::Off && t_joined == nullptr &&
	    out.wanted != Qos::Unspecified) { // NPS5_THREAD_QOS=0 makes every role Unspecified: no join either
		void* wg = g_frame_wg.load(std::memory_order_acquire);
		if (wg == nullptr && WorkgroupModeOf(get) == WorkgroupMode::Audio) {
			static void* const audio = AudioDeviceWorkgroup(); // looked up once
			wg = audio;
		}
		const WorkgroupOps* ops = g_ops.load(std::memory_order_acquire);
		if (ops == nullptr) ops = &kReal;
		if (wg != nullptr && ops->join(wg, &t_token) == 0) {
			t_joined   = wg;
			t_ops      = ops;
			out.joined = true;
		}
	}
	LogRoleOnce(role, out.wanted, was, out.qos, out.joined, JoinsFrameWorkgroup(role) && Info(role).applied && out.wanted != Qos::Unspecified && WorkgroupModeOf(get) != WorkgroupMode::Off && (g_frame_wg.load() != nullptr || WorkgroupModeOf(get) == WorkgroupMode::Audio),
	            WorkgroupModeOf(get), g_frame_wg.load() != nullptr);
#else
	(void)thread_name;
#endif
	return out;
}

bool Apply(Role role, const char* thread_name) {
	return ApplyRole(role, thread_name).qos;
}

Qos CurrentQos() {
#if defined(__APPLE__)
	qos_class_t cls = QOS_CLASS_UNSPECIFIED;
	int         rel = 0;
	if (pthread_get_qos_class_np(pthread_self(), &cls, &rel) == 0) {
		switch (cls) {
			case QOS_CLASS_BACKGROUND: return Qos::Background;
			case QOS_CLASS_UTILITY: return Qos::Utility;
			case QOS_CLASS_USER_INITIATED: return Qos::UserInitiated;
			case QOS_CLASS_USER_INTERACTIVE: return Qos::UserInteractive;
			default: break;
		}
	}
#endif
	return Qos::Unspecified;
}

bool LeaveWorkgroup() {
#if defined(__APPLE__)
	if (t_joined == nullptr) {
		return false;
	}
	t_ops->leave(t_joined, &t_token);
	t_joined = nullptr;
	t_ops    = nullptr;
	return true;
#else
	return false;
#endif
}

void SetFrameWorkgroup(void* wg) {
#if defined(__APPLE__)
	g_frame_wg.store(wg, std::memory_order_release);
#else
	(void)wg;
#endif
}

bool HasFrameWorkgroup() {
#if defined(__APPLE__)
	return g_frame_wg.load(std::memory_order_acquire) != nullptr;
#else
	return false;
#endif
}

void SetWorkgroupOps(const WorkgroupOps* ops) {
#if defined(__APPLE__)
	g_ops.store(ops, std::memory_order_release);
#else
	(void)ops;
#endif
}

void* AudioDeviceWorkgroup() {
#if defined(__APPLE__)
	AudioObjectPropertyAddress addr = {kAudioHardwarePropertyDefaultOutputDevice, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
	AudioDeviceID dev = kAudioObjectUnknown;
	UInt32        size = sizeof(dev);
	if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &addr, 0, nullptr, &size, &dev) != noErr || dev == kAudioObjectUnknown) {
		return nullptr;
	}
	AudioObjectPropertyAddress wa = {kAudioDevicePropertyIOThreadOSWorkgroup, kAudioObjectPropertyScopeGlobal, kAudioObjectPropertyElementMain};
	os_workgroup_t wg = nullptr;
	size = sizeof(wg);
	if (AudioObjectGetPropertyData(dev, &wa, 0, nullptr, &size, &wg) != noErr) {
		return nullptr;
	}
	return wg;
#else
	return nullptr;
#endif
}

std::string Describe(Getter get) {
	std::string out;
	for (const auto& r: kRoles) {
		out += out.empty() ? "" : " ";
		out += r.name;
		out += "=";
		out += QosName(Policy(r.role, get));
	}
	return out;
}

} // namespace Keel::Threads
