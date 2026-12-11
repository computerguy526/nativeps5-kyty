// SPDX-License-Identifier: GPL-2.0-only
#include "keel/threads.h"

#include <cctype>
#include <cstdlib>
#include <cstring>

#if defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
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

bool Apply(Role role, const char* thread_name) {
	const Qos qos = Policy(role);
	bool      did = false;
#if defined(__APPLE__)
	if (thread_name != nullptr) {
		pthread_setname_np(thread_name);
	}
	if (Info(role).applied && qos != Qos::Unspecified) {
		qos_class_t cls = QOS_CLASS_DEFAULT;
		switch (qos) {
			case Qos::Background: cls = QOS_CLASS_BACKGROUND; break;
			case Qos::Utility: cls = QOS_CLASS_UTILITY; break;
			case Qos::UserInitiated: cls = QOS_CLASS_USER_INITIATED; break;
			case Qos::UserInteractive: cls = QOS_CLASS_USER_INTERACTIVE; break;
			case Qos::Unspecified: break;
		}
		did = pthread_set_qos_class_self_np(cls, 0) == 0;
	}
#else
	(void)thread_name;
#endif
	return did;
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
