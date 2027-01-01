#ifndef KEEL_HOST_SIGNPOST_H_
#define KEEL_HOST_SIGNPOST_H_

// os_signpost markers for Instruments (subsystem "org.nps5.keel", category "host"): present, input relay, key routing.
// Off by default: KEEL_SIGNPOST=1 turns them on (read once). Off costs one predictable branch on a cached bool; on, os_signpost
// itself is a few hundred ns and nothing is recorded unless Instruments / `log stream` is attached. Non-Apple builds: no-ops.

#include <cstdint>
#include <cstdlib>

#if defined(__APPLE__)
#include <os/log.h>
#include <os/signpost.h>
#endif

namespace Keel::Host::Signpost {

inline bool ParseEnabled(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }
inline bool Enabled() {
	static const bool on = ParseEnabled(std::getenv("KEEL_SIGNPOST"));
	return on;
}

#if defined(__APPLE__)
inline os_log_t Log() {
	static os_log_t log = os_log_create("org.nps5.keel", "host");
	return log;
}
// Scoped interval; the name must be a string literal.
#define KEEL_SIGNPOST_INTERVAL(var, name)                                                                      \
	const os_signpost_id_t var##_id = ::Keel::Host::Signpost::Enabled() ? os_signpost_id_generate(::Keel::Host::Signpost::Log()) : OS_SIGNPOST_ID_NULL; \
	if (var##_id != OS_SIGNPOST_ID_NULL) os_signpost_interval_begin(::Keel::Host::Signpost::Log(), var##_id, name); \
	struct var##_End {                                                                                          \
		os_signpost_id_t id;                                                                                    \
		~var##_End() { if (id != OS_SIGNPOST_ID_NULL) os_signpost_interval_end(::Keel::Host::Signpost::Log(), id, name); } \
	} var {var##_id}
#define KEEL_SIGNPOST_EVENT(name)                                                                              \
	do { if (::Keel::Host::Signpost::Enabled()) os_signpost_event_emit(::Keel::Host::Signpost::Log(), OS_SIGNPOST_ID_EXCLUSIVE, name); } while (0)
#else
#define KEEL_SIGNPOST_INTERVAL(var, name) struct var##_Dummy {} var
#define KEEL_SIGNPOST_EVENT(name) do {} while (0)
#endif

} // namespace Keel::Host::Signpost

#endif
