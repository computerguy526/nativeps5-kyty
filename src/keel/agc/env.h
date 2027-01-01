// SPDX-License-Identifier: GPL-2.0-only
#ifndef KEEL_AGC_ENV_H_
#define KEEL_AGC_ENV_H_

// What the AGC functions need from the process around them, as a table the host of the library
// fills at start (the bridge does it from KEEL_AGC=1) and tests fill with fakes. Every field has a
// default that behaves like a bare process: errors to stderr, fatal errors abort, not trinity mode.

#include <cstdint>

namespace Keel::Agc {

struct Env {
	// sceAgcGetIsTrinityMode: the title's param.sfo says it runs in the enhanced mode.
	bool (*trinity_mode)() = nullptr;
	// A flip packet was written (the low-latency pacer counts them).
	void (*note_flip_packet)() = nullptr;
	// Bytes in use of a command buffer after an allocation (diagnostic watermark); may be null.
	void (*on_allocate)(const void* bottom, const void* top, const void* cursor_up,
	                    const void* cursor_down, uint32_t reserved_dw) = nullptr;
	// A guest function is called through the host (a command buffer's grow callback). Null: direct.
	uint64_t (*call_guest)(uint64_t function, uint64_t a0, uint64_t a1, uint64_t a2) = nullptr;
	// sceAgcInit ran with this register-defaults version (the host tells the command processor).
	void (*on_agc_init)(uint32_t version) = nullptr;
	// The host runtime owns guest memory (tables handed to the game are built there).
	bool (*hosted_active)() = nullptr;
	// Text for an error the library recovers from (printf format).
	void (*error)(const char* text) = nullptr;
	// An argument the library does not accept (Kyty: EXIT_NOT_IMPLEMENTED). Must not return.
	void (*fatal)(const char* expression, const char* file, int line) = nullptr;

	static Env& Get();                       // the active table, defaults filled in
	static void Set(const Env& env);         // call before the first export runs
	static void Reset();                     // back to the defaults (tests)

	static void Error(const char* format, ...) __attribute__((format(printf, 1, 2)));
	[[noreturn]] static void Fatal(const char* expression, const char* file, int line);
};

} // namespace Keel::Agc

#endif /* KEEL_AGC_ENV_H_ */
