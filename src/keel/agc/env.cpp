// SPDX-License-Identifier: GPL-2.0-only
#include "keel/agc/env.h"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>

namespace Keel::Agc {

namespace {

bool DefaultHosted() {
	return false;
}

void DefaultOnInit(uint32_t) {}

bool DefaultTrinity() {
	return false;
}

void DefaultNoteFlip() {}

void DefaultError(const char* text) {
	std::fputs(text, stderr);
}

void DefaultFatal(const char* expression, const char* file, int line) {
	std::fprintf(stderr, "keel_agc: unsupported argument: %s (%s:%d)\n", expression, file, line);
	std::abort();
}

Env MakeDefault() {
	Env env;
	env.trinity_mode      = DefaultTrinity;
	env.note_flip_packet  = DefaultNoteFlip;
	env.error             = DefaultError;
	env.fatal             = DefaultFatal;
	return env;
}

Env g_env = MakeDefault();

} // namespace

Env& Env::Get() {
	return g_env;
}

void Env::Set(const Env& env) {
	const Env defaults = MakeDefault();
	g_env = env;
	if (g_env.trinity_mode == nullptr) g_env.trinity_mode = defaults.trinity_mode;
	if (g_env.note_flip_packet == nullptr) g_env.note_flip_packet = defaults.note_flip_packet;
	if (g_env.on_agc_init == nullptr) g_env.on_agc_init = defaults.on_agc_init;
	if (g_env.hosted_active == nullptr) g_env.hosted_active = defaults.hosted_active;
	if (g_env.error == nullptr) g_env.error = defaults.error;
	if (g_env.fatal == nullptr) g_env.fatal = defaults.fatal;
}

void Env::Reset() {
	g_env = MakeDefault();
}

void Env::Error(const char* format, ...) {
	char    text[512];
	va_list args;
	va_start(args, format);
	std::vsnprintf(text, sizeof(text), format, args);
	va_end(args);
	g_env.error(text);
}

void Env::Fatal(const char* expression, const char* file, int line) {
	g_env.fatal(expression, file, line);
	std::abort();
}

} // namespace Keel::Agc
