// SPDX-License-Identifier: GPL-2.0-only
#include "keel/agc/shadow.h"

#include <atomic>
#include <cstdio>

namespace Keel::Agc::Shadow {

namespace {
std::atomic<uint64_t> g_calls {0}, g_mismatches {0}, g_skipped {0};
}

Counts GetCounts() {
	return {g_calls.load(), g_mismatches.load(), g_skipped.load()};
}

void ResetCounts() {
	g_calls = 0;
	g_mismatches = 0;
	g_skipped = 0;
}

void NoteCall() {
	g_calls.fetch_add(1, std::memory_order_relaxed);
}

void NoteSkipped() {
	g_skipped.fetch_add(1, std::memory_order_relaxed);
}

void Report(const char* what, uint64_t detail) {
	const auto n = g_mismatches.fetch_add(1, std::memory_order_relaxed);
	if (n < 8) {
		std::fprintf(stderr, "keel_agc shadow: %s (%llu)\n", what, static_cast<unsigned long long>(detail));
	}
}

} // namespace Keel::Agc::Shadow
