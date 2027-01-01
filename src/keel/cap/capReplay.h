// SPDX-License-Identifier: GPL-2.0-only
// Headless replay of a capture (capFormat.h) into a GPU library through the KytyGpuApi table, against
// a fake host and a sparse guest memory image mapped at guest + bias. Drives only what came INTO
// the library (init, memory events, submits, faults, exports by raw registers); what the library
// asked of the host is answered by the fake host (query_memory and protect_guest from the replay's
// own range table, call_guest from the recorded answers) and counted.
// Single threaded, in the recorded global order. The library must be able to start without a
// window (a fake renderer, or a headless setting): the replayer does not pump a main queue.
#pragma once

// Provenance: the ABI edge it records is src/hybrid/kytyGpuApi.h (ABI 1.x; becomes keel/abi.h), so this
// module deliberately includes that one Kyty-side header and nothing else of Kyty. The slot trampoline
// follows the pattern of KytyGpuUnboundTrap in hybrid/kytyGpuBridge.cpp (our own code). No code from
// AnyPS5 or other projects; AnyPS5's pad/user-service side is not touched by keelcap.

#include "hybrid/kytyGpuApi.h"
#include "keel/cap/capIo.h"

#include <map>
#include <string>
#include <vector>

namespace Keel::Cap {

struct ReplayOptions {
	std::string app0;             // answer of app0_path ("" = null)
	bool        stop_on_error = false;
	uint64_t    max_records   = 0; // 0 = all
	// Serves the library's run_on_main_thread (fn(arg) on the process main thread; wait != 0 returns
	// after fn ran). Null = the replay has no main queue and answers -1. keelreplay sets it when
	// KEEL_REPLAY_MAIN_QUEUE=1 and then runs the main thread's queue while Replay runs on a worker.
	int (*run_on_main)(void (*fn)(void*), void* arg, int wait) = nullptr;
};

// The main-queue executor keelreplay installs: dispatch_async_f / dispatch_sync_f on the main queue
// (inline when already on the main thread).
int DispatchOnMainQueue(void (*fn)(void*), void* arg, int wait);

struct ReplayStats {
	uint64_t records = 0, by_kind[32] = {};
	uint64_t calls = 0, submits = 0, submit_words = 0, mem_bytes = 0, faults = 0, frames = 0;
	uint64_t mapped_bytes = 0;
	uint64_t calls_skipped = 0;        // all Call records, when KEEL_REPLAY_SKIP_CALLS is set
	uint64_t calls_skipped_submit = 0; // Call records of AgcDriverSubmitDcb/Acb (the Submit records replay them)
	uint64_t submits_unmapped = 0;     // counts-only submits (no words recorded) over memory no earlier record put in the image: skipped
	uint64_t cb_log = 0, cb_add = 0, cb_del = 0, cb_deliver = 0, cb_query = 0, cb_protect = 0,
	         cb_call_guest = 0, cb_call_guest_unknown = 0, cb_exit = 0, cb_main = 0;
	uint64_t mismatches = 0;       // a driven call returned something other than recorded
	bool     truncated = false;
	int      init_result = 0;
	std::vector<std::string> problems; // the first few
	void Problem(const std::string& s) {
		++mismatches;
		if (problems.size() < 16) {
			problems.push_back(s);
		}
	}
};

// KEEL_REPLAY_SKIP_CALLS value: set and neither empty nor "0" skips every Call record.
bool SkipAllCallsFromEnv(const char* v);

// KEEL_REPLAY_ALLOW_CALLS words (comma separated): an export whose name or NID contains one is not skipped.
bool CallAllowed(const char* allow, const std::string& nid, const std::string& fn);

// True for the exports whose Call records duplicate a SubmitDcb/SubmitAcb record.
bool IsDuplicateSubmitExport(const std::string& nid, const std::string& fn);

// 0 = replayed to the end of the capture, nonzero = a problem the stats list.
int Replay(Reader& in, const KytyGpuApi* api, const ReplayOptions& opt, ReplayStats* stats);

// One line per record kind plus totals, for tools.
std::string FormatStats(const ReplayStats& s);

} // namespace Keel::Cap
