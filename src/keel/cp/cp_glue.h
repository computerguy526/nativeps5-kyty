// SPDX-License-Identifier: GPL-2.0-only
// Owner: lead. The seam between cp.cpp (the public Keel::Cp functions) and the front. The front glue (the part that parses a
// submission and drives Back::Execute) registers itself with SetFront() before Keel::Cp::Start; without it Start returns false and
// the process stays on Kyty's command processor (KEEL_CP=1 is then a logged no-op, never a hang).
#ifndef KEEL_CP_GLUE_H_
#define KEEL_CP_GLUE_H_

#include "keel/cp.h"
#include "keel/cp/back.h"
#include "keel/cp/back_ports.h"
#include "keel/cp/sched.h"

namespace Keel::Cp::glue {

// What a slice function can reach. All members are valid for the process lifetime between Start and Shutdown.
struct Runtime {
	back::Back*       back  = nullptr;
	back::EngineCore* core  = nullptr;
	sched::Scheduler* sched = nullptr;
	const Renderer*   renderer = nullptr;
	const Ports*      ports = nullptr;
	const Config*     config = nullptr;
};

struct Front {
	void* ctx = nullptr;
	// Runs a slice of one submission on the recorder thread (parse + back.Execute per op, lockstep answers, suspension).
	sched::SliceResult (*run_slice)(void* ctx, sched::Submission& s, Runtime& rt) = nullptr;
	// Optional: the parser-thread stage (KYTY_CP_SEQ=1). null: the recorder parses directly.
	sched::ParserFn parser     = nullptr;
	void*           parser_ctx = nullptr;
	// Optional (KEEL_CP_WAIT_TRACE=1): dump all queue heads and pending producer packets on ReportStuck.
	void (*dump_stuck)(void* ctx, Runtime& rt, uint64_t wait_addr, uint32_t wait_size) = nullptr;
};

void SetFront(const Front* front) noexcept; // null: none

// The end of a slice, as design 3.2 rule 4 says: a slice that made progress asks the renderer slice_end(idle) through Back::SliceEnd
// (Commit / Hold / Wait). The front glue calls this at the end of every run_slice. Returns the renderer's answer.
FlushAnswer EndSlice(Runtime& rt, bool made_progress) noexcept;
[[nodiscard]] const Front* GetFront() noexcept;

// Test access (cp_glue_test): the live runtime, or null before Start.
[[nodiscard]] Runtime* LiveRuntime() noexcept;

} // namespace Keel::Cp::glue

#endif // KEEL_CP_GLUE_H_
