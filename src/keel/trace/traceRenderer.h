// SPDX-License-Identifier: GPL-2.0-only
// Wraps a Keel::Renderer (keel/render.h, design section 2.3; owned by the integrator) so that every
// call is digested (digest.h) and forwarded. Process-global because the table has no user pointer.
// Compiled only where keel/render.h exists (__has_include); until then the digest itself
// (digest.h) is usable on its own and tested through tests/keel/stand_in.
#pragma once

#if __has_include("keel/render.h")
#include "keel/render.h"
#include "keel/trace/digest.h"

namespace Keel::Trace {

// Which call classes enter the digest. The defaults are the deterministic ones.
struct TraceOptions {
	bool stream_control = false; // flush / wait / hold: timing dependent in practice
	bool regs           = true;  // hash the register file (needs regs_hash)
	// Hashes the register state at a draw; the integrator's psm_keel supplies it for the real
	// Keel::Regs (the type is a bundle of references, so raw bytes are not meaningful).
	void (*regs_hash)(const Keel::Regs&, uint64_t* out_hash, uint64_t* out_n) = nullptr;
};

// Returns a renderer that forwards to `inner` and digests into `d`. Replaces any earlier wrapper.
const Keel::Renderer* WrapRenderer(const Keel::Renderer* inner, Digest* d,
                                   const TraceOptions& opt = {});
void UnwrapRenderer();

} // namespace Keel::Trace
#endif
