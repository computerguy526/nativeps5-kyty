// SPDX-License-Identifier: GPL-2.0-only
// keel_cp replay parity rig (part back, design 6 offline half). Installed inside the GPU library when KEEL_RIG=1: a fake renderer
// that completes ticks on a script, wrapped by keel/trace so every recording-thread call is digested per frame, plus a digesting
// wrapper over the CP ports. keelreplay then drives the library with KEEL_CP=0 and KEEL_CP=1 (and each of the three schedules) and
// tools/keel/cp_parity.sh compares the digests with cpdiff. The hook that calls Install is the lead's (bridge); this file is pure.
//   KEEL_RIG=1  KEEL_RIG_SCHEDULE=immediate|late1|lateN  KEEL_RIG_DIGEST=<file>  [KEEL_RIG_CALLS=1: keep per-call hashes for cpdiff]
#ifndef KEEL_CP_RIG_H_
#define KEEL_CP_RIG_H_

#include <cstdint>
#include <string>

#include "keel/cp_ports.h"
#include "keel/render.h"

namespace Keel::Cp::rig {

enum class Schedule : uint8_t { Immediate, OneLate, NLate };

struct Config {
	Schedule    schedule = Schedule::Immediate;
	uint32_t    late = 3;           // NLate: ticks complete this many flushes late
	std::string digest_path;        // written by Finish()
	bool        keep_calls = false; // per-call hashes (cpdiff names the first differing call)
};
[[nodiscard]] bool        ConfigFromEnv(Config* out);                  // false: KEEL_RIG unset
[[nodiscard]] Schedule    ParseSchedule(const char* text, uint32_t* late) noexcept;

// Builds the rig renderer (digesting wrapper over the scripted fake) and returns the table to SetRenderer(). regs_hash may be null.
const Renderer* Install(const Config&, void (*regs_hash)(const Regs&, uint64_t*, uint64_t*) = nullptr);
// Ports whose effects (guest-visible writes, wakes, interrupts, flip completions) are digested, forwarding to `inner`.
const Cp::Ports* WrapPorts(const Cp::Ports* inner);
// Completes every pending tick (end of run).
void Drain();
// Closes the last frame, writes the digest file. Returns the number of frames.
size_t Finish();
std::string DigestText();   // per-frame hashes of the recording thread's renderer calls (schedule independent)
std::string EffectsText();  // guest-visible effects of the ports: one hash chain per address, interrupts, flips (written to <digest>.fx)

} // namespace Keel::Cp::rig

#endif
