// SPDX-License-Identifier: GPL-2.0-only
// The live shadow tap's entry points (KEEL_CP=2, design 6). Included by graphicsRun.cpp under KEEL_GPU. Declarations only: it names no
// Kyty CP type beyond forward declarations, the implementation is shadow_kyty.cpp. Off (the default) = one load and branch per hook.
#ifndef KEEL_CP_SHADOW_TAP_H_
#define KEEL_CP_SHADOW_TAP_H_

#include <cstddef>
#include <cstdint>

#include "keel/regs.h"

namespace Libs::Graphics { class CommandProcessor; }

namespace Keel::Cp::ShadowTap {

namespace detail { extern bool g_on; }
[[nodiscard]] inline bool Active() noexcept { return detail::g_on; } // KEEL_CP=2 (set before the first submission)

// A stream of `key` (the CommandProcessor) starts: `front_state` is Kyty's front state at that point (the sequencer's copy in thread
// mode, the processor itself in direct mode). commands = the root buffer.
void Begin(const void* key, uint32_t queue, uint64_t stream_id, const Libs::Graphics::CommandProcessor& front_state, const uint32_t* commands, size_t dwords);
// Before Kyty executes op `kyty_kind` (CpSeq::OpKind value). regs = the register files the op executes with (the snapshot for a thread
// mode draw/dispatch, the processor's own otherwise); null for non-draw ops.
void Before(const void* key, uint32_t kyty_kind, uint64_t packet, uint16_t kyty_flags, const void* payload, const void* data, uint32_t data_size, const Keel::Regs* regs);
// After a lockstep op ran: its answer goes to Keel's front. Suspended results are not answered.
void After(const void* key, uint32_t kyty_kind, bool suspended, uint64_t value);
// Kyty's op suspended (a wait that did not pass): the packet is parsed and Submit()ted again, that repeat is not compared.
void Suspended(const void* key);
// The stream completed on Kyty's side.
void End(const void* key);
// Emits "[keel-shadow] cp: N compared, M mismatches" (also done at exit).
void Report();

} // namespace Keel::Cp::ShadowTap

#endif // KEEL_CP_SHADOW_TAP_H_
