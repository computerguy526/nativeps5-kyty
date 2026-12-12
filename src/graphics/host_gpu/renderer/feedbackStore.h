#pragma once

// nps5 foliage: the feedback-store detector. The foliage lever's f1 ("fast 1", foliageLever.h) leaves
// out a vertex program's buffer atomic whose result the program never gets back (glc = 0): a store
// the game reads elsewhere (e.g. "the most a plant was pushed near this point"), which costs the GPU
// its post-transform reuse. The lever acts on the programs its table lists; a new level, version or
// DLC may draw one the table does not list. The detector looks at each vertex program's guest code
// once and names such programs in the log:
//   "[foliage] unlisted feedback-store VS <hash>: N returnless buffer atomics (M max)"
// Default: log only, while the lever has a table (KYTY_FOLIAGE_DETECT=1 for every title, 0 = off).
// KYTY_FOLIAGE_AUTO_F1=1 (default off: it is a visual change, foliage50 section 2) also gives the
// detected unlisted programs f1. The scan is pure (decoded instructions in, counts out):
// tests/FeedbackStoreTests.cpp.

#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"

#include <cstdint>
#include <span>

namespace Libs::Graphics::FeedbackStore {

namespace D = ShaderRecompiler::Decoder;

// A buffer atomic that returns nothing to the program (glc = 0): a store.
[[nodiscard]] inline bool IsReturnlessBufferAtomic(D::Opcode op, bool glc) {
	return !glc && op >= D::Opcode::BUFFER_ATOMIC_SWAP && op <= D::Opcode::BUFFER_ATOMIC_FMAX;
}

struct Found {
	uint32_t atomics = 0; // returnless buffer atomics
	uint32_t max     = 0; // of them UMAX / SMAX / FMAX (the wind programs' pattern)
	[[nodiscard]] bool Any() const { return atomics != 0; }
};

// Only vertex programs: the lever acts on vertex programs alone.
[[nodiscard]] inline Found Scan(bool vertex_program, std::span<const D::Instruction> code) {
	Found f;
	if (!vertex_program) return f;
	for (const auto& inst: code) {
		if (!IsReturnlessBufferAtomic(inst.opcode, inst.glc)) continue;
		f.atomics++;
		if (inst.opcode == D::Opcode::BUFFER_ATOMIC_UMAX || inst.opcode == D::Opcode::BUFFER_ATOMIC_SMAX ||
		    inst.opcode == D::Opcode::BUFFER_ATOMIC_FMAX || inst.opcode == D::Opcode::BUFFER_ATOMIC_UMAX_X2 ||
		    inst.opcode == D::Opcode::BUFFER_ATOMIC_SMAX_X2)
			f.max++;
	}
	return f;
}

} // namespace Libs::Graphics::FeedbackStore
