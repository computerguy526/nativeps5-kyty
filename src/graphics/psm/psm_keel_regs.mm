// SPDX-License-Identifier: GPL-2.0-only
// Keel::PsmRegsHash: the register state at a draw or dispatch as one 64-bit digest, for the trace digest (keel/trace). Bytes of
// the three register-file objects the renderer reads (graphics/guest_gpu/hardwareContext.h): FNV-1a over each object's storage.
// The objects are plain data (no pointers, no containers); padding between members is not written by the front end, so a
// digest compares two runs of the same library and the same state, which is what the trace digest does.
#include "graphics/guest_gpu/hardwareContext.h"
#include "keel/render.h"

#include <cstdint>

namespace {
uint64_t Fnv(const void* data, uint64_t size, uint64_t h) {
	const auto* p = static_cast<const uint8_t*>(data);
	for (uint64_t i = 0; i < size; i++) {
		h = (h ^ p[i]) * 0x100000001b3ull;
	}
	return h;
}
} // namespace

namespace Keel {
void PsmRegsHash(const Regs& regs, uint64_t* out_hash, uint64_t* out_n) {
	uint64_t h = 0xcbf29ce484222325ull, n = 0;
	if (regs.ctx != nullptr) {
		h = Fnv(regs.ctx, sizeof(*regs.ctx), h);
		n += sizeof(*regs.ctx);
	}
	if (regs.uc != nullptr) {
		h = Fnv(regs.uc, sizeof(*regs.uc), h);
		n += sizeof(*regs.uc);
	}
	if (regs.sh != nullptr) {
		h = Fnv(regs.sh, sizeof(*regs.sh), h);
		n += sizeof(*regs.sh);
	}
	if (out_hash != nullptr) *out_hash = h;
	if (out_n != nullptr) *out_n = n;
}
} // namespace Keel
