// SPDX-License-Identifier: GPL-2.0-only
// FrontState: everything one queue's front owns (design 2.1, 4.2). Copyable (a reference front takes the primary's state at a stream
// start). The register files are Kyty's HW:: ones behind keel/regs.h; the dirty accumulator is ours.
#ifndef KEEL_CP_FRONT_STATE_H_
#define KEEL_CP_FRONT_STATE_H_

#include <cstdint>
#include <cstring>

#include "graphics/guest_gpu/hardwareContext.h"

namespace Keel::Cp {

namespace IndirectBase { // port of Kyty command_processor/indirectBase.h (GPL-2.0)
inline constexpr uint64_t kGuestNullPageEnd = 0x10000;
struct State {
	uint64_t draw_base = 0, dispatch_base = 0;
	uint64_t last_set_addr = 0;
	uint32_t last_set_type = 0xffffffffu;
	uint64_t set_count = 0, skipped_draws = 0, skipped_dispatches = 0;
	void Set(uint32_t shader_type, uint64_t addr) {
		(shader_type == 0u ? draw_base : dispatch_base) = addr;
		last_set_addr = addr; last_set_type = shader_type; set_count++;
	}
};
enum class DrawVerdict { Draw, SkipNoBase, SkipBadInitiator };
[[nodiscard]] inline bool BaseUsable(uint64_t base) { return base >= kGuestNullPageEnd; }
[[nodiscard]] inline DrawVerdict ClassifyDraw(uint64_t base, uint32_t draw_initiator, bool indexed) {
	if ((draw_initiator & ~0x20u) != (indexed ? 0u : 2u)) return DrawVerdict::SkipBadInitiator;
	return BaseUsable(base) ? DrawVerdict::Draw : DrawVerdict::SkipNoBase;
}
[[nodiscard]] inline uint64_t DecodeSetBaseAddr(uint32_t word1, uint32_t word2) {
	return (word1 & ~0x7ull) | (static_cast<uint64_t>(word2 & 0xffffu) << 32u);
}
} // namespace IndirectBase

// Dirty groups (regs_groups.inc): at most 64. Bit g of the mask = some register of group g was written since the last draw/dispatch.
enum Group : uint32_t {
	kGroupRt0 = 0, kGroupRt1, kGroupRt2, kGroupRt3, kGroupRt4, kGroupRt5, kGroupRt6, kGroupRt7,
	kGroupDepthTarget = 8, kGroupViewport = 9, kGroupRaster = 10, kGroupDepthStencil = 11, kGroupBlend = 12, kGroupMsaa = 13,
	kGroupPrimIndex = 14, kGroupCtxShader = 15,
	kGroupPgmPs = 16, kGroupPgmGs = 17, kGroupPgmHs = 18, kGroupPgmCs = 19,
	kGroupUdPs = 20, kGroupUdGs = 21, kGroupUdHs = 22, kGroupUdCs = 23, kGroupTess = 24,
	kGroupOther = 63, // everything not listed: consumers treat this bit as "all"
};
inline constexpr uint32_t kGroupCount = 25; // named groups 0 .. kGroupCount - 1; Other is separate
inline constexpr uint64_t kAllGroups = ~0ull;

struct FrontState {
	Libs::Graphics::HW::Context    ctx;
	Libs::Graphics::HW::Context    saved_ctx;
	bool                           context_state_pushed = false;
	Libs::Graphics::HW::UserConfig ucfg;
	Libs::Graphics::HW::Shader     sh;
	Libs::Graphics::HW::UserSgprType user_data_marker = Libs::Graphics::HW::UserSgprType::Unknown;
	uint32_t index_type_and_size = 0, index_buffer_size = 0;
	uint64_t index_base_addr = 0, draw_indirect_args_base_addr = 0, dispatch_indirect_args_base_addr = 0;
	IndirectBase::State indirect;
	// Front view of the persistent instance count: the last NUM_INSTANCES value while no indirect draw followed it.
	uint32_t num_instances = 1;
	bool     instances_known = true;
	uint32_t de_count = 0, ce_count = 0;
	bool     ce_complete = false;
	uint32_t const_ram[0x3000] = {};
	struct Flip { int handle = 0, index = 0, flip_mode = 0; int64_t flip_arg = 0; } flip;
	uint64_t flip_watermark = UINT64_MAX;
	bool     predicate_skip = false;
	uint64_t dirty = kAllGroups; // groups written since the last draw/dispatch op; a context op or a stream start sets all
	uint32_t serial = 0;         // draw/dispatch ops emitted
};

} // namespace Keel::Cp
#endif
