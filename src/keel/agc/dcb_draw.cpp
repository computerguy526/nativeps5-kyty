// SPDX-License-Identifier: GPL-2.0-only
// Keel AGC (workstream D): a port of the matching functions of src/libs/agc.cpp (Kyty). The
// bytes they write must stay equal to Kyty's; tests/keel/KeelAgcDiffTests.cpp checks that.
#include "keel/agc/internal.h"

namespace Keel::Agc {

static uint32_t extract_modifier_bits(uint32_t modifier, uint32_t start, uint32_t count) {
	return (modifier >> start) & ((1u << count) - 1u);
}

static uint32_t indirect_modifier_sgpr_base(uint32_t modifier) {
	const auto stage = modifier >> 29u;
	return ((stage == 3u || stage == 5u) ? 0x80u : 0u) + 0x8cu;
}

static uint64_t decode_indirect_modifier_patch_offsets(uint64_t modifier, bool indexed) {
	const auto low       = static_cast<uint32_t>(modifier);
	const auto sgpr_base = indirect_modifier_sgpr_base(low);

	uint64_t base_vtx_loc = 0x280u;
	if ((low & 0x1u) != 0) {
		base_vtx_loc = sgpr_base + extract_modifier_bits(low, 9u, 5u);
	}

	uint64_t start_inst_loc = 0x280u;
	if ((low & 0x4u) != 0) {
		start_inst_loc = sgpr_base + extract_modifier_bits(low, 19u, 5u);
	}

	if (indexed && (low & 0x2u) != 0) {
		base_vtx_loc |= static_cast<uint64_t>(sgpr_base + extract_modifier_bits(low, 14u, 5u))
		                << 16u;
	}

	return base_vtx_loc | (start_inst_loc << 32u);
}

static uint32_t decode_indirect_draw_initiator(uint64_t modifier) {
	const auto low       = static_cast<uint32_t>(modifier);
	uint32_t   initiator = 2u;

	if ((modifier & (1ull << 32u)) == 0) {
		initiator = ((low >> 3u) & 0x20u) | 2u;
	}

	return initiator;
}

static uint32_t decode_draw_index_initiator(uint64_t modifier) {
	if ((modifier & (1ull << 32u)) != 0) {
		return 0;
	}

	return (static_cast<uint32_t>(modifier) >> 3u) & 0x20u;
}



uint32_t* AgcDcbDrawIndex(CommandBuffer* buf, uint32_t index_count,
                                        const volatile void* index_addr, uint64_t modifier) {


	KEEL_AGC_NOT_IMPL(buf == nullptr);
	KEEL_AGC_NOT_IMPL(index_addr == nullptr);
	KEEL_AGC_NOT_IMPL((Guest::Addr(index_addr) & 1u) != 0);

	auto* cmd = buf->AllocateDW(6);

	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	auto vaddr = Guest::Addr(index_addr);

	cmd[0] = KEEL_PM4(6, Pm4::IT_DRAW_INDEX_2, 0u);
	cmd[1] = (index_count == 0 ? 1u : index_count);
	cmd[2] = static_cast<uint32_t>(vaddr & 0xffffffffu);
	cmd[3] = static_cast<uint32_t>((vaddr >> 32u) & 0xffffffffu);
	cmd[4] = index_count;
	cmd[5] = decode_draw_index_initiator(modifier);

	return cmd;
}

uint32_t AgcDcbDrawIndexGetSize() {

	return 6u * 4u;
}

uint32_t* AgcDcbDrawIndexMultiInstanced(CommandBuffer* buf, uint32_t instance_count,
                                                      const volatile void* object_ids,
                                                      const volatile void* index_addr,
                                                      uint32_t index_count, uint64_t modifier) {


	KEEL_AGC_NOT_IMPL(buf == nullptr);
	KEEL_AGC_NOT_IMPL(index_addr == nullptr);
	KEEL_AGC_NOT_IMPL(object_ids == nullptr);
	KEEL_AGC_NOT_IMPL((Guest::Addr(index_addr) & 1u) != 0);

	auto* cmd = buf->AllocateDW(9);

	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	auto object_vaddr = Guest::Addr(object_ids);
	auto index_vaddr  = Guest::Addr(index_addr);

	cmd[0] = KEEL_PM4(9, Pm4::IT_DRAW_INDEX_MULTI_INST, 0u);
	cmd[1] = instance_count;
	cmd[2] = static_cast<uint32_t>(object_vaddr & 0xffffffffu);
	cmd[3] = static_cast<uint32_t>((object_vaddr >> 32u) & 0xffffffffu);
	cmd[4] = (index_count == 0 ? 1u : index_count);
	cmd[5] = static_cast<uint32_t>(index_vaddr & 0xffffffffu);
	cmd[6] = static_cast<uint32_t>((index_vaddr >> 32u) & 0xffffffffu);
	cmd[7] = index_count;
	cmd[8] = decode_draw_index_initiator(modifier) | 0x80u;

	return cmd;
}

uint32_t AgcDcbDrawIndexMultiInstancedGetSize() {

	return 9u * 4u;
}

int AgcJumpPatchSetTarget_0300(uint32_t* cmd, uint64_t arg1,
                                       const volatile uint32_t* target, uint32_t size_in_dwords,
                                       uint64_t arg4, uint64_t arg5) {


	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	auto op = (cmd[0] >> 8u) & 0xffu;
	if (op != Pm4::IT_INDIRECT_BUFFER) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	auto vaddr        = Guest::Addr(target);
	auto cache_policy = static_cast<uint32_t>(arg1) & 0x3u;

	cmd[1] = (cmd[1] & 0x3u) | (static_cast<uint32_t>(vaddr) & 0xfffffffcu);
	cmd[2] = static_cast<uint32_t>(vaddr >> 32u);
	cmd[3] = (cmd[3] & 0xcff00000u) | (cache_policy << 28u) | (size_in_dwords & 0xfffffu);

	return OK;
}

uint32_t* AgcDcbDrawIndexAuto(CommandBuffer* buf, uint32_t index_count,
                                            uint64_t modifier) {


	KEEL_AGC_NOT_IMPL(buf == nullptr);

	auto* cmd = buf->AllocateDW(3);

	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	cmd[0] = KEEL_PM4(3, Pm4::IT_DRAW_INDEX_AUTO, 0u);
	cmd[1] = index_count;
	cmd[2] = decode_draw_index_initiator(modifier) | 0x2u;

	return cmd;
}

uint32_t AgcDcbDrawIndexAutoGetSize() {

	return 3u * 4u;
}

uint32_t* AgcDcbDrawIndexOffset(CommandBuffer* buf, uint32_t index_offset,
                                              uint32_t index_count, uint64_t modifier) {


	KEEL_AGC_NOT_IMPL(buf == nullptr);

	auto* cmd = buf->AllocateDW(5);

	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	cmd[0] = KEEL_PM4(5, Pm4::IT_DRAW_INDEX_OFFSET_2, 0u);
	cmd[1] = (index_count == 0 ? 1u : index_count);
	cmd[2] = index_offset;
	cmd[3] = index_count;
	cmd[4] = decode_draw_index_initiator(modifier);

	return cmd;
}

uint32_t AgcDcbDrawIndexOffsetGetSize() {

	return 5u * 4u;
}

uint32_t* AgcDcbSetBaseIndirectArgs(CommandBuffer* buf, uint32_t shader_type,
                                                  const volatile void* indirect_base_addr) {


	KEEL_AGC_NOT_IMPL(buf == nullptr);

	auto* cmd = buf->AllocateDW(4);

	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	const auto addr = Guest::Addr(indirect_base_addr);

	cmd[0] = KEEL_PM4(4, Pm4::IT_SET_BASE, 0u) | (shader_type << 1u);
	cmd[1] = 1u;
	cmd[2] = static_cast<uint32_t>(addr) & ~0x7u;
	cmd[3] = static_cast<uint32_t>(addr >> 32u);

	return cmd;
}

uint32_t* AgcDcbDrawIndexIndirect(CommandBuffer* buf, uint32_t data_offset_in_bytes,
                                                uint64_t modifier) {


	KEEL_AGC_NOT_IMPL(buf == nullptr);

	auto* cmd = buf->AllocateDW(5);

	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	// Single indexed draws store the index-offset enable in word 3, bit 28.
	const auto patch_offsets = decode_indirect_modifier_patch_offsets(modifier, true) |
	                           ((modifier & 0x2ull) << 59u);

	cmd[0] = KEEL_PM4(5, Pm4::IT_DRAW_INDEX_INDIRECT, 0u);
	cmd[1] = data_offset_in_bytes;
	cmd[2] = static_cast<uint32_t>(patch_offsets);
	cmd[3] = static_cast<uint32_t>(patch_offsets >> 32u);
	cmd[4] = decode_draw_index_initiator(modifier);

	return cmd;
}

uint32_t* AgcDcbDrawIndirect(CommandBuffer* buf, uint32_t data_offset_in_bytes,
                                           uint64_t modifier) {


	KEEL_AGC_NOT_IMPL(buf == nullptr);

	auto* cmd = buf->AllocateDW(5);

	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	const auto patch_offsets = decode_indirect_modifier_patch_offsets(modifier, false);

	cmd[0] = KEEL_PM4(5, Pm4::IT_DRAW_INDIRECT, 0u);
	cmd[1] = data_offset_in_bytes;
	cmd[2] = static_cast<uint32_t>(patch_offsets);
	cmd[3] = static_cast<uint32_t>(patch_offsets >> 32u);
	cmd[4] = decode_indirect_draw_initiator(modifier);

	return cmd;
}

uint32_t* AgcDcbDrawIndirectMulti(CommandBuffer*       buf,
                                                uint32_t             data_offset_in_bytes,
                                                uint32_t             count_indirect,
                                                uint32_t             max_count_or_count,
                                                const volatile void* count_addr,
                                                uint32_t stride_in_bytes, uint64_t modifier) {


	if (buf == nullptr) {
		return nullptr;
	}

	constexpr uint32_t draw_packet_size_dw = 10u;
	constexpr uint32_t total_size_dw =
	    AGC_INTERNAL_DATA_PACKET_SIZE_DW + draw_packet_size_dw +
	    AGC_INTERNAL_DATA_PACKET_SIZE_DW;
	auto* cmd = buf->AllocateDW(total_size_dw);
	if (cmd == nullptr) {
		return nullptr;
	}

	write_agc_internal_data_packet(cmd, AGC_DRAW_INDIRECT_MULTI_BEGIN_TAG);
	auto* draw = cmd + AGC_INTERNAL_DATA_PACKET_SIZE_DW;
	auto* end  = draw + draw_packet_size_dw;
	write_agc_internal_data_packet(end, AGC_DRAW_INDIRECT_MULTI_END_TAG);

	const auto low           = static_cast<uint32_t>(modifier);
	const auto sgpr_base     = indirect_modifier_sgpr_base(low);
	const auto patch_offsets = decode_indirect_modifier_patch_offsets(modifier, false);
	const auto count_vaddr   = Guest::Addr(count_addr);

	uint32_t draw_index_location = 0x280u;
	if ((low & 0x8u) != 0) {
		draw_index_location = sgpr_base + extract_modifier_bits(low, 24u, 5u);
	}
	const auto draw_control = draw_index_location | ((low & 0x10u) << 23u) |
	                          ((count_indirect & 0x1u) << 30u) | ((low & 0x8u) << 28u);

	draw[0] = KEEL_PM4(draw_packet_size_dw, Pm4::IT_DRAW_INDIRECT_MULTI, 0u);
	draw[1] = data_offset_in_bytes;
	draw[2] = static_cast<uint32_t>(patch_offsets);
	draw[3] = static_cast<uint32_t>(patch_offsets >> 32u);
	draw[4] = draw_control;
	draw[5] = max_count_or_count;
	draw[6] = static_cast<uint32_t>(count_vaddr) & ~0x3u;
	draw[7] = static_cast<uint32_t>(count_vaddr >> 32u);
	draw[8] = stride_in_bytes;
	draw[9] = decode_indirect_draw_initiator(modifier);

	return cmd;
}

uint32_t* AgcDcbDrawIndexIndirectMulti(CommandBuffer*       buf,
                                                     uint32_t             data_offset_in_bytes,
                                                     uint32_t             count_indirect,
                                                     uint32_t             max_count_or_count,
                                                     const volatile void* count_addr,
                                                     uint32_t stride_in_bytes, uint64_t modifier) {


	KEEL_AGC_NOT_IMPL(buf == nullptr);
	KEEL_AGC_NOT_IMPL((count_indirect & ~1u) != 0);

	auto* cmd = buf->AllocateDW(10);

	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	const auto low           = static_cast<uint32_t>(modifier);
	const auto sgpr_base     = indirect_modifier_sgpr_base(low);
	const auto patch_offsets = decode_indirect_modifier_patch_offsets(modifier, true);
	const auto count_vaddr   = Guest::Addr(count_addr);

	uint32_t draw_index_location = 0x280u;
	if ((low & 0x8u) != 0) {
		draw_index_location = sgpr_base + extract_modifier_bits(low, 24u, 5u);
	}
	// Multi indexed draws store the index-offset enable in word 4, bit 28.
	const auto draw_control = draw_index_location | ((low & 0x10u) << 23u) |
	                          ((low & 0x2u) << 27u) | ((count_indirect & 0x1u) << 30u) |
	                          ((low & 0x8u) << 28u);

	cmd[0] = KEEL_PM4(10, Pm4::IT_DRAW_INDEX_INDIRECT_MULTI, 0u);
	cmd[1] = data_offset_in_bytes;
	cmd[2] = static_cast<uint32_t>(patch_offsets);
	cmd[3] = static_cast<uint32_t>(patch_offsets >> 32u);
	cmd[4] = draw_control;
	cmd[5] = max_count_or_count;
	cmd[6] = static_cast<uint32_t>(count_vaddr) & ~0x3u;
	cmd[7] = static_cast<uint32_t>(count_vaddr >> 32u);
	cmd[8] = stride_in_bytes;
	cmd[9] = decode_draw_index_initiator(modifier);

	return cmd;
}

uint32_t AgcDcbDrawIndirectGetSize() {

	return 5u * 4u;
}

uint32_t* AgcDcbDispatchIndirect(CommandBuffer* buf, uint32_t data_offset_in_bytes,
                                               uint32_t flags) {


	KEEL_AGC_NOT_IMPL(buf == nullptr);

	auto* cmd = buf->AllocateDW(3);

	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	cmd[0] = KEEL_PM4(3, Pm4::IT_DISPATCH_INDIRECT, 0u);
	cmd[1] = data_offset_in_bytes;
	cmd[2] = (flags & 0xa038u) | 0x41u;

	return cmd;
}

uint32_t AgcDcbDispatchIndirectGetSize() {

	return 3u * 4u;
}


} // namespace Keel::Agc
