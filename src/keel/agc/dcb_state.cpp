// SPDX-License-Identifier: GPL-2.0-only
// Keel AGC (workstream D): a port of the matching functions of src/libs/agc.cpp (Kyty). The
// bytes they write must stay equal to Kyty's; tests/keel/KeelAgcDiffTests.cpp checks that.
#include "keel/agc/internal.h"

namespace Keel::Agc {

uint32_t* AgcAcbResetQueue(CommandBuffer* buf, uint32_t op) {


	KEEL_AGC_NOT_IMPL(buf == nullptr);
	KEEL_AGC_NOT_IMPL((op & ~0x1c2u) != 0);

	auto* cmd = buf->AllocateDW(2);

	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	cmd[0] = KEEL_PM4(2, Pm4::IT_NOP, Pm4::R_DISPATCH_RESET);
	cmd[1] = 0;

	return cmd;
}

uint32_t* AgcDcbResetQueue(CommandBuffer* buf, uint32_t op, uint32_t state) {


	KEEL_AGC_NOT_IMPL(buf == nullptr);
	KEEL_AGC_NOT_IMPL((op & ~0xfffu) != 0);

	auto* cmd = buf->AllocateDW(2);

	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	cmd[0] = KEEL_PM4(2, Pm4::IT_CLEAR_STATE, 0u);
	cmd[1] = state & 0xfu;

	return cmd;
}

uint32_t* AgcDcbWaitUntilSafeForRendering(CommandBuffer* buf,
                                                        uint32_t       video_out_handle,
                                                        uint32_t       display_buffer_index) {


	KEEL_AGC_NOT_IMPL(buf == nullptr);

	auto* cmd = buf->AllocateDW(7);

	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	cmd[0] = KEEL_PM4(7, Pm4::IT_NOP, Pm4::R_WAIT_FLIP_DONE);
	cmd[1] = video_out_handle;
	cmd[2] = display_buffer_index;
	cmd[3] = 0;
	cmd[4] = 0;
	cmd[5] = 0;
	cmd[6] = 0;

	return cmd;
}

// The asynchronous-compute form (sceAgcAcbWaitUntilSafeForRendering, PPSA28997): the same
// wait-for-flip packet in an Acb command buffer.
uint32_t* AgcAcbWaitUntilSafeForRendering(CommandBuffer* buf,
                                                        uint32_t       video_out_handle,
                                                        uint32_t       display_buffer_index) {
	return AgcDcbWaitUntilSafeForRendering(buf, video_out_handle, display_buffer_index);
}

uint32_t* AgcDcbSetWorkloadsActive(CommandBuffer* buf, uint32_t stream_id,
                                                 const uint32_t* workload_ids,
                                                 uint32_t        workload_count) {


	if (buf == nullptr || workload_ids == nullptr || workload_count == 0 ||
	    workload_count > WORKLOAD_ACTIVE_COUNT_MAX || stream_id < WORKLOAD_STREAM_MIN_ID ||
	    stream_id > WORKLOAD_STREAM_MAX_ID) {
		return nullptr;
	}

	uint64_t workload_mask = 0;
	for (uint32_t i = 0; i < workload_count; i++) {
		const auto workload_id = workload_ids[i];
		if (workload_id > WORKLOAD_ID_MAX) {
			return nullptr;
		}

		const uint64_t workload_bit = 1ull << workload_id;
		if ((workload_mask & workload_bit) != 0) {
			return nullptr;
		}
		workload_mask |= workload_bit;
	}

	{
		std::lock_guard lock(g_workload_stream_mutex);
		if ((g_workload_stream_mask & (1u << stream_id)) == 0) {
			return nullptr;
		}
	}

	auto* cmd = buf->AllocateDW(WORKLOAD_ACTIVE_PACKET_SIZE_DW);
	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KEEL_PM4(WORKLOAD_ACTIVE_PACKET_SIZE_DW, Pm4::IT_NOP, Pm4::R_ZERO);
	std::memset(cmd + 1, 0,
	            static_cast<size_t>(WORKLOAD_ACTIVE_PACKET_SIZE_DW - 1) * sizeof(uint32_t));
	cmd[1] = stream_id;
	cmd[2] = static_cast<uint32_t>(workload_mask & 0xffffffffu);
	cmd[3] = static_cast<uint32_t>((workload_mask >> 32u) & 0xffffffffu);

	return cmd;
}

uint32_t* AgcDcbSetWorkloadComplete(CommandBuffer* buf, uint32_t stream_id,
                                                  uint32_t workload_id) {


	if (buf == nullptr || stream_id < WORKLOAD_STREAM_MIN_ID ||
	    stream_id > WORKLOAD_STREAM_MAX_ID || workload_id > WORKLOAD_ID_MAX) {
		return nullptr;
	}

	{
		std::lock_guard lock(g_workload_stream_mutex);
		if ((g_workload_stream_mask & (1u << stream_id)) == 0) {
			return nullptr;
		}
	}

	auto* cmd = buf->AllocateDW(WORKLOAD_COMPLETE_PACKET_SIZE_DW);
	if (cmd == nullptr) {
		return nullptr;
	}

	const uint64_t workload_clear_mask = ~(1ull << workload_id);

	cmd[0] = KEEL_PM4(WORKLOAD_COMPLETE_PACKET_SIZE_DW, Pm4::IT_NOP, Pm4::R_ZERO);
	std::memset(cmd + 1, 0,
	            static_cast<size_t>(WORKLOAD_COMPLETE_PACKET_SIZE_DW - 1) * sizeof(uint32_t));
	cmd[1] = stream_id;
	cmd[2] = workload_id;
	cmd[3] = static_cast<uint32_t>(workload_clear_mask & 0xffffffffu);
	cmd[4] = static_cast<uint32_t>((workload_clear_mask >> 32u) & 0xffffffffu);

	return cmd;
}

uint32_t* AgcDcbSetShRegisterDirect(CommandBuffer* buf, ShaderRegister reg) {

	KEEL_AGC_NOT_IMPL(buf == nullptr);

	auto* cmd = buf->AllocateDW(3);

	if (cmd == nullptr) {
		KEEL_AGC_ERR( "\t failed to allocate set-sh-register-direct command\n");
		return nullptr;
	}

	cmd[0] = KEEL_PM4(3, Pm4::IT_SET_SH_REG, 0u);
	cmd[1] = reg.offset & 0xffffu;
	cmd[2] = reg.value;

	return cmd;
}

uint32_t* AgcDcbSetCxRegisterDirect(CommandBuffer* buf, ShaderRegister reg) {

	KEEL_AGC_NOT_IMPL(buf == nullptr);

	auto* cmd = buf->AllocateDW(3);

	if (cmd == nullptr) {
		KEEL_AGC_ERR( "\t failed to allocate set-cx-register-direct command\n");
		return nullptr;
	}

	cmd[0] = KEEL_PM4(3, Pm4::IT_SET_CONTEXT_REG, 0u);
	cmd[1] = reg.offset & 0xffffu;
	cmd[2] = reg.value;

	return cmd;
}

uint32_t AgcDcbSetCxRegisterDirectGetSize() {

	return 12;
}

uint32_t* AgcDcbSetUcRegisterDirect(CommandBuffer* buf, ShaderRegister reg) {

	KEEL_AGC_NOT_IMPL(buf == nullptr);

	auto* cmd = buf->AllocateDW(3);

	if (cmd == nullptr) {
		KEEL_AGC_ERR( "\t failed to allocate set-uc-register-direct command\n");
		return nullptr;
	}

	cmd[0] = KEEL_PM4(3, Pm4::IT_SET_UCONFIG_REG, 0u);
	cmd[1] = reg.offset & 0xffffu;
	cmd[2] = reg.value;

	return cmd;
}

uint32_t* AgcDcbSetCxRegistersIndirect(CommandBuffer*                 buf,
                                                     const volatile ShaderRegister* regs,
                                                     uint32_t                       num_regs) {


	KEEL_AGC_NOT_IMPL(buf == nullptr);

	auto* cmd = buf->AllocateDW(RegIndirectPacketSizeDw);

	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	auto vaddr = Guest::Addr(regs);

	reg_indirect_write_packet(cmd, vaddr, num_regs, RegIndirectPacket::Cx);

	return cmd;
}

uint64_t AgcDcbSetCxRegistersIndirectGetSize() {
	return RegIndirectPacketSizeDw * sizeof(uint32_t);
}

uint32_t* AgcDcbSetShRegistersIndirect(CommandBuffer*                 buf,
                                                     const volatile ShaderRegister* regs,
                                                     uint32_t                       num_regs) {


	KEEL_AGC_NOT_IMPL(buf == nullptr);

	auto* cmd = buf->AllocateDW(RegIndirectPacketSizeDw);

	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	auto vaddr = Guest::Addr(regs);

	reg_indirect_write_packet(cmd, vaddr, num_regs, RegIndirectPacket::Sh);

	return cmd;
}

uint64_t AgcDcbSetShRegistersIndirectGetSize() {

	return RegIndirectPacketSizeDw * sizeof(uint32_t);
}

// nps5-kyty-saros: same packet as the Sh/Cx indirect forms (PPSA07631 imports it).
uint64_t AgcDcbSetUcRegistersIndirectGetSize() {

	return RegIndirectPacketSizeDw * sizeof(uint32_t);
}

uint32_t* AgcDcbSetUcRegistersIndirect(CommandBuffer*                 buf,
                                                     const volatile ShaderRegister* regs,
                                                     uint32_t                       num_regs) {


	KEEL_AGC_NOT_IMPL(buf == nullptr);

	auto* cmd = buf->AllocateDW(RegIndirectPacketSizeDw);

	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	auto vaddr = Guest::Addr(regs);

	reg_indirect_write_packet(cmd, vaddr, num_regs, RegIndirectPacket::Uc);

	return cmd;
}

uint32_t* AgcDcbSetIndexSize(CommandBuffer* buf, uint8_t index_size,
                                           uint8_t cache_policy) {


	KEEL_AGC_NOT_IMPL(buf == nullptr);
	auto* cmd = buf->AllocateDW(3);

	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	cmd[0] = KEEL_PM4(3, Pm4::IT_SET_UCONFIG_REG_INDEX, 0u);
	cmd[1] = 0x20000000u | Pm4::VGT_INDEX_TYPE;
	cmd[2] = 0x400u | (index_size & 0x3u) | ((cache_policy & 0x3u) << 6u);

	return cmd;
}

uint32_t* AgcDcbSetIndexBuffer(CommandBuffer* buf, uint64_t index_addr) {


	KEEL_AGC_NOT_IMPL(buf == nullptr);
	KEEL_AGC_NOT_IMPL((index_addr & 1u) != 0);

	auto* cmd = buf->AllocateDW(3);

	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	cmd[0] = KEEL_PM4(3, Pm4::IT_INDEX_BASE, 0u);
	cmd[1] = static_cast<uint32_t>(index_addr & 0xffffffffu);
	cmd[2] = static_cast<uint32_t>((index_addr >> 32u) & 0xffffffffu);

	return cmd;
}

uint32_t* AgcDcbSetIndexCount(CommandBuffer* buf, uint32_t index_count) {


	KEEL_AGC_NOT_IMPL(buf == nullptr);

	auto* cmd = buf->AllocateDW(2);

	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	cmd[0] = KEEL_PM4(2, Pm4::IT_INDEX_BUFFER_SIZE, 0u);
	cmd[1] = index_count;

	return cmd;
}

uint32_t* AgcDcbSetNumInstances(CommandBuffer* buf, uint32_t num_instances) {


	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(2);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KEEL_PM4(2, Pm4::IT_NUM_INSTANCES, 0u);
	cmd[1] = num_instances;

	return cmd;
}

uint32_t AgcDcbSetNumInstancesGetSize() {

	return 8;
}


} // namespace Keel::Agc
