// SPDX-License-Identifier: GPL-2.0-only
// Keel AGC (workstream D): a port of the matching functions of src/libs/agc.cpp (Kyty). The
// bytes they write must stay equal to Kyty's; tests/keel/KeelAgcDiffTests.cpp checks that.
#include "keel/agc/internal.h"

namespace Keel::Agc {

static uint32_t* get_agc_wait_packet(uint32_t* cmd) {
	if (cmd == nullptr || KEEL_PM4_LEN(cmd[0]) != AGC_WAIT_USER_DATA_BEGIN_DW ||
	    !AgcIsInternalDataPacket(cmd[0], cmd + 1)) {
		return nullptr;
	}

	auto*      wait = cmd + AGC_WAIT_USER_DATA_BEGIN_DW;
	const auto op   = (wait[0] >> 8u) & 0xffu;
	const auto len  = KEEL_PM4_LEN(wait[0]);
	const auto tag  = cmd[2] & 0xffff0000u;
	if (KEEL_PM4_R(wait[0]) != 0u ||
	    !((op == Pm4::IT_WAIT_REG_MEM && len == 7u && tag == AGC_WAIT_USER_DATA_BEGIN_32_TAG) ||
	      (op == Pm4::IT_WAIT_REG_MEM_64 && len == 9u &&
	       tag == AGC_WAIT_USER_DATA_BEGIN_64_TAG))) {
		return nullptr;
	}

	return wait;
}

int AgcWaitRegMemPatchAddress(uint32_t* cmd, const volatile void* address) {


	auto* wait = get_agc_wait_packet(cmd);
	if (wait == nullptr) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	const auto vaddr      = Guest::Addr(address);
	const auto op    = (wait[0] >> 8u) & 0xffu;
	const auto align_mask = (op == Pm4::IT_WAIT_REG_MEM ? 0x3u : 0x7u);
	cmd[2]           = (cmd[2] & 0xffff0000u) | static_cast<uint32_t>((vaddr >> 32u) & 0xffffu);
	cmd[3]           = static_cast<uint32_t>(vaddr);
	wait[2]          = (wait[2] & align_mask) | (static_cast<uint32_t>(vaddr) & ~align_mask);
	wait[3]          = (wait[3] & 0xfffc0000u) |
	          (static_cast<uint32_t>(vaddr >> 32u) & 0x3ffffu);

	return OK;
}

int AgcWaitRegMemPatchReference(uint32_t* cmd, uint64_t reference) {


	auto* wait = get_agc_wait_packet(cmd);
	if (wait == nullptr) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	// The native patch helper changes only the low reference DWORD for both packet sizes.
	wait[4] = static_cast<uint32_t>(reference);

	return OK;
}

int AgcQueueEndOfPipeActionPatchAddress(uint32_t*             cmd,
                                                      const volatile Label* address) {


	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	auto vaddr = Guest::Addr(address);
	auto op    = (cmd[0] >> 8u) & 0xffu;

	if ((op == Pm4::IT_NOP && KEEL_PM4_R(cmd[0]) == Pm4::R_RELEASE_MEM) ||
	    op == Pm4::IT_RELEASE_MEM) {
		// A kSendIntCtx release has no address (upstream bf5dd62ee); ADDRESS_LO keeps its low bits.
		if (((cmd[2] >> 24u) & 0x7u) != 4u) {
			cmd[3] = (cmd[3] & 0x3u) | (static_cast<uint32_t>(vaddr) & ~0x3u);
			cmd[4] = static_cast<uint32_t>(vaddr >> 32u);
		}
	} else if (op == Pm4::IT_EVENT_WRITE_EOP) {
		cmd[2] = static_cast<uint32_t>(vaddr & 0xffffffffu);
		cmd[3] = (cmd[3] & 0xffff0000u) | static_cast<uint32_t>((vaddr >> 32u) & 0xffffu);
	} else {
		// nps5 memtrk (SAROS r67, header 0x00000000): the driver patches only end-of-pipe packets
		// and returns kInvalidPacket for anything else, writing nothing (as PatchData here and
		// upstream KytyPS5's helper; kyty5_snap ShaderRecompilerComputeTests "end-of-pipe patch
		// helpers"). Used to EXIT, so no caller that ran before reaches this.
		static std::atomic<uint32_t> logged {0};
		if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
			std::fprintf(stderr,
			             "[keel_agc] AgcQueueEndOfPipeActionPatchAddress: cmd 0x%016" PRIx64
			             " header 0x%08" PRIx32
			             " is not an end-of-pipe packet: kInvalidPacket, nothing written\n",
			             Guest::Addr(cmd), cmd[0]);
		}
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	return OK;
}

int AgcQueueEndOfPipeActionPatchData(uint32_t* cmd, uint64_t data) {


	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	const auto op             = (cmd[0] >> 8u) & 0xffu;
	const bool is_release_mem = op == Pm4::IT_RELEASE_MEM ||
	                            (op == Pm4::IT_NOP && KEEL_PM4_R(cmd[0]) == Pm4::R_RELEASE_MEM);
	if (!is_release_mem) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	const auto interrupt = (cmd[2] >> 24u) & 0x7u;
	const auto data_sel  = (cmd[2] >> 29u) & 0x7u;
	if (interrupt != 4u && data_sel != 5u) {
		cmd[5] = static_cast<uint32_t>(data & 0xffffffffu);
		cmd[6] = static_cast<uint32_t>((data >> 32u) & 0xffffffffu);
	}

	return OK;
}

static uint32_t wait_reg_mem_poll_cycles_to_packet(uint32_t poll_cycles) {
	return std::min(poll_cycles >> 4u, 0xffffu);
}

static uint32_t wait_reg_mem32_control(uint8_t compare_function, uint8_t op, uint8_t cache_policy) {
	return 0x10u | (static_cast<uint32_t>(compare_function) & 0x7u) |
	       ((static_cast<uint32_t>(op) & 0x3u) << 8u) | ((static_cast<uint32_t>(op) & 0xcu) << 4u) |
	       ((static_cast<uint32_t>(cache_policy) & 0x3u) << 25u);
}

static uint32_t wait_reg_mem64_control(uint8_t compare_function, uint8_t op, uint8_t cache_policy) {
	return 0x10u | (static_cast<uint32_t>(compare_function) & 0x7u) |
	       ((static_cast<uint32_t>(op) & 0x1u) << 8u) | ((static_cast<uint32_t>(op) & 0x6u) << 5u) |
	       ((static_cast<uint32_t>(cache_policy) & 0x3u) << 25u);
}

bool AgcIsInternalDataPacket(uint32_t cmd_id, const uint32_t* payload) {
	if (payload == nullptr || ((cmd_id >> 8u) & 0xffu) != Pm4::IT_SET_UCONFIG_REG ||
	    KEEL_PM4_R(cmd_id) != 1u || payload[0] != AGC_INTERNAL_DATA_REGISTER) {
		return false;
	}

	const auto size_dw = KEEL_PM4_LEN(cmd_id);
	if (size_dw == AGC_WAIT_USER_DATA_BEGIN_DW) {
		const auto tag = payload[1] & 0xffff0000u;
		return tag == AGC_WAIT_USER_DATA_BEGIN_32_TAG || tag == AGC_WAIT_USER_DATA_BEGIN_64_TAG ||
		       tag == AGC_MEM_SEMAPHORE_SIGNAL_BEGIN_TAG || tag == AGC_MEM_SEMAPHORE_WAIT_BEGIN_TAG;
	}

	return size_dw == AGC_INTERNAL_DATA_PACKET_SIZE_DW &&
	       (payload[1] == AGC_WAIT_USER_DATA_END_TAG || payload[1] == AGC_MEM_SEMAPHORE_END_TAG ||
	        payload[1] == AGC_DRAW_INDIRECT_MULTI_BEGIN_TAG ||
	        payload[1] == AGC_DRAW_INDIRECT_MULTI_END_TAG);
}

uint32_t* AgcDcbWaitRegMem(CommandBuffer* buf, uint8_t size, uint8_t compare_function,
                                         uint8_t op, uint8_t cache_policy,
                                         const volatile void* address, uint64_t reference,
                                         uint64_t mask, uint32_t poll_cycles) {


	KEEL_AGC_NOT_IMPL(buf == nullptr);
	if (size != 0 && size != 1) {
		KEEL_AGC_ERR(
		           "\t warning: unsupported size 0x%02" PRIx8 ", expected 0 (32b) or 1 (64b)\n",
		           size);
		return nullptr;
	}
	if (cache_policy > 3) {
		KEEL_AGC_ERR(
		           "\t warning: unsupported cache_policy 0x%02" PRIx8 ", expected 0..3\n",
		           cache_policy);
	}

	auto       address_value = Guest::Addr(address);
	bool wait32        = (size == 0);
	auto poll          = wait_reg_mem_poll_cycles_to_packet(poll_cycles);
	const auto wait_dw  = wait32 ? 7u : 9u;
	const auto total_dw =
	    AGC_WAIT_USER_DATA_BEGIN_DW + wait_dw + AGC_INTERNAL_DATA_PACKET_SIZE_DW;

	auto* cmd = buf->AllocateDW(total_dw);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KEEL_PM4(AGC_WAIT_USER_DATA_BEGIN_DW, Pm4::IT_SET_UCONFIG_REG, 1u);
	cmd[1] = AGC_INTERNAL_DATA_REGISTER;
	cmd[2] = (wait32 ? AGC_WAIT_USER_DATA_BEGIN_32_TAG : AGC_WAIT_USER_DATA_BEGIN_64_TAG) |
	         static_cast<uint32_t>((address_value >> 32u) & 0xffffu);
	cmd[3] = static_cast<uint32_t>(address_value);

	auto* wait = cmd + AGC_WAIT_USER_DATA_BEGIN_DW;
	auto* end  = wait + wait_dw;
	write_agc_internal_data_packet(end, AGC_WAIT_USER_DATA_END_TAG);

	if (wait32) {
		wait[0] = KEEL_PM4(7, Pm4::IT_WAIT_REG_MEM, 0u);
		wait[1] = wait_reg_mem32_control(compare_function, op, cache_policy);
		wait[2] = static_cast<uint32_t>(address_value) & ~0x3u;
		wait[3] = static_cast<uint32_t>(address_value >> 32u) & 0x3ffffu;
		wait[4] = static_cast<uint32_t>(reference);
		wait[5] = static_cast<uint32_t>(mask);
		wait[6] = poll;

		return cmd;
	}

	wait[0] = KEEL_PM4(9, Pm4::IT_WAIT_REG_MEM_64, 0u);
	wait[1] = wait_reg_mem64_control(compare_function, op, cache_policy);
	wait[2] = static_cast<uint32_t>(address_value) & ~0x7u;
	wait[3] = static_cast<uint32_t>(address_value >> 32u) & 0x3ffffu;
	wait[4] = static_cast<uint32_t>(reference);
	wait[5] = static_cast<uint32_t>(reference >> 32u);
	wait[6] = static_cast<uint32_t>(mask);
	wait[7] = static_cast<uint32_t>(mask >> 32u);
	wait[8] = poll;

	return cmd;
}

uint64_t AgcDcbWaitOnAddressGetSize(uint32_t size) {

	switch (size) {
		case 0: return 14u * 4u;
		case 1: return 16u * 4u;
		default: return 0;
	}
}

uint32_t* AgcDcbPushMarker(CommandBuffer* buf, const char* str, uint32_t /*color*/) {
	if (buf == nullptr) {
		return nullptr;
	}

	if (str == nullptr) {
		str = "";
	}

	const auto len            = strlen(str) + 1;
	const auto payload_dwords = static_cast<uint32_t>((len + 3) / 4);
	const auto size           = 1u + (payload_dwords == 0 ? 1u : payload_dwords);
	auto*      cmd            = buf->AllocateDW(size);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KEEL_PM4(size, Pm4::IT_NOP, Pm4::R_PUSH_MARKER);
	memset(cmd + 1, 0, static_cast<size_t>(size - 1) * sizeof(uint32_t));
	memcpy(cmd + 1, str, len);

	return cmd;
}

uint32_t* AgcDcbSetMarker(CommandBuffer* buf, const char* str, uint32_t color) {
	return AgcDcbPushMarker(buf, str, color);
}

uint32_t* AgcAcbSetMarker(CommandBuffer* buf, const char* str, uint32_t color) {
	return AgcDcbSetMarker(buf, str, color);
}

uint32_t* AgcAcbPushMarker(CommandBuffer* buf, const char* str, uint32_t color) {
	return AgcDcbPushMarker(buf, str, color);
}

uint32_t* AgcDcbPopMarker(CommandBuffer* buf) {
	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(2);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KEEL_PM4(2, Pm4::IT_NOP, Pm4::R_POP_MARKER);
	cmd[1] = 0;

	return cmd;
}

uint32_t* AgcAcbPopMarker(CommandBuffer* buf) {
	return AgcDcbPopMarker(buf);
}


} // namespace Keel::Agc
