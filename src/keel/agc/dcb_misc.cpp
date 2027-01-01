// SPDX-License-Identifier: GPL-2.0-only
// Keel AGC (workstream D): a port of the matching functions of src/libs/agc.cpp (Kyty). The
// bytes they write must stay equal to Kyty's; tests/keel/KeelAgcDiffTests.cpp checks that.
#include "keel/agc/internal.h"

namespace Keel::Agc {

uint32_t* AgcDcbStallCommandBufferParser(CommandBuffer* buf) {

	KEEL_AGC_NOT_IMPL(buf == nullptr);

	auto* cmd = buf->AllocateDW(2);

	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	cmd[0] = KEEL_PM4(2, Pm4::IT_PFP_SYNC_ME, 0u);
	cmd[1] = 0;

	return cmd;
}

uint32_t* AgcDcbCopyData(CommandBuffer* buf, uint8_t dst, uint8_t dst_cache_policy,
                                       uint64_t dst_address, uint8_t src, uint8_t src_cache_policy,
                                       uint64_t src_address_or_immediate, uint8_t item_size,
                                       uint8_t write_confirm) {


	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(6);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KEEL_PM4(6, Pm4::IT_COPY_DATA, 0u);
	cmd[1] = ((static_cast<uint32_t>(src) >> 1u) & 0xfu) |
	         (((static_cast<uint32_t>(dst) >> 1u) & 0xfu) << 8u) |
	         ((static_cast<uint32_t>(src_cache_policy) & 0x3u) << 13u) |
	         ((static_cast<uint32_t>(item_size) & 0x1u) << 16u) |
	         ((static_cast<uint32_t>(write_confirm) & 0x1u) << 20u) |
	         ((static_cast<uint32_t>(dst_cache_policy) & 0x3u) << 25u) |
	         ((static_cast<uint32_t>(src) & 0x1u) << 30u);
	cmd[2] = static_cast<uint32_t>(src_address_or_immediate & 0xffffffffu);
	cmd[3] = static_cast<uint32_t>((src_address_or_immediate >> 32u) & 0xffffffffu);
	cmd[4] = static_cast<uint32_t>(dst_address & 0xffffffffu);
	cmd[5] = static_cast<uint32_t>((dst_address >> 32u) & 0xffffffffu);

	return cmd;
}

uint64_t AgcDcbCopyDataGetSize() {

	return 6 * sizeof(uint32_t);
}

uint32_t* AgcDcbDmaData(CommandBuffer* buf, uint8_t engine, uint8_t dst,
                                      uint8_t dst_cache_policy, uint64_t dst_address_or_offset,
                                      uint8_t src, uint8_t src_cache_policy,
                                      uint64_t src_address_or_offset_or_immediate,
                                      uint32_t num_bytes, uint8_t wait_for_previous,
                                      uint8_t write_confirm, uint8_t block_engine) {
	if (buf == nullptr) {
		return nullptr;
	}

	auto src_address = src_address_or_offset_or_immediate;
	switch (src) {
		case 0x14: src_address = (engine == 1u ? 0x30148u : 0x30174u); break;
		case 0x24: src_address = (engine == 1u ? 0x30150u : 0x3017cu); break;
		case 0x64: src_address = (engine == 1u ? 0x30158u : 0x30184u); break;
		default: break;
	}

	auto* cmd = buf->AllocateDW(7);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KEEL_PM4(7, Pm4::IT_DMA_DATA, 0u);
	cmd[1] = (static_cast<uint32_t>(engine) & 0x1u) |
	         ((static_cast<uint32_t>(src_cache_policy) & 0x3u) << 13u) |
	         ((static_cast<uint32_t>(dst) & 0x3u) << 20u) |
	         ((static_cast<uint32_t>(dst_cache_policy) & 0x3u) << 25u) |
	         ((static_cast<uint32_t>(src) & 0x3u) << 29u) |
	         ((static_cast<uint32_t>(block_engine) & 0x1u) << 31u);
	cmd[2] = static_cast<uint32_t>(src_address & 0xffffffffu);
	cmd[3] = static_cast<uint32_t>((src_address >> 32u) & 0xffffffffu);
	cmd[4] = static_cast<uint32_t>(dst_address_or_offset & 0xffffffffu);
	cmd[5] = static_cast<uint32_t>((dst_address_or_offset >> 32u) & 0xffffffffu);
	cmd[6] = (num_bytes & 0x03ffffffu) | ((static_cast<uint32_t>(src) & 0x4u) << 24u) |
	         ((static_cast<uint32_t>(dst) & 0x4u) << 25u) |
	         ((static_cast<uint32_t>(src) & 0x8u) << 25u) |
	         ((static_cast<uint32_t>(dst) & 0x8u) << 26u) |
	         ((static_cast<uint32_t>(wait_for_previous) & 0x1u) << 30u) |
	         ((static_cast<uint32_t>(write_confirm) & 0x1u) << 31u);

	return cmd;
}

uint32_t* AgcDcbJump(CommandBuffer* buf, uint8_t mode, uint8_t cache_policy,
                                   const uint32_t* target, uint32_t size_in_dwords) {


	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(4);

	if (cmd == nullptr) {
		return nullptr;
	}

	auto vaddr = Guest::Addr(target);

	cmd[0] = KEEL_PM4(4, Pm4::IT_INDIRECT_BUFFER, 0u);
	cmd[1] = static_cast<uint32_t>(vaddr) & ~0x3u;
	cmd[2] = static_cast<uint32_t>(vaddr >> 32u);
	cmd[3] = 0x0f200000u | ((static_cast<uint32_t>(cache_policy) & 0x3u) << 28u) |
	         ((static_cast<uint32_t>(mode) & 0x1u) << 20u) | (size_in_dwords & 0xfffffu);

	return cmd;
}

uint32_t AgcDcbJumpGetSize() {

	return 16;
}

uint32_t AgcDcbRewindGetSize() {

	return 8;
}

uint32_t* AgcDcbRewind(CommandBuffer* buf, uint32_t initial_state) {


	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(2);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KEEL_PM4(2, Pm4::IT_REWIND, 0u);
	cmd[1] = (initial_state & 0x1u) << 31u;

	return cmd;
}

uint32_t* AgcDcbSetPredication(CommandBuffer* buf, uint8_t condition, uint8_t op,
                                             uint8_t wait_op, const volatile void* address,
                                             uint32_t count_in_dwords) {


	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(4);

	if (cmd == nullptr) {
		return nullptr;
	}

	auto addr = Guest::Addr(address);

	cmd[0] = KEEL_PM4(4, Pm4::IT_SET_PREDICATION, 0u);
	cmd[1] = ((static_cast<uint32_t>(condition) & 0x1u) << 8u) |
	         ((static_cast<uint32_t>(wait_op) & 0x1u) << 12u) |
	         ((static_cast<uint32_t>(op) & 0x7u) << 16u);
	cmd[2] = static_cast<uint32_t>(addr) & ~0xfu;
	cmd[3] = static_cast<uint32_t>(addr >> 32u);

	(void)count_in_dwords;

	return cmd;
}

uint32_t* AgcDcbSetIndexSize_0600(CommandBuffer* buf, uint32_t arg1, uint32_t arg2,
                                             uint32_t arg3) {


	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(3);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = 0xc0017a00u;
	cmd[1] = 0x20000243u;

	uint32_t word8 = 0x400u;
	word8 |= (arg1 & 0x3u);
	word8 |= (arg2 & 0x3u) << 6u;
	word8 |= (arg3 & 0x1u) << 14u;

	cmd[2] = word8;

	return cmd;
}

int AgcDmaDataPatchSetDstAddressOrOffset(uint32_t* cmd,
                                                       uint64_t  dst_address_or_offset) {
	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	auto op = (cmd[0] >> 8u) & 0xffu;
	if (op == Pm4::IT_DMA_DATA) {
		cmd[4] = static_cast<uint32_t>(dst_address_or_offset & 0xffffffffu);
		cmd[5] = static_cast<uint32_t>((dst_address_or_offset >> 32u) & 0xffffffffu);
		return OK;
	}

	return GRAPHICS5_ERROR_INVALID_PACKET;
}

int AgcDmaDataPatchSetSrcAddressOrOffsetOrImmediate(
    uint32_t* cmd, uint64_t src_address_or_offset_or_immediate) {
	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	auto op = (cmd[0] >> 8u) & 0xffu;
	if (op == Pm4::IT_DMA_DATA) {
		cmd[2] = static_cast<uint32_t>(src_address_or_offset_or_immediate & 0xffffffffu);
		cmd[3] = static_cast<uint32_t>((src_address_or_offset_or_immediate >> 32u) & 0xffffffffu);
		return OK;
	}

	return GRAPHICS5_ERROR_INVALID_PACKET;
}

uint32_t AgcGetPacketSize(uint32_t* packet) {
	return Pm4::PacketSizeDw(packet[0]);
}

int AgcSetPacketPredication(uint32_t* packet, uint32_t predication) {



	packet[0] = (packet[0] & ~1u) | (static_cast<uint8_t>(predication) == 1 ? 1u : 0u);

	return OK;
}

int AgcSetNop(uint32_t* packet) {

	const auto size = AgcGetPacketSize(packet);

	packet[0] = (packet[0] & 0xffff0003u) | (Pm4::IT_NOP << 8u);
	// Prevent the disabled payload from being treated as an executable marker.
	if (size > 1 && (packet[1] & 0xffff0000u) == 0x68750000u) {
		packet[1] &= 0xffffu;
	}

	return OK;
}

int AgcSetRangePredication(uint32_t* start, const volatile uint32_t* end,
                                         uint32_t predication) {


	auto* packet    = start;
	auto* range_end = const_cast<uint32_t*>(reinterpret_cast<const volatile uint32_t*>(end));
	auto  packet_va = Guest::Addr(packet);
	auto  end_va    = Guest::Addr(range_end);

	if (packet_va >= end_va) {
		return OK;
	}

	const uint32_t predication_bit = (static_cast<uint8_t>(predication) == 1 ? 1u : 0u);
	while (packet_va < end_va) {
		const auto cmd_id = packet[0];
		packet[0]         = (cmd_id & ~1u) | predication_bit;

		packet_va += Pm4::PacketSizeDw(cmd_id) * sizeof(uint32_t);
		// Keel fix (Kyty reinterprets the GUEST address as a host pointer here, which only works
		// with bias 0): step back through the bias. Identical results where Kyty works.
		packet = Guest::Ptr<uint32_t>(packet_va);
	}

	return OK;
}

int AgcRewindPatchSetRewindState(uint32_t* cmd, uint8_t state) {
	if (((cmd[0] >> 8u) & 0xffu) != Pm4::IT_REWIND) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	cmd[1] = (cmd[1] & 0x7fffffffu) | (static_cast<uint32_t>(state) << 31u);
	return OK;
}

int AgcCondExecPatchSetEnd(uint32_t* cmd, const volatile uint32_t* buffer) {


	if (cmd == nullptr || buffer == nullptr) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	auto op = (cmd[0] >> 8u) & 0xffu;
	if (op != Pm4::IT_COND_EXEC) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	auto* packet_end = cmd + 5;
	auto* range_end  = const_cast<uint32_t*>(reinterpret_cast<const volatile uint32_t*>(buffer));
	if (range_end < packet_end) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	auto num_dwords = static_cast<uint64_t>(range_end - packet_end);
	if (num_dwords > 0x3fffu) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	cmd[4] = (cmd[4] & ~0x3fffu) | static_cast<uint32_t>(num_dwords);
	return OK;
}

int AgcCondExecPatchSetCommandAddress(uint32_t*                cmd,
                                                    const volatile uint32_t* command) {


	if (cmd == nullptr || command == nullptr) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	auto op = (cmd[0] >> 8u) & 0xffu;
	if (op != Pm4::IT_COND_EXEC || (Guest::Addr(command) & 0x3u) != 0) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}

	auto addr = Guest::Addr(command);
	cmd[1]    = (cmd[1] & 0x3u) | (static_cast<uint32_t>(addr) & 0xfffffffcu);
	cmd[2]    = static_cast<uint32_t>(addr >> 32u);

	return OK;
}

uint32_t* AgcDcbWriteData(CommandBuffer* buf, uint8_t dst, uint8_t cache_policy,
                                        uint64_t address_or_offset, const void* data,
                                        uint32_t num_dwords, uint8_t increment,
                                        uint8_t write_confirm) {


	if (buf == nullptr || data == nullptr) {
		KEEL_AGC_ERR( "\t invalid arguments\n");
		return nullptr;
	}
	if ((4 + num_dwords - 2u) > 0x3fffu) {
		KEEL_AGC_ERR( "\t packet is too large\n");
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(4 + num_dwords);

	if (cmd == nullptr) {
		KEEL_AGC_ERR( "\t failed to allocate command\n");
		return nullptr;
	}

	const auto dst_value = static_cast<uint32_t>(dst);
	const auto write_confirm_value =
	    (dst == 0u ? 0u : (static_cast<uint32_t>(write_confirm) & 0x1u));

	cmd[0] = KEEL_PM4(4 + num_dwords, Pm4::IT_WRITE_DATA, 0u);
	cmd[1] = ((dst_value & 0x1u) << 30u) | ((dst_value & 0x1eu) << 7u) |
	         ((static_cast<uint32_t>(increment) & 0x1u) << 16u) | (write_confirm_value << 20u) |
	         ((static_cast<uint32_t>(cache_policy) & 0x3u) << 25u);
	cmd[2] = static_cast<uint32_t>(address_or_offset) & ~0x3u;
	cmd[3] = static_cast<uint32_t>(address_or_offset >> 32u);

	memcpy(cmd + 4, data, static_cast<size_t>(num_dwords) * 4);

	return cmd;
}

uint32_t AgcDcbWriteDataGetSize(uint32_t num_dwords) {


	return 4u * num_dwords + 16u;
}

uint32_t* AgcDcbGetLodStats(CommandBuffer* buf, uint8_t cache_policy,
                                          const volatile void* buffer,
                                          uint32_t buffer_size_in_bytes, uint32_t reset_count,
                                          uint8_t force_reset, uint8_t report_and_reset,
                                          uint32_t reporting_interval_in_100k_clocks) {


	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(5);

	if (cmd == nullptr) {
		return nullptr;
	}

	const auto buffer_addr = Guest::Addr(buffer);

	cmd[0] = KEEL_PM4(5, Pm4::IT_GET_LOD_STATS, 0u);
	cmd[1] = buffer_size_in_bytes;
	cmd[2] = static_cast<uint32_t>(buffer_addr & 0xffffffc0u);
	cmd[3] = static_cast<uint32_t>((buffer_addr >> 32u) & 0xffffffffu);
	cmd[4] = ((static_cast<uint32_t>(cache_policy) & 0x3u) << 28u) |
	         ((static_cast<uint32_t>(report_and_reset) & 0x1u) << 19u) |
	         ((static_cast<uint32_t>(force_reset) & 0x1u) << 18u) | ((reset_count & 0xffu) << 10u) |
	         ((reporting_interval_in_100k_clocks & 0xffu) << 2u);

	return cmd;
}


} // namespace Keel::Agc
