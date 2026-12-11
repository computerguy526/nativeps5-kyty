// SPDX-License-Identifier: GPL-2.0-only
// Keel AGC (workstream D): a port of the matching functions of src/libs/agc.cpp (Kyty). The
// bytes they write must stay equal to Kyty's; tests/keel/KeelAgcDiffTests.cpp checks that.
#include "keel/agc/internal.h"

namespace Keel::Agc {

uint32_t* AgcAcbRewind(CommandBuffer* buf, uint8_t initial_state, uint8_t offload) {
	auto* cmd = AgcDcbRewind(buf, initial_state);
	if (cmd != nullptr) {
		cmd[1] |= (static_cast<uint32_t>(offload & 0x1u) << 24u);
	}
	return cmd;
}

uint32_t* AgcAcbWaitRegMem(CommandBuffer* buf, uint8_t size, uint8_t compare_function,
                                         uint8_t cache_policy, const volatile void* address,
                                         uint64_t reference, uint64_t mask, uint32_t poll_cycles) {
	return AgcDcbWaitRegMem(buf, size, compare_function, 0, cache_policy, address, reference, mask,
	                        poll_cycles);
}

uint32_t* AgcAcbMemSemaphore(CommandBuffer* buf, const volatile void* address,
                                           uint8_t mailbox, uint8_t signal_type, uint8_t op) {
	KEEL_AGC_NOT_IMPL(op != 6u && op != 7u);

	auto* cmd =
	    buf->AllocateDW(AGC_WAIT_USER_DATA_BEGIN_DW + AGC_INTERNAL_DATA_PACKET_SIZE_DW + 4u);
	if (cmd == nullptr) {
		return nullptr;
	}

	const auto address_value = Guest::Addr(address); // nps5: guest value of a host pointer
	const bool signal        = (op == 6u);
	cmd[0]                   = KEEL_PM4(AGC_WAIT_USER_DATA_BEGIN_DW, Pm4::IT_SET_UCONFIG_REG, 1u);
	cmd[1]                   = AGC_INTERNAL_DATA_REGISTER;
	cmd[2] = (signal ? AGC_MEM_SEMAPHORE_SIGNAL_BEGIN_TAG : AGC_MEM_SEMAPHORE_WAIT_BEGIN_TAG) |
	         static_cast<uint32_t>((address_value >> 32u) & 0xffffu);
	cmd[3] = static_cast<uint32_t>(address_value);

	// A signal pads with a NOP header where a wait ends with its end marker.
	auto* semaphore = cmd + AGC_WAIT_USER_DATA_BEGIN_DW;
	if (signal) {
		semaphore[0] = KEEL_PM4(AGC_INTERNAL_DATA_PACKET_SIZE_DW, Pm4::IT_NOP, 0u);
		semaphore += AGC_INTERNAL_DATA_PACKET_SIZE_DW;
	}
	semaphore[0] = KEEL_PM4(4, Pm4::IT_MEM_SEMAPHORE, 0u);
	semaphore[1] = static_cast<uint32_t>(address_value) & ~0x7u;
	semaphore[2] = static_cast<uint32_t>(address_value >> 32u);
	semaphore[3] = (static_cast<uint32_t>(op) << 29u) | ((signal_type & 0x1u) << 20u) |
	               ((mailbox & 0x1u) << 16u);
	if (!signal) {
		write_agc_internal_data_packet(semaphore + 4, AGC_MEM_SEMAPHORE_END_TAG);
	}

	return cmd;
}

uint64_t AgcAcbWaitOnAddressGetSize(uint8_t size) {

	return AgcDcbWaitOnAddressGetSize(size);
}

uint32_t* AgcAcbDmaData(CommandBuffer* buf, uint8_t dst, uint8_t dst_cache_policy,
                                      uint64_t dst_address_or_offset, uint8_t src,
                                      uint8_t  src_cache_policy,
                                      uint64_t src_address_or_offset_or_immediate,
                                      uint32_t num_bytes, uint8_t wait_for_previous,
                                      uint8_t write_confirm) {
	if (buf == nullptr) {
		return nullptr;
	}

	auto src_address = src_address_or_offset_or_immediate;
	switch (src) {
		case 0x14: src_address = 0x30174u; break;
		case 0x24: src_address = 0x3017cu; break;
		case 0x25: src_address = 0x30184u; break;
		default: break;
	}

	auto* cmd = buf->AllocateDW(7);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KEEL_PM4(7, Pm4::IT_DMA_DATA, 0u);
	cmd[1] = ((static_cast<uint32_t>(src_cache_policy) & 0x3u) << 13u) |
	         ((static_cast<uint32_t>(dst) & 0x3u) << 20u) |
	         ((static_cast<uint32_t>(dst_cache_policy) & 0x3u) << 25u) |
	         ((static_cast<uint32_t>(src) & 0x3u) << 29u);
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

uint32_t* AgcAcbCopyData(CommandBuffer* buf, uint8_t dst, uint8_t dst_cache_policy,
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
	cmd[1] = (static_cast<uint32_t>(src) & 0xfu) | ((static_cast<uint32_t>(dst) & 0xfu) << 8u) |
	         ((static_cast<uint32_t>(src_cache_policy) & 0x3u) << 13u) |
	         ((static_cast<uint32_t>(item_size) & 0x1u) << 16u) |
	         ((static_cast<uint32_t>(write_confirm) & 0x1u) << 20u) |
	         ((static_cast<uint32_t>(dst_cache_policy) & 0x3u) << 25u);
	cmd[2] = static_cast<uint32_t>(src_address_or_immediate & 0xffffffffu);
	cmd[3] = static_cast<uint32_t>((src_address_or_immediate >> 32u) & 0xffffffffu);
	cmd[4] = static_cast<uint32_t>(dst_address & 0xffffffffu);
	cmd[5] = static_cast<uint32_t>((dst_address >> 32u) & 0xffffffffu);

	return cmd;
}

uint64_t AgcAcbCopyDataGetSize() {

	return AgcDcbCopyDataGetSize();
}

uint32_t* AgcAcbDispatchIndirect(CommandBuffer*       buf,
                                               const volatile void* indirect_args,
                                               uint32_t             modifier) {


	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(4);

	if (cmd == nullptr) {
		return nullptr;
	}

	const auto args_addr = Guest::Addr(indirect_args);

	cmd[0] = KEEL_PM4(4, Pm4::IT_DISPATCH_INDIRECT, 0u);
	cmd[1] = static_cast<uint32_t>(args_addr & 0xffffffffu);
	cmd[2] = static_cast<uint32_t>((args_addr >> 32u) & 0xffffffffu);
	cmd[3] = (modifier & 0xa038u) | 0x41u;

	return cmd;
}

uint32_t* AgcAcbWriteData(CommandBuffer* buf, uint8_t dst, uint8_t cache_policy,
                                        uint64_t address_or_offset, const void* data,
                                        uint32_t num_dwords, uint8_t increment,
                                        uint8_t write_confirm) {
	if (buf == nullptr || data == nullptr || num_dwords == 0u || num_dwords > 0x3ffdu) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(4u + num_dwords);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KEEL_PM4(4u + num_dwords, Pm4::IT_WRITE_DATA, 0u);
	cmd[1] = ((static_cast<uint32_t>(dst) & 0xfu) << 8u) |
	         ((static_cast<uint32_t>(increment) & 0x1u) << 16u) |
	         ((dst == 0u ? 0u : static_cast<uint32_t>(write_confirm) & 0x1u) << 20u) |
	         ((static_cast<uint32_t>(cache_policy) & 0x3u) << 25u);
	cmd[2] = static_cast<uint32_t>(address_or_offset);
	cmd[3] = static_cast<uint32_t>(address_or_offset >> 32u);

	memcpy(cmd + 4, data, static_cast<size_t>(num_dwords) * 4u);

	return cmd;
}


} // namespace Keel::Agc
