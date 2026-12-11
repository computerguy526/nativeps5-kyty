// SPDX-License-Identifier: GPL-2.0-only
// Keel AGC (workstream D): a port of the matching functions of src/libs/agc.cpp (Kyty). The
// bytes they write must stay equal to Kyty's; tests/keel/KeelAgcDiffTests.cpp checks that.
#include "keel/agc/internal.h"

namespace Keel::Agc {

uint32_t* AgcCbNop(CommandBuffer* buf, uint32_t size_in_dwords) {
	if (buf == nullptr || size_in_dwords == 0) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(size_in_dwords);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KEEL_PM4(size_in_dwords, Pm4::IT_NOP, Pm4::R_ZERO);

	return cmd;
}

uint32_t AgcCbNopGetSize(uint32_t size_in_dwords) {
	return 4u * size_in_dwords;
}

uint32_t* AgcCbDispatch(CommandBuffer* buf, uint32_t thread_group_x,
                                      uint32_t thread_group_y, uint32_t thread_group_z,
                                      uint32_t modifier) {

	if (buf == nullptr) {
		return nullptr;
	}

	auto* cmd = buf->AllocateDW(5);

	if (cmd == nullptr) {
		return nullptr;
	}

	cmd[0] = KEEL_PM4(5, Pm4::IT_DISPATCH_DIRECT, 0u);
	cmd[1] = thread_group_x;
	cmd[2] = thread_group_y;
	cmd[3] = thread_group_z;
	cmd[4] = (modifier & 0xa038u) | 0x41u;

	return cmd;
}

uint32_t AgcCbDispatchGetSize() {

	return 20;
}

static constexpr uint32_t BranchPacketSizeDw = 14;

static void write_branch_target(uint32_t* words, uint64_t address, uint8_t cache_policy,
                                 uint32_t size_in_dwords) {
	words[0] = (words[0] & 0x3u) | (static_cast<uint32_t>(address) & ~0x3u);
	words[1] = static_cast<uint32_t>(address >> 32u);
	words[2] = (words[2] & 0xcff00000u) | (size_in_dwords & 0xfffffu) |
	           ((static_cast<uint32_t>(cache_policy) & 0x3u) << 28u);
}

uint64_t AgcCbBranchGetSize() {
	return BranchPacketSizeDw * sizeof(uint32_t);
}

int AgcBranchPatchSetThenTarget(uint32_t* cmd, uint8_t cache_policy,
                                               const volatile uint32_t* target,
                                               uint32_t size_in_dwords) {
	KEEL_AGC_NOT_IMPL(cmd == nullptr);
	if (((cmd[0] >> 8u) & 0xffu) != Pm4::IT_INDIRECT_BUFFER) {
		return GRAPHICS5_ERROR_INVALID_PACKET;
	}
	write_branch_target(cmd + 8, Guest::Addr(target), cache_policy, size_in_dwords);
	return OK;
}

uint32_t* AgcCbBranch(CommandBuffer* buf, uint8_t mode, uint8_t compare_function,
                                    const volatile uint64_t* compare_addr, uint64_t mask,
                                    uint64_t reference, uint8_t cache_policy1,
                                    const volatile uint32_t* buffer1, uint32_t size_in_dwords1,
                                    uint8_t cache_policy2, const volatile uint32_t* buffer2,
                                    uint32_t size_in_dwords2) {


	KEEL_AGC_NOT_IMPL(buf == nullptr);

	auto* cmd = buf->AllocateDW(BranchPacketSizeDw);

	if (cmd == nullptr) {
		KEEL_AGC_ERR( "\t failed to allocate branch packet\n");
		return nullptr;
	}

	const auto compare_vaddr = Guest::Addr(compare_addr);
	const auto then_vaddr    = Guest::Addr(buffer1);
	const auto else_vaddr    = Guest::Addr(buffer2);

	cmd[0]  = KEEL_PM4(BranchPacketSizeDw, Pm4::IT_INDIRECT_BUFFER, 0u);
	cmd[1]  = (mode & 0x3u) | ((static_cast<uint32_t>(compare_function) & 0x7u) << 8u);
	cmd[2]  = static_cast<uint32_t>(compare_vaddr & 0xfffffff8u);
	cmd[3]  = static_cast<uint32_t>((compare_vaddr >> 32u) & 0xffffffffu);
	cmd[4]  = static_cast<uint32_t>(mask & 0xffffffffu);
	cmd[5]  = static_cast<uint32_t>((mask >> 32u) & 0xffffffffu);
	cmd[6]  = static_cast<uint32_t>(reference & 0xffffffffu);
	cmd[7]  = static_cast<uint32_t>((reference >> 32u) & 0xffffffffu);
	std::fill(cmd + 8, cmd + BranchPacketSizeDw, 0u);
	write_branch_target(cmd + 8, then_vaddr, cache_policy1, size_in_dwords1);
	write_branch_target(cmd + 11, else_vaddr, cache_policy2, size_in_dwords2);

	return cmd;
}

uint32_t* AgcCbSetShRegisterRangeDirect(CommandBuffer* buf, uint32_t offset,
                                                      const uint32_t* values, uint32_t num_values) {

	KEEL_AGC_NOT_IMPL(buf == nullptr);

	auto* cmd = buf->AllocateDW(num_values + 2);

	if (cmd == nullptr) {
		KEEL_AGC_ERR( "\t failed to allocate set-register-range command\n");
		return nullptr;
	}

	cmd[0] = KEEL_PM4(num_values + 2, Pm4::IT_SET_SH_REG, 0u);
	cmd[1] = offset & 0xffffu;

	if (values != nullptr) {
		memcpy(cmd + 2, values, static_cast<size_t>(num_values) * 4);
	}

	return cmd;
}

uint32_t AgcCbSetShRegisterRangeDirectGetSize(uint32_t num_values) {


	return 4u * num_values + 8u;
}

uint32_t* AgcCbSetShRegistersDirect(CommandBuffer*                 buf,
                                                  const volatile ShaderRegister* regs,
                                                  uint32_t                       num_regs) {
	if (num_regs == 0) {
		return nullptr;
	}

	KEEL_AGC_NOT_IMPL(buf == nullptr);
	KEEL_AGC_NOT_IMPL(regs == nullptr);

	// The copy guards against regs aliasing the command memory written below; short lists (the
	// common case, called ~75k times per second) stay on the stack.
	std::array<ShaderRegister, 64>  inline_regs {};
	std::vector<ShaderRegister>     heap_regs;
	std::span<ShaderRegister>       local_regs;
	if (num_regs <= inline_regs.size()) {
		local_regs = std::span<ShaderRegister>(inline_regs.data(), num_regs);
	} else {
		heap_regs.resize(num_regs);
		local_regs = heap_regs;
	}
	for (uint32_t i = 0; i < num_regs; i++) {
		local_regs[i].offset = regs[i].offset;
		local_regs[i].value  = regs[i].value;
	}

	uint32_t* first_cmd        = nullptr;
	uint32_t  run_start_index  = 0;
	uint32_t  run_start_offset = local_regs[0].offset;
	uint32_t  prev_offset      = run_start_offset;

	for (uint32_t i = 1; i <= num_regs; i++) {
		const bool flush = (i == num_regs || local_regs[i].offset != prev_offset + 1u);

		if (flush) {
			const auto run_count = i - run_start_index;
			auto*      cmd       = buf->AllocateDW(run_count + 2u);

			if (cmd == nullptr) {
				KEEL_AGC_ERR(
				           "\t failed to allocate set-sh-registers-direct command\n");
				return first_cmd;
			}

			if (first_cmd == nullptr) {
				first_cmd = cmd;
			}

			cmd[0] = KEEL_PM4(run_count + 2u, Pm4::IT_SET_SH_REG, 0u);
			cmd[1] = run_start_offset & 0xffffu;

			for (uint32_t j = 0; j < run_count; j++) {
				cmd[j + 2u] = local_regs[run_start_index + j].value;
			}

			if (i < num_regs) {
				run_start_index  = i;
				run_start_offset = local_regs[i].offset;
			}
		}

		if (i < num_regs) {
			prev_offset = local_regs[i].offset;
		}
	}

	return first_cmd;
}

uint32_t* AgcCbSetUcRegistersDirect(CommandBuffer*                 buf,
                                                  const volatile ShaderRegister* regs,
                                                  uint32_t                       num_regs) {


	if (num_regs == 0) {
		return nullptr;
	}

	KEEL_AGC_NOT_IMPL(buf == nullptr);
	KEEL_AGC_NOT_IMPL(regs == nullptr);

	// Original implementation stages register values in a temporary DWORD array. It reads each new run only
	// after the preceding run has been allocated, so preserve that ordering around grow callbacks.
	std::vector<uint32_t> values(num_regs);
	values[0] = regs[0].value;

	uint32_t* first_cmd        = nullptr;
	uint32_t  run_start_index  = 0;
	uint32_t  run_start_offset = regs[0].offset;
	uint32_t  prev_offset      = run_start_offset;
	uint32_t  i                = 1;

	for (;;) {
		if (i < num_regs) {
			const auto offset = regs[i].offset;
			if (offset == prev_offset + 1u) {
				values[i]   = regs[i].value;
				prev_offset = offset;
				i++;
				continue;
			}
		}

		const auto run_count = i - run_start_index;
		auto*      cmd       = buf->AllocateDW(run_count + 2u);

		if (cmd != nullptr) {
			if (first_cmd == nullptr) {
				first_cmd = cmd;
			}

			cmd[0] = KEEL_PM4(run_count + 2u, Pm4::IT_SET_UCONFIG_REG, 0u);
			cmd[1] = run_start_offset & 0xffffu;
			memcpy(cmd + 2, values.data() + run_start_index,
			       static_cast<size_t>(run_count) * sizeof(uint32_t));
		} else {
			KEEL_AGC_ERR(
			           "\t failed to allocate set-uc-registers-direct command\n");
		}

		if (i == num_regs) {
			return first_cmd;
		}

		// Original implementation skips an intermediate run whose grow callback fails, then keeps scanning.
		run_start_index  = i;
		run_start_offset = regs[i].offset;
		prev_offset      = run_start_offset;
		values[i]        = regs[i].value;
		i++;
	}
}

int AgcDebugRaiseException(uint32_t exception_id) {


	return OK;
}

uint32_t* AgcCbReleaseMem(CommandBuffer* buf, uint8_t action, uint16_t gcr_cntl,
                                        uint8_t dst, uint8_t cache_policy,
                                        const volatile Label* address, uint8_t data_sel,
                                        uint64_t data, uint16_t gds_offset, uint16_t gds_size,
                                        uint8_t interrupt, uint32_t interrupt_ctx_id) {

	KEEL_AGC_NOT_IMPL(buf == nullptr);
	KEEL_AGC_NOT_IMPL(dst > 1);
	KEEL_AGC_NOT_IMPL(data_sel != 0 && data_sel != 1 && data_sel != 2 && data_sel != 3 &&
	                     data_sel != 5);
	KEEL_AGC_NOT_IMPL(interrupt > 4);

	auto* cmd = buf->AllocateDW(8);

	if (cmd == nullptr) {
		KEEL_AGC_ERR( "\t failed to allocate release_mem packet\n");
		return nullptr;
	}

	auto packet_gcr_cntl = static_cast<uint32_t>(gcr_cntl);
	if ((packet_gcr_cntl & 0x300u) == 0x100u) {
		packet_gcr_cntl |= 0x200u;
	}

	auto address_value = Guest::Addr(address);
	auto packet_data   = data;
	if ((interrupt & 0x7u) == 4u) {
		address_value = 0;
		packet_data   = 0;
	} else if ((data_sel & 0x7u) == 5u) {
		packet_data = static_cast<uint64_t>(gds_offset) | (static_cast<uint64_t>(gds_size) << 16u);
	}

	const uint32_t packet_action      = static_cast<uint32_t>(action) & 0x3fu;
	const uint32_t packet_event_index = (action >= 0x2fu ? 6u : 5u);

	cmd[0] = KEEL_PM4(8, Pm4::IT_NOP, Pm4::R_RELEASE_MEM);
	cmd[1] = packet_action | (packet_event_index << 8u) | ((packet_gcr_cntl & 0xfffu) << 12u) |
	         ((static_cast<uint32_t>(cache_policy) & 0x3u) << 25u);
	cmd[2] = ((static_cast<uint32_t>(dst) & 0x3u) << 16u) |
	         ((static_cast<uint32_t>(interrupt) & 0x7u) << 24u) |
	         ((static_cast<uint32_t>(data_sel) & 0x7u) << 29u);
	cmd[3] = static_cast<uint32_t>(address_value & 0xfffffffcu);
	cmd[4] = static_cast<uint32_t>((address_value >> 32u) & 0xffffffffu);
	cmd[5] = static_cast<uint32_t>(packet_data & 0xffffffffu);
	cmd[6] = static_cast<uint32_t>((packet_data >> 32u) & 0xffffffffu);
	cmd[7] = interrupt_ctx_id & 0x07ffffffu;
	return cmd;
}

uint32_t AgcCbQueueEndOfPipeActionGetSize() {

	return 32;
}


} // namespace Keel::Agc
