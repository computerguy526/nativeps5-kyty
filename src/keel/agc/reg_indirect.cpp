// SPDX-License-Identifier: GPL-2.0-only
// Keel AGC (workstream D): a port of the matching functions of src/libs/agc.cpp (Kyty). The
// bytes they write must stay equal to Kyty's; tests/keel/KeelAgcDiffTests.cpp checks that.
#include "keel/agc/internal.h"

namespace Keel::Agc {



static bool is_native_reg_indirect_packet(const uint32_t* cmd, RegIndirectPacket type) {
	return ((cmd[0] >> 8u) & 0xffu) == reg_indirect_native_op(type);
}

static int reg_indirect_patch_set_address(uint32_t* cmd, uint64_t vaddr, RegIndirectPacket type) {
	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	if (is_native_reg_indirect_packet(cmd, type)) {
		cmd[1] = (cmd[1] & 0x3u) | (static_cast<uint32_t>(vaddr) & 0xfffffffcu);
		cmd[2] = static_cast<uint32_t>(vaddr >> 32u);
		return OK;
	}

	return GRAPHICS5_ERROR_INVALID_PACKET;
}

static int reg_indirect_patch_set_num_registers(uint32_t* cmd, uint32_t num_regs,
                                                RegIndirectPacket type) {
	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	if (is_native_reg_indirect_packet(cmd, type)) {
		cmd[4] = (cmd[4] & ~0x3fffu) | (num_regs & 0x3fffu);
		return OK;
	}

	return GRAPHICS5_ERROR_INVALID_PACKET;
}

static int reg_indirect_patch_add_registers(uint32_t* cmd, uint32_t num_regs,
                                            RegIndirectPacket type) {
	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	if (is_native_reg_indirect_packet(cmd, type)) {
		auto new_num_regs = ((cmd[4] & 0x3fffu) + num_regs) & 0x3fffu;
		cmd[4]            = (cmd[4] & ~0x3fffu) | new_num_regs;
		return OK;
	}

	return GRAPHICS5_ERROR_INVALID_PACKET;
}

int AgcSetCxRegIndirectPatchSetAddress(uint32_t*                      cmd,
                                                     const volatile ShaderRegister* regs) {


	KEEL_AGC_NOT_IMPL(cmd == nullptr);
	KEEL_AGC_NOT_IMPL(regs == nullptr);

	auto vaddr = Guest::Addr(regs);

	return reg_indirect_patch_set_address(cmd, vaddr, RegIndirectPacket::Cx);
}

int AgcSetShRegIndirectPatchSetAddress(uint32_t*                      cmd,
                                                     const volatile ShaderRegister* regs) {


	KEEL_AGC_NOT_IMPL(cmd == nullptr);
	KEEL_AGC_NOT_IMPL(regs == nullptr);

	auto vaddr = Guest::Addr(regs);

	return reg_indirect_patch_set_address(cmd, vaddr, RegIndirectPacket::Sh);
}

int AgcSetUcRegIndirectPatchSetAddress(uint32_t*                      cmd,
                                                     const volatile ShaderRegister* regs) {


	KEEL_AGC_NOT_IMPL(cmd == nullptr);
	KEEL_AGC_NOT_IMPL(regs == nullptr);

	auto vaddr = Guest::Addr(regs);

	return reg_indirect_patch_set_address(cmd, vaddr, RegIndirectPacket::Uc);
}

int AgcSetCxRegIndirectPatchSetNumRegisters(uint32_t* cmd, uint32_t num_regs) {


	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	return reg_indirect_patch_set_num_registers(cmd, num_regs, RegIndirectPacket::Cx);
}

int AgcSetShRegIndirectPatchSetNumRegisters(uint32_t* cmd, uint32_t num_regs) {


	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	return reg_indirect_patch_set_num_registers(cmd, num_regs, RegIndirectPacket::Sh);
}

int AgcSetUcRegIndirectPatchSetNumRegisters(uint32_t* cmd, uint32_t num_regs) {


	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	return reg_indirect_patch_set_num_registers(cmd, num_regs, RegIndirectPacket::Uc);
}

int AgcSetCxRegIndirectPatchAddRegisters(uint32_t* cmd, uint32_t num_regs) {


	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	return reg_indirect_patch_add_registers(cmd, num_regs, RegIndirectPacket::Cx);
}

int AgcSetShRegIndirectPatchAddRegisters(uint32_t* cmd, uint32_t num_regs) {


	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	return reg_indirect_patch_add_registers(cmd, num_regs, RegIndirectPacket::Sh);
}

int AgcSetUcRegIndirectPatchAddRegisters(uint32_t* cmd, uint32_t num_regs) {


	KEEL_AGC_NOT_IMPL(cmd == nullptr);

	return reg_indirect_patch_add_registers(cmd, num_regs, RegIndirectPacket::Uc);
}


} // namespace Keel::Agc
