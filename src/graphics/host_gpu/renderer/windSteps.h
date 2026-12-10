#pragma once

// nps5 wind detail (renderer/foliageLever.h `steps` rows, KYTY_WIND_STEPS; default off): some
// vertex programs integrate a plant's bend in N steps per branch, N an integer the game keeps in
// a constant buffer. A variant of such a program reads a smaller N.
//
// The variant is made in the GUEST words, before translation: the one scalar load of N becomes
// `s_mov_b32 <the load's register>, N` + `s_nop` (same size, so no branch moves). Every other load
// of that byte offset (a matrix row of another buffer, an unrelated scalar) stays as it is.
// The translator is not touched (its sources are part of the codegen identity).
//
// Key: the pins of ShaderVertexInputInfo (cb_pin_offsets, in the static key only when set). A pin
// word is `byte offset | n` with n = 1..3: real dword offsets have 0 in those bits, so the
// translator's own pins (the STILL option: every load of a dword) never match such a word, and a
// wind detail word never matches a load there.
//
// Pure (the decoder only), so tests/WindStepsTests.cpp needs no emulator and no GPU.

#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/shader.h"

#include <cstdint>
#include <span>
#include <vector>

namespace Libs::Graphics::WindSteps {

inline constexpr uint32_t kMaxSteps = 3; // the two low bits of a dword offset

[[nodiscard]] constexpr uint32_t PinWord(uint32_t offset, uint32_t steps) {
	return (offset & ~3u) | (steps & 3u);
}
[[nodiscard]] constexpr uint32_t PinSteps(uint32_t word) {
	return word & 3u;
}
[[nodiscard]] constexpr uint32_t PinOffset(uint32_t word) {
	return word & ~3u;
}

namespace Detail {

using namespace ShaderRecompiler::Decoder;

inline constexpr uint32_t kNoReg = ~0u;

// SGPR number of an operand (VCC_LO / VCC_HI as their encodings), kNoReg for anything else.
[[nodiscard]] inline uint32_t ScalarReg(const Operand& o) {
	switch (o.kind) {
		case OperandKind::Sgpr: return o.reg;
		case OperandKind::VccLo: return 106u;
		case OperandKind::VccHi: return 107u;
		default: return kNoReg;
	}
}

[[nodiscard]] inline bool Reads(const Instruction& inst, uint32_t reg) {
	const Operand* src[4] = {&inst.src0, &inst.src1, &inst.src2, &inst.src3};
	for (uint32_t i = 0; i < 4 && i < inst.src_count; i++)
		if (ScalarReg(*src[i]) == reg) return true;
	return false;
}

[[nodiscard]] inline bool Writes(const Instruction& inst, uint32_t reg) {
	for (const Operand* dst: {&inst.dst, &inst.dst2}) {
		const auto first = ScalarReg(*dst);
		if (first != kNoReg && reg >= first && reg - first < inst.data_dwords) return true;
	}
	return false;
}

// Straight-line code ends here. (Not `branch_target != 0`: the decoder fills that in for every
// SOPP instruction, s_waitcnt and s_nop included.)
[[nodiscard]] inline bool EndsRun(const Instruction& inst) {
	switch (inst.opcode) {
		case Opcode::S_BRANCH:
		case Opcode::S_CBRANCH_SCC0:
		case Opcode::S_CBRANCH_SCC1:
		case Opcode::S_CBRANCH_VCCZ:
		case Opcode::S_CBRANCH_VCCNZ:
		case Opcode::S_CBRANCH_EXECZ:
		case Opcode::S_CBRANCH_EXECNZ:
		case Opcode::S_SETPC_B64:
		case Opcode::S_ENDPGM: return true;
		default: return false;
	}
}

[[nodiscard]] inline bool NoRegisterOffset(const Operand& o) {
	return o.kind == OperandKind::Null ||
	       ((o.kind == OperandKind::IntegerInlineConstant ||
	         o.kind == OperandKind::LiteralConstant) &&
	        o.value == 0u);
}

// The value instruction `at` loads is an integer count: the first instruction that reads its
// register, before any branch or other write of it, converts it from int to float.
[[nodiscard]] inline bool LoadsCount(const std::vector<Instruction>& insts, size_t at) {
	const auto reg = ScalarReg(insts[at].dst);
	if (reg == kNoReg) return false;
	for (size_t i = at + 1; i < insts.size(); i++) {
		const auto& n = insts[i];
		if (Reads(n, reg))
			return n.opcode == Opcode::V_CVT_F32_I32 && ScalarReg(n.src0) == reg &&
			       !n.src0.negate && !n.src0.absolute;
		if (EndsRun(n) || Writes(n, reg)) return false;
	}
	return false;
}

} // namespace Detail

// The word index of the step-count load in `code`: the only single-dword scalar const-buffer load
// of byte `offset` (immediate offset) whose value is used as an integer count. False when there is
// none or more than one.
[[nodiscard]] inline bool FindLoad(std::span<const uint32_t> code, uint32_t offset,
                                   uint32_t& word_index) {
	using namespace Detail;
	Program program;
	DecodeProgram(code, program);
	uint32_t found = 0;
	for (size_t i = 0; i < program.instructions.size(); i++) {
		const auto& inst = program.instructions[i];
		if (inst.opcode != Opcode::S_BUFFER_LOAD_DWORD || inst.word_count != 2 ||
		    inst.offset != offset || !NoRegisterOffset(inst.src1) ||
		    !LoadsCount(program.instructions, i))
			continue;
		word_index = inst.pc / 4u;
		found++;
	}
	return found == 1 && word_index + 1 < code.size();
}

// `out` = `code` with that load replaced by the constant `steps` (1..kMaxSteps). False (out empty)
// when there is nothing to replace.
[[nodiscard]] inline bool Patch(std::span<const uint32_t> code, uint32_t offset, uint32_t steps,
                                std::vector<uint32_t>& out) {
	out.clear();
	uint32_t at = 0;
	if (steps == 0 || steps > kMaxSteps || !FindLoad(code, offset, at)) return false;
	out.assign(code.begin(), code.end());
	const uint32_t sdst = (code[at] >> 6u) & 0x7fu; // SMEM SDATA
	out[at]             = 0xBE800300u | (sdst << 16u) | (128u + steps); // s_mov_b32 sdst, steps
	out[at + 1]         = 0xBF800000u;                                  // s_nop 0
	return true;
}

// The wind detail pin of a vertex input info (0 = none).
[[nodiscard]] inline uint32_t PinOf(const ShaderVertexInputInfo& info) {
	for (uint32_t i = 0; i < info.cb_pin_count && i < 4u; i++)
		if (PinSteps(info.cb_pin_offsets[i]) != 0) return info.cb_pin_offsets[i];
	return 0;
}

// The words to translate for a vertex program with this input info: `code` itself, or a patched
// copy kept in `storage`.
[[nodiscard]] inline std::span<const uint32_t> CodeFor(std::span<const uint32_t>    code,
                                                       const ShaderVertexInputInfo* info,
                                                       std::vector<uint32_t>&       storage) {
	if (info == nullptr) return code;
	const auto pin = PinOf(*info);
	if (pin == 0 || !Patch(code, PinOffset(pin), PinSteps(pin), storage)) return code;
	return storage;
}

} // namespace Libs::Graphics::WindSteps
