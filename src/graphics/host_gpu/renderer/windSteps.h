#pragma once

// nps5 wind detail (renderer/foliageLever.h `steps` rows, KYTY_WIND_STEPS; default off): some
// vertex programs integrate a plant's bend in N steps per branch, N an integer the game keeps in
// a constant buffer, and scale the wind with a factor kept in the same buffer. A variant of such
// a program reads a smaller N, or has no wind at all (the plant still bends when something pushes
// it: that bend does not pass through the factor).
//
// The variant is made in the GUEST words, before translation, same size, so no branch moves:
//   count:  the one scalar load of N becomes `s_mov_b32 <the load's register>, N` + `s_nop`.
//   factor: every instruction that multiplies by the loaded factor becomes what it is for 0:
//           v_mul d,f,x -> v_mov d,0;  v_mad d,f,x,b -> v_mov d,b;  v_mac d,f,x -> s_nop.
//           Nothing then reads the wind waves, and the recompiler drops their code. (A load of 0
//           alone is the same picture but not the same cost: no compiler may fold 0 * x.)
// Every other load of those byte offsets (a matrix row of another buffer, an unrelated scalar)
// stays as it is. The translator is not touched (its sources are part of the codegen identity).
//
// Key: the pins of ShaderVertexInputInfo (cb_pin_offsets, in the static key only when set). A pin
// word is `byte offset | code`, code 1..2 = the count, 3 = the factor: real dword offsets have 0 in
// those bits, so the translator's own pins (the STILL option: every load of a dword) never match
// such a word, and a wind detail word never matches a load there.
//
// Pure (the decoder only), so tests/WindStepsTests.cpp needs no emulator and no GPU.

#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/shader.h"

#include <cstdint>
#include <span>
#include <vector>

namespace Libs::Graphics::WindSteps {

inline constexpr uint32_t kMaxSteps   = 2; // pin codes 1..kMaxSteps: the step count
inline constexpr uint32_t kFactorCode = 3; // pin code: the wind factor is 0

[[nodiscard]] constexpr uint32_t PinWord(uint32_t offset, uint32_t code) {
	return (offset & ~3u) | (code & 3u);
}
[[nodiscard]] constexpr uint32_t PinCode(uint32_t word) {
	return word & 3u;
}
[[nodiscard]] constexpr uint32_t PinOffset(uint32_t word) {
	return word & ~3u;
}

namespace Detail {

using namespace ShaderRecompiler::Decoder;

inline constexpr uint32_t kNoReg = ~0u;
inline constexpr uint32_t kSNop  = 0xBF800000u; // s_nop 0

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

// A scalar const-buffer load of the one dword at byte `offset`, immediate offset only.
[[nodiscard]] inline bool LoadsDword(const Instruction& inst, uint32_t offset) {
	return inst.opcode == Opcode::S_BUFFER_LOAD_DWORD && inst.word_count == 2 &&
	       inst.offset == offset && NoRegisterOffset(inst.src1) && ScalarReg(inst.dst) != kNoReg;
}

// The value instruction `at` loads is an integer count: the first instruction that reads its
// register, before any branch or other write of it, converts it from int to float.
[[nodiscard]] inline bool LoadsCount(const std::vector<Instruction>& insts, size_t at) {
	const auto reg = ScalarReg(insts[at].dst);
	for (size_t i = at + 1; i < insts.size(); i++) {
		const auto& n = insts[i];
		if (Reads(n, reg))
			return n.opcode == Opcode::V_CVT_F32_I32 && ScalarReg(n.src0) == reg &&
			       !n.src0.negate && !n.src0.absolute;
		if (EndsRun(n) || Writes(n, reg)) return false;
	}
	return false;
}

// What `inst`, which reads scalar `reg`, is when that register holds 0, in `inst`'s own number of
// words. False when `reg` is not simply a factor of a product there.
[[nodiscard]] inline bool WithZeroFactor(const Instruction& inst, uint32_t reg,
                                         uint32_t (&words)[2]) {
	const bool vop2 = inst.family == Family::VOP2 && inst.word_count == 1;
	const bool vop3 = inst.family == Family::VOP3 && inst.word_count == 2;
	if ((!vop2 && !vop3) || inst.dst.kind != OperandKind::Vgpr || inst.dst.reg > 255u) return false;
	if (ScalarReg(inst.src0) != reg && ScalarReg(inst.src1) != reg) return false;
	const uint32_t mov = 0x7E000200u | (inst.dst.reg << 17u); // v_mov_b32 dst, <src0 to come>
	words[1]           = kSNop;
	switch (inst.opcode) {
		case Opcode::V_MUL_F32: words[0] = mov | 128u; return true; // v_mov_b32 dst, 0
		case Opcode::V_MAD_F32:
		case Opcode::V_FMA_F32: {
			const uint32_t addend = (inst.raw[1] >> 18u) & 0x1ffu; // the same 9-bit coding
			if (!vop3 || ScalarReg(inst.src2) == reg || inst.src2.negate || inst.src2.absolute ||
			    inst.dst.clamp || inst.dst.omod != 0 || addend == 255u)
				return false;
			words[0] = mov | addend;
			return true;
		}
		case Opcode::V_MAC_F32:
		case Opcode::V_FMAC_F32:
			if (inst.dst.clamp || inst.dst.omod != 0) return false;
			words[0] = kSNop;
			return true;
		default: return false;
	}
}

// Every instruction that reads what instruction `at` loads (up to the next write of the register)
// takes it as a factor: their indices. Empty when one does not, or none reads it.
[[nodiscard]] inline std::vector<size_t> FactorReaders(const std::vector<Instruction>& insts,
                                                       size_t                          at) {
	std::vector<size_t> out;
	const auto          reg = ScalarReg(insts[at].dst);
	for (size_t i = at + 1; i < insts.size(); i++) {
		const auto& n = insts[i];
		if (Reads(n, reg)) {
			uint32_t words[2];
			if (!WithZeroFactor(n, reg, words)) return {};
			out.push_back(i);
		}
		if (Writes(n, reg)) break;
	}
	return out;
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
		if (!LoadsDword(inst, offset) || !LoadsCount(program.instructions, i)) continue;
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
	out[at + 1]         = Detail::kSNop;
	return true;
}

// `out` = `code` with the wind factor 0: the only single-dword load of byte `offset` whose every
// reader multiplies by it; those readers are replaced. False (out empty) when there is none, or
// more than one. `readers` (optional) gets their number.
[[nodiscard]] inline bool PatchFactor(std::span<const uint32_t> code, uint32_t offset,
                                      std::vector<uint32_t>& out, uint32_t* readers = nullptr) {
	using namespace Detail;
	out.clear();
	Program program;
	DecodeProgram(code, program);
	const auto&         insts = program.instructions;
	std::vector<size_t> uses;
	uint32_t            reg = kNoReg;
	for (size_t i = 0; i < insts.size(); i++) {
		if (!LoadsDword(insts[i], offset)) continue;
		auto found = FactorReaders(insts, i);
		if (found.empty()) continue;
		if (!uses.empty()) return false;
		uses = std::move(found);
		reg  = ScalarReg(insts[i].dst);
	}
	if (uses.empty()) return false;
	out.assign(code.begin(), code.end());
	for (const size_t i: uses) {
		uint32_t words[2];
		if (!WithZeroFactor(insts[i], reg, words)) continue; // FactorReaders checked it
		for (uint32_t w = 0; w < insts[i].word_count; w++)
			out[insts[i].pc / 4u + w] = words[w];
	}
	if (readers != nullptr) *readers = static_cast<uint32_t>(uses.size());
	return true;
}

// This vertex input info has a wind detail pin.
[[nodiscard]] inline bool HasPin(const ShaderVertexInputInfo& info) {
	for (uint32_t i = 0; i < info.cb_pin_count && i < 4u; i++)
		if (PinCode(info.cb_pin_offsets[i]) != 0) return true;
	return false;
}

// The words to translate for a vertex program with this input info: `code` itself, or a patched
// copy kept in `storage`.
[[nodiscard]] inline std::span<const uint32_t> CodeFor(std::span<const uint32_t>    code,
                                                       const ShaderVertexInputInfo* info,
                                                       std::vector<uint32_t>&       storage) {
	if (info == nullptr || !HasPin(*info)) return code;
	for (uint32_t i = 0; i < info->cb_pin_count && i < 4u; i++) {
		const uint32_t        offset  = PinOffset(info->cb_pin_offsets[i]);
		const uint32_t        pin     = PinCode(info->cb_pin_offsets[i]);
		bool                  patched = false;
		std::vector<uint32_t> next;
		if (pin == kFactorCode)
			patched = PatchFactor(code, offset, next);
		else if (pin != 0)
			patched = Patch(code, offset, pin, next);
		if (!patched) continue;
		storage = std::move(next);
		code    = storage;
	}
	return code;
}

} // namespace Libs::Graphics::WindSteps
