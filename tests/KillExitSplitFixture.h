#pragma once
// Synthetic programs and a small scalar interpreter for the KYTY_KILL_EXITS_SHADERS rewrite
// (graphics/host_gpu/renderer/pipeline/killExitSplit.h). Used by shaderCfgTests.cpp. No game
// data: the programs are hand-assembled with the shape of an AMD pixel shader whose discards
// end the wave early (a live mask, kill branches before, inside and after a loop, one shared
// kill tail).
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace KillExitFixture {

namespace SR = Libs::Graphics::ShaderRecompiler;

constexpr uint32_t Sop1(uint32_t op, uint32_t dst, uint32_t src) {
	return 0x80000000u | (0x7du << 23u) | ((dst & 0x7fu) << 16u) | ((op & 0xffu) << 8u) | (src & 0xffu);
}
constexpr uint32_t Sop2(uint32_t op, uint32_t dst, uint32_t src0, uint32_t src1) {
	return 0x80000000u | ((op & 0x7fu) << 23u) | ((dst & 0x7fu) << 16u) | ((src1 & 0xffu) << 8u) |
	       (src0 & 0xffu);
}
constexpr uint32_t Sopc(uint32_t op, uint32_t src0, uint32_t src1) {
	return 0x80000000u | (0x7eu << 23u) | ((op & 0x7fu) << 16u) | ((src1 & 0xffu) << 8u) | (src0 & 0xffu);
}
constexpr uint32_t Sopp(uint32_t op, uint32_t simm = 0) {
	return 0x80000000u | (0x7fu << 23u) | ((op & 0x7fu) << 16u) | (simm & 0xffffu);
}
// EXP (GFX10): word 0 = en | target << 4 | compr << 10 | done << 11 | vm << 12 | 0x3e << 26.
constexpr uint32_t Exp0(uint32_t en, bool done, bool vm) {
	return 0xf8000000u | (en & 0xfu) | (done ? 1u << 11u : 0u) | (vm ? 1u << 12u : 0u);
}

constexpr uint32_t Exec      = 126;
constexpr uint32_t Zero      = 128;
constexpr uint32_t One       = 129;
constexpr uint32_t MovB32    = 0x03;
constexpr uint32_t MovB64    = 0x04;
constexpr uint32_t AddI32    = 0x02;
constexpr uint32_t Andn2B64  = 0x15;
constexpr uint32_t CmpEqU32  = 0x06;
constexpr uint32_t CmpLtU32  = 0x0a;
constexpr uint32_t Nop       = 0x00;
constexpr uint32_t Endpgm    = 0x01;
constexpr uint32_t Branch    = 0x02;
constexpr uint32_t Scc0      = 0x04;

// Registers of the fixture: live mask s[32:33], loop counter s29, trip count s28, the iteration
// that runs the in-loop kill s50, kill lanes s[36:37] (before the loop), s[38:39] (after), a
// queue s[40:47] shifted every iteration (the in-loop kill takes s[40:41]).
enum class Variant {
	Glyph,           // the shape the rewrite is for
	MaskWritten,     // the loop also writes the live mask (must be refused)
	ExportInLoop,    // the loop exports (a side effect; must be refused)
	NoLoop,          // kill branches before and after, no loop
};

// SOPP branch at word index `at` to word index `to`.
inline uint32_t BranchTo(uint32_t op, uint32_t at, uint32_t to) {
	return Sopp(op, static_cast<uint16_t>(static_cast<int32_t>(to) - static_cast<int32_t>(at) - 1));
}

inline std::vector<uint32_t> Build(Variant variant) {
	std::vector<uint32_t> w;
	struct Fix {
		size_t   at;
		uint32_t op;
		int      label;
	};
	std::vector<Fix> fixes;
	enum Label { K, Header, Skip, Exit, LabelCount };
	std::array<uint32_t, LabelCount> labels {};
	const auto branch = [&](uint32_t op, int label) {
		fixes.push_back({w.size(), op, label});
		w.push_back(0);
	};
	w.push_back(Sop1(MovB64, 32, Exec));      // live mask = exec
	w.push_back(Sop2(Andn2B64, 32, 32, 36));  // discard (before the loop)
	branch(Scc0, K);
	if (variant != Variant::NoLoop) {
		w.push_back(Sop1(MovB32, 29, Zero));
		labels[Header] = static_cast<uint32_t>(w.size());
		w.push_back(Sopc(CmpLtU32, 29, 28));
		branch(Scc0, Exit);
		w.push_back(Sopc(CmpEqU32, 29, 50));
		branch(Scc0, Skip);
		w.push_back(Sop2(Andn2B64, 32, 32, 40)); // discard (inside the loop, in a selection)
		branch(Scc0, K);
		labels[Skip] = static_cast<uint32_t>(w.size());
		if (variant == Variant::MaskWritten) w.push_back(Sop1(MovB64, 32, 32));
		if (variant == Variant::ExportInLoop) {
			w.push_back(Exp0(0, false, false) | (9u << 4u)); // null export, not done
			w.push_back(0);
		}
		w.push_back(Sop1(MovB64, 40, 42));
		w.push_back(Sop1(MovB64, 42, 44));
		w.push_back(Sop1(MovB64, 44, 46));
		w.push_back(Sop2(AddI32, 29, 29, One));
		branch(Branch, Header);
	}
	labels[Exit] = static_cast<uint32_t>(w.size());
	w.push_back(Sop2(Andn2B64, 32, 32, 38)); // discard (after the loop)
	branch(Scc0, K);
	w.push_back(Sop1(MovB64, Exec, 32));
	w.push_back(Exp0(0xf, true, true));
	w.push_back(0x03020100u); // v0..v3
	w.push_back(Sopp(Endpgm));
	labels[K] = static_cast<uint32_t>(w.size());
	w.push_back(Sop1(MovB64, Exec, Zero));
	w.push_back(Exp0(0, true, true));
	w.push_back(0);
	w.push_back(Sopp(Endpgm));
	// A metadata-like trailer after the code (it must stay after the rewritten code).
	w.push_back(0x30306c73u);
	w.push_back(0x00000020u);
	for (const auto& f: fixes) {
		w[f.at] = BranchTo(f.op, static_cast<uint32_t>(f.at), labels[static_cast<size_t>(f.label)]);
	}
	return w;
}

struct Inputs {
	uint64_t exec = 0;
	uint64_t before = 0, after = 0;
	std::array<uint64_t, 4> queue {};
	uint32_t trips = 0, kill_iteration = 0;
};

struct Outcome {
	bool     finished = false;   // reached S_ENDPGM within the step bound
	uint64_t valid    = ~0ull;   // exec at the last export with the valid mask (none: all valid)
	uint64_t color    = 0;       // exec at the colour export (0: none)
	uint32_t steps    = 0;
	bool     unknown  = false;   // an instruction the interpreter does not model

	// What the pixels show: the lanes that keep a colour (Kyty: a lane without the valid mask
	// is killed at return).
	[[nodiscard]] uint64_t Visible() const { return valid & color; }
};

// Interprets the scalar subset the fixture (and the rewrite) uses.
inline Outcome Run(std::span<const uint32_t> code, const Inputs& in, uint32_t max_steps = 10000) {
	SR::Decoder::Program program;
	SR::Decoder::DecodeProgram(code, program);
	std::array<uint32_t, 128> s {};
	uint64_t                  exec = in.exec;
	bool                      scc  = false;
	const auto set64 = [&](uint32_t reg, uint64_t v) {
		s[reg]     = static_cast<uint32_t>(v);
		s[reg + 1] = static_cast<uint32_t>(v >> 32u);
	};
	const auto get64 = [&](uint32_t reg) { return uint64_t {s[reg]} | (uint64_t {s[reg + 1]} << 32u); };
	set64(36, in.before);
	set64(38, in.after);
	for (uint32_t i = 0; i < 4; i++) set64(40 + 2 * i, in.queue[i]);
	s[28] = in.trips;
	s[50] = in.kill_iteration;
	using SR::Decoder::Opcode;
	using SR::Decoder::OperandKind;
	const auto value64 = [&](const SR::Decoder::Operand& op) -> uint64_t {
		switch (op.kind) {
			case OperandKind::Sgpr: return get64(op.reg);
			case OperandKind::ExecLo: return exec;
			case OperandKind::IntegerInlineConstant: return static_cast<uint64_t>(static_cast<int64_t>(op.signed_val));
			default: return 0;
		}
	};
	const auto value32 = [&](const SR::Decoder::Operand& op) -> uint32_t {
		switch (op.kind) {
			case OperandKind::Sgpr: return s[op.reg];
			case OperandKind::IntegerInlineConstant: return op.value;
			default: return 0;
		}
	};
	const auto write64 = [&](const SR::Decoder::Operand& op, uint64_t v) {
		if (op.kind == OperandKind::ExecLo) exec = v;
		else if (op.kind == OperandKind::Sgpr) set64(op.reg, v);
	};
	Outcome out;
	size_t  index = 0;
	const auto jump = [&](uint32_t pc) {
		for (size_t i = 0; i < program.instructions.size(); i++) {
			if (program.instructions[i].pc == pc) {
				index = i;
				return true;
			}
		}
		return false;
	};
	while (out.steps++ < max_steps) {
		if (index >= program.instructions.size()) return out;
		const auto& inst = program.instructions[index++];
		switch (inst.opcode) {
			case Opcode::S_MOV_B32: s[inst.dst.reg] = value32(inst.src0); break;
			case Opcode::S_MOV_B64: write64(inst.dst, value64(inst.src0)); break;
			case Opcode::S_ANDN2_B64: {
				const auto r = value64(inst.src0) & ~value64(inst.src1);
				write64(inst.dst, r);
				scc = r != 0;
				break;
			}
			case Opcode::S_ADD_I32: {
				const auto a = static_cast<int64_t>(static_cast<int32_t>(value32(inst.src0)));
				const auto b = static_cast<int64_t>(static_cast<int32_t>(value32(inst.src1)));
				const auto r = a + b;
				s[inst.dst.reg] = static_cast<uint32_t>(r);
				scc = r > INT32_MAX || r < INT32_MIN;
				break;
			}
			case Opcode::S_CMP_LT_U32: scc = value32(inst.src0) < value32(inst.src1); break;
			case Opcode::S_CMP_EQ_U32: scc = value32(inst.src0) == value32(inst.src1); break;
			case Opcode::S_CMP_EQ_U64: scc = value64(inst.src0) == value64(inst.src1); break;
			case Opcode::S_CBRANCH_SCC0:
				if (!scc && !jump(inst.branch_target)) return out;
				break;
			case Opcode::S_CBRANCH_SCC1:
				if (scc && !jump(inst.branch_target)) return out;
				break;
			case Opcode::S_BRANCH:
				if (!jump(inst.branch_target)) return out;
				break;
			case Opcode::S_NOP: break;
			case Opcode::EXP:
				if (inst.exp.vm) out.valid = exec;
				if (inst.exp.en != 0u) out.color = exec;
				break;
			case Opcode::S_ENDPGM: out.finished = true; return out;
			default: out.unknown = true; return out;
		}
	}
	return out;
}

// Every combination of a small input grid; returns the number of runs whose visible lanes
// differ (or that did not finish) between `a` and `b`.
inline uint32_t CompareOnGrid(std::span<const uint32_t> a, std::span<const uint32_t> b, uint32_t& runs,
                              uint32_t& killed_in_loop) {
	constexpr uint64_t masks[] = {0ull, 0xfull, 0x00ff00ffull, 0xffffffffffffffffull};
	constexpr uint64_t execs[] = {0xfull, 0xffff0000ffffull, 0xffffffffffffffffull};
	uint32_t           bad     = 0;
	runs = killed_in_loop = 0;
	for (const auto exec: execs)
		for (const auto before: masks)
			for (const auto after: {0ull, 0xffffffffffffffffull})
				for (const auto q0: masks)
					for (const auto q1: {0ull, 0xffffffffffffffffull})
						for (uint32_t trips = 0; trips <= 3; trips++)
							for (uint32_t kill_at = 0; kill_at <= 2; kill_at++) {
								Inputs in {.exec = exec, .before = before, .after = after,
								           .queue = {q0, q1, q0, q1}, .trips = trips,
								           .kill_iteration = kill_at};
								const auto x = Run(a, in);
								const auto y = Run(b, in);
								runs++;
								if (!x.finished || !y.finished || x.unknown || y.unknown ||
								    x.Visible() != y.Visible()) {
									bad++;
								}
								// The case the rewrite changes: every lane dies inside the loop.
								const uint64_t live = exec & ~before;
								const uint64_t qk   = kill_at % 2 == 0 ? q0 : q1;
								if (live != 0 && kill_at < trips && (live & ~qk) == 0) killed_in_loop++;
							}
	return bad;
}

} // namespace KillExitFixture
