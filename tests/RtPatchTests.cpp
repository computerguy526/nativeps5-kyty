// rt_patch_tests: the native ray tracing patch (KYTY_RT_HW, RayTracingPatch.h)
// on a synthetic decoded program with the structure of Miles Morales'
// sce::Psr 2.0 traversal loops (a scalar TLAS walk, a per-lane BLAS walk, a
// leaf with a closest-hit update). Checks what the site finder reads from the
// structure (the ray, the TLAS source, the registers of the instance setup, the
// leaf and the accepted hit) and that the rewrite keeps every branch target
// valid, in both the plain and the verifying form. The same for the wave32 loop
// of ASTRO's PLAYROOM (PsrClosestWave32): the site fields, one rejected program
// per reason the finder gives, the rewrite's layout, and a CPU mirror of
// rt_tlas_walk.comp's decode of the 160-byte instance record.

#include "graphics/shader/recompiler/frontend/decode/RayTracingPatch.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>
#include <vector>

namespace D = Libs::Graphics::ShaderRecompiler::Decoder;

namespace {

int g_failures = 0;

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "RtPatchTests: failed: %s\n", text);
		g_failures++;
	}
}

D::Operand S(uint32_t reg) {
	D::Operand o;
	o.kind  = D::OperandKind::Sgpr;
	o.reg   = reg;
	o.value = reg;
	return o;
}

D::Operand V(uint32_t reg) {
	D::Operand o;
	o.kind  = D::OperandKind::Vgpr;
	o.reg   = reg;
	o.value = reg;
	return o;
}

D::Operand K(int32_t value) {
	D::Operand o;
	o.kind       = value >= -16 && value <= 64 ? D::OperandKind::IntegerInlineConstant
	                                           : D::OperandKind::LiteralConstant;
	o.value      = static_cast<uint32_t>(value);
	o.signed_val = value;
	return o;
}

D::Operand Kind(D::OperandKind kind) {
	D::Operand o;
	o.kind = kind;
	return o;
}

// Builds a program: instructions get consecutive pcs (4 bytes each); branch
// targets are labels resolved at the end.
class Builder {
public:
	D::Instruction& Add(D::Opcode opcode, D::Operand dst = {}, D::Operand src0 = {},
	                    D::Operand src1 = {}) {
		D::Instruction inst;
		inst.opcode = opcode;
		inst.dst    = dst;
		inst.src0   = src0;
		inst.src1   = src1;
		inst.family = D::Family::SOP2;
		m_insts.push_back(inst);
		return m_insts.back();
	}
	void Branch(D::Opcode opcode, int label) {
		Add(opcode).family = D::Family::SOPP;
		m_branches.push_back({m_insts.size() - 1, label});
	}
	void Label(int label) { m_labels.push_back({label, m_insts.size()}); }
	D::Instruction& Last() { return m_insts.back(); }

	D::Program Finish() {
		D::Program program;
		for (size_t i = 0; i < m_insts.size(); i++) {
			m_insts[i].pc         = static_cast<uint32_t>(i * 4);
			m_insts[i].word_count = 1;
		}
		for (const auto& [index, label]: m_branches) {
			const auto found = std::find_if(m_labels.begin(), m_labels.end(), [&](const auto& l) { return l.first == label; });
			m_insts[index].branch_target = static_cast<uint32_t>(found->second * 4);
		}
		program.instructions = m_insts;
		return program;
	}

private:
	std::vector<D::Instruction>         m_insts;
	std::vector<std::pair<size_t, int>> m_branches;
	std::vector<std::pair<int, size_t>> m_labels;
};

enum Labels { Header = 1, Box, Skip, Pop, Exit, Blas, Triangle, LeafEnd, Push };

D::Program MilesLikeProgram() {
	using O = D::Opcode;
	Builder b;
	const auto vcc  = Kind(D::OperandKind::VccLo);
	const auto exec = Kind(D::OperandKind::ExecLo);
	b.Add(O::S_LOAD_DWORDX4, S(64), S(12)).offset        = 544; // the V# of the TLAS header
	b.Add(O::S_BUFFER_LOAD_DWORDX2, S(76), S(64)).offset = 80;  // the header address
	b.Add(O::S_BFE_U64, S(28), S(76), K(0x280008));        // the TLAS T#
	b.Add(O::S_MOV_B32, S(37), K(37));                     // the root
	b.Add(O::S_MOV_B32, S(80), K(0));                      // the stack pointer
	b.Add(O::V_MOV_B32, V(21),
	      K(0x501502f9)); // t max 1e10 (the entry instruction)
	b.Label(Header);
	b.Add(O::S_MOV_B64, S(8), exec);
	b.Label(Push);
	b.Add(O::S_AND_B32, vcc, S(37), K(7));
	b.Add(O::S_ADD_I32, vcc, vcc, K(-4));
	b.Add(O::S_CMP_LE_U32, {}, vcc, K(2));
	b.Branch(O::S_CBRANCH_SCC1, Box);
	b.Add(O::S_CMP_LG_U32, {}, K(-1), S(37));
	b.Add(O::S_AND_SAVEEXEC_B64, S(14), vcc);
	b.Branch(O::S_CBRANCH_EXECZ, Skip);
	// The instance setup: mask test, BLAS root.
	b.Add(O::S_LOAD_DWORDX2, S(8), S(40)).offset = 56;
	b.Branch(O::S_CBRANCH_SCC0, Skip);
	b.Add(O::V_MOV_B32, V(20), S(8));
	// The BLAS walk.
	b.Label(Blas);
	b.Add(O::IMAGE_BVH_INTERSECT_RAY, V(16), V(20), S(32));
	b.Add(O::V_AND_B32, V(1), K(7), V(20));
	b.Add(O::V_CMP_LT_U32, vcc, K(3), V(1));
	b.Add(O::S_AND_SAVEEXEC_B64, S(42), vcc);
	b.Branch(O::S_CBRANCH_EXECZ, Triangle);
	b.Add(O::S_NOP); // the box children pushes
	b.Label(Triangle);
	b.Add(O::S_ANDN2_B64, exec, S(42), exec);
	b.Branch(O::S_CBRANCH_EXECZ, LeafEnd);
	// The leaf code: alpha test counter, accepted hit.
	b.Add(O::V_ADD_NC_U32, V(73), K(1), V(73));
	b.Add(O::V_CMPX_NE_U32, exec, K(0), V(18));
	b.Branch(O::S_CBRANCH_EXECZ, LeafEnd);
	b.Add(O::V_MOV_B32, V(21), V(1));
	b.Add(O::V_MOV_B32, V(14), V(3));
	b.Add(O::V_MOV_B32, V(15), V(65));
	b.Add(O::V_MOV_B32, V(54), V(2));
	b.Add(O::V_MOV_B32, V(55), V(20));
	b.Add(O::V_MOV_B32, V(7), S(40));
	b.Add(O::V_MOV_B32, V(8), S(41));
	b.Label(LeafEnd);
	b.Add(O::S_MOV_B64, exec, S(42));
	b.Add(O::BUFFER_LOAD_DWORDX2, V(1), V(3), S(8));
	b.Add(O::V_MOV_B32, V(20), V(1));
	b.Branch(O::S_CBRANCH_EXECNZ, Blas);
	b.Label(Skip);
	b.Add(O::S_MOV_B64, exec, S(14));
	b.Branch(O::S_BRANCH, Pop);
	// The TLAS box test.
	b.Label(Box);
	b.Add(O::V_MOV_B32, V(1), S(37));
	{
		auto& test = b.Add(O::IMAGE_BVH_INTERSECT_RAY, V(16), V(1), S(28));

		const uint32_t nsa[] = {21, 60, 62, 61, 81, 88, 9, 56, 57, 58};
		test.image_nsa_dwords = 3;
		std::copy(std::begin(nsa), std::end(nsa), test.image_nsa_addr);
	}
	b.Branch(O::S_BRANCH, Push);
	// The stack pop.
	b.Label(Pop);
	b.Add(O::S_CMP_LG_U32, {}, K(0), S(80));
	b.Branch(O::S_CBRANCH_SCC0, Exit);
	b.Add(O::S_ADD_I32, S(80), S(80), K(-1));
	b.Add(O::V_READLANE_B32, S(37), V(59), S(80));
	b.Branch(O::S_BRANCH, Header);
	b.Label(Exit);
	b.Add(O::V_CMP_NE_U32, vcc, K(-1), V(54));
	b.Add(O::S_ENDPGM);
	return b.Finish();
}

size_t CountOpcode(const D::Program& program, D::Opcode opcode) {
	return static_cast<size_t>(std::count_if(program.instructions.begin(), program.instructions.end(),
	                                         [&](const D::Instruction& inst) { return inst.opcode == opcode; }));
}

bool BranchesValid(const D::Program& program) {
	for (size_t i = 0; i < program.instructions.size(); i++) {
		const auto& inst = program.instructions[i];
		if (i + 1 < program.instructions.size() && program.instructions[i + 1].pc != inst.pc + inst.word_count * 4) {
			return false;
		}
		if (!D::IsDirectBranch(inst.opcode)) {
			continue;
		}
		const bool found = std::any_of(program.instructions.begin(), program.instructions.end(),
		                               [&](const D::Instruction& other) { return other.pc == inst.branch_target; });
		if (!found) {
			return false;
		}
	}
	return true;
}

const D::Instruction* At(const D::Program& program, uint32_t pc) {
	for (const auto& inst: program.instructions) {
		if (inst.pc == pc) {
			return &inst;
		}
	}
	return nullptr;
}

void TestFinder() {
	const auto      program = MilesLikeProgram();
	D::RayTracingPatch patch;
	Check(D::DeriveRayTracingPatch(program, patch), "the Miles-like traversal is recognized");
	Check(patch.sites.size() == 1, "one site");
	if (patch.sites.size() != 1) {
		std::fprintf(stderr, "report:%s\n", patch.report.c_str());
		return;
	}
	const auto& site = patch.sites[0];
	Check(patch.user_sgpr == 12 && patch.vsharp_offset == 544 && patch.header_offset == 80 && patch.root == 37,
	      "TLAS source: V# at user s[12:13] + 544, header at its base + 80, root 37");
	Check(site.loop_pc == 6 * 4 && site.entry_pc == 5 * 4, "loop header and entry");
	Check(site.node_sgpr == 37 && site.header_sgpr == 76, "node and header SGPRs");
	Check(site.t_max == 21 && site.origin[0] == 60 && site.origin[1] == 62 && site.origin[2] == 61 &&
	          site.direction[0] == 81 && site.direction[1] == 88 && site.direction[2] == 9,
	      "ray registers from the TLAS test's NSA addresses");
	Check(site.leaf_node == 20 && site.leaf_word == 2, "BLAS node VGPR and leaf entry info word");
	Check(site.result_t == 21 && site.result_u == 14 && site.result_v == 15 && site.result_word == 54 &&
	          site.result_node == 55 && site.result_instance == 7,
	      "accepted hit registers");
	Check(site.alpha_counter == 73, "alpha test counter");
	Check(site.stack_sgpr == 80 && site.stack_value == 0, "stack pointer and its entry value");
	Check(site.cull_exit_pc == At(program, site.cull_exit_pc)->pc &&
	          At(program, site.cull_exit_pc)->opcode == D::Opcode::S_MOV_B64,
	      "cull exit at the instance skip");
	Check(At(program, site.exit_pc) != nullptr && At(program, site.exit_pc)->opcode == D::Opcode::V_CMP_NE_U32,
	      "exit after the loop");

	// A traversal without the leaf's accepted hit is not a site.
	auto broken = program;
	for (auto& inst: broken.instructions) {
		if (inst.opcode == D::Opcode::V_CMPX_NE_U32) {
			inst.opcode = D::Opcode::V_CMP_NE_U32;
		}
	}
	D::RayTracingPatch none;
	Check(!D::DeriveRayTracingPatch(broken, none) && none.unmatched == 1,
	      "a loop without an accepted hit is rejected");
}

void TestRewrite(bool verify) {
	auto            program = MilesLikeProgram();
	const auto      before  = program.instructions.size();
	D::RayTracingPatch patch;
	if (!D::DeriveRayTracingPatch(program, patch)) {
		Check(false, "derive for the rewrite");
		return;
	}
	Check(D::ApplyRayTracingPatch(patch, program, verify), "the patch applies");
	Check(BranchesValid(program), "pcs are consecutive and every branch target exists");
	Check(program.ray_tracing_source.valid && program.ray_tracing_source.user_sgpr == 12 &&
	          program.ray_tracing_source.vsharp_offset == 544 && program.ray_tracing_source.header_offset == 80,
	      "the TLAS source is recorded");
	Check(CountOpcode(program, D::Opcode::RT_INIT) == 1 && CountOpcode(program, D::Opcode::RT_SELECT) == 1 &&
	          CountOpcode(program, D::Opcode::RT_LEAF) == 1 && CountOpcode(program, D::Opcode::RT_RESOLVE) == 2 &&
	          CountOpcode(program, D::Opcode::RT_EXIT) == 1,
	      "the pseudo instructions of one site");
	// The guest loop stays (fallback), the BLAS test gets one copy, the setup and leaf ranges one each.
	Check(CountOpcode(program, D::Opcode::IMAGE_BVH_INTERSECT_RAY) == 3, "two guest BVH tests plus the leaf copy");
	Check(program.instructions.size() > before, "native code inserted");
	// Every moved guest instruction keeps its guest pc.
	Check(std::all_of(program.instructions.begin(), program.instructions.end(),
	                  [](const D::Instruction& inst) {
		                  return inst.family == D::Family::Unknown || inst.guest_pc != UINT32_MAX ||
		                         (inst.family == D::Family::SOPP && inst.guest_pc == UINT32_MAX);
	                  }),
	      "guest instructions carry their guest pc");
	if (verify) {
		Check(CountOpcode(program, D::Opcode::RT_VERIFY_SAVE) == 2 && CountOpcode(program, D::Opcode::RT_VERIFY_CHECK) == 1,
		      "verify: snapshot, save and check");
		// The guest loop's exit branch goes to the check, which precedes the guest exit instruction.
		const auto check = std::find_if(program.instructions.begin(), program.instructions.end(),
		                                [](const D::Instruction& inst) { return inst.opcode == D::Opcode::RT_VERIFY_CHECK; });
		Check(check != program.instructions.end() && (check + 1)->opcode == D::Opcode::V_CMP_NE_U32,
		      "verify: the check is right before the exit");
		bool redirected = false;
		for (const auto& inst: program.instructions) {
			redirected |= inst.opcode == D::Opcode::S_CBRANCH_SCC0 && check != program.instructions.end() &&
			              inst.branch_target == check->pc;
		}
		Check(redirected, "verify: the stack pop's exit branch reaches the check");
	} else {
		Check(CountOpcode(program, D::Opcode::RT_VERIFY_SAVE) == 0, "no verify code without verify");
	}
}


// The wave32 loop (pcs are 4 * index). Mutation k changes one instruction so
// Derive32 (or the direct TLAS source) fails with reason k; 0 is the accepted
// program.
enum class W32 {
	None,
	EntryBranch,
	NoBoxBlock,
	NoInstanceBranch,
	BranchInNodeTests,
	NoBlasLoop,
	NoBlasTest,
	NoTMax,
	NoLeafEnd,
	BranchInLeaf,
	NoSelect,
	NoSpareVgpr,
	NoTlasTest,
	OtherTMax,
	NoTSharp,
	NoStackPop,
	ExitBeforeLoop,
	NoRoot,
	UserWritten,
};

enum W32Labels { WHeader = 1, WBox, WSkip, WPop, WExit, WBlasLoop, WBlasBox };

D::Program Wave32Program(W32 m = W32::None) {
	using O = D::Opcode;
	Builder    b;
	const auto vcc  = Kind(D::OperandKind::VccLo);
	const auto exec = Kind(D::OperandKind::ExecLo);
	if (m == W32::UserWritten) {
		b.Add(O::S_MOV_B32, S(1),
		      K(0)); // the user pointer is written first (pcs shift by one)
	}
	b.Add(O::S_LOAD_DWORDX2, S(2), S(0)).offset = 0; // 0: the TLAS header from user s[0:1]
	b.Add(O::S_BFE_U64, S(16), S(2),
	      K(m == W32::NoTSharp ? 0x100000 : 0x280008));           // 1: the TLAS T#
	b.Add(O::S_MOV_B32, S(5), K(m == W32::NoRoot ? 0x26 : 0x25)); // 2: the root
	b.Add(O::S_MOV_B32, S(21), K(0));                             // 3: the stack pointer
	if (m == W32::EntryBranch) {
		b.Branch(O::S_CBRANCH_SCC0, WHeader); // 4: the entry
	} else {
		b.Add(O::V_MOV_B32, V(11), K(0x501502f9)); // 4: t max (the entry)
	}
	b.Label(WHeader);
	b.Add(O::S_MOV_B32, S(6), exec); // 5: the loop header
	b.Add(O::S_AND_B32, S(7), S(5), K(7));
	b.Add(O::S_ADD_I32, vcc, S(7), K(-4));
	b.Add(O::S_CMP_LE_U32, {}, vcc, K(1));
	b.Branch(O::S_CBRANCH_SCC1, m == W32::NoBoxBlock ? WHeader : WBox); // 9
	if (m == W32::BranchInNodeTests) {
		b.Branch(O::S_CBRANCH_SCC0, WSkip); // 10
	} else {
		b.Add(O::S_CMP_LG_U32, {}, K(-1), S(5)); // 10: the scalar gate
	}
	b.Add(O::S_AND_SAVEEXEC_B32, S(8), vcc); // 11
	if (m == W32::NoInstanceBranch) {
		b.Add(O::S_NOP); // 12
	} else {
		b.Branch(O::S_CBRANCH_EXECZ, WSkip); // 12: the cull exit
	}
	b.Add(O::S_LOAD_DWORDX2, S(10), S(4)).offset = 152; // 13: the setup (the BLAS root)
	b.Add(O::V_MOV_B32, V(20), S(10));                  // 14
	b.Label(WBlasLoop);
	b.Add(O::S_AND_B32, vcc, S(10), K(7)); // 15: the BLAS loop's node type test
	b.Add(O::S_ADD_I32, vcc, vcc, K(-4));
	b.Add(m == W32::NoBlasLoop ? O::S_CMP_LG_U32 : O::S_CMP_LE_U32, {}, vcc,
	      K(2));                                            // 17
	b.Branch(O::S_CBRANCH_SCC1, WBlasBox);                  // 18
	b.Add(O::S_BUFFER_LOAD_DWORD, S(14), S(24)).offset = 4; // 19: the list entry
	b.Add(O::S_WAITCNT);                                    // 20
	b.Add(O::S_AND_B32, S(15), S(14), K(0x40000000));       // 21: a leaf flag
	b.Add(O::V_MOV_B32, V(20), S(14));                      // 22: the node move
	{
		auto& test = b.Add(m == W32::NoBlasTest ? O::S_NOP : O::IMAGE_BVH_INTERSECT_RAY, V(24),
		                   V(20), S(32)); // 23
		const uint32_t nsa[] = {
		    m == W32::NoTMax ? D::NoRegister : 11u, 30, 31, 32, 33, 34, 35, 36, 37, 38};
		test.image_nsa_dwords = 3;
		std::copy(std::begin(nsa), std::end(nsa), test.image_nsa_addr);
	}
	b.Add(O::V_CMP_LT_F32, vcc, V(24), V(11));    // 24: the leaf
	b.Add(O::V_CNDMASK_B32, V(11), V(24), V(11)); // 25: the distance
	b.Add(O::V_CNDMASK_B32, V(40), m == W32::NoSelect ? V(14) : S(14),
	      V(40)); // 26: the info word
	if (m == W32::BranchInLeaf) {
		b.Branch(O::S_CBRANCH_VCCZ, WBlasBox); // 27
	} else if (m == W32::NoSpareVgpr) {
		b.Add(O::V_MOV_B32, V(240), K(0)); // 27
	} else {
		b.Add(O::S_CMP_LT_I32, {}, S(21), K(8)); // 27
	}
	b.Branch(m == W32::NoLeafEnd ? O::S_CBRANCH_SCC0 : O::S_CBRANCH_SCC1,
	         WBlasLoop); // 28: the list's end
	b.Label(WBlasBox);
	b.Add(O::S_NOP); // 29: the BLAS box children
	b.Label(WSkip);
	b.Add(O::S_MOV_B32, exec, S(8)); // 30: the cull exit
	b.Branch(O::S_BRANCH, WPop);     // 31
	b.Label(WBox);
	b.Add(O::V_MOV_B32, V(1), S(5)); // 32: the TLAS box test
	{
		auto& test = b.Add(m == W32::NoTlasTest ? O::S_NOP : O::IMAGE_BVH_INTERSECT_RAY, V(16),
		                   V(1), S(16)); // 33
		const uint32_t nsa[] = {
		    m == W32::OtherTMax ? 12u : 11u, 60, 61, 62, 63, 64, 65, 66, 67, 68};
		test.image_nsa_dwords = 3;
		std::copy(std::begin(nsa), std::end(nsa), test.image_nsa_addr);
	}
	b.Branch(O::S_BRANCH, WHeader); // 34
	b.Label(WPop);
	b.Add(m == W32::NoStackPop ? O::S_CMP_EQ_U32 : O::S_CMP_LG_U32, {}, K(0),
	      S(21));                                                            // 35
	b.Branch(O::S_CBRANCH_SCC0, m == W32::ExitBeforeLoop ? WHeader : WExit); // 36
	b.Add(O::S_ADD_I32, S(21), S(21), K(-1));                                // 37
	b.Add(O::V_READLANE_B32, S(5), V(59), S(21));                            // 38
	b.Branch(O::S_BRANCH, WHeader);                                          // 39: the back edge
	b.Label(WExit);
	b.Add(O::V_CMP_NE_U32, vcc, K(-1), V(40)); // 40: after the loop
	b.Add(O::S_ENDPGM);
	return b.Finish();
}

void TestWave32Finder() {
	const auto         program = Wave32Program();
	D::RayTracingPatch patch;
	Check(D::DeriveRayTracingPatch(program, patch),
	      "wave32: the Playroom-like traversal is recognized");
	if (patch.sites.size() != 1) {
		std::fprintf(stderr, "report:%s\n", patch.report.c_str());
		Check(false, "wave32: one site");
		return;
	}
	const auto& site = patch.sites[0];
	Check(site.kind == D::RayTracingKind::PsrClosestWave32, "wave32: the site kind");
	Check(patch.user_sgpr == 0 && patch.vsharp_offset == D::DirectHeaderSource &&
	          patch.header_offset == 0 && patch.root == 0x25,
	      "wave32: TLAS header straight from user s[0:1] + 0, root 0x25");
	Check(site.entry_pc == 4 * 4 && site.loop_pc == 5 * 4, "wave32: entry and loop header");
	Check(site.type_pc == 6 * 4 && site.gate_pc == 10 * 4 && site.gate_end_pc == 11 * 4,
	      "wave32: type test and scalar gate");
	Check(site.setup_pc == 13 * 4 && site.setup_end_pc == 15 * 4,
	      "wave32: setup after the instance branch, to the BLAS loop");
	Check(site.cull_exit_pc == 30 * 4, "wave32: the cull exit is the EXECZ target");
	Check(site.pre_pc == 19 * 4 && site.blas_pc == 23 * 4, "wave32: scalar window and BLAS test");
	Check(site.leaf_pc == 24 * 4 && site.leaf_end_pc == 28 * 4,
	      "wave32: leaf code to the list's end");
	Check(site.exit_pc == 40 * 4, "wave32: exit after the loop");
	Check(site.node_sgpr == 5 && site.header_sgpr == 2 && site.leaf_node == 20,
	      "wave32: node, header and BLAS node registers");
	Check(site.t_max == 11 && site.result_t == 11 && site.result_node == 40 && site.word_sgpr == 14,
	      "wave32: distance, info word select and its SGPR");
	Check(site.word_vgpr == 76, "wave32: the spare VGPR is the highest used (v59) + 17");
	Check(site.origin[0] == 60 && site.origin[1] == 61 && site.origin[2] == 62 &&
	          site.direction[0] == 63 && site.direction[1] == 64 && site.direction[2] == 65,
	      "wave32: ray registers from the TLAS test");
	Check(site.stack_sgpr == 21 && site.stack_value == 0,
	      "wave32: stack pointer and its entry value");
}

void TestWave32Failures() {
	const struct {
		W32         mutation;
		const char* reason;
	} cases[] = {
	    {W32::EntryBranch, "the entry is a branch"},
	    {W32::NoBoxBlock, "no TLAS box block"},
	    {W32::NoInstanceBranch, "no instance branch"},
	    {W32::BranchInNodeTests, "a branch in the node tests"},
	    {W32::NoBlasLoop, "no BLAS loop"},
	    {W32::NoBlasTest, "no BLAS test"},
	    {W32::NoTMax, "no t max in the BLAS test"},
	    {W32::NoLeafEnd, "no leaf end"},
	    {W32::BranchInLeaf, "a branch in the leaf code"},
	    {W32::NoSelect, "no distance and info word select"},
	    {W32::NoSpareVgpr, "no spare VGPR"},
	    {W32::NoTlasTest, "no TLAS test"},
	    {W32::OtherTMax, "the TLAS test has another t max"},
	    {W32::NoTSharp, "no TLAS T# from the header"},
	    {W32::NoStackPop, "no stack pop"},
	    {W32::ExitBeforeLoop, "the exit is not after the loop"},
	    {W32::NoRoot, "no root 0x25"},
	    {W32::UserWritten, "TLAS source not traced"},
	};
	for (const auto& c: cases) {
		D::RayTracingPatch patch;
		const bool         found = D::DeriveRayTracingPatch(Wave32Program(c.mutation), patch);
		const bool         ok =
		    !found && patch.unmatched == 1 && patch.report.find(c.reason) != std::string::npos;
		if (!ok) {
			std::fprintf(stderr,
			             "RtPatchTests: wave32 case '%s': found %d unmatched %u report:%s\n",
			             c.reason, found ? 1 : 0, patch.unmatched, patch.report.c_str());
		}
		Check(ok, "wave32: a program with one broken part is rejected with its reason");
	}
}

void TestWave32Rewrite(bool verify) {
	auto               program = Wave32Program();
	D::RayTracingPatch patch;
	if (!D::DeriveRayTracingPatch(program, patch)) {
		Check(false, "wave32: derive for the rewrite");
		return;
	}
	Check(D::ApplyRayTracingPatch(patch, program, verify), "wave32: the patch applies");
	Check(BranchesValid(program), "wave32: pcs are consecutive and every branch target exists");
	Check(program.ray_tracing_source.valid && program.ray_tracing_source.user_sgpr == 0 &&
	          program.ray_tracing_source.vsharp_offset == D::DirectHeaderSource,
	      "wave32: the direct TLAS source is recorded");
	Check(CountOpcode(program, D::Opcode::RT_INIT) == 1 &&
	          CountOpcode(program, D::Opcode::RT_SELECT) == 1 &&
	          CountOpcode(program, D::Opcode::RT_LEAF) == 1 &&
	          CountOpcode(program, D::Opcode::RT_RESOLVE) == 2 &&
	          CountOpcode(program, D::Opcode::RT_EXIT) == 1,
	      "wave32: the pseudo instructions of one site");
	// The native copy has no saveexec without its restore: only the guest loop's
	// own pair is left.
	Check(CountOpcode(program, D::Opcode::S_AND_SAVEEXEC_B32) == 1 &&
	          CountOpcode(program, D::Opcode::S_CBRANCH_EXECZ) == 1,
	      "wave32: the instance branch's saveexec and EXECZ are not copied");
	// The scalar window is copied without the list load, the wait and the node
	// move.
	Check(CountOpcode(program, D::Opcode::S_BUFFER_LOAD_DWORD) == 1 &&
	          CountOpcode(program, D::Opcode::S_WAITCNT) == 1,
	      "wave32: the list load and its wait stay guest only");
	size_t rewritten = 0, kept = 0;
	for (const auto& inst: program.instructions) {
		if (inst.opcode != D::Opcode::V_CNDMASK_B32 || inst.dst.kind != D::OperandKind::Vgpr ||
		    inst.dst.reg != 40) {
			continue;
		}
		rewritten += inst.src0.kind == D::OperandKind::Vgpr && inst.src0.reg == 76 ? 1u : 0u;
		kept += inst.src0.kind == D::OperandKind::Sgpr && inst.src0.reg == 14 ? 1u : 0u;
	}
	Check(rewritten == 1 && kept == 1,
	      "wave32: the copied info word select reads the spare VGPR, the guest "
	      "one its SGPR");
	if (verify) {
		Check(CountOpcode(program, D::Opcode::RT_VERIFY_SAVE) == 2,
		      "wave32 verify: snapshot and save");
	} else {
		Check(CountOpcode(program, D::Opcode::RT_VERIFY_SAVE) == 0,
		      "wave32: no verify code without verify");
	}
}

// A CPU mirror of rt_tlas_walk.comp's decode of a 160-byte instance record
// (direct header mode; the decode itself only exists in GLSL): flags and mask
// at +0 (an instance is active when any of bits 8..27 is set), the BLAS address
// (48 bits) at +8/+12, the world-to-object columns at +16, +32, +48, the
// translation at +64..72 and the BLAS root at +152.
struct Record160 {
	uint64_t blas;
	uint32_t root;
	uint32_t mask;
	float    a[3][3]; // a[column][row]
	float    t[3];
};

Record160 DecodeRecord160(const uint8_t* record) {
	const auto word = [&](uint32_t offset) {
		uint32_t value = 0;
		std::memcpy(&value, record + offset, 4);
		return value;
	};
	const auto real = [&](uint32_t offset) {
		float value = 0;
		std::memcpy(&value, record + offset, 4);
		return value;
	};
	Record160 r {};
	r.blas = uint64_t {word(8)} | (uint64_t {word(12) & 0xffffu} << 32u);
	r.root = word(152);
	r.mask = (word(0) & 0x0fffff00u) != 0 ? 0xffu : 0u;
	for (uint32_t c = 0; c < 3; c++) {
		for (uint32_t k = 0; k < 3; k++) {
			r.a[c][k] = real(16 + c * 16 + k * 4);
		}
		r.t[c] = real(64 + c * 4);
	}
	return r;
}

void TestRecord160() {
	uint8_t    record[160] {};
	const auto put = [&](uint32_t offset, uint32_t value) {
		std::memcpy(record + offset, &value, 4);
	};
	const auto putf = [&](uint32_t offset, float value) {
		std::memcpy(record + offset, &value, 4);
	};
	put(0, 0x0000ff0cu);  // flags (& 12) and a mask bit
	put(8, 0x89abcdefu);  // BLAS low
	put(12, 0xdead0123u); // BLAS high 16 bits (0x0123) and unrelated upper bits
	for (uint32_t c = 0; c < 3; c++) {
		for (uint32_t k = 0; k < 3; k++) {
			putf(16 + c * 16 + k * 4, static_cast<float>(c * 3 + k + 1));
		}
		putf(16 + c * 16 + 12,
		     99.0f); // the fourth lane of a column is not part of the matrix
		putf(64 + c * 4, static_cast<float>(10 + c));
	}
	put(152, 0x25u);
	auto r = DecodeRecord160(record);
	Check(r.blas == 0x012389abcdefull, "record: the BLAS address is 48 bits from +8/+12");
	Check(r.root == 0x25 && r.mask == 0xff, "record: root at +152, an active mask");
	bool matrix = true;
	for (uint32_t c = 0; c < 3; c++) {
		for (uint32_t k = 0; k < 3; k++) {
			matrix &= r.a[c][k] == static_cast<float>(c * 3 + k + 1);
		}
		matrix &= r.t[c] == static_cast<float>(10 + c);
	}
	Check(matrix, "record: columns at +16/+32/+48 (xyz), translation at +64..72");
	put(0, 0x0000000cu);
	Check(DecodeRecord160(record).mask == 0, "record: no mask bit, an inactive instance");
	put(0, 0xf00000ffu);
	Check(DecodeRecord160(record).mask == 0, "record: bits outside 8..27 do not make it active");
}

} // namespace

int main() {
	TestFinder();
	TestRewrite(false);
	TestRewrite(true);
	TestWave32Finder();
	TestWave32Failures();
	TestWave32Rewrite(false);
	TestWave32Rewrite(true);
	TestRecord160();
	if (g_failures != 0) {
		std::fprintf(stderr, "RtPatchTests: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("RtPatchTests: ok\n");
	return 0;
}
