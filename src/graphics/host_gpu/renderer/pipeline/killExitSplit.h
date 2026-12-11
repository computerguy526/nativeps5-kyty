#pragma once
// KYTY_KILL_EXITS_SHADERS=<hex>[,<hex>...] | auto | * | 0 (default unset = off; `auto` and `*` =
// every pixel program: the rewrite is tried on each one and used only where the original CFG does
// not structure and the rewritten one does, so a program that structures is never touched; `0`,
// `off` or `none` = off, as unset): rewrites
// the guest code of a listed pixel program whose CFG falls back to the dispatcher loop because of
// AMD's "every lane discarded" early exits, so that the unchanged structurizer accepts it.
//
// AMD's compiler lowers a discard to `S_ANDN2_B64 sL, sL, <lanes>` on a live mask sL (set once by
// `S_MOV_B64 sL, exec` at entry) followed by `S_CBRANCH_SCC0 K`, where K is a tail
// `S_MOV_B64 exec, 0; EXP null done; S_ENDPGM` that ends the wave once no lane is left. One K
// entered from several selections, some inside loops, is a return the structurizer cannot place
// ("selection header ... has externally entered region"; a loop with a second exit); the program
// then runs as one switch over all its blocks with every register a variable (a vector-glyph
// pixel shader: 109 blocks, 7 loops, 0.3-1.7 s per command buffer instead of a few ms).
//
// The rewrite moves no instruction relative to another: it inserts a gateway before one block,
// appends copies of K after the last instruction and re-encodes every direct branch:
//  - a kill site outside loops gets a private copy of K (the first one keeps K);
//  - a kill site inside a loop L becomes S_NOP, and L's single exit edge (the taken edge of an
//    `S_CBRANCH_SCC0 T`) goes to a gateway X = `S_CMP_EQ_U64 sL, 0; S_CBRANCH_SCC0 T; K'` placed
//    right before T (K' a private copy of K; the instruction before T must not fall through).
// Equivalence (outputs): a kill branch is taken iff its S_ANDN2_B64 left sL == 0. sL is written
// nowhere else (checked) and S_ANDN2_B64 keeps 0, so once 0 it stays 0. In the original the wave
// then ends in K: no further side effect, every lane discarded (exec 0, done export with the
// valid mask). In the rewrite the loop body runs on (checked: L has no export, store, atomic, LDS
// or message), leaves L through its only exit into X, and X sends it to K': the same end. On
// every path that took no kill branch sL is nonzero (a pixel wave starts with live lanes), so X
// passes the exit on to T with SCC = (sL == 0) = 0, which is what the S_CBRANCH_SCC0 exit edge
// had; the instruction after a removed branch must write SCC before reading it (checked). Copies
// of K hold no pc-relative content. Instructions move, so programs with pc-relative code other
// than direct branches (S_GETPC_B64, S_SETPC_B64, subvector loops, anything the decoder does not
// know) are left alone; the words after the code (the metadata trailer) move behind it.
// Cost: a wave whose lanes all die inside L finishes L's iterations before it ends (loop caps
// still apply). The rewrite is used only when the original CFG does not structure and the
// rewritten one does (CFG::Structurize, same options); otherwise the code is kept.
//
// The rewritten blocks keep the order of their dominators (checked: SPIR-V requires it).
//
// Outside the codegen source set (src/codegen_version.cmake): the codegen fingerprint does not
// change. A listed program's code, part of its program-cache key, is the rewritten code, so its
// records are its own. The shader journal keeps the original code (its hash names it) and a
// replay rewrites it again (Registered). Header-only; used by shader.cpp (pixel PrepareProgram),
// pipelineCache.cpp (journal record and replay), kyty_msl_dump and kyty_spv_dump.

#include "graphics/shader/recompiler/frontend/cfg/ShaderCFG.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <magic_enum.hpp>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics::KillExits {

// The parsed switch value: `*` / `auto` (every pixel program), a list of 64-bit hex hashes, or an
// explicit off (`0`, `off`, `none`: empty, `off` set).
struct List {
	bool all = false;
	bool off = false; // nps5 rylevels: the value said off (an empty list either way)
	std::vector<uint64_t> hashes;

	[[nodiscard]] bool Empty() const { return !all && hashes.empty(); }
	[[nodiscard]] bool Listed(uint64_t hash) const {
		return all || std::ranges::find(hashes, hash) != hashes.end();
	}
};

// Parses "<hex>[,<hex>...]" (optional 0x; commas, semicolons or white space between) or "*".
// Entries that are not hex numbers of at most 16 digits are skipped.
inline List ParseList(std::string_view text) {
	List   list;
	size_t pos = 0;
	while (pos < text.size()) {
		size_t end = text.find_first_of(",; \t\r\n", pos);
		if (end == std::string_view::npos) end = text.size();
		auto item = text.substr(pos, end - pos);
		pos       = end + 1;
		if (item.empty()) continue;
		if (item == "*" || item == "auto") {
			list.all = true;
			continue;
		}
		// nps5 rylevels: an explicit off (a hash of 0 is no program); it wins over any other item.
		if (item == "0" || item == "off" || item == "none") {
			list.off = true;
			continue;
		}
		if (item.size() > 2 && item[0] == '0' && (item[1] == 'x' || item[1] == 'X')) {
			item.remove_prefix(2);
		}
		if (item.empty() || item.size() > 16) continue;
		uint64_t value = 0;
		bool     ok    = true;
		for (const char c: item) {
			uint32_t digit = 0;
			if (c >= '0' && c <= '9') {
				digit = static_cast<uint32_t>(c - '0');
			} else if (c >= 'a' && c <= 'f') {
				digit = static_cast<uint32_t>(c - 'a' + 10);
			} else if (c >= 'A' && c <= 'F') {
				digit = static_cast<uint32_t>(c - 'A' + 10);
			} else {
				ok = false;
				break;
			}
			value = (value << 4u) | digit;
		}
		if (ok && value != 0) list.hashes.push_back(value);
	}
	if (list.off) {
		List off;
		off.off = true;
		return off;
	}
	return list;
}

// The process-wide list from KYTY_KILL_EXITS_SHADERS (read once): the programs a draw (and a
// journal replay) uses the rewritten code of.
inline const List& EnvList() {
	static const List list = [] {
		const char* value = std::getenv("KYTY_KILL_EXITS_SHADERS");
		return value != nullptr ? ParseList(value) : List {};
	}();
	return list;
}

// nps5 rylevels KYTY_KILL_EXITS_VERIFY=auto|*|1|<hex>[,<hex>...]|0 (diagnostic, default unset =
// off; renderDraw.cpp, killExitVerify.h): the programs whose OTHER form a draw also renders for
// comparison (the rewritten form of a program the frame draws in its original, the original of
// one EnvList rewrites). The frame keeps EnvList's choice. `1` = every pixel program, as `auto`.
// A listed program gets its table entry (the rewrite attempt) like an EnvList one.
inline List ParseVerifyList(std::string_view text) {
	if (text == "1") {
		List all;
		all.all = true;
		return all;
	}
	return ParseList(text);
}
inline const List& VerifyList() {
	static const List list = [] {
		const char* value = std::getenv("KYTY_KILL_EXITS_VERIFY");
		return value != nullptr ? ParseVerifyList(value) : List {};
	}();
	return list;
}

// Whether a program gets a table entry: listed for the frame or for verification.
[[nodiscard]] inline bool ListedAny(uint64_t hash) {
	return EnvList().Listed(hash) || VerifyList().Listed(hash);
}
[[nodiscard]] inline bool AnyListed() {
	return !EnvList().Empty() || !VerifyList().Empty();
}

// The verifier's alternate preparation (renderDraw.cpp): while an AltScope lives on this thread,
// program preparation picks the form the frame does NOT use.
namespace detail {
inline thread_local bool t_alt = false;
} // namespace detail
class AltScope {
public:
	AltScope() noexcept: m_previous(detail::t_alt) { detail::t_alt = true; }
	~AltScope() { detail::t_alt = m_previous; }
	AltScope(const AltScope&)            = delete;
	AltScope& operator=(const AltScope&) = delete;

private:
	bool m_previous;
};
[[nodiscard]] inline bool AltActive() noexcept {
	return detail::t_alt;
}
// The form a preparation uses for a program that has a rewrite: the frame's (EnvList), or the
// other one inside an AltScope.
[[nodiscard]] constexpr bool UseRewrittenFor(bool frame_listed, bool alt) noexcept {
	return frame_listed != alt;
}
[[nodiscard]] inline bool UseRewritten(uint64_t hash) {
	return UseRewrittenFor(EnvList().Listed(hash), AltActive());
}

struct Result {
	bool                  applied = false;
	std::vector<uint32_t> code;              // the rewritten words when applied
	std::string           reason;            // why it was not applied
	uint32_t              sites         = 0; // kill branches
	uint32_t              loop_sites    = 0; // of them inside loops (now S_NOP)
	uint32_t              gateways      = 0;
	uint32_t              tail_copies   = 0;
	uint32_t              blocks_before = 0;
	uint32_t              blocks_after  = 0; // structured blocks of the rewritten program
};

namespace detail {

namespace SR = ShaderRecompiler;
using SR::Decoder::Family;
using SR::Decoder::Opcode;
using SR::Decoder::OperandKind;

constexpr uint32_t SoppOpNop         = 0x00;
constexpr uint32_t SoppOpCbranchScc0 = 0x04;
constexpr uint32_t SopcOpCmpEqU64    = 0x12;
constexpr uint32_t InlineZero        = 0x80;
constexpr uint32_t MaxAppendWords    = 4096;

constexpr uint32_t EncodeSopp(uint32_t opcode, uint32_t simm) {
	return 0x80000000u | (0x7fu << 23u) | ((opcode & 0x7fu) << 16u) | (simm & 0xffffu);
}
constexpr uint32_t EncodeSopc(uint32_t opcode, uint32_t src0, uint32_t src1) {
	return 0x80000000u | (0x7eu << 23u) | ((opcode & 0x7fu) << 16u) | ((src1 & 0xffu) << 8u) |
	       (src0 & 0xffu);
}

// The SOPP branch offset field for a branch at `pc` to `target` (bytes); false when out of range.
inline bool BranchOffset(uint32_t pc, uint32_t target, uint32_t& simm) {
	if (((target - pc) & 3u) != 0u) return false;
	const int64_t delta = (static_cast<int64_t>(target) - static_cast<int64_t>(pc) - 4) / 4;
	if (delta < INT16_MIN || delta > INT16_MAX) return false;
	simm = static_cast<uint16_t>(static_cast<int16_t>(delta));
	return true;
}

inline bool IsSgpr(const SR::Decoder::Operand& operand, uint32_t reg) {
	return operand.kind == OperandKind::Sgpr && operand.reg == reg;
}

inline bool NameHas(Opcode opcode, std::string_view part) {
	return magic_enum::enum_name(opcode).find(part) != std::string_view::npos;
}
inline bool NameStarts(Opcode opcode, std::initializer_list<std::string_view> prefixes) {
	const auto name = magic_enum::enum_name(opcode);
	return std::ranges::any_of(prefixes, [&](std::string_view p) { return name.starts_with(p); });
}

// Scalar registers an instruction may write, as (first, count). Conservative: two registers for
// every scalar destination, the loaded dwords for SMEM.
inline void ScalarWrites(const SR::Decoder::Instruction&             inst,
                         std::vector<std::pair<uint32_t, uint32_t>>& out) {
	out.clear();
	const auto add = [&](const SR::Decoder::Operand& operand, uint32_t count) {
		if (operand.kind == OperandKind::Sgpr) out.emplace_back(operand.reg, count);
	};
	if (inst.family == Family::SMEM) {
		add(inst.dst, std::max<uint32_t>(inst.data_dwords, 2u));
		return;
	}
	add(inst.dst, 2u);
	add(inst.dst2, 2u);
}

// Anything a wave whose lanes are all discarded must not do: exports, memory writes, LDS,
// messages.
inline bool HasSideEffect(const SR::Decoder::Instruction& inst) {
	if (inst.family == Family::EXP || inst.family == Family::DS || inst.family == Family::FLAT) {
		return true;
	}
	return NameHas(inst.opcode, "STORE") || NameHas(inst.opcode, "ATOMIC") ||
	       NameHas(inst.opcode, "SENDMSG") || NameHas(inst.opcode, "GWS") ||
	       NameHas(inst.opcode, "_WB") || NameHas(inst.opcode, "INV");
}

// 1: writes SCC without reading it, -1: reads SCC (or unknown), 0: does not touch it.
inline int SccUse(const SR::Decoder::Instruction& inst) {
	switch (inst.family) {
		case Family::SOPC: return 1;
		case Family::SOPP:
			return inst.opcode == Opcode::S_CBRANCH_SCC0 || inst.opcode == Opcode::S_CBRANCH_SCC1
			           ? -1
			           : 0;
		case Family::SOP1:
		case Family::SOP2:
		case Family::SOPK:
			if (NameStarts(inst.opcode, {"S_CSELECT", "S_CMOV", "S_ADDC", "S_SUBB"})) return -1;
			if (NameStarts(inst.opcode,
			               {"S_AND_",    "S_OR_",     "S_XOR_",  "S_ANDN2_",  "S_ORN2_",
			                "S_NAND_",   "S_NOR_",    "S_XNOR_", "S_ADD_U32", "S_ADD_I32",
			                "S_SUB_U32", "S_SUB_I32", "S_LSHL",  "S_LSHR",    "S_ASHR",
			                "S_BFE_",    "S_MIN_",    "S_MAX_",  "S_CMPK_",   "S_NOT_",
			                "S_BCNT",    "S_WQM_",    "S_ABS_",  "S_ABSDIFF", "S_ADDK_",
			                "S_QUADMASK"})) {
				return 1;
			}
			if (NameStarts(inst.opcode, {"S_MOV_", "S_MOVK_", "S_MUL_I32", "S_GETREG", "S_BREV",
			                             "S_SEXT", "S_BITSET", "S_FF", "S_FLBIT"})) {
				return 0;
			}
			return -1;
		case Family::VOP1:
		case Family::VOP2:
		case Family::VOP3:
		case Family::VOP3P:
		case Family::VOPC:
		case Family::VINTRP:
		case Family::SMEM:
		case Family::MUBUF:
		case Family::MTBUF:
		case Family::MIMG:
		case Family::EXP:
		case Family::DS:
		case Family::FLAT: return 0;
		default: return -1;
	}
}

inline bool IsKillTail(const SR::Decoder::Program& program, const SR::CFG::BasicBlock& block) {
	if (!block.successors.empty() || block.inst_end - block.inst_begin != 3u) return false;
	const auto& mov  = program.instructions[block.inst_begin];
	const auto& exp  = program.instructions[block.inst_begin + 1u];
	const auto& end  = program.instructions[block.inst_begin + 2u];
	const bool  zero = (mov.src0.kind == OperandKind::IntegerInlineConstant ||
	                    mov.src0.kind == OperandKind::LiteralConstant) &&
	                   mov.src0.value == 0u;
	return mov.opcode == Opcode::S_MOV_B64 && mov.dst.kind == OperandKind::ExecLo && zero &&
	       exp.opcode == Opcode::EXP && exp.exp.en == 0u && exp.exp.done &&
	       end.opcode == Opcode::S_ENDPGM;
}

// The rewritten program structures, and its blocks are laid out after their dominators (the order
// the SPIR-V back end emits them in; SPIR-V requires it).
inline bool Structures(std::span<const uint32_t> code, uint32_t* blocks = nullptr) {
	SR::Decoder::Program program;
	SR::Decoder::DecodeProgram(code, program);
	auto graph = SR::CFG::BuildGraph(program);
	if (graph.irreducible || graph.unsupported) return false;
	for (const auto& block: graph.blocks) {
		for (const auto dominator: block.dominators) {
			const auto* d = graph.FindBlock(dominator);
			if (d == nullptr || d->start_pc > block.start_pc) return false;
		}
	}
	if (!SR::CFG::Structurize(graph)) return false;
	if (blocks != nullptr) *blocks = static_cast<uint32_t>(graph.blocks.size());
	return true;
}

} // namespace detail

// The rewrite described at the top, for a pixel program's guest code.
inline Result Split(std::span<const uint32_t> code) {
	namespace SR = ShaderRecompiler;
	using namespace detail;
	Result     result;
	const auto refuse = [&](const char* why) {
		result.reason = why;
		return result;
	};
	if (code.empty() || code.size() > 0x7000u) return refuse("empty or too large");
	SR::Decoder::Program program;
	SR::Decoder::DecodeProgram(code, program);
	if (program.instructions.empty()) return refuse("no instructions");
	for (const auto& inst: program.instructions) {
		if (inst.opcode == Opcode::UNKNOWN || inst.opcode == Opcode::UNSUPPORTED) {
			return refuse("an instruction the decoder does not know");
		}
		if (inst.opcode == Opcode::S_GETPC_B64 || inst.opcode == Opcode::S_SETPC_B64 ||
		    inst.opcode == Opcode::S_SUBVECTOR_LOOP_BEGIN ||
		    inst.opcode == Opcode::S_SUBVECTOR_LOOP_END) {
			return refuse("pc-relative code other than direct branches");
		}
	}
	const auto graph     = SR::CFG::BuildGraph(program);
	result.blocks_before = static_cast<uint32_t>(graph.blocks.size());
	if (graph.irreducible || graph.unsupported) return refuse("irreducible or unsupported CFG");
	{
		auto copy = graph;
		if (SR::CFG::Structurize(copy)) return refuse("already structured");
	}
	const auto block_at = [&](uint32_t pc) -> const SR::CFG::BasicBlock* {
		return graph.FindBlockByPc(pc);
	};

	// Kill tails, and the kill branches into them.
	std::vector<uint32_t> tails;
	for (const auto& block: graph.blocks) {
		if (block.inst_end > block.inst_begin && IsKillTail(program, block))
			tails.push_back(block.id);
	}
	if (tails.empty()) return refuse("no kill tail");
	struct Site {
		uint32_t block  = 0;
		uint32_t branch = 0;  // instruction index of the S_CBRANCH_SCC0
		uint32_t tail   = 0;  // its kill tail
		int32_t  loop   = -1; // the outermost natural loop containing it
	};
	std::vector<Site> sites;
	uint32_t          live_mask = UINT32_MAX;
	for (const auto& block: graph.blocks) {
		if (block.inst_end - block.inst_begin < 2u) continue;
		const auto& branch = program.instructions[block.inst_end - 1u];
		if (branch.opcode != Opcode::S_CBRANCH_SCC0) continue;
		const auto tail = std::ranges::find_if(tails, [&](uint32_t id) {
			return graph.FindBlock(id)->start_pc == branch.branch_target;
		});
		if (tail == tails.end()) continue;
		const auto& andn2 = program.instructions[block.inst_end - 2u];
		if (andn2.opcode != Opcode::S_ANDN2_B64 || andn2.dst.kind != OperandKind::Sgpr ||
		    !IsSgpr(andn2.src0, andn2.dst.reg) || (andn2.dst.reg & 1u) != 0u) {
			return refuse("a kill branch without the live-mask S_ANDN2_B64 before it");
		}
		if (live_mask != UINT32_MAX && live_mask != andn2.dst.reg) {
			return refuse("kill branches on two live masks");
		}
		live_mask = andn2.dst.reg;
		Site   site {.block = block.id, .branch = block.inst_end - 1u, .tail = *tail};
		size_t best = 0;
		for (size_t l = 0; l < graph.natural_loops.size(); l++) {
			const auto& body = graph.natural_loops[l].body_blocks;
			if (std::ranges::find(body, block.id) != body.end() && body.size() > best) {
				best      = body.size();
				site.loop = static_cast<int32_t>(l);
			}
		}
		sites.push_back(site);
	}
	if (sites.empty()) return refuse("no kill branch");
	for (const auto tail: tails) {
		for (const auto pred: graph.FindBlock(tail)->predecessors) {
			if (std::ranges::none_of(
			        sites, [&](const Site& s) { return s.block == pred && s.tail == tail; })) {
				return refuse("a kill tail entered other than by a kill branch");
			}
		}
	}

	// The live mask: one S_MOV_B64 sL, exec in the entry block, otherwise only the kill sites'
	// S_ANDN2_B64 write it.
	{
		const auto*                                entry = graph.FindBlock(graph.entry_block);
		uint32_t                                   init  = UINT32_MAX;
		std::vector<std::pair<uint32_t, uint32_t>> writes;
		for (uint32_t i = 0; i < program.instructions.size(); i++) {
			const auto& inst = program.instructions[i];
			ScalarWrites(inst, writes);
			if (std::ranges::none_of(writes, [&](const auto& w) {
				    return w.first < live_mask + 2u && live_mask < w.first + w.second;
			    })) {
				continue;
			}
			if (std::ranges::any_of(sites, [&](const Site& s) { return s.branch == i + 1u; }))
				continue;
			if (init == UINT32_MAX && inst.opcode == Opcode::S_MOV_B64 &&
			    IsSgpr(inst.dst, live_mask) && inst.src0.kind == OperandKind::ExecLo &&
			    entry != nullptr && i >= entry->inst_begin && i < entry->inst_end) {
				init = i;
				continue;
			}
			return refuse("the live mask is written outside the kill branches");
		}
		if (init == UINT32_MAX) return refuse("no S_MOV_B64 <live mask>, exec in the entry block");
	}

	// Loops with kill sites: no side effect in the body, one exit edge, the taken edge of an
	// S_CBRANCH_SCC0; the instruction after each removed branch writes SCC before reading it.
	struct Gateway {
		int32_t  loop      = -1;
		uint32_t exit_inst = 0; // instruction index of the exit S_CBRANCH_SCC0
		uint32_t target_pc = 0; // T
		uint32_t tail      = 0; // the K to copy
	};
	std::vector<Gateway> gateways;
	for (const auto& site: sites) {
		if (site.loop < 0) continue;
		result.loop_sites++;
		if (std::ranges::any_of(gateways, [&](const Gateway& g) { return g.loop == site.loop; }))
			continue;
		const auto& loop    = graph.natural_loops[static_cast<size_t>(site.loop)];
		const auto  in_loop = [&](uint32_t id) {
			return std::ranges::find(loop.body_blocks, id) != loop.body_blocks.end();
		};
		uint32_t exits = 0;
		Gateway  gateway {.loop = site.loop, .tail = site.tail};
		for (const auto id: loop.body_blocks) {
			const auto* block = graph.FindBlock(id);
			for (uint32_t i = block->inst_begin; i < block->inst_end; i++) {
				if (HasSideEffect(program.instructions[i]))
					return refuse("a side effect in a loop with a kill branch");
			}
			for (const auto succ: block->successors) {
				if (in_loop(succ) || std::ranges::find(tails, succ) != tails.end()) continue;
				exits++;
				const auto& branch = program.instructions[block->inst_end - 1u];
				if (branch.opcode != Opcode::S_CBRANCH_SCC0 ||
				    branch.branch_target != graph.FindBlock(succ)->start_pc) {
					return refuse("a loop exit that is not the taken edge of S_CBRANCH_SCC0");
				}
				gateway.exit_inst = block->inst_end - 1u;
				gateway.target_pc = branch.branch_target;
			}
		}
		if (exits != 1u) return refuse("a loop with a kill branch has more than one exit");
		gateways.push_back(gateway);
	}
	for (const auto& site: sites) {
		if (site.loop < 0) continue;
		const auto* next = block_at(program.instructions[site.branch].pc + 4u);
		int         use  = 0;
		for (uint32_t i = next != nullptr ? next->inst_begin : 0u;
		     next != nullptr && i < next->inst_end && use == 0; i++) {
			use = SccUse(program.instructions[i]);
		}
		if (next == nullptr || use != 1)
			return refuse("SCC may be read after an in-loop kill branch");
	}

	// Layout. Every original instruction is copied in order; a gateway X and its K' go right
	// before the loop's exit target T (so X precedes the blocks it dominates: SPIR-V wants every
	// block after its dominator), copies of K for kill branches outside loops go after the last
	// instruction, then the words after the code (the metadata trailer). Every direct branch is
	// re-encoded for the new positions. The instruction before T must not fall through into it.
	const auto& last      = program.instructions.back();
	const auto  end_words = static_cast<size_t>(last.pc / 4u) + last.word_count;
	if (end_words > code.size()) return refuse("decoded past the code");
	const auto index_at = [&](uint32_t pc) -> int64_t {
		for (size_t i = 0; i < program.instructions.size(); i++) {
			if (program.instructions[i].pc == pc) return static_cast<int64_t>(i);
		}
		return -1;
	};
	const auto tail_words = [&](uint32_t tail) {
		const auto* block = graph.FindBlock(tail);
		return std::span<const uint32_t>(code).subspan(block->start_pc / 4u,
		                                               (block->end_pc - block->start_pc) / 4u);
	};
	std::vector<uint32_t> insert_words(program.instructions.size() + 1,
	                                   0); // words placed before index i
	for (const auto& gateway: gateways) {
		const auto at = index_at(gateway.target_pc);
		if (at <= 0) return refuse("no instruction at a loop exit target");
		const auto& before = program.instructions[static_cast<size_t>(at - 1)];
		if (before.opcode != Opcode::S_BRANCH && before.opcode != Opcode::S_ENDPGM) {
			return refuse("a loop exit target entered by fall-through");
		}
		if (insert_words[static_cast<size_t>(at)] != 0u)
			return refuse("two loops exit to one target");
		insert_words[static_cast<size_t>(at)] =
		    2u + static_cast<uint32_t>(tail_words(gateway.tail).size());
	}
	std::vector<uint32_t> new_pc(program.instructions.size() + 1, 0);
	{
		uint32_t shift = 0;
		for (size_t i = 0; i <= program.instructions.size(); i++) {
			shift += insert_words[i] * 4u;
			const uint32_t old_pc = i < program.instructions.size()
			                            ? program.instructions[i].pc
			                            : static_cast<uint32_t>(end_words * 4u);
			new_pc[i]             = old_pc + shift;
		}
	}
	const auto moved = [&](uint32_t old_pc, uint32_t& pc) {
		const auto at = index_at(old_pc);
		if (at < 0) return false;
		pc = new_pc[static_cast<size_t>(at)];
		return true;
	};
	// Copies of K for the kill branches outside loops (the first branch to a tail keeps it).
	std::vector<uint32_t>                      kept_tails;
	std::vector<std::pair<uint32_t, uint32_t>> copy_of_site; // (instruction index, copy pc)
	uint32_t                                   end_pc = new_pc[program.instructions.size()];
	for (const auto& site: sites) {
		result.sites++;
		if (site.loop >= 0) continue;
		if (std::ranges::find(kept_tails, site.tail) == kept_tails.end()) {
			kept_tails.push_back(site.tail);
			continue;
		}
		copy_of_site.emplace_back(site.branch, end_pc);
		end_pc += static_cast<uint32_t>(tail_words(site.tail).size()) * 4u;
	}
	std::vector<uint32_t> out;
	out.reserve(code.size() + 64u);
	for (size_t i = 0; i < program.instructions.size(); i++) {
		const auto& inst = program.instructions[i];
		if (insert_words[i] != 0u) {
			const auto& gateway = *std::ranges::find_if(
			    gateways, [&](const Gateway& g) { return g.target_pc == inst.pc; });
			const uint32_t x_pc = new_pc[i] - insert_words[i] * 4u;
			uint32_t       to_t = 0;
			if (!BranchOffset(x_pc + 4u, new_pc[i], to_t))
				return refuse("a branch offset out of range");
			// X: S_CMP_EQ_U64 sL, 0; S_CBRANCH_SCC0 T (live lanes, SCC = 0); falls into K'.
			out.push_back(EncodeSopc(SopcOpCmpEqU64, live_mask, InlineZero));
			out.push_back(EncodeSopp(SoppOpCbranchScc0, to_t));
			for (const auto w: tail_words(gateway.tail))
				out.push_back(w);
			result.gateways++;
			result.tail_copies++;
		}
		const auto first = out.size();
		for (uint32_t w = 0; w < inst.word_count; w++)
			out.push_back(code[inst.pc / 4u + w]);
		if (std::ranges::any_of(sites,
		                        [&](const Site& s) { return s.loop >= 0 && s.branch == i; })) {
			out[first] = EncodeSopp(SoppOpNop, 0); // an in-loop kill branch
			continue;
		}
		if (!SR::Decoder::IsDirectBranch(inst.opcode)) continue;
		uint32_t target = 0;
		if (const auto gateway =
		        std::ranges::find_if(gateways, [&](const Gateway& g) { return g.exit_inst == i; });
		    gateway != gateways.end()) {
			const auto at = index_at(gateway->target_pc);
			target = new_pc[static_cast<size_t>(at)] - insert_words[static_cast<size_t>(at)] * 4u;
		} else if (const auto copy = std::ranges::find_if(
		               copy_of_site, [&](const auto& c) { return c.first == i; });
		           copy != copy_of_site.end()) {
			target = copy->second;
		} else if (!moved(inst.branch_target, target)) {
			return refuse("a branch target that is not an instruction");
		}
		uint32_t simm = 0;
		if (!BranchOffset(new_pc[i], target, simm)) return refuse("a branch offset out of range");
		out[first] = (out[first] & 0xffff0000u) | simm;
	}
	for (const auto& site: sites) {
		if (std::ranges::any_of(copy_of_site,
		                        [&](const auto& c) { return c.first == site.branch; })) {
			for (const auto w: tail_words(site.tail))
				out.push_back(w);
			result.tail_copies++;
		}
	}
	if (out.size() * 4u != end_pc) return refuse("layout mismatch");
	if (out.size() - end_words > MaxAppendWords) return refuse("too much added code");
	out.insert(out.end(), code.begin() + static_cast<std::ptrdiff_t>(end_words), code.end());
	if (!Structures(out, &result.blocks_after)) {
		result.reason = "the rewritten CFG does not structure either";
		result.code   = std::move(out); // for diagnostics only; `applied` stays false
		return result;
	}
	result.applied = true;
	result.code    = std::move(out);
	return result;
}

// The process-wide table of listed pixel programs: one entry per (hash, original code size), the
// identity the program cache uses, with the original words and the rewritten ones (empty: kept).
struct Entry {
	uint64_t              hash = 0;
	std::vector<uint32_t> original;
	std::vector<uint32_t> rewritten;
};

namespace detail {
// nps5 rayreview: with KYTY_KILL_EXITS_SHADERS=auto every pixel program gets an entry, and every
// pixel preparation (per draw, also on the draw-prep workers) asks the table under its mutex, so
// the entries are indexed by hash (the lookups used to walk every entry: O(programs) per draw).
// The per-hash lists keep insertion order, so each lookup returns what the walk returned.
struct Table {
	std::mutex                                        mutex;
	std::vector<std::unique_ptr<Entry>>               entries; // entries never move or go away
	std::unordered_map<uint64_t, std::vector<Entry*>> by_hash; // insertion order per hash
};
inline Table& GetTable() {
	static Table table;
	return table;
}

// The lookups on a locked table (pure; tests/KillExitSplitTests.cpp TestTableIndex).
// The entry of (hash, original code size), or null.
[[nodiscard]] inline Entry* FindOriginalLocked(const Table& table, uint64_t hash, size_t size) {
	const auto it = table.by_hash.find(hash);
	if (it == table.by_hash.end()) return nullptr;
	for (auto* entry: it->second) {
		if (entry->original.size() == size) return entry;
	}
	return nullptr;
}
// The entry whose rewritten code is `code` (the same words), or null.
[[nodiscard]] inline Entry* FindRewrittenLocked(const Table& table, uint64_t hash,
                                                std::span<const uint32_t> code) {
	const auto it = table.by_hash.find(hash);
	if (it == table.by_hash.end()) return nullptr;
	for (auto* entry: it->second) {
		if (!entry->rewritten.empty() && (entry->rewritten.data() == code.data() ||
		                                  std::ranges::equal(entry->rewritten, code))) {
			return entry;
		}
	}
	return nullptr;
}
// The first entry of `hash` that has a rewrite, or null.
[[nodiscard]] inline Entry* FindEntryLocked(const Table& table, uint64_t hash) {
	const auto it = table.by_hash.find(hash);
	if (it == table.by_hash.end()) return nullptr;
	for (auto* entry: it->second) {
		if (!entry->rewritten.empty()) return entry;
	}
	return nullptr;
}
// Appends an entry (indexed); returns it.
inline Entry* InsertLocked(Table& table, std::unique_ptr<Entry> entry) {
	auto* raw = entry.get();
	table.entries.push_back(std::move(entry));
	table.by_hash[raw->hash].push_back(raw);
	return raw;
}
} // namespace detail

// The entry of a listed program; with `create`, a program not seen yet is rewritten now (and
// `created`, when given, gets the result for the caller's log line). Null: not listed, or not
// known and `create` is false.
inline const Entry* Registered(uint64_t hash, std::span<const uint32_t> code, bool create,
                               Result* created = nullptr) {
	if (!AnyListed() || code.empty() || !ListedAny(hash)) return nullptr;
	auto&            table = detail::GetTable();
	std::scoped_lock lock(table.mutex);
	if (const auto* known = detail::FindOriginalLocked(table, hash, code.size());
	    known != nullptr) {
		return known;
	}
	if (!create) return nullptr;
	auto entry  = std::make_unique<Entry>();
	entry->hash = hash;
	entry->original.assign(code.begin(), code.end());
	auto result = Split(entry->original);
	if (result.applied) entry->rewritten = result.code;
	if (created != nullptr) *created = std::move(result);
	return detail::InsertLocked(table, std::move(entry));
}

// The entry whose rewritten code `code` is (the same words), or null.
inline const Entry* FindRewritten(uint64_t hash, std::span<const uint32_t> code) {
	if (!AnyListed() || code.empty()) return nullptr;
	auto&            table = detail::GetTable();
	std::scoped_lock lock(table.mutex);
	return detail::FindRewrittenLocked(table, hash, code);
}

// The words of the guest's own program that `code` is, or is the rewrite of: what a pipeline list
// and psm's shader cache know the program by.
inline size_t OriginalSize(uint64_t hash, std::span<const uint32_t> code) {
	const auto* entry = FindRewritten(hash, code);
	return entry != nullptr ? entry->original.size() : code.size();
}

// nps5 rylevels: the entry of a program (by its guest hash) that has a rewrite, or null (the
// verifier asks with the drawn program's hash).
inline const Entry* FindEntry(uint64_t hash) {
	if (!AnyListed()) return nullptr;
	auto&            table = detail::GetTable();
	std::scoped_lock lock(table.mutex);
	return detail::FindEntryLocked(table, hash);
}

} // namespace Libs::Graphics::KillExits
