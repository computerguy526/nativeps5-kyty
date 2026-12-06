#pragma once
// KYTY_KILL_EXITS_SHADERS=<hex>[,<hex>...] (default unset; `*` = every pixel program): rewrites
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
// The rewrite APPENDS code after the last instruction and changes branch words in place, so every
// original instruction keeps its pc:
//  - a kill site outside loops gets a private copy of K (the first one keeps K);
//  - a kill site inside a loop L becomes S_NOP, and L's single exit edge (the taken edge of an
//    `S_CBRANCH_SCC0 T`) goes to an appended gateway X = `S_CMP_EQ_U64 sL, 0;
//    S_CBRANCH_SCC1 K'; S_BRANCH T` (K' a private copy of K).
// Equivalence (outputs): a kill branch is taken iff its S_ANDN2_B64 left sL == 0. sL is written
// nowhere else (checked) and S_ANDN2_B64 keeps 0, so once 0 it stays 0. In the original the wave
// then ends in K: no further side effect, every lane discarded (exec 0, done export with the
// valid mask). In the rewrite the loop body runs on (checked: L has no export, store, atomic, LDS
// or message), leaves L through its only exit into X, and X sends it to K': the same end. On
// every path that took no kill branch sL is nonzero (a pixel wave starts with live lanes), so X
// passes the exit on to T with SCC = (sL == 0) = 0, which is what the S_CBRANCH_SCC0 exit edge
// had; the instruction after a removed branch must write SCC before reading it (checked). Copies
// of K hold no pc-relative content; programs with S_GETPC_B64 / S_SETPC_B64 are left alone, as
// the words after the code (the metadata trailer) move behind the appended code.
// Cost: a wave whose lanes all die inside L finishes L's iterations before it ends (loop caps
// still apply). The rewrite is used only when the original CFG does not structure and the
// rewritten one does (CFG::Structurize, same options); otherwise the code is kept.
//
// Outside the codegen source set (src/codegen_version.cmake): the codegen fingerprint does not
// change. A listed program's code, part of its program-cache key, is the rewritten code, so its
// records are its own. The shader journal keeps the original code (its hash names it) and a
// replay rewrites it again (Registered). Header-only; used by shader.cpp (pixel PrepareProgram),
// pipelineCache.cpp (journal record and replay), kyty_msl_dump and kyty_spv_dump.

#include "graphics/shader/recompiler/frontend/cfg/ShaderCFG.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"

#include <magic_enum.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace Libs::Graphics::KillExits {

// The parsed switch value: `*` (every pixel program) or a list of 64-bit hex hashes.
struct List {
	bool                  all = false;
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
		if (item == "*") {
			list.all = true;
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
		if (ok) list.hashes.push_back(value);
	}
	return list;
}

// The process-wide list from KYTY_KILL_EXITS_SHADERS (read once).
inline const List& EnvList() {
	static const List list = [] {
		const char* value = std::getenv("KYTY_KILL_EXITS_SHADERS");
		return value != nullptr ? ParseList(value) : List {};
	}();
	return list;
}

struct Result {
	bool                  applied = false;
	std::vector<uint32_t> code;   // the rewritten words when applied
	std::string           reason; // why it was not applied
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
constexpr uint32_t SoppOpBranch      = 0x02;
constexpr uint32_t SoppOpCbranchScc1 = 0x05;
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
			return inst.opcode == Opcode::S_CBRANCH_SCC0 || inst.opcode == Opcode::S_CBRANCH_SCC1 ? -1
			                                                                                      : 0;
		case Family::SOP1:
		case Family::SOP2:
		case Family::SOPK:
			if (NameStarts(inst.opcode, {"S_CSELECT", "S_CMOV", "S_ADDC", "S_SUBB"})) return -1;
			if (NameStarts(inst.opcode,
			               {"S_AND_", "S_OR_", "S_XOR_", "S_ANDN2_", "S_ORN2_", "S_NAND_", "S_NOR_",
			                "S_XNOR_", "S_ADD_U32", "S_ADD_I32", "S_SUB_U32", "S_SUB_I32", "S_LSHL",
			                "S_LSHR", "S_ASHR", "S_BFE_", "S_MIN_", "S_MAX_", "S_CMPK_", "S_NOT_",
			                "S_BCNT", "S_WQM_", "S_ABS_", "S_ABSDIFF", "S_ADDK_", "S_QUADMASK"})) {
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

inline bool Structures(std::span<const uint32_t> code, uint32_t* blocks = nullptr) {
	SR::Decoder::Program program;
	SR::Decoder::DecodeProgram(code, program);
	auto graph = SR::CFG::BuildGraph(program);
	if (graph.irreducible || graph.unsupported) return false;
	if (!SR::CFG::Structurize(graph)) return false;
	if (blocks != nullptr) *blocks = static_cast<uint32_t>(graph.blocks.size());
	return true;
}

} // namespace detail

// The rewrite described at the top, for a pixel program's guest code.
inline Result Split(std::span<const uint32_t> code) {
	namespace SR = ShaderRecompiler;
	using namespace detail;
	Result result;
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
		if (inst.opcode == Opcode::S_GETPC_B64 || inst.opcode == Opcode::S_SETPC_B64) {
			return refuse("pc-relative code (S_GETPC_B64 / S_SETPC_B64)");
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
		if (block.inst_end > block.inst_begin && IsKillTail(program, block)) tails.push_back(block.id);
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
			if (std::ranges::none_of(sites, [&](const Site& s) { return s.block == pred && s.tail == tail; })) {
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
			if (std::ranges::any_of(sites, [&](const Site& s) { return s.branch == i + 1u; })) continue;
			if (init == UINT32_MAX && inst.opcode == Opcode::S_MOV_B64 && IsSgpr(inst.dst, live_mask) &&
			    inst.src0.kind == OperandKind::ExecLo && entry != nullptr && i >= entry->inst_begin &&
			    i < entry->inst_end) {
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
		uint32_t pc        = 0; // where X is appended
	};
	std::vector<Gateway> gateways;
	for (const auto& site: sites) {
		if (site.loop < 0) continue;
		result.loop_sites++;
		if (std::ranges::any_of(gateways, [&](const Gateway& g) { return g.loop == site.loop; })) continue;
		const auto& loop    = graph.natural_loops[static_cast<size_t>(site.loop)];
		const auto  in_loop = [&](uint32_t id) {
            return std::ranges::find(loop.body_blocks, id) != loop.body_blocks.end();
		};
		uint32_t exits = 0;
		Gateway  gateway {.loop = site.loop, .tail = site.tail};
		for (const auto id: loop.body_blocks) {
			const auto* block = graph.FindBlock(id);
			for (uint32_t i = block->inst_begin; i < block->inst_end; i++) {
				if (HasSideEffect(program.instructions[i])) return refuse("a side effect in a loop with a kill branch");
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
		if (next == nullptr || use != 1) return refuse("SCC may be read after an in-loop kill branch");
	}

	// The appended code goes right after the last decoded instruction (the decoder stops at an
	// S_ENDPGM whose next word no earlier branch targets); the words after it (the metadata
	// trailer) follow the appended code.
	const auto& last      = program.instructions.back();
	const auto  end_words = static_cast<size_t>(last.pc / 4u) + last.word_count;
	if (end_words > code.size()) return refuse("decoded past the code");
	std::vector<uint32_t> out(code.begin(), code.begin() + static_cast<std::ptrdiff_t>(end_words));
	const auto            retarget = [&](uint32_t inst_index, uint32_t target) {
        const auto& inst = program.instructions[inst_index];
        uint32_t    simm = 0;
        if (!BranchOffset(inst.pc, target, simm)) return false;
        auto& word = out[inst.pc / 4u];
        word       = (word & 0xffff0000u) | simm;
        return true;
	};
	const auto append_tail = [&](uint32_t tail) {
		const auto  pc    = static_cast<uint32_t>(out.size() * 4u);
		const auto* block = graph.FindBlock(tail);
		for (uint32_t w = block->start_pc / 4u; w < block->end_pc / 4u; w++) out.push_back(code[w]);
		result.tail_copies++;
		return pc;
	};
	for (auto& gateway: gateways) {
		gateway.pc         = static_cast<uint32_t>(out.size() * 4u);
		const auto tail_pc = gateway.pc + 12u;
		uint32_t   to_tail = 0;
		uint32_t   to_exit = 0;
		if (!BranchOffset(gateway.pc + 4u, tail_pc, to_tail) ||
		    !BranchOffset(gateway.pc + 8u, gateway.target_pc, to_exit) ||
		    !retarget(gateway.exit_inst, gateway.pc)) {
			return refuse("a branch offset out of range");
		}
		out.push_back(EncodeSopc(SopcOpCmpEqU64, live_mask, InlineZero));
		out.push_back(EncodeSopp(SoppOpCbranchScc1, to_tail));
		out.push_back(EncodeSopp(SoppOpBranch, to_exit));
		append_tail(gateway.tail);
		result.gateways++;
	}
	std::vector<uint32_t> kept_tails;
	for (const auto& site: sites) {
		result.sites++;
		if (site.loop >= 0) {
			out[program.instructions[site.branch].pc / 4u] = EncodeSopp(SoppOpNop, 0);
			continue;
		}
		if (std::ranges::find(kept_tails, site.tail) == kept_tails.end()) {
			kept_tails.push_back(site.tail);
			continue;
		}
		if (!retarget(site.branch, append_tail(site.tail))) return refuse("a branch offset out of range");
	}
	const auto appended = out.size() - end_words;
	if (appended > MaxAppendWords) return refuse("too much appended code");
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
struct Table {
	std::mutex                          mutex;
	std::vector<std::unique_ptr<Entry>> entries; // entries never move or go away
};
inline Table& GetTable() {
	static Table table;
	return table;
}
} // namespace detail

// The entry of a listed program; with `create`, a program not seen yet is rewritten now (and
// `created`, when given, gets the result for the caller's log line). Null: not listed, or not
// known and `create` is false.
inline const Entry* Registered(uint64_t hash, std::span<const uint32_t> code, bool create,
                               Result* created = nullptr) {
	const auto& list = EnvList();
	if (list.Empty() || code.empty() || !list.Listed(hash)) return nullptr;
	auto&            table = detail::GetTable();
	std::scoped_lock lock(table.mutex);
	for (const auto& entry: table.entries) {
		if (entry->hash == hash && entry->original.size() == code.size()) return entry.get();
	}
	if (!create) return nullptr;
	auto entry      = std::make_unique<Entry>();
	entry->hash     = hash;
	entry->original.assign(code.begin(), code.end());
	auto result = Split(entry->original);
	if (result.applied) entry->rewritten = result.code;
	if (created != nullptr) *created = std::move(result);
	table.entries.push_back(std::move(entry));
	return table.entries.back().get();
}

// The entry whose rewritten code `code` is (the same words), or null.
inline const Entry* FindRewritten(uint64_t hash, std::span<const uint32_t> code) {
	if (EnvList().Empty() || code.empty()) return nullptr;
	auto&            table = detail::GetTable();
	std::scoped_lock lock(table.mutex);
	for (const auto& entry: table.entries) {
		if (entry->hash == hash && !entry->rewritten.empty() &&
		    (entry->rewritten.data() == code.data() || std::ranges::equal(entry->rewritten, code))) {
			return entry.get();
		}
	}
	return nullptr;
}

} // namespace Libs::Graphics::KillExits
