#include "graphics/shader/recompiler/ir/passes/BdaWriteSlice.h"

#include "graphics/shader/recompiler/ir/BdaFenceInfo.h"

#include <algorithm>
#include <fmt/format.h>
#include <unordered_map>
#include <unordered_set>

namespace Libs::Graphics::ShaderRecompiler::IR {

const char* BdaSliceWhyName(BdaSliceWhy why) {
	switch (why) {
		case BdaSliceWhy::Eligible: return "eligible";
		case BdaSliceWhy::NotBdaWriter: return "not-bda-writer";
		case BdaSliceWhy::Handle: return "handle";
		case BdaSliceWhy::FormattedStore: return "formatted-store";
		case BdaSliceWhy::AddressStore: return "address-store";
		case BdaSliceWhy::Image: return "image";
		case BdaSliceWhy::Atomic: return "atomic";
		case BdaSliceWhy::LdsAtomic: return "lds-atomic";
		case BdaSliceWhy::Scratch: return "scratch";
		case BdaSliceWhy::Gds: return "gds";
		case BdaSliceWhy::WrittenBinding: return "written-binding";
		case BdaSliceWhy::Clock: return "clock";
		case BdaSliceWhy::Undef: return "undef";
		case BdaSliceWhy::RayTracing: return "ray-tracing";
		case BdaSliceWhy::CallState: return "call-state";
		case BdaSliceWhy::Cfg: return "cfg";
		case BdaSliceWhy::WitnessShape: return "witness-shape";
		case BdaSliceWhy::Other: return "other";
		case BdaSliceWhy::Count: break;
	}
	return "?";
}

namespace {

bool IsBufferAtomic64(ValueOpcode op) {
	switch (op) {
		case ValueOpcode::BufferAtomicSwap64:
		case ValueOpcode::BufferAtomicCmpSwap64:
		case ValueOpcode::BufferAtomicIAdd64:
		case ValueOpcode::BufferAtomicISub64:
		case ValueOpcode::BufferAtomicSMin64:
		case ValueOpcode::BufferAtomicUMin64:
		case ValueOpcode::BufferAtomicSMax64:
		case ValueOpcode::BufferAtomicUMax64:
		case ValueOpcode::BufferAtomicAnd64:
		case ValueOpcode::BufferAtomicOr64:
		case ValueOpcode::BufferAtomicXor64: return true;
		default: return false;
	}
}

// Pure value instructions: the result is a function of the operands (and, for the cross-lane
// ones, of the same operand in the other lanes of the wave, which are in the slice as well).
bool IsPureOrLeaf(ValueOpcode op) {
	switch (op) {
		case ValueOpcode::Phi:
		case ValueOpcode::Identity:
		case ValueOpcode::GetUserData:
		case ValueOpcode::GetBuiltin:
		case ValueOpcode::GetDispatchThreadExtent:
		case ValueOpcode::LaneId:
		case ValueOpcode::GetSrtResource:
		case ValueOpcode::GetAddressResource:
		case ValueOpcode::GetBufferResource:
		case ValueOpcode::ReadConst:
		case ValueOpcode::ReadFirstLane:
		case ValueOpcode::ReadLane:
		case ValueOpcode::WriteLane:
		case ValueOpcode::Ballot:
		case ValueOpcode::AnyLane:
		case ValueOpcode::Permlane16U32:
		case ValueOpcode::PermuteU32:
		case ValueOpcode::BpermuteU32:
		case ValueOpcode::DppMoveU32:
		case ValueOpcode::DppUpdateU32:
		case ValueOpcode::WqmU64:
		case ValueOpcode::SwizzleU32:
		case ValueOpcode::SelectU1:
		case ValueOpcode::SelectU32:
		case ValueOpcode::SelectF32:
		case ValueOpcode::SelectF64: return true;
		default: break;
	}
	// Everything without side effects that is not a memory, image or special-state opcode below.
	return false;
}

class Slicer {
public:
	Slicer(const Program& program, const BdaWriteSliceOptions& options, BdaWriteSliceResult& out)
	    : m_program(program), m_options(options), m_out(out) {}

	void Run() {
		m_out.why = BdaSliceWhy::Eligible;
		if (!IndexBlocks()) {
			Fail(BdaSliceWhy::Cfg, nullptr);
			return;
		}
		if (!FindStores()) {
			return;
		}
		ComputeControlDependence();
		if (!FindSources()) {
			return;
		}
		for (const auto& group: m_out.groups) {
			Visit(group.handle);
		}
		Drain();
		if (m_out.why != BdaSliceWhy::Eligible) {
			return;
		}
		if (!m_options.guarded_skip_store_check) {
			for (const auto exec: m_guarded_execs) {
				for (const auto* store: m_stores) {
					if (!Implies(store->Arg(store->NumArgs() - 1), exec, 0)) {
						m_out.guarded_fallback = true;
						return;
					}
				}
			}
		}
		m_out.eligible    = true;
		m_out.slice_insts = static_cast<uint32_t>(m_slice.size());
		// Witness loads and control blocks in program order.
		for (const auto* block: m_program.blocks) {
			for (const auto& inst: *block) {
				if (const auto it = m_loads.find(&inst); it != m_loads.end()) {
					m_out.witness_loads.push_back(&inst);
					m_out.witness_kinds.push_back(it->second);
				}
			}
		}
		m_out.control_blocks = static_cast<uint32_t>(m_condition_blocks.size());
		std::ranges::sort(m_out.srt_slots);
		m_out.srt_slots.erase(std::unique(m_out.srt_slots.begin(), m_out.srt_slots.end()),
		                      m_out.srt_slots.end());
		std::ranges::sort(m_out.bound_buffers);
		m_out.bound_buffers.erase(
		    std::unique(m_out.bound_buffers.begin(), m_out.bound_buffers.end()),
		    m_out.bound_buffers.end());
	}

private:
	const MemoryInfo* Memory(const Inst& inst) const {
		const auto index = inst.Flags<MemoryFlags>().index;
		return index < m_program.memory_info.size() ? &m_program.memory_info[index] : nullptr;
	}

	void Fail(BdaSliceWhy why, const Inst* inst) {
		if (m_out.why != BdaSliceWhy::Eligible) {
			return; // keep the first reason
		}
		m_out.why        = why;
		m_out.why_opcode = inst != nullptr ? inst->GetOpcode() : ValueOpcode::Void;
		if (inst != nullptr &&
		    (BufferAccessOf(inst->GetOpcode()) != BufferAccess::None ||
		     SharedAccessOf(inst->GetOpcode()) != SharedAccess::None ||
		     AddressOpcodeInfoOf(inst->GetOpcode()).access != AddressAccess::None ||
		     inst->GetOpcode() == ValueOpcode::ReadConstBuffer)) {
			m_out.why_pc = inst->Flags<MemoryFlags>().pc;
		}
	}

	bool IndexBlocks() {
		const auto count = m_program.blocks.size();
		if (m_program.block_info.size() != count) {
			return false;
		}
		for (uint32_t i = 0; i < count; i++) {
			m_block_index[m_program.blocks[i]] = i;
		}
		m_successors.assign(count, {});
		for (uint32_t i = 0; i < count; i++) {
			for (const auto* successor: m_program.blocks[i]->ImmSuccessors()) {
				const auto it = m_block_index.find(successor);
				if (it == m_block_index.end()) {
					return false;
				}
				m_successors[i].push_back(it->second);
			}
		}
		return true;
	}

	bool FindStores() {
		std::unordered_map<const Inst*, size_t> group_of;
		for (const auto* block: m_program.blocks) {
			for (const auto& inst: *block) {
				const auto op = inst.GetOpcode();
				if (AddressOpcodeInfoOf(op).access == AddressAccess::Write) {
					Fail(BdaSliceWhy::AddressStore, &inst);
					return false;
				}
				const auto access = BufferAccessOf(op);
				if (access != BufferAccess::Write && access != BufferAccess::Atomic) {
					continue;
				}
				const auto* memory = Memory(inst);
				if (memory == nullptr || memory->kind != ResourceKind::IndirectBuffer) {
					continue;
				}
				if (memory->formatted || memory->typed) {
					Fail(BdaSliceWhy::FormattedStore, &inst);
					return false;
				}
				const auto  handle = inst.Arg(0);
				const auto* hinst  = handle.IsImmediate() ? nullptr : handle.ResolveInstruction();
				if (hinst == nullptr || hinst->GetOpcode() != ValueOpcode::GetBufferResource ||
				    hinst->NumArgs() != 4u) {
					Fail(BdaSliceWhy::Handle, &inst);
					return false;
				}
				m_stores.push_back(&inst);
				auto [it, inserted] = group_of.try_emplace(hinst, m_out.groups.size());
				if (inserted) {
					m_out.groups.push_back({.handle = hinst});
				}
				auto& group = m_out.groups[it->second];
				group.sites++;
				const auto index   = inst.Arg(1).Resolve();
				const auto soffset = inst.Arg(3).Resolve();
				if (!(index.IsImmediate() && index.GetType() == Type::U32 && index.U32() == 0u)) {
					group.index_zero = false;
				}
				if (soffset.IsImmediate() && soffset.GetType() == Type::U32) {
					group.soffset_max = std::max(group.soffset_max, soffset.U32());
				} else {
					group.soffset_known = false;
				}
				if (IsBufferAtomic64(op)) {
					group.payload = 8u;
				}
			}
		}
		if (m_out.groups.empty()) {
			m_out.why = BdaSliceWhy::NotBdaWriter;
			return false;
		}
		return true;
	}

	// One V# source per distinct four-word tuple; its word instructions must share a block.
	bool FindSources() {
		for (uint32_t g = 0; g < m_out.groups.size(); g++) {
			std::array<Value, 4> words;
			for (uint32_t k = 0; k < 4; k++) {
				words[k] = Strict(m_out.groups[g].handle->Arg(k));
			}
			auto it = std::ranges::find_if(m_out.sources, [&](const BdaVsharpSource& source) {
				return source.words == words;
			});
			if (it == m_out.sources.end()) {
				m_out.sources.push_back({.words = words});
				it = m_out.sources.end() - 1;
			}
			it->groups.push_back(g);
		}
		for (auto& source: m_out.sources) {
			const Block*                    block = nullptr;
			std::unordered_set<const Inst*> words;
			for (const auto& word: source.words) {
				const auto* inst = word.TryInstruction();
				if (inst == nullptr) continue;
				if (block != nullptr && inst->Parent() != block) {
					Fail(BdaSliceWhy::Handle, inst);
					return false;
				}
				block = inst->Parent();
				words.insert(inst);
			}
			if (block == nullptr) {
				// Four constants: nothing to log (rare; not supported).
				Fail(BdaSliceWhy::Handle, m_out.groups[source.groups[0]].handle);
				return false;
			}
			for (const auto& inst: *block) {
				if (words.contains(&inst)) source.log_after = &inst;
			}
			for (const auto* word: words)
				m_word_insts.insert(word);
		}
		return true;
	}

	// The value a chain of identities and phis stands for when every incoming is that one value
	// (strict SSA identity, not EquivalentValue); else the value itself.
	Value Strict(Value value) const {
		value = value.Resolve();
		if (!m_options.invariant_phis) return value;
		const auto* root = value.TryInstruction();
		if (root == nullptr || root->GetOpcode() != ValueOpcode::Phi) return value;
		Value                           only;
		std::vector<Value>              pending {value};
		std::unordered_set<const Inst*> seen;
		while (!pending.empty()) {
			const auto current = pending.back().Resolve();
			pending.pop_back();
			const auto* inst = current.TryInstruction();
			if (inst != nullptr && inst->GetOpcode() == ValueOpcode::Phi) {
				if (seen.insert(inst).second) {
					for (size_t i = 0; i < inst->NumArgs(); i++)
						pending.push_back(inst->Arg(i));
				}
				continue;
			}
			if (only.IsEmpty()) {
				only = current;
			} else if (!(only == current)) {
				return value;
			}
		}
		return only.IsEmpty() ? value : only;
	}

	// Whether lane predicate `a` implies `e` (a is e, or an AND with a side that implies e).
	bool Implies(Value a, Value e, uint32_t depth) const {
		a = Strict(a);
		e = Strict(e);
		if (a == e) return true;
		const auto* inst = a.TryInstruction();
		if (inst == nullptr || depth > 8u || inst->GetOpcode() != ValueOpcode::LogicalAnd)
			return false;
		return Implies(inst->Arg(0), e, depth + 1) || Implies(inst->Arg(1), e, depth + 1);
	}

	// The guarded-read rule's use condition: the read's value only reaches V# word addresses
	// (through pure arithmetic and address resources), never a branch, an LDS write, another load
	// or a store.
	bool FeedsOnlyWordAddresses(const Inst& read) const {
		std::vector<const Inst*>        pending {&read};
		std::unordered_set<const Inst*> seen {&read};
		std::unordered_set<const Inst*> conditions;
		for (const auto& info: m_program.block_info) {
			for (const auto value: {info.condition, info.indirect_target}) {
				if (const auto* inst =
				        value.IsEmpty() || value.IsImmediate() ? nullptr : value.TryInstruction()) {
					conditions.insert(inst);
				}
			}
		}
		while (!pending.empty()) {
			const auto* inst = pending.back();
			pending.pop_back();
			if (conditions.contains(inst)) return false;
			for (const auto& use: inst->Uses()) {
				const auto* user = use.user;
				const auto  op   = user->GetOpcode();
				if (m_word_insts.contains(user)) {
					if (AddressOpcodeInfoOf(op).access == AddressAccess::Read &&
					    use.operand != user->NumArgs() - 1) {
						continue; // an address operand of a V# word load
					}
					return false;
				}
				if (op == ValueOpcode::GetAddressResource || op == ValueOpcode::Identity ||
				    (!HasSideEffects(op) && op != ValueOpcode::Phi &&
				     op != ValueOpcode::Reference && BufferAccessOf(op) == BufferAccess::None &&
				     SharedAccessOf(op) == SharedAccess::None &&
				     AddressOpcodeInfoOf(op).access == AddressAccess::None &&
				     ImageOpcodeInfoOf(op).access == ImageAccess::None &&
				     op != ValueOpcode::ReadConstBuffer)) {
					if (seen.insert(user).second) pending.push_back(user);
					continue;
				}
				return false;
			}
		}
		return true;
	}

	// Control dependence through post-dominators (bitsets over blocks plus a virtual exit).
	void ComputeControlDependence() {
		const auto                         n     = static_cast<uint32_t>(m_program.blocks.size());
		const auto                         words = (n + 1u + 63u) / 64u;
		const auto                         exit  = n;
		std::vector<std::vector<uint64_t>> pdom(n + 1u,
		                                        std::vector<uint64_t>(words, ~uint64_t {0}));
		auto                               set = [&](std::vector<uint64_t>& bits, uint32_t b) {
			bits[b / 64u] |= uint64_t {1} << (b % 64u);
		};
		auto has = [&](const std::vector<uint64_t>& bits, uint32_t b) {
			return (bits[b / 64u] >> (b % 64u)) & 1u;
		};
		std::fill(pdom[exit].begin(), pdom[exit].end(), 0);
		set(pdom[exit], exit);
		for (bool changed = true; changed;) {
			changed = false;
			for (uint32_t b = n; b-- > 0;) {
				std::vector<uint64_t> next(words, ~uint64_t {0});
				if (m_successors[b].empty()) {
					next = pdom[exit];
				} else {
					for (const auto s: m_successors[b]) {
						for (uint32_t w = 0; w < words; w++)
							next[w] &= pdom[s][w];
					}
				}
				set(next, b);
				if (next != pdom[b]) {
					pdom[b] = std::move(next);
					changed = true;
				}
			}
		}
		// A block that cannot reach an exit keeps "every block" as post-dominators: control
		// dependence inside such a region is not derivable, so every branch counts.
		for (uint32_t b = 0; b < n; b++) {
			if (!has(pdom[b], exit)) {
				m_out.cfg_no_exit = true;
			}
		}
		m_control.assign(n, {});
		for (uint32_t a = 0; a < n; a++) {
			if (m_successors[a].size() < 2u && m_program.block_info[a].indirect_target.IsEmpty()) {
				continue;
			}
			for (const auto s: m_successors[a]) {
				for (uint32_t b = 0; b < n; b++) {
					// b is control dependent on a: b post-dominates s and does not strictly
					// post-dominate a.
					if (has(pdom[s], b) && !(b != a && has(pdom[a], b))) {
						m_control[b].push_back(a);
					}
				}
			}
		}
		for (auto& list: m_control) {
			std::ranges::sort(list);
			list.erase(std::unique(list.begin(), list.end()), list.end());
		}
		if (m_out.cfg_no_exit) {
			std::vector<uint32_t> all;
			for (uint32_t a = 0; a < n; a++) {
				if (m_successors[a].size() >= 2u ||
				    !m_program.block_info[a].indirect_target.IsEmpty()) {
					all.push_back(a);
				}
			}
			for (auto& list: m_control)
				list = all;
		}
	}

	void UseValue(Value value) {
		if (value.IsEmpty() || value.IsImmediate()) {
			return;
		}
		if (auto* inst = value.TryInstruction(); inst != nullptr) {
			Visit(inst);
		}
	}

	void Visit(const Inst* inst) {
		if (m_slice.insert(inst).second) {
			m_work.push_back(inst);
		}
	}

	void MarkBlockControl(const Block* block) {
		if (!m_options.control_dependence || block == nullptr) {
			return;
		}
		const auto it = m_block_index.find(block);
		if (it == m_block_index.end()) {
			return;
		}
		if (!m_control_marked.insert(it->second).second) {
			return;
		}
		for (const auto a: m_control[it->second]) {
			UseCondition(a);
		}
	}

	void UseCondition(uint32_t a) {
		if (!m_condition_blocks.insert(a).second) {
			return;
		}
		UseValue(m_program.block_info[a].condition);
		UseValue(m_program.block_info[a].indirect_target);
		// The decision itself is control dependent on what reaches its block.
		MarkBlockControl(m_program.blocks[a]);
	}

	void AddLoad(const Inst& inst, BdaWitnessKind kind) { m_loads.emplace(&inst, kind); }

	void Drain() {
		while (!m_work.empty() && m_out.why == BdaSliceWhy::Eligible) {
			const auto* inst = m_work.back();
			m_work.pop_back();
			Process(*inst);
		}
	}

	// LDS writers a load of [lo, hi) may observe (hi == 0: unknown range).
	void UseLdsWriters(const Inst& load, uint32_t lo, uint32_t hi) {
		if (!m_options.lds_writers) {
			return;
		}
		for (const auto* block: m_program.blocks) {
			for (const auto& inst: *block) {
				const auto access = SharedAccessOf(inst.GetOpcode());
				if (access == SharedAccess::None || access == SharedAccess::Read) {
					continue;
				}
				const auto* memory = Memory(inst);
				if (memory != nullptr && memory->kind == ResourceKind::Gds) {
					continue; // another memory
				}
				uint32_t wlo = 0;
				uint32_t whi = 0;
				if (access == SharedAccess::Write && memory != nullptr) {
					const auto address = inst.Arg(0).Resolve();
					if (address.IsImmediate() && address.GetType() == Type::U32) {
						const auto components =
						    std::max(SharedComponentCount(inst.GetOpcode()), 1u);
						const auto bytes = inst.GetOpcode() == ValueOpcode::WriteSharedU8 ? 1u
						                   : inst.GetOpcode() == ValueOpcode::WriteSharedU16
						                       ? 2u
						                       : 4u * components;
						wlo              = address.U32() + memory->offset;
						whi              = wlo + bytes;
					}
				}
				const bool overlap = hi == 0u || whi == 0u || (wlo < hi && lo < whi);
				if (!overlap) {
					continue;
				}
				if (access != SharedAccess::Write) {
					Fail(BdaSliceWhy::LdsAtomic, &inst);
					return;
				}
				if (m_lds_writers.insert(&inst).second) {
					m_out.lds_writers++;
				}
				Visit(&inst);
			}
		}
		(void)load;
	}

	void Process(const Inst& inst) {
		const auto op = inst.GetOpcode();
		if (op == ValueOpcode::Phi) {
			if (const auto only = Strict(Value(const_cast<Inst*>(&inst)));
			    m_options.invariant_phis && !(only == Value(const_cast<Inst*>(&inst)))) {
				UseValue(only); // the same value on every path: no path decision to record
				return;
			}
		}
		MarkBlockControl(inst.Parent());
		if (op == ValueOpcode::Phi) {
			for (size_t i = 0; i < inst.NumArgs(); i++) {
				UseValue(inst.Arg(i));
				if (m_options.phi_predecessors) {
					const auto* pred = inst.PhiBlock(i);
					MarkBlockControl(pred);
					if (const auto it = m_block_index.find(pred);
					    it != m_block_index.end() &&
					    (m_successors[it->second].size() >= 2u ||
					     !m_program.block_info[it->second].indirect_target.IsEmpty())) {
						UseCondition(it->second);
					}
				}
			}
			return;
		}
		switch (op) {
			case ValueOpcode::GetUserData: {
				if (inst.NumArgs() == 1 && inst.Arg(0).GetType() == Type::ScalarReg) {
					const auto reg = RegIndex(inst.Arg(0).ScalarRegister());
					if (reg >= m_program.user_data_base && reg - m_program.user_data_base < 64u) {
						m_out.user_data_mask |= uint64_t {1} << (reg - m_program.user_data_base);
					} else {
						m_out.user_data_high = true;
					}
				} else {
					m_out.user_data_high = true;
				}
				return;
			}
			case ValueOpcode::ReadConst: {
				const auto slot = inst.NumArgs() == 2 ? inst.Arg(1).Resolve() : Value();
				if (slot.IsImmediate() && slot.GetType() == Type::U32) {
					m_out.srt_slots.push_back(slot.U32());
				} else {
					m_out.srt_dynamic = true;
					for (size_t i = 0; i < inst.NumArgs(); i++)
						UseValue(inst.Arg(i));
				}
				return;
			}
			case ValueOpcode::GetBuiltin:
			case ValueOpcode::GetDispatchThreadExtent: m_out.builtins = true; return;
			case ValueOpcode::LaneId:
			case ValueOpcode::GetSrtResource: return;
			case ValueOpcode::ReadFirstLane: {
				const auto  exec = Strict(inst.Arg(1));
				const auto* sel  = Strict(inst.Arg(0)).TryInstruction();
				if (m_options.guarded_reads && sel != nullptr &&
				    sel->GetOpcode() == ValueOpcode::SelectU32 && Strict(sel->Arg(0)) == exec &&
				    FeedsOnlyWordAddresses(inst)) {
					m_out.guarded_reads++;
					m_guarded_execs.push_back(exec);
					MarkBlockControl(sel->Parent());
					UseValue(sel->Arg(1));
					UseValue(inst.Arg(1));
					return;
				}
				break;
			}
			case ValueOpcode::ReadClockRealtime64: Fail(BdaSliceWhy::Clock, &inst); return;
			case ValueOpcode::UndefU1:
			case ValueOpcode::UndefU8:
			case ValueOpcode::UndefU16:
			case ValueOpcode::UndefU32:
			case ValueOpcode::UndefU64: Fail(BdaSliceWhy::Undef, &inst); return;
			case ValueOpcode::GetScratchResource: Fail(BdaSliceWhy::Scratch, &inst); return;
			case ValueOpcode::GetBufferResource:
			case ValueOpcode::GetAddressResource:
				for (size_t i = 0; i < inst.NumArgs(); i++)
					UseValue(inst.Arg(i));
				return;
			case ValueOpcode::LoadDeviceAddressU32: Fail(BdaSliceWhy::WitnessShape, &inst); return;
			default: break;
		}
		const auto name = ValueOpcodeName(op);
		if (name.starts_with("CallState")) {
			Fail(BdaSliceWhy::CallState, &inst);
			return;
		}
		if (name.starts_with("RayQuery") || name.starts_with("Bvh")) {
			Fail(BdaSliceWhy::RayTracing, &inst);
			return;
		}
		if (ImageOpcodeInfoOf(op).access != ImageAccess::None || name.starts_with("Image") ||
		    op == ValueOpcode::GetImageResource || op == ValueOpcode::GetSamplerResource ||
		    op == ValueOpcode::MakeImageAddress) {
			Fail(BdaSliceWhy::Image, &inst);
			return;
		}
		if (const auto address = AddressOpcodeInfoOf(op); address.access != AddressAccess::None) {
			const auto* memory = Memory(inst);
			if (memory == nullptr || memory->kind == ResourceKind::Scratch ||
			    inst.Arg(0).IsImmediate() ||
			    inst.Arg(0).ResolveInstruction()->GetOpcode() == ValueOpcode::GetScratchResource) {
				Fail(BdaSliceWhy::Scratch, &inst);
				return;
			}
			if (op != ValueOpcode::LoadAddressU32) {
				Fail(BdaSliceWhy::WitnessShape, &inst); // subword address loads
				return;
			}
			AddLoad(inst, BdaWitnessKind::Address);
			for (size_t i = 0; i < inst.NumArgs(); i++)
				UseValue(inst.Arg(i));
			return;
		}
		if (const auto access = BufferAccessOf(op);
		    access != BufferAccess::None || op == ValueOpcode::ReadConstBuffer) {
			if (access == BufferAccess::Atomic || access == BufferAccess::Write) {
				Fail(BdaSliceWhy::Atomic, &inst);
				return;
			}
			const auto* memory = Memory(inst);
			if (memory == nullptr) {
				Fail(BdaSliceWhy::Other, &inst);
				return;
			}
			if (memory->kind == ResourceKind::IndirectBuffer) {
				Fail(BdaSliceWhy::WitnessShape, &inst); // a load through a computed V#
				return;
			}
			if (op == ValueOpcode::LoadBufferU8 || op == ValueOpcode::LoadBufferU16 ||
			    memory->typed) {
				Fail(BdaSliceWhy::WitnessShape, &inst);
				return;
			}
			if (memory->kind == ResourceKind::Buffer ||
			    memory->kind == ResourceKind::ScalarBuffer) {
				if (memory->resource >= m_program.info.buffers.size()) {
					Fail(BdaSliceWhy::Other, &inst);
					return;
				}
				const auto& buffer = m_program.info.buffers[memory->resource];
				if (buffer.written || buffer.atomic) {
					Fail(BdaSliceWhy::WrittenBinding, &inst);
					return;
				}
				m_out.bound_buffers.push_back(memory->resource);
				AddLoad(inst, BdaWitnessKind::Bound);
				// The binding's guest range is the host's (compared per dispatch); its V# words are
				// not program values. Index, offsets and EXEC are.
				for (size_t i = 1; i < inst.NumArgs(); i++)
					UseValue(inst.Arg(i));
				return;
			}
			Fail(BdaSliceWhy::Other, &inst);
			return;
		}
		if (const auto shared = SharedAccessOf(op); shared != SharedAccess::None) {
			const auto* memory = Memory(inst);
			if (memory != nullptr && memory->kind == ResourceKind::Gds) {
				Fail(BdaSliceWhy::Gds, &inst);
				return;
			}
			if (shared != SharedAccess::Read && shared != SharedAccess::Write) {
				Fail(shared == SharedAccess::Atomic ? BdaSliceWhy::Atomic : BdaSliceWhy::LdsAtomic,
				     &inst);
				return;
			}
			for (size_t i = 0; i < inst.NumArgs(); i++)
				UseValue(inst.Arg(i));
			if (shared == SharedAccess::Read) {
				uint32_t   lo      = 0;
				uint32_t   hi      = 0;
				const auto address = inst.Arg(0).Resolve();
				if (memory != nullptr && address.IsImmediate() && address.GetType() == Type::U32) {
					const auto components = std::max(SharedComponentCount(op), 1u);
					const auto bytes      = op == ValueOpcode::LoadSharedU8    ? 1u
					                        : op == ValueOpcode::LoadSharedU16 ? 2u
					                                                           : 4u * components;
					lo                    = address.U32() + memory->offset;
					hi                    = lo + bytes;
				}
				UseLdsWriters(inst, lo, hi);
			}
			return;
		}
		if (IsPureOrLeaf(op) || !HasSideEffects(op)) {
			for (size_t i = 0; i < inst.NumArgs(); i++)
				UseValue(inst.Arg(i));
			return;
		}
		Fail(BdaSliceWhy::Other, &inst);
	}

	const Program&              m_program;
	const BdaWriteSliceOptions& m_options;
	BdaWriteSliceResult&        m_out;

	std::unordered_map<const Block*, uint32_t>      m_block_index;
	std::vector<std::vector<uint32_t>>              m_successors;
	std::vector<std::vector<uint32_t>>              m_control;
	std::unordered_set<uint32_t>                    m_control_marked;
	std::unordered_set<uint32_t>                    m_condition_blocks;
	std::unordered_set<const Inst*>                 m_slice;
	std::unordered_set<const Inst*>                 m_lds_writers;
	std::unordered_map<const Inst*, BdaWitnessKind> m_loads;
	std::vector<const Inst*>                        m_work;
	std::vector<const Inst*>                        m_stores;
	std::unordered_set<const Inst*>                 m_word_insts;
	std::vector<Value>                              m_guarded_execs;
};

} // namespace

BdaWriteSliceResult AnalyzeBdaWriteSlice(const Program&              program,
                                         const BdaWriteSliceOptions& options) {
	BdaWriteSliceResult result;
	Slicer(program, options, result).Run();
	if (result.guarded_fallback) {
		// A guarded read whose EXEC some store does not imply: analyse again without the rule.
		auto strict          = options;
		strict.guarded_reads = false;
		result               = {};
		Slicer(program, strict, result).Run();
		result.guarded_fallback = true;
	}
	if (!result.eligible) {
		result.witness_loads.clear();
		result.witness_kinds.clear();
	}
	return result;
}

std::vector<uint32_t> EncodeBdaFence(const Program& program, const BdaWriteSliceResult& result) {
	BdaFence::Info info;
	info.eligible       = result.eligible;
	info.why            = static_cast<uint32_t>(result.why);
	info.user_data_mask = result.user_data_mask;
	info.user_data_high = result.user_data_high;
	info.srt_dynamic    = result.srt_dynamic;
	info.builtins       = result.builtins;
	if (result.eligible) {
		for (const auto& source: result.sources) {
			BdaFence::SourceFacts facts;
			for (const auto g: source.groups) {
				const auto& group     = result.groups[g];
				facts.index_dynamic   = facts.index_dynamic || !group.index_zero;
				facts.soffset_unknown = facts.soffset_unknown || !group.soffset_known;
				facts.soffset_max     = std::max(facts.soffset_max, group.soffset_max);
				facts.payload         = std::max(facts.payload, group.payload);
			}
			info.sources.push_back(facts);
		}
		for (size_t i = 0; i < result.witness_loads.size(); i++) {
			const auto& inst  = *result.witness_loads[i];
			const auto  index = inst.Flags<MemoryFlags>().index;
			info.site_bindings.push_back(result.witness_kinds[i] == BdaWitnessKind::Bound &&
			                                     index < program.memory_info.size()
			                                 ? program.memory_info[index].resource
			                                 : UINT32_MAX);
		}
		for (const auto slot: result.srt_slots) {
			// An unknown slot keeps the whole SRT in the comparison.
			if (slot < program.srt_reads.size()) {
				info.srt_flat.push_back(program.srt_reads[slot].flat_offset);
			} else {
				info.srt_dynamic = true;
			}
		}
		std::ranges::sort(info.srt_flat);
		info.srt_flat.erase(std::unique(info.srt_flat.begin(), info.srt_flat.end()),
		                    info.srt_flat.end());
	}
	return BdaFence::Encode(info);
}

BdaFenceEmitPlan MakeBdaFenceEmitPlan(const BdaWriteSliceResult& result) {
	BdaFenceEmitPlan plan;
	if (!result.eligible) {
		return plan;
	}
	for (size_t i = 0; i < result.witness_loads.size(); i++) {
		plan.sites.emplace(result.witness_loads[i], static_cast<uint32_t>(i));
	}
	for (size_t s = 0; s < result.sources.size(); s++) {
		const auto& source = result.sources[s];
		plan.source_handles.push_back(result.groups[source.groups[0]].handle);
		plan.sources_after[source.log_after].push_back(static_cast<uint32_t>(s));
	}
	return plan;
}

namespace {
thread_local const BdaFenceEmitPlan* g_bda_fence_plan = nullptr;
} // namespace

const BdaFenceEmitPlan* BdaFenceCurrentPlan() {
	return g_bda_fence_plan;
}

BdaFenceEmitScope::BdaFenceEmitScope(const BdaFenceEmitPlan* plan): m_previous(g_bda_fence_plan) {
	g_bda_fence_plan = plan;
}

BdaFenceEmitScope::~BdaFenceEmitScope() {
	g_bda_fence_plan = m_previous;
}

std::string DescribeBdaWriteSlice(const Program& program, const BdaWriteSliceResult& result,
                                  bool verbose) {
	uint32_t address = 0, indirect = 0, bound = 0;
	for (const auto kind: result.witness_kinds) {
		(kind == BdaWitnessKind::Address    ? address
		 : kind == BdaWitnessKind::Indirect ? indirect
		                                    : bound)++;
	}
	uint32_t sites = 0;
	for (const auto& group: result.groups)
		sites += group.sites;
	auto line = fmt::format(
	    "BdaFence program 0x{:016x}: {} {}{} | store handles {} sites {} | slice {} insts, witness "
	    "loads {} (address {} indirect {} bound {}), user data mask 0x{:x}{}, srt slots {}{}, "
	    "builtins {}, lds writers {}, control blocks {}{}, V# sources {}, guarded reads {}{}",
	    program.shader_hash, result.eligible ? "ELIGIBLE" : "not eligible",
	    BdaSliceWhyName(result.why),
	    result.eligible
	        ? std::string()
	        : fmt::format(" ({} at pc 0x{:x})", ValueOpcodeName(result.why_opcode), result.why_pc),
	    result.groups.size(), sites, result.slice_insts, result.witness_loads.size(), address,
	    indirect, bound, result.user_data_mask, result.user_data_high ? "+high" : "",
	    result.srt_slots.size(), result.srt_dynamic ? "+dynamic" : "", result.builtins ? 1 : 0,
	    result.lds_writers, result.control_blocks, result.cfg_no_exit ? " (cfg without exit)" : "",
	    result.sources.size(), result.guarded_reads,
	    result.guarded_fallback ? " (guarded fallback)" : "");
	for (size_t g = 0; g < result.groups.size(); g++) {
		const auto& group = result.groups[g];
		line +=
		    fmt::format("\n  handle {}: {} sites, index {}, soffset {}, payload {}", g, group.sites,
		                group.index_zero ? "0" : "dynamic",
		                group.soffset_known ? fmt::format("<= {}", group.soffset_max) : "dynamic",
		                group.payload);
	}
	if (verbose) {
		for (size_t i = 0; i < result.witness_loads.size(); i++) {
			const auto& inst = *result.witness_loads[i];
			const auto  kind = result.witness_kinds[i];
			line += fmt::format("\n  witness {} pc 0x{:x} {}", ValueOpcodeName(inst.GetOpcode()),
			                    inst.Flags<MemoryFlags>().pc,
			                    kind == BdaWitnessKind::Address    ? "address"
			                    : kind == BdaWitnessKind::Indirect ? "indirect"
			                                                       : "bound");
		}
	}
	return line;
}

} // namespace Libs::Graphics::ShaderRecompiler::IR
