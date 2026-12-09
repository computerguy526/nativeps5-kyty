// KYTY_BDA_FENCE (nps5 rysettle design E, rule F0): the static slice of the V# selection of a
// BDA-writing program (ir/passes/BdaWriteSlice.h) on synthetic IR. Each case builds a small
// program whose stores go through a V# read from a descriptor table, and checks eligibility, the
// reason, the witnessed loads and the host-checked sources. Mutants switch off one part of the
// analysis (control dependence, LDS writers, phi predecessors); a case must then give a wrong
// answer, so the tests show they would catch the missing part. No GPU, no game data.
#include "graphics/shader/recompiler/ir/BdaFenceInfo.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/BdaWriteSlice.h"
#include "graphics/shader/shader.h"

#include "graphics/shader/recompiler/ir/Block.cpp"
#include "graphics/shader/recompiler/ir/Program.cpp"
#include "graphics/shader/recompiler/ir/Type.cpp"
#include "graphics/shader/recompiler/ir/Value.cpp"
#include "graphics/shader/recompiler/ir/opcodes/ValueOpcodes.cpp"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

// Host stand-in for the guest-memory reader SrtWalker.cpp links against (kernel/memory.h).
namespace Libs::LibKernel::Memory {
const void* GuestReadPtr(uint64_t vaddr, uint64_t /*size*/) noexcept {
	return reinterpret_cast<const void*>(static_cast<uintptr_t>(vaddr));
}
} // namespace Libs::LibKernel::Memory

namespace {

using namespace Libs::Graphics::ShaderRecompiler::IR;
using Libs::Graphics::ShaderType;

int g_checks   = 0;
int g_failures = 0;

void Check(bool condition, const std::string& what) {
	g_checks++;
	if (!condition) {
		g_failures++;
		std::printf("FAIL: %s\n", what.c_str());
	}
}

// Binding 0: read-only job records. Binding 1: a buffer the program writes (WrittenBinding case).
struct Fixture {
	Program program;
	std::vector<Block*> blocks;

	explicit Fixture(uint32_t block_count = 1) {
		program.stage           = ShaderType::Compute;
		program.user_data_count = 16;
		for (uint32_t i = 0; i < block_count; i++) {
			auto storage = std::make_unique<Block>();
			blocks.push_back(storage.get());
			program.blocks.push_back(storage.get());
			program.block_storage.push_back(std::move(storage));
			program.block_info.push_back({.id = i});
		}
		Libs::Graphics::ShaderRecompiler::IR::BufferResource jobs;
		jobs.read = true;
		Libs::Graphics::ShaderRecompiler::IR::BufferResource out;
		out.read    = true;
		out.written = true;
		program.info.buffers    = {jobs, out};
		program.info.bda_writes = true;
	}

	Value Emit(uint32_t b, ValueOpcode opcode, std::initializer_list<Value> args, MemoryFlags flags = {}) {
		uint64_t bits = 0;
		std::memcpy(&bits, &flags, sizeof(flags));
		return Value(&blocks[b]->AppendNewInst(opcode, args, bits));
	}
	MemoryFlags Memory(ResourceKind kind, uint32_t resource = 0, uint32_t offset = 0, uint32_t pc = 0) {
		MemoryInfo memory;
		memory.kind      = kind;
		memory.resource  = resource;
		memory.offset    = offset;
		memory.data_bits = 32;
		program.memory_info.push_back(memory);
		return {static_cast<uint32_t>(program.memory_info.size() - 1u), pc};
	}
	void Branch(uint32_t from, uint32_t to) { blocks[from]->AddBranch(blocks[to]); }
	void Condition(uint32_t b, Value condition) { program.block_info[b].condition = condition; }

	Value UserData(uint32_t b, uint32_t reg) {
		return Emit(b, ValueOpcode::GetUserData, {Value(static_cast<Libs::Graphics::ShaderRecompiler::IR::ScalarReg>(reg))});
	}
	Value WorkgroupX(uint32_t b) {
		return Emit(b, ValueOpcode::GetBuiltin,
		            {Value(static_cast<uint32_t>(StageInputKind::WorkgroupId)), Value(0u)});
	}
	// A job record word of binding `binding` at `index` (bound buffer load).
	Value Job(uint32_t b, Value index, uint32_t binding = 0) {
		const auto handle = Emit(b, ValueOpcode::GetBufferResource, {Value(0u), Value(0u), Value(0u), Value(0u)});
		return Emit(b, ValueOpcode::LoadBufferU32, {handle, index, Value(0u), Value(0u), Value(true)},
		            Memory(ResourceKind::Buffer, binding, 0, 0x100));
	}
	// The V# at table[user data 4:5] + slot * 16 (four scalar address loads).
	Value TableVsharp(uint32_t b, Value slot, uint32_t base_reg = 4) {
		const auto table  = Emit(b, ValueOpcode::GetAddressResource, {UserData(b, base_reg), UserData(b, base_reg + 1)});
		const auto offset = Emit(b, ValueOpcode::ShiftLeftLogical32, {slot, Value(4u)});
		std::array<Value, 4> words;
		for (uint32_t k = 0; k < 4; k++) {
			words[k] = Emit(b, ValueOpcode::LoadAddressU32, {table, offset, Value(0u), Value(true)},
			                Memory(ResourceKind::ScalarAddress, 0, k * 4u, 0x200 + k));
		}
		return Emit(b, ValueOpcode::GetBufferResource, {words[0], words[1], words[2], words[3]});
	}
	void Store(uint32_t b, Value vsharp, Value index = Value(0u), Value soffset = Value(0u),
	           Value exec = Value(true)) {
		Emit(b, ValueOpcode::StoreBufferU32, {vsharp, index, Value(0u), soffset, Value(7u), exec},
		     Memory(ResourceKind::IndirectBuffer, NoIndirectBufferResource, 0, 0x300));
	}
	Value ImageRead(uint32_t b) {
		const auto image = Emit(b, ValueOpcode::GetImageResource,
		                        {Value(0u), Value(0u), Value(0u), Value(0u), Value(0u), Value(0u), Value(0u), Value(0u)});
		const auto texel = Emit(b, ValueOpcode::ImageRead, {image, Value(0u), Value(true)}, Memory(ResourceKind::Image));
		return Emit(b, ValueOpcode::CompositeExtractU32x4, {texel, Value(0u)});
	}
	BdaWriteSliceResult Analyze(const BdaWriteSliceOptions& options = {}) {
		return AnalyzeBdaWriteSlice(program, options);
	}
};

std::string Why(const BdaWriteSliceResult& r) {
	return BdaSliceWhyName(r.why);
}

// slot = jobs[workgroup.x]; V# = table[slot]; store through it.
void TestTableEligible() {
	Fixture f;
	const auto slot = f.Job(0, f.WorkgroupX(0));
	f.Store(0, f.TableVsharp(0, slot));
	const auto r = f.Analyze();
	Check(r.eligible, "table V#: eligible (" + Why(r) + ")");
	Check(r.groups.size() == 1 && r.groups[0].sites == 1, "table V#: one handle, one site");
	Check(r.groups.size() == 1 && r.groups[0].index_zero && r.groups[0].soffset_known &&
	          r.groups[0].soffset_max == 0u && r.groups[0].payload == 4u,
	      "table V#: index 0, soffset 0, payload 4");
	uint32_t address = 0, bound = 0;
	for (const auto kind: r.witness_kinds) (kind == BdaWitnessKind::Address ? address : bound)++;
	Check(address == 4u && bound == 1u, "table V#: witness = 4 table words + 1 job word");
	Check(r.user_data_mask == ((1ull << 4) | (1ull << 5)), "table V#: user data 4 and 5");
	Check(r.builtins, "table V#: workgroup id counted");
	Check(r.bound_buffers == std::vector<uint32_t> {0}, "table V#: binding 0 read");
	Check(r.lds_writers == 0u && r.control_blocks == 0u, "table V#: no LDS, no branch");
	const auto line = DescribeBdaWriteSlice(f.program, r, true);
	Check(line.find("ELIGIBLE") != std::string::npos && line.find("witness LoadAddressU32 pc 0x200 address") != std::string::npos,
	      "table V#: description names the result and the witnessed loads");
}

void TestNotBdaWriterAndHandle() {
	{
		Fixture f;
		(void)f.Job(0, f.WorkgroupX(0));
		const auto r = f.Analyze();
		Check(!r.eligible && r.why == BdaSliceWhy::NotBdaWriter, "no BDA store: not-bda-writer (" + Why(r) + ")");
	}
	{
		Fixture f;
		// A store whose handle is a select of two V#s, not a GetBufferResource.
		const auto a   = f.TableVsharp(0, Value(1u));
		const auto b   = f.TableVsharp(0, Value(2u));
		const auto sel = f.Emit(0, ValueOpcode::SelectU32, {Value(true), a, b});
		f.Store(0, sel);
		const auto r = f.Analyze();
		Check(!r.eligible && r.why == BdaSliceWhy::Handle, "handle not a GetBufferResource: handle (" + Why(r) + ")");
	}
	{
		Fixture f;
		const auto vsharp = f.TableVsharp(0, Value(1u));
		auto       flags  = f.Memory(ResourceKind::IndirectBuffer, NoIndirectBufferResource);
		f.program.memory_info.back().formatted = true;
		f.Emit(0, ValueOpcode::StoreBufferU32, {vsharp, Value(0u), Value(0u), Value(0u), Value(7u), Value(true)}, flags);
		const auto r = f.Analyze();
		Check(!r.eligible && r.why == BdaSliceWhy::FormattedStore, "formatted BDA store: formatted-store (" + Why(r) + ")");
	}
	{
		Fixture f;
		f.Store(0, f.TableVsharp(0, Value(1u)));
		const auto addr = f.Emit(0, ValueOpcode::GetAddressResource, {f.UserData(0, 6), f.UserData(0, 7)});
		f.Emit(0, ValueOpcode::StoreAddressU32, {addr, Value(0u), Value(0u), Value(1u), Value(true)},
		       f.Memory(ResourceKind::Global));
		const auto r = f.Analyze();
		Check(!r.eligible && r.why == BdaSliceWhy::AddressStore, "raw address store as well: address-store (" + Why(r) + ")");
	}
}

void TestIneligibleSources() {
	{
		Fixture f; // slot read from an image
		f.Store(0, f.TableVsharp(0, f.ImageRead(0)));
		const auto r = f.Analyze();
		Check(!r.eligible && r.why == BdaSliceWhy::Image, "slot from an image: image (" + Why(r) + ")");
	}
	{
		Fixture f; // slot = an atomic's result on the job buffer
		const auto handle = f.Emit(0, ValueOpcode::GetBufferResource, {Value(0u), Value(0u), Value(0u), Value(0u)});
		const auto slot   = f.Emit(0, ValueOpcode::BufferAtomicIAdd32,
		                           {handle, Value(0u), Value(0u), Value(0u), Value(1u), Value(true)},
		                           f.Memory(ResourceKind::Buffer, 0));
		f.Store(0, f.TableVsharp(0, slot));
		const auto r = f.Analyze();
		Check(!r.eligible && r.why == BdaSliceWhy::Atomic, "slot from an atomic: atomic (" + Why(r) + ")");
	}
	{
		Fixture f; // slot from the binding the program writes
		f.Store(0, f.TableVsharp(0, f.Job(0, f.WorkgroupX(0), 1)));
		const auto r = f.Analyze();
		Check(!r.eligible && r.why == BdaSliceWhy::WrittenBinding, "slot from a written binding: written-binding (" + Why(r) + ")");
	}
	{
		Fixture f; // undefined slot
		f.Store(0, f.TableVsharp(0, f.Emit(0, ValueOpcode::UndefU32, {})));
		const auto r = f.Analyze();
		Check(!r.eligible && r.why == BdaSliceWhy::Undef, "undefined slot: undef (" + Why(r) + ")");
	}
	{
		Fixture f; // slot from the clock
		const auto clock = f.Emit(0, ValueOpcode::ReadClockRealtime64, {});
		f.Store(0, f.TableVsharp(0, f.Emit(0, ValueOpcode::ConvertU32U16, {clock})));
		const auto r = f.Analyze();
		Check(!r.eligible && r.why == BdaSliceWhy::Clock, "slot from the clock: clock (" + Why(r) + ")");
	}
	{
		Fixture f; // the table base from guest memory (a BDA load of a pointer): still witnessable
		const auto ptrs  = f.Emit(0, ValueOpcode::GetAddressResource, {f.UserData(0, 2), f.UserData(0, 3)});
		const auto lo    = f.Emit(0, ValueOpcode::LoadAddressU32, {ptrs, Value(0u), Value(0u), Value(true)},
		                          f.Memory(ResourceKind::ScalarAddress, 0, 240));
		const auto hi    = f.Emit(0, ValueOpcode::LoadAddressU32, {ptrs, Value(0u), Value(0u), Value(true)},
		                          f.Memory(ResourceKind::ScalarAddress, 0, 244));
		const auto table = f.Emit(0, ValueOpcode::GetAddressResource, {lo, hi});
		std::array<Value, 4> words;
		for (uint32_t k = 0; k < 4; k++) {
			words[k] = f.Emit(0, ValueOpcode::LoadAddressU32, {table, Value(16u), Value(0u), Value(true)},
			                  f.Memory(ResourceKind::ScalarAddress, 0, k * 4u));
		}
		f.Store(0, f.Emit(0, ValueOpcode::GetBufferResource, {words[0], words[1], words[2], words[3]}));
		const auto r = f.Analyze();
		Check(r.eligible && r.witness_loads.size() == 6u, "table base from guest memory: eligible, 6 witnessed words (" + Why(r) + ")");
		Check(r.user_data_mask == ((1ull << 2) | (1ull << 3)), "table base from guest memory: user data 2 and 3");
	}
}

// Block 0 branches on an image texel to block 1 (holds the V# load and the store) or block 2.
void TestControlDependence() {
	auto build = [](Fixture& f) {
		const auto texel = f.ImageRead(0);
		const auto cond  = f.Emit(0, ValueOpcode::INotEqual32, {texel, Value(0u)});
		f.Condition(0, cond);
		f.Branch(0, 1);
		f.Branch(0, 2);
		f.Branch(1, 2);
		f.Store(1, f.TableVsharp(1, f.Job(1, f.WorkgroupX(1))));
	};
	{
		Fixture f(3);
		build(f);
		const auto r = f.Analyze();
		Check(!r.eligible && r.why == BdaSliceWhy::Image, "V# under an image branch: image (" + Why(r) + ")");
	}
	{
		Fixture f(3);
		build(f);
		const auto r = f.Analyze({.control_dependence = false});
		Check(r.eligible, "mutant without control dependence: wrongly eligible (caught)");
	}
	{
		// The same shape with a branch on a job word: eligible, one control block.
		Fixture f(3);
		const auto cond = f.Emit(0, ValueOpcode::INotEqual32, {f.Job(0, Value(3u)), Value(0u)});
		f.Condition(0, cond);
		f.Branch(0, 1);
		f.Branch(0, 2);
		f.Branch(1, 2);
		f.Store(1, f.TableVsharp(1, f.Job(1, f.WorkgroupX(1))));
		const auto r = f.Analyze();
		Check(r.eligible && r.control_blocks == 1u && r.witness_loads.size() == 6u,
		      "V# under a job-word branch: eligible, 1 control block, 6 witnessed loads (" + Why(r) + ")");
	}
	{
		// The store after the merge does not depend on the branch: eligible, no control block.
		Fixture f(4);
		const auto cond = f.Emit(0, ValueOpcode::INotEqual32, {f.ImageRead(0), Value(0u)});
		f.Condition(0, cond);
		f.Branch(0, 1);
		f.Branch(0, 2);
		f.Branch(1, 3);
		f.Branch(2, 3);
		f.Store(3, f.TableVsharp(3, f.Job(3, f.WorkgroupX(3))));
		const auto r = f.Analyze();
		Check(r.eligible && r.control_blocks == 0u, "V# after the merge of an image branch: eligible (" + Why(r) + ")");
	}
}

// A loop whose trip count comes from an image: the V# loaded inside the loop body.
void TestLoop() {
	// 0 -> 1 (header: i = phi(0, i + 1); cond = i < image) -> 2 (body: V#, store) -> 1; 1 -> 3 (exit)
	Fixture f(4);
	const auto limit = f.ImageRead(0);
	f.Branch(0, 1);
	auto&      phi   = f.blocks[1]->AppendNewInst(ValueOpcode::Phi, {});
	const auto i     = Value(&phi);
	const auto cond  = f.Emit(1, ValueOpcode::ULessThan32, {i, limit});
	f.Condition(1, cond);
	f.Branch(1, 2);
	f.Branch(1, 3);
	f.Store(2, f.TableVsharp(2, f.Job(2, f.WorkgroupX(2))));
	const auto next = f.Emit(2, ValueOpcode::IAdd32, {i, Value(1u)});
	f.Branch(2, 1);
	phi.AddPhiOperand(f.blocks[0], Value(0u));
	phi.AddPhiOperand(f.blocks[2], next);
	const auto r = f.Analyze();
	Check(!r.eligible && r.why == BdaSliceWhy::Image, "V# inside an image-bounded loop: image (" + Why(r) + ")");
}

// Block 0 branches on an image texel; blocks 1 and 2 load different slots; block 3 merges them in a
// phi, builds the V# and stores. Block 3 post-dominates everything: only the phi's predecessors tie
// the slot to the branch.
void TestPhiPredecessors() {
	auto build = [](Fixture& f) {
		const auto cond = f.Emit(0, ValueOpcode::INotEqual32, {f.ImageRead(0), Value(0u)});
		f.Condition(0, cond);
		f.Branch(0, 1);
		f.Branch(0, 2);
		f.Branch(1, 3);
		f.Branch(2, 3);
		// Both candidates are read before the branch, so only the phi ties the choice to it.
		const auto a  = f.Job(0, Value(1u));
		const auto b  = f.Job(0, Value(2u));
		auto&      ph = f.blocks[3]->AppendNewInst(ValueOpcode::Phi, {});
		ph.AddPhiOperand(f.blocks[1], a);
		ph.AddPhiOperand(f.blocks[2], b);
		f.Store(3, f.TableVsharp(3, Value(&ph)));
	};
	{
		Fixture f(4);
		build(f);
		const auto r = f.Analyze();
		Check(!r.eligible && r.why == BdaSliceWhy::Image, "slot phi over an image branch: image (" + Why(r) + ")");
	}
	{
		Fixture f(4);
		build(f);
		const auto r = f.Analyze({.phi_predecessors = false});
		Check(r.eligible, "mutant without phi predecessors: wrongly eligible (caught)");
	}
}

// Lane 0 writes the slot to LDS[84] (from the job buffer); a second writer puts an image texel at
// LDS[0] (exact) or at an unknown address; every lane reads LDS[84].
void TestLds() {
	auto build = [](Fixture& f, bool exact, uint32_t image_at) {
		const auto slot = f.Job(0, f.WorkgroupX(0));
		f.Emit(0, ValueOpcode::WriteSharedU32, {Value(84u), slot, Value(true)}, f.Memory(ResourceKind::Lds));
		const auto texel = f.ImageRead(0);
		const auto where = exact ? Value(image_at) : f.Emit(0, ValueOpcode::IAdd32, {f.WorkgroupX(0), Value(image_at)});
		f.Emit(0, ValueOpcode::WriteSharedU32, {where, texel, Value(true)}, f.Memory(ResourceKind::Lds));
		f.Emit(0, ValueOpcode::SharedMemoryBarrier, {});
		const auto read = f.Emit(0, ValueOpcode::LoadSharedU32, {Value(84u), Value(true)}, f.Memory(ResourceKind::Lds));
		f.Store(0, f.TableVsharp(0, read));
	};
	{
		Fixture f;
		build(f, true, 0);
		const auto r = f.Analyze();
		Check(r.eligible && r.lds_writers == 1u, "LDS exact offsets: eligible, 1 writer (" + Why(r) + ")");
	}
	{
		Fixture f;
		build(f, false, 0);
		const auto r = f.Analyze();
		Check(!r.eligible && r.why == BdaSliceWhy::Image, "LDS writer at an unknown offset: image (" + Why(r) + ")");
	}
	{
		Fixture f;
		build(f, true, 84);
		const auto r = f.Analyze();
		Check(!r.eligible && r.why == BdaSliceWhy::Image, "LDS image writer at the same offset: image (" + Why(r) + ")");
	}
	{
		Fixture f;
		build(f, true, 84);
		const auto r = f.Analyze({.lds_writers = false});
		Check(r.eligible, "mutant without LDS writers: wrongly eligible (caught)");
	}
	{
		// An LDS atomic over the read word.
		Fixture f;
		const auto slot = f.Job(0, f.WorkgroupX(0));
		f.Emit(0, ValueOpcode::WriteSharedU32, {Value(84u), slot, Value(true)}, f.Memory(ResourceKind::Lds));
		f.Emit(0, ValueOpcode::SharedAtomicIAdd32, {Value(84u), Value(1u), Value(true)}, f.Memory(ResourceKind::Lds));
		const auto read = f.Emit(0, ValueOpcode::LoadSharedU32, {Value(84u), Value(true)}, f.Memory(ResourceKind::Lds));
		f.Store(0, f.TableVsharp(0, read));
		const auto r = f.Analyze();
		Check(!r.eligible && r.why == BdaSliceWhy::LdsAtomic, "LDS atomic on the slot word: lds-atomic (" + Why(r) + ")");
	}
	{
		// An LDS word at 84 + memory offset 4 (address 80, offset 4): overlaps.
		Fixture f;
		const auto slot = f.Job(0, f.WorkgroupX(0));
		f.Emit(0, ValueOpcode::WriteSharedU32, {Value(84u), slot, Value(true)}, f.Memory(ResourceKind::Lds));
		f.Emit(0, ValueOpcode::WriteSharedU32, {Value(80u), f.ImageRead(0), Value(true)}, f.Memory(ResourceKind::Lds, 0, 4));
		const auto read = f.Emit(0, ValueOpcode::LoadSharedU32, {Value(84u), Value(true)}, f.Memory(ResourceKind::Lds));
		f.Store(0, f.TableVsharp(0, read));
		const auto r = f.Analyze();
		Check(!r.eligible && r.why == BdaSliceWhy::Image, "LDS writer via memory offset onto the word: image (" + Why(r) + ")");
	}
}

void TestTwoTablesAndStoreFacts() {
	Fixture f;
	const auto slot = f.Job(0, f.WorkgroupX(0));
	const auto a    = f.TableVsharp(0, slot, 4);
	const auto b    = f.TableVsharp(0, slot, 8);
	f.Store(0, a);
	f.Store(0, a, Value(0u), Value(16u));
	f.Store(0, b, f.WorkgroupX(0));
	f.Store(0, b, Value(0u), f.UserData(0, 12));
	const auto r = f.Analyze();
	Check(r.eligible && r.groups.size() == 2u, "two tables: eligible, two handles (" + Why(r) + ")");
	if (r.groups.size() == 2u) {
		Check(r.groups[0].sites == 2u && r.groups[0].index_zero && r.groups[0].soffset_known &&
		          r.groups[0].soffset_max == 16u,
		      "two tables: handle 0 index 0, soffset <= 16");
		Check(r.groups[1].sites == 2u && !r.groups[1].index_zero && !r.groups[1].soffset_known,
		      "two tables: handle 1 dynamic index and soffset");
	}
	Check(r.user_data_mask == ((1ull << 4) | (1ull << 5) | (1ull << 8) | (1ull << 9)),
	      "two tables: both bases in the user data mask (store operands are not the slice)");
}

void TestSrtSlots() {
	Fixture f;
	const auto srt  = f.Emit(0, ValueOpcode::GetSrtResource, {});
	const auto base = f.Emit(0, ValueOpcode::ReadConst, {srt, Value(15u)});
	const auto slot = f.Job(0, f.Emit(0, ValueOpcode::IAdd32, {base, f.WorkgroupX(0)}));
	f.Store(0, f.TableVsharp(0, slot));
	auto r = f.Analyze();
	Check(r.eligible && r.srt_slots == std::vector<uint32_t> {15} && !r.srt_dynamic, "SRT slot 15 recorded");

	Fixture g;
	const auto srt2 = g.Emit(0, ValueOpcode::GetSrtResource, {});
	const auto dyn  = g.Emit(0, ValueOpcode::ReadConst, {srt2, g.WorkgroupX(0)});
	g.Store(0, g.TableVsharp(0, dyn));
	r = g.Analyze();
	Check(r.eligible && r.srt_dynamic, "dynamic SRT slot: eligible, compare the whole SRT");
}

// slot = ReadFirstLane(Select(e, LDS[84], old), e) with `old` from an image (the inactive lanes'
// register value): with every store under e an empty e stores nothing, so `old` stays out.
void TestGuardedRead() {
	struct Shape {
		bool store_under_e   = true;
		bool read_to_branch  = false;
	};
	auto build = [](Fixture& f, Shape shape) {
		const auto job  = f.Job(0, f.WorkgroupX(0));
		const auto e    = f.Emit(0, ValueOpcode::INotEqual32, {job, Value(0u)});
		f.Emit(0, ValueOpcode::WriteSharedU32, {Value(84u), f.Job(0, Value(9u)), Value(true)}, f.Memory(ResourceKind::Lds));
		const auto lds  = f.Emit(0, ValueOpcode::LoadSharedU32, {Value(84u), e}, f.Memory(ResourceKind::Lds));
		const auto old  = f.ImageRead(0);
		const auto x    = f.Emit(0, ValueOpcode::SelectU32, {e, lds, old});
		const auto slot = f.Emit(0, ValueOpcode::ReadFirstLane, {x, e});
		if (shape.read_to_branch) {
			f.Condition(0, f.Emit(0, ValueOpcode::INotEqual32, {slot, Value(0u)}));
			f.Branch(0, 1);
			f.Branch(0, 2);
			f.Branch(1, 2);
		}
		const auto vsharp = f.TableVsharp(0, slot);
		const auto exec   = shape.store_under_e ? f.Emit(0, ValueOpcode::LogicalAnd, {f.Emit(0, ValueOpcode::INotEqual32, {job, Value(7u)}), e})
		                                        : f.Emit(0, ValueOpcode::INotEqual32, {job, Value(7u)});
		f.Store(0, vsharp, Value(0u), Value(0u), exec);
	};
	{
		Fixture f;
		build(f, {});
		const auto r = f.Analyze();
		Check(r.eligible && r.guarded_reads == 1u && !r.guarded_fallback,
		      "guarded read, stores under e: eligible, 1 guarded read (" + Why(r) + ")");
	}
	{
		Fixture f;
		build(f, {.store_under_e = false});
		const auto r = f.Analyze();
		Check(!r.eligible && r.why == BdaSliceWhy::Image && r.guarded_fallback,
		      "guarded read, a store not under e: fallback, image (" + Why(r) + ")");
	}
	{
		Fixture f;
		build(f, {.store_under_e = false});
		const auto r = f.Analyze({.guarded_skip_store_check = true});
		Check(r.eligible, "mutant without the store EXEC check: wrongly eligible (caught)");
	}
	{
		Fixture f(3);
		build(f, {.read_to_branch = true});
		const auto r = f.Analyze();
		Check(!r.eligible && r.why == BdaSliceWhy::Image && r.guarded_reads == 0u,
		      "guarded read that also feeds a branch: rule not applied, image (" + Why(r) + ")");
	}
}

// EXEC restored after an image-bounded loop: the exec phi's incomings are one value.
void TestInvariantPhi() {
	auto build = [](Fixture& f) {
		const auto job = f.Job(0, f.WorkgroupX(0));
		const auto e0  = f.Emit(0, ValueOpcode::INotEqual32, {job, Value(0u)});
		const auto lim = f.ImageRead(0);
		f.Branch(0, 1);
		auto& i_phi = f.blocks[1]->AppendNewInst(ValueOpcode::Phi, {});
		auto& e_phi = f.blocks[1]->AppendNewInst(ValueOpcode::Phi, {});
		f.Condition(1, f.Emit(1, ValueOpcode::ULessThan32, {Value(&i_phi), lim}));
		f.Branch(1, 2);
		f.Branch(1, 3);
		const auto next = f.Emit(2, ValueOpcode::IAdd32, {Value(&i_phi), Value(1u)});
		f.Branch(2, 1);
		i_phi.AddPhiOperand(f.blocks[0], Value(0u));
		i_phi.AddPhiOperand(f.blocks[2], next);
		e_phi.AddPhiOperand(f.blocks[0], e0);
		e_phi.AddPhiOperand(f.blocks[2], Value(&e_phi));
		const auto e = Value(&e_phi);
		f.Emit(3, ValueOpcode::WriteSharedU32, {Value(84u), f.Job(3, Value(9u)), Value(true)}, f.Memory(ResourceKind::Lds));
		const auto lds  = f.Emit(3, ValueOpcode::LoadSharedU32, {Value(84u), e}, f.Memory(ResourceKind::Lds));
		const auto x    = f.Emit(3, ValueOpcode::SelectU32, {e, lds, Value(&i_phi)});
		const auto slot = f.Emit(3, ValueOpcode::ReadFirstLane, {x, e});
		f.Store(3, f.TableVsharp(3, slot), Value(0u), Value(0u), e);
	};
	{
		Fixture f(4);
		build(f);
		const auto r = f.Analyze();
		Check(r.eligible && r.guarded_reads == 1u, "EXEC phi over an image loop is e0: eligible (" + Why(r) + ")");
	}
	{
		Fixture f(4);
		build(f);
		const auto r = f.Analyze({.invariant_phis = false});
		Check(!r.eligible && r.why == BdaSliceWhy::Image, "without invariant phis: image (precision only) (" + Why(r) + ")");
	}
}

void TestSources() {
	{
		Fixture f;
		const auto slot  = f.Job(0, f.WorkgroupX(0));
		const auto table = f.Emit(0, ValueOpcode::GetAddressResource, {f.UserData(0, 4), f.UserData(0, 5)});
		std::array<Value, 4> w;
		for (uint32_t k = 0; k < 4; k++) {
			w[k] = f.Emit(0, ValueOpcode::LoadAddressU32, {table, slot, Value(0u), Value(true)},
			              f.Memory(ResourceKind::ScalarAddress, 0, k * 4u));
		}
		for (int i = 0; i < 3; i++) {
			f.Store(0, f.Emit(0, ValueOpcode::GetBufferResource, {w[0], w[1], w[2], w[3]}));
		}
		const auto r = f.Analyze();
		Check(r.eligible && r.groups.size() == 3u && r.sources.size() == 1u &&
		          r.sources[0].groups.size() == 3u && r.sources[0].log_after == w[3].TryInstruction(),
		      "three handles of one V#: one source, logged after its last word (" + Why(r) + ")");
	}
	{
		Fixture f(2);
		const auto table = f.Emit(0, ValueOpcode::GetAddressResource, {f.UserData(0, 4), f.UserData(0, 5)});
		const auto w0 = f.Emit(0, ValueOpcode::LoadAddressU32, {table, Value(0u), Value(0u), Value(true)},
		                       f.Memory(ResourceKind::ScalarAddress, 0, 0));
		f.Branch(0, 1);
		std::array<Value, 3> w;
		for (uint32_t k = 0; k < 3; k++) {
			w[k] = f.Emit(1, ValueOpcode::LoadAddressU32, {table, Value(0u), Value(0u), Value(true)},
			              f.Memory(ResourceKind::ScalarAddress, 0, 4 + k * 4u));
		}
		f.Store(1, f.Emit(1, ValueOpcode::GetBufferResource, {w0, w[0], w[1], w[2]}));
		const auto r = f.Analyze();
		Check(!r.eligible && r.why == BdaSliceWhy::Handle, "V# words in two blocks: handle (" + Why(r) + ")");
	}
	{
		Fixture f; // a host-known V# (user data words): no log point
		f.Store(0, f.Emit(0, ValueOpcode::GetBufferResource,
		                  {f.UserData(0, 8), f.UserData(0, 9), f.UserData(0, 10), f.UserData(0, 11)}));
		const auto r = f.Analyze();
		Check(r.eligible && r.sources.size() == 1u && r.sources[0].log_after != nullptr && r.witness_loads.empty(),
		      "V# from user data: eligible, logged after its last word, no witnessed load (" + Why(r) + ")");
	}
}

// The words ShaderInfo keeps and the emitter plan of an eligible program.
void TestEncodingAndPlan() {
	Fixture f;
	const auto srt  = f.Emit(0, ValueOpcode::GetSrtResource, {});
	f.program.srt_reads.push_back({.value = Value(), .flat_offset = 41});
	const auto base = f.Emit(0, ValueOpcode::ReadConst, {srt, Value(0u)});
	const auto slot = f.Job(0, f.Emit(0, ValueOpcode::IAdd32, {base, f.WorkgroupX(0)}));
	f.Store(0, f.TableVsharp(0, slot));
	const auto r = f.Analyze();
	Libs::Graphics::ShaderRecompiler::IR::BdaFence::Info info;
	const auto words = EncodeBdaFence(f.program, r);
	Check(Libs::Graphics::ShaderRecompiler::IR::BdaFence::Decode(words, info) && info.eligible &&
	          info.srt_flat == std::vector<uint32_t> {41} && info.site_bindings.size() == 5u &&
	          info.site_bindings[0] == 0u && info.site_bindings[1] == UINT32_MAX && info.sources.size() == 1u &&
	          info.user_data_mask == ((1ull << 4) | (1ull << 5)) && info.builtins,
	      "encoding: SRT slot -> flat offset 41, sites (bound binding 0, 4 address), 1 source");
	const auto plan = MakeBdaFenceEmitPlan(r);
	Check(plan.sites.size() == 5u && plan.sources_after.size() == 1u && plan.source_handles.size() == 1u,
	      "plan: 5 witnessed loads, 1 V# log point");
	Fixture g;
	g.Store(0, g.TableVsharp(0, g.ImageRead(0)));
	const auto rg = g.Analyze();
	Check(Libs::Graphics::ShaderRecompiler::IR::BdaFence::Decode(EncodeBdaFence(g.program, rg), info) && !info.eligible &&
	          info.why == static_cast<uint32_t>(BdaSliceWhy::Image) && MakeBdaFenceEmitPlan(rg).sites.empty(),
	      "encoding of an ineligible program: the reason, no plan");
}

} // namespace

int main() {
	TestTableEligible();
	TestNotBdaWriterAndHandle();
	TestIneligibleSources();
	TestControlDependence();
	TestLoop();
	TestPhiPredecessors();
	TestLds();
	TestTwoTablesAndStoreFacts();
	TestSrtSlots();
	TestGuardedRead();
	TestInvariantPhi();
	TestSources();
	TestEncodingAndPlan();
	std::printf("bda_write_slice_tests: %d checks, %d failures\n", g_checks, g_failures);
	return g_failures == 0 ? 0 : 1;
}
