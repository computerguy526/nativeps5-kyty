// KYTY_WRITE_RANGE_GATHER, the recompiler side: AnalyzeBufferWriteRanges' second phase
// (AddGatherDescriptions, WriteRangeAnalysis.h) on synthetic IR programs, end to end with the
// host evaluation (renderer/pipeline/writeRangeGather.h). No GPU, no game data.
#include "graphics/host_gpu/renderer/pipeline/writeRangeGather.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/WriteRangeAnalysis.h"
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
namespace Gather = Libs::Graphics::WriteRangeGather;
using Libs::Graphics::ShaderComputeInputInfo;
using Libs::Graphics::ShaderStageInputInfo;
using Libs::Graphics::ShaderType;
using SpanList = std::vector<std::pair<uint64_t, uint64_t>>;

int g_checks   = 0;
int g_failures = 0;

void Check(bool condition, const std::string& what) {
	g_checks++;
	if (!condition) {
		g_failures++;
		std::printf("FAIL: %s\n", what.c_str());
	}
}

constexpr uint32_t kSrcStride = 48;
constexpr uint32_t kDstStride = 32;
constexpr uint64_t kDstSize   = 0x20000;

struct Fixture {
	Program                program;
	Block*                 block = nullptr;
	ShaderComputeInputInfo compute;

	explicit Fixture(bool dst_also_read = false) {
		program.stage           = ShaderType::Compute;
		program.user_data_count = 16;
		auto storage            = std::make_unique<Block>();
		block                   = storage.get();
		program.block_storage.push_back(std::move(storage));
		program.blocks.push_back(block);
		program.block_info.push_back({.id = 0});
		compute.threads_num[0] = 64;
		compute.threads_num[1] = 1;
		compute.threads_num[2] = 1;
		Libs::Graphics::ShaderRecompiler::IR::BufferResource src;
		src.read          = true;
		src.packed_stride = kSrcStride;
		Libs::Graphics::ShaderRecompiler::IR::BufferResource dst;
		dst.written       = true;
		dst.read          = dst_also_read;
		dst.packed_stride = kDstStride;
		program.info.buffers = {src, dst};
	}

	Value Emit(ValueOpcode opcode, std::initializer_list<Value> args, MemoryFlags flags = {}) {
		uint64_t bits = 0;
		std::memcpy(&bits, &flags, sizeof(flags));
		return Value(&block->AppendNewInst(opcode, args, bits));
	}
	MemoryFlags Memory(uint32_t resource, uint32_t offset, uint32_t dwords) {
		MemoryInfo memory;
		memory.kind        = ResourceKind::Buffer;
		memory.resource    = resource;
		memory.offset      = offset;
		memory.data_bits   = 32;
		memory.data_dwords = dwords;
		memory.idxen       = true;
		program.memory_info.push_back(memory);
		return {static_cast<uint32_t>(program.memory_info.size() - 1u), 0};
	}
	Value Builtin(StageInputKind kind, uint32_t component) {
		return Emit(ValueOpcode::GetBuiltin, {Value(static_cast<uint32_t>(kind)), Value(component)});
	}
	// lane = workgroup.x * 64 + local.x; count = flat dword 12; exec = !(count <= lane).
	Value Lane() {
		return Emit(ValueOpcode::IAdd32,
		            {Emit(ValueOpcode::ShiftLeftLogical32, {Builtin(StageInputKind::WorkgroupId, 0), Value(6u)}),
		             Builtin(StageInputKind::LocalInvocationId, 0)});
	}
	Value Exec(Value lane) {
		const auto count = Emit(ValueOpcode::ReadConst, {Value(0u), Value(12u)});
		return Emit(ValueOpcode::LogicalNot, {Emit(ValueOpcode::ULessThanEqual32, {count, lane})});
	}
	Value LoadU32(uint32_t resource, Value index, uint32_t offset, Value exec) {
		return Emit(ValueOpcode::LoadBufferU32, {Value(0u), index, Value(0u), Value(0u), exec},
		            Memory(resource, offset, 1));
	}
	void StoreX4(Value index, uint32_t offset, Value data, Value exec) {
		Emit(ValueOpcode::StoreBufferU32x4, {Value(0u), index, Value(0u), Value(0u), data, exec},
		     Memory(1, offset, 4));
	}
	Value Payload(Value lane, uint32_t offset, Value exec) {
		const auto load = Emit(ValueOpcode::LoadBufferU32x4, {Value(0u), lane, Value(0u), Value(0u), exec},
		                       Memory(0, offset, 4));
		std::array<Value, 4> parts;
		for (uint32_t k = 0; k < 4; k++) {
			parts[k] = Emit(ValueOpcode::CompositeExtractU32x4, {load, Value(k)});
		}
		return Emit(ValueOpcode::CompositeConstructU32x4, {parts[0], parts[1], parts[2], parts[3]});
	}
	void Analyze() {
		ShaderStageInputInfo input;
		input.compute = &compute;
		AnalyzeBufferWriteRanges(program, input);
	}
};

// The sparse-update scatter: dst[src[lane].index] = src[lane].payload for lane < count.
void BuildScatter(Fixture& f, bool index_from_x4 = false) {
	const auto lane  = f.Lane();
	const auto exec  = f.Exec(lane);
	Value      index;
	if (index_from_x4) {
		// The index as component 2 of a 4-dword load at +24 (dword +32).
		const auto load = f.Emit(ValueOpcode::LoadBufferU32x4, {Value(0u), lane, Value(0u), Value(0u), exec},
		                         f.Memory(0, 24, 4));
		index           = f.Emit(ValueOpcode::CompositeExtractU32x4, {load, Value(2u)});
	} else {
		index = f.LoadU32(0, lane, 32, exec);
	}
	f.StoreX4(index, 0, f.Payload(lane, 0, exec), exec);
	f.StoreX4(index, 16, f.Payload(lane, 16, exec), exec);
}

struct Source {
	std::vector<uint8_t> bytes = std::vector<uint8_t>(512 * kSrcStride, 0);
	void SetIndex(uint32_t record, uint32_t index) {
		std::memcpy(bytes.data() + record * kSrcStride + 32u, &index, 4);
	}
};

bool GatherSpans(const Program& program, Source& source, uint32_t count, uint32_t groups, SpanList& spans,
                 Gather::Failure& why) {
	std::vector<uint32_t> flat(16, 0);
	flat[12] = count;
	const std::vector<Gather::LoadBinding> bindings = {{source.bytes.size(), kSrcStride, true},
	                                                   {kDstSize, kDstStride, false}};
	Gather::Inputs inputs;
	inputs.flattened_srt = flat;
	inputs.groups        = {groups, 1, 1};
	inputs.has_groups    = true;
	inputs.bindings      = bindings;
	inputs.read          = [&](uint32_t b, uint64_t o, void* d, uint64_t s) {
		if (b != 0 || o + s > source.bytes.size()) return false;
		std::memcpy(d, source.bytes.data() + o, s);
		return true;
	};
	Gather::Evaluator evaluator;
	return evaluator.Spans(program.write_ranges, 1, kDstSize, kDstStride, inputs, spans, why);
}

bool IntervalSpans(const WriteRangeProgram& tape, uint32_t count, std::vector<WriteRangeSpan>& spans) {
	std::vector<uint32_t> flat(16, 0);
	flat[12] = count;
	WriteRangeEvaluator evaluator;
	evaluator.Evaluate(tape, {.user_data = {}, .flattened_srt = flat, .groups = {1, 1, 1}, .has_groups = true});
	return evaluator.Spans(tape, 1, kDstSize, spans);
}

// The tape with every gather wrapper replaced by its interval twin (phase 1's accesses).
WriteRangeProgram Stripped(WriteRangeProgram tape) {
	for (auto& entry: tape.buffers) {
		for (auto& access: entry.accesses) {
			for (auto* node: {&access.index, &access.offset, &access.soffset}) {
				if (*node < tape.nodes.size() && (tape.nodes[*node].op == WriteRangeNode::Op::Gather ||
				                                  tape.nodes[*node].op == WriteRangeNode::Op::Twin)) {
					*node = tape.nodes[*node].b;
				}
			}
		}
	}
	return tape;
}

bool AnyGatherOp(const WriteRangeProgram& tape) {
	for (const auto& node: tape.nodes) {
		if (static_cast<uint32_t>(node.op) >= static_cast<uint32_t>(WriteRangeNode::Op::LocalId)) return true;
	}
	return false;
}

void TestScatterEndToEnd() {
	for (const bool from_x4: {false, true}) {
		Fixture f;
		BuildScatter(f, from_x4);
		f.Analyze();
		const auto& tape  = f.program.write_ranges;
		const auto* entry = tape.Find(1);
		const auto  tag   = std::string(from_x4 ? " (x4 load)" : "");
		Check(entry != nullptr && entry->bounded && entry->accesses.size() == 2u, "two store accesses" + tag);
		Check(Gather::Evaluator::HasGather(tape, 1), "the scatter gets a gather description" + tag);
		Check(tape.Find(0) == nullptr, "the source is not written");
		// Interval answer unchanged: unbounded (the index is a loaded value).
		std::vector<WriteRangeSpan> interval;
		Check(!IntervalSpans(tape, 3, interval), "interval proof still unbounded" + tag);
		Check(!IntervalSpans(Stripped(tape), 3, interval), "phase-1 accesses unbounded too" + tag);
		WriteRangeEvaluator describe;
		describe.Evaluate(tape, {});
		Check(describe.Describe(tape, 1).find("gather") != std::string::npos, "Describe names gather" + tag);
		Source source;
		source.SetIndex(0, 5);
		source.SetIndex(1, 9);
		source.SetIndex(2, 200);
		for (uint32_t r = 3; r < 128; r++) source.SetIndex(r, 3000 + r);
		SpanList        spans;
		Gather::Failure why = Gather::Failure::None;
		Check(GatherSpans(f.program, source, 3, 2, spans, why), "host evaluation succeeds" + tag);
		Check(spans == SpanList({{5 * 32, 6 * 32}, {9 * 32, 10 * 32}, {200 * 32, 201 * 32}}),
		      "exactly the indexed records" + tag);
		Check(GatherSpans(f.program, source, 0, 2, spans, why) && spans.empty(), "count 0: nothing" + tag);
	}
}

// A store index the interval proof bounds although it depends on a load (load & 0xff): the gather
// wrappers keep the interval answer bit for bit.
void TestIntervalUnchanged() {
	Fixture    f;
	const auto lane  = f.Lane();
	const auto exec  = f.Exec(lane);
	const auto index = f.Emit(ValueOpcode::BitwiseAnd32, {f.LoadU32(0, lane, 32, exec), Value(0xffu)});
	f.StoreX4(index, 0, f.Payload(lane, 0, exec), exec);
	f.Analyze();
	const auto& tape = f.program.write_ranges;
	Check(Gather::Evaluator::HasGather(tape, 1), "load & 0xff gets a description");
	std::vector<WriteRangeSpan> with, without;
	const bool                  a = IntervalSpans(tape, 7, with);
	const bool                  b = IntervalSpans(Stripped(tape), 7, without);
	Check(a && b && with == without, "interval spans identical with and without the wrappers");
	Check(!with.empty() && with.back().end >= 255u * 32u + 16u, "the interval covers index 255");
	Source source;
	for (uint32_t r = 0; r < 64; r++) source.SetIndex(r, 0x100u + r); // & 0xff -> r
	SpanList        spans;
	Gather::Failure why = Gather::Failure::None;
	SpanList        expected;
	for (uint64_t r = 0; r < 7; r++) expected.emplace_back(r * 32, r * 32 + 16);
	Check(GatherSpans(f.program, source, 7, 1, spans, why) && spans == expected,
	      "the host evaluation applies the mask (records 0..6, first 16 bytes each)");
}

void TestNoDescription() {
	{
		// Addresses from invocation ids only: phase 1 is left as it was.
		Fixture    f;
		const auto lane = f.Lane();
		const auto exec = f.Exec(lane);
		f.StoreX4(lane, 0, f.Payload(lane, 0, exec), exec);
		f.Analyze();
		Check(!AnyGatherOp(f.program.write_ranges), "no load in the address: no gather nodes");
		std::vector<WriteRangeSpan> spans;
		Check(IntervalSpans(f.program.write_ranges, 3, spans), "and the interval proof works as before");
	}
	{
		// The index is loaded from the binding the program writes: not a Load leaf.
		Fixture    f(true);
		const auto lane  = f.Lane();
		const auto exec  = f.Exec(lane);
		const auto index = f.LoadU32(1, lane, 32, exec);
		f.StoreX4(index, 0, f.Payload(lane, 0, exec), exec);
		f.Analyze();
		Check(!Gather::Evaluator::HasGather(f.program.write_ranges, 1) && !AnyGatherOp(f.program.write_ranges),
		      "an index loaded from the written binding gets no description");
	}
}

// A predicate with more nodes than the tape holds: the description is rolled back completely.
void TestBudgetRollback() {
	Fixture              f;
	const auto           lane  = f.Lane();
	const auto           exec0 = f.Exec(lane);
	std::vector<Value>   level;
	for (uint32_t k = 0; k < 6000; k++) {
		level.push_back(f.Emit(ValueOpcode::ULessThan32, {lane, Value(1000u + k)}));
	}
	while (level.size() > 1) {
		std::vector<Value> next;
		for (size_t k = 0; k + 1 < level.size(); k += 2) {
			next.push_back(f.Emit(ValueOpcode::LogicalAnd, {level[k], level[k + 1]}));
		}
		if (level.size() % 2 != 0) next.push_back(level.back());
		level = std::move(next);
	}
	const auto exec  = f.Emit(ValueOpcode::LogicalAnd, {exec0, level[0]});
	const auto index = f.LoadU32(0, lane, 32, exec0);
	f.StoreX4(index, 0, f.Payload(lane, 0, exec0), exec);
	f.Analyze();
	const auto& tape = f.program.write_ranges;
	const auto* entry = tape.Find(1);
	Check(entry != nullptr && entry->bounded, "phase 1 unchanged by the oversized predicate");
	Check(!Gather::Evaluator::HasGather(tape, 1) && !AnyGatherOp(tape), "the description is rolled back");
	Check(tape.nodes.size() < 4096u, "the tape stays inside the node budget");
}

// The interval of a Gather or Twin node is its interval twin's (node b), whatever node c is.
void TestIntervalTwinRule() {
	using Op = WriteRangeNode::Op;
	WriteRangeProgram tape;
	const auto add = [&](WriteRangeNode node) {
		tape.nodes.push_back(node);
		return static_cast<uint32_t>(tape.nodes.size() - 1u);
	};
	const auto full   = add({.op = Op::Range, .lo = 0, .hi = UINT32_MAX});
	const auto three  = add({.op = Op::Range, .lo = 3, .hi = 3});
	const auto zero   = add({.op = Op::Range, .lo = 0, .hi = 0});
	const auto gather = add({.op = Op::Gather, .a = full, .b = three, .c = full});
	const auto twin   = add({.op = Op::Twin, .a = zero, .b = zero, .c = full});
	BufferWriteRange entry;
	entry.buffer        = 1;
	entry.packed_stride = kDstStride;
	entry.bounded       = true;
	entry.accesses.push_back({gather, twin, twin, 0, 16});
	tape.buffers.push_back(entry);
	std::vector<WriteRangeSpan> spans;
	Check(IntervalSpans(tape, 0, spans) && spans.size() == 1u && spans[0].begin <= 3u * 32u &&
	          spans[0].end >= 3u * 32u + 16u && spans[0].end <= 3u * 32u + 32u,
	      "Gather and Twin intervals are their twins' (index 3, offset 0)");
	// The new leaf and comparison intervals.
	WriteRangeProgram leaves;
	leaves.nodes = {{.op = Op::LocalId, .a = 0, .hi = 64},
	                {.op = Op::Range, .lo = 70, .hi = 80},
	                {.op = Op::ULt, .a = 0, .b = 1},
	                {.op = Op::ULe, .a = 1, .b = 0},
	                {.op = Op::Eq, .a = 0, .b = 1},
	                {.op = Op::Select, .a = 2, .b = 0, .c = 1},
	                {.op = Op::Load, .a = 0, .b = 0, .c = 0},
	                {.op = Op::LaneId, .hi = 64},
	                {.op = Op::Range, .lo = 0, .hi = 0}}; // node 8: offset and soffset 0
	leaves.buffers.push_back(entry);
	leaves.buffers[0].accesses = {{0, 8, 8, 0, 4}, {2, 8, 8, 0, 4}, {3, 8, 8, 0, 4}, {4, 8, 8, 0, 4},
	                              {5, 8, 8, 0, 4}, {7, 8, 8, 0, 4}};
	Check(IntervalSpans(leaves, 0, spans) && !spans.empty() && spans.back().end <= 63u * 32u + 16u &&
	          spans.back().end >= 63u * 32u + 4u,
	      "LocalId/LaneId [0, 63], ULt 1, ULe 0, Eq 0, Select by a known condition");
	leaves.buffers[0].accesses = {{6, 8, 8, 0, 4}};
	Check(!IntervalSpans(leaves, 0, spans), "a Load's interval is unknown");
}

} // namespace

int main() {
	TestScatterEndToEnd();
	TestIntervalUnchanged();
	TestNoDescription();
	TestBudgetRollback();
	TestIntervalTwinRule();
	std::printf("write_range_gather_ir_tests: %d checks, %d failures\n", g_checks, g_failures);
	return g_failures == 0 ? 0 : 1;
}
