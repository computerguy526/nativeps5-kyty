// nps5 foliage fast wind: IR::EliminateDeadCycles (ir/passes/DeadCodeElimination.h) on hand-built
// IR, no GPU, synthetic values only. A loop-carried chain nothing with a side effect reads is
// removed (EliminateDeadCode keeps it); a chain an export reads stays.
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/DeadCodeElimination.h"

#include <cstdio>
#include <memory>
#include <unordered_set>

namespace {

using namespace Libs::Graphics::ShaderRecompiler;
using namespace Libs::Graphics::ShaderRecompiler::IR;

int g_failures = 0;
int g_checks   = 0;

void Check(bool condition, const char* message) {
	g_checks++;
	if (!condition) {
		std::fprintf(stderr, "FAIL: %s\n", message);
		g_failures++;
	}
}

struct Fixture {
	Program program;
	Fixture() {
		program.block_storage.push_back(std::make_unique<Block>());
		program.blocks.push_back(program.block_storage.back().get());
		program.block_info.push_back({.id = 0});
	}
	Block* B() { return program.blocks[0]; }
	Value  Emit(ValueOpcode opcode, std::initializer_list<Value> args) {
		 return Value(&B()->AppendNewInst(opcode, args, 0));
	}
	// phi = [entry, step(phi)]: a loop-carried accumulator in one block (enough for the pass).
	Value Cycle(Value seed) {
		auto& phi  = B()->AppendNewInst(ValueOpcode::Phi);
		auto  step = Emit(ValueOpcode::IAdd32, {Value(&phi), seed});
		phi.AddPhiOperand(B(), seed);
		phi.AddPhiOperand(B(), step);
		return step;
	}
	void Export(Value v) {
		const auto x = Emit(ValueOpcode::CompositeConstructU32x4, {v, v, v, v});
		Emit(ValueOpcode::SetAttribute, {x, Value(true)});
	}
	size_t Count() const { return program.blocks[0]->Instructions().size(); }
};

void DeadCycleGoes() {
	Fixture f;
	const auto seed = f.Emit(ValueOpcode::IAdd32, {Value(uint32_t {1}), Value(uint32_t {2})});
	f.Cycle(seed);  // previous-pose stand-in: nothing reads it
	f.Export(seed); // current pose: exported
	const auto before = f.Count();
	EliminateDeadCode(f.program.blocks);
	Check(f.Count() == before, "EliminateDeadCode keeps a dead loop-carried chain");
	Check(EliminateDeadCycles(f.program.blocks) == 2, "the phi and its step are removed");
	Check(f.Count() == before - 2, "seed, composite and export stay");
	Check(EliminateDeadCycles(f.program.blocks) == 0, "nothing left to remove");
}

void LiveCycleStays() {
	Fixture f;
	const auto seed = f.Emit(ValueOpcode::IAdd32, {Value(uint32_t {3}), Value(uint32_t {4})});
	const auto step = f.Cycle(seed);
	f.Export(step); // an export reads the chain
	const auto before = f.Count();
	Check(EliminateDeadCycles(f.program.blocks) == 0, "a chain an export reads stays");
	Check(f.Count() == before, "no instruction removed");
}

void BranchConditionStays() {
	Fixture f;
	const auto seed = f.Emit(ValueOpcode::IAdd32, {Value(uint32_t {5}), Value(uint32_t {6})});
	const auto cond = f.Emit(ValueOpcode::IEqual32, {seed, Value(uint32_t {11})});
	f.Emit(ValueOpcode::Reference, {cond}); // how the translator keeps a branch condition
	const auto before = f.Count();
	Check(EliminateDeadCycles(f.program.blocks) == 0, "a referenced condition and its inputs stay");
	Check(f.Count() == before, "no instruction removed (condition)");
}

void KeepRootStays() {
	Fixture f;
	const auto seed = f.Emit(ValueOpcode::IAdd32, {Value(uint32_t {7}), Value(uint32_t {8})});
	const auto step = f.Cycle(seed);
	const std::unordered_set<const Inst*> keep {step.TryInstruction()}; // a plan-table value
	Check(EliminateDeadCycles(f.program.blocks, keep) == 0, "a kept value and its cycle stay");
	Check(EliminateDeadCycles(f.program.blocks) == 3, "without keep: seed, phi and step go");
}

} // namespace

int main() {
	DeadCycleGoes();
	LiveCycleStays();
	BranchConditionStays();
	KeepRootStays();
	std::printf("dead_cycle_tests: %d checks, %d failed\n", g_checks, g_failures);
	return g_failures == 0 ? 0 : 1;
}
