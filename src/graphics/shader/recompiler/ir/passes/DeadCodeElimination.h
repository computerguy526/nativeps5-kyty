#pragma once

#include "graphics/shader/recompiler/ir/Block.h"

#include <unordered_set>

namespace Libs::Graphics::ShaderRecompiler::IR {

void RemoveIdentities(const BlockList& blocks);
void EliminateDeadCode(const BlockList& blocks);
// The same, but the instructions in `keep` (and so everything they use) stay: values that tables
// outside the blocks name, such as the resource plan's (PlanTableInstructions, ShaderIR.h).
void EliminateDeadCode(const BlockList& blocks, const std::unordered_set<const Inst*>& keep);
// nps5 foliage fast wind: mark-and-sweep from the instructions with side effects (exports, stores,
// the Reference that keeps a branch condition), so a loop-carried chain nothing outside the loop
// reads goes too (EliminateDeadCode keeps it: its phis and arithmetic use each other). Run only for
// programs with ShaderVertexInputInfo::wind_ops set (ShaderRecompiler.cpp). Returns the number of
// instructions removed.
size_t EliminateDeadCycles(const BlockList& blocks);
// The same with `keep` as extra roots (values the resource plan tables name).
size_t EliminateDeadCycles(const BlockList& blocks, const std::unordered_set<const Inst*>& keep);

} // namespace Libs::Graphics::ShaderRecompiler::IR
