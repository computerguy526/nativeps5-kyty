// cfg_routes_test: KYTY_CFG_BREAK_MERGE and KYTY_CFG_SKIP_ROUTE (recompiler/frontend/cfg/ShaderCFG.cpp) on synthetic GCN
// fixtures, linked from the objects of a finished kyty_gpu_psm build (tests/shaderCfgTests.cpp carries the same two fixtures,
// but that binary needs the x86 loader and does not build on arm64). Build and run: tests/psm/corpus/corpus.sh cfgtest.
// Each fixture: switch off = dispatcher fallback (negative control), on = structured, natural loop kept, no instruction copied
// or dropped, route blocks empty, the module's SPIR-V validates.
#include "graphics/shader/recompiler/CodegenOptions.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/frontend/cfg/ShaderCFG.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/ir/passes/ResourceTracking.h"
#include "graphics/shader/shader.h"
#include "spirv-tools/libspirv.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics {
namespace {

int g_checks = 0;
void Check(bool value, const char *text) {
  g_checks++;
  if (!value) {
    std::printf("FAIL %s\n", text);
    std::exit(1);
  }
}

ShaderRecompiler::CompileOptions MakeCompileOptions(ShaderType stage) {
  static const ShaderComputeInputInfo compute{};
  static const auto user_data = [] {
    std::array<uint32_t, 64> data{};
    data[3] = 3u << 28u;
    return data;
  }();
  ShaderRecompiler::CompileOptions options;
  options.stage = stage;
  options.user_data = user_data;
  options.input_info.compute = &compute;
  return options;
}

bool ReadHostTestMemory(void *, uint64_t address, std::span<uint32_t> values) {
  if (address == 0 || values.empty()) return false;
  std::memcpy(values.data(), reinterpret_cast<const void *>(address), values.size_bytes());
  return true;
}

struct TestCompileResult {
  std::vector<uint32_t> spirv;
  ShaderRecompiler::IR::Program program;
};

TestCompileResult RecompileForTest(std::span<const uint32_t> code, const ShaderRecompiler::CompileOptions &options) {
  auto translated = ShaderRecompiler::TranslateProgram(code, options);
  auto plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
  ShaderRecompiler::IR::ResourceSnapshot resources;
  ShaderRecompiler::IR::ResourceSpecialization specialization;
  const ShaderRecompiler::IR::SrtRuntime runtime{
      .user_data = options.user_data,
      .shader_base = reinterpret_cast<uint64_t>(code.data()),
      .read_memory = nullptr,
      .userdata = nullptr,
      .read_specialization_memory = ReadHostTestMemory,
  };
  Check(ShaderRecompiler::IR::MaterializeResources(plan, runtime, resources, specialization),
        "test shader resources did not materialize");
  auto compiled = ShaderRecompiler::CompileProgram(std::move(translated), options, specialization, 0);
  return {std::move(compiled.spirv), std::move(compiled.program)};
}

std::vector<uint32_t> CfgInstructionCoverage(const ShaderRecompiler::CFG::Graph &graph, size_t instruction_count) {
  std::vector<uint32_t> coverage(instruction_count);
  for (const auto &block : graph.blocks) {
    Check(block.inst_begin <= block.inst_end && block.inst_end <= instruction_count,
          "CFG block has an invalid instruction range");
    for (size_t index = block.inst_begin; index < block.inst_end; index++) coverage[index]++;
  }
  return coverage;
}

void CheckSpirvBinaryValidates(const std::vector<uint32_t> &binary) {
  spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
  std::string messages;
  tools.SetMessageConsumer([&messages](spv_message_level_t, const char *, const spv_position_t &, const char *message) {
    messages += message;
    messages += "\n";
  });
  if (!tools.Validate(binary)) std::printf("%s", messages.c_str());
  Check(tools.Validate(binary), "SPIR-V binary validation failed");
}

constexpr uint32_t EncodeSMovB32(uint32_t dst, uint32_t src) {
  return 0x80000000u | (0x7du << 23u) | ((dst & 0x7fu) << 16u) | (0x03u << 8u) | (src & 0xffu);
}
constexpr uint32_t EncodeSopc(uint32_t opcode, uint32_t src0, uint32_t src1) {
  return 0x80000000u | (0x7eu << 23u) | ((opcode & 0x7fu) << 16u) | ((src1 & 0xffu) << 8u) | (src0 & 0xffu);
}
constexpr uint32_t EncodeSopp(uint32_t opcode, uint32_t simm = 0) {
  return 0x80000000u | (0x7fu << 23u) | ((opcode & 0x7fu) << 16u) | (simm & 0xffffu);
}

// Structures `decoded` with the codegen options of `set` applied (and restored after). True: structured.
template <typename Set>
bool StructureWith(const ShaderRecompiler::Decoder::Program &decoded, Set set,
                   ShaderRecompiler::CFG::Graph &graph) {
  const auto saved = ShaderRecompiler::GetCodegenOptions();
  auto options = saved;
  set(options);
  ShaderRecompiler::SetCodegenOptions(options);
  graph = ShaderRecompiler::CFG::BuildGraph(decoded);
  const bool structured = ShaderRecompiler::CFG::Structurize(graph);
  ShaderRecompiler::SetCodegenOptions(saved);
  return structured;
}

// KYTY_CFG_BREAK_MERGE: the shape of UE5's VSM projection kernels (Cronos 331fe378 / 754cd746): in a loop, a
// selection B whose arms each run into a nested selection that breaks to the loop's merge or goes on to the
// continue block. Post-dominance makes the loop merge B's merge too ("duplicate structured merge block"):
// without the switch the program ran as a dispatcher loop. With it, B merges in front of the continue block.
void TestNewShaderRecompilerCfgBreakMerge() {
  const uint32_t shader[] = {
      EncodeSopc(0x06, 0, 0),    // 0: loop header
      EncodeSopp(0x05, 14),      // 1: -> END (word 16): loop exit
      EncodeSopc(0x06, 1, 1),    // 2: A
      EncodeSopp(0x05, 10),      // 3: A -> CONT (word 14) or B
      EncodeSopc(0x06, 2, 2),    // 4: B
      EncodeSopp(0x05, 4),       // 5: B -> E (word 10) or C
      EncodeSopc(0x06, 3, 3),    // 6: C
      EncodeSopp(0x05, 8),       // 7: C -> END (break) or D
      EncodeSMovB32(4, 129),     // 8: D
      EncodeSopp(0x02, 4),       // 9: D -> CONT
      EncodeSopc(0x06, 5, 5),    // 10: E
      EncodeSopp(0x05, 2),       // 11: E -> CONT or F
      EncodeSopc(0x06, 6, 6),    // 12: F
      EncodeSopp(0x05, 2),       // 13: F -> END (break) or CONT
      EncodeSMovB32(7, 129),     // 14: CONT
      EncodeSopp(0x02, 0xfff0u), // 15: back edge -> loop header
      EncodeSMovB32(9, 129),     // 16: END
      0xbf810000u,
  };
  ShaderRecompiler::Decoder::Program decoded;
  ShaderRecompiler::Decoder::DecodeProgram(std::span{shader}, decoded);
  ShaderRecompiler::CFG::Graph graph;
  const bool plain = StructureWith(decoded, [](auto &) {}, graph);
  std::printf("break-merge fixture without the switch: %s (%s)\n", plain ? "structured" : "fails",
              graph.unsupported_reason.c_str());
  Check(!plain, "break-merge fixture structures without the switch (no negative control)");

  const auto original = ShaderRecompiler::CFG::BuildGraph(decoded);
  const auto original_coverage = CfgInstructionCoverage(original, decoded.instructions.size());
  const bool structured = StructureWith(decoded, [](auto &o) { o.cfg_break_merge = true; }, graph);
  Check(structured, graph.unsupported_reason.c_str());
  Check(graph.natural_loops.size() == 1u && graph.back_edges.size() == 1u, "break merge changed the loop");
  Check(CfgInstructionCoverage(graph, decoded.instructions.size()) == original_coverage,
        "break merge copied or dropped an instruction");
  uint32_t routes = 0;
  for (const auto &block : graph.blocks) {
    routes += block.terminator.goto_value >= 0 ? 1u : 0u;
  }
  Check(routes == 0u, "break merge added goto routes");

  const auto saved = ShaderRecompiler::GetCodegenOptions();
  auto options = saved;
  options.cfg_break_merge = true;
  ShaderRecompiler::SetCodegenOptions(options);
  auto result = RecompileForTest(shader, MakeCompileOptions(ShaderType::Compute));
  ShaderRecompiler::SetCodegenOptions(saved);
  Check(!result.program.dispatcher_fallback, "break merge still fell back to the dispatcher");
  CheckSpirvBinaryValidates(result.spirv);
  auto off = RecompileForTest(shader, MakeCompileOptions(ShaderType::Compute));
  Check(off.program.dispatcher_fallback, "switch off: the fixture should keep the dispatcher");
  std::printf("break-merge fixture: blocks %zu -> %zu, structured\n", original.blocks.size(), graph.blocks.size());
}

// KYTY_CFG_SKIP_ROUTE: the shape of UE5's volumetric fog kernel (Cronos c776d65d): an outer branch either runs
// work and then a selection whose S_CBRANCH_EXECZ skips to the tail M, or jumps straight to block J, which the
// skipped region also falls into; J's way to M holds a loop, so region cloning refuses it. Routed: every edge into
// J sets the goto variable to 0, the skip sets it to 1, one select block in front of J picks J or M.
void TestNewShaderRecompilerCfgSkipRoute() {
  const uint32_t shader[] = {
      EncodeSopc(0x06, 0, 0),    // 0: outer condition
      EncodeSopp(0x05, 9),       // 1: -> J (word 11) or A
      EncodeSopc(0x06, 9, 9),    // 2: A: an if of its own in front of H (else the shared-arm route applies)
      EncodeSopp(0x05, 2),       // 3: -> A2 (word 6) or A1
      EncodeSMovB32(2, 129),     // 4: A1
      EncodeSopp(0x02, 1),       // 5: A1 -> H (word 7)
      EncodeSMovB32(10, 129),    // 6: A2, falls into H
      EncodeSopc(0x06, 1, 1),    // 7: H
      EncodeSopp(0x08, 10),      // 8: H: execz -> M (word 19) or B
      EncodeSMovB32(3, 129),     // 9: B
      EncodeSMovB32(4, 129),     // 10: B, falls into J
      EncodeSopc(0x06, 2, 2),    // 11: J
      EncodeSopp(0x08, 6),       // 12: J: execz -> M or K
      EncodeSMovB32(5, 129),     // 13: K
      EncodeSopc(0x06, 4, 4),    // 14: loop header
      EncodeSopp(0x05, 2),       // 15: -> loop exit (word 18) or body
      EncodeSMovB32(6, 129),     // 16: body
      EncodeSopp(0x02, 0xfffcu), // 17: back edge -> word 14
      EncodeSMovB32(7, 129),     // 18: after the loop, falls into M
      EncodeSMovB32(8, 129),     // 19: M
      0xbf810000u,
  };
  ShaderRecompiler::Decoder::Program decoded;
  ShaderRecompiler::Decoder::DecodeProgram(std::span{shader}, decoded);
  ShaderRecompiler::CFG::Graph graph;
  const bool plain = StructureWith(decoded, [](auto &) {}, graph);
  std::printf("skip-route fixture without the switch: %s (%s)\n", plain ? "structured" : "fails",
              graph.unsupported_reason.c_str());
  Check(!plain, "skip-route fixture structures without the switch (no negative control)");
  const bool cloned = StructureWith(decoded, [](auto &o) { o.cfg_clone_regions = true; }, graph);
  std::printf("skip-route fixture with region cloning: %s\n", cloned ? "structured" : "fails");

  const auto original = ShaderRecompiler::CFG::BuildGraph(decoded);
  const auto original_coverage = CfgInstructionCoverage(original, decoded.instructions.size());
  const bool structured = StructureWith(decoded, [](auto &o) { o.cfg_skip_route = true; }, graph);
  Check(structured, graph.unsupported_reason.c_str());
  Check(graph.natural_loops.size() == 1u && graph.back_edges.size() == 1u, "skip route changed the loop");
  Check(CfgInstructionCoverage(graph, decoded.instructions.size()) == original_coverage,
        "skip route copied or dropped an instruction");
  uint32_t selects = 0, sets_true = 0, sets_false = 0;
  for (const auto &block : graph.blocks) {
    selects += block.terminator.condition == ShaderRecompiler::CFG::BranchCondition::GotoVariable ? 1u : 0u;
    sets_true += block.terminator.goto_value == 1 ? 1u : 0u;
    sets_false += block.terminator.goto_value == 0 ? 1u : 0u;
    Check(block.terminator.goto_value < 0 || block.inst_begin == block.inst_end, "a route block holds instructions");
  }
  // J is entered from the outer branch and from B: two 0s; the skip of H: one 1.
  Check(selects == 1u && sets_true == 1u && sets_false == 2u, "skip route: unexpected route blocks");

  const auto saved = ShaderRecompiler::GetCodegenOptions();
  auto options = saved;
  options.cfg_skip_route = true;
  ShaderRecompiler::SetCodegenOptions(options);
  auto result = RecompileForTest(shader, MakeCompileOptions(ShaderType::Compute));
  ShaderRecompiler::SetCodegenOptions(saved);
  Check(!result.program.dispatcher_fallback, "skip route still fell back to the dispatcher");
  CheckSpirvBinaryValidates(result.spirv);
  std::printf("skip-route fixture: blocks %zu -> %zu, structured\n", original.blocks.size(), graph.blocks.size());
}

} // namespace
} // namespace Libs::Graphics

int main() {
  Libs::Graphics::TestNewShaderRecompilerCfgBreakMerge();
  Libs::Graphics::TestNewShaderRecompilerCfgSkipRoute();
  std::printf("cfg_routes_test: 2 cases, %d checks, ok\n", Libs::Graphics::g_checks);
  return 0;
}
