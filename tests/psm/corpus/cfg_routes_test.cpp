// cfg_routes_test: KYTY_CFG_BREAK_MERGE and KYTY_CFG_SKIP_ROUTE (+ the KYTY_CFG_ONLY / _DENY per-shader gate) (recompiler/frontend/cfg/ShaderCFG.cpp) on synthetic GCN
// fixtures, linked from the objects of a finished kyty_gpu_psm build (tests/shaderCfgTests.cpp carries the same two fixtures,
// but that binary needs the x86 loader and does not build on arm64). Build and run: tests/psm/corpus/corpus.sh cfgtest.
// Each fixture: switch off = dispatcher fallback (negative control), on = structured, natural loop kept, no instruction copied
// or dropped, route blocks empty, the module's SPIR-V validates.
#include "graphics/shader/recompiler/CodegenFingerprint.h"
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

// KYTY_CFG_SKIP_ROUTE_RT: the skip route for ray-tracing programs only. The same fixture: without BVH instructions the
// RT word leaves it a dispatcher (byte-identical to the word off); marked as a BVH program it structures exactly as
// the plain word does (same blocks, same routes); the plain word still applies to every program.
void TestNewShaderRecompilerCfgSkipRouteRt() {
  const uint32_t shader[] = {
      EncodeSopc(0x06, 0, 0), EncodeSopp(0x05, 9), EncodeSopc(0x06, 9, 9), EncodeSopp(0x05, 2),
      EncodeSMovB32(2, 129),  EncodeSopp(0x02, 1), EncodeSMovB32(10, 129), EncodeSopc(0x06, 1, 1),
      EncodeSopp(0x08, 10),   EncodeSMovB32(3, 129), EncodeSMovB32(4, 129), EncodeSopc(0x06, 2, 2),
      EncodeSopp(0x08, 6),    EncodeSMovB32(5, 129), EncodeSopc(0x06, 4, 4), EncodeSopp(0x05, 2),
      EncodeSMovB32(6, 129),  EncodeSopp(0x02, 0xfffcu), EncodeSMovB32(7, 129), EncodeSMovB32(8, 129),
      0xbf810000u,
  };
  ShaderRecompiler::Decoder::Program decoded;
  ShaderRecompiler::Decoder::DecodeProgram(std::span{shader}, decoded);
  Check(!decoded.has_bvh, "fixture: no BVH instruction expected");
  ShaderRecompiler::CFG::Graph graph;
  Check(!StructureWith(decoded, [](auto &o) { o.cfg_skip_route_rt = true; }, graph),
        "RT word structured a program without BVH instructions");
  Check(ShaderRecompiler::CFG::BuildGraph(decoded).has_bvh == false, "graph of a plain program says has_bvh");

  ShaderRecompiler::CFG::Graph plain_word;
  Check(StructureWith(decoded, [](auto &o) { o.cfg_skip_route = true; }, plain_word), "plain word: not structured");

  auto bvh = decoded;
  bvh.has_bvh = true;
  Check(ShaderRecompiler::CFG::BuildGraph(bvh).has_bvh, "graph of a BVH program lost has_bvh");
  Check(!StructureWith(bvh, [](auto &) {}, graph), "BVH program structured with both words off");
  ShaderRecompiler::CFG::Graph rt_word;
  Check(StructureWith(bvh, [](auto &o) { o.cfg_skip_route_rt = true; }, rt_word), rt_word.unsupported_reason.c_str());
  Check(rt_word.blocks.size() == plain_word.blocks.size(), "RT word and plain word differ in blocks");
  for (size_t i = 0; i < rt_word.blocks.size() && i < plain_word.blocks.size(); i++) {
    const auto &a = rt_word.blocks[i], &b = plain_word.blocks[i];
    Check(a.inst_begin == b.inst_begin && a.inst_end == b.inst_end && a.successors == b.successors &&
              a.terminator.goto_value == b.terminator.goto_value,
          "RT word and plain word build different graphs");
  }
  ShaderRecompiler::CFG::Graph both;
  Check(StructureWith(decoded, [](auto &o) { o.cfg_skip_route = true; o.cfg_skip_route_rt = true; }, both),
        "plain word with the RT word on: not structured");

  // Fingerprint: changes with the word on, back to the same bytes with it off.
  const auto saved = ShaderRecompiler::GetCodegenOptions();
  auto off = saved;
  off.cfg_skip_route_rt = false;
  auto on = off;
  on.cfg_skip_route_rt = true;
  ShaderRecompiler::SetCodegenOptions(off);
  const auto fp_off = ShaderRecompiler::CodegenFingerprint();
  ShaderRecompiler::SetCodegenOptions(on);
  const auto fp_on = ShaderRecompiler::CodegenFingerprint();
  ShaderRecompiler::SetCodegenOptions(off);
  const auto fp_off2 = ShaderRecompiler::CodegenFingerprint();
  ShaderRecompiler::SetCodegenOptions(saved);
  Check(fp_off != fp_on, "RT word does not change the codegen fingerprint");
  Check(fp_off == fp_off2, "codegen fingerprint not stable with the RT word off");
  std::printf("skip-route RT fixture: off/plain-program dispatcher, BVH program %zu blocks = plain word\n", rt_word.blocks.size());
}

// KYTY_CFG_ONLY / KYTY_CFG_DENY (wolvperf15): the CFG words act only on listed programs. The break-merge fixture
// structures with the word on for a listed hash, keeps the dispatcher for an unlisted / denied / unknown hash, and the
// list content (not its presence alone) moves the codegen fingerprint.
void TestNewShaderRecompilerCfgWordsShaderList() {
  const uint32_t shader[] = {
      EncodeSopc(0x06, 0, 0),    EncodeSopp(0x05, 14), EncodeSopc(0x06, 1, 1),    EncodeSopp(0x05, 10),
      EncodeSopc(0x06, 2, 2),    EncodeSopp(0x05, 4),  EncodeSopc(0x06, 3, 3),    EncodeSopp(0x05, 8),
      EncodeSMovB32(4, 129),     EncodeSopp(0x02, 4),  EncodeSopc(0x06, 5, 5),    EncodeSopp(0x05, 2),
      EncodeSopc(0x06, 6, 6),    EncodeSopp(0x05, 2),  EncodeSMovB32(7, 129),     EncodeSopp(0x02, 0xfff0u),
      EncodeSMovB32(9, 129),     0xbf810000u,
  };
  constexpr uint64_t listed = 0xf7f659758f5bea03ull;
  constexpr uint64_t other = 0x1374f1a500000000ull;
  ShaderRecompiler::Decoder::Program decoded;
  ShaderRecompiler::Decoder::DecodeProgram(std::span{shader}, decoded);
  ShaderRecompiler::CFG::Graph graph;
  const auto with = [&](uint64_t hash, bool known, std::vector<uint64_t> only, bool only_set,
                        std::vector<uint64_t> deny) {
    decoded.shader_hash = hash;
    decoded.shader_hash_known = known;
    return StructureWith(
        decoded,
        [&](auto &o) {
          o.cfg_break_merge = true;
          o.cfg_only = only;
          o.cfg_only_set = only_set;
          o.cfg_deny = deny;
        },
        graph);
  };
  Check(with(other, true, {}, false, {}), "no list: the word acts on every program");
  Check(with(0, false, {}, false, {}), "no list: unknown hash still structures");
  Check(with(listed, true, {listed}, true, {}), "ONLY: the listed program structures");
  Check(!with(other, true, {listed}, true, {}), "ONLY: an unlisted program keeps the dispatcher");
  Check(!with(listed, false, {listed}, true, {}), "ONLY: an unknown hash counts as unlisted");
  Check(!with(listed, true, {listed}, true, {listed}), "DENY wins over ONLY");
  Check(!with(listed, true, {}, false, {listed}), "DENY: the listed program keeps the dispatcher");
  Check(with(other, true, {}, false, {listed}), "DENY: other programs structure");
  Check(!with(listed, true, {}, true, {}), "empty ONLY list: the word acts nowhere");

  // Recompile path: the hash comes from CompileOptions::shader_hash.
  const auto saved = ShaderRecompiler::GetCodegenOptions();
  auto options = saved;
  options.cfg_break_merge = true;
  options.cfg_only = {listed};
  options.cfg_only_set = true;
  ShaderRecompiler::SetCodegenOptions(options);
  auto compile = MakeCompileOptions(ShaderType::Compute);
  compile.shader_hash = listed;
  auto on = RecompileForTest(shader, compile);
  compile.shader_hash = other;
  auto off = RecompileForTest(shader, compile);
  Check(!on.program.dispatcher_fallback, "ONLY: listed program still fell back to the dispatcher");
  Check(off.program.dispatcher_fallback, "ONLY: unlisted program was structured");

  // Fingerprint: the list content is part of the identity; no list = the plain word's identity.
  const auto fp_a = ShaderRecompiler::CodegenFingerprint();
  options.cfg_only = {listed, other};
  ShaderRecompiler::SetCodegenOptions(options);
  const auto fp_b = ShaderRecompiler::CodegenFingerprint();
  options.cfg_only.clear();
  options.cfg_only_set = false;
  ShaderRecompiler::SetCodegenOptions(options);
  const auto fp_plain = ShaderRecompiler::CodegenFingerprint();
  options.cfg_only = {listed};
  options.cfg_only_set = true;
  options.cfg_break_merge = false;
  ShaderRecompiler::SetCodegenOptions(options);
  const auto fp_off = ShaderRecompiler::CodegenFingerprint();
  ShaderRecompiler::SetCodegenOptions(saved);
  const auto fp_saved = ShaderRecompiler::CodegenFingerprint();
  Check(fp_a != fp_b, "fingerprint: different ONLY lists share an identity");
  Check(fp_a != fp_plain && fp_b != fp_plain, "fingerprint: a list run shares the plain word's identity");
  Check(fp_off == fp_saved || saved.cfg_break_merge || saved.cfg_skip_route || saved.cfg_clone_exits ||
            saved.cfg_clone_regions,
        "fingerprint: a list without a gated word moved the identity");
  decoded.shader_hash = 0;
  decoded.shader_hash_known = false;
  std::printf("cfg words shader list: ok\n");
}

} // namespace
} // namespace Libs::Graphics

int main() {
  Libs::Graphics::TestNewShaderRecompilerCfgBreakMerge();
  Libs::Graphics::TestNewShaderRecompilerCfgSkipRoute();
  Libs::Graphics::TestNewShaderRecompilerCfgSkipRouteRt();
  Libs::Graphics::TestNewShaderRecompilerCfgWordsShaderList();
  std::printf("cfg_routes_test: 4 cases, %d checks, ok\n", Libs::Graphics::g_checks);
  return 0;
}
