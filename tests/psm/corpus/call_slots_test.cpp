// call_slots_test: KYTY_CALL_TARGET_SLOTS (ShaderCallExpander::target_slots, recompiler/ShaderCalls.h) on synthetic GCN
// fixtures, linked from the objects of a finished kyty_gpu_psm build. Build and run: tests/psm/corpus/corpus.sh slotstest.
// A program calls through a table of 16-byte records {function, data} (the table V# loaded through s[4:5], the record
// index in s6), as the software ray-tracing kernels do. Cases:
//  1. relocation: the same callees at other addresses (another order in memory too) give the same expanded words and
//     digest; the slots name each callee's new address. Negative control: without the word the digest changes.
//  2. content: one changed callee word gives a new digest.
//  3. routing: walking the expanded code's branches with the slots of the dispatch, each target reaches its own body
//     (both incoming SCC values when a callee reads SCC); an address in no slot reaches no body (the skip path).
//  4. unseen target: a table that later names a new target grows the union (new digest, one more slot, the old targets
//     kept); the slot cap logs and skips, never drops silently.
//  5. remembered choice: with more table targets than the cap, a second session (callees moved, other record counts)
//     places the targets the first one placed (by content, from the memory file), so the digest is the same.
//  6. translation: the expansion translates; its call-target block is 2 dwords a slot after the call state, and the
//     SPIR-V validates.
#include "graphics/shader/recompiler/CodegenOptions.h"
#include "graphics/shader/recompiler/ShaderCalls.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderFunctions.h"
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

namespace SR  = ShaderRecompiler;
namespace Dec = ShaderRecompiler::Decoder;

int g_checks = 0;
void Check(bool value, const char *text) {
  g_checks++;
  if (!value) {
    std::printf("FAIL %s\n", text);
    std::exit(1);
  }
}

constexpr uint32_t InlineU32(uint32_t value) { return 128u + value; }
constexpr uint32_t EncodeSMovB32(uint32_t dst, uint32_t src) {
  return 0x80000000u | (0x7du << 23u) | ((dst & 0x7fu) << 16u) | (0x03u << 8u) | (src & 0xffu);
}
constexpr uint32_t EncodeSop1(uint32_t opcode, uint32_t dst, uint32_t src) {
  return 0x80000000u | (0x7du << 23u) | ((dst & 0x7fu) << 16u) | ((opcode & 0xffu) << 8u) | (src & 0xffu);
}
constexpr uint32_t EncodeSop2(uint32_t opcode, uint32_t dst, uint32_t src0, uint32_t src1) {
  return 0x80000000u | ((opcode & 0x7fu) << 23u) | ((dst & 0x7fu) << 16u) | ((src1 & 0xffu) << 8u) | (src0 & 0xffu);
}
constexpr uint32_t EncodeSopp(uint32_t opcode, uint32_t simm = 0) {
  return 0x80000000u | (0x7fu << 23u) | ((opcode & 0x7fu) << 16u) | (simm & 0xffffu);
}
constexpr uint32_t EncodeVop1(uint32_t opcode, uint32_t dst, uint32_t src0) {
  return (0x3fu << 25u) | ((dst & 0xffu) << 17u) | ((opcode & 0xffu) << 9u) | (src0 & 0x1ffu);
}
constexpr uint32_t EncodeSmem0(uint32_t opcode, uint32_t dst, uint32_t sbase = 0) {
  return (0x3du << 26u) | ((opcode & 0xffu) << 18u) | ((dst & 0x7fu) << 6u) | (sbase & 0x3fu);
}
constexpr uint32_t EncodeSmem1(uint32_t offset, uint32_t soffset = 0) {
  return (offset & 0x1fffffu) | ((soffset & 0x7fu) << 25u);
}
constexpr uint32_t SSetpc = EncodeSop1(0x20, 0, 14); // s_setpc_b64 s[14:15]

// The callees (no S_GETPC_B64: their words do not depend on where they are).
std::vector<uint32_t> CalleeA() { return {EncodeSop2(0x00, 21, 16, InlineU32(7)), EncodeVop1(0x01, 1, 21), SSetpc}; }
std::vector<uint32_t> CalleeB() { return {EncodeVop1(0x01, 1, 16), SSetpc}; }
std::vector<uint32_t> CalleeD() { return {EncodeVop1(0x01, 1, 255), 0x777u, SSetpc}; }
// Reads the SCC of the call: the expansion has one selection per incoming SCC value.
std::vector<uint32_t> CalleeScc() {
  return {EncodeSop2(0x0a, 21, InlineU32(1), InlineU32(2)), EncodeVop1(0x01, 1, 21), SSetpc}; // s_cselect_b32
}

// Host memory the "guest" addresses point at (the reader copies from them as they are).
struct Memory {
  std::vector<uint32_t> data = std::vector<uint32_t>(0x400 / 4, 0u); // V# at +0, table at +0x100
  std::vector<uint32_t> callees = std::vector<uint32_t>(0x4000 / 4, 0xbf810000u);
  uint64_t Data() const { return reinterpret_cast<uint64_t>(data.data()); }
  uint64_t Callees() const { return reinterpret_cast<uint64_t>(callees.data()); }
  uint64_t Place(uint32_t offset, const std::vector<uint32_t> &words) {
    std::copy(words.begin(), words.end(), callees.begin() + offset / 4u);
    return Callees() + offset;
  }
  // Records naming each target `counts[i]` times (the most named ones are placed first).
  void TableCounts(const std::vector<uint64_t> &targets, const std::vector<uint32_t> &counts) {
    std::vector<uint64_t> records;
    for (size_t i = 0; i < targets.size(); i++) records.insert(records.end(), counts[i], targets[i]);
    Table(records);
  }
  void Table(const std::vector<uint64_t> &targets) {
    const uint64_t table = Data() + 0x100;
    data[0] = static_cast<uint32_t>(table);
    data[1] = static_cast<uint32_t>(table >> 32u) & 0xffffu;
    data[2] = static_cast<uint32_t>(targets.size()) * 16u;
    data[3] = 0x5204u;
    std::fill(data.begin() + 0x100 / 4, data.end(), 0u);
    for (size_t i = 0; i < targets.size(); i++) {
      data[0x100 / 4 + i * 4 + 0] = static_cast<uint32_t>(targets[i]);
      data[0x100 / 4 + i * 4 + 1] = static_cast<uint32_t>(targets[i] >> 32u);
      data[0x100 / 4 + i * 4 + 2] = static_cast<uint32_t>(10 + i);
    }
  }
};

Dec::ShaderCodeReader Reader() {
  return [](uint64_t address, std::span<uint32_t> words) {
    if (address == 0) return false;
    std::memcpy(words.data(), reinterpret_cast<const void *>(address), words.size_bytes());
    return true;
  };
}

// The caller: the table V# from s[4:5], record s6, target pair s[14:15], data s16, v1 stored nowhere (the routing walk
// and the translation need no output).
std::vector<uint32_t> Caller() {
  std::vector<uint32_t> code;
  code.push_back(EncodeSmem0(0x02, 72, 2)); // s_load_dwordx4 s[72:75], s[4:5], 0
  code.push_back(EncodeSmem1(0, 125));
  code.push_back(EncodeSopp(0x0c, 0xc07f));                // s_waitcnt lgkmcnt(0)
  code.push_back(EncodeSop2(0x1e, 106, 6, InlineU32(4)));  // s_lshl_b32 vcc_lo, s6, 4
  code.push_back(EncodeSmem0(0x0a, 8, 36));                // s_buffer_load_dwordx4 s[8:11], s[72:75], vcc_lo
  code.push_back(EncodeSmem1(0, 106));
  code.push_back(EncodeSopp(0x0c, 0xc07f));
  code.push_back(EncodeSMovB32(14, 8));
  code.push_back(EncodeSMovB32(15, 9));
  code.push_back(EncodeSMovB32(16, 10));
  code.push_back(0xbe8e210eu); // s_swappc_b64 s[14:15], s[14:15]
  code.push_back(0xbf810000u); // s_endpgm
  return code;
}

std::array<uint32_t, 16> UserData(const Memory &memory) {
  std::array<uint32_t, 16> user{};
  user[3] = 3u << 28u;
  user[4] = static_cast<uint32_t>(memory.Data());
  user[5] = static_cast<uint32_t>(memory.Data() >> 32u);
  user[6] = 0;
  return user;
}

SR::CompileOptions Options(std::span<const uint32_t> user_data) {
  static const ShaderComputeInputInfo compute{};
  SR::CompileOptions options;
  options.stage = ShaderType::Compute;
  options.wave_size = 64;
  options.shader_hash = 0x5107000000000001ull;
  options.user_data = user_data;
  options.input_info.compute = &compute;
  return options;
}

using Expanded = SR::ShaderCallExpander::Expanded;

bool ExpandWith(SR::ShaderCallExpander &expander, const std::vector<uint32_t> &code, const Memory &memory,
                Expanded &out) {
  const auto user = UserData(memory);
  return expander.Expand(code, reinterpret_cast<uint64_t>(code.data()), Options(user), Reader(), out) &&
         out.code != nullptr;
}

// Follows the expanded program's branches for a call whose target pair is `target` (incoming SCC `scc`): the address
// of the callee body it enters, 0 when it reaches the end of the program without entering one.
uint64_t Route(const Expanded &expanded, uint64_t target, bool scc) {
  Dec::Program program;
  Dec::DecodeProgram(*expanded.code, program, true);
  const auto &slots = *expanded.slots;
  size_t i = 0;
  for (int steps = 0; steps < 100000 && i < program.instructions.size(); steps++) {
    const auto &inst = program.instructions[i];
    for (const auto &body : *expanded.bodies) {
      if (inst.pc >= body.begin && inst.pc < body.end) return body.address;
    }
    uint32_t next_pc = inst.pc + inst.word_count * 4u;
    switch (inst.opcode) {
      case Dec::Opcode::S_ENDPGM: return 0;
      case Dec::Opcode::S_BRANCH: next_pc = inst.branch_target; break;
      case Dec::Opcode::S_CBRANCH_SCC0:
        if (!scc) next_pc = inst.branch_target;
        break;
      case Dec::Opcode::S_CBRANCH_SCC1:
        if (scc) next_pc = inst.branch_target;
        break;
      case Dec::Opcode::S_KYTY_CALL_STATE:
        if (inst.offset == static_cast<uint32_t>(Dec::CallStateOp::TargetSlotCompare)) {
          const uint32_t k = inst.raw[2];
          Check(2u * k + 1u < slots.size(), "a compare names a slot the dispatch does not pass");
          const uint64_t slot = uint64_t{slots[2u * k]} | (uint64_t{slots[2u * k + 1u]} << 32u);
          scc = slot == target;
        }
        break;
      case Dec::Opcode::S_CMP_EQ_U32:
        // The SCC restores of the dual form (s_cmp_eq_u32 0, 0 / 0, 1); any other compare would be a literal target.
        if (inst.raw[0] == 0xbf068080u) {
          scc = true;
        } else if (inst.raw[0] == 0xbf068180u) {
          scc = false;
        } else {
          Check(false, "a target compare against a literal in the slot form");
        }
        break;
      case Dec::Opcode::S_CMP_LT_U32: Check(false, "a target search against a literal in the slot form"); break;
      default: break;
    }
    size_t j = 0;
    while (j < program.instructions.size() && program.instructions[j].pc != next_pc) j++;
    i = j;
  }
  Check(false, "the routing walk did not end");
  return 0;
}

// Whether any instruction of the expansion carries `value` as a literal word.
bool HasLiteral(const Expanded &expanded, uint32_t value) {
  for (const auto word : *expanded.code) {
    if (word == value) return true;
  }
  return false;
}

std::vector<uint64_t> SlotAddresses(const Expanded &expanded) {
  std::vector<uint64_t> out;
  for (size_t k = 0; k + 1 < expanded.slots->size(); k += 2) {
    out.push_back(uint64_t{(*expanded.slots)[k]} | (uint64_t{(*expanded.slots)[k + 1]} << 32u));
  }
  return out;
}

void TestRelocation() {
  const auto caller = Caller();
  Memory first, second;
  const auto a1 = first.Place(0x000, CalleeA()), b1 = first.Place(0x100, CalleeB()), d1 = first.Place(0x200, CalleeD());
  // Other offsets and another order (the run-to-run case: two callees moved, by different amounts).
  const auto d2 = second.Place(0x000, CalleeD()), a2 = second.Place(0x700, CalleeA()), b2 = second.Place(0x300, CalleeB());
  first.Table({a1, b1, d1});
  second.Table({b2, d2, a2});
  SR::ShaderCallExpander x1, x2;
  x1.target_slots = x2.target_slots = true;
  Expanded e1, e2;
  Check(ExpandWith(x1, caller, first, e1), "relocation: first layout did not expand");
  Check(ExpandWith(x2, caller, second, e2), "relocation: second layout did not expand");
  Check(e1.slots != nullptr && e2.slots != nullptr && e1.slots->size() == 6u && e2.slots->size() == 6u,
        "relocation: three target slots each");
  Check(*e1.code == *e2.code, "relocation: the expanded words differ for moved callees");
  Check(e1.digest == e2.digest, "relocation: the digest differs for moved callees");
  Check(!Dec::MayCallFunctions(*e1.code), "relocation: a call is left");
  for (const auto address : {a1, b1, d1}) {
    Check(!HasLiteral(e1, static_cast<uint32_t>(address)), "relocation: a callee address is a literal in the words");
  }
  // Slot k names the callee of the same content in each layout.
  const auto s1 = SlotAddresses(e1), s2 = SlotAddresses(e2);
  for (size_t k = 0; k < s1.size(); k++) {
    const auto pick = [](uint64_t x, uint64_t a, uint64_t b, uint64_t d, uint64_t a_, uint64_t b_, uint64_t d_) {
      return x == a ? a_ : x == b ? b_ : x == d ? d_ : 0;
    };
    Check(pick(s1[k], a1, b1, d1, a2, b2, d2) == s2[k], "relocation: a slot names another callee after the move");
  }
  // Negative control: without the word the literals carry the addresses and the digest moves.
  SR::ShaderCallExpander y1, y2;
  Expanded f1, f2;
  Check(ExpandWith(y1, caller, first, f1) && ExpandWith(y2, caller, second, f2), "control: did not expand");
  Check(f1.digest != f2.digest && f1.slots == nullptr, "control: the literal form kept its digest after the move");
}

void TestContent() {
  const auto caller = Caller();
  Memory m1, m2;
  const auto a1 = m1.Place(0x000, CalleeA()), b1 = m1.Place(0x100, CalleeB());
  auto patched = CalleeB();
  patched[0] = EncodeVop1(0x01, 1, InlineU32(3)); // v_mov_b32 v1, 3
  const auto a2 = m2.Place(0x000, CalleeA()), b2 = m2.Place(0x100, patched);
  m1.Table({a1, b1});
  m2.Table({a2, b2});
  SR::ShaderCallExpander x1, x2;
  x1.target_slots = x2.target_slots = true;
  Expanded e1, e2;
  Check(ExpandWith(x1, caller, m1, e1) && ExpandWith(x2, caller, m2, e2), "content: did not expand");
  Check(e1.digest != e2.digest, "content: a changed callee word kept the digest");
}

void TestRouting() {
  const auto caller = Caller();
  for (const bool with_scc : {false, true}) {
    Memory m;
    const auto a = m.Place(0x000, CalleeA()), b = m.Place(0x100, CalleeB()), d = m.Place(0x200, CalleeD());
    const auto s = m.Place(0x300, CalleeScc());
    std::vector<uint64_t> targets = {a, b, d};
    if (with_scc) targets.push_back(s);
    m.Table(targets);
    SR::ShaderCallExpander x;
    x.target_slots = true;
    Expanded e;
    Check(ExpandWith(x, caller, m, e), "routing: did not expand");
    for (const bool scc : {false, true}) {
      for (const auto t : targets) Check(Route(e, t, scc) == t, "routing: a target does not reach its own body");
      Check(Route(e, m.Callees() + 0x3f00, scc) == 0, "routing: an address in no slot entered a body");
    }
  }
}

void TestUnseenTarget() {
  const auto caller = Caller();
  Memory m;
  const auto a = m.Place(0x000, CalleeA()), b = m.Place(0x100, CalleeB()), d = m.Place(0x200, CalleeD());
  m.Table({a, b});
  SR::ShaderCallExpander x;
  x.target_slots = true;
  x.rescan_interval = 2;
  Expanded first, grown, again;
  Check(ExpandWith(x, caller, m, first) && first.slots->size() == 4u, "unseen: first expansion, two slots");
  // The table now names D instead of B: at the rescan the union {A, B, D} is expanded (B is kept).
  m.Table({a, d});
  Expanded e;
  for (int i = 0; i < 3; i++) Check(ExpandWith(x, caller, m, e), "unseen: dispatch did not expand");
  grown = e;
  Check(grown.digest != first.digest && grown.slots->size() == 6u, "unseen: the union did not grow to three slots");
  for (const auto t : {a, b, d}) Check(Route(grown, t, false) == t, "unseen: a target of the union is not routed");
  // The same table again: no new expansion.
  Check(ExpandWith(x, caller, m, again) && again.code == grown.code, "unseen: an unchanged union expanded again");
  // The slot cap: with a cap of 2, a third target is logged and skipped (not placed, not routed).
  SR::ShaderCallExpander capped;
  capped.target_slots = true;
  capped.slot_cap = 2;
  m.Table({a, b, d});
  Expanded c;
  Check(ExpandWith(capped, caller, m, c) && c.slots->size() == 4u, "cap: more slots than the cap");
  int routed = 0;
  for (const auto t : {a, b, d}) routed += Route(c, t, false) == t ? 1 : 0;
  Check(routed == 2, "cap: the kept targets are not routed");
}

void TestRemembered() {
  const auto caller = Caller();
  const auto path = std::string(std::getenv("TMPDIR") != nullptr ? std::getenv("TMPDIR") : "/tmp") + "/call_slots_test.calltargets";
  std::remove(path.c_str());
  Memory m1, m2;
  const auto a1 = m1.Place(0x000, CalleeA()), b1 = m1.Place(0x100, CalleeB()), d1 = m1.Place(0x200, CalleeD());
  const auto d2 = m2.Place(0x000, CalleeD()), b2 = m2.Place(0x500, CalleeB()), a2 = m2.Place(0x900, CalleeA());
  m1.TableCounts({a1, b1, d1}, {3, 2, 1}); // session 1 places A and B (most named)
  m2.TableCounts({a2, b2, d2}, {1, 1, 3}); // session 2: D is named most now
  SR::ShaderCallExpander x1, x2, x3;
  for (auto *x : {&x1, &x2, &x3}) {
    x->target_slots = true;
    x->slot_cap = 2;
  }
  x1.SetSlotMemory(path);
  Expanded e1, e2, e3;
  Check(ExpandWith(x1, caller, m1, e1) && e1.slots->size() == 4u, "remembered: session 1, two slots");
  Check(Route(e1, a1, false) == a1 && Route(e1, b1, false) == b1 && Route(e1, d1, false) == 0,
        "remembered: session 1 did not place the most named targets");
  x2.SetSlotMemory(path);
  Check(ExpandWith(x2, caller, m2, e2), "remembered: session 2 did not expand");
  Check(e2.digest == e1.digest, "remembered: session 2 chose other targets than session 1");
  Check(Route(e2, a2, false) == a2 && Route(e2, b2, false) == b2 && Route(e2, d2, false) == 0,
        "remembered: session 2 slots do not route the remembered callees");
  // Without the memory the choice follows the record counts (negative control).
  Check(ExpandWith(x3, caller, m2, e3) && e3.digest != e1.digest, "remembered: control chose the same targets");
  std::remove(path.c_str());
}

void TestTranslation() {
  const auto caller = Caller();
  Memory m;
  const auto a = m.Place(0x000, CalleeA()), b = m.Place(0x100, CalleeB()), d = m.Place(0x200, CalleeD());
  m.Table({a, b, d});
  SR::ShaderCallExpander x;
  x.target_slots = true;
  Expanded e;
  Check(ExpandWith(x, caller, m, e), "translation: did not expand");
  const auto saved = SR::GetCodegenOptions();
  auto codegen = saved;
  codegen.call_target_slots = true;
  SR::SetCodegenOptions(codegen);
  const auto user = UserData(m);
  auto options = Options(user);
  auto translated = SR::TranslateProgram(*e.code, options);
  auto plan = SR::IR::ExtractResourcePlan(translated.program);
  SR::IR::ResourceSnapshot resources;
  SR::IR::ResourceSpecialization specialization;
  const SR::IR::SrtRuntime runtime{
      .user_data = options.user_data,
      .shader_base = reinterpret_cast<uint64_t>(caller.data()),
      .read_memory = nullptr,
      .userdata = nullptr,
      .read_specialization_memory =
          [](void *, uint64_t address, std::span<uint32_t> values) {
            if (address == 0 || values.empty()) return false;
            std::memcpy(values.data(), reinterpret_cast<const void *>(address), values.size_bytes());
            return true;
          },
  };
  Check(SR::IR::MaterializeResources(plan, runtime, resources, specialization), "translation: resources");
  auto compiled = SR::CompileProgram(std::move(translated), options, specialization, 0);
  const auto &layout = compiled.program.bindings;
  Check(layout.call_target_dwords == 6u, "translation: the call-target block is not 2 dwords a slot");
  Check(layout.call_target_dword == layout.user_data_registers.size(), "translation: the block is not after user data");
  Check(layout.call_state_dword == SR::IR::PushData::NoStart, "translation: the slot form asked for call state");
  Check(layout.memory_offset_dword == layout.call_target_dword + 6u, "translation: memory offsets overlap the block");
  spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_2);
  std::string messages;
  tools.SetMessageConsumer([&messages](spv_message_level_t, const char *, const spv_position_t &, const char *message) {
    messages += message;
    messages += "\n";
  });
  const bool valid = tools.Validate(compiled.spirv);
  if (!valid) std::printf("%s", messages.c_str());
  Check(valid, "translation: SPIR-V validation failed");
  SR::SetCodegenOptions(saved);
}

} // namespace
} // namespace Libs::Graphics

int main() {
  Libs::Graphics::TestRelocation();
  Libs::Graphics::TestContent();
  Libs::Graphics::TestRouting();
  Libs::Graphics::TestUnseenTarget();
  Libs::Graphics::TestRemembered();
  Libs::Graphics::TestTranslation();
  std::printf("call_slots_test: 6 cases, %d checks, ok\n", Libs::Graphics::g_checks);
  return 0;
}
