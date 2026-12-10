// wind_steps_tests: nps5 wind detail (renderer/windSteps.h): the guest-word
// patch that gives a vertex program's step-count load a constant, on
// SYNTHETIC programs assembled here (invented registers and offsets; no guest
// code). The table / key / prewarm half is in FoliageLeverTests.cpp.
#include "graphics/host_gpu/renderer/windSteps.h"

#include <cstdio>
#include <vector>

namespace W = Libs::Graphics::WindSteps;
namespace D = Libs::Graphics::ShaderRecompiler::Decoder;
using Libs::Graphics::ShaderVertexInputInfo;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                               \
  do {                                                                         \
    g_checks++;                                                                \
    if (!(c)) {                                                                \
      g_failed++;                                                              \
      std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                \
    }                                                                          \
  } while (0)

namespace {

using Code = std::vector<uint32_t>;
constexpr uint32_t kVccLo = 106, kNull = 125;
constexpr uint32_t kDword = 8, kX4 = 10, kX16 = 12; // SMEM S_BUFFER_LOAD_*

void Smem(Code &c, uint32_t op, uint32_t sdst, uint32_t sbase, uint32_t offset,
          uint32_t soffset = kNull) {
  c.push_back(0xF4000000u | (op << 18u) | (sdst << 6u) | (sbase >> 1u));
  c.push_back((soffset << 25u) | (offset & 0x1fffffu));
}
void Vop1(Code &c, uint32_t op, uint32_t vdst, uint32_t src0) {
  c.push_back(0x7E000000u | (vdst << 17u) | (op << 9u) | src0);
}
void CvtF32I32(Code &c, uint32_t vdst, uint32_t s) { Vop1(c, 0x05, vdst, s); }
void Rcp(Code &c, uint32_t vdst, uint32_t v) { Vop1(c, 0x2A, vdst, 256u + v); }
void MovV(Code &c, uint32_t vdst, uint32_t s) { Vop1(c, 0x01, vdst, s); }
void MovS(Code &c, uint32_t sdst, uint32_t s) {
  c.push_back(0xBE800300u | (sdst << 16u) | s);
}
void Branch(Code &c) { c.push_back(0xBF820000u); } // s_branch to the next one
void End(Code &c) { c.push_back(0xBF810000u); }
void WaitCnt(Code &c) { c.push_back(0xBF8C3F7Eu); }

// A matrix of one buffer at byte 64 (its 8th dword is byte 92) and the count of
// another buffer at byte 92.
Code MatrixAndCount(uint32_t sdst = kVccLo, size_t *load = nullptr) {
  Code c;
  Smem(c, kX16, 36, 68, 64);
  if (load != nullptr)
    *load = c.size();
  Smem(c, kDword, sdst, 64, 92);
  WaitCnt(c);     // as a real program waits for its loads
  MovV(c, 1, 43); // reads byte 92 of the matrix
  CvtF32I32(c, 62, sdst);
  Rcp(c, 66, 62);
  End(c);
  return c;
}

// VOP2 / VOP3 float products. `s` is an SGPR number, the others VGPRs.
void Mul(Code &c, uint32_t d, uint32_t s, uint32_t v) { // v_mul d, s, v
  c.push_back((0x08u << 25u) | (d << 17u) | (v << 9u) | s);
}
void Mac(Code &c, uint32_t d, uint32_t s, uint32_t v) { // v_mac d, s, v
  c.push_back((0x1Fu << 25u) | (d << 17u) | (v << 9u) | s);
}
void Vop3(Code &c, uint32_t op, uint32_t d, uint32_t s0, uint32_t s1,
          uint32_t s2, uint32_t w0 = 0, uint32_t w1 = 0) {
  c.push_back(0xD4000000u | (op << 16u) | d | w0);
  c.push_back(s0 | (s1 << 9u) | (s2 << 18u) | w1);
}
constexpr uint32_t kMad = 0x141; // v_mad_f32
constexpr uint32_t V(uint32_t v) { return 256u + v; }

// The wind factor in s89 (byte 80), three products, then s89 is something else.
Code Factor(size_t *mul = nullptr, size_t *mad = nullptr,
            size_t *mac = nullptr) {
  Code c;
  Smem(c, kX16, 36, 68, 64); // byte 80 of another buffer
  Smem(c, kDword, 89, 64, 80);
  WaitCnt(c);
  MovV(c, 1, 40); // byte 80 of the matrix
  if (mul) *mul = c.size();
  Mul(c, 10, 89, 20);
  Branch(c); // the readers may be anywhere below
  if (mad) *mad = c.size();
  Vop3(c, kMad, 11, 89, V(21), V(30));
  if (mac) *mac = c.size();
  Mac(c, 31, 89, 22);
  Smem(c, kX4, 88, 64, 0); // overwrites s89
  MovV(c, 2, 89);          // ... so this is no read of the factor
  End(c);
  return c;
}

void TestPinWord() {
  for (uint32_t n = 1; n <= W::kFactorCode; n++) {
    const auto w = W::PinWord(92, n);
    CHECK(W::PinOffset(w) == 92 && W::PinCode(w) == n);
    CHECK(w % 4 != 0); // never the offset of a real dword: the translator's own
                       // pins cannot match it
  }
  CHECK(W::PinCode(196) == 0 && W::PinCode(200) == 0); // plain pins
  CHECK(W::kFactorCode > W::kMaxSteps);
}

void TestFactor() {
  size_t mul = 0, mad = 0, mac = 0;
  const auto code = Factor(&mul, &mad, &mac);
  Code out;
  uint32_t readers = 0;
  CHECK(W::PatchFactor(code, 80, out, &readers) && readers == 3);
  CHECK(out.size() == code.size());
  for (size_t i = 0; i < code.size(); i++) // only the three products
    CHECK(i == mul || i == mad || i == mad + 1 || i == mac || out[i] == code[i]);
  D::Program p;
  D::DecodeProgram(out, p);
  int seen = 0;
  for (const auto &n : p.instructions) {
    const auto w = n.pc / 4;
    if (w == mul) { // v_mov_b32 v10, 0
      CHECK(n.opcode == D::Opcode::V_MOV_B32 && n.dst.reg == 10 &&
            n.src0.kind == D::OperandKind::IntegerInlineConstant &&
            n.src0.value == 0);
      seen++;
    } else if (w == mad) { // v_mov_b32 v11, v30 (the addend)
      CHECK(n.opcode == D::Opcode::V_MOV_B32 && n.dst.reg == 11 &&
            n.src0.kind == D::OperandKind::Vgpr && n.src0.reg == 30);
      seen++;
    } else if (w == mad + 1 || w == mac) {
      CHECK(n.opcode == D::Opcode::S_NOP);
      seen++;
    }
    // Nothing multiplies by s89 any more.
    CHECK(n.opcode != D::Opcode::V_MUL_F32 && n.opcode != D::Opcode::V_MAD_F32 &&
          n.opcode != D::Opcode::V_MAC_F32);
  }
  CHECK(seen == 4);
  Code none;
  CHECK(!W::PatchFactor(code, 84, none) && none.empty()); // another offset
}

void TestNotAFactor() {
  // The factor's load, `use`, the end: only plain products may read it.
  const auto with = [](auto &&use) {
    Code c;
    Smem(c, kDword, 89, 64, 80);
    Mul(c, 10, 89, 20);
    use(c);
    End(c);
    return c;
  };
  const auto refused = [](const Code &c) {
    Code out;
    return !W::PatchFactor(c, 80, out) && out.empty();
  };
  CHECK(!refused(with([](Code &) {})));
  CHECK(!refused(with([](Code &c) { Vop3(c, kMad, 11, V(21), 89, V(30)); })));
  CHECK(!refused(with([](Code &c) { Vop3(c, kMad, 11, 89, V(21), 60); })));
  CHECK(refused(with([](Code &c) { MovV(c, 2, 89); })));  // copied
  CHECK(refused(with([](Code &c) { MovS(c, 5, 89); })));  // copied
  CHECK(refused(with([](Code &c) { CvtF32I32(c, 2, 89); })));
  CHECK(refused(with([](Code &c) { // v_add
    c.push_back((0x03u << 25u) | (3u << 17u) | (4u << 9u) | 89u);
  })));
  CHECK(refused(with([](Code &c) { Vop3(c, kMad, 11, V(21), V(22), 89); })));
  CHECK(refused(with([](Code &c) { Vop3(c, kMad, 11, 89, V(22), 89); })));
  CHECK(refused(with([](Code &c) { // the addend negated
    Vop3(c, kMad, 11, 89, V(21), V(30), 0, 1u << 31u);
  })));
  CHECK(refused(with([](Code &c) { // |addend|
    Vop3(c, kMad, 11, 89, V(21), V(30), 1u << 10u);
  })));
  CHECK(refused(with([](Code &c) { // the sum clamped
    Vop3(c, kMad, 11, 89, V(21), V(30), 1u << 15u);
  })));
  CHECK(refused(with([](Code &c) { // the sum doubled
    Vop3(c, kMad, 11, 89, V(21), V(30), 0, 1u << 27u);
  })));
  CHECK(!refused(with([](Code &c) { // the factor or the other side negated: still 0
    Vop3(c, kMad, 11, 89, V(21), V(30), 0, 3u << 29u);
  })));
  { // never read
    Code c;
    Smem(c, kDword, 89, 64, 80);
    End(c);
    CHECK(refused(c));
  }
  { // two factors at the offset: not clear which one
    Code c;
    Smem(c, kDword, 89, 64, 80);
    Smem(c, kDword, 90, 68, 80);
    Mul(c, 10, 89, 20);
    Mul(c, 11, 90, 20);
    End(c);
    CHECK(refused(c));
  }
  { // one factor, one other scalar at the offset: the factor only
    Code c, out;
    Smem(c, kDword, 89, 64, 80);
    Smem(c, kDword, 90, 68, 80);
    Mul(c, 10, 89, 20);
    MovV(c, 11, 90);
    End(c);
    CHECK(W::PatchFactor(c, 80, out) && out[4] != c[4] && out[5] == c[5]);
  }
}

void TestMatrixStays() {
  size_t at = 0;
  for (const uint32_t sdst : {kVccLo, 107u, 100u, 3u}) {
    const auto code = MatrixAndCount(sdst, &at);
    for (uint32_t n = 1; n <= W::kMaxSteps; n++) {
      Code out;
      CHECK(W::Patch(code, 92, n, out));
      CHECK(out.size() == code.size());
      for (size_t i = 0; i < code.size(); i++) // only the two words of the load
        CHECK((i == at || i == at + 1) || out[i] == code[i]);
      D::Program a, b;
      D::DecodeProgram(code, a);
      D::DecodeProgram(out, b);
      CHECK(b.instructions.size() == a.instructions.size() + 1); // + s_nop
      CHECK(b.instructions[0].opcode == D::Opcode::S_BUFFER_LOAD_DWORDX16);
      const auto &m = b.instructions[1];
      CHECK(m.pc == at * 4 && m.opcode == D::Opcode::S_MOV_B32);
      CHECK(W::Detail::ScalarReg(m.dst) == sdst);
      CHECK(m.src0.kind == D::OperandKind::IntegerInlineConstant &&
            m.src0.value == n);
      CHECK(b.instructions[2].opcode == D::Opcode::S_NOP);
    }
  }
}

void TestNoCount() {
  Code c, out;
  Smem(c, kX16, 36, 68, 64); // a matrix only
  MovV(c, 1, 43);
  End(c);
  CHECK(!W::Patch(c, 92, 1, out) && out.empty());
  const auto code = MatrixAndCount();
  CHECK(!W::Patch(code, 88, 1, out)); // another offset
  CHECK(!W::Patch(code, 92, 0, out)); // the game's own count
  CHECK(!W::Patch(code, 92, W::kMaxSteps + 1, out));
}

void TestOtherScalarStays() {
  // Two buffers hold a dword at byte 56: a float one and the count.
  Code c, out;
  Smem(c, kDword, 88, 68, 56);
  const size_t at = c.size();
  Smem(c, kDword, kVccLo, 64, 56);
  MovV(c, 1, 88);
  CvtF32I32(c, 4, kVccLo);
  End(c);
  CHECK(W::Patch(c, 56, 1, out));
  CHECK(out[0] == c[0] && out[1] == c[1] && out[at] != c[at]);
  // Two counts at the offset: not clear which one, nothing is done.
  Code d;
  Smem(d, kDword, 88, 68, 56);
  Smem(d, kDword, kVccLo, 64, 56);
  CvtF32I32(d, 1, 88);
  CvtF32I32(d, 4, kVccLo);
  End(d);
  CHECK(!W::Patch(d, 56, 1, out));
}

void TestNotACount() {
  Code out;
  { // the register offset form
    Code c;
    Smem(c, kDword, 8, 64, 92, 5);
    CvtF32I32(c, 1, 8);
    End(c);
    CHECK(!W::Patch(c, 92, 1, out));
  }
  { // read as something else first
    Code c;
    Smem(c, kDword, 8, 64, 92);
    MovV(c, 2, 8);
    CvtF32I32(c, 1, 8);
    End(c);
    CHECK(!W::Patch(c, 92, 1, out));
  }
  { // overwritten before the use
    Code c;
    Smem(c, kDword, 8, 64, 92);
    MovS(c, 8, 128);
    CvtF32I32(c, 1, 8);
    End(c);
    CHECK(!W::Patch(c, 92, 1, out));
  }
  { // overwritten by a wider load that covers the register
    Code c;
    Smem(c, kDword, 10, 64, 92);
    Smem(c, kX4, 8, 64, 0);
    CvtF32I32(c, 1, 10);
    End(c);
    CHECK(!W::Patch(c, 92, 1, out));
  }
  { // a branch in between
    Code c;
    Smem(c, kDword, 8, 64, 92);
    Branch(c);
    CvtF32I32(c, 1, 8);
    End(c);
    CHECK(!W::Patch(c, 92, 1, out));
    c[2] = 0xBF850001u; // s_cbranch_scc1
    CHECK(!W::Patch(c, 92, 1, out));
    c[2] = 0xBF8C3F7Eu; // s_waitcnt: not a branch
    CHECK(W::Patch(c, 92, 1, out));
    c[2] = 0xBF800000u; // s_nop
    CHECK(W::Patch(c, 92, 1, out));
  }
  { // never read
    Code c;
    Smem(c, kDword, 8, 64, 92);
    End(c);
    CHECK(!W::Patch(c, 92, 1, out));
  }
  { // the wide load itself is never the count
    Code c;
    Smem(c, kX4, 8, 64, 92);
    CvtF32I32(c, 1, 8);
    End(c);
    CHECK(!W::Patch(c, 92, 1, out));
  }
}

void TestCodeFor() {
  const auto code = MatrixAndCount();
  Code storage;
  CHECK(W::CodeFor(code, nullptr, storage).data() == code.data());
  ShaderVertexInputInfo v; // default off: the very same words
  CHECK(!W::HasPin(v) && W::CodeFor(code, &v, storage).data() == code.data());
  v.cb_pin_count = 2; // the STILL option alone
  v.cb_pin_offsets[0] = 196;
  v.cb_pin_offsets[1] = 200;
  CHECK(!W::HasPin(v) && W::CodeFor(code, &v, storage).data() == code.data());
  v.cb_pin_count = 3; // + wind detail 2
  v.cb_pin_offsets[2] = 200;
  v.cb_pin_offsets[1] = 196;
  v.cb_pin_offsets[0] = static_cast<uint16_t>(W::PinWord(92, 2));
  Code want;
  CHECK(W::Patch(code, 92, 2, want));
  auto got = W::CodeFor(code, &v, storage);
  CHECK(Code(got.begin(), got.end()) == want);
  v.cb_pin_offsets[0] = static_cast<uint16_t>(W::PinWord(60, 2));
  CHECK(W::CodeFor(code, &v, storage).data() == code.data()); // no such load

  // No sway: the factor and the count, in one program, with the STILL pins.
  Code both = Factor();
  both.pop_back(); // its s_endpgm
  for (const auto w : code)
    both.push_back(w);
  Code factor_only, want_both;
  CHECK(W::PatchFactor(both, 80, factor_only));
  CHECK(W::Patch(factor_only, 92, 1, want_both));
  v.cb_pin_count = 4;
  v.cb_pin_offsets[0] = static_cast<uint16_t>(W::PinWord(80, W::kFactorCode));
  v.cb_pin_offsets[1] = static_cast<uint16_t>(W::PinWord(92, 1));
  v.cb_pin_offsets[2] = 196;
  v.cb_pin_offsets[3] = 200;
  got = W::CodeFor(both, &v, storage);
  CHECK(got.data() == storage.data() && Code(got.begin(), got.end()) == want_both);
  // A program without the factor still gets its count.
  got = W::CodeFor(code, &v, storage);
  Code one;
  CHECK(W::Patch(code, 92, 1, one) && Code(got.begin(), got.end()) == one);
}

} // namespace

int main() {
  TestPinWord();
  TestMatrixStays();
  TestNoCount();
  TestOtherScalarStays();
  TestNotACount();
  TestFactor();
  TestNotAFactor();
  TestCodeFor();
  std::printf("wind_steps_tests: %d checks, %d failed\n", g_checks, g_failed);
  return g_failed == 0 ? 0 : 1;
}
