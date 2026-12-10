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

void TestPinWord() {
  for (uint32_t n = 1; n <= W::kMaxSteps; n++) {
    const auto w = W::PinWord(92, n);
    CHECK(W::PinOffset(w) == 92 && W::PinSteps(w) == n);
    CHECK(w % 4 != 0); // never the offset of a real dword: the translator's own
                       // pins cannot match it
  }
  CHECK(W::PinSteps(196) == 0 && W::PinSteps(200) == 0); // plain pins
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
  CHECK(W::PinOf(v) == 0 && W::CodeFor(code, &v, storage).data() == code.data());
  v.cb_pin_count = 2; // the STILL option alone
  v.cb_pin_offsets[0] = 196;
  v.cb_pin_offsets[1] = 200;
  CHECK(W::PinOf(v) == 0 && W::CodeFor(code, &v, storage).data() == code.data());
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
}

} // namespace

int main() {
  TestPinWord();
  TestMatrixStays();
  TestNoCount();
  TestOtherScalarStays();
  TestNotACount();
  TestCodeFor();
  std::printf("wind_steps_tests: %d checks, %d failed\n", g_checks, g_failed);
  return g_failed == 0 ? 0 : 1;
}
