// nps5 foliage still: unit tests of the table, the published set, the key state
// and the static-key words (renderer/foliageLever.h, shaderStaticKey.cpp).
// SYNTHETIC data only: invented scene names, program hashes and offsets.
// Standalone:
//   clang++ -std=c++20 -O2 -Isrc tests/FoliageLeverTests.cpp
//   src/graphics/host_gpu/renderer/foliageLever.cpp \
//     src/graphics/shader/shaderStaticKey.cpp -o /tmp/foliage_lever_tests &&
//     /tmp/foliage_lever_tests
// CMake target: foliage_lever_tests.
#include "graphics/host_gpu/renderer/foliageLever.h"
#include "graphics/shader/shaderCompiler.h"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

using namespace Libs::Graphics;
using namespace Libs::Graphics::FoliageLever;

// The two assert handlers BuildStageStaticKey links against (the test links no
// common library).
namespace Common {
int DbgExitIfHandler(const char *expression, const char *file, int line) {
  std::printf("EXIT_IF %s at %s:%d\n", expression, file, line);
  return 0;
}
void DbgExit(int code) { std::exit(code); }
} // namespace Common

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                               \
  do {                                                                         \
    g_checks++;                                                                \
    if (!(c)) {                                                                \
      g_failed++;                                                              \
      std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                \
    }                                                                          \
  } while (0)

static const char *kTable =
    "# synthetic\n"
    "still\tlevel_a\t00000000000000a1\t-\t196\n"
    "still\t*\t00000000000000a2\t-\t200,196\n"
    "still\tlevel_b\t00000000000000a4\t00000000000000b4\t64\t3f800000\n"
    "still\t*\t00000000000000a5\t-\t4,8,12,16\n"
    "still\tlevel_a\t0\t-\t196\n"                  // vs 0: bad
    "still\tlevel_a\t00000000000000a6\t-\t198\n"   // not dword aligned: bad
    "still\tlevel_a\t00000000000000a6\t-\t8\tzz\n" // bad value
    "still\tlevel_a\t00000000000000a6\t-\t8,8\n"   // duplicate offset: bad
    "still\tlevel_a\t00000000000000a6\t-\t4,8,12,16,20\n" // more than 4: bad
    "still\tlevel_a\t00000000000000a6\t-\t\n"             // no offset: bad
    "still\tbad name!\t00000000000000a6\t-\t8\n"          // bad scene
    "thin\tlevel_a\t00000000000000a7\t-\n";               // removed kind: bad

static void TestParse() {
  const auto t = ParseTable(kTable);
  CHECK(t.rows.size() == 4);
  CHECK(t.bad_lines == 8);
  CHECK(t.rows[0].vs == 0xa1 && !t.rows[0].has_ps &&
        t.rows[0].pins.count == 1 && t.rows[0].pins.offset[0] == 196 &&
        t.rows[0].pins.value == 0);
  CHECK(t.rows[1].scene == "*" && t.rows[1].pins.count == 2 &&
        t.rows[1].pins.offset[0] == 196 &&
        t.rows[1].pins.offset[1] ==
            200); // sorted: the key does not depend on the table order
  CHECK(t.rows[2].has_ps && t.rows[2].ps == 0xb4 &&
        t.rows[2].pins.offset[0] == 64 && t.rows[2].pins.value == 0x3f800000u);
  CHECK(t.rows[3].pins.count == 4 && t.rows[3].pins.offset[3] == 16);
  CHECK(ParseTable("").rows.empty());
  CHECK(ParseTable("still\tx\t0x00a1\t-\t196\r\n").rows.size() ==
        1); // 0x prefix, CR
  Pins a, b;
  CHECK(ParseOffsets("200,196", a) && ParseOffsets("196,200", b) && a == b);
  CHECK(!ParseOffsets("", a) && !ParseOffsets("196,", a) &&
        !ParseOffsets("65536", a));
}

static void TestStart() {
  State s;
  CHECK(ParseStart("still=1", s) && s.still);
  CHECK(ParseStart("still=0", s) && !s.still);
  CHECK(!ParseStart("still=2", s));
  CHECK(
      !ParseStart("thin=2", s)); // THIN was removed (USER 2026-12-05: flicker)
  CHECK(!ParseStart("thin=2,still=1", s));
  CHECK(!ParseStart("", s));
}

static void TestSelectAndLookup() {
  const auto t = ParseTable(kTable);
  CHECK(SelectActive(t, "level_a", State{false}).empty()); // off: nothing acts
  CHECK(SelectActive(t, "level_a", State{true}).size() ==
        3); // a1 + the two * rows
  CHECK(SelectActive(t, "level_b", State{true}).size() ==
        3); // a4 + the two * rows
  CHECK(SelectActive(t, "level_c", State{true}).size() == 2); // only the * rows
  CHECK(SceneRows(t, "level_a") == 3);

  ActiveSet set;
  set.Publish(SelectActive(t, "level_b", State{true}));
  CHECK(set.Count() == 3);
  auto e = set.Lookup(0xa2, 0x99, true);
  CHECK(e.Any() && e.pins.count == 2 && e.pins.offset[0] == 196 &&
        e.pins.offset[1] == 200 && e.pins.offset[2] == 0 && e.pins.value == 0);
  e = set.Lookup(0xa4, 0xb4, true); // ps row: its ps only
  CHECK(e.Any() && e.pins.value == 0x3f800000u);
  CHECK(!set.Lookup(0xa4, 0xb5, true).Any());
  CHECK(!set.Lookup(0xa4, 0, false)
             .Any()); // no pixel program: a row with a ps never matches
  CHECK(!set.Lookup(0xa1, 0, false).Any()); // a1 is a level_a row
  CHECK(!set.Lookup(0xa9, 0xb1, true).Any());
  set.Publish({});
  CHECK(set.Count() == 0 && !set.Lookup(0xa2, 0, false).Any());

  // The cap: more rows than kMaxRows are cut, never written past the arrays.
  Table big;
  for (uint64_t i = 1; i <= kMaxRows + 10; i++) {
    Row r;
    r.scene = "*";
    r.vs = i;
    r.pins.count = 1;
    r.pins.offset = {4u, 0u, 0u, 0u};
    big.rows.push_back(r);
  }
  const auto rows = SelectActive(big, "x", State{true});
  CHECK(rows.size() == kMaxRows);
  set.Publish(rows);
  CHECK(set.Count() == kMaxRows && set.Lookup(kMaxRows, 0, false).Any() &&
        !set.Lookup(kMaxRows + 1, 0, false).Any());
}

// The runtime half without a file: off, nothing acts.
static void TestForDraw() {
  const auto t = ParseTable(kTable);
  g_active.Publish(SelectActive(t, "level_a", State{true}));
  CHECK(Active() && ForDraw(0xa2, 0, false).pins.count == 2);
  g_active.Publish({});
  CHECK(!Active() && !ForDraw(0xa2, 0, false).Any());
  CHECK(!Enabled() && Panel().empty()); // KYTY_FOLIAGE_FILE unset in the test
}

// Static key: no word when off (every other program and the shipped lists keep
// their keys); distinct keys per offset set and per value; the offset order is
// the table's sorted order.
static void TestStaticKey() {
  ShaderVertexInputInfo base;
  std::vector<uint32_t> k0, k1, k2, k3, k4;
  BuildStageStaticKey(base, k0);
  auto one = base;
  one.cb_pin_count = 1;
  one.cb_pin_offsets[0] = 196;
  BuildStageStaticKey(one, k1);
  auto two = one;
  two.cb_pin_count = 2;
  two.cb_pin_offsets[1] = 200;
  BuildStageStaticKey(two, k2);
  auto value = two;
  value.cb_pin_value = 0x3f800000u;
  BuildStageStaticKey(value, k3);
  auto other = one;
  other.cb_pin_offsets[0] = 200;
  BuildStageStaticKey(other, k4);
  CHECK(k1.size() == k0.size() + 2 && k2.size() == k0.size() + 3);
  const std::set<std::vector<uint32_t>> all{k0, k1, k2, k3, k4};
  CHECK(all.size() == 5);
  auto stale = base; // offsets without a count: off
  stale.cb_pin_offsets[0] = 196;
  std::vector<uint32_t> k5;
  BuildStageStaticKey(stale, k5);
  CHECK(k5 == k0);
  // Stored journal bytes stop before the pin fields: a replay never revives a
  // variant.
  CHECK(ShaderStoredInputInfoSize<ShaderVertexInputInfo>() <=
        offsetof(ShaderVertexInputInfo, cb_pin_count));
}

static void TestText() {
  CHECK(Headline(State{true}) == "Foliage sway: STILL");
  CHECK(Headline(State{false}) == "Foliage sway: on");
  const auto l = PanelLine(State{false}, 7);
  CHECK(l.find("S+8") != std::string::npos &&
        l.find("7 wind programs") != std::string::npos);
  CHECK(l.size() < 120); // the panel's line buffer
}

int main() {
  TestParse();
  TestStart();
  TestSelectAndLookup();
  TestForDraw();
  TestStaticKey();
  TestText();
  std::printf("foliage_lever_tests: %d checks, %d failed\n", g_checks,
              g_failed);
  return g_failed == 0 ? 0 : 1;
}
