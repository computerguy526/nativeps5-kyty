// nps5 foliage still + fast wind: unit tests of the table, the published set,
// the key state and the static-key words (renderer/foliageLever.h,
// shaderStaticKey.cpp).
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

// ---- fast wind (Shift+7): nostore / export word aliases ----
static const char *kFastTable =
    "# synthetic\n"
    "still\t*\t00000000000000c1\t-\t196,200\n"
    "fast\t*\t00000000000000c1\t-\tnostore,1w=0x,2x=0y,2y=0z\n"
    "fast\t*\t00000000000000c2\t-\t2x=0x,2y=0y,2z=0z\n" // alias only
    "fast\tlevel_a\t00000000000000c3\t-\tnostore\n"     // nostore only
    "fast\t*\t00000000000000c4\t00000000000000d4\tnostore,3x=1y\n"
    "fast\t*\t00000000000000c5\t-\tnostore,nostore\n"    // bad: twice
    "fast\t*\t00000000000000c5\t-\t1w=1w\n"              // bad: itself
    "fast\t*\t00000000000000c5\t-\t1w=0x,1w=0y\n"        // bad: dst twice
    "fast\t*\t00000000000000c5\t-\t0x=1x,0y=1y,0z=1z,0w=1w,2x=3x\n" // >4
    "fast\t*\t00000000000000c5\t-\t32x=0x\n"             // bad: param 32
    "fast\t*\t00000000000000c5\t-\t1q=0x\n"              // bad: component
    "fast\t*\t00000000000000c5\t-\tthin\n"               // bad: unknown op
    "fast\t*\t00000000000000c5\t-\t\n"                   // bad: no op
    "fast\t*\t00000000000000c5\t-\tnostore\t1\n";       // bad: 6 fields

static void TestFastParse() {
  uint8_t w = 0;
  CHECK(ParseWord("0x", w) && w == 0);
  CHECK(ParseWord("1w", w) && w == 7);
  CHECK(ParseWord("31w", w) && w == 127);
  CHECK(!ParseWord("32x", w) && !ParseWord("x", w) && !ParseWord("1", w) &&
        !ParseWord("-1x", w) && !ParseWord("100x", w));
  uint32_t ops = 0;
  Alias a;
  CHECK(ParseOps("nostore", ops, a) && ops == kOpNoStore && a.count == 0);
  CHECK(ParseOps("nostore,1w=0x,2x=0y,2y=0z", ops, a) &&
        ops == (kOpNoStore | kOpAlias) && a.count == 3 && a.dst[0] == 7 &&
        a.src[0] == 0 && a.dst[1] == 8 && a.src[1] == 1 && a.dst[2] == 9 &&
        a.src[2] == 2);
  CHECK(ParseOps("2x=0x", ops, a) && ops == kOpAlias && a.count == 1);
  CHECK(!ParseOps("", ops, a) && !ParseOps("nostore,", ops, a));

  const auto t = ParseTable(kFastTable);
  CHECK(t.rows.size() == 5);
  CHECK(t.bad_lines == 9);
  CHECK(t.rows[0].kind == Kind::Still && t.rows[0].pins.count == 2);
  CHECK(t.rows[1].kind == Kind::Fast && t.rows[1].vs == 0xc1 &&
        t.rows[1].ops == (kOpNoStore | kOpAlias) && t.rows[1].alias.count == 3);
  CHECK(t.rows[2].ops == kOpAlias && t.rows[3].ops == kOpNoStore &&
        t.rows[3].scene == "level_a");
  CHECK(t.rows[4].has_ps && t.rows[4].ps == 0xd4 && t.rows[4].alias.dst[0] == 12 &&
        t.rows[4].alias.src[0] == 5);
  CHECK(HasFast(t) && !HasFast(ParseTable(kTable)));
}

static void TestFastStart() {
  State s;
  CHECK(ParseStart("fast=2", s) && s.fast == 2 && !s.still);
  CHECK(ParseStart("still=1,fast=1", s) && s.still && s.fast == 1);
  CHECK(ParseStart("fast=0,still=0", s) && !s.still && s.fast == 0);
  State keep{true, 1};
  CHECK(!ParseStart("fast=3", keep) && keep.still && keep.fast == 1); // unchanged
  CHECK(!ParseStart("fast=1,fast=2", keep) && !ParseStart("still=1,", keep) &&
        !ParseStart("fast=", keep) && !ParseStart("fast=12", keep));
  CHECK(OpsAtLevel(kOpNoStore | kOpAlias, 0) == 0);
  CHECK(OpsAtLevel(kOpNoStore | kOpAlias, 1) == kOpNoStore);
  CHECK(OpsAtLevel(kOpAlias, 1) == 0); // alias rows wait for level 2
  CHECK(OpsAtLevel(kOpNoStore | kOpAlias, 2) == (kOpNoStore | kOpAlias));
}

static void TestFastSelect() {
  const auto t = ParseTable(kFastTable);
  CHECK(SelectActive(t, "level_a", State{false, 0}).empty());
  // STILL only: the still row, no ops.
  auto r = SelectActive(t, "level_a", State{true, 0});
  CHECK(r.size() == 1 && r[0].vs == 0xc1 && r[0].pins.count == 2 && r[0].ops == 0);
  // level 1: nostore rows only (c1, c3 in level_a, c4), alias masked off.
  r = SelectActive(t, "level_a", State{false, 1});
  CHECK(r.size() == 3);
  for (const auto &x : r)
    CHECK(x.ops == kOpNoStore && x.alias.count == 0 && x.pins.count == 0);
  CHECK(SelectActive(t, "level_b", State{false, 1}).size() == 2); // no c3
  // level 2 + STILL: c1 still + fast merge into ONE entry with both.
  r = SelectActive(t, "level_a", State{true, 2});
  CHECK(r.size() == 4);
  CHECK(r[0].vs == 0xc1 && r[0].pins.count == 2 &&
        r[0].ops == (kOpNoStore | kOpAlias) && r[0].alias.count == 3);
  CHECK(SceneRows(t, "level_a") == 1 && SceneFastRows(t, "level_a") == 4 &&
        SceneFastRows(t, "level_b") == 3);

  ActiveSet set;
  set.Publish(SelectActive(t, "level_a", State{true, 2}));
  auto e = set.Lookup(0xc1, 0x1, true);
  CHECK(e.Any() && e.pins.count == 2 && e.ops == (kOpNoStore | kOpAlias) &&
        e.alias.count == 3 && e.alias.dst[2] == 9 && e.alias.src[2] == 2);
  e = set.Lookup(0xc2, 0, false);
  CHECK(e.ops == kOpAlias && e.pins.count == 0 && e.alias.count == 3);
  CHECK(!set.Lookup(0xc4, 0xd5, true).Any() && set.Lookup(0xc4, 0xd4, true).Any());
  set.Publish(SelectActive(t, "level_a", State{false, 1}));
  e = set.Lookup(0xc1, 0, false);
  CHECK(e.ops == kOpNoStore && e.alias.count == 0 && e.pins.count == 0);
  CHECK(!set.Lookup(0xc2, 0, false).Any()); // alias-only row: off at level 1
}

// Static key words of the fast variants: none when off, distinct per op set
// and per alias, alias words only with the alias bit.
static void TestFastStaticKey() {
  ShaderVertexInputInfo base;
  std::vector<uint32_t> k0, k1, k2, k3, k4, k5;
  BuildStageStaticKey(base, k0);
  auto ns = base;
  ns.wind_ops = kWindOpNoStore;
  BuildStageStaticKey(ns, k1);
  auto al = ns;
  al.wind_ops = kWindOpNoStore | kWindOpAlias;
  al.wind_alias_count = 3;
  al.wind_alias_dst[0] = 7;
  al.wind_alias_dst[1] = 8;
  al.wind_alias_dst[2] = 9;
  al.wind_alias_src[1] = 1;
  al.wind_alias_src[2] = 2;
  BuildStageStaticKey(al, k2);
  auto al2 = al;
  al2.wind_alias_src[2] = 3;
  BuildStageStaticKey(al2, k3);
  auto stale = ns; // alias words without the alias bit: not in the key
  stale.wind_alias_count = 2;
  stale.wind_alias_dst[0] = 5;
  BuildStageStaticKey(stale, k4);
  auto pinned = al; // still + fast together
  pinned.cb_pin_count = 1;
  pinned.cb_pin_offsets[0] = 196;
  BuildStageStaticKey(pinned, k5);
  CHECK(k1.size() == k0.size() + 1 && k2.size() == k0.size() + 4);
  CHECK(k4 == k1);
  const std::set<std::vector<uint32_t>> all{k0, k1, k2, k3, k5};
  CHECK(all.size() == 5);
  CHECK(ShaderStoredInputInfoSize<ShaderVertexInputInfo>() <=
        offsetof(ShaderVertexInputInfo, wind_ops));
  CHECK(kWindOpNoStore == kOpNoStore && kWindOpAlias == kOpAlias);
}

static void TestFastText() {
  CHECK(FastHeadline(State{false, 0}) == "Foliage wind cost: off");
  CHECK(FastHeadline(State{false, 1}).find("no feedback store") != std::string::npos);
  CHECK(FastHeadline(State{false, 2}).find("prev pose") != std::string::npos);
  const auto l = FastPanelLine(State{true, 2}, 11);
  CHECK(l.find("S+7") != std::string::npos && l.find("11 programs") != std::string::npos);
  CHECK(l.size() < 120);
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
  TestFastParse();
  TestFastStart();
  TestFastSelect();
  TestFastStaticKey();
  TestFastText();
  std::printf("foliage_lever_tests: %d checks, %d failed\n", g_checks,
              g_failed);
  return g_failed == 0 ? 0 : 1;
}
