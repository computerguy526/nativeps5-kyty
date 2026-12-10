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
// Also: the static-key restore of a variant (shaderVertexAliases.h
// ShaderRestoreFoliageWords), the prewarm states (PrewarmEffects) and the
// pipeline list expansion (pipeline/foliageListExpand.h) on stand-in types.
#include "graphics/host_gpu/renderer/foliageLever.h"
#include "graphics/host_gpu/renderer/pipeline/foliageListExpand.h"
#include "graphics/shader/shaderCompiler.h"
#include "graphics/shader/shaderVertexAliases.h"

#include <algorithm>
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
// Level 2 without STILL acts as level 1 (no alias: a zero sway in the motion vectors with sway on
// would smear); with STILL it adds the aliases. Alias-only rows act only under STILL.
static void TestFastAliasNeedsStill() {
  const auto t = ParseTable(kFastTable);
  const auto f1 = SelectActive(t, "level_a", State{false, 1});
  const auto f2 = SelectActive(t, "level_a", State{false, 2});
  CHECK(f2.size() == f1.size());
  for (size_t i = 0; i < f2.size() && i < f1.size(); i++)
    CHECK(f2[i].vs == f1[i].vs && f2[i].ops == kOpNoStore && f2[i].alias.count == 0);
  ActiveSet set;
  set.Publish(f2);
  CHECK(!set.Lookup(0xc2, 0, false).Any()); // alias-only row: off without STILL
  set.Publish(SelectActive(t, "level_a", State{true, 2}));
  CHECK(set.Lookup(0xc2, 0, false).ops == kOpAlias);
  CHECK(FastName(2) != std::string(FastName(1)) &&
        std::string(FastName(2)).find("STILL") != std::string::npos);
}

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

// A variant's pins / wind ops come back from its static key (journal and list
// replay store the input info without them).
static void TestRestoreFoliageWords() {
  const auto stored_copy = [](const ShaderVertexInputInfo &v) {
    ShaderVertexInputInfo c = v; // what a replay has: no aliases, no foliage words
    c.param_alias_mask = 0;
    c.param_alias_source.fill(0);
    c.cb_pin_count = 0;
    c.cb_pin_value = 0;
    for (auto &o : c.cb_pin_offsets) o = 0;
    c.wind_ops = 0;
    c.wind_alias_count = 0;
    for (int i = 0; i < 4; i++) c.wind_alias_dst[i] = c.wind_alias_src[i] = 0;
    return c;
  };
  int variants = 0;
  for (int lds = 0; lds < 2; lds++)
    for (int ucp = 0; ucp < 2; ucp++)
      for (int alias = 0; alias < 2; alias++)
        for (int pins = 0; pins <= 4; pins += 2)
          for (int wind = 0; wind < 3; wind++) {
            ShaderVertexInputInfo v;
            v.lds_size_dwords = lds ? 64u : 0u;
            v.user_clip_planes = ucp ? 3u : 0u;
            if (alias) {
              v.param_alias_mask = 0x5u;
              v.param_alias_source[0] = 7;
              v.param_alias_source[2] = 9;
            }
            v.cb_pin_count = static_cast<uint32_t>(pins);
            for (int i = 0; i < pins; i++)
              v.cb_pin_offsets[i] = static_cast<uint16_t>(196 + 4 * i);
            v.cb_pin_value = pins ? 0x3f800000u : 0u;
            if (wind >= 1) v.wind_ops = kWindOpNoStore;
            if (wind == 2) {
              v.wind_ops |= kWindOpAlias;
              v.wind_alias_count = 2;
              v.wind_alias_dst[0] = 7;
              v.wind_alias_src[0] = 0;
              v.wind_alias_dst[1] = 8;
              v.wind_alias_src[1] = 1;
            }
            std::vector<uint32_t> key, again;
            BuildStageStaticKey(v, key);
            auto r = stored_copy(v);
            CHECK(ShaderRestoreVertexAliases(r, key));
            CHECK(ShaderRestoreFoliageWords(r, key));
            BuildStageStaticKey(r, again);
            CHECK(again == key);
            CHECK(r.cb_pin_count == v.cb_pin_count && r.wind_ops == v.wind_ops &&
                  r.wind_alias_count == v.wind_alias_count);
            variants++;
          }
  CHECK(variants == 72);
  // Malformed: a pin word whose count says 3 but the key ends: false, cleared.
  ShaderVertexInputInfo v;
  std::vector<uint32_t> key;
  BuildStageStaticKey(v, key);
  std::vector<uint32_t> bad(key.begin(), key.begin() + 8);
  bad.push_back(0x7A100000u | (3u << 16u) | 196u);
  auto r = v;
  r.cb_pin_count = 2; // stale fields are cleared
  CHECK(!ShaderRestoreFoliageWords(r, bad));
  CHECK(r.cb_pin_count == 0 && r.wind_ops == 0);
  // A wind word with alias pairs but no alias bit: false.
  std::vector<uint32_t> bad2(key.begin(), key.begin() + 8);
  bad2.push_back(0x3D1B0000u | (kWindOpNoStore << 8u) | 1u);
  bad2.push_back(0x0007u);
  CHECK(!ShaderRestoreFoliageWords(r, bad2) && r.wind_ops == 0);
  // A stock key: true, nothing set.
  CHECK(ShaderRestoreFoliageWords(r, key) && r.cb_pin_count == 0 && r.wind_ops == 0);
}

// Wind detail (steps rows, KYTY_WIND_STEPS, Shift+4): the step count goes into the two low bits
// of the pin's offset word (windSteps.h), so the stock and STILL keys stay as they were.
static const char *kStepsTable =
    "still\t*\t00000000000000d1\t-\t196,200\t3f800000\n"
    "fast\t*\t00000000000000d1\t-\tnostore\n"
    "steps\t*\t00000000000000d1\t-\t92\t80\n"
    "steps\t*\t00000000000000d2\t-\t56\n"
    "steps\tlevel_a\t00000000000000d3\t-\t92\t100\n"
    "steps\t*\t00000000000000d4\t-\t92,96\n"     // two offsets: bad
    "steps\t*\t00000000000000d4\t-\t93\n"        // not dword aligned: bad
    "steps\t*\t00000000000000d4\t-\t92\t00000001\n" // not dword aligned: bad
    "steps\t*\t00000000000000d4\t-\t92\t92\n"    // the same dword twice: bad
    "steps\t*\t00000000000000d4\t-\t92\t80,84\n" // two factors: bad
    "steps\t*\t00000000000000d4\t-\t92\t80\t1\n"; // a 7th column: bad

static void TestSteps() {
  const auto t = ParseTable(kStepsTable);
  CHECK(t.rows.size() == 5 && t.bad_lines == 6);
  CHECK(HasSteps(t) && !HasSteps(ParseTable(kTable)) && HasFast(t));
  CHECK(t.rows[2].kind == Kind::Steps && t.rows[2].pins.offset[0] == 92 &&
        t.rows[2].factor == 80 && t.rows[3].factor == 0);
  CHECK(t.rows[0].pins.value == 0x3f800000u); // a still row's value still reads
  CHECK(SceneStepsRows(t, "level_a") == 3 && SceneStepsRows(t, "level_b") == 2);
  uint32_t n = 9;
  CHECK(ParseSteps("0", n) && n == 0 && ParseSteps("2", n) && n == 2 &&
        ParseSteps("off", n) && n == kNoSway);
  CHECK(!ParseSteps("3", n) && !ParseSteps("", n) && !ParseSteps("1x", n) &&
        !ParseSteps("-1", n) && !ParseSteps("OFF", n) && n == kNoSway);
  CHECK(NextSteps(0) == 1 && NextSteps(1) == kNoSway &&
        NextSteps(kNoSway) == 0 && NextSteps(2) == 1);

  // Off (0): every state selects what the table without steps rows selects.
  Table plain = t;
  std::erase_if(plain.rows, [](const Row &r) { return r.kind == Kind::Steps; });
  for (uint32_t still = 0; still < 2; still++)
    for (uint32_t fast = 0; fast <= kFastMax; fast++) {
      const State st{still != 0, fast, 0};
      const auto a = SelectActive(t, "level_a", st);
      const auto b = SelectActive(plain, "level_a", st);
      CHECK(a.size() == b.size());
      for (const uint64_t vs : {0xd1u, 0xd2u, 0xd3u})
        CHECK(EffectOf(a, vs, 0, false) == EffectOf(b, vs, 0, false));
    }

  // On: alone, with the fast row, with STILL (its value stays), at each count.
  for (uint32_t s = 1; s <= kStepsMax; s++) {
    auto e = EffectOf(SelectActive(t, "x", State{false, 0, s}), 0xd2, 0, false);
    CHECK(e.pins.count == 1 && e.pins.offset[0] == (56u | s) && e.ops == 0);
    e = EffectOf(SelectActive(t, "x", State{false, 1, s}), 0xd1, 0, false);
    CHECK(e.pins.count == 1 && e.pins.offset[0] == (92u | s) &&
          e.ops == kOpNoStore && e.pins.value == 0);
    e = EffectOf(SelectActive(t, "x", State{true, 1, s}), 0xd1, 0, false);
    CHECK(e.pins.count == 3 && e.pins.offset[0] == (92u | s) &&
          e.pins.offset[1] == 196 && e.pins.offset[2] == 200 &&
          e.pins.value == 0x3f800000u && e.ops == kOpNoStore);
    CHECK(!EffectOf(SelectActive(t, "level_b", State{false, 0, s}), 0xd3, 0,
                    false)
               .Any()); // a level_a row
    // The published set says the same.
    ActiveSet set;
    set.Publish(SelectActive(t, "x", State{true, 1, s}));
    CHECK(set.Lookup(0xd1, 0, false) == e);
  }
  // The order of the rows does not matter.
  Table rev = t;
  std::reverse(rev.rows.begin(), rev.rows.end());
  CHECK(EffectOf(SelectActive(rev, "x", State{true, 1, 2}), 0xd1, 0, false) ==
        EffectOf(SelectActive(t, "x", State{true, 1, 2}), 0xd1, 0, false));
  // No sway: 1 step and the factor's pin (d1: 80, before the count's; d3: 100, after it); a row
  // without a factor (d2) just takes 1 step. With STILL all four pins fit.
  {
    auto e = EffectOf(SelectActive(t, "x", State{false, 1, kNoSway}), 0xd1, 0, false);
    CHECK(e.pins.count == 2 && e.pins.offset[0] == (80u | kPinFactor) &&
          e.pins.offset[1] == (92u | 1u) && e.ops == kOpNoStore);
    e = EffectOf(SelectActive(t, "level_a", State{false, 0, kNoSway}), 0xd3, 0, false);
    CHECK(e.pins.count == 2 && e.pins.offset[0] == (92u | 1u) &&
          e.pins.offset[1] == (100u | kPinFactor));
    e = EffectOf(SelectActive(t, "x", State{false, 0, kNoSway}), 0xd2, 0, false);
    CHECK(e.pins.count == 1 && e.pins.offset[0] == (56u | 1u));
    e = EffectOf(SelectActive(t, "x", State{true, 1, kNoSway}), 0xd1, 0, false);
    CHECK(e.pins.count == 4 && e.pins.offset[0] == (80u | kPinFactor) &&
          e.pins.offset[1] == (92u | 1u) && e.pins.offset[2] == 196 &&
          e.pins.offset[3] == 200 && e.pins.value == 0x3f800000u);
    ShaderVertexInputInfo v, r;
    v.cb_pin_count = e.pins.count;
    for (uint32_t i = 0; i < 4; i++)
      v.cb_pin_offsets[i] = static_cast<uint16_t>(e.pins.offset[i]);
    v.cb_pin_value = e.pins.value;
    std::vector<uint32_t> key, again;
    BuildStageStaticKey(v, key);
    CHECK(ShaderRestoreFoliageWords(r, key));
    BuildStageStaticKey(r, again);
    CHECK(again == key);
  }
  // Four still pins leave no room: STILL stays whole.
  const auto full = ParseTable("still\t*\ta1\t-\t4,8,12,16\nsteps\t*\ta1\t-\t92\n");
  CHECK(EffectOf(SelectActive(full, "x", State{true, 0, 1}), 0xa1, 0, false)
            .pins.offset[3] == 16);

  // Static key: one key per count, the stock key when off, restored by a replay.
  std::set<std::vector<uint32_t>> keys;
  for (uint32_t s = 0; s <= kPinFactor; s++) {
    ShaderVertexInputInfo v;
    if (s != 0) {
      v.cb_pin_count = 1;
      v.cb_pin_offsets[0] = static_cast<uint16_t>(92u | s);
    }
    std::vector<uint32_t> key, again;
    BuildStageStaticKey(v, key);
    CHECK(keys.insert(key).second);
    ShaderVertexInputInfo r;
    CHECK(ShaderRestoreFoliageWords(r, key));
    BuildStageStaticKey(r, again);
    CHECK(again == key);
  }

  // Prewarm: without the live key only the start state, so the default builds what it built before.
  CHECK(PrewarmSteps(t, 0, false) == std::vector<uint32_t>{0});
  CHECK(PrewarmSteps(t, 1, false) == std::vector<uint32_t>{1});
  CHECK((PrewarmSteps(t, 0, true) == std::vector<uint32_t>{0, 1, kNoSway}));
  CHECK((PrewarmSteps(t, 2, true) == std::vector<uint32_t>{2, 0, 1, kNoSway}));
  CHECK(PrewarmSteps(t, kNoSway, false) == std::vector<uint32_t>{kNoSway});
  CHECK(PrewarmSteps(plain, 2, true) == std::vector<uint32_t>{0});
  CHECK(PrewarmEffects(t, 0xd1, 0, false) == PrewarmEffects(plain, 0xd1, 0, false));
  CHECK(PrewarmEffects(t, 0xd2, 0, false).empty());
  const uint32_t one[] = {1};
  CHECK(PrewarmEffects(t, 0xd2, 0, false, one).size() == 1);
  const uint32_t live[] = {0, 1, kNoSway};
  // d2 has no factor: no sway is its 1 step variant, built once
  CHECK(PrewarmEffects(t, 0xd2, 0, false, live).size() == 1);
  // d1: (STILL off/on) x (store kept / dropped) x 3 counts, less the stock one
  CHECK(PrewarmEffects(t, 0xd1, 0, false, live).size() == 11);

  CHECK(StepsHeadline(State{false, 0, 0}) == "Wind detail: the game's");
  CHECK(StepsHeadline(State{false, 0, 1}) == "Wind detail: 1 step");
  CHECK(StepsHeadline(State{false, 0, kNoSway}) == "Wind detail: no sway");
  CHECK(StepsPanelLine(State{false, 0, 2}, 7) ==
        "S+4 wind detail 2 steps (7 programs)");
  CHECK(!StepsEnabled()); // KYTY_FOLIAGE_FILE unset in the test
}

static const char *kPrewarmTable =
    "still\t*\t00000000000000c1\t-\t196,200\n"
    "fast\t*\t00000000000000c1\t-\tnostore,1w=0x\n"
    "still\t*\t00000000000000c2\t-\t196\n"
    "still\tlevel_x\t00000000000000c3\t-\t8\n"
    "fast\t*\t00000000000000c4\t00000000000000d4\tnostore\n";

// Every state the keys reach, each effect once; EffectOf reads as Lookup does.
static void TestPrewarmEffects() {
  const auto t = ParseTable(kPrewarmTable);
  CHECK(t.rows.size() == 5 && t.bad_lines == 0);
  const auto c1 = PrewarmEffects(t, 0xc1, 0, false);
  CHECK(c1.size() == 4); // still, f1 (= f2 without STILL), still+f1, still+f2
  int pins = 0, nostore = 0, alias = 0;
  for (const auto &e : c1) {
    CHECK(e.Any());
    pins += e.pins.count != 0;
    nostore += (e.ops & kOpNoStore) != 0;
    alias += (e.ops & kOpAlias) != 0;
    CHECK((e.ops & kOpAlias) == 0 || e.pins.count != 0); // an alias variant always has STILL's pins
  }
  CHECK(pins == 3 && nostore == 3 && alias == 1);
  CHECK(PrewarmEffects(t, 0xc2, 0, false).size() == 1);
  CHECK(PrewarmEffects(t, 0xc3, 0, false).size() == 1); // its scene's row
  CHECK(PrewarmEffects(t, 0xc9, 0, false).empty());    // no row: stock only
  CHECK(PrewarmEffects(t, 0xc4, 0xd4, true).size() == 1);
  CHECK(PrewarmEffects(t, 0xc4, 0xd5, true).empty()); // another pixel program
  CHECK(PrewarmEffects(t, 0xc4, 0, false).empty());
  // EffectOf == ActiveSet::Lookup after Publish, every state and program.
  for (uint32_t still = 0; still < 2; still++)
    for (uint32_t fast = 0; fast <= kFastMax; fast++) {
      const auto rows = SelectActive(t, "level_x", State{still != 0, fast});
      ActiveSet set;
      set.Publish(rows);
      for (uint64_t vs : {0xc1ull, 0xc2ull, 0xc3ull, 0xc4ull, 0xc9ull})
        for (uint64_t ps : {0ull, 0xd4ull})
          CHECK(EffectOf(rows, vs, ps, ps != 0) == set.Lookup(vs, ps, ps != 0));
    }
}

// Stand-ins of PipelineList::File / Resolved / ShaderJournal::Source.
namespace FakeList {
struct Source {
  int kind = 0; // 0 vertex, 1 pixel
  uint64_t hash = 0;
  std::vector<uint32_t> static_state;
};
struct Shader {
  uint64_t hash = 0;
  std::vector<uint32_t> static_state;
};
struct Permutation {
  uint32_t shader = 0;
  uint32_t push_data_cursor = 0;
};
struct Stage {
  uint32_t permutation = 0;
  uint64_t bindings = 0;
};
struct Pipeline {
  std::vector<uint16_t> levels;
  std::vector<Stage> stages;
  std::vector<uint32_t> words;
};
struct File {
  std::vector<Shader> shaders;
  std::vector<Permutation> permutations;
  std::vector<Pipeline> pipelines;
};
struct Entry {
  uint32_t source = 0;
  uint32_t push_data_cursor = 0;
};
struct Resolved {
  std::vector<Source> sources;
  std::vector<bool> usable, pending;
  std::vector<Entry> entries;
  std::vector<uint32_t> entry_permutation, permutation_entry;
  std::vector<uint64_t> offsets, back_offsets;
};
} // namespace FakeList

static void TestListExpand() {
  using namespace FakeList;
  File f;
  Resolved r;
  // shaders: 0 = wind VS (hash c1), 1 = PS, 2 = plain VS (hash e1), 3 = unusable wind VS
  const auto add_shader = [&](int kind, uint64_t hash, bool usable) {
    f.shaders.push_back({hash, {static_cast<uint32_t>(hash)}});
    r.sources.push_back({kind, hash, {static_cast<uint32_t>(hash)}});
    r.usable.push_back(usable);
    r.pending.push_back(false);
    r.offsets.push_back(100 + hash);
    r.back_offsets.push_back(0);
  };
  add_shader(0, 0xc1, true);
  add_shader(1, 0xd1, true);
  add_shader(0, 0xe1, true);
  add_shader(0, 0xc1, false);
  const auto add_perm = [&](uint32_t shader, uint32_t cursor, bool usable) {
    f.permutations.push_back({shader, cursor});
    if (usable) {
      r.entries.push_back({shader, cursor});
      r.entry_permutation.push_back(static_cast<uint32_t>(f.permutations.size() - 1));
      r.permutation_entry.push_back(static_cast<uint32_t>(r.entries.size() - 1));
    } else {
      r.permutation_entry.push_back(UINT32_MAX);
    }
  };
  add_perm(0, 0, true);  // p0 wind VS
  add_perm(1, 0, true);  // p1 PS
  add_perm(2, 0, true);  // p2 plain VS
  add_perm(0, 4, true);  // p3 wind VS, another push cursor
  add_perm(3, 0, true);  // p4 unusable source
  f.pipelines.push_back({{0}, {{0, 11}, {1, 22}}, {1, 2, 3}}); // wind
  f.pipelines.push_back({{1}, {{0, 11}, {1, 22}}, {4, 5, 6}}); // wind, same VS perm
  f.pipelines.push_back({{0}, {{2, 33}, {1, 22}}, {7}});       // plain
  f.pipelines.push_back({{0}, {{3, 44}, {1, 22}}, {8}});       // wind, p3
  f.pipelines.push_back({{0}, {{4, 55}, {1, 22}}, {9}});       // unusable
  int calls = 0;
  const auto is_vertex = [](const Source &s) { return s.kind == 0; };
  const auto is_pixel = [](const Source &s) { return s.kind == 1; };
  const auto effects_for = [&](const Source &vs, const Source *ps) {
    calls++;
    std::vector<uint32_t> out;
    if (vs.hash == 0xc1 && ps != nullptr && ps->hash == 0xd1) out = {1, 2, 2, 0};
    return out; // 2 twice: one variant; 0: the stock key, skipped
  };
  const auto make_variant = [](const Source &stock, uint32_t e, Source &out) {
    out = stock;
    if (e != 0) out.static_state.push_back(0x3D1B0000u | e);
    return true;
  };
  const auto st = FoliageListExpand::ExpandListVariants(f, r, is_vertex, is_pixel,
                                                        effects_for, make_variant);
  CHECK(calls == 4); // the 4 pipelines with a usable vertex stage
  CHECK(st.pipelines_seen == 3);
  CHECK(st.sources_added == 2);       // c1 x {1, 2}
  CHECK(st.permutations_added == 4);  // {p0, p3} x 2
  CHECK(st.pipelines_added == 6);     // 3 wind pipelines x 2
  CHECK(f.shaders.size() == 6 && r.sources.size() == 6 && r.usable.size() == 6 &&
        r.pending.size() == 6 && r.offsets.size() == 6 && r.back_offsets.size() == 6);
  CHECK(f.permutations.size() == 9 && r.permutation_entry.size() == 9);
  CHECK(r.entries.size() == r.entry_permutation.size() && r.entries.size() == 9);
  CHECK(f.pipelines.size() == 11);
  for (size_t i = 5; i < f.pipelines.size(); i++) {
    const auto &p = f.pipelines[i];
    const auto vp = p.stages[0].permutation;
    CHECK(vp >= 5);
    const auto k = r.permutation_entry[vp];
    CHECK(k < r.entries.size() && r.entry_permutation[k] == vp);
    const auto s = r.entries[k].source;
    CHECK(s >= 4 && f.permutations[vp].shader == s && r.usable[s]);
    CHECK(r.sources[s].hash == 0xc1 && r.sources[s].static_state.size() == 2);
    CHECK(f.shaders[s].static_state == r.sources[s].static_state);
    CHECK(p.stages[1].permutation == 1 && p.stages[1].bindings == 22); // PS unchanged
    CHECK(p.stages[0].bindings == 11 || p.stages[0].bindings == 44);   // stock bindings
    CHECK(r.entries[k].push_data_cursor == f.permutations[vp].push_data_cursor);
  }
  CHECK(f.pipelines[5].words == f.pipelines[0].words);
  CHECK(f.pipelines[7].levels == f.pipelines[1].levels);
  // A second run adds the same again only for new (pipeline, permutation) pairs: the expanded
  // pipelines have variant vertex sources (effects_for sees no c1 stock key match change).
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
  TestFastAliasNeedsStill();
  TestFastStaticKey();
  TestFastText();
  TestRestoreFoliageWords();
  TestPrewarmEffects();
  TestSteps();
  TestListExpand();
  std::printf("foliage_lever_tests: %d checks, %d failed\n", g_checks,
              g_failed);
  return g_failed == 0 ? 0 : 1;
}
