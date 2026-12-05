// nps5 playtest: unit tests of the live physics mode key
// (renderer/physLiveKey.h, header only). Standalone:
//   clang++ -std=c++20 -O2 -Isrc tests/PhysLiveKeyTests.cpp -o
//   /tmp/phys_live_key_tests && /tmp/phys_live_key_tests
// CMake target: phys_live_key_tests. SYNTHETIC data only.
#include "graphics/host_gpu/renderer/hostKeyRoute.h"
#include "graphics/host_gpu/renderer/physLiveKey.h"

#include <cstdio>
#include <string>

using namespace Libs::Graphics::PhysLive;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                               \
  do {                                                                         \
    g_checks++;                                                                \
    if (!(c)) {                                                                \
      g_failed++;                                                              \
      std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                \
    }                                                                          \
  } while (0)

int main() {
  // cycle order clamp > split > clamp-noobj > off > clamp
  CHECK(Next(Mode::Clamp) == Mode::Split);
  CHECK(Next(Mode::Split) == Mode::ClampNoObj);
  CHECK(Next(Mode::ClampNoObj) == Mode::Off);
  CHECK(Next(Mode::Off) == Mode::Clamp);
  CHECK(std::string(ModeName(Mode::ClampNoObj)) == "clamp-noobj");

  // start mode from the launch switches
  CHECK(StartMode("1", "all", nullptr, nullptr) ==
        Mode::Clamp); // the 01.019 profile
  CHECK(StartMode("1", nullptr, nullptr, nullptr) == Mode::ClampNoObj);
  CHECK(StartMode("1", "", nullptr, nullptr) == Mode::ClampNoObj);
  CHECK(StartMode(nullptr, "all", nullptr, nullptr) ==
        Mode::Split); // runtime default: split
  CHECK(StartMode("0", "all", nullptr, nullptr) == Mode::Split);
  CHECK(StartMode("1", "all", "0", nullptr) == Mode::Off);
  CHECK(StartMode("1", "all", nullptr, "0") == Mode::Off);
  CHECK(StartMode("1", "all", "1", "1") == Mode::Clamp);
  // "0" selects no object slot (the runtime's nps5_ps_dtclamp_select): not
  // the clamp-with-objects mode
  CHECK(StartMode("1", "0", nullptr, nullptr) == Mode::ClampNoObj);

  // state file text (what the runtime's nps5_pl_parse reads)
  CHECK(StateText(3, Mode::Split, 1234) == "seq=3\nmode=split\npid=1234\n");
  CHECK(StateText(0, Mode::Clamp, 7) == "seq=0\nmode=clamp\npid=7\n");

  // path: explicit file wins; default in TMPDIR (with or without a trailing
  // slash) or /tmp
  CHECK(StatePath("/x/s", "/t", 5) == "/x/s");
  CHECK(StatePath("", "/t/", 5) == "/t/nps5_physlive_5");
  CHECK(StatePath(nullptr, "/t", 5) == "/t/nps5_physlive_5");
  CHECK(StatePath(nullptr, nullptr, 5) == "/tmp/nps5_physlive_5");
  CHECK(StatePath(nullptr, "", 5) == "/tmp/nps5_physlive_5");

  // key: Shift+9 only (USER 2026-12-05); every press cycles, there is no
  // show-only key
  CHECK(ActionFor(false, false) == KeyAction::None);
  CHECK(ActionFor(false, true) == KeyAction::None);
  CHECK(ActionFor(true, false) == KeyAction::None); // plain 9: not physics
  CHECK(ActionFor(true, true) == KeyAction::Cycle); // Shift+9

  // the digit is 9, never 0 or - (the cheat keys); the label says Shift+9
  CHECK(kKeyDigit == 9 && IsKeyDigit(9) && !IsKeyDigit(0) && !IsKeyDigit(-1));
  CHECK(std::string(kKeyLabel) == "Shift+9");
  CHECK(ActionFor(IsKeyDigit(9), false) == KeyAction::None);
  CHECK(ActionFor(IsKeyDigit(9), true) == KeyAction::Cycle);
  CHECK(ActionFor(IsKeyDigit(0), false) == KeyAction::None && ActionFor(IsKeyDigit(0), true) == KeyAction::None);
  {
    Controller k;
    k.Init(Mode::Clamp);
    CHECK(k.PanelLine().find("Shift+9 cycles") != std::string::npos &&
          k.PanelLine().find("shows") == std::string::npos &&
          k.PanelLine().find(" 0 ") == std::string::npos);
  }

  // the switch
  CHECK(EnvIsOne("1") && !EnvIsOne("0") && !EnvIsOne("11") && !EnvIsOne("") &&
        !EnvIsOne(nullptr));

  // controller: seq increases per press, four presses come back to the start
  Controller c;
  c.Init(Mode::Clamp);
  CHECK(c.Seq() == 0 && c.Current() == Mode::Clamp);
  CHECK(c.Cycle() == Mode::Split && c.Seq() == 1);
  CHECK(c.Headline() == "Physics: split");
  CHECK(c.PanelLine().find("Shift+9  physics") == 0 &&
        c.PanelLine().find("split") != std::string::npos);
  CHECK(c.LogLine("/t/f") ==
        "[physkey] key Shift+9: seq 1 -> split (state file /t/f)");
  c.Cycle();
  c.Cycle();
  CHECK(c.Current() == Mode::Off && c.Line2() == "stock dt");
  CHECK(c.Cycle() == Mode::Clamp && c.Seq() == 4);
  c.Init(Mode::Off);
  CHECK(c.Cycle() == Mode::Clamp && c.Seq() == 1);

  // object-only titles (NPS5_PHYS_LIVE_OBJONLY=1, PPSA01325): clamp <-> off
  {
    CHECK(NextObjOnly(Mode::Clamp) == Mode::Off);
    CHECK(NextObjOnly(Mode::Off) == Mode::Clamp);
    CHECK(NextObjOnly(Mode::Split) == Mode::Clamp);
    CHECK(StartModeObjOnly("bigleafplant,acf7910,a248920"));
    CHECK(!StartModeObjOnly("0"));
    CHECK(!StartModeObjOnly(""));
    CHECK(!StartModeObjOnly(nullptr));
    Controller c;
    c.Init(Mode::Clamp, true);
    CHECK(c.ObjOnly() && c.Current() == Mode::Clamp && c.Seq() == 0);
    CHECK(c.Cycle() == Mode::Off && c.Seq() == 1);
    CHECK(c.Line2() == "object dt clamps off (stock dt)");
    CHECK(c.PanelLine().find("Shift+9  physics    off") == 0);
    CHECK(c.Cycle() == Mode::Clamp && c.Seq() == 2);
    CHECK(c.PanelLine().find("object dt clamps on") != std::string::npos);
    Controller d;
    d.Init(Mode::Split, true); // a world mode is not offered: starts off
    CHECK(d.Current() == Mode::Off);
    Controller e;
    e.Init(Mode::Clamp); // default: the four-mode cycle as before
    CHECK(!e.ObjOnly() && e.Cycle() == Mode::Split);
  }
  {
    // key routing (hostKeyRoute.h, USER 2026-12-05): physics = Shift+9 only; plain 9 = scenery
    // ("other") or the game; cheats 0 / minus; scenery 4-9
    using Libs::Graphics::KeyRoute::Owner;
    using Libs::Graphics::KeyRoute::Reserved;
    using Libs::Graphics::KeyRoute::Route;
    // everything off: every key reaches the game, with or without Shift
    for (int sh = 0; sh <= 1; sh++) {
      for (int d = -1; d <= 9; d++)
        CHECK(Route(d, false, sh, false, false, false) == Owner::Game);
      CHECK(Route(-1, true, sh, false, false, false) == Owner::Game);
    }
    // scenery keys only: 4-9 scenery (9 = other) with or without Shift, 0-3 and minus the game
    for (int sh = 0; sh <= 1; sh++) {
      for (int d = 4; d <= 9; d++)
        CHECK(Route(d, false, sh, false, true, false) == Owner::Scenery);
      for (int d = 0; d <= 3; d++)
        CHECK(Route(d, false, sh, false, true, false) == Owner::Game);
      CHECK(Route(-1, true, sh, false, true, false) == Owner::Game);
    }
    // plain 9 NEVER toggles physics: with every switch combination it is scenery or the game
    for (int ph = 0; ph <= 1; ph++)
      for (int sc = 0; sc <= 1; sc++)
        for (int ch = 0; ch <= 1; ch++) {
          const Owner o = Route(9, false, false, ph, sc, ch);
          CHECK(o != Owner::Physics);
          CHECK(o == (sc ? Owner::Scenery : Owner::Game));
        }
    // Shift+9 NEVER changes scenery while the physics key is on: it is the physics key
    for (int sc = 0; sc <= 1; sc++)
      for (int ch = 0; ch <= 1; ch++) {
        CHECK(Route(9, false, true, true, sc, ch) == Owner::Physics);
        CHECK(Route(9, false, true, true, sc, ch) != Owner::Scenery);
      }
    // physics key AND scenery keys: 4-8 stay scenery with or without Shift, plain 9 scenery
    for (int sh = 0; sh <= 1; sh++)
      for (int d = 4; d <= 8; d++)
        CHECK(Route(d, false, sh, true, true, true) == Owner::Scenery);
    // physics key alone (no scenery keys): Shift+9 physics, every other key the game
    CHECK(Route(9, false, true, true, false, false) == Owner::Physics);
    CHECK(Route(9, false, false, true, false, false) == Owner::Game);
    for (int sh = 0; sh <= 1; sh++)
      for (int d = 0; d <= 8; d++)
        CHECK(Route(d, false, sh, true, false, false) == Owner::Game);
    // cheats need the scenery keys (panel + toast host) and are 0 / minus only
    CHECK(Route(0, false, false, false, true, true) == Owner::Cheat);
    CHECK(Route(-1, true, false, false, true, true) == Owner::Cheat);
    CHECK(Route(0, false, false, true, true, true) == Owner::Cheat);
    CHECK(Route(-1, true, false, true, true, true) == Owner::Cheat);
    CHECK(Route(0, false, true, true, true, true) == Owner::Cheat);
    CHECK(Route(0, false, false, false, false, true) == Owner::Game);
    // the physics key never takes 0 or minus (the cheat keys)
    for (int sh = 0; sh <= 1; sh++) {
      CHECK(Route(0, false, sh, true, false, false) == Owner::Game);
      CHECK(Route(-1, true, sh, true, false, false) == Owner::Game);
    }
    // the physics digit is the one physLiveKey.h names
    CHECK(Route(kKeyDigit, false, true, true, true, true) == Owner::Physics);
    // pad bindings: a binding has no modifier, so 9 is reserved whenever Shift+9 or 9 is taken
    CHECK(Reserved(9, false, true, false, false));  // Shift+9 is the physics key
    CHECK(Reserved(9, false, false, true, false));  // scenery 9
    CHECK(!Reserved(9, false, false, false, false));
    CHECK(!Reserved(8, false, true, false, false));
  }
  {
    // keyboard-pad bindings (hostInput.cpp): reserved exactly when the router
    // gives the key to an opt-in set
    using Libs::Graphics::KeyRoute::Reserved;
    for (int d = -1; d <= 9; d++)
      for (int m = 0; m <= 1; m++)
        CHECK(!Reserved(d, m != 0, false, false, false));
    // NPS5_CHEAT_KEYS=1 without KYTY_SCENE_KEYS: the cheat keys are off, so a
    // binding on 0 / minus stays (the router hands them to the game)
    CHECK(!Reserved(0, false, false, false, true));
    CHECK(!Reserved(-1, true, false, false, true));
    CHECK(Reserved(0, false, false, true, true));
    CHECK(Reserved(-1, true, false, true, true));
    // scenery keys 4-9 only, 1-3 stay the keyboard-pad cycles
    for (int d = 1; d <= 3; d++)
      CHECK(!Reserved(d, false, true, true, true));
    for (int d = 4; d <= 9; d++)
      CHECK(Reserved(d, false, false, true, false));
    CHECK(!Reserved(0, false, false, true, false));
    // physics key alone: 9 only
    CHECK(Reserved(9, false, true, false, false));
    CHECK(!Reserved(8, false, true, false, false));
    CHECK(!Reserved(0, false, true, false, false));
  }
  std::printf("phys_live_key_tests: %d checks, %d failed\n", g_checks,
              g_failed);
  return g_failed == 0 ? 0 : 1;
}
