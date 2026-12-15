// nps5 playtest: unit tests of the live patch key (renderer/patchLiveKey.h, header only) and its
// key routing (hostKeyRoute.h). Standalone:
//   clang++ -std=c++20 -O2 -Isrc tests/PatchLiveKeyTests.cpp -o /tmp/patch_live_key_tests
// CMake target: patch_live_key_tests. SYNTHETIC data only (a fake patch table, no game).
#include "graphics/host_gpu/renderer/hostKeyRoute.h"
#include "graphics/host_gpu/renderer/patchLiveKey.h"

#include <cstdio>
#include <cstring>
#include <string>

using namespace Libs::Graphics::PatchLive;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                               \
  do {                                                                         \
    g_checks++;                                                                \
    if (!(c)) {                                                                \
      g_failed++;                                                              \
      std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                \
    }                                                                          \
  } while (0)

// A fake nps5_patches table: keys "alpha" (0), "beta" (1); flag bytes; resolved gate.
struct Fake {
  int flags[2] = {0, 0};
  bool resolved = true;
  int find(const char* k) const {
    return std::strcmp(k, "alpha") == 0 ? 0 : std::strcmp(k, "beta") == 0 ? 1 : -1;
  }
  int set(int i, int on) {
    if (!resolved || i < 0 || i > 1) return -1;
    flags[i] = on != 0;
    return flags[i];
  }
};

static Controller Make(Fake& f, const Config& c) {
  Controller k;
  k.Init(c, [&f](const char* key) { return f.find(key); }, [&f](int i) { return f.flags[i]; });
  return k;
}

int main() {
  // config parsing
  CHECK(!ParseConfig(nullptr, nullptr, nullptr).enabled);
  CHECK(!ParseConfig("", nullptr, nullptr).enabled);
  CHECK(!ParseConfig("a/b", nullptr, nullptr).enabled);
  CHECK(!ParseConfig(".hidden", nullptr, nullptr).enabled);
  CHECK(!ParseConfig("alpha", "bad;label", nullptr).enabled);
  {
    const Config c = ParseConfig("alpha", nullptr, nullptr);
    CHECK(c.enabled && c.patch == "alpha" && c.label == "alpha" && !c.invert);
    const Config d = ParseConfig("alpha", "GI", "1");
    CHECK(d.enabled && d.label == "GI" && d.invert);
    CHECK(!ParseConfig("alpha", "GI", "true").invert); // "1" exactly
  }

  // key: Shift+6 only
  CHECK(IsKeyDigit(6) && !IsKeyDigit(9));
  CHECK(ActionFor(true, true) == KeyAction::Toggle);
  CHECK(ActionFor(true, false) == KeyAction::None);
  CHECK(ActionFor(false, true) == KeyAction::None);

  // not enabled / patch missing: nothing consumed, nothing written
  {
    Fake f;
    Controller k = Make(f, Config {});
    CHECK(!k.Available());
    CHECK(!k.OnKey(true, [&f](int i, int on) { return f.set(i, on); }).consumed);
    CHECK(k.PanelLine().empty());
    Fake g;
    Controller m = Make(g, ParseConfig("nosuch", nullptr, nullptr));
    CHECK(!m.Available());
    CHECK(!m.OnKey(true, [&g](int i, int on) { return g.set(i, on); }).consumed);
    CHECK(g.flags[0] == 0 && g.flags[1] == 0);
  }

  // plain (not inverted): flag follows the feature
  {
    Fake f;
    Controller k = Make(f, ParseConfig("beta", "Thing", nullptr));
    auto set = [&f](int i, int on) { return f.set(i, on); };
    CHECK(k.Available() && k.Index() == 1 && !k.FeatureOn());
    auto r = k.OnKey(true, set);
    CHECK(r.consumed && r.changed && f.flags[1] == 1 && f.flags[0] == 0);
    CHECK(r.line1 == "Thing: ON");
    CHECK(k.FeatureOn());
    r = k.OnKey(true, set);
    CHECK(f.flags[1] == 0 && r.line1 == "Thing: OFF");
  }

  // inverted (flag ON = feature off): start from the launch word, toggle both ways
  {
    Fake f;
    f.flags[0] = 1; // launch word set the flag: feature starts OFF
    Controller k = Make(f, ParseConfig("alpha", "GI", "1"));
    auto set = [&f](int i, int on) { return f.set(i, on); };
    CHECK(!k.FeatureOn());
    CHECK(k.PanelLine().find("Shift+6") == 0 && k.PanelLine().find("GI") != std::string::npos);
    CHECK(k.PanelLine().substr(k.PanelLine().size() - 3) == "off");
    auto r = k.OnKey(true, set);
    CHECK(r.changed && f.flags[0] == 0 && k.FeatureOn() && r.line1 == "GI: ON");
    CHECK(k.PanelLine().substr(k.PanelLine().size() - 2) == "on");
    r = k.OnKey(true, set);
    CHECK(r.changed && f.flags[0] == 1 && !k.FeatureOn() && r.line1 == "GI: OFF");
    CHECK(k.LogLine().find("GI -> off") != std::string::npos);
    CHECK(k.LogLine().find("flag 1") != std::string::npos);
  }

  // key up / repeat consumed without a write; a refusing setter (not resolved) reports failure
  {
    Fake f;
    f.resolved = false;
    Controller k = Make(f, ParseConfig("alpha", "GI", "1"));
    auto set = [&f](int i, int on) { return f.set(i, on); };
    auto up = k.OnKey(false, set);
    CHECK(up.consumed && !up.changed && f.flags[0] == 0);
    auto r = k.OnKey(true, set);
    CHECK(r.consumed && r.failed && !r.changed && f.flags[0] == 0);
    f.resolved = true;
    r = k.OnKey(true, set);
    CHECK(r.changed && f.flags[0] == 1); // feature was shown ON (flag 0): toggled off = flag 1
  }

  // the launch word applying after Init: state is read live, not cached
  {
    Fake f;
    Controller k = Make(f, ParseConfig("alpha", "GI", "1"));
    CHECK(k.FeatureOn());
    f.flags[0] = 1;
    CHECK(!k.FeatureOn());
  }

  // script
  {
    auto s = ParseScript("40, 12.5,x,1.2.3,,9");
    CHECK(s.at_ms.size() == 3 && s.bad == 2);
    CHECK(s.at_ms[0] == 9000 && s.at_ms[1] == 12500 && s.at_ms[2] == 40000);
    CHECK(ParseScript("").at_ms.empty());
    std::string big;
    for (int i = 0; i < 70; i++) big += std::to_string(i) + ",";
    CHECK(ParseScript(big).at_ms.size() == 64);
  }

  // the Metal renderer refuses what it cannot hold: ON is refused with a reason, OFF always works
  {
    CHECK(RefusedOnMetal("gi_probes", false) != nullptr);
    CHECK(RefusedOnMetal("gi_probes", true) == nullptr); // texture-reuse fix on: the key works
    CHECK(RefusedOnMetal("cheat_jump", false) == nullptr && RefusedOnMetal("", false) == nullptr);
    Fake f;
    f.flags[0] = 0;
    Controller k = Make(f, ParseConfig("alpha", "GI", nullptr));
    k.SetRefuseOn(RefusedOnMetal("gi_probes", false));
    auto set = [&f](int i, int on) { return f.set(i, on); };
    auto r = k.OnKey(true, set);
    CHECK(r.consumed && r.refused && !r.changed && !r.failed);
    CHECK(f.flags[0] == 0 && r.line1 == "GI: not available" && !r.line2.empty());
    CHECK(k.PanelLine().find("not in this renderer") != std::string::npos);
    CHECK(!k.OnKey(false, set).refused); // key up
    f.flags[0] = 1; // somebody switched it on: the key still switches it off
    r = k.OnKey(true, set);
    CHECK(r.changed && !r.refused && f.flags[0] == 0);
  }

  // fix on: Shift+6 switches GI on and off
  {
    Fake f;
    f.flags[0] = 1;
    Controller k = Make(f, ParseConfig("alpha", "GI", nullptr));
    k.SetRefuseOn(RefusedOnMetal("gi_probes", true));
    auto set = [&f](int i, int on) { return f.set(i, on); };
    auto r = k.OnKey(true, set);
    CHECK(r.changed && !r.refused && f.flags[0] == 0);
    CHECK(k.PanelLine().find("not in this renderer") == std::string::npos);
  }

  // routing
  {
    using namespace Libs::Graphics::KeyRoute;
    CHECK(Route(6, false, true, false, false, false, true) == Owner::PatchLive);
    CHECK(Route(6, false, true, false, true, true, true) == Owner::PatchLive); // beats scenery
    CHECK(Route(6, false, false, false, true, false, true) == Owner::Scenery); // plain 6 unchanged
    CHECK(Route(6, false, false, false, false, false, true) == Owner::Game);
    CHECK(Route(6, false, true, false, true, false, false) == Owner::Scenery); // off = as before
    CHECK(Route(6, false, true, false, false, false, false) == Owner::Game);
    CHECK(Route(9, false, true, true, true, true, true) == Owner::Physics);
    CHECK(Route(7, false, true, true, true, true, true) == Owner::Scenery);
    CHECK(Route(-1, true, true, false, false, false, true) == Owner::Game);
    CHECK(Route(0, false, true, true, true, true, true) == Owner::Cheat);
    CHECK(Reserved(6, false, false, false, false, true));
    CHECK(!Reserved(6, false, false, false, false, false));
    CHECK(!Reserved(5, false, false, false, false, true));
  }

  std::printf("patch_live_key_tests: %d checks, %d failed\n", g_checks, g_failed);
  return g_failed == 0 ? 0 : 1;
}
