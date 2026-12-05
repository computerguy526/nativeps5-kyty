// Cheat keys (opt-in): unit tests of the pure model (renderer/cheatKeys.h). Standalone:
//   clang++ -std=c++20 -O2 -Isrc tests/CheatKeysTests.cpp -o /tmp/cheat_keys_tests && /tmp/cheat_keys_tests
// CMake target: cheat_keys_tests. SYNTHETIC patch tables only.
#include "graphics/host_gpu/renderer/cheatKeys.h"
#include "graphics/host_gpu/renderer/physLiveKey.h"
#include "graphics/host_gpu/renderer/sceneSkip.h"

#include <cstdio>
#include <cstring>
#include <string>

using namespace Libs::Graphics::CheatKeys;
using Libs::Graphics::SceneSkip::PanelKind;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                   \
	do {                                                                                           \
		g_checks++;                                                                                \
		if (!(c)) {                                                                                \
			g_failed++;                                                                            \
			std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                              \
		}                                                                                          \
	} while (0)

// A fake patch table: index -> key, value (what the recompiler runtime would hold).
struct Fake {
	const char* keys[4] = {"fast_lighting", "cheat_jump", "other", "cheat_godmode"};
	int         val[4]  = {1, 0, 0, 0};
	bool        resolved = true;
	int  Find(const char* k) const {
		for (int i = 0; i < 4; i++) if (std::strcmp(keys[i], k) == 0) return i;
		return -1;
	}
	int Set(int i, int on) {
		if (!resolved || i < 0 || i >= 4) return -1;
		val[i] = on != 0;
		return val[i];
	}
};

static Controller Make(Fake& f, bool gate) {
	Controller c;
	c.Init(gate, [&f](const char* k) { return f.Find(k); }, [&f](int i) { return f.val[i]; });
	return c;
}

static void TestKeys() {
	CHECK(KeyFromInput(0, false) == Key::Jump);
	CHECK(KeyFromInput(-1, true) == Key::God);
	CHECK(KeyFromInput(5, false) == Key::None && KeyFromInput(-1, false) == Key::None && KeyFromInput(9, false) == Key::None);
	CHECK(KeyFromInput(0, true) == Key::God); // minus wins
}

// A launch word (NPS5_ASTRO_CHEAT_JUMP=1) applies when the patches resolve, which can be after
// the keys were set up: the panel and the next press follow the patch's value now.
static void TestValueSetAfterInit() {
	Fake f;
	f.resolved = false;
	auto c     = Make(f, true);
	CHECK(c.Enabled() && !c.At(0).on);
	f.val[1]   = 1; // resolve: the launch word turned infinite jumps on
	f.resolved = true;
	auto p     = c.MakePanel();
	CHECK(p.size() == 3 && p[1].text.find("ON") != std::string::npos && p[1].kind == PanelKind::On);
	auto r = c.OnKey(Key::Jump, true, [&](int i, int on) { return f.Set(i, on); });
	CHECK(r.changed && f.val[1] == 0 && r.line1 == "Infinite jumps: OFF");
	CHECK(c.MakePanel()[1].text.find("OFF") != std::string::npos);
	r = c.OnKey(Key::Jump, true, [&](int i, int on) { return f.Set(i, on); });
	CHECK(r.changed && f.val[1] == 1 && r.line1 == "Infinite jumps: ON");
}

static void TestGate() {
	Fake f;
	auto off = Make(f, false);
	CHECK(!off.Enabled());
	auto r = off.OnKey(Key::Jump, true, [&](int i, int on) { return f.Set(i, on); });
	CHECK(!r.consumed && f.val[1] == 0); // the key reaches the game
	CHECK(off.MakePanel().empty());
	// a binary without the patch points: gate on, keys not found -> still off
	struct None { int Find(const char*) { return -1; } } n;
	Controller c;
	c.Init(true, [&](const char* k) { return n.Find(k); }, [](int) { return 0; });
	CHECK(!c.Enabled());
	CHECK(!c.OnKey(Key::God, true, [](int, int) { return 1; }).consumed);
	// only one of the two present -> off
	Fake g;
	g.keys[3] = "x";
	CHECK(!Make(g, true).Enabled());
}

static void TestToggle() {
	Fake f;
	auto c = Make(f, true);
	CHECK(c.Enabled());
	auto set = [&](int i, int on) { return f.Set(i, on); };
	auto r = c.OnKey(Key::Jump, true, set);
	CHECK(r.consumed && r.changed && f.val[1] == 1 && f.val[3] == 0 && f.val[0] == 1 && f.val[2] == 0);
	CHECK(r.line1 == "Infinite jumps: ON");
	r = c.OnKey(Key::Jump, true, set);
	CHECK(f.val[1] == 0 && r.line1 == "Infinite jumps: OFF");
	r = c.OnKey(Key::God, true, set);
	CHECK(f.val[3] == 1 && f.val[1] == 0 && r.line1 == "Invincible: ON");
	// release and nothing else: consumed, no change
	r = c.OnKey(Key::God, false, set);
	CHECK(r.consumed && !r.changed && f.val[3] == 1);
	CHECK(!c.OnKey(Key::None, true, set).consumed);
}

static void TestInitialAndFailure() {
	Fake f;
	f.val[1] = 1; // set by env at launch
	auto c = Make(f, true);
	CHECK(c.At(0).on && !c.At(1).on);
	auto lines = c.MakePanel();
	CHECK(lines.size() == 3 && lines[0].text == "Cheats");
	CHECK(lines[1].text.find("0  Infinite jumps") == 0 && lines[1].text.find("ON") != std::string::npos && lines[1].kind == PanelKind::On);
	CHECK(lines[2].text.find("-  Invincible") == 0 && lines[2].text.find("OFF") != std::string::npos && lines[2].kind == PanelKind::Off);
	f.resolved = false; // the game has not started: the setter refuses
	auto r = c.OnKey(Key::God, true, [&](int i, int on) { return f.Set(i, on); });
	CHECK(r.consumed && r.failed && !r.changed && !c.At(1).on && f.val[3] == 0);
	// two presses toggle on a failure-free table and the panel follows
	f.resolved = true;
	c.OnKey(Key::God, true, [&](int i, int on) { return f.Set(i, on); });
	CHECK(c.MakePanel()[2].kind == PanelKind::On);
}

static void TestScript() {
	const auto s = ParseKeyScript(" 40:0, 12.5:-,90:J,91:g, bad, 3:7, :0, 1.2.3:0, x:0, 5:");
	CHECK(s.keys.size() == 4 && s.bad == 6);
	CHECK(s.keys[0].at_ms == 12500 && s.keys[0].key == Key::God);
	CHECK(s.keys[1].at_ms == 40000 && s.keys[1].key == Key::Jump);
	CHECK(s.keys[2].at_ms == 90000 && s.keys[2].key == Key::Jump && s.keys[3].key == Key::God);
	CHECK(ParseKeyScript("").keys.empty() && ParseKeyScript("").bad == 0);
	std::string many;
	for (int i = 0; i < 70; i++) many += "1:0,";
	const auto m = ParseKeyScript(many);
	CHECK(m.keys.size() == 64 && m.bad == 6);
	// equal times keep their order (stable)
	const auto e = ParseKeyScript("5:-,5:0");
	CHECK(e.keys.size() == 2 && e.keys[0].key == Key::God && e.keys[1].key == Key::Jump);
}

// Combined playtest build (cheats + live physics key, 2026-12-04): no digit or minus is claimed by
// two features: cheats 0 and -, physics Shift+9 (plain 9 stays scenery 9), scenery 4..8 keep theirs.
void TestNoClash() {
	using Libs::Graphics::CheatKeys::KeyFromInput;
	for (int d = -1; d <= 9; d++) {
		const bool cheat = KeyFromInput(d, false) != Key::None;
		const bool phys  = Libs::Graphics::PhysLive::IsKeyDigit(d);
		CHECK(!(cheat && phys));
		if (d >= 4 && d <= 8) CHECK(!phys && !cheat && Libs::Graphics::SceneSkip::KeyFromDigit(d) != Libs::Graphics::SceneSkip::Key::None);
	}
	CHECK(KeyFromInput(0, false) == Key::Jump && KeyFromInput(-1, true) == Key::God);
	CHECK(!Libs::Graphics::PhysLive::IsKeyDigit(0) && Libs::Graphics::PhysLive::IsKeyDigit(9));
	CHECK(Libs::Graphics::PhysLive::ActionFor(Libs::Graphics::PhysLive::IsKeyDigit(0), true) == Libs::Graphics::PhysLive::KeyAction::None); // Shift+0 is not physics any more
}

int main() {
	TestNoClash();
	TestScript();
	TestKeys();
	TestGate();
	TestValueSetAfterInit();
	TestToggle();
	TestInitialAndFailure();
	std::printf("cheat_keys_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
