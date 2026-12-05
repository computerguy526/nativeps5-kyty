// nps5 foliage levers: unit tests of the thin / still table, the instance remap, the published
// set, the key cycle and the static-key words (renderer/foliageLever.h, shaderStaticKey.cpp).
// SYNTHETIC data only: invented scene names, program hashes and offsets. Standalone:
//   clang++ -std=c++20 -O2 -Isrc tests/FoliageLeverTests.cpp src/graphics/host_gpu/renderer/foliageLever.cpp \
//     src/graphics/shader/shaderStaticKey.cpp -o /tmp/foliage_lever_tests && /tmp/foliage_lever_tests
// CMake target: foliage_lever_tests.
#include "graphics/host_gpu/renderer/foliageLever.h"
#include "graphics/shader/shaderCompiler.h"

#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

using namespace Libs::Graphics;
using namespace Libs::Graphics::FoliageLever;

// The two assert handlers BuildStageStaticKey links against (the test links no common library).
namespace Common {
int DbgExitIfHandler(const char* expression, const char* file, int line) {
	std::printf("EXIT_IF %s at %s:%d\n", expression, file, line);
	return 0;
}
void DbgExit(int code) {
	std::exit(code);
}
} // namespace Common

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                   \
	do {                                                                                           \
		g_checks++;                                                                                \
		if (!(c)) {                                                                                \
			g_failed++;                                                                            \
			std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                              \
		}                                                                                          \
	} while (0)

static const char* kTable = "# synthetic\n"
                            "thin\tlevel_a\t00000000000000a1\t00000000000000b1\n"
                            "thin\tlevel_a\t00000000000000a2\t-\n"
                            "thin\t*\t00000000000000a3\t00000000000000b3\n"
                            "still\tlevel_a\t00000000000000a1\t-\t196\n"
                            "still\tlevel_b\t00000000000000a4\t00000000000000b4\t64\t3f800000\n"
                            "thin\tlevel_a\t0\t-\n"                        // vs 0: bad
                            "still\tlevel_a\t00000000000000a5\t-\t198\n"   // not dword aligned: bad
                            "still\tlevel_a\t00000000000000a5\t-\t8\tzz\n" // bad value
                            "thin\tbad name!\t00000000000000a6\t-\n"       // bad scene
                            "fold\tlevel_a\t00000000000000a7\t-\n";        // unknown kind

static void TestParse() {
	const auto t = ParseTable(kTable);
	CHECK(t.rows.size() == 5);
	CHECK(t.bad_lines == 5);
	CHECK(t.rows[0].kind == Kind::Thin && t.rows[0].vs == 0xa1 && t.rows[0].has_ps && t.rows[0].ps == 0xb1);
	CHECK(t.rows[1].kind == Kind::Thin && !t.rows[1].has_ps);
	CHECK(t.rows[2].scene == "*");
	CHECK(t.rows[3].kind == Kind::Still && t.rows[3].offset == 196 && t.rows[3].value == 0);
	CHECK(t.rows[4].offset == 64 && t.rows[4].value == 0x3f800000u);
	CHECK(ParseTable("").rows.empty());
	CHECK(ParseTable("thin\tx\t0x00a1\t-\r\n").rows.size() == 1); // 0x prefix, CR
}

static void TestStart() {
	State s;
	CHECK(ParseStart("thin=2,still=1", s) && s.stride == 2 && s.still);
	CHECK(ParseStart("still=0", s) && s.stride == 0 && !s.still);
	CHECK(ParseStart("thin=1", s) && s.stride == 0);
	CHECK(!ParseStart("thin=17", s));
	CHECK(!ParseStart("still=2", s));
	CHECK(!ParseStart("wind=1", s));
	CHECK(!ParseStart("", s));
	CHECK(NextStride(0) == 2 && NextStride(2) == 4 && NextStride(4) == 0);
	CHECK(NextStride(3) == 0); // off the cycle (a start value) -> off
}

// The remap is exact: the host instances 0..ThinnedCount-1 run exactly the guest instances i < n
// with i % s == 0 (none past the end, none twice), and stride 1 / 0 changes nothing.
static void TestRemap() {
	for (uint32_t s = 0; s <= 8; s++) {
		for (uint32_t n = 0; n <= 70; n++) {
			std::set<uint32_t> want, got;
			for (uint32_t i = 0; i < n; i++)
				if (s <= 1 || i % s == 0) want.insert(i);
			const auto m  = ThinnedCount(n, s);
			bool       ok = true;
			for (uint32_t k = 0; k < m; k++) {
				const auto g = GuestInstance(k, s);
				ok           = ok && g < n && got.insert(g).second;
			}
			CHECK(ok);
			CHECK(got == want);
		}
	}
	CHECK(ThinnedCount(64, 2) == 32 && ThinnedCount(64, 4) == 16 && ThinnedCount(1, 4) == 1);
	CHECK(ThinnedCount(13, 4) == 4 && GuestInstance(3, 4) == 12);
}

static void TestSelectAndLookup() {
	const auto t = ParseTable(kTable);
	CHECK(SelectActive(t, "level_a", State {0, false}).empty());
	CHECK(SelectActive(t, "level_a", State {2, false}).size() == 3); // two level_a + the * row
	CHECK(SelectActive(t, "level_a", State {0, true}).size() == 1);
	CHECK(SelectActive(t, "level_a", State {2, true}).size() == 4);
	CHECK(SelectActive(t, "level_c", State {4, true}).size() == 1); // only the * row

	ActiveSet set;
	set.Publish(SelectActive(t, "level_a", State {4, true}), 4);
	CHECK(set.Count() == 4);
	auto e = set.Lookup(0xa1, 0xb1, true); // thin + still rows of a1
	CHECK(e.stride == 4 && e.pin && e.offset == 196 && e.value == 0);
	e = set.Lookup(0xa1, 0xb9, true); // thin row needs ps b1; the still row takes any ps
	CHECK(e.stride == 0 && e.pin);
	e = set.Lookup(0xa1, 0, false); // no pixel program: a row with a ps never matches
	CHECK(e.stride == 0 && e.pin);
	e = set.Lookup(0xa2, 0x1234, true);
	CHECK(e.stride == 4 && !e.pin);
	CHECK(!set.Lookup(0xa9, 0xb1, true).Any());
	set.Publish(SelectActive(t, "level_a", State {0, true}), 0);
	CHECK(set.Lookup(0xa1, 0xb1, true) == (Effect {0, true, 196, 0}));
	set.Publish({}, 0);
	CHECK(set.Count() == 0 && !set.Lookup(0xa1, 0xb1, true).Any());
}

// The runtime half: thinning only inside a direct-draw scope; the pin also outside it.
static void TestForDraw() {
	const auto t = ParseTable(kTable);
	g_active.Publish(SelectActive(t, "level_a", State {2, true}), 2);
	CHECK(ForDraw(0xa1, 0xb1, true).stride == 0); // not a direct draw
	CHECK(ForDraw(0xa1, 0xb1, true).pin);
	{
		DirectDrawScope direct(true);
		CHECK(ForDraw(0xa1, 0xb1, true).stride == 2);
		{
			DirectDrawScope indirect(false);
			CHECK(ForDraw(0xa1, 0xb1, true).stride == 0);
		}
		CHECK(ForDraw(0xa1, 0xb1, true).stride == 2);
	}
	CHECK(Listed(0xa1, 0xb1, true) && Listed(0xa2, 0x5, true) && !Listed(0xa9, 0xb1, true));
	g_active.Publish({}, 0);
	DirectDrawScope direct(true);
	CHECK(!ForDraw(0xa1, 0xb1, true).Any());
	CHECK(!Listed(0xa1, 0xb1, true));
}

// Static key: no word when the levers are off (every other program and the shipped lists keep
// their keys); distinct keys per stride and per pin.
static void TestStaticKey() {
	ShaderVertexInputInfo base;
	std::vector<uint32_t> k0, k1, k2, k3, k4, k5;
	BuildStageStaticKey(base, k0);
	auto off             = base;
	off.instance_stride  = 1; // 1 = off
	BuildStageStaticKey(off, k1);
	CHECK(k0 == k1);
	auto thin2            = base;
	thin2.instance_stride = 2;
	BuildStageStaticKey(thin2, k2);
	auto thin4            = base;
	thin4.instance_stride = 4;
	BuildStageStaticKey(thin4, k3);
	CHECK(k2 != k0 && k3 != k0 && k2 != k3 && k2.size() == k0.size() + 1);
	auto pin          = base;
	pin.cb_pin        = true;
	pin.cb_pin_offset = 196;
	BuildStageStaticKey(pin, k4);
	auto pin_value          = pin;
	pin_value.cb_pin_value  = 0x3f800000u;
	BuildStageStaticKey(pin_value, k5);
	CHECK(k4 != k0 && k4 != k2 && k4 != k5 && k4.size() == k0.size() + 2);
	// Stored journal bytes stop before the lever fields: a replay never revives a variant.
	CHECK(ShaderStoredInputInfoSize<ShaderVertexInputInfo>() <=
	      offsetof(ShaderVertexInputInfo, instance_stride));
}

static void TestText() {
	CHECK(Headline(true, State {2, false}) == "Foliage thin: 1/2");
	CHECK(Headline(true, State {0, false}) == "Foliage thin: OFF");
	CHECK(Headline(false, State {0, true}) == "Foliage sway: STILL");
	const auto lines = PanelLines(State {4, false}, 7, 3);
	CHECK(lines.size() == 2);
	CHECK(lines[0].find("1/4") != std::string::npos && lines[0].find("7 shader pairs") != std::string::npos);
	CHECK(lines[1].find("on") != std::string::npos && lines[1].find("3 shader pairs") != std::string::npos);
	for (const auto& l: lines)
		CHECK(l.size() < 120); // the panel's line buffer
}

int main() {
	TestParse();
	TestStart();
	TestRemap();
	TestSelectAndLookup();
	TestForDraw();
	TestStaticKey();
	TestText();
	std::printf("foliage_lever_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
