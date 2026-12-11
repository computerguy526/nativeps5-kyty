// psmetal conformance: the player's settings that change which draws and programs run: flowers off (the scenery
// table), the wind detail, and mip statistics left off. Own process: they are read once. The program
// identities are XXH3-64 of the test programs' own words (conf_shaders.h): a changed one needs its new one.
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_case.h"

#include <bit>
#include <cstdlib>
#include <fstream>
#include <unistd.h>
using namespace Conf;

// The level the game is in (the runtime's export, found by name).
extern "C" __attribute__((visibility("default"), used)) const char* nps5_vfs_current_scene() { return "meadow"; }

static const bool g_env = [] {
	const char* t   = std::getenv("TMPDIR");
	const auto  dir = std::string(t != nullptr ? t : "/tmp");
	std::ofstream(dir + "/conf_scenery.tsv") << "start\tflowers=0\n"
	                                            "skip\tmeadow\tflowers\t6c543f3821342b4e\t9d58c4cd669c03d9\tn=6\n" // vs_pull, ps_tex
	                                            "skip\tcave\tflowers\t6c543f3821342b4e\t-\n";
	std::ofstream(dir + "/conf_foliage.tsv") << "steps\t*\t6ac738faee4a483d\t-\t92\t100\n"; // vs_wind
	setenv("KYTY_SCENE_SKIP_FILE", (dir + "/conf_scenery.tsv").c_str(), 1);
	setenv("KYTY_FOLIAGE_FILE", (dir + "/conf_foliage.tsv").c_str(), 1);
	setenv("KYTY_WIND_STEPS", "off", 1);
	setenv("NPS5_PSM_LODSTATS", "0", 1); // (NPS5_PSM_PLAY turns it on)
	return true;
}();

// A flip: the settings take hold at the first one.
static bool Flip() {
	static int handle = 0;
	static Cmd::Target buffer;
	if (handle == 0) {
		buffer.w = 320, buffer.h = 180, buffer.type = 6, buffer.format = 130;
		buffer.address           = Alloc(1024 * 1024, 65536);
		const uint64_t attribute = Alloc(128, 16), list = Alloc(64, 16);
		*HostAs<uint64_t>(list)  = buffer.address;
		CpuWrote(list, 64);
		using Open     = int (*)(int, int, int, const void*);
		using SetAttr  = void (*)(uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint64_t, uint32_t, uint64_t);
		using Register = int (*)(int, int, int, uint64_t, int, uint64_t, int, uint64_t);
		const auto open = reinterpret_cast<Open>(Entry("VideoOutOpen"));
		const auto attr = reinterpret_cast<SetAttr>(Entry("VideoOutSetBufferAttribute2"));
		const auto reg  = reinterpret_cast<Register>(Entry("VideoOutRegisterBuffers2"));
		if (open == nullptr || attr == nullptr || reg == nullptr) return false;
		handle = open(255, 0, 0, nullptr);
		if (handle <= 0) return false;
		attr(attribute, 0x8000000022000000ull, 0, buffer.w, buffer.h, 0, 0, 0);
		if (reg(handle, 0, 0, list, 1, attribute, 0, 0) != 0) return false;
	}
	static uint32_t k = 0;
	Cmd             c = Begin(buffer);
	Fill(c, {{0, 0, 1, 1}});
	c.Barrier();
	c.w.insert(c.w.end(), {0xc004105cu, static_cast<uint32_t>(handle), 0u, 1u, k++, 0u});
	return SubmitAndWait(c.w);
}

static uint64_t Grey() {
	const std::vector<uint32_t> px(64 * 16, 0xff333333u);
	static const uint64_t       a = Upload(px.data(), px.size() * 4, 65536);
	return a;
}

// The listed mesh of the listed programs is not drawn in its scene; another mesh of them is.
PSM_TEST(settings_flowers_off) {
	CONF_START();
	PSM_CHECK(g_env);
	const auto t    = NewTarget(64, 32);
	const auto draw = [&](Cmd& c) {
		c.Ps(CONF_PS(ps_tex), Words({W(TextureSharp(Grey(), 64, 16, F8888_UNORM, 0)), W(SamplerSharp(false))}));
		c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, 0, 1, 1), 6)); // the top half
		c.DrawAuto(6);
		c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 0), 6)); // the bottom half, as a mesh of 3
		c.DrawAuto(3);
	};
	PSM_CHECK(Flip());
	Cmd c = Begin(t);
	Fill(c, {{1, 0, 0, 1}});
	draw(c);
	const auto img = Render(c, t, "settings_flowers_off");
	EXPECT_RECT(img, 0, 0, 64, 16, {{1, 0, 0, 1}});
	EXPECT_PX(img, 1, 17, {{0.2f, 0.2f, 0.2f, 1}});
}

// KYTY_WIND_STEPS=off, no sway: the listed program reads 1 for the count and 0 for the factor; the game's buffer and
// every other program stay as they are.
PSM_TEST(settings_no_sway) {
	CONF_START();
	PSM_CHECK(Flip());
	std::vector<uint32_t> constants(64, 0u);
	constants[92 / 4]   = 4;
	constants[100 / 4]  = std::bit_cast<uint32_t>(0.5f);
	const uint64_t cb   = Upload(constants.data(), 256, 256);
	const uint64_t quad = Quad(-0.25f, -1, 0.25f, 1);
	const auto     user = Words({W(BufferSharp(quad, 32, 6, F32x4_FLOAT)), W(BufferSharp(cb, 16, 16, F32x4_FLOAT))});
	const auto     a = NewTarget(64, 16), b = NewTarget(64, 16);
	const auto     draw = [&](const Cmd::Target& t, uint64_t vs, const char* name) {
		Cmd c = Begin(t);
		Fill(c, {{1, 0, 0, 1}});
		c.Vs(vs, user);
		c.Ps(CONF_PS(ps_color), W({0, 1, 0, 1}));
		c.DrawAuto(6);
		return Render(c, t, name);
	};
	const auto still = draw(a, CONF_VS(vs_wind), "settings_no_sway");
	EXPECT_RECT(still, 24, 0, 40, 16, {{0, 1, 0, 1}}); // +-0.25, upright
	EXPECT_RECT(still, 0, 0, 24, 16, {{1, 0, 0, 1}});
	EXPECT_RECT(still, 40, 0, 64, 16, {{1, 0, 0, 1}});
	const auto other = draw(b, CONF_VS(vs_wind_other), "settings_sway"); // +-1, leaning
	EXPECT_PX(other, 4, 0, {{1, 0, 0, 1}});
	EXPECT_PX(other, 32, 0, {{0, 1, 0, 1}});
	EXPECT_PX(other, 4, 15, {{0, 1, 0, 1}});
	EXPECT_PX(other, 60, 15, {{1, 0, 0, 1}});
	PSM_EQ(HostAs<uint32_t>(cb)[92 / 4], 4u);
}

// Without NPS5_PSM_LODSTATS a GET_LOD_STATS leaves its buffer alone: "no data yet".
PSM_TEST(settings_lodstats_off) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const uint64_t r = Alloc(64 + 256 * 8, 256);
	Cmd            c;
	c.Packet(0x8eu, {64 + 256 * 8, static_cast<uint32_t>(r), static_cast<uint32_t>(r >> 32u), 1u << 19u});
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(r, 64);
	PSM_EQ(*HostAs<uint32_t>(r), 0u);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
