// psmetal conformance: GET_LOD_STATS, the mip levels the draws sampled (psm_lodstats.h). Own process: the
// switch is read once.
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_case.h"

#include <cstdlib>
using namespace Conf;

static const bool g_env = [] {
	setenv("NPS5_PSM_LODSTATS", "1", 1);
	setenv("KYTY_LOD_STATS_MODE", "gpu", 1);
	setenv("KYTY_MIP_STATS_VIEW_SHIFT", "1", 1); // (the Vulkan renderer: the guest's levels too)
	return true;
}();

constexpr uint32_t ReportBytes = 64 + 256 * 8, Reset = 1u << 19u;

// 256 x 256 with all its levels; counter < 0: none. min_lod in levels.
static T8 Texture(int counter, uint32_t min_lod) {
	static const uint64_t a = Alloc(1u << 20u, 65536, 0x55);
	auto                  t = TextureSharp(a, 256, 256, F8888_UNORM, 0x09);
	t.w[1] |= (min_lod * 256u) << 8u;
	t.w[3] |= 8u << 16u;
	t.w[5] = 8u << 4u;
	if (counter >= 0) {
		t.w[5] |= 1u << 25u;
		t.w[6] = static_cast<uint32_t>(counter);
	}
	return t;
}
// The whole texture over 48 x 48 pixels: level 2.4 everywhere.
static void Draw(Cmd& c, const T8& t) {
	c.Ps(CONF_PS(ps_tex), Words({W(t), W(SamplerSharp(true))}));
	c.DrawAuto(6);
}
static void Report(Cmd& c, uint64_t to, uint32_t control) {
	c.Packet(0x8eu, {to != 0 ? ReportBytes : 0u, static_cast<uint32_t>(to), static_cast<uint32_t>(to >> 32u), control});
}
static uint64_t Entry(uint64_t report, uint32_t id) { return HostAs<uint64_t>(report)[8 + id]; }
static uint32_t Level(uint64_t report, uint32_t id) { return static_cast<uint32_t>(Entry(report, id) >> 56u) & 0xfu; }
static uint32_t Count(uint64_t report, uint32_t id) { return static_cast<uint32_t>(Entry(report, id)) & 0xffffffu; }

PSM_TEST(lodstats_reports) {
	CONF_START();
	PSM_CHECK(g_env);
	uint64_t r[4];
	for (auto& a : r) a = Alloc(ReportBytes, 256);
	const auto t = NewTarget(48, 48);
	Cmd        c = Begin(t);
	Report(c, r[0], Reset); // what was there before
	c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 1), 6));
	Draw(c, Texture(5, 0));
	Draw(c, Texture(7, 3)); // the game has streamed it in from level 3 on
	Draw(c, Texture(-1, 0));
	Report(c, 0, 0); // only asks
	Report(c, r[1], Reset);
	Draw(c, Texture(9, 1));
	Report(c, r[2], 0);
	Draw(c, Texture(10, 0));
	Report(c, r[3], Reset);
	PSM_CHECK(SubmitAndWait(c.w));
	for (const auto a : r) CpuReads(a, ReportBytes);
	for (const auto a : r) PSM_EQ(*HostAs<uint32_t>(a), 1u); // complete
	for (const auto id : {5u, 7u}) PSM_EQ(Level(r[1], id), 2u);
	PSM_EQ(Count(r[1], 5), 0u);
	PSM_CHECK(Count(r[1], 7) > 0); // finer than MIN_LOD: the game is to stream it in
	PSM_EQ(Level(r[1], 9), 15u);
	PSM_EQ(Level(r[2], 5), 15u);
	PSM_EQ(Level(r[2], 9), 2u);
	PSM_EQ(Count(r[2], 9), 0u);
	PSM_EQ(Level(r[3], 9), 2u); // no reset in between
	PSM_EQ(Level(r[3], 10), 2u);
	for (uint32_t id = 0; id < 256; id++) {
		if (id != 5 && id != 7) PSM_EQ(Entry(r[1], id), 0x0f00000000000000ull | uint64_t {id} << 24u);
	}
}

// Reports in every submit, more of them than the ring has buffers; each holds its own draws.
PSM_TEST(lodstats_many_reports) {
	CONF_START();
	const auto t = NewTarget(48, 48);
	for (uint32_t k = 0; k < 80; k++) {
		const uint64_t r = Alloc(ReportBytes, 256);
		Cmd            c = Begin(t);
		c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 1), 6));
		Draw(c, Texture(static_cast<int>(k), 0));
		Report(c, r, Reset);
		PSM_CHECK(SubmitAndWait(c.w));
		CpuReads(r, ReportBytes);
		PSM_EQ(Level(r, k), 2u);
		if (k != 0) PSM_EQ(Level(r, k - 1), 15u);
	}
}

// The picture is the one of the program without statistics.
PSM_TEST(lodstats_same_picture) {
	CONF_START();
	std::vector<uint32_t> px(64 * 64);
	for (uint32_t i = 0; i < px.size(); i++) px[i] = 0xff000000u | i * 2654435u;
	const uint64_t a = Upload(px.data(), px.size() * 4, 65536);
	Image          img[2];
	for (int k = 0; k < 2; k++) {
		const auto t     = NewTarget(48, 48);
		auto       sharp = TextureSharp(a, 64, 64, F8888_UNORM, 0);
		sharp.w[5] = k == 0 ? 0u : 1u << 25u;
		sharp.w[6] = k == 0 ? 0u : 3u;
		Cmd c = Begin(t);
		c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 1), 6));
		c.Ps(CONF_PS(ps_tex), Words({W(sharp), W(SamplerSharp(true))}));
		c.DrawAuto(6);
		img[k] = Render(c, t, k == 0 ? "lodstats_plain" : "lodstats_counted");
	}
	PSM_CHECK(img[0].px == img[1].px);
}

// What a draw discards leaves no depth, with the statistics too (whose program tests before it runs): a draw that
// writes depth then counts nothing, one behind an equal test does.
PSM_TEST(lodstats_discarded_depth) {
	CONF_START();
	const uint64_t r = Alloc(ReportBytes, 256), depth = Alloc(128ull * 128 * 4, 65536);
	const auto     t = NewTarget(48, 48);
	Cmd            c = Begin(t);
	c.Depth(depth, 48, 48, 7, true, true, 1.0f);
	Fill(c, {{0, 0, 0, 1}}, 1.0f);
	const auto quad = [&](int counter, uint32_t func, bool write) {
		c.Depth(depth, 48, 48, func, write);
		c.Cx(Pm4::DB_SHADER_CONTROL, (1u << 4u) | (1u << 6u)); // KILL_ENABLE
		c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 1, 0.25f), 6));
		c.Ps(CONF_PS(ps_tex_kill), Words({W(Texture(counter, 0)), W(SamplerSharp(true))}));
		c.DrawAuto(6);
		c.Cx(Pm4::DB_SHADER_CONTROL, 1u << 4u);
	};
	Report(c, r, Reset);
	quad(5, 1, true);
	quad(6, 2, false);
	c.Depth(depth, 48, 48, 1, true);
	Fill(c, {{0, 1, 0, 1}}, 0.5f); // behind the quad
	Report(c, r, Reset);
	const auto img = Render(c, t, "lodstats_discarded_depth");
	CpuReads(r, ReportBytes);
	const float grey = 0x55 / 255.0f;
	EXPECT_RECT(img, 0, 0, 24, 48, {{grey, grey, grey, grey}});
	EXPECT_RECT(img, 24, 0, 48, 48, {{0, 1, 0, 1}});
	PSM_EQ(Level(r, 6), 2u);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
