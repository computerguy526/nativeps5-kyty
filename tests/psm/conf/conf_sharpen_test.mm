// psmetal conformance: KYTY_SHARPEN on a title's own upscale pass (psm_upscale.h): here the test program ps_tex, named
// by KYTY_METALFX_PASS (its XXH3-64, conf_shaders.h). Own process: the words are read once.
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_case.h"
#include "graphics/host_gpu/renderer/sharpenLogic.h"

#include <cstdlib>
using namespace Conf;

static const bool g_env = [] {
	setenv("KYTY_SHARPEN", "cas:0.8", 1);
	setenv("KYTY_METALFX_PASS", "9d58c4cd669c03d9:1019", 1);
	unsetenv("KYTY_METALFX");
	return true;
}();

// The pass's picture is sharpened, what is drawn over it afterwards is not; another pass's picture is left alone.
PSM_TEST(sharpen_upscale_pass) {
	CONF_START();
	PSM_CHECK(g_env);
	constexpr uint32_t    Width = 64, Height = 16;
	std::vector<uint32_t> px(Width * Height);
	uint32_t              seed = 99;
	for (auto& p : px) seed = seed * 1664525u + 1013904223u, p = (seed >> 8u) | 0xff000000u;
	const uint64_t texture = Upload(px.data(), px.size() * 4, 65536);
	std::vector<float> plain(px.size() * 4);
	for (size_t i = 0; i < plain.size(); i++) plain[i] = static_cast<float>((px[i / 4] >> (i % 4 * 8)) & 0xffu) / 255.0f;
	const auto want = Libs::Graphics::Sharpen::CasReference(plain.data(), Width, Height, 0.8f);
	const auto t    = NewTarget(Width, Height, Rgba16F);
	Cmd        c    = Begin(t);
	c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 1), 6));
	c.Ps(CONF_PS(ps_tex), Words({W(TextureSharp(texture, Width, Height, F8888_UNORM, 0)), W(SamplerSharp(false))}));
	c.DrawAuto(6);
	c.Scissor(0, 0, 8, Height);
	Fill(c, {{0.25f, 0.5f, 0.75f, 1}}); // (the HUD)
	c.Scissor(0, 0, Width, Height);
	const auto img = Render(c, t, "sharpen_upscale_pass");
	EXPECT_RECT(img, 0, 0, 8, Height, {{0.25f, 0.5f, 0.75f, 1}});
	float worst = 0, moved = 0;
	for (uint32_t y = 0; y < Height; y++) {
		for (uint32_t x = 8; x < Width; x++) {
			for (uint32_t i = 0; i < 4; i++) {
				const size_t at = (size_t {y} * Width + x) * 4 + i;
				worst = std::fmax(worst, std::fabs(img.px[at] - want[at]));
				moved = std::fmax(moved, std::fabs(img.px[at] - plain[at]));
			}
		}
	}
	PSM_NEAR(worst, 0.0, 0.004);
	PSM_CHECK(moved > 0.05f);
	// Twice in one target: each frame once, not twice as much.
	const auto u = NewTarget(Width, Height, Rgba16F);
	for (int k = 0; k < 2; k++) {
		Cmd d = Begin(u);
		d.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 1), 6));
		d.Ps(CONF_PS(ps_tex), Words({W(TextureSharp(texture, Width, Height, F8888_UNORM, 0)), W(SamplerSharp(false))}));
		d.DrawAuto(6);
		const auto again = Render(d, u, "sharpen_again");
		float      off   = 0;
		for (size_t i = 0; i < want.size(); i++) off = std::fmax(off, std::fabs(again.px[i] - want[i]));
		PSM_NEAR(off, 0.0, 0.004);
	}
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
