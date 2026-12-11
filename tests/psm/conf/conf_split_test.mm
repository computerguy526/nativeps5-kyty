// psmetal conformance: NPS5_PSM_SPLIT_IN_PASS=1 (off by default): a draw with one image in two colour slots (its colours by
// one, its alpha by the other) is drawn twice in one pass, not in two passes. The pictures are the same.
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_case.h"

#include <cstdlib>
using namespace Conf;

// The library reads it once.
static const bool g_env = [] {
	setenv("NPS5_PSM_SPLIT_IN_PASS", "1", 0);
	return true;
}();

// Colours added by their alpha through slot 0, the alpha itself replaced through slot 1.
static void Both(Cmd& c, const Cmd::Target& t) {
	c.Color(0, t);
	c.Color(1, t);
	c.Cx(Pm4::CB_TARGET_MASK, 0x87u);
	c.Cx(Pm4::CB_BLEND0_CONTROL, 4u | (1u << 8u) | (1u << 30u));
	c.Cx(Pm4::CB_BLEND0_CONTROL + 1, 0u);
	c.Vs(CONF_VS(vs_full), W({0.0f}));
}

PSM_TEST(split_colour_and_alpha) {
	CONF_START();
	PSM_CHECK(g_env);
	for (const Format f : {Rgba8, Rgba16F}) {
		const auto t = NewTarget(64, 64, f);
		Cmd        c = Begin(t);
		Fill(c, {{0.25f, 0.5f, 0, 1}});
		Both(c, t);
		for (uint32_t k = 0; k < 4; k++) { // each a quarter, the last one over all
			c.Scissor(k == 3 ? 0 : k * 16, k == 3 ? 0 : 16, k == 3 ? 64 : 16, k == 3 ? 32 : 48);
			c.Ps(CONF_PS(ps_mrt2), W({0.25f, 0.5f, 1, k == 3 ? 0.25f : 0.5f, 1, 1, 1, 0.125f * float(k)}));
			c.DrawAuto(3);
		}
		// What follows is drawn as ever.
		c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
		c.Cx(Pm4::CB_BLEND0_CONTROL, 0u);
		c.Scissor(0, 0, 64, 8);
		Fill(c, {{0, 1, 0, 0.5f}});
		const auto img = Render(c, t, f.bpe == 4 ? "split_8" : "split_16f");
		EXPECT_RECT(img, 0, 0, 64, 8, {{0, 1, 0, 0.5f}}, 0.006f);
		EXPECT_RECT(img, 0, 8, 64, 16, {{0.3125f, 0.625f, 0.25f, 0.375f}}, 0.006f);
		for (uint32_t k = 0; k < 3; k++) {
			EXPECT_RECT(img, k * 16, 16, k * 16 + 16, 32, {{0.4375f, 0.875f, 0.75f, 0.375f}}, 0.006f);
			EXPECT_RECT(img, k * 16, 32, k * 16 + 16, 64, {{0.375f, 0.75f, 0.5f, 0.125f * float(k)}}, 0.006f);
		}
		EXPECT_RECT(img, 48, 16, 64, 32, {{0.3125f, 0.625f, 0.25f, 0.375f}}, 0.006f);
		EXPECT_RECT(img, 48, 32, 64, 64, {{0.25f, 0.5f, 0, 1}}, 0.006f);
	}
}

// The same with a texture and a draw of indices, and the image read between the draws.
PSM_TEST(split_and_read) {
	CONF_START();
	const auto t = NewTarget(64, 64, Rgba16F), copy = NewTarget(64, 64, Rgba16F);
	const uint16_t six[] = {0, 1, 2, 3, 4, 5};
	const uint64_t indices = Upload(six, sizeof(six), 256);
	Cmd            c = Begin(t);
	Fill(c, {{0, 0, 0, 0}});
	for (uint32_t k = 0; k < 3; k++) {
		Both(c, t);
		c.Ps(CONF_PS(ps_mrt2), W({1, 0, 0.5f, 0.5f, 0, 0, 0, 0.25f + 0.25f * float(k)}));
		c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 0, 1), 6));
		c.DrawIndexed(indices, 6, 0);
		c.Barrier();
		c.Cx(Pm4::CB_BLEND0_CONTROL, 0u);
		c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
		c.Color(0, copy);
		c.Color(1, copy);
		c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 1), 6));
		c.Ps(CONF_PS(ps_tex), Words({W(TextureSharp(t.address, 64, 64, t.format, t.tile)), W(SamplerSharp(false))}));
		c.DrawAuto(6);
		c.Barrier();
	}
	const uint64_t at = CopyOut(c, t), ac = CopyOut(c, copy);
	PSM_CHECK(SubmitAndWait(c.w));
	const auto it = Fetch(at, 64, 64, "split_read"), ic = Fetch(ac, 64, 64, "split_read_copy");
	EXPECT_RECT(it, 0, 0, 32, 64, {{1.5f, 0, 0.75f, 0.75f}});
	EXPECT_RECT(it, 32, 0, 64, 64, {{0, 0, 0, 0}});
	PSM_CHECK(it.px == ic.px);
}

// The same from a mesh shader (as titles draw what they split: a quad of a few indices).
PSM_TEST(split_from_a_mesh_shader) {
	CONF_START();
	const auto t = NewTarget(64, 64, Rgba16F);
	std::vector<Vertex> v;
	for (const auto& [x, y] : {std::pair<float, float> {-0.5f, 1}, {1, 1}, {-0.5f, -1}, {1, -1}}) v.push_back({{x, y, 0, 1}, {0, 0, 0, 1}});
	const uint16_t six[] = {0, 1, 2, 2, 1, 3};
	const auto     user = VertexSharp(Upload(v.data(), v.size() * sizeof(Vertex)), static_cast<uint32_t>(v.size()), 0.0f);
	const uint64_t indices = Upload(six, sizeof(six), 256);
	Cmd            c = Begin(t);
	Fill(c, {{0.25f, 0.5f, 0, 1}});
	for (uint32_t k = 0; k < 3; k++) {
		Both(c, t);
		c.Vs(CONF_VS(vs_ngg), user);
		c.Ngg(static_cast<uint32_t>(user.size()), 256, 16, 48);
		c.Ps(CONF_PS(ps_mrt2), W({0.25f, 0.5f, 1, 0.5f, 1, 1, 1, 0.125f * float(k + 1)}));
		c.DrawIndexed(indices, 6, 0);
	}
	const auto img = Render(c, t, "split_mesh");
	EXPECT_RECT(img, 17, 0, 64, 64, {{0.625f, 1.25f, 1.5f, 0.375f}}, 0.006f);
	EXPECT_RECT(img, 0, 0, 15, 64, {{0.25f, 0.5f, 0, 1}}, 0.006f);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
