// psmetal conformance: NPS5_PSM_LINK=1 (off by default): a pipeline's vertex function hands over only the components
// its pixel function reads. The pictures are the ones of any other run of these streams.
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_case.h"

#include <cmath>
#include <cstdlib>
using namespace Conf;

// The library reads it once.
static const bool g_env = [] {
	setenv("NPS5_PSM_LINK", "1", 1);
	return true;
}();

// vs_parts' three parameters, in the order they are exported; flat: the second one is not interpolated.
static void ThreeParameters(Cmd& c, bool flat = false) {
	c.Cx(Pm4::SPI_VS_OUT_CONFIG, 2u << 1u);
	c.Cx(Pm4::SPI_PS_IN_CONTROL, 3u);
	for (uint32_t n = 0; n < 3; n++) c.Cx(Pm4::SPI_PS_INPUT_CNTL_0 + n, n | (flat && n == 1 ? 1u << 10u : 0u));
}
static std::vector<uint32_t> Turned(uint64_t vertices, float cosine, float sine) {
	return Words({W(BufferSharp(vertices, 32, 6, F32x4_FLOAT)), W({cosine, sine})});
}

// Two pixel programs behind one vertex program, each with other components of its parameters.
PSM_TEST(link_two_pixel_programs) {
	CONF_START();
	const auto t = NewTarget(64, 64, Rgba16F);
	Cmd        c = Begin(t);
	ThreeParameters(c);
	c.Vs(CONF_VS(vs_parts), Turned(Quad(-1, -1, 1, 1, 0.4f), 1.0f, 0.0f));
	c.Scissor(0, 0, 64, 32);
	c.Ps(CONF_PS(ps_parts), {0u});
	c.DrawAuto(6);
	c.Scissor(0, 32, 64, 32);
	c.Ps(CONF_PS(ps_parts2), {0u});
	c.DrawAuto(6);
	const auto img = Render(c, t, "link_two_pixel_programs");
	for (const uint32_t x : {0u, 21u, 63u}) {
		const float u = (x + 0.5f) / 64;
		for (const uint32_t y : {2u, 30u, 40u, 60u}) {
			const float v = (y + 0.5f) / 64;
			if (y < 32) EXPECT_PX(img, x, y, {{v, u, 2 * u - 1, 1}});
			else EXPECT_PX(img, x, y, {{v, 1 - 2 * v, 2 * u - 1, 1}});
		}
	}
}

// A parameter that is not interpolated keeps its own place: the first vertex's value over each triangle.
PSM_TEST(link_flat_parameter) {
	CONF_START();
	const auto t = NewTarget(64, 64, Rgba16F);
	Cmd        c = Begin(t);
	ThreeParameters(c, true);
	const uint64_t v = Vertices({{{-1, 1, 0.4f, 1}, {0.25f, 0, 0, 1}}, {{3, 1, 0.4f, 1}, {0.5f, 1, 0, 1}}, {{-1, -3, 0.4f, 1}, {0.75f, 0, 1, 1}}});
	c.Vs(CONF_VS(vs_parts), Turned(v, 1.0f, 0.0f));
	c.Ps(CONF_PS(ps_parts), {0u});
	c.DrawAuto(3);
	const auto img = Render(c, t, "link_flat_parameter");
	for (const uint32_t x : {1u, 30u, 62u}) {
		const float u = (x + 0.5f) / 64;
		EXPECT_PX(img, x, 20, {{u / 2, 0.25f, 2 * u - 1, 1}});
	}
}

// A depth pre-pass (no pixel program to link with, another vertex program) and the EQUAL pass: the same position.
PSM_TEST(link_equal_depth) {
	CONF_START();
	const auto     t = NewTarget(128, 128, Rgba16F);
	const uint64_t d = Alloc(128 * 128 * 4, 65536);
	Cmd            c = Begin(t);
	c.Depth(d, 128, 128, 7, true, true, 1.0f);
	Fill(c, {{0, 0, 0, 0}}, 1.0f);
	const auto user = Turned(Quad(-1.3f, -1.3f, 1.3f, 1.3f, 0.4f), 0.9553f, 0.2955f);
	for (const bool rotate : {true, false}) { // the pre-pass by another program, then by the same one
		c.Scissor(rotate ? 0 : 64, 0, 64, 128);
		c.Cx(Pm4::CB_TARGET_MASK, 0u);
		c.Depth(d, 128, 128, 1, true);
		if (rotate) c.Vs(CONF_VS(vs_rotate), user);
		else {
			ThreeParameters(c);
			c.Vs(CONF_VS(vs_parts), user);
		}
		c.Ps(CONF_PS(ps_color), W({1, 0, 0, 1}));
		c.DrawAuto(6);
		c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
		c.Depth(d, 128, 128, 2, false); // equal
		ThreeParameters(c);
		c.Vs(CONF_VS(vs_parts), user);
		c.Ps(CONF_PS(ps_parts), {0u});
		c.DrawAuto(6);
	}
	const auto img = Render(c, t, "link_equal_depth");
	uint32_t   missing = 0;
	for (uint32_t y = 24; y < 104; y++) {
		for (uint32_t x = 24; x < 104; x++) missing += std::fabs(img.At(x, y)[3] - 1.0f) > 0.003f;
	}
	PSM_EQ(missing, 0u);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
