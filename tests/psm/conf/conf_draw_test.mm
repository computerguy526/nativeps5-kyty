// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_case.h"
using namespace Conf;

// A full-screen triangle of one colour: every pixel.
PSM_TEST(draw_fill) {
	CONF_START();
	const auto t = NewTarget(64, 48);
	Cmd        c = Begin(t);
	Fill(c, {{0.25f, 0.5f, 0.75f, 1.0f}});
	EXPECT_ALL(Render(c, t, "draw_fill"), {{0.25f, 0.5f, 0.75f, 1.0f}});
}

// Vertex pulling from a V#; the Y direction (NDC +1 is row 0) and what is outside of the triangle.
PSM_TEST(draw_triangle) {
	CONF_START();
	const auto t = NewTarget(64, 64);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 1, 1}});
	const uint64_t v = Vertices({{{-1, 1, 0, 1}, {1, 0, 0, 1}}, {{1, 1, 0, 1}, {1, 0, 0, 1}}, {{-1, -1, 0, 1}, {1, 0, 0, 1}}});
	c.Vs(CONF_VS(vs_pull), VertexSharp(v, 3));
	c.Ps(CONF_PS(ps_attr), {0u});
	c.DrawAuto(3);
	const auto img = Render(c, t, "draw_triangle");
	EXPECT_PX(img, 1, 1, {{1, 0, 0, 1}}); // the top left corner
	EXPECT_PX(img, 60, 1, {{1, 0, 0, 1}});
	EXPECT_PX(img, 1, 60, {{1, 0, 0, 1}});
	EXPECT_PX(img, 62, 62, {{0, 0, 1, 1}});
	EXPECT_PX(img, 40, 40, {{0, 0, 1, 1}});
}

// Interpolated attributes.
PSM_TEST(draw_interpolation) {
	CONF_START();
	const auto t = NewTarget(64, 64, Rgba16F);
	Cmd        c = Begin(t);
	c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 1), 6));
	c.Ps(CONF_PS(ps_attr), {0u});
	c.DrawAuto(6);
	const auto img = Render(c, t, "draw_interpolation");
	for (const uint32_t p : {0u, 13u, 31u, 63u}) EXPECT_PX(img, p, 63u - p, {{(p + 0.5f) / 64, (63.5f - p) / 64, 0, 1}});
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
