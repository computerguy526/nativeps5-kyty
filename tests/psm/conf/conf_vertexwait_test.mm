// psmetal conformance: vertex stages that sample images (NPS5_PSM_VERTEX_WAIT=1: only the pass that needs it waits).
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_case.h"

#include <cstdlib>
using namespace Conf;

// The library reads it once.
static const bool g_env = [] {
	setenv("NPS5_PSM_VERTEX_WAIT", "1", 1);
	return true;
}();

// Draws the positions of two triangles over [x0, x1] of the picture into the first six texels of `t`, behind `work`
// full-target draws of something else.
static void Positions(Cmd& c, const Cmd::Target& t, float x0, float x1, int work) {
	c.Color(0, t);
	c.Viewport(static_cast<float>(t.w), static_cast<float>(t.h));
	for (int i = 0; i < work; i++) Fill(c, {{0, 0, 0, 1}});
	const float p[6][2] = {{x0, 1}, {x1, 1}, {x0, -1}, {x0, -1}, {x1, 1}, {x1, -1}};
	for (uint32_t i = 0; i < 6; i++) {
		c.Scissor(i, 0, 1, 1);
		Fill(c, {{p[i][0], p[i][1], 0, 1}});
	}
}
static void Plot(Cmd& c, const Cmd::Target& positions, V4f colour) {
	c.Vs(CONF_VS(vs_fetch), W(TextureSharp(positions.address, positions.w, positions.h, positions.format, positions.tile)));
	c.Ps(CONF_PS(ps_color), W({colour.v[0], colour.v[1], colour.v[2], colour.v[3]}));
	c.DrawAuto(6);
}

// One pass draws the positions, the next one's vertex shader reads them. Its first draw does not read any: the pass is open
// already when the wait turns out to be needed, and must keep what it holds.
PSM_TEST(vertex_samples_a_drawn_image) {
	CONF_START();
	PSM_CHECK(g_env);
	const auto positions = NewTarget(1024, 1024, Rgba16F), out = NewTarget(64, 64);
	for (int frame = 0; frame < 6; frame++) {
		const bool left = frame % 2 == 0;
		Cmd        c    = Begin(positions);
		Positions(c, positions, left ? -1.0f : 0.0f, left ? 0.0f : 1.0f, 60);
		c.Barrier();
		c.Color(0, out);
		c.Viewport(64, 64);
		Fill(c, {{0, 0, 1, 1}});
		Plot(c, positions, {{0, 1, 0, 1}});
		const auto img = Render(c, out, left ? "vertex_samples_left" : "vertex_samples_right");
		ExpectRect(__FILE__, __LINE__, img, 0, 0, 32, 64, left ? V4f {{0, 1, 0, 1}} : V4f {{0, 0, 1, 1}});
		ExpectRect(__FILE__, __LINE__, img, 32, 0, 64, 64, left ? V4f {{0, 0, 1, 1}} : V4f {{0, 1, 0, 1}});
	}
}

// Two images that take turns in one command buffer, several passes deep.
PSM_TEST(vertex_samples_images_in_turn) {
	CONF_START();
	const auto a = NewTarget(1024, 1024, Rgba16F), b = NewTarget(1024, 1024, Rgba16F), out = NewTarget(64, 64);
	Cmd        c = Begin(out);
	Fill(c, {{0, 0, 0, 1}});
	for (int i = 0; i < 8; i++) {
		const auto& t  = i % 2 == 0 ? a : b;
		const float x0 = -1.0f + static_cast<float>(i) * 0.25f;
		Positions(c, t, x0, x0 + 0.25f, 30);
		c.Barrier();
		c.Color(0, out);
		c.Viewport(64, 64);
		Plot(c, t, {{0, static_cast<float>(i + 1) / 8.0f, 1, 1}});
	}
	const auto img = Render(c, out, "vertex_samples_in_turn");
	for (uint32_t i = 0; i < 8; i++) {
		ExpectRect(__FILE__, __LINE__, img, i * 8, 0, i * 8 + 8, 64, {{0, static_cast<float>(i + 1) / 8.0f, 1, 1}});
	}
}

// With a compute pass in between, which the vertex stages are behind anyway.
PSM_TEST(vertex_samples_behind_a_dispatch) {
	CONF_START();
	const auto     positions = NewTarget(1024, 1024, Rgba16F), out = NewTarget(64, 64);
	const uint64_t other = Alloc(1024, 256);
	for (int frame = 0; frame < 4; frame++) {
		const bool left = frame % 2 == 0;
		Cmd        c    = Begin(positions);
		Positions(c, positions, left ? -1.0f : 0.0f, left ? 0.0f : 1.0f, 60);
		c.Barrier();
		c.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(other, 4, 64, F32_UINT)), {9u}}), 64, 1, 1, 1);
		c.Dispatch(1, 1, 1);
		c.Barrier();
		c.Color(0, out);
		c.Viewport(64, 64);
		Fill(c, {{0, 0, 1, 1}});
		Plot(c, positions, {{0, 1, 0, 1}});
		const auto img = Render(c, out, left ? "vertex_dispatch_left" : "vertex_dispatch_right");
		ExpectRect(__FILE__, __LINE__, img, 0, 0, 32, 64, left ? V4f {{0, 1, 0, 1}} : V4f {{0, 0, 1, 1}});
	}
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
