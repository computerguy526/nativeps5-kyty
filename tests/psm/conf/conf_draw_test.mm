// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_case.h"

#include <utility>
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

// Index buffers: 16 and 32 bit, an offset into the buffer, GE_INDX_OFFSET added to the index.
static void Indexed(uint32_t type, const char* name) {
	const auto t = NewTarget(64, 32);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	// Vertices 0..3 = the right half as a quad; the indices draw it as two triangles.
	const uint64_t v = Vertices({{{0, 1, 0, 1}, {0, 1, 0, 1}},
	                             {{1, 1, 0, 1}, {0, 1, 0, 1}},
	                             {{0, -1, 0, 1}, {0, 1, 0, 1}},
	                             {{1, -1, 0, 1}, {0, 1, 0, 1}}});
	uint64_t       ib = 0;
	if (type == 0) {
		const uint16_t i16[] = {9, 9, 9, 0, 1, 2, 2, 1, 3};
		ib                   = Upload(i16, sizeof i16) + 6;
	} else {
		const uint32_t i32[] = {9, 9, 9, 0, 1, 2, 2, 1, 3};
		ib                   = Upload(i32, sizeof i32) + 12;
	}
	c.Vs(CONF_VS(vs_pull), VertexSharp(v, 4));
	c.Ps(CONF_PS(ps_attr), {0u});
	c.DrawIndexed(ib, 6, type);
	const auto img = Render(c, t, name);
	EXPECT_RECT(img, 0, 0, 32, 32, {{0, 0, 0, 1}});
	EXPECT_RECT(img, 32, 0, 64, 32, {{0, 1, 0, 1}});
}
PSM_TEST(draw_indexed_16) {
	CONF_START();
	Indexed(0, "draw_indexed_16");
}
PSM_TEST(draw_indexed_32) {
	CONF_START();
	Indexed(1, "draw_indexed_32");
}

PSM_TEST(draw_index_offset_base_vertex) {
	CONF_START();
	const auto t = NewTarget(64, 32);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	// Vertices 0..3: the left half in red; 4..7: the right half in green.
	std::vector<Vertex> v;
	for (int k = 0; k < 2; k++) {
		const float x = k == 0 ? -1.0f : 0.0f;
		for (int i = 0; i < 4; i++) {
			v.push_back({{x + static_cast<float>(i & 1), (i & 2) != 0 ? -1.0f : 1.0f, 0, 1}, {k == 0 ? 1.0f : 0.0f, k == 0 ? 0.0f : 1.0f, 0, 1}});
		}
	}
	const uint16_t idx[] = {7, 7, 7, 7, 0, 1, 2, 2, 1, 3};
	const uint64_t ib    = Upload(idx, sizeof idx);
	c.Vs(CONF_VS(vs_pull), VertexSharp(Upload(v.data(), v.size() * sizeof(Vertex)), 8));
	c.Ps(CONF_PS(ps_attr), {0u});
	c.Uc(Pm4::GE_INDX_OFFSET, 4u);
	c.IndexBase(ib, 10, 0);
	c.DrawIndexOffset(4, 6, 10);
	const auto img = Render(c, t, "draw_index_offset_base_vertex");
	EXPECT_RECT(img, 0, 0, 32, 32, {{0, 0, 0, 1}});
	EXPECT_RECT(img, 32, 0, 64, 32, {{0, 1, 0, 1}});
}

// Vertices past the index buffer's 65535th, a strip, and primitive kinds.
PSM_TEST(draw_strip) {
	CONF_START();
	const auto t = NewTarget(64, 32);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	const uint64_t v = Vertices({{{-1, 1, 0, 1}, {1, 1, 0, 1}},
	                             {{0, 1, 0, 1}, {1, 1, 0, 1}},
	                             {{-1, -1, 0, 1}, {1, 1, 0, 1}},
	                             {{0, -1, 0, 1}, {1, 1, 0, 1}}});
	c.Uc(Pm4::VGT_PRIMITIVE_TYPE, 6u);
	c.Vs(CONF_VS(vs_pull), VertexSharp(v, 4));
	c.Ps(CONF_PS(ps_attr), {0u});
	c.DrawAuto(4);
	const auto img = Render(c, t, "draw_strip");
	EXPECT_RECT(img, 0, 0, 32, 32, {{1, 1, 0, 1}});
	EXPECT_RECT(img, 32, 0, 64, 32, {{0, 0, 0, 1}});
}

// A rectangle list: 3 vertices, the 4th corner is made by the hardware.
PSM_TEST(draw_rect_list) {
	CONF_START();
	const auto t = NewTarget(64, 64);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	const uint64_t v = Vertices({{{-0.5f, 0.5f, 0, 1}, {1, 0, 1, 1}}, {{-0.5f, -0.5f, 0, 1}, {1, 0, 1, 1}}, {{0.5f, 0.5f, 0, 1}, {1, 0, 1, 1}}});
	c.Uc(Pm4::VGT_PRIMITIVE_TYPE, 7u);
	c.Vs(CONF_VS(vs_pull), VertexSharp(v, 3));
	c.Ps(CONF_PS(ps_attr), {0u});
	c.DrawAuto(3);
	const auto img = Render(c, t, "draw_rect_list");
	EXPECT_RECT(img, 16, 16, 48, 48, {{1, 0, 1, 1}});
	EXPECT_RECT(img, 0, 0, 64, 16, {{0, 0, 0, 1}});
	EXPECT_RECT(img, 48, 16, 64, 64, {{0, 0, 0, 1}});
	EXPECT_RECT(img, 0, 48, 64, 64, {{0, 0, 0, 1}});
}

PSM_TEST(draw_instanced) {
	CONF_START();
	const auto t = NewTarget(64, 32);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	// A quarter-wide quad, the instance moves it by half of the target: columns 0..15 and 32..47.
	c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, -0.5f, 1), 6, 1.0f));
	c.Ps(CONF_PS(ps_color), W({1, 0, 0, 1}));
	c.Instances(2);
	c.DrawAuto(6);
	c.Instances(1);
	const auto img = Render(c, t, "draw_instanced");
	EXPECT_RECT(img, 0, 0, 16, 32, {{1, 0, 0, 1}});
	EXPECT_RECT(img, 16, 0, 32, 32, {{0, 0, 0, 1}});
	EXPECT_RECT(img, 32, 0, 48, 32, {{1, 0, 0, 1}});
	EXPECT_RECT(img, 48, 0, 64, 32, {{0, 0, 0, 1}});
}

// The engine's own way: attributes from vertex buffer + attribute tables (fixed-function vertex input on the host).
PSM_TEST(draw_vertex_tables) {
	CONF_START();
	const auto t = NewTarget(64, 64, Rgba16F);
	Cmd        c = Begin(t);
	const uint64_t v   = Quad(-1, -1, 1, 1);
	const auto     sharps = Words({W(BufferSharp(v, 32, 6, F32x4_FLOAT)), W(BufferSharp(v + 16, 32, 6, F32x4_FLOAT))});
	const uint64_t table  = Upload(sharps.data(), sharps.size() * 4);
	// buffer index | VertexAttribFormat 32_32_32_32 float << 5.
	const uint32_t attribs[] = {0u | (311u << 5u), 1u | (311u << 5u)};
	const uint64_t at        = Upload(attribs, sizeof attribs);
	static const uint64_t vs = VertexTableShader(Sh::vs_table, std::size(Sh::vs_table), 0, 2, {0, 12});
	c.Vs(vs, {static_cast<uint32_t>(table), static_cast<uint32_t>(table >> 32u), static_cast<uint32_t>(at), static_cast<uint32_t>(at >> 32u)});
	c.Ps(CONF_PS(ps_attr), {0u});
	c.DrawAuto(6);
	const auto img = Render(c, t, "draw_vertex_tables");
	for (const uint32_t p : {0u, 13u, 31u, 63u}) EXPECT_PX(img, p, 63u - p, {{(p + 0.5f) / 64, (63.5f - p) / 64, 0, 1}});
}

PSM_TEST(draw_constant_buffer) {
	CONF_START();
	const auto  t           = NewTarget(32, 32);
	const float constants[] = {9, 9, 9, 9, 0.2f, 0.4f, 0.6f, 0.8f};
	Cmd         c           = Begin(t);
	c.Vs(CONF_VS(vs_full), W({0.0f}));
	c.Ps(CONF_PS(ps_cbuf), W(BufferSharp(Upload(constants, sizeof constants), 16, 2, F32x4_FLOAT)));
	c.DrawAuto(3);
	EXPECT_ALL(Render(c, t, "draw_constant_buffer"), {{0.2f, 0.4f, 0.6f, 0.8f}});
}

// 400 draws with their own user data in one pass: a grid of 20 x 20 cells, each its own colour.
PSM_TEST(draw_many) {
	CONF_START();
	const auto t = NewTarget(160, 160);
	Cmd        c = Begin(t);
	c.Vs(CONF_VS(vs_full), W({0.0f}));
	for (uint32_t i = 0; i < 400; i++) {
		c.Scissor((i % 20) * 8, (i / 20) * 8, 8, 8);
		c.Ps(CONF_PS(ps_color), W({(i % 20) / 19.0f, (i / 20) / 19.0f, (i % 7) / 6.0f, 1}));
		c.DrawAuto(3);
	}
	const auto img = Render(c, t, "draw_many");
	for (uint32_t i = 0; i < 400; i++) {
		const uint32_t x = (i % 20) * 8, y = (i / 20) * 8;
		EXPECT_RECT(img, x, y, x + 8, y + 8, {{(i % 20) / 19.0f, (i / 20) / 19.0f, (i % 7) / 6.0f, 1}});
		if (PsmTest::Failures() > 3) break;
	}
}

// --- fixed function -------------------------------------------------------------------------------

PSM_TEST(state_scissor_viewport) {
	CONF_START();
	const auto t = NewTarget(64, 64);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	c.Scissor(8, 16, 24, 8);
	Fill(c, {{1, 0, 0, 1}});
	c.Scissor(0, 0, 64, 64);
	// A viewport over (40,32)-(56,64): a quad over the whole NDC range lands exactly there.
	c.Cx(Pm4::PA_CL_VPORT_XSCALE, 8.0f);
	c.Cx(Pm4::PA_CL_VPORT_XOFFSET, 48.0f);
	c.Cx(Pm4::PA_CL_VPORT_YSCALE, -16.0f);
	c.Cx(Pm4::PA_CL_VPORT_YOFFSET, 48.0f);
	c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 1), 6));
	c.Ps(CONF_PS(ps_color), W({0, 1, 0, 1}));
	c.DrawAuto(6);
	const auto img = Render(c, t, "state_scissor_viewport");
	EXPECT_RECT(img, 8, 16, 32, 24, {{1, 0, 0, 1}});
	EXPECT_RECT(img, 0, 0, 64, 16, {{0, 0, 0, 1}});
	EXPECT_RECT(img, 0, 24, 40, 64, {{0, 0, 0, 1}});
	EXPECT_RECT(img, 40, 32, 56, 64, {{0, 1, 0, 1}});
	EXPECT_RECT(img, 56, 24, 64, 64, {{0, 0, 0, 1}});
}

// A viewport with positive YSCALE (OpenGL direction): NDC +1 is the last row.
PSM_TEST(state_viewport_y_down) {
	CONF_START();
	const auto t = NewTarget(32, 32);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	c.Viewport(32, 32, false);
	c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, 0, 1, 1), 6));
	c.Ps(CONF_PS(ps_color), W({1, 1, 1, 1}));
	c.DrawAuto(6);
	const auto img = Render(c, t, "state_viewport_y_down");
	EXPECT_RECT(img, 0, 0, 32, 16, {{0, 0, 0, 1}});
	EXPECT_RECT(img, 0, 16, 32, 32, {{1, 1, 1, 1}});
}

// Face culling: the left quad is wound counter-clockwise on screen, the right one clockwise.
static void Cull(uint32_t mode, bool left, bool right, const char* name) {
	const auto t = NewTarget(64, 32);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	const Vertex   a {{-1, 1, 0, 1}, {}}, b {{0, 1, 0, 1}, {}}, d {{-1, -1, 0, 1}, {}}, e {{0, 1, 0, 1}, {}}, f {{1, 1, 0, 1}, {}}, g {{0, -1, 0, 1}, {}};
	const uint64_t v = Vertices({a, d, b, e, f, g}); // a d b: counter-clockwise (y up); e f g: clockwise
	c.Cx(Pm4::PA_SU_SC_MODE_CNTL, mode);
	c.Vs(CONF_VS(vs_pull), VertexSharp(v, 6));
	c.Ps(CONF_PS(ps_color), W({1, 0, 0, 1}));
	c.DrawAuto(6);
	const auto img = Render(c, t, name);
	EXPECT_PX(img, 4, 4, {{left ? 1.0f : 0.0f, 0, 0, 1}});
	EXPECT_PX(img, 36, 4, {{right ? 1.0f : 0.0f, 0, 0, 1}});
}
// FACE = 0: counter-clockwise is the front face.
PSM_TEST(state_cull_back_ccw_front) {
	CONF_START();
	Cull(2u, true, false, "state_cull_back_ccw_front");
}
PSM_TEST(state_cull_back_cw_front) {
	CONF_START();
	Cull(2u | 4u, false, true, "state_cull_back_cw_front");
}
PSM_TEST(state_cull_front) {
	CONF_START();
	Cull(1u, false, true, "state_cull_front");
}

PSM_TEST(state_write_mask) {
	CONF_START();
	const auto t = NewTarget(32, 32);
	Cmd        c = Begin(t);
	Fill(c, {{0.2f, 0.2f, 0.2f, 0.2f}});
	c.Cx(Pm4::CB_TARGET_MASK, 0x5u); // red and blue
	Fill(c, {{1, 1, 1, 1}});
	EXPECT_ALL(Render(c, t, "state_write_mask"), {{1, 0.2f, 1, 0.2f}});
}

// Colour and alpha equations. CB_BLENDn_CONTROL: src | op << 5 | dst << 8 | alpha src << 16 | op << 21 | dst << 24 | separate << 29 | enable << 30.
static void Blend(uint32_t control, V4f dst, V4f src, V4f expected, const char* name, Format f = Rgba8) {
	const auto t = NewTarget(32, 16, f);
	Cmd        c = Begin(t);
	Fill(c, dst);
	c.Cx(Pm4::CB_BLEND0_CONTROL, control | (1u << 30u));
	Fill(c, src);
	const auto img = Render(c, t, name);
	Conf::ExpectRect(name, 0, img, 0, 0, img.w, img.h, expected, 0.006f);
}
PSM_TEST(blend_alpha) {
	CONF_START();
	Blend(4u | (5u << 8u), {{0, 0, 1, 1}}, {{1, 0, 0, 0.25f}}, {{0.25f, 0, 0.75f, 0.25f * 0.25f + 0.75f}}, "blend_alpha");
}
PSM_TEST(blend_additive) {
	CONF_START();
	Blend(1u | (1u << 8u), {{0.25f, 0.5f, 0, 0.5f}}, {{0.5f, 0.25f, 0.25f, 0.25f}}, {{0.75f, 0.75f, 0.25f, 0.75f}}, "blend_additive");
}
PSM_TEST(blend_separate_alpha) {
	CONF_START();
	// colour: src * 1 + dst * 0; alpha: src * 0 + dst * 1.
	Blend(1u | (0u << 8u) | (0u << 16u) | (1u << 24u) | (1u << 29u), {{0, 0, 0, 0.5f}}, {{0.5f, 0.5f, 1, 1}}, {{0.5f, 0.5f, 1, 0.5f}}, "blend_separate_alpha");
}
PSM_TEST(blend_multiply) {
	CONF_START();
	// dst colour * src: src factor = dst colour (8), dst factor zero.
	Blend(8u | (0u << 8u), {{0.5f, 0.5f, 1, 1}}, {{0.5f, 1, 0.25f, 1}}, {{0.25f, 0.5f, 0.25f, 1}}, "blend_multiply");
}
PSM_TEST(blend_max_reverse_subtract) {
	CONF_START();
	Blend(1u | (3u << 5u) | (1u << 8u), {{0.25f, 0.75f, 0, 1}}, {{0.5f, 0.5f, 0.5f, 0.5f}}, {{0.5f, 0.75f, 0.5f, 1}}, "blend_max");
	Blend(1u | (4u << 5u) | (1u << 8u), {{0.75f, 1, 0.5f, 1}}, {{0.5f, 0.25f, 0.5f, 0.25f}}, {{0.25f, 0.75f, 0, 0.75f}}, "blend_reverse_subtract");
}
PSM_TEST(blend_float_target) {
	CONF_START();
	Blend(1u | (1u << 8u), {{3, -1, 100, 1}}, {{0.5f, 2, 200, 1}}, {{3.5f, 1, 300, 2}}, "blend_float_target", Rgba16F);
}

// Two targets with their own colours; the second one's mask only lets green through.
PSM_TEST(mrt_two_targets) {
	CONF_START();
	const auto a = NewTarget(32, 32), b = NewTarget(32, 32, Rgba16F);
	Cmd        c = Begin(b);
	Fill(c, {{0.5f, 0.5f, 0.5f, 0.5f}});
	c.Color(0, a);
	c.Color(1, b);
	c.Cx(Pm4::CB_TARGET_MASK, 0x2fu);
	c.Vs(CONF_VS(vs_full), W({0.0f}));
	c.Ps(CONF_PS(ps_mrt2), W({1, 0, 0, 1, 2, 4, 8, 16}));
	c.DrawAuto(3);
	const uint64_t oa = CopyOut(c, a), ob = CopyOut(c, b);
	PSM_CHECK(SubmitAndWait(c.w));
	EXPECT_ALL(Fetch(oa, 32, 32, "mrt_0"), {{1, 0, 0, 1}});
	EXPECT_ALL(Fetch(ob, 32, 32, "mrt_1"), {{0.5f, 4, 0.5f, 0.5f}});
}

// Render target formats: what is stored, read back through a T# of the same bytes.
static void TargetFormat(Format f, V4f in, V4f out, const char* name, float eps = 0.003f) {
	const auto t = NewTarget(32, 32, f);
	Cmd        c = Begin(t);
	Fill(c, in);
	const auto img = Render(c, t, name);
	Conf::ExpectRect(name, 0, img, 0, 0, img.w, img.h, out, eps);
}
PSM_TEST(target_formats) {
	CONF_START();
	// COMP_SWAP alt: the bytes are B G R A, a plain T# of them reads exchanged components.
	TargetFormat({10, 0, 1, F8888_UNORM, 4}, {{1, 0.5f, 0.25f, 0.75f}}, {{0.25f, 0.5f, 1, 0.75f}}, "target_bgra8");
	TargetFormat({10, 6, 0, 130, 4}, {{0.5f, 0.25f, 1, 0.5f}}, {{0.5f, 0.25f, 1, 0.5f}}, "target_srgb8", 0.01f);
	TargetFormat({12, 7, 0, F16x4_FLOAT, 8}, {{-2, 1000, 0.125f, 1}}, {{-2, 1000, 0.125f, 1}}, "target_rgba16f");
	TargetFormat({14, 7, 0, F32x4_FLOAT, 16}, {{-2, 1e6f, 0.1f, 1}}, {{-2, 1e6f, 0.1f, 1}}, "target_rgba32f");
	TargetFormat({4, 7, 0, F32_FLOAT, 4}, {{0.1f, 9, 9, 9}}, {{0.1f, 0, 0, 1}}, "target_r32f");
	TargetFormat({7, 7, 0, 43, 4}, {{0.5f, 2, 8, 1}}, {{0.5f, 2, 8, 1}}, "target_r11g11b10f", 0.02f);
	TargetFormat({9, 0, 0, 50, 4}, {{0.25f, 0.5f, 1, 1}}, {{0.25f, 0.5f, 1, 1}}, "target_rgb10a2", 0.003f);
	TargetFormat({1, 0, 0, 1, 1}, {{0.5f, 9, 9, 9}}, {{0.5f, 0, 0, 1}}, "target_r8", 0.005f);
	TargetFormat({3, 0, 0, 14, 2}, {{0.5f, 0.25f, 9, 9}}, {{0.5f, 0.25f, 0, 1}}, "target_rg8", 0.005f);
}

// Discard: odd columns keep the old colour.
PSM_TEST(pixel_kill) {
	CONF_START();
	const auto t = NewTarget(32, 32);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 1, 1}});
	c.Cx(Pm4::SPI_PS_INPUT_ENA, 0x302u); // persp centre, pos x, y
	c.Cx(Pm4::SPI_PS_INPUT_ADDR, 0x302u);
	c.Cx(Pm4::DB_SHADER_CONTROL, (1u << 4u) | (1u << 6u)); // KILL_ENABLE
	c.Vs(CONF_VS(vs_full), W({0.0f}));
	c.Ps(CONF_PS(ps_kill), W({1, 0, 0, 1}));
	c.DrawAuto(3);
	const auto img = Render(c, t, "pixel_kill");
	for (uint32_t x = 0; x < 32; x++) EXPECT_RECT(img, x, 0, x + 1, 32, {{(x & 1) == 0 ? 1.0f : 0.0f, 0, (x & 1) == 0 ? 0.0f : 1.0f, 1}});
}

// --- depth ----------------------------------------------------------------------------------------

struct DepthTarget {
	uint64_t address;
	uint32_t w, h;
};
static DepthTarget NewDepth(uint32_t w, uint32_t h) { return {Alloc(128ull * 128 * 4, 65536), w, h}; }

// Conventional depth: clear to 1, a near quad, then a far full-screen draw behind it.
PSM_TEST(depth_less) {
	CONF_START();
	const auto t = NewTarget(64, 64);
	const auto d = NewDepth(64, 64);
	Cmd        c = Begin(t);
	c.Depth(d.address, 64, 64, 7, true, true, 1.0f); // clear draw
	Fill(c, {{0, 0, 0, 1}}, 1.0f);
	c.Depth(d.address, 64, 64, 1, true); // less
	c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 0, 1, 0.25f), 6));
	c.Ps(CONF_PS(ps_color), W({1, 0, 0, 1}));
	c.DrawAuto(6);
	Fill(c, {{0, 1, 0, 1}}, 0.5f);
	Fill(c, {{0, 0, 1, 1}}, 0.75f); // behind both
	const auto img = Render(c, t, "depth_less");
	EXPECT_RECT(img, 0, 0, 32, 64, {{1, 0, 0, 1}});
	EXPECT_RECT(img, 32, 0, 64, 64, {{0, 1, 0, 1}});
}

// Reverse Z: clear to 0, greater-equal; a draw without depth writes does not occlude.
PSM_TEST(depth_reverse_z) {
	CONF_START();
	const auto t = NewTarget(64, 64);
	const auto d = NewDepth(64, 64);
	Cmd        c = Begin(t);
	c.Depth(d.address, 64, 64, 7, true, true, 0.0f);
	Fill(c, {{0, 0, 0, 1}}, 0.0f);
	c.Depth(d.address, 64, 64, 6, true); // greater-equal, write
	c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 0, 1, 0.75f), 6));
	c.Ps(CONF_PS(ps_color), W({1, 0, 0, 1}));
	c.DrawAuto(6);
	c.Depth(d.address, 64, 64, 6, false); // no write
	Fill(c, {{0, 1, 0, 1}}, 0.5f);
	c.Depth(d.address, 64, 64, 6, true);
	Fill(c, {{0, 0, 1, 1}}, 0.25f); // in front of the cleared depth, behind the red quad
	const auto img = Render(c, t, "depth_reverse_z");
	EXPECT_RECT(img, 0, 0, 32, 64, {{1, 0, 0, 1}});
	EXPECT_RECT(img, 32, 0, 64, 64, {{0, 0, 1, 1}});
}

// The viewport's depth range: z = 0..1 becomes 0.5..1.
PSM_TEST(depth_viewport_range) {
	CONF_START();
	const auto t = NewTarget(32, 32);
	const auto d = NewDepth(32, 32);
	Cmd        c = Begin(t);
	c.Depth(d.address, 32, 32, 7, true, true, 0.4f);
	Fill(c, {{0, 0, 0, 1}}, 0.4f);
	c.Depth(d.address, 32, 32, 4, false); // greater
	Fill(c, {{1, 0, 0, 1}}, 0.1f);        // 0.1 > 0.4: no
	c.Viewport(32, 32, true, 0.5f, 1.0f);
	c.Scissor(16, 0, 16, 32);
	Fill(c, {{0, 1, 0, 1}}, 0.1f); // 0.55 > 0.4: yes
	const auto img = Render(c, t, "depth_viewport_range");
	EXPECT_RECT(img, 0, 0, 16, 32, {{0, 0, 0, 1}});
	EXPECT_RECT(img, 16, 0, 32, 32, {{0, 1, 0, 1}});
}

// A depth buffer read as a texture (shadow maps).
PSM_TEST(depth_then_sampled) {
	CONF_START();
	const auto t = NewTarget(64, 64);
	const auto d = NewDepth(64, 64);
	Cmd        c = Begin(t);
	c.Depth(d.address, 64, 64, 7, true, true, 1.0f);
	Fill(c, {{0, 0, 0, 1}}, 1.0f);
	c.Depth(d.address, 64, 64, 7, true);
	c.Scissor(0, 0, 32, 64);
	Fill(c, {{0, 0, 0, 1}}, 0.25f);
	Cmd::Target as;
	as.address = d.address, as.w = 64, as.h = 64, as.format = F32_FLOAT, as.tile = 0x18;
	const auto img = Render(c, as, "depth_then_sampled");
	EXPECT_RECT(img, 0, 0, 32, 64, {{0.25f, 0, 0, 1}});
	EXPECT_RECT(img, 32, 0, 64, 64, {{1, 0, 0, 1}});
}

// Pixel shader depth export.
PSM_TEST(depth_export) {
	CONF_START();
	const auto t = NewTarget(32, 32);
	const auto d = NewDepth(32, 32);
	Cmd        c = Begin(t);
	c.Depth(d.address, 32, 32, 7, true, true, 1.0f);
	Fill(c, {{0, 0, 0, 1}}, 1.0f);
	c.Depth(d.address, 32, 32, 7, true);
	c.Cx(Pm4::DB_SHADER_CONTROL, 1u | (0u << 4u)); // Z_EXPORT_ENABLE, late Z
	c.Cx(Pm4::SPI_SHADER_Z_FORMAT, 1u);            // 32_R
	c.Vs(CONF_VS(vs_full), W({0.9f}));
	c.Ps(CONF_PS(ps_depth), W({0.3f, 0, 0, 0, 1, 1, 1, 1}));
	c.DrawAuto(3);
	c.Cx(Pm4::DB_SHADER_CONTROL, 1u << 4u);
	c.Cx(Pm4::SPI_SHADER_Z_FORMAT, 0u);
	c.Depth(d.address, 32, 32, 4, false); // greater than what is stored (0.3)
	Fill(c, {{0, 1, 0, 1}}, 0.5f);
	c.Depth(d.address, 32, 32, 1, false);
	Fill(c, {{1, 0, 0, 1}}, 0.5f); // less: no
	EXPECT_ALL(Render(c, t, "depth_export"), {{0, 1, 0, 1}});
}

// --- indirect -------------------------------------------------------------------------------------

// DRAW_INDIRECT: {vertices, instances, first vertex, first instance}; the first vertex selects the green quad.
PSM_TEST(indirect_draw_auto) {
	CONF_START();
	const auto t = NewTarget(64, 32);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	std::vector<Vertex> v;
	for (int k = 0; k < 2; k++) {
		const float        x      = k == 0 ? -1.0f : 0.0f;
		const std::pair<float, float> q[] = {{0, 1}, {1, 1}, {0, -1}, {0, -1}, {1, 1}, {1, -1}};
		for (const auto& [dx, y] : q) v.push_back({{x + dx, y, 0, 1}, {k == 0 ? 1.0f : 0.0f, k == 0 ? 0.0f : 1.0f, 0, 1}});
	}
	const uint32_t args[] = {6, 1, 6, 0};
	c.Vs(CONF_VS(vs_pull), VertexSharp(Upload(v.data(), v.size() * sizeof(Vertex)), 12));
	c.Ps(CONF_PS(ps_attr), {0u});
	c.DrawIndirect(Upload(args, sizeof args), false);
	const auto img = Render(c, t, "indirect_draw_auto");
	EXPECT_RECT(img, 0, 0, 32, 32, {{0, 0, 0, 1}});
	EXPECT_RECT(img, 32, 0, 64, 32, {{0, 1, 0, 1}});
}

// DRAW_INDEX_INDIRECT: {indices, instances, first index, base vertex, first instance}.
PSM_TEST(indirect_draw_indexed) {
	CONF_START();
	const auto t = NewTarget(64, 32);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	std::vector<Vertex> v;
	for (int k = 0; k < 2; k++) {
		for (int i = 0; i < 4; i++) {
			v.push_back({{(k == 0 ? -1.0f : 0.0f) + static_cast<float>(i & 1), (i & 2) != 0 ? -1.0f : 1.0f, 0, 1}, {k == 0 ? 1.0f : 0.0f, k == 0 ? 0.0f : 1.0f, 0, 1}});
		}
	}
	const uint16_t idx[]  = {3, 3, 3, 0, 1, 2, 2, 1, 3};
	const uint32_t args[] = {6, 1, 3, 4, 0};
	c.Vs(CONF_VS(vs_pull), VertexSharp(Upload(v.data(), v.size() * sizeof(Vertex)), 8));
	c.Ps(CONF_PS(ps_attr), {0u});
	c.IndexBase(Upload(idx, sizeof idx), 9, 0);
	c.DrawIndirect(Upload(args, sizeof args), true);
	const auto img = Render(c, t, "indirect_draw_indexed");
	EXPECT_RECT(img, 0, 0, 32, 32, {{0, 0, 0, 1}});
	EXPECT_RECT(img, 32, 0, 64, 32, {{0, 1, 0, 1}});
}

// The GPU writes the indirect arguments just before the draw reads them.
PSM_TEST(indirect_draw_gpu_args) {
	CONF_START();
	const auto     t    = NewTarget(32, 32);
	const uint64_t args = Alloc(64, 256);
	Cmd            c    = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	const uint32_t src[] = {3 ^ 5, 1 ^ 5, 0 ^ 5, 0 ^ 5};
	c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(Upload(src, sizeof src), 4, 4, F32_UINT)), W(BufferSharp(args, 4, 4, F32_UINT)), {5u}}), 64, 1, 1, 1);
	c.Dispatch(1, 1, 1);
	c.Barrier();
	c.Vs(CONF_VS(vs_full), W({0.0f}));
	c.Ps(CONF_PS(ps_color), W({0, 1, 1, 1}));
	c.DrawIndirect(args, false);
	EXPECT_ALL(Render(c, t, "indirect_draw_gpu_args"), {{0, 1, 1, 1}});
}

// --- NGG (mesh) ----------------------------------------------------------------------------------

// 20 quads in columns through a native NGG program with culling: the ones left of x = -0.5 are exported as null primitives.
static void Ngg(const char* name, int kind) {
	const auto          t = NewTarget(160, 32);
	Cmd                 c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	std::vector<Vertex> v;
	std::vector<uint16_t> idx;
	for (uint32_t q = 0; q < 20; q++) {
		const float x0 = -1 + q * 0.1f, x1 = x0 + 0.1f, r = q / 19.0f;
		const std::pair<float, float> list[] = {{x0, 1}, {x1, 1}, {x0, -1}, {x0, -1}, {x1, 1}, {x1, -1}};
		const std::pair<float, float> corners[] = {{x0, 1}, {x1, 1}, {x0, -1}, {x1, -1}};
		if (kind == 1) {
			const auto base = static_cast<uint16_t>(v.size());
			for (const auto& [x, y] : corners) v.push_back({{x, y, 0, 1}, {r, 1 - r, 0.5f, 1}});
			for (const int i : {0, 1, 2, 2, 1, 3}) idx.push_back(static_cast<uint16_t>(base + i));
		} else {
			for (const auto& [x, y] : list) v.push_back({{x, y, 0, 1}, {r, 1 - r, 0.5f, 1}});
		}
	}
	const auto user = VertexSharp(Upload(v.data(), v.size() * sizeof(Vertex)), static_cast<uint32_t>(v.size()), 0.0f);
	c.Vs(CONF_VS(vs_ngg), user);
	c.Ngg(static_cast<uint32_t>(user.size()), 256, 16, 48);
	c.Ps(CONF_PS(ps_attr), {0u});
	if (kind == 1) c.DrawIndexed(Upload(idx.data(), idx.size() * 2), static_cast<uint32_t>(idx.size()), 0);
	else c.DrawAuto(static_cast<uint32_t>(v.size()));
	const auto img = Render(c, t, name);
	for (uint32_t q = 0; q < 20; q++) {
		const float r = q / 19.0f;
		const bool  culled = -1 + q * 0.1f < -0.5001f;
		EXPECT_RECT(img, q * 8 + 1, 0, q * 8 + 7, 32, {{culled ? 0 : r, culled ? 0 : 1 - r, culled ? 0 : 0.5f, 1}});
		if (PsmTest::Failures() > 4) break;
	}
}
PSM_TEST(ngg_draw_auto) {
	CONF_START();
	Ngg("ngg_draw_auto", 0);
}
PSM_TEST(ngg_draw_indexed) {
	CONF_START();
	Ngg("ngg_draw_indexed", 1);
}
PSM_TEST(ngg_instanced) {
	CONF_START();
	const auto t = NewTarget(64, 32);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	const auto user = VertexSharp(Quad(-0.4f, -1, -0.2f, 1), 6, 0.5f);
	c.Vs(CONF_VS(vs_ngg), user);
	c.Ngg(static_cast<uint32_t>(user.size()), 256, 16, 48);
	c.Ps(CONF_PS(ps_color), W({1, 0, 0, 1}));
	c.Instances(2);
	c.DrawAuto(6);
	c.Instances(1);
	const auto img = Render(c, t, "ngg_instanced");
	EXPECT_RECT(img, 20, 0, 25, 32, {{1, 0, 0, 1}});
	EXPECT_RECT(img, 36, 0, 41, 32, {{1, 0, 0, 1}});
	EXPECT_RECT(img, 27, 0, 35, 32, {{0, 0, 0, 1}});
}

// A geometry shader (merged ES + GS): every point becomes a quad, 20 points in a group of two waves.
static void GsQuads(const char* name, uint32_t points, bool instanced) {
	const auto t = NewTarget(64, 32);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 1, 1}});
	std::vector<Vertex> v;
	for (uint32_t k = 0; k < points; k++) v.push_back({{-0.5f + 1.5f * k / points, -1, 0, 1}, {1, 1, 0, 1}});
	const auto user = Words({W(BufferSharp(Upload(v.data(), v.size() * sizeof(Vertex), 256), 32, points, F32x4_FLOAT)), W({1.5f / points, 2.0f})});
	c.Vs(CONF_VS(gs_quads), user);
	c.Cx(Pm4::VGT_SHADER_STAGES_EN, 0x2000u | (2u << 3u) | 0x20u); // + GS_EN
	c.Sh(Pm4::SPI_SHADER_PGM_RSRC1_GS, 3u | (0xc0u << 12u) | (1u << 21u) | (3u << 29u)); // GS VGPRs
	c.Sh(Pm4::SPI_SHADER_PGM_RSRC2_GS, (static_cast<uint32_t>(user.size()) << 1u) | (3u << 16u) | ((4096u / 128u) << 19u));
	c.Cx(Pm4::GE_MAX_OUTPUT_PER_SUBGROUP, 80u);
	c.Cx(Pm4::VGT_GS_MAX_VERT_OUT, 4u);
	c.Uc(Pm4::GE_CNTL, 20u | (20u << 9u));
	c.Uc(Pm4::VGT_PRIMITIVE_TYPE, 1u); // point list
	c.Ps(CONF_PS(ps_attr), {0u});
	if (instanced) c.Instances(2);
	c.DrawAuto(points);
	if (instanced) c.Instances(1);
	const auto img = Render(c, t, name);
	EXPECT_RECT(img, 17, 0, 64, 32, {{1, 1, 0, 1}});
	EXPECT_RECT(img, 0, 0, 15, 32, {{0, 0, 1, 1}});
}
PSM_TEST(gs_points_to_quads) {
	CONF_START();
	GsQuads("gs_points_to_quads", 20, false);
}
PSM_TEST(gs_points_many_groups) {
	CONF_START();
	GsQuads("gs_points_many_groups", 47, true);
}

// A program that puts out more than a Metal mesh threadgroup can (32 KiB): drawn all the same, the first time it may be missing.
PSM_TEST(ngg_too_large_for_one_group) {
	CONF_START();
	std::vector<Vertex> v;
	constexpr uint32_t  Quads = 60;
	for (uint32_t q = 0; q < Quads; q++) {
		const float x0 = -0.25f + 1.25f * q / Quads, x1 = -0.25f + 1.25f * (q + 1) / Quads;
		const Vertex a {{x0, 1, 0, 1}, {1, 0, 0, 1}}, b {{x1, 1, 0, 1}, {1, 0, 0, 1}}, d {{x0, -1, 0, 1}, {1, 0, 0, 1}}, e {{x1, -1, 0, 1}, {1, 0, 0, 1}};
		for (const auto& p : {a, b, d, d, b, e}) v.push_back(p);
	}
	const auto user = VertexSharp(Upload(v.data(), v.size() * sizeof(Vertex), 256), static_cast<uint32_t>(v.size()), 0.0f);
	Image      img;
	for (int k = 0; k < 3; k++) {
		const auto t = NewTarget(64, 32);
		Cmd        c = Begin(t);
		Fill(c, {{0, 0, 1, 1}});
		c.Vs(CONF_VS(vs_ngg_wide), user);
		c.Ngg(static_cast<uint32_t>(user.size()), 1024, 60, 180);
		c.Ps(CONF_PS(ps_color), W({1, 0, 0, 1}));
		c.DrawAuto(static_cast<uint32_t>(v.size()));
		img = Render(c, t, "ngg_too_large_for_one_group");
	}
	EXPECT_RECT(img, 25, 0, 64, 32, {{1, 0, 0, 1}});
	EXPECT_RECT(img, 0, 0, 23, 32, {{0, 0, 1, 1}});
}

// The NGG program drawn by an indexed indirect record: known to the CPU, or written by the GPU just before.
static void NggIndirect(const char* name, bool gpu_args) {
	const auto t = NewTarget(64, 32);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	std::vector<Vertex> v;
	for (uint32_t k = 0; k < 2; k++) {
		const float x0 = k == 0 ? -0.4f : 0.2f, x1 = x0 + 0.4f;
		for (const auto& [x, y] : {std::pair<float, float> {x0, 1}, {x1, 1}, {x0, -1}, {x1, -1}}) v.push_back({{x, y, 0, 1}, {1, static_cast<float>(k), 0, 1}});
	}
	const uint16_t idx[]  = {7, 7, 7, 0, 1, 2, 2, 1, 3};
	const uint32_t args[] = {6, 1, 3, 4, 0}; // base vertex 4: the second quad
	uint64_t       record = Upload(args, sizeof args, 256);
	if (gpu_args) {
		const uint64_t written = Alloc(64, 256);
		c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(record, 4, 5, F32_UINT)), W(BufferSharp(written, 4, 5, F32_UINT)), {0u}}), 64, 1, 1, 1);
		c.Dispatch(1, 1, 1);
		c.Barrier();
		record = written;
	}
	const auto user = VertexSharp(Upload(v.data(), v.size() * sizeof(Vertex)), 8, 0.0f);
	c.Vs(CONF_VS(vs_ngg), user);
	c.Ngg(static_cast<uint32_t>(user.size()), 256, 16, 48);
	c.Ps(CONF_PS(ps_attr), {0u});
	c.IndexBase(Upload(idx, sizeof idx), 9, 0);
	c.DrawIndirect(record, true);
	const auto img = Render(c, t, name);
	EXPECT_RECT(img, 40, 0, 50, 32, {{1, 1, 0, 1}});
	EXPECT_RECT(img, 0, 0, 38, 32, {{0, 0, 0, 1}});
	EXPECT_RECT(img, 52, 0, 64, 32, {{0, 0, 0, 1}});
}
PSM_TEST(ngg_indirect) {
	CONF_START();
	NggIndirect("ngg_indirect", false);
}
PSM_TEST(ngg_indirect_gpu_args) {
	CONF_START();
	NggIndirect("ngg_indirect_gpu_args", true);
}

// Garbage in an indirect record of an NGG draw: nothing sensible to draw, but no hang and no fault; the next draw is right.
PSM_TEST(ngg_indirect_garbage) {
	CONF_START();
	// Not asked of the reference; and only on a machine without a display (a box), or asked for: a library that lets such a
	// draw through hangs the GPU, and with it the desktop.
	if (!IsPsm() || (std::getenv("PSM_CONF_HEADLESS") == nullptr && std::getenv("PSM_CONF_GARBAGE") == nullptr)) { PsmTest::Skipped() = true; return; }
	const auto     t = NewTarget(64, 32);
	const uint32_t records[][5] = {{0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu}, {0x7fffffffu, 1, 0, 0, 0}, {6, 0x7fffffffu, 0, 0, 0},
	                               {6, 1, 0xdeadbeefu, 0x12345678u, 0}, {0x00010000u, 0x00010000u, 0, 0, 0}};
	const uint16_t idx[] = {0, 1, 2, 2, 1, 3};
	const uint64_t v = Quad(-1, -1, 1, 1);
	for (const auto& record : records) {
		for (const bool gpu : {false, true}) {
			Cmd c = Begin(t);
			Fill(c, {{0, 0, 1, 1}});
			uint64_t a = Upload(record, sizeof record, 256);
			if (gpu) {
				const uint64_t written = Alloc(64, 256);
				c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(a, 4, 5, F32_UINT)), W(BufferSharp(written, 4, 5, F32_UINT)), {0u}}), 64, 1, 1, 1);
				c.Dispatch(1, 1, 1);
				c.Barrier();
				a = written;
			}
			const auto user = VertexSharp(v, 6, 0.0f);
			c.Vs(CONF_VS(vs_ngg), user);
			c.Ngg(static_cast<uint32_t>(user.size()), 256, 16, 48);
			c.Ps(CONF_PS(ps_color), W({1, 0, 0, 1}));
			c.IndexBase(Upload(idx, sizeof idx), 6, 0);
			c.DrawIndirect(a, true);
			Cmd d = Begin(t);
			Fill(d, {{0, 1, 0, 1}});
			c.w.insert(c.w.end(), d.w.begin(), d.w.end());
			EXPECT_ALL(Render(c, t, "ngg_indirect_garbage"), {{0, 1, 0, 1}});
		}
	}
}

// DRAW_INDIRECT_MULTI with a count in memory below the maximum: the records past it draw nothing.
static void Multi(const char* name, bool gpu_count) {
	const auto t = NewTarget(64, 32);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	std::vector<Vertex> v;
	for (uint32_t k = 0; k < 4; k++) {
		const float x0 = -1 + k * 0.5f, x1 = x0 + 0.5f;
		const std::pair<float, float> q[] = {{x0, 1}, {x1, 1}, {x0, -1}, {x0, -1}, {x1, 1}, {x1, -1}};
		for (const auto& [x, y] : q) v.push_back({{x, y, 0, 1}, {1, k / 4.0f, 0, 1}});
	}
	uint32_t args[4][4];
	for (uint32_t k = 0; k < 4; k++) args[k][0] = 6, args[k][1] = 1, args[k][2] = k * 6, args[k][3] = 0;
	uint64_t count = 0;
	const uint32_t three[] = {3, 0, 0, 0};
	if (gpu_count) {
		count = Alloc(64, 256);
		c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(Upload(three, 16), 4, 4, F32_UINT)), W(BufferSharp(count, 4, 4, F32_UINT)), {0u}}), 64, 1, 1, 1);
		c.Dispatch(1, 1, 1);
		c.Barrier();
	} else {
		count = Upload(three, 16);
	}
	c.Vs(CONF_VS(vs_pull), VertexSharp(Upload(v.data(), v.size() * sizeof(Vertex)), 24));
	c.Ps(CONF_PS(ps_attr), {0u});
	const uint64_t a = Upload(args, sizeof args, 256);
	c.Packet(Pm4::IT_SET_BASE, {1u, static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32u)});
	c.Packet(Pm4::IT_DRAW_INDIRECT_MULTI, {0u, Pm4::SH_NOP, Pm4::SH_NOP, Pm4::SH_NOP | (1u << 30u), 4u, static_cast<uint32_t>(count), static_cast<uint32_t>(count >> 32u), 16u, 2u});
	const auto img = Render(c, t, name);
	for (uint32_t k = 0; k < 4; k++) EXPECT_RECT(img, k * 16, 0, k * 16 + 16, 32, {{k < 3 ? 1.0f : 0.0f, k < 3 ? k / 4.0f : 0.0f, 0, 1}});
}
PSM_TEST(indirect_multi_count) {
	CONF_START();
	Multi("indirect_multi_count", false);
}
PSM_TEST(indirect_multi_gpu_count) {
	CONF_START();
	Multi("indirect_multi_gpu_count", true);
}

// --- whole frames ---------------------------------------------------------------------------------

// The same frame three times gives the same bytes; the state of one frame does not leak into the next.
PSM_TEST(frame_repeats) {
	CONF_START();
	const auto         t = NewTarget(64, 64);
	const auto         d = NewDepth(64, 64);
	std::vector<float> first;
	const uint64_t     quad = Quad(-0.7f, -0.6f, 0.5f, 0.8f, 0.25f);
	for (int frame = 0; frame < 3; frame++) {
		Cmd c = Begin(t);
		c.Depth(d.address, 64, 64, 7, true, true, 1.0f);
		Fill(c, {{0.1f, 0.2f, 0.3f, 1}}, 1.0f);
		c.Depth(d.address, 64, 64, 1, true);
		c.Vs(CONF_VS(vs_pull), VertexSharp(quad, 6));
		c.Ps(CONF_PS(ps_attr), {0u});
		c.DrawAuto(6);
		c.Cx(Pm4::CB_BLEND0_CONTROL, 4u | (5u << 8u) | (1u << 30u));
		Fill(c, {{1, 0, 0, 0.3f}}, 0.5f);
		const auto img = Render(c, t, "frame_repeats");
		if (frame == 0) first = img.px;
		PSM_CHECK(std::memcmp(first.data(), img.px.data(), first.size() * 4) == 0);
	}
}

// A draw with a primitive type nobody supports must not stop the timeline: the label and later draws still come.
PSM_TEST(unsupported_is_skipped) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const auto t = NewTarget(32, 32);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 1, 1}});
	c.Uc(Pm4::VGT_PRIMITIVE_TYPE, 11u); // line strip with adjacency
	Fill(c, {{1, 0, 0, 1}});
	c.Uc(Pm4::VGT_PRIMITIVE_TYPE, 4u);
	c.Scissor(0, 0, 16, 32);
	Fill(c, {{0, 1, 0, 1}});
	const auto img = Render(c, t, "unsupported_is_skipped");
	EXPECT_RECT(img, 0, 0, 16, 32, {{0, 1, 0, 1}});
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
