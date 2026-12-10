// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_case.h"

#include <utility>
using namespace Conf;

// A 64 x 16 RGBA8 linear texture (256 bytes a row): texel (x, y) = (x, y, x ^ y, 255).
static uint64_t LinearTexture(uint32_t add = 0) {
	std::vector<uint8_t> px(64 * 16 * 4);
	for (uint32_t y = 0; y < 16; y++) {
		for (uint32_t x = 0; x < 64; x++) {
			uint8_t* p = &px[(y * 64 + x) * 4];
			p[0] = static_cast<uint8_t>(x + add), p[1] = static_cast<uint8_t>(y), p[2] = static_cast<uint8_t>(x ^ y), p[3] = 255;
		}
	}
	return Upload(px.data(), px.size(), 65536);
}
static Cmd::Target AsTarget(uint64_t a, uint32_t w, uint32_t h, uint32_t format, uint32_t tile) {
	Cmd::Target t;
	t.address = a, t.w = w, t.h = h, t.format = format, t.tile = tile;
	return t;
}
static void ExpectLinear(const char* file, int line, const Image& img, uint32_t add = 0) {
	for (const auto& [x, y] : {std::pair<uint32_t, uint32_t> {0, 0}, {1, 0}, {63, 0}, {0, 15}, {63, 15}, {17, 9}}) {
		ExpectAt(file, line, img, x, y, {{(x + add) / 255.0f, y / 255.0f, (x ^ y) / 255.0f, 1}});
	}
}

// image_load of a linear texture the CPU wrote.
PSM_TEST(texture_load_linear) {
	CONF_START();
	Cmd        c;
	const auto img = Render(c, AsTarget(LinearTexture(), 64, 16, F8888_UNORM, 0), "texture_load_linear");
	ExpectLinear(__FILE__, __LINE__, img);
}

// The CPU rewrites the texture between two submits.
PSM_TEST(texture_rewritten_by_cpu) {
	CONF_START();
	const uint64_t a = LinearTexture();
	Cmd            c;
	ExpectLinear(__FILE__, __LINE__, Render(c, AsTarget(a, 64, 16, F8888_UNORM, 0), "texture_rewritten_0"));
	auto* p = HostAs<uint8_t>(a);
	CpuReads(a, 64 * 16 * 4);
	for (uint32_t i = 0; i < 64 * 16; i++) p[i * 4] = static_cast<uint8_t>(i % 64 + 100);
	CpuWrote(a, 64 * 16 * 4);
	Cmd d;
	ExpectLinear(__FILE__, __LINE__, Render(d, AsTarget(a, 64, 16, F8888_UNORM, 0), "texture_rewritten_1"), 100);
}

// image_store into a texture, then image_load of it: in one submit, and again in the next one.
PSM_TEST(texture_store_load) {
	CONF_START();
	const auto t = NewTarget(32, 32, Rgba16F);
	Cmd        c;
	c.Cs(CONF_CS(cs_image_fill), Words({W(TextureSharp(t.address, 32, 32, t.format, t.tile)), W({0.5f, 2, -1, 1})}), 8, 8, 1, 2);
	c.Dispatch(4, 4, 1);
	EXPECT_ALL(Render(c, t, "texture_store_load_0"), {{0.5f, 2, -1, 1}});
	Cmd d;
	EXPECT_ALL(Render(d, t, "texture_store_load_1"), {{0.5f, 2, -1, 1}});
}

// A target drawn in one submit, read in the next one (no ordering inside of a command buffer involved).
PSM_TEST(target_read_next_submit) {
	CONF_START();
	const auto t = NewTarget(32, 32);
	Cmd        c = Begin(t);
	Fill(c, {{1, 0.5f, 0.25f, 1}});
	PSM_CHECK(SubmitAndWait(c.w));
	Cmd d;
	EXPECT_ALL(Render(d, t, "target_read_next_submit"), {{1, 0.5f, 0.25f, 1}});
}

// A draw samples a CPU-written texture: every texel through a point sampler, 1:1.
PSM_TEST(texture_sample_point) {
	CONF_START();
	const auto t = NewTarget(64, 16);
	Cmd        c = Begin(t);
	c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 1), 6));
	c.Ps(CONF_PS(ps_tex), Words({W(TextureSharp(LinearTexture(), 64, 16, F8888_UNORM, 0)), W(SamplerSharp(false))}));
	c.DrawAuto(6);
	ExpectLinear(__FILE__, __LINE__, Render(c, t, "texture_sample_point"));
}

// Linear filtering: a 2-texel gradient (0 and 1) over 64 pixels.
PSM_TEST(texture_sample_linear) {
	CONF_START();
	std::vector<uint32_t> px(64 * 2, 0xff000000u);
	px[1] = px[65] = 0xffffffffu;
	const auto t = NewTarget(64, 16, Rgba16F);
	Cmd        c = Begin(t);
	c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 1), 6));
	c.Ps(CONF_PS(ps_tex), Words({W(TextureSharp(Upload(px.data(), px.size() * 4, 65536), 2, 2, F8888_UNORM, 0)), W(SamplerSharp(true))}));
	c.DrawAuto(6);
	const auto img = Render(c, t, "texture_sample_linear");
	for (const uint32_t x : {2u, 20u, 31u, 40u, 60u}) {
		const float u = (x + 0.5f) / 64 * 2 - 0.5f, e = std::fmin(1, std::fmax(0, u));
		Conf::ExpectAt(__FILE__, __LINE__, img, x, 8, {{e, e, e, 1}}, 0.01f);
	}
}

// The T#'s component selects: B G R 1.
PSM_TEST(texture_swizzle) {
	CONF_START();
	Cmd            c;
	const auto     t      = AsTarget(LinearTexture(), 64, 16, F8888_UNORM, 0);
	const uint64_t buffer = CopyOut(c, t, 6u | (5u << 3u) | (4u << 6u) | (1u << 9u));
	PSM_CHECK(SubmitAndWait(c.w));
	const auto img = Fetch(buffer, 64, 16, "texture_swizzle");
	EXPECT_PX(img, 5, 9, {{(5 ^ 9) / 255.0f, 9 / 255.0f, 5 / 255.0f, 1}});
}

// A target sampled by a draw into another target, then sampled while the first one is drawn again.
PSM_TEST(target_then_sampled) {
	CONF_START();
	const auto a = NewTarget(64, 16), b = NewTarget(64, 16);
	Cmd        c = Begin(a);
	c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 1), 6));
	c.Ps(CONF_PS(ps_tex), Words({W(TextureSharp(LinearTexture(), 64, 16, F8888_UNORM, 0)), W(SamplerSharp(false))}));
	c.DrawAuto(6);
	c.Barrier();
	c.Color(0, b);
	c.Ps(CONF_PS(ps_tex), Words({W(TextureSharp(a.address, 64, 16, a.format, a.tile)), W(SamplerSharp(false))}));
	c.DrawAuto(6);
	c.Barrier();
	c.Color(0, a);
	Fill(c, {{1, 1, 1, 1}}); // must not change what b already holds
	const uint64_t oa = CopyOut(c, a), ob = CopyOut(c, b);
	PSM_CHECK(SubmitAndWait(c.w));
	ExpectLinear(__FILE__, __LINE__, Fetch(ob, 64, 16, "target_then_sampled"));
	EXPECT_ALL(Fetch(oa, 64, 16, "target_then_sampled_a"), {{1, 1, 1, 1}});
}

// A compute shader fills a texture, a draw samples it in the same submit.
PSM_TEST(compute_image_then_sampled) {
	CONF_START();
	const auto a = NewTarget(32, 32), b = NewTarget(32, 32);
	Cmd        c = Begin(b);
	c.Cs(CONF_CS(cs_image_fill), Words({W(TextureSharp(a.address, 32, 32, a.format, a.tile)), W({1, 0.4f, 0.2f, 1})}), 8, 8, 1, 2);
	c.Dispatch(4, 4, 1);
	c.Barrier();
	c.Vs(CONF_VS(vs_full), W({0.0f}));
	c.Ps(CONF_PS(ps_tex), Words({W(TextureSharp(a.address, 32, 32, a.format, a.tile)), W(SamplerSharp(false))}));
	c.DrawAuto(3);
	EXPECT_ALL(Render(c, b, "compute_image_then_sampled"), {{1, 0.4f, 0.2f, 1}});
}

// A draw, then a compute shader overwrites the target, then a draw blends on top: the three in order.
PSM_TEST(draw_compute_draw) {
	CONF_START();
	const auto t = NewTarget(32, 32);
	Cmd        c = Begin(t);
	Fill(c, {{1, 0, 0, 1}});
	c.Barrier();
	c.Cs(CONF_CS(cs_image_fill), Words({W(TextureSharp(t.address, 32, 32, t.format, t.tile)), W({0, 0.5f, 0, 1})}), 8, 8, 1, 2);
	c.Dispatch(2, 4, 1); // the left half
	c.Barrier();
	c.Cx(Pm4::CB_BLEND0_CONTROL, 1u | (1u << 8u) | (1u << 30u));
	Fill(c, {{0, 0, 0.5f, 0}});
	const auto img = Render(c, t, "draw_compute_draw");
	EXPECT_RECT(img, 0, 0, 16, 32, {{0, 0.5f, 0.5f, 1}});
	EXPECT_RECT(img, 16, 0, 32, 32, {{1, 0, 0.5f, 1}});
}

// --- psm against kk only: random guest bytes through every tile mode and format -------------------
// What the layouts decode to is not checked here (the reference's bytes are: conf.sh diff), only that it is the same
// picture again when it is read twice and that it is not empty.
struct Layout {
	const char* name;
	uint32_t    format, tile, bpe, w, h;
};
static void Tiled(const Layout& l) {
	const uint64_t       size = 1ull << 20u;
	std::vector<uint8_t> px(size);
	uint32_t             s = 0x12345u;
	for (auto& b : px) s = s * 1664525u + 1013904223u, b = static_cast<uint8_t>(s >> 24u);
	// Half and full floats: no NaN/infinity (bit 14 of each half, bit 30 of each float cleared).
	if (l.format == F16x4_FLOAT) for (size_t i = 1; i < size; i += 2) px[i] &= 0xbfu;
	if (l.format == F32x4_FLOAT || l.format == F32_FLOAT) for (size_t i = 3; i < size; i += 4) px[i] &= 0xbfu;
	const uint64_t a = Upload(px.data(), size, 65536);
	Cmd            c;
	const auto     img = Render(c, AsTarget(a, l.w, l.h, l.format, l.tile), l.name);
	bool           any = false;
	for (const float f : img.px) any = any || (f != 0.0f && f != 1.0f);
	PSM_CHECK(any);
}
PSM_TEST(tiled_rgba8) {
	CONF_START();
	Tiled({"tiled_rgba8_linear", F8888_UNORM, 0x00, 4, 64, 64});
	Tiled({"tiled_rgba8_256b", F8888_UNORM, 0x01, 4, 72, 40});
	Tiled({"tiled_rgba8_4k", F8888_UNORM, 0x05, 4, 72, 40});
	Tiled({"tiled_rgba8_64k", F8888_UNORM, 0x09, 4, 200, 152});
	Tiled({"tiled_rgba8_rt", F8888_UNORM, 0x1b, 4, 200, 152});
}
PSM_TEST(tiled_wide) {
	CONF_START();
	Tiled({"tiled_rgba16f_64k", F16x4_FLOAT, 0x09, 8, 200, 104});
	Tiled({"tiled_rgba16f_rt", F16x4_FLOAT, 0x1b, 8, 200, 104});
	Tiled({"tiled_rgba32f_64k", F32x4_FLOAT, 0x09, 16, 104, 104});
}
PSM_TEST(tiled_narrow) {
	CONF_START();
	Tiled({"tiled_r8_4k", 1, 0x05, 1, 200, 104});
	Tiled({"tiled_r8_64k", 1, 0x09, 1, 304, 304});
	Tiled({"tiled_rg8_64k", 14, 0x09, 2, 304, 152});
	Tiled({"tiled_r16f_64k", 13, 0x09, 2, 304, 152});
}
PSM_TEST(tiled_depth) {
	CONF_START();
	Tiled({"tiled_r32f_depth", F32_FLOAT, 0x18, 4, 200, 152});
	Tiled({"tiled_r16_depth", 7, 0x18, 2, 200, 152});
}
PSM_TEST(tiled_blocks) {
	CONF_START();
	Tiled({"tiled_bc1", 169, 0x09, 8, 256, 128});
	Tiled({"tiled_bc3", 173, 0x09, 16, 256, 128});
	Tiled({"tiled_bc4", 175, 0x09, 8, 256, 128});
	Tiled({"tiled_bc5", 177, 0x09, 16, 256, 128});
	Tiled({"tiled_bc7", 181, 0x09, 16, 256, 128});
	Tiled({"tiled_bc7_srgb", 182, 0x09, 16, 256, 128});
}
PSM_TEST(tiled_packed) {
	CONF_START();
	Tiled({"tiled_srgb8", 130, 0x09, 4, 128, 128});
	Tiled({"tiled_r11g11b10", 43, 0x00, 4, 64, 64});
	Tiled({"tiled_rgb10a2", 50, 0x09, 4, 128, 128});
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
