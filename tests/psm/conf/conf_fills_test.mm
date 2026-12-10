// psmetal conformance: the profile's stand-in fills (psm_fills.h), one listed program per case. The program
// identities are XXH3-64 of the test programs' own words (conf_shaders.h): a changed test program needs its new one.
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_case.h"

#include <cstdlib>
using namespace Conf;

// The library reads them once, at its first dispatch / draw.
static const bool g_env = [] {
	// cs_image_to_buffer, cs_volume_to_buffer (slices 8..11), cs_array_to_buffer's image (zero), cs_copy's source, ps_tex.
	setenv("KYTY_CS_INPUT_FILL", "acc9d3503b68b389:0:3e800000:3f000000:3f400000:3f800000,89903e4f6cffc041:0:3f000000:0:0:3f800000/8-11", 1);
	setenv("KYTY_CS_INPUT_FILL_UNLESS_WRITTEN", "acc9d3503b68b389", 1);
	setenv("KYTY_CS_INPUT_ZERO", "f7111245df3e4a07:0", 1);
	setenv("KYTY_GBCOPY_REMAP", "48x24=24x12", 1);
	setenv("KYTY_CS_PREFILL", "156a2f1673763153:0:12345678", 1);
	setenv("KYTY_PS_INPUT_STANDIN", "9d58c4cd669c03d9:0:3e800000:3f000000:3f400000:3f800000", 1);
	setenv("KYTY_PS_INPUT_STANDIN_ONLY", "1200000000", 1); // ExtraBase
	return true;
}();

static uint64_t GreyTexture(uint64_t at = 0) {
	const std::vector<uint32_t> px(64 * 16, 0xff333333u);
	if (at == 0) return Upload(px.data(), px.size() * 4, 65536);
	std::memcpy(Extra(at), px.data(), px.size() * 4);
	CpuWrote(at, px.size() * 4);
	return at;
}
static Cmd::Target Linear(uint64_t a) {
	Cmd::Target t;
	t.address = a, t.w = 64, t.h = 16, t.format = F8888_UNORM, t.tile = 0;
	return t;
}

// An image nobody but the CPU wrote reads as the listed words, in every dispatch.
PSM_TEST(fill_input_image) {
	CONF_START();
	PSM_CHECK(g_env);
	const auto t = Linear(GreyTexture());
	Cmd        c, d;
	EXPECT_ALL(Render(c, t, "fill_input_image_0"), {{0.25f, 0.5f, 0.75f, 1}});
	EXPECT_ALL(Render(d, t, "fill_input_image_1"), {{0.25f, 0.5f, 0.75f, 1}});
}

// An image another program wrote keeps what it wrote.
PSM_TEST(fill_yields_to_a_producer) {
	CONF_START();
	const auto t = NewTarget(32, 32, Rgba16F);
	Cmd        c;
	c.Cs(CONF_CS(cs_image_fill), Words({W(TextureSharp(t.address, 32, 32, t.format, t.tile)), W({0.5f, 2, -1, 1})}), 8, 8, 1, 2);
	c.Dispatch(4, 4, 1);
	EXPECT_ALL(Render(c, t, "fill_yields_to_a_producer"), {{0.5f, 2, -1, 1}});
}

// KYTY_GBCOPY_REMAP: the writer and the readers of a 10_10_10_2 texture of the listed size get the smaller one.
PSM_TEST(fill_gbcopy_extent) {
	CONF_START();
	const auto t = NewTarget(48, 24, {9, 0, 0, 50, 4}); // 10_10_10_2 UNORM
	Cmd        c;
	c.Cs(CONF_CS(cs_image_fill), Words({W(TextureSharp(t.address, 48, 24, t.format, t.tile)), W({1.0f, 0, 1.0f, 1})}), 8, 8, 1, 2);
	c.Dispatch(6, 3, 1);
	const auto img = Render(c, t, "fill_gbcopy_extent");
	EXPECT_RECT(img, 0, 0, 24, 12, {{1, 0, 1, 1}});
	EXPECT_RECT(img, 24, 0, 48, 24, {{0, 0, 0, 0}});
	EXPECT_RECT(img, 0, 12, 24, 24, {{0, 0, 0, 0}});
}

// Only the listed slices of a volume.
PSM_TEST(fill_volume_slices) {
	CONF_START();
	const uint64_t a     = Alloc(1 << 20, 65536);
	auto           sharp = TextureSharp(a, 16, 16, F16x4_FLOAT, 0x09);
	sharp.w[3] = (sharp.w[3] & 0x0fffffffu) | (10u << 28u);
	sharp.w[4] = 15u;
	Cmd c;
	c.Cs(CONF_CS(cs_volume_pattern), Words({W(sharp), W({0.25f}), {0u}}), 4, 4, 4, 3);
	c.Sh(Pm4::COMPUTE_PGM_RSRC2, (10u << 1u) | (7u << 7u) | (2u << 11u));
	c.Dispatch(4, 4, 4);
	uint64_t out[3];
	const uint32_t z[3] = {7, 11, 12};
	for (int i = 0; i < 3; i++) {
		out[i] = Alloc(16 * 16 * 16, 256);
		c.Barrier();
		c.Cs(CONF_CS(cs_volume_to_buffer), Words({W(sharp), W(BufferSharp(out[i], 16, 256, F32x4_FLOAT)), {16u, z[i]}}), 8, 8, 1, 2);
		c.Dispatch(2, 2, 1);
	}
	PSM_CHECK(SubmitAndWait(c.w));
	const auto below = Fetch(out[0], 16, 16), in = Fetch(out[1], 16, 16, "fill_volume_slices"), above = Fetch(out[2], 16, 16);
	EXPECT_PX(below, 5, 3, {{1.25f, 0.75f, 1.75f, 0.25f}});
	EXPECT_ALL(in, {{0.5f, 0, 0, 1}});
	EXPECT_PX(above, 5, 3, {{1.25f, 0.75f, 3.0f, 0.25f}});
}

// The listed image reads as zero.
PSM_TEST(fill_zero) {
	CONF_START();
	auto sharp = TextureSharp(GreyTexture(), 64, 16, F8888_UNORM, 0);
	sharp.w[3] = (sharp.w[3] & 0x0fffffffu) | (13u << 28u); // a 2D array of one layer
	const uint64_t out = Alloc(64 * 16 * 16, 256);
	Cmd            c;
	c.Cs(CONF_CS(cs_array_to_buffer), Words({W(sharp), W(BufferSharp(out, 16, 64 * 16, F32x4_FLOAT)), {64u, 0u}}), 8, 8, 1, 2);
	c.Dispatch(8, 2, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	EXPECT_ALL(Fetch(out, 64, 16, "fill_zero"), {{0, 0, 0, 0}});
}

// A buffer the program only reads gives the listed word; guest memory keeps its own.
PSM_TEST(fill_prefilled_buffer) {
	CONF_START();
	std::vector<uint32_t> words(64, 7u);
	const uint64_t        src = Upload(words.data(), 256, 256), dst = Alloc(256, 256);
	Cmd                   c;
	c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(src, 4, 64, F32_UINT)), W(BufferSharp(dst, 4, 64, F32_UINT)), {1u}}), 64, 1, 1, 1);
	c.Dispatch(1, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(dst, 256);
	for (int i = 0; i < 64; i++) {
		PSM_EQ(HostAs<uint32_t>(dst)[i], 0x12345679u);
		PSM_EQ(HostAs<uint32_t>(src)[i], 7u);
	}
}

// A pixel shader's texture is replaced where it names the _ONLY address, and nowhere else.
PSM_TEST(fill_pixel_standin) {
	CONF_START();
	PSM_CHECK(MapExtra(ExtraBase, 65536));
	GreyTexture(ExtraBase);
	const uint64_t other = GreyTexture();
	const auto     a = NewTarget(64, 16), b = NewTarget(64, 16);
	const auto     draw = [](Cmd& c, uint64_t texture) {
		c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 1), 6));
		c.Ps(CONF_PS(ps_tex), Words({W(TextureSharp(texture, 64, 16, F8888_UNORM, 0)), W(SamplerSharp(false))}));
		c.DrawAuto(6);
	};
	Cmd c = Begin(a), d = Begin(b);
	draw(c, ExtraBase);
	PSM_CHECK(SubmitAndWait(c.w));
	draw(d, other);
	PSM_CHECK(SubmitAndWait(d.w));
	// cs_image_to_buffer fills what it reads: the targets go out through the mip reader instead.
	const auto read = [](const Cmd::Target& t) {
		const uint64_t out = Alloc(uint64_t {t.w} * t.h * 16u, 256);
		Cmd            r;
		r.Cs(CONF_CS(cs_mip_to_buffer), Words({W(TextureSharp(t.address, t.w, t.h, t.format, t.tile)), W(BufferSharp(out, 16, t.w * t.h, F32x4_FLOAT)), {t.w, 0u}}), 8, 8, 1, 2);
		r.Dispatch((t.w + 7u) / 8u, (t.h + 7u) / 8u, 1);
		PSM_CHECK(SubmitAndWait(r.w));
		return Fetch(out, t.w, t.h);
	};
	EXPECT_ALL(read(a), {{0.25f, 0.5f, 0.75f, 1}});
	EXPECT_ALL(read(b), {{0.2f, 0.2f, 0.2f, 1}});
	UnmapExtra(ExtraBase, 65536);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
