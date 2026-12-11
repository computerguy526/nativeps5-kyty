// psmetal conformance: NPS5_PSM_HOLD_DISPATCH=1 (off by default): a dispatch in the middle of a render pass waits for the
// pass to end. Each case has draws before and behind it in one pass, and something that must not notice.
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_case.h"

#include <cmath>
#include <cstdlib>
using namespace Conf;

// The library reads it once.
static const bool g_env = [] {
	setenv("NPS5_PSM_HOLD_DISPATCH", "1", 0);
	setenv("NPS5_PSM_DEPTH_FEEDBACK", "1", 0);
	return true;
}();

static void FillCs(Cmd& c, uint64_t dst, uint32_t n, uint32_t value) {
	c.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(dst, 4, n, F32_UINT)), {value}}), 64, 1, 1, 1);
	c.Dispatch((n + 63) / 64, 1, 1);
}
static void CopyCs(Cmd& c, uint64_t src, uint64_t dst, uint32_t n) {
	c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(src, 4, n, F32_UINT)), W(BufferSharp(dst, 4, n, F32_UINT)), {0u}}), 64, 1, 1, 1);
	c.Dispatch((n + 63) / 64, 1, 1);
}
static void ImageCs(Cmd& c, const Cmd::Target& t, V4f colour) {
	c.Cs(CONF_CS(cs_image_fill), Words({W(TextureSharp(t.address, t.w, t.h, t.format, t.tile)), W({colour.v[0], colour.v[1], colour.v[2], colour.v[3]})}), 8, 8, 1, 2);
	c.Dispatch((t.w + 7) / 8, (t.h + 7) / 8, 1);
}
static int WrongWords(uint64_t a, uint32_t n, uint32_t first) {
	CpuReads(a, uint64_t {n} * 4);
	int bad = 0;
	for (uint32_t i = 0; i < n; i++) bad += HostAs<uint32_t>(a)[i] != first + i;
	return bad;
}
// One half of the target.
static void Half(Cmd& c, const Cmd::Target& t, bool right, V4f colour) {
	c.Scissor(right ? t.w / 2 : 0, 0, t.w / 2, t.h);
	Fill(c, colour);
}

// Nothing in the pass has to do with it; the CPU reads what it wrote afterwards, and what a second one did to that.
PSM_TEST(hold_unrelated) {
	CONF_START();
	const auto     t = NewTarget(64, 32);
	const uint64_t a = Alloc(4096), b = Alloc(4096);
	Cmd            c = Begin(t);
	Half(c, t, false, {{1, 0, 0, 1}});
	FillCs(c, a, 256, 100);
	c.Barrier();
	CopyCs(c, a, b, 256); // reads what the one before wrote
	c.Barrier();
	Half(c, t, true, {{0, 1, 0, 1}});
	const auto img = Render(c, t, "hold_unrelated");
	EXPECT_RECT(img, 0, 0, 32, 32, {{1, 0, 0, 1}});
	EXPECT_RECT(img, 32, 0, 64, 32, {{0, 1, 0, 1}});
	PSM_EQ(WrongWords(a, 256, 100), 0);
	PSM_EQ(WrongWords(b, 256, 100), 0);
}

// Its source is written again behind it, by the command processor and by another dispatch.
PSM_TEST(hold_source_overwritten) {
	CONF_START();
	const auto            t = NewTarget(64, 32);
	std::vector<uint32_t> words(256);
	for (uint32_t i = 0; i < 256; i++) words[i] = 7000 + i;
	const uint64_t a = Upload(words.data(), 1024, 256), b = Alloc(1024), d = Upload(words.data(), 1024, 256), e = Alloc(1024);
	Cmd            c = Begin(t);
	Half(c, t, false, {{1, 0, 0, 1}});
	CopyCs(c, a, b, 256);
	CopyCs(c, d, e, 256);
	c.Barrier();
	c.DmaFill(a, 0u, 1024);
	Half(c, t, true, {{0, 1, 0, 1}});
	FillCs(c, d, 256, 1);
	c.Barrier();
	Half(c, t, false, {{0, 0, 1, 1}});
	const auto img = Render(c, t, "hold_source_overwritten");
	EXPECT_RECT(img, 0, 0, 32, 32, {{0, 0, 1, 1}});
	EXPECT_RECT(img, 32, 0, 64, 32, {{0, 1, 0, 1}});
	PSM_EQ(WrongWords(b, 256, 7000), 0);
	PSM_EQ(WrongWords(e, 256, 7000), 0);
	PSM_EQ(WrongWords(d, 256, 1), 0);
	CpuReads(a, 4);
	PSM_EQ(HostAs<uint32_t>(a)[0], 0u);
}

// The next draw samples the image it writes; the one before has seen the old one.
PSM_TEST(hold_image_sampled) {
	CONF_START();
	const auto t = NewTarget(64, 32), s = NewTarget(32, 32);
	Cmd        c = Begin(s);
	Fill(c, {{1, 0.4f, 0, 1}});
	c.Barrier();
	c.Color(0, t);
	c.Viewport(64, 32);
	const auto sampled = [&](bool right) {
		c.Scissor(right ? 32 : 0, 0, 32, 32);
		c.Vs(CONF_VS(vs_full), W({0.0f}));
		c.Ps(CONF_PS(ps_tex), Words({W(TextureSharp(s.address, 32, 32, s.format, s.tile)), W(SamplerSharp(false))}));
		c.DrawAuto(3);
	};
	sampled(false);
	ImageCs(c, s, {{0, 1, 0.4f, 1}});
	c.Barrier();
	sampled(true);
	const auto img = Render(c, t, "hold_image_sampled");
	EXPECT_RECT(img, 0, 0, 32, 32, {{1, 0.4f, 0, 1}});
	EXPECT_RECT(img, 32, 0, 64, 32, {{0, 1, 0.4f, 1}});
}

// The image it writes is the target of the next pass, which blends.
PSM_TEST(hold_image_drawn_to) {
	CONF_START();
	const auto t = NewTarget(32, 32), s = NewTarget(32, 32);
	Cmd        c = Begin(t);
	Fill(c, {{1, 0, 0, 1}});
	ImageCs(c, s, {{0, 0.5f, 0, 1}});
	c.Barrier();
	Fill(c, {{0, 0, 1, 1}});
	c.Color(0, s);
	c.Cx(Pm4::CB_BLEND0_CONTROL, 1u | (1u << 8u) | (1u << 30u)); // added
	Fill(c, {{0.5f, 0, 0, 0}});
	EXPECT_ALL(Render(c, s, "hold_image_drawn_to"), {{0.5f, 0.5f, 0, 1}});
	Cmd d;
	EXPECT_ALL(Render(d, t, "hold_image_drawn_to_before"), {{0, 0, 1, 1}});
}

// The vertices of the next draw, read by the fixed-function stage, and its indices.
PSM_TEST(hold_vertices) {
	CONF_START();
	const auto     t  = NewTarget(64, 64, Rgba16F);
	const Vertex   q[] = {{{-1, 1, 0, 1}, {0, 0, 0, 1}}, {{1, 1, 0, 1}, {1, 0, 0, 1}}, {{-1, -1, 0, 1}, {0, 1, 0, 1}}, {{1, -1, 0, 1}, {1, 1, 0, 1}}};
	const uint32_t idx[] = {0, 1, 2, 2, 1, 3};
	const uint64_t v = Alloc(256, 256), ib = Alloc(256, 256);
	const auto     sharps = Words({W(BufferSharp(v, 32, 4, F32x4_FLOAT)), W(BufferSharp(v + 16, 32, 4, F32x4_FLOAT))});
	const uint64_t table  = Upload(sharps.data(), sharps.size() * 4);
	const uint32_t attribs[] = {0u | (311u << 5u), 1u | (311u << 5u)};
	const uint64_t at        = Upload(attribs, sizeof attribs);
	static const uint64_t vs = VertexTableShader(Sh::vs_table, std::size(Sh::vs_table), 0, 2, {0, 12});
	Cmd            c = Begin(t);
	Fill(c, {{9, 9, 9, 9}});
	CopyCs(c, Upload(q, sizeof q), v, sizeof q / 4);
	CopyCs(c, Upload(idx, sizeof idx), ib, 6);
	c.Barrier();
	c.Vs(vs, {static_cast<uint32_t>(table), static_cast<uint32_t>(table >> 32u), static_cast<uint32_t>(at), static_cast<uint32_t>(at >> 32u)});
	c.Ps(CONF_PS(ps_attr), {0u});
	c.DrawIndexed(ib, 6, 1);
	const auto img = Render(c, t, "hold_vertices");
	for (const uint32_t p : {0u, 13u, 31u, 63u}) EXPECT_PX(img, p, 63u - p, {{(p + 0.5f) / 64, (63.5f - p) / 64, 0, 1}});
}

// It reads the depth that draws of the pass write before and behind it: a pass goes on when its depth is sampled
// (NPS5_PSM_DEPTH_FEEDBACK=1), but what it reads is what was there when it came.
PSM_TEST(hold_depth_sampled) {
	CONF_START();
	constexpr uint32_t N = 64;
	const auto         t = NewTarget(N, N);
	const uint64_t     z = Alloc(128 * 128 * 4, 65536), to = Alloc(N * N * 16, 256);
	Cmd                c = Begin(t);
	c.Depth(z, N, N, 7, true, true, 0.0f); // cleared
	Fill(c, {{1, 0, 0, 1}});
	c.Depth(z, N, N, 7, true);
	Fill(c, {{1, 0, 0, 1}}, 0.25f);
	c.Cs(CONF_CS(cs_image_to_buffer), Words({W(TextureSharp(z, N, N, F32_FLOAT, 0x18)), W(BufferSharp(to, 16, N * N, F32x4_FLOAT)), {N}}), 8, 8, 1, 2);
	c.Dispatch(N / 8, N / 8, 1);
	c.Depth(z, N, N, 7, true);
	Fill(c, {{0, 1, 0, 1}}, 0.75f);
	EXPECT_ALL(Render(c, t, "hold_depth_sampled"), {{0, 1, 0, 1}});
	CpuReads(to, N * N * 16);
	int wrong = 0;
	for (uint32_t i = 0; i < N * N; i++) wrong += std::abs(HostAs<float>(to)[i * 4] - 0.25f) > 0.001f;
	PSM_EQ(wrong, 0);
	PSM_EQ(static_cast<int>(HostAs<float>(to)[0] * 1000), 250);
}

// A label behind it: the CPU that waits for that reads the results, with the pass still going on in the next submit.
PSM_TEST(hold_label) {
	CONF_START();
	const auto t = NewTarget(64, 32);
	for (uint32_t round = 0; round < 4; round++) {
		const uint64_t a = Alloc(4096);
		Cmd            c = Begin(t);
		Half(c, t, false, {{1, 0, 0, 1}});
		FillCs(c, a, 1024, 50 + round);
		Half(c, t, true, {{0, 1, 0, 1}});
		PSM_CHECK(SubmitAndWait(c.w));
		PSM_EQ(WrongWords(a, 1024, 50 + round), 0);
	}
	Cmd d;
	EXPECT_RECT(Render(d, t, "hold_label"), 32, 0, 64, 32, {{0, 1, 0, 1}});
}

// More of them than are held at once, between many draws of one pass.
PSM_TEST(hold_many) {
	CONF_START();
	const auto     t = NewTarget(64, 64);
	const uint64_t a = Alloc(64 * 256, 256);
	Cmd            c = Begin(t);
	for (uint32_t i = 0; i < 64; i++) {
		c.Scissor((i % 8) * 8, (i / 8) * 8, 8, 8);
		Fill(c, {{(i % 8) / 7.0f, (i / 8) / 7.0f, 0, 1}});
		FillCs(c, a + i * 256, 64, i * 1000);
	}
	const auto img = Render(c, t, "hold_many");
	for (uint32_t i = 0; i < 64; i++) {
		EXPECT_RECT(img, (i % 8) * 8, (i / 8) * 8, (i % 8) * 8 + 8, (i / 8) * 8 + 8, {{(i % 8) / 7.0f, (i / 8) / 7.0f, 0, 1}});
		PSM_EQ(WrongWords(a + i * 256, 64, i * 1000), 0);
	}
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
