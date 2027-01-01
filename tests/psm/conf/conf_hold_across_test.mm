// psmetal conformance: NPS5_PSM_HOLD_DISPATCH=1 with NPS5_PSM_HOLD_ACROSS=32 (both off by default): a dispatch that is held
// for the open pass stays held when the next pass begins, unless that pass attaches something the dispatch uses. Each case
// has dispatches between passes on other targets, and something that must not notice (or must be encoded first).
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_case.h"

#include <cmath>
#include <cstdlib>
using namespace Conf;

// The library reads it once.
static const bool g_env = [] {
	setenv("NPS5_PSM_HOLD_DISPATCH", "1", 0);
	setenv("NPS5_PSM_HOLD_ACROSS", "32", 0);
	setenv("NPS5_PSM_WD_HOLD", "1", 0);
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

// Passes on three targets with a dispatch between each: nothing in them has to do with the dispatches.
PSM_TEST(across_unrelated) {
	CONF_START();
	const auto     t1 = NewTarget(64, 32), t2 = NewTarget(64, 32);
	const uint64_t a = Alloc(4096), b = Alloc(4096), d = Alloc(4096);
	Cmd            c = Begin(t1);
	Fill(c, {{1, 0, 0, 1}});
	FillCs(c, a, 256, 100);
	c.Barrier();
	c.Color(0, t2);
	Fill(c, {{0, 1, 0, 1}});
	FillCs(c, b, 256, 200);
	c.Barrier();
	c.Color(0, t1);
	c.Scissor(32, 0, 32, 32);
	Fill(c, {{0, 0, 1, 1}});
	CopyCs(c, a, d, 256); // reads what the first one wrote, behind two passes
	EXPECT_RECT(Render(c, t1, "across_unrelated_t1"), 0, 0, 32, 32, {{1, 0, 0, 1}});
	Cmd e;
	EXPECT_ALL(Render(e, t2, "across_unrelated_t2"), {{0, 1, 0, 1}});
	PSM_EQ(WrongWords(a, 256, 100), 0);
	PSM_EQ(WrongWords(b, 256, 200), 0);
	PSM_EQ(WrongWords(d, 256, 100), 0);
}

// The image a dispatch writes is the target of a later pass, which blends: the dispatch comes first, with a pass between.
PSM_TEST(across_image_drawn_to_later) {
	CONF_START();
	const auto t = NewTarget(32, 32), u = NewTarget(32, 32), s = NewTarget(32, 32);
	Cmd        c = Begin(t);
	Fill(c, {{1, 0, 0, 1}});
	ImageCs(c, s, {{0, 0.5f, 0, 1}});
	c.Barrier();
	c.Color(0, u);
	Fill(c, {{0, 0, 1, 1}});
	c.Barrier();
	c.Color(0, s);
	c.Cx(Pm4::CB_BLEND0_CONTROL, 1u | (1u << 8u) | (1u << 30u)); // added
	Fill(c, {{0.5f, 0, 0, 0}});
	EXPECT_ALL(Render(c, s, "across_image_drawn_to_later"), {{0.5f, 0.5f, 0, 1}});
	Cmd d;
	EXPECT_ALL(Render(d, u, "across_image_u"), {{0, 0, 1, 1}});
}

// A pass in between samples what the dispatch writes: the dispatch is encoded first.
PSM_TEST(across_image_sampled_by_next_pass) {
	CONF_START();
	const auto t = NewTarget(64, 32), u = NewTarget(32, 32), s = NewTarget(32, 32);
	Cmd        c = Begin(s);
	Fill(c, {{1, 0.4f, 0, 1}});
	c.Barrier();
	c.Color(0, u);
	Fill(c, {{0, 0, 1, 1}}); // a pass of its own
	ImageCs(c, s, {{0, 1, 0.4f, 1}});
	c.Barrier();
	c.Color(0, t);
	c.Viewport(64, 32);
	c.Vs(CONF_VS(vs_full), W({0.0f}));
	c.Ps(CONF_PS(ps_tex), Words({W(TextureSharp(s.address, 32, 32, s.format, s.tile)), W(SamplerSharp(false))}));
	c.Scissor(0, 0, 32, 32);
	c.DrawAuto(3);
	const auto img = Render(c, t, "across_image_sampled_by_next_pass");
	EXPECT_RECT(img, 0, 0, 32, 32, {{0, 1, 0.4f, 1}});
}

// The vertices of a later pass are what a dispatch wrote, two passes before.
PSM_TEST(across_vertices_written_by_held) {
	CONF_START();
	const auto     t = NewTarget(64, 64, Rgba16F), u = NewTarget(16, 16), w = NewTarget(16, 16);
	const Vertex   q[] = {{{-1, 1, 0, 1}, {0, 0, 0, 1}}, {{1, 1, 0, 1}, {1, 0, 0, 1}}, {{-1, -1, 0, 1}, {0, 1, 0, 1}}, {{1, -1, 0, 1}, {1, 1, 0, 1}}};
	const uint32_t idx[] = {0, 1, 2, 2, 1, 3};
	const uint64_t v = Alloc(256, 256), ib = Alloc(256, 256);
	const auto     sharps = Words({W(BufferSharp(v, 32, 4, F32x4_FLOAT)), W(BufferSharp(v + 16, 32, 4, F32x4_FLOAT))});
	const uint64_t table  = Upload(sharps.data(), sharps.size() * 4);
	const uint32_t attribs[] = {0u | (311u << 5u), 1u | (311u << 5u)};
	const uint64_t at        = Upload(attribs, sizeof attribs);
	static const uint64_t vs = VertexTableShader(Sh::vs_table, std::size(Sh::vs_table), 0, 2, {0, 12});
	Cmd            c = Begin(u);
	Fill(c, {{1, 1, 1, 1}});
	CopyCs(c, Upload(q, sizeof q), v, sizeof q / 4);
	CopyCs(c, Upload(idx, sizeof idx), ib, 6);
	c.Barrier();
	c.Color(0, w);
	Fill(c, {{1, 1, 0, 1}});
	c.Barrier();
	c.Color(0, t);
	c.Viewport(64, 64);
	Fill(c, {{9, 9, 9, 9}});
	c.Vs(vs, {static_cast<uint32_t>(table), static_cast<uint32_t>(table >> 32u), static_cast<uint32_t>(at), static_cast<uint32_t>(at >> 32u)});
	c.Ps(CONF_PS(ps_attr), {0u});
	c.DrawIndexed(ib, 6, 1);
	const auto img = Render(c, t, "across_vertices_written_by_held");
	for (const uint32_t p : {0u, 13u, 31u, 63u}) EXPECT_PX(img, p, 63u - p, {{(p + 0.5f) / 64, (63.5f - p) / 64, 0, 1}});
}

// The source of a held dispatch is written again by the command processor, behind two passes.
PSM_TEST(across_source_overwritten) {
	CONF_START();
	const auto            t1 = NewTarget(64, 32), t2 = NewTarget(64, 32);
	std::vector<uint32_t> words(256);
	for (uint32_t i = 0; i < 256; i++) words[i] = 7000 + i;
	const uint64_t a = Upload(words.data(), 1024, 256), b = Alloc(1024);
	Cmd            c = Begin(t1);
	Fill(c, {{1, 0, 0, 1}});
	CopyCs(c, a, b, 256);
	c.Barrier();
	c.Color(0, t2);
	Fill(c, {{0, 1, 0, 1}});
	c.Barrier();
	c.DmaFill(a, 0u, 1024);
	c.Color(0, t1);
	Fill(c, {{0, 0, 1, 1}});
	EXPECT_ALL(Render(c, t1, "across_source_overwritten"), {{0, 0, 1, 1}});
	PSM_EQ(WrongWords(b, 256, 7000), 0);
	CpuReads(a, 4);
	PSM_EQ(HostAs<uint32_t>(a)[0], 0u);
}

// The CPU waits for a label behind dispatches that passes have gone past.
PSM_TEST(across_label) {
	CONF_START();
	const auto t1 = NewTarget(64, 32), t2 = NewTarget(64, 32);
	for (uint32_t round = 0; round < 4; round++) {
		const uint64_t a = Alloc(4096);
		Cmd            c = Begin(t1);
		Fill(c, {{1, 0, 0, 1}});
		FillCs(c, a, 1024, 50 + round);
		c.Color(0, t2);
		Fill(c, {{0, 1, 0, 1}});
		PSM_CHECK(SubmitAndWait(c.w));
		PSM_EQ(WrongWords(a, 1024, 50 + round), 0);
	}
	Cmd d;
	EXPECT_ALL(Render(d, t2, "across_label"), {{0, 1, 0, 1}});
}

// More dispatches than are held at once, between many passes on two targets.
PSM_TEST(across_many) {
	CONF_START();
	const auto     t1 = NewTarget(64, 64), t2 = NewTarget(64, 64);
	const uint64_t a = Alloc(100 * 256, 256);
	Cmd            c = Begin(t1);
	for (uint32_t i = 0; i < 100; i++) {
		c.Color(0, i % 2 == 0 ? t1 : t2);
		c.Scissor((i % 8) * 8, ((i / 8) % 8) * 8, 8, 8);
		Fill(c, {{(i % 8) / 7.0f, ((i / 8) % 8) / 7.0f, i % 2 == 0 ? 0.0f : 1.0f, 1}});
		FillCs(c, a + i * 256, 64, i * 1000);
	}
	const auto img = Render(c, t1, "across_many_t1");
	Cmd        d;
	const auto img2 = Render(d, t2, "across_many_t2");
	for (uint32_t i = 88; i < 100; i++) { // the last pass over each tile
		const auto& im = i % 2 == 0 ? img : img2;
		EXPECT_RECT(im, (i % 8) * 8, ((i / 8) % 8) * 8, (i % 8) * 8 + 8, ((i / 8) % 8) * 8 + 8, {{(i % 8) / 7.0f, ((i / 8) % 8) / 7.0f, i % 2 == 0 ? 0.0f : 1.0f, 1}});
	}
	for (uint32_t i = 0; i < 100; i++) PSM_EQ(WrongWords(a + i * 256, 64, i * 1000), 0);
}

// A WRITE_DATA over memory that a dispatch wrote, in the middle of a pass (NPS5_PSM_WD_HOLD=1): the pass goes on, the CPU sees
// the value, a later reader sees it, a second write to the same place wins.
PSM_TEST(wd_hold_in_pass) {
	CONF_START();
	const auto     t = NewTarget(64, 32);
	const uint64_t a = Alloc(4096), b = Alloc(4096);
	Cmd            c = Begin(t);
	FillCs(c, a, 256, 100);
	c.Barrier();
	Half(c, t, false, {{1, 0, 0, 1}});
	c.WriteData(a + 8, {5555u});
	c.WriteData(a + 16, {1u, 2u});
	c.WriteData(a + 16, {3u, 4u}); // over the same two
	Half(c, t, true, {{0, 1, 0, 1}});
	c.WriteData(a + 40, {777u});
	c.WriteData(a + 64, {1u, 2u, 3u, 4u}); // sixteen bytes: a query's pair
	c.WriteData(a + 128, {10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u, 18u, 19u, 20u, 21u, 22u, 23u, 24u, 25u, 26u, 27u, 28u, 29u, 30u, 31u, 32u, 33u, 34u, 35u, 36u, 37u, 38u, 39u, 40u, 41u});
	CopyCs(c, a, b, 256); // reads what they wrote: they come first
	const auto img = Render(c, t, "wd_hold_in_pass");
	EXPECT_RECT(img, 0, 0, 32, 32, {{1, 0, 0, 1}});
	EXPECT_RECT(img, 32, 0, 64, 32, {{0, 1, 0, 1}});
	for (const uint64_t base: {a, b}) {
		CpuReads(base, 1024);
		const auto* w = HostAs<uint32_t>(base);
		PSM_EQ(w[0], 100u);
		PSM_EQ(w[2], 5555u);
		PSM_EQ(w[4], 3u);
		PSM_EQ(w[5], 4u);
		PSM_EQ(w[10], 777u);
		PSM_EQ(w[11], 111u);
		PSM_EQ(w[16], 1u);
		PSM_EQ(w[19], 4u);
		PSM_EQ(w[20], 120u);
		PSM_EQ(w[32], 10u);
		PSM_EQ(w[63], 41u);
		PSM_EQ(w[64], 164u);
	}
}

// Many of them between draws of one pass, and a CPU that waits for the last (a label).
PSM_TEST(wd_hold_label_chain) {
	CONF_START();
	const auto     t = NewTarget(64, 32);
	const uint64_t a = Alloc(4096);
	Cmd            c = Begin(t);
	FillCs(c, a, 1024, 0);
	c.Barrier();
	for (uint32_t i = 0; i < 40; i++) {
		c.Scissor((i % 8) * 8, (i / 8) * 8 % 32, 8, 8);
		Fill(c, {{(i % 8) / 7.0f, 1, 0, 1}});
		c.WriteData(a + i * 4, {9000u + i});
	}
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(a, 4096);
	for (uint32_t i = 0; i < 40; i++) PSM_EQ(HostAs<uint32_t>(a)[i], 9000u + i);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
