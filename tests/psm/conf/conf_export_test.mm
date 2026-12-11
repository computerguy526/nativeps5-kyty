// psm-src: tests/psm/conf/conf_host.mm
// Depth and stencil made by a program: an engine that draws part of the scene into an image of ids lets a compute pass
// store those pixels' depth and stencil into the scene's own buffers, as images of plain numbers (R32F over Z32F, R8
// over the stencil), between draws that use them as depth and stencil. Every frame the drawn part is somewhere else.
#include "conf/conf_case.h"

#include <cstdlib>
using namespace Conf;

// (draws_with_fewer_targets; the word is read once.)
[[maybe_unused]] static const int g_apart = setenv("NPS5_PSM_APART", "1", 0);

namespace {

constexpr uint32_t N = 64;

struct Scene {
	Cmd::Target colour = NewTarget(N, N);
	uint64_t    z = Alloc(128 * 128 * 4, 65536), s = Alloc(256 * 256, 65536), htile = Alloc(65536, 65536);
};

void Colour(Cmd& c, const Scene& t) {
	c.DrawDefaults();
	c.Color(0, t.colour);
	c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
	c.Viewport(N, N);
}
void Half(Cmd& c, int half) { c.Scissor(half * 32, 0, 32, N); }
void Whole(Cmd& c) { c.Scissor(0, 0, N, N); }
void Htile(Cmd& c, const Scene& t) {
	c.Cx(Pm4::DB_Z_INFO, 3u | (0x18u << 4u) | (1u << 29u)); // TILE_SURFACE_ENABLE
	c.Cx(Pm4::DB_HTILE_DATA_BASE, static_cast<uint32_t>(t.htile >> 8u));
	c.Cx(Pm4::DB_HTILE_DATA_BASE_HI, static_cast<uint32_t>(t.htile >> 40u));
}
// The export: x < 32, y < 16.
void Export(Cmd& c, uint64_t at, uint32_t format, const std::vector<uint32_t>& value) {
	c.Barrier();
	c.Cs(CONF_CS(cs_image_fill), Words({W(TextureSharp(at, N, N, format, 0x18)), value}), 8, 8, 1, 2);
	c.Dispatch(4, 2, 1);
	c.Barrier();
}
// What the depth is (reverse Z): black 0.4 or more, green less, blue less than 0.1.
void Show(Cmd& c, const Scene& t, bool htile = false) {
	Colour(c, t);
	const std::pair<V4f, float> steps[] = {{{{0, 1, 0, 1}}, 0.4f}, {{{0, 0, 1, 1}}, 0.1f}};
	for (const auto& [colour, z] : steps) {
		c.Depth(t.z, N, N, 4, false);
		if (htile) Htile(c, t);
		Fill(c, colour, z);
	}
}

} // namespace

// The program's pixels over the drawn ones; both count for the tests after it, and for who samples the depth.
PSM_TEST(export_depth_over_drawn) {
	CONF_START();
	const Scene t;
	for (int frame = 0; frame < 4; frame++) {
		const int half = frame & 1;
		Cmd       c;
		Colour(c, t);
		c.Depth(t.z, N, N, 7, true, true, 0.0f); // cleared
		Fill(c, {{0, 0, 0, 1}}, 0.0f);
		c.Depth(t.z, N, N, 7, true);
		Half(c, half);
		Fill(c, {{0, 0, 0, 1}}, 0.25f);
		Export(c, t.z, F32_FLOAT, W({0.5f, 0, 0, 0}));
		Show(c, t);
		Cmd::Target depth;
		depth.address = t.z, depth.w = depth.h = N, depth.format = F32_FLOAT, depth.tile = 0x18;
		const uint64_t sampled = CopyOut(c, depth);
		const auto     img     = Render(c, t.colour, "export_depth_over_drawn");
		const auto     z       = Fetch(sampled, N, N);
		for (int h = 0; h < 2; h++) {
			const uint32_t x = h * 32, top = h == 0 ? 16 : 0;
			const bool     drawn = h == half;
			EXPECT_RECT(img, x, top, x + 32, N, {{0, drawn ? 1.0f : 0, drawn ? 0 : 1.0f, 1}});
			EXPECT_RECT(z, x, top, x + 32, N, {{drawn ? 0.25f : 0, 0, 0, 1}});
		}
		EXPECT_RECT(img, 0, 0, 32, 16, {{0, 0, 0, 1}});
		EXPECT_RECT(z, 0, 0, 32, 16, {{0.5f, 0, 0, 1}});
	}
}

// The same for the stencil: green where it is 1 (drawn), blue where it is 2 (the program's).
PSM_TEST(export_stencil_over_drawn) {
	CONF_START();
	const Scene t;
	for (int frame = 0; frame < 4; frame++) {
		const int half = frame & 1;
		Cmd       c;
		const auto stencil = [&](uint32_t func, uint32_t pass_op, uint32_t ref) {
			c.Depth(t.z, N, N, 7, false);
			c.Cx(Pm4::DB_STENCIL_INFO, 1u | (0x18u << 4u));
			c.Cx(Pm4::DB_STENCIL_READ_BASE, static_cast<uint32_t>(t.s >> 8u));
			c.Cx(Pm4::DB_STENCIL_WRITE_BASE, static_cast<uint32_t>(t.s >> 8u));
			c.Cx(Pm4::DB_DEPTH_CONTROL, 1u | (func << 8u) | (func << 20u) | (1u << 7u));
			c.Cx(Pm4::DB_STENCIL_CONTROL, (pass_op << 4u) | (pass_op << 16u));
			c.Cx(Pm4::DB_STENCILREFMASK, ref | (0xffu << 8u) | (0xffu << 16u) | (1u << 24u));
			c.Cx(Pm4::DB_STENCILREFMASK_BF, ref | (0xffu << 8u) | (0xffu << 16u) | (1u << 24u));
		};
		Colour(c, t);
		stencil(7, 3, 0); // everything 0
		Fill(c, {{0, 0, 0, 1}}, 0.5f);
		stencil(7, 3, 1);
		Half(c, half);
		Fill(c, {{0, 0, 0, 1}}, 0.5f);
		Export(c, t.s, 5, {2u, 0u, 0u, 0u}); // R8_UINT
		Colour(c, t);
		stencil(2, 0, 1); // equal 1
		Fill(c, {{0, 1, 0, 1}}, 0.5f);
		stencil(2, 0, 2); // equal 2
		Fill(c, {{0, 0, 1, 1}}, 0.5f);
		const auto img = Render(c, t.colour, "export_stencil_over_drawn");
		for (int h = 0; h < 2; h++) {
			const uint32_t x = h * 32, top = h == 0 ? 16 : 0;
			EXPECT_RECT(img, x, top, x + 32, N, {{0, h == half ? 1.0f : 0, 0, 1}});
		}
		EXPECT_RECT(img, 0, 0, 32, 16, {{0, 0, 1, 1}});
	}
}

// A fast clear (HTILE) with no draw between it and the export: the clear comes first.
PSM_TEST(export_depth_after_fast_clear) {
	CONF_START();
	const Scene t;
	for (int frame = 0; frame < 2; frame++) {
		Cmd c;
		Colour(c, t);
		c.Depth(t.z, N, N, 7, true);
		Htile(c, t);
		Fill(c, {{0, 0, 0, 1}}, 0.9f);
		c.Barrier();
		c.DmaFill(t.htile, 0xfffffff0u, 32768); // DB_DEPTH_CLEAR (0) again
		Export(c, t.z, F32_FLOAT, W({0.5f, 0, 0, 0}));
		Show(c, t, true);
		const auto img = Render(c, t.colour, "export_depth_after_fast_clear");
		EXPECT_RECT(img, 0, 0, 32, 16, {{0, 0, 0, 1}});
		EXPECT_RECT(img, 32, 0, N, N, {{0, 0, 1, 1}});
		EXPECT_RECT(img, 0, 16, 32, N, {{0, 0, 1, 1}});
	}
}

// A program's buffer over a whole heap (16 MB of it here) says nothing about the HTILE that lies in there too.
PSM_TEST(export_heap_buffer_over_htile) {
	CONF_START();
	Scene          t;
	const uint64_t heap = Alloc(16u << 20u, 65536);
	t.htile             = heap + (8u << 20u);
	Cmd c;
	Colour(c, t);
	c.Depth(t.z, N, N, 7, true);
	Htile(c, t);
	Fill(c, {{0, 0, 0, 1}}, 0.25f);
	c.Barrier();
	c.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(heap, 4, 4u << 20u, F32_UINT)), {7u}}), 64, 1, 1, 1);
	c.Dispatch(1, 1, 1);
	c.Barrier();
	Show(c, t, true);
	EXPECT_ALL(Render(c, t.colour, "export_heap_buffer_over_htile"), {{0, 1, 0, 1}});
}

// --- an image whose compression data (DCC) says that all of it is cleared, and that nothing was drawn to: a window's
// target that is cleared when it is made, and stays empty. Its memory is what was there before.

namespace {
std::vector<float> Sampled(uint32_t code, bool gpu, bool compressed = true) {
	const uint64_t a = Alloc(128 * 128 * 4, 65536), dcc = Alloc(4096, 4096), out = Alloc(N * N * 16, 256);
	for (uint32_t i = 0; i < 128 * 128; i++) HostAs<uint32_t>(a)[i] = (i * 2654435761u) | 0x80808080u;
	CpuWrote(a, 128 * 128 * 4);
	std::memset(Host(dcc), gpu ? 0xff : static_cast<int>(code), 4096);
	CpuWrote(dcc, 4096);
	Cmd c;
	if (gpu) {
		const uint32_t word = code * 0x01010101u;
		c.Cs(CONF_CS(cs_fill_sdk), Words({W(BufferSharp(dcc, 4, 1024, F32_UINT)), {word, word, word, word, 1024u}}), 64, 1, 1, 1);
		c.Dispatch(16, 1, 1);
		c.Barrier();
	}
	auto t = TextureSharp(a, N, N, F8888_UNORM, 0x1b, 0xfacu);
	if (compressed) {
		t.w[6] |= (1u << 21u) | (1u << 22u) | static_cast<uint32_t>(((dcc >> 8u) & 0xffu) << 24u);
		t.w[7] = static_cast<uint32_t>(dcc >> 16u);
	}
	c.Cs(CONF_CS(cs_image_to_buffer), Words({W(t), W(BufferSharp(out, 16, N * N, F32x4_FLOAT)), {N}}), 8, 8, 1, 2);
	c.Dispatch(N / 8, N / 8, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(out, N * N * 16);
	return {HostAs<float>(out), HostAs<float>(out) + N * N * 4};
}
bool All(const std::vector<float>& v, float r, float g, float b, float a) {
	for (size_t i = 0; i < v.size(); i += 4) {
		if (v[i] != r || v[i + 1] != g || v[i + 2] != b || v[i + 3] != a) return false;
	}
	return true;
}
} // namespace

PSM_TEST(sampled_clear_in_metadata) {
	CONF_START();
	for (const bool gpu: {false, true}) {
		PSM_CHECK(All(Sampled(0x00, gpu), 0, 0, 0, 0));
		PSM_CHECK(All(Sampled(0x40, gpu), 0, 0, 0, 1));
		PSM_CHECK(All(Sampled(0xc0, gpu), 1, 1, 1, 1));
	}
	// Not compressed, or not an image with compression: its memory.
	PSM_CHECK(!All(Sampled(0xff, false), 0, 0, 0, 0));
	PSM_CHECK(Sampled(0xff, true)[0] > 0.5f);
	PSM_CHECK(Sampled(0x00, true, false)[0] > 0.5f);
}

// --- an image that kernels read and write in place (a screen's shadow mask), and that the game clears before that by a
// fill of its compression data alone, every frame. Without that clear each frame goes on from the one before.

PSM_TEST(image_clear_in_metadata) {
	CONF_START();
	const uint64_t a = Alloc(128 * 128 * 4, 65536), dcc = Alloc(4096, 4096);
	std::memset(Host(dcc), 0xff, 4096);
	CpuWrote(dcc, 4096);
	auto written = TextureSharp(a, N, N, F8888_UNORM, 0x1b, 0xfacu), read = written;
	read.w[6] |= (1u << 21u) | (1u << 22u) | static_cast<uint32_t>(((dcc >> 8u) & 0xffu) << 24u);
	read.w[7] = static_cast<uint32_t>(dcc >> 16u);
	// What the read of each step sees, and the fill before it (0: none).
	const struct {
		uint32_t fill;
		float    seen;
	} steps[] = {{0xc0c0c0c0u, 1.0f}, {0xc0c0c0c0u, 1.0f}, {0, 0.5f}, {0x00000001u, 0.0f}, {0xffffffffu, 0.5f}, {0xc0c0c0c0u, 1.0f}};
	std::vector<uint64_t> out;
	Cmd                   c;
	for (const auto& step: steps) {
		if (step.fill != 0) {
			const uint32_t word = step.fill == 1u ? 0u : step.fill;
			c.Cs(CONF_CS(cs_fill_sdk), Words({W(BufferSharp(dcc, 4, 1024, F32_UINT)), {word, word, word, word, 1024u}}), 64, 1, 1, 1);
			c.Dispatch(16, 1, 1);
			c.Barrier();
		}
		out.push_back(Alloc(N * N * 16, 256));
		c.Cs(CONF_CS(cs_image_to_buffer), Words({W(read), W(BufferSharp(out.back(), 16, N * N, F32x4_FLOAT)), {N}}), 8, 8, 1, 2);
		c.Dispatch(N / 8, N / 8, 1);
		c.Barrier();
		c.Cs(CONF_CS(cs_image_fill), Words({W(written), W({0.5f, 0.5f, 0.5f, 0.5f})}), 8, 8, 1, 2);
		c.Dispatch(N / 8, N / 8, 1);
		c.Barrier();
	}
	PSM_CHECK(SubmitAndWait(c.w));
	for (size_t i = 0; i < out.size(); i++) {
		CpuReads(out[i], N * N * 16);
		for (const uint32_t at: {0u, N * N * 2u + 17u, N * N * 4u - 4u}) PSM_NEAR(HostAs<float>(out[i])[at], steps[i].seen, 0.01f);
	}
}

// Draws with fewer targets than those before and after them (colour alone between draws with depth): they are drawn in
// the same pass, or, while the pipeline for that is not built and the one for a pass of their own is, in their own.
// Each write mask is another pipeline, which the first submission builds for a pass of its own only.
PSM_TEST(draws_with_fewer_targets) {
	CONF_START();
	const Scene t;
	for (uint32_t mask = 1; mask < 16; mask++) {
		Cmd alone;
		Colour(alone, t);
		alone.Cx(Pm4::CB_TARGET_MASK, mask);
		Fill(alone, {{0, 0, 0, 1}});
		(void)Render(alone, t.colour, nullptr);
		Cmd c;
		Colour(c, t);
		c.Depth(t.z, N, N, 7, true, true, 0.0f); // cleared
		Fill(c, {{0, 0, 0, 1}}, 0.0f);
		c.Depth(t.z, N, N, 7, true);
		Half(c, 0);
		Fill(c, {{0, 0, 0, 1}}, 0.5f);
		Colour(c, t);
		c.Cx(Pm4::DB_Z_INFO, 0u);
		c.Cx(Pm4::DB_DEPTH_CONTROL, 0u);
		c.Cx(Pm4::CB_TARGET_MASK, mask);
		c.Scissor(0, 0, N, N / 2);
		Fill(c, {{1, 1, 1, 1}}); // the colour alone
		Colour(c, t);
		c.Depth(t.z, N, N, 4, false);
		Fill(c, {{0, 1, 0, 1}}, 0.25f); // what is in front of the left half hides it there
		const auto img = Render(c, t.colour, mask == 5 ? "draws_with_fewer_targets" : nullptr);
		EXPECT_RECT(img, 0, 0, N / 2, N / 2, {{mask & 1u ? 1.0f : 0.0f, mask & 2u ? 1.0f : 0.0f, mask & 4u ? 1.0f : 0.0f, 1}});
		EXPECT_RECT(img, 0, N / 2, N / 2, N, {{0, 0, 0, 1}});
		EXPECT_RECT(img, N / 2, 0, N, N, {{0, 1, 0, 1}});
	}
}

// A draw that blends with two sources between draws with two colour targets: Metal ends the process at a pipeline that
// does with both attached, so it leaves their pass.
PSM_TEST(draw_with_two_sources_between_two_targets) {
	CONF_START();
	const auto a = NewTarget(N, N), b = NewTarget(N, N);
	Cmd        c;
	const auto both = [&](V4f first, V4f second) {
		c.DrawDefaults();
		c.Viewport(N, N);
		c.Color(0, a);
		c.Color(1, b);
		c.Cx(Pm4::CB_TARGET_MASK, 0xffu);
		c.Vs(CONF_VS(vs_full), W({0.0f}));
		c.Ps(CONF_PS(ps_mrt2), W({first.v[0], first.v[1], first.v[2], first.v[3], second.v[0], second.v[1], second.v[2], second.v[3]}));
	};
	for (int frame = 0; frame < 3; frame++) { // (from the second one on a pass may begin with the next one's targets)
		both({{0.5f, 0.5f, 0.5f, 1}}, {{0, 0, 1, 1}});
		c.DrawAuto(3);
		c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
		c.Cx(Pm4::CB_BLEND0_CONTROL, 1u | (15u << 8u) | (1u << 30u)); // what is there times the second source, and the first
		c.Ps(CONF_PS(ps_mrt2), W({0.25f, 0, 0.125f, 0, 0.5f, 1, 0, 1}));
		c.Scissor(0, 0, N, N / 2);
		c.DrawAuto(3);
		both({{1, 0, 0, 1}}, {{0, 1, 0, 1}});
		c.Scissor(0, N * 3 / 4, N, N / 4);
		c.DrawAuto(3);
	}
	const uint64_t oa = CopyOut(c, a), ob = CopyOut(c, b);
	PSM_CHECK(SubmitAndWait(c.w));
	const auto ia = Fetch(oa, N, N, "two_sources_0"), ib = Fetch(ob, N, N, "two_sources_1");
	EXPECT_RECT(ia, 0, 0, N, N / 2, {{0.5f, 0.5f, 0.125f, 1}});
	EXPECT_RECT(ia, 0, N / 2, N, N * 3 / 4, {{0.5f, 0.5f, 0.5f, 1}});
	EXPECT_RECT(ia, 0, N * 3 / 4, N, N, {{1, 0, 0, 1}});
	EXPECT_RECT(ib, 0, 0, N, N * 3 / 4, {{0, 0, 1, 1}});
	EXPECT_RECT(ib, 0, N * 3 / 4, N, N, {{0, 1, 0, 1}});
}

// An engine's frame lays its images out anew: where the compression data of one is, another frame has a small image. A
// fill of the compression data is that image's clear, not a fill of the small image.
PSM_TEST(image_clear_in_metadata_over_an_image) {
	CONF_START();
	const uint64_t a = Alloc(128 * 128 * 4, 65536), dcc = Alloc(65536, 65536);
	std::memset(Host(dcc), 0xff, 65536);
	CpuWrote(dcc, 65536);
	auto written = TextureSharp(a, N, N, F8888_UNORM, 0x1b, 0xfacu), read = written;
	read.w[6] |= (1u << 21u) | (1u << 22u) | static_cast<uint32_t>(((dcc >> 8u) & 0xffu) << 24u);
	read.w[7] = static_cast<uint32_t>(dcc >> 16u);
	const auto            small = TextureSharp(dcc, 32, 1, F32_FLOAT, 0x1b, 0xfacu);
	const float           seen[] = {-1.0f, 1.0f, 1.0f, 1.0f}; // (the first read makes the compression data known)
	std::vector<uint64_t> out;
	Cmd                   c;
	for (size_t i = 0; i < std::size(seen); i++) {
		if (i != 0) {
			if (i != 1) { // the other frame's image
				c.Cs(CONF_CS(cs_image_fill), Words({W(small), W({2.0f, 2.0f, 2.0f, 2.0f})}), 8, 8, 1, 2);
				c.Dispatch(4, 1, 1);
				c.Barrier();
			}
			const uint32_t word = 0xc0c0c0c0u;
			c.Cs(CONF_CS(cs_fill_sdk), Words({W(BufferSharp(dcc, 4, 1024, F32_UINT)), {word, word, word, word, 1024u}}), 64, 1, 1, 1);
			c.Dispatch(16, 1, 1);
			c.Barrier();
		}
		out.push_back(Alloc(N * N * 16, 256));
		c.Cs(CONF_CS(cs_image_to_buffer), Words({W(read), W(BufferSharp(out.back(), 16, N * N, F32x4_FLOAT)), {N}}), 8, 8, 1, 2);
		c.Dispatch(N / 8, N / 8, 1);
		c.Barrier();
		c.Cs(CONF_CS(cs_image_fill), Words({W(written), W({0.5f, 0.5f, 0.5f, 0.5f})}), 8, 8, 1, 2);
		c.Dispatch(N / 8, N / 8, 1);
		c.Barrier();
	}
	PSM_CHECK(SubmitAndWait(c.w));
	for (size_t i = 1; i < out.size(); i++) {
		CpuReads(out[i], N * N * 16);
		for (const uint32_t at: {0u, N * N * 2u + 17u, N * N * 4u - 4u}) PSM_NEAR(HostAs<float>(out[i])[at], seen[i], 0.01f);
	}
}

// The memory of an image's compression data is something else's once the image is read without any: what kernels write
// there leaves the image alone.
PSM_TEST(image_keeps_without_metadata) {
	CONF_START();
	const uint64_t a = Alloc(128 * 128 * 4, 65536), dcc = Alloc(4096, 4096), out = Alloc(N * N * 16, 256), again = Alloc(N * N * 16, 256);
	std::memset(Host(dcc), 0xff, 4096);
	CpuWrote(dcc, 4096);
	const auto plain = TextureSharp(a, N, N, F8888_UNORM, 0x1b, 0xfacu);
	auto       read  = plain;
	read.w[6] |= (1u << 21u) | (1u << 22u) | static_cast<uint32_t>(((dcc >> 8u) & 0xffu) << 24u);
	read.w[7] = static_cast<uint32_t>(dcc >> 16u);
	Cmd        c;
	const auto show = [&](const auto& sharp, uint64_t to) {
		c.Cs(CONF_CS(cs_image_to_buffer), Words({W(sharp), W(BufferSharp(to, 16, N * N, F32x4_FLOAT)), {N}}), 8, 8, 1, 2);
		c.Dispatch(N / 8, N / 8, 1);
		c.Barrier();
	};
	const auto store = [&] {
		c.Cs(CONF_CS(cs_image_fill), Words({W(plain), W({0.5f, 0.5f, 0.5f, 0.5f})}), 8, 8, 1, 2);
		c.Dispatch(N / 8, N / 8, 1);
		c.Barrier();
	};
	store();
	show(read, out); // (its compression data is known from here)
	for (int i = 0; i < 2; i++) {
		store();
		show(plain, again);
		c.Cs(CONF_CS(cs_fill_sdk), Words({W(BufferSharp(dcc, 4, 1024, F32_UINT)), {0u, 0u, 0u, 0u, 1024u}}), 64, 1, 1, 1);
		c.Dispatch(16, 1, 1);
		c.Barrier();
		show(plain, again);
	}
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(again, N * N * 16);
	for (const uint32_t at: {0u, N * N * 2u + 17u, N * N * 4u - 4u}) PSM_NEAR(HostAs<float>(again)[at], 0.5f, 0.01f);
}

// An image that nothing draws to and only the fill of its compression data clears (an engine's layer over the picture:
// empty is no colour and alpha 1). Its memory is all zero, which would be black.
PSM_TEST(image_clear_never_written) {
	CONF_START();
	const uint64_t a = Alloc(128 * 128 * 8, 65536), dcc = Alloc(4096, 4096);
	std::memset(Host(a), 0, 128 * 128 * 8);
	std::memset(Host(dcc), 0xff, 4096);
	CpuWrote(a, 128 * 128 * 8);
	CpuWrote(dcc, 4096);
	auto read = TextureSharp(a, N, N, F16x4_FLOAT, 0x1b, 0xfacu);
	read.w[6] |= (1u << 21u) | (1u << 22u) | static_cast<uint32_t>(((dcc >> 8u) & 0xffu) << 24u);
	read.w[7] = static_cast<uint32_t>(dcc >> 16u);
	const struct {
		uint32_t fill;
		float    rgb, alpha;
	} steps[] = {{0, 0, 0}, {0x40404040u, 0, 1}, {0x40404040u, 0, 1}, {0xc0c0c0c0u, 1, 1}, {0x00000001u, 0, 0}, {0x40404040u, 0, 1}};
	std::vector<uint64_t> out;
	Cmd                   c;
	for (const auto& step: steps) {
		if (step.fill != 0) {
			const uint32_t word = step.fill == 1u ? 0u : step.fill;
			c.Cs(CONF_CS(cs_fill_sdk), Words({W(BufferSharp(dcc, 4, 1024, F32_UINT)), {word, word, word, word, 1024u}}), 64, 1, 1, 1);
			c.Dispatch(16, 1, 1);
			c.Barrier();
		}
		out.push_back(Alloc(N * N * 16, 256));
		c.Cs(CONF_CS(cs_image_to_buffer), Words({W(read), W(BufferSharp(out.back(), 16, N * N, F32x4_FLOAT)), {N}}), 8, 8, 1, 2);
		c.Dispatch(N / 8, N / 8, 1);
		c.Barrier();
	}
	PSM_CHECK(SubmitAndWait(c.w));
	for (size_t i = 0; i < out.size(); i++) {
		CpuReads(out[i], N * N * 16);
		for (const uint32_t at: {0u, N * N * 2u + 16u, N * N * 4u - 4u}) {
			PSM_NEAR(HostAs<float>(out[i])[at], steps[i].rgb, 0.01f);
			PSM_NEAR(HostAs<float>(out[i])[at + 3u], steps[i].alpha, 0.01f);
		}
	}
}
// The same seen for the first time after the fill.
PSM_TEST(image_clear_before_first_use) {
	CONF_START();
	const uint64_t a = Alloc(128 * 128 * 8, 65536), dcc = Alloc(4096, 4096), out = Alloc(N * N * 16, 256);
	std::memset(Host(a), 0, 128 * 128 * 8);
	std::memset(Host(dcc), 0x40, 4096);
	CpuWrote(a, 128 * 128 * 8);
	CpuWrote(dcc, 4096);
	auto read = TextureSharp(a, N, N, F16x4_FLOAT, 0x1b, 0xfacu);
	read.w[6] |= (1u << 21u) | (1u << 22u) | static_cast<uint32_t>(((dcc >> 8u) & 0xffu) << 24u);
	read.w[7] = static_cast<uint32_t>(dcc >> 16u);
	Cmd c;
	c.Cs(CONF_CS(cs_image_to_buffer), Words({W(read), W(BufferSharp(out, 16, N * N, F32x4_FLOAT)), {N}}), 8, 8, 1, 2);
	c.Dispatch(N / 8, N / 8, 1);
	c.Barrier();
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(out, N * N * 16);
	for (const uint32_t at: {0u, N * N * 4u - 4u}) {
		PSM_NEAR(HostAs<float>(out)[at], 0.0f, 0.01f);
		PSM_NEAR(HostAs<float>(out)[at + 3u], 1.0f, 0.01f);
	}
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
