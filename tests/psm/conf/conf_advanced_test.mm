// psm-src: tests/psm/conf/conf_host.mm
// Resource reuse between stages, texture kinds, stencil, queues, GDS, predication.
#include "conf/conf_case.h"

#include <utility>
using namespace Conf;

static Cmd::Target AsTarget(uint64_t a, uint32_t w, uint32_t h, uint32_t format, uint32_t tile) {
	Cmd::Target t;
	t.address = a, t.w = w, t.h = h, t.format = format, t.tile = tile;
	return t;
}
static void CopyCs(Cmd& c, uint64_t src, uint64_t dst, uint32_t n, uint32_t exor = 0) {
	c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(src, 4, n, F32_UINT)), W(BufferSharp(dst, 4, n, F32_UINT)), {exor}}), 64, 1, 1, 1);
	c.Dispatch((n + 63) / 64, 1, 1);
}

// --- buffers between stages -----------------------------------------------------------------------

// Compute writes the vertices and the indices a draw of the same submit reads.
PSM_TEST(reuse_compute_vertices_indices) {
	CONF_START();
	const auto   t   = NewTarget(32, 32);
	const Vertex q[] = {{{-1, 1, 0, 1}, {1, 1, 0, 1}}, {{1, 1, 0, 1}, {1, 1, 0, 1}}, {{-1, -1, 0, 1}, {1, 1, 0, 1}}, {{1, -1, 0, 1}, {1, 1, 0, 1}}};
	const uint32_t idx[] = {0, 1, 2, 2, 1, 3};
	const uint64_t vb = Alloc(256), ib = Alloc(256);
	Cmd            c = Begin(t);
	Fill(c, {{0, 0, 1, 1}});
	CopyCs(c, Upload(q, sizeof q), vb, sizeof q / 4);
	CopyCs(c, Upload(idx, sizeof idx), ib, 6);
	c.Barrier();
	c.Vs(CONF_VS(vs_pull), VertexSharp(vb, 4));
	c.Ps(CONF_PS(ps_attr), {0u});
	c.DrawIndexed(ib, 6, 1);
	EXPECT_ALL(Render(c, t, "reuse_compute_vertices_indices"), {{1, 1, 0, 1}});
}

// Compute writes the constants a pixel shader reads; twice, with a draw in between that must see the first value.
PSM_TEST(reuse_compute_constants) {
	CONF_START();
	const auto     t   = NewTarget(32, 32);
	const uint64_t cb  = Alloc(256);
	const float    a[] = {0, 0, 0, 0, 1, 0, 0, 1}, b[] = {0, 0, 0, 0, 0, 1, 0, 1};
	Cmd            c   = Begin(t);
	c.Vs(CONF_VS(vs_full), W({0.0f}));
	c.Ps(CONF_PS(ps_cbuf), W(BufferSharp(cb, 16, 2, F32x4_FLOAT)));
	CopyCs(c, Upload(a, sizeof a), cb, 8);
	c.Barrier();
	c.Scissor(0, 0, 16, 32);
	c.DrawAuto(3);
	c.Barrier();
	CopyCs(c, Upload(b, sizeof b), cb, 8);
	c.Barrier();
	c.Scissor(16, 0, 16, 32);
	c.DrawAuto(3);
	const auto img = Render(c, t, "reuse_compute_constants");
	EXPECT_RECT(img, 0, 0, 16, 32, {{1, 0, 0, 1}});
	EXPECT_RECT(img, 16, 0, 32, 32, {{0, 1, 0, 1}});
}

// A linear texture whose bytes a compute shader writes through a buffer, sampled before and after.
PSM_TEST(reuse_compute_texture_bytes) {
	CONF_START();
	std::vector<uint32_t> red(64 * 16, 0xff0000ffu), green(64 * 16, 0xff00ff00u);
	const uint64_t        tex = Upload(red.data(), red.size() * 4, 65536), src = Upload(green.data(), green.size() * 4);
	const auto            view = AsTarget(tex, 64, 16, F8888_UNORM, 0);
	Cmd                   c;
	EXPECT_ALL(Render(c, view, "reuse_texture_bytes_0"), {{1, 0, 0, 1}});
	Cmd d;
	CopyCs(d, src, tex, 64 * 16);
	EXPECT_ALL(Render(d, view, "reuse_texture_bytes_1"), {{0, 1, 0, 1}});
}

// The same through DMA_DATA.
PSM_TEST(reuse_dma_texture_bytes) {
	CONF_START();
	std::vector<uint32_t> red(64 * 16, 0xff0000ffu), blue(64 * 16, 0xffff0000u);
	const uint64_t        tex = Upload(red.data(), red.size() * 4, 65536), src = Upload(blue.data(), blue.size() * 4);
	const auto            view = AsTarget(tex, 64, 16, F8888_UNORM, 0);
	Cmd                   c;
	EXPECT_ALL(Render(c, view, "reuse_dma_texture_0"), {{1, 0, 0, 1}});
	Cmd d;
	d.DmaCopy(tex, src, 64 * 16 * 4);
	EXPECT_ALL(Render(d, view, "reuse_dma_texture_1"), {{0, 0, 1, 1}});
}

// The same memory as two targets of other formats and sizes (a frame graph's transient memory), both read back.
PSM_TEST(reuse_target_memory) {
	CONF_START();
	const auto a = NewTarget(128, 64, Rgba16F);
	auto       b = a;
	b.w = 64, b.h = 128, b.layout = Rgba8.layout, b.type = Rgba8.type, b.format = Rgba8.format, b.bpe = 4;
	for (int round = 0; round < 3; round++) {
		Cmd c = Begin(a);
		Fill(c, {{2, 3, 4, 1}});
		const uint64_t oa = CopyOut(c, a);
		c.Barrier();
		c.DrawDefaults();
		c.Color(0, b);
		c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
		c.Viewport(64, 128);
		Fill(c, {{0.5f, 0.25f, 1, 1}});
		const uint64_t ob = CopyOut(c, b);
		PSM_CHECK(SubmitAndWait(c.w));
		EXPECT_ALL(Fetch(oa, a.w, a.h, "reuse_target_a"), {{2, 3, 4, 1}});
		EXPECT_ALL(Fetch(ob, b.w, b.h, "reuse_target_b"), {{0.5f, 0.25f, 1, 1}});
	}
}

// A target cleared by a DMA fill of its memory, then blended onto.
PSM_TEST(reuse_target_dma_clear) {
	CONF_START();
	const auto t = NewTarget(128, 128);
	Cmd        c = Begin(t);
	Fill(c, {{1, 1, 1, 1}});
	c.Barrier();
	c.DmaFill(t.address, 0xff800000u, 128 * 128 * 4); // blue 128, alpha 255
	c.Barrier();
	c.Cx(Pm4::CB_BLEND0_CONTROL, 1u | (1u << 8u) | (1u << 30u));
	Fill(c, {{0.5f, 0, 0, 0}});
	EXPECT_ALL(Render(c, t, "reuse_target_dma_clear"), {{0.5f, 0, 128 / 255.0f, 1}});
}

// --- buffer formats -------------------------------------------------------------------------------

static void Formatted(const char* name, uint32_t format, uint32_t stride, const void* data, uint32_t bytes, uint32_t n, const std::vector<V4f>& e, uint32_t dst_sel = 0xfacu) {
	const uint64_t dst = Alloc(uint64_t {64} * 16);
	Cmd            c;
	auto src = BufferSharp(Upload(data, bytes), stride, n, format);
	src.w[3] = (src.w[3] & ~0xfffu) | dst_sel;
	c.Cs(CONF_CS(cs_formatted), Words({W(src), W(BufferSharp(dst, 16, 64, F32x4_FLOAT))}), 64, 1, 1, 1);
	c.Dispatch(1, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	const auto img = Fetch(dst, 64, 1, name);
	for (uint32_t i = 0; i < e.size(); i++) Conf::ExpectAt(name, 0, img, i, 0, e[i], 0.002f);
}
PSM_TEST(buffer_formats) {
	CONF_START();
	const uint8_t  u8[]  = {255, 0, 51, 102, 0, 255, 0, 0};
	const uint16_t h16[] = {0x3c00, 0xc000, 0x3800, 0x0000, 0x4200, 0, 0, 0x3c00};
	const float    f2[]  = {1.5f, -2, 3, 4};
	const float    f3[]  = {1, 2, 3, 4, 5, 6};
	Formatted("buffer_rgba8", F8888_UNORM, 4, u8, sizeof u8, 2, {{{1, 0, 0.2f, 0.4f}}, {{0, 1, 0, 0}}, {{0, 0, 0, 0}}});
	Formatted("buffer_rgba16f", F16x4_FLOAT, 8, h16, sizeof h16, 2, {{{1, -2, 0.5f, 0}}, {{3, 0, 0, 1}}});
	Formatted("buffer_rg32f", 64, 8, f2, sizeof f2, 2, {{{1.5f, -2, 0, 1}}, {{3, 4, 0, 1}}}, 4u | (5u << 3u) | (1u << 9u));
	Formatted("buffer_rgb32f", 74, 12, f3, sizeof f3, 2, {{{1, 2, 3, 1}}, {{4, 5, 6, 1}}}, 4u | (5u << 3u) | (6u << 6u) | (1u << 9u));
	Formatted("buffer_r8", 1, 1, u8, sizeof u8, 8, {{{1, 0, 0, 1}}, {{0, 0, 0, 1}}, {{0.2f, 0, 0, 1}}}, 4u | (1u << 9u));
}

// --- texture kinds --------------------------------------------------------------------------------

// Two slices of an array target, each drawn with its own colour; the array is then read slice by slice.
PSM_TEST(target_array_slices) {
	CONF_START();
	const auto     t = NewTarget(64, 64);
	const uint64_t array = Alloc(128ull * 128 * 4 * 4, 65536); // 4 slices of one 64 KiB block each
	auto           s = t;
	s.address = array;
	Cmd c = Begin(s);
	for (uint32_t slice = 0; slice < 4; slice++) {
		c.Cx(Pm4::CB_COLOR0_VIEW, slice | (slice << 13u));
		Fill(c, {{slice / 4.0f, 1 - slice / 4.0f, 0, 1}});
	}
	c.Barrier();
	auto sharp = TextureSharp(array, 64, 64, F8888_UNORM, 0x1b);
	sharp.w[3] = (sharp.w[3] & 0x0fffffffu) | (13u << 28u); // 2D array
	sharp.w[4] = 3u;                                        // last slice
	std::vector<uint64_t> out;
	for (uint32_t slice = 0; slice < 4; slice++) {
		out.push_back(Alloc(64 * 64 * 16, 256));
		c.Cs(CONF_CS(cs_array_to_buffer), Words({W(sharp), W(BufferSharp(out[slice], 16, 64 * 64, F32x4_FLOAT)), {64u, slice}}), 8, 8, 1, 2);
		c.Dispatch(8, 8, 1);
	}
	PSM_CHECK(SubmitAndWait(c.w));
	for (uint32_t slice = 0; slice < 4; slice++) EXPECT_ALL(Fetch(out[slice], 64, 64, ("target_array_" + std::to_string(slice)).c_str()), {{slice / 4.0f, 1 - slice / 4.0f, 0, 1}});
}

// The mip levels of a target (a bloom chain): level k drawn with its own colour, read with image_load_mip.
PSM_TEST(target_mips) {
	CONF_START();
	const uint64_t a = Alloc(1ull << 20u, 65536);
	Cmd            c;
	c.DrawDefaults();
	c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
	Cmd::Target t;
	t.address = a, t.w = 128, t.h = 128;
	c.Color(0, t);
	c.Cx(Pm4::CB_COLOR0_ATTRIB2, 127u | (127u << 14u) | (3u << 28u)); // 4 levels
	for (uint32_t mip = 0; mip < 4; mip++) {
		c.Cx(Pm4::CB_COLOR0_VIEW, mip << 26u);
		c.Viewport(static_cast<float>(128u >> mip), static_cast<float>(128u >> mip));
		Fill(c, {{mip == 0 ? 1.0f : 0.0f, mip == 1 ? 1.0f : 0.0f, mip == 2 ? 1.0f : 0.0f, 1}});
	}
	c.Barrier();
	auto sharp = TextureSharp(a, 128, 128, F8888_UNORM, 0x1b);
	sharp.w[3] |= 3u << 16u; // LAST_LEVEL
	sharp.w[5] = 3u << 4u;   // MAX_MIP
	std::vector<uint64_t> out;
	for (uint32_t mip = 0; mip < 4; mip++) {
		const uint32_t size = 128u >> mip;
		out.push_back(Alloc(uint64_t {size} * size * 16, 256));
		c.Cs(CONF_CS(cs_mip_to_buffer), Words({W(sharp), W(BufferSharp(out[mip], 16, size * size, F32x4_FLOAT)), {size, mip}}), 8, 8, 1, 2);
		c.Dispatch((size + 7) / 8, (size + 7) / 8, 1);
	}
	PSM_CHECK(SubmitAndWait(c.w));
	for (uint32_t mip = 0; mip < 4; mip++) {
		EXPECT_ALL(Fetch(out[mip], 128u >> mip, 128u >> mip, ("target_mip_" + std::to_string(mip)).c_str()),
		           {{mip == 0 ? 1.0f : 0.0f, mip == 1 ? 1.0f : 0.0f, mip == 2 ? 1.0f : 0.0f, 1}});
	}
}

// Random bytes as mip chains, arrays and volumes: only compared with the reference (conf.sh diff).
static uint64_t Noise(uint64_t size) {
	std::vector<uint8_t> px(size);
	uint32_t             s = 0x9999u;
	for (auto& b : px) s = s * 1664525u + 1013904223u, b = static_cast<uint8_t>(s >> 24u);
	return Upload(px.data(), size, 65536);
}
static void Kind(const char* name, const T8& sharp, const uint32_t* shader, size_t words, uint32_t w, uint32_t h, uint32_t arg) {
	const uint64_t out = Alloc(uint64_t {w} * h * 16, 256);
	Cmd            c;
	c.Cs(Shader(0, shader, words), Words({W(sharp), W(BufferSharp(out, 16, w * h, F32x4_FLOAT)), {w, arg}}), 8, 8, 1, 2);
	c.Dispatch((w + 7) / 8, (h + 7) / 8, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	const auto img = Fetch(out, w, h, name);
	// Noise: a texel whose four bytes are all zero is one in 4 thousand million; a part that was not uploaded is zero.
	uint32_t empty = 0;
	for (uint32_t i = 0; i < w * h; i++) empty += img.px[i * 4] == 0 && img.px[i * 4 + 1] == 0 && img.px[i * 4 + 2] == 0 && img.px[i * 4 + 3] == 0 ? 1 : 0;
	if (empty != 0) std::fprintf(stderr, "     %s: %u of %u texels are empty\n", name, empty, w * h);
	PSM_EQ(empty, 0u);
}
PSM_TEST(kind_mip_chain) {
	CONF_START();
	for (const uint32_t tile : {0x09u, 0x05u}) {
		auto sharp = TextureSharp(Noise(1 << 20), 256, 128, F8888_UNORM, tile);
		sharp.w[3] |= 8u << 16u;
		sharp.w[5] = 8u << 4u;
		for (const uint32_t mip : {0u, 1u, 2u, 3u, 4u}) {
			const std::string n = "kind_mip_" + std::to_string(tile) + "_" + std::to_string(mip);
			Kind(n.c_str(), sharp, Sh::cs_mip_to_buffer, std::size(Sh::cs_mip_to_buffer), std::max(256u >> mip, 1u), std::max(128u >> mip, 1u), mip);
		}
	}
}
PSM_TEST(kind_array) {
	CONF_START();
	auto sharp = TextureSharp(Noise(2 << 20), 128, 128, F8888_UNORM, 0x09);
	sharp.w[3] = (sharp.w[3] & 0x0fffffffu) | (13u << 28u);
	sharp.w[4] = 7u;
	for (const uint32_t slice : {0u, 3u, 7u}) Kind(("kind_array_" + std::to_string(slice)).c_str(), sharp, Sh::cs_array_to_buffer, std::size(Sh::cs_array_to_buffer), 128, 128, slice);
}
PSM_TEST(kind_volume) {
	CONF_START();
	auto sharp = TextureSharp(Noise(2 << 20), 32, 32, F8888_UNORM, 0x09);
	sharp.w[3] = (sharp.w[3] & 0x0fffffffu) | (10u << 28u);
	sharp.w[4] = 31u;
	for (const uint32_t z : {0u, 1u, 17u, 31u}) Kind(("kind_volume_" + std::to_string(z)).c_str(), sharp, Sh::cs_volume_to_buffer, std::size(Sh::cs_volume_to_buffer), 32, 32, z);
}

// Many small tiled textures used for the first time in one submit (a level's first frame), in batches of 1 to 12: none may
// come out with an empty part.
PSM_TEST(kind_upload_burst) {
	CONF_START();
	for (const uint32_t batch : {1u, 2u, 4u, 8u, 12u}) {
		std::vector<uint64_t> out;
		Cmd                   c;
		for (uint32_t k = 0; k < batch; k++) {
			out.push_back(Alloc(128 * 128 * 16, 256));
			c.Cs(CONF_CS(cs_image_to_buffer), Words({W(TextureSharp(Noise(65536), 128, 128, F8888_UNORM, 0x09)), W(BufferSharp(out[k], 16, 128 * 128, F32x4_FLOAT)), {128u}}), 8, 8, 1, 2);
			c.Dispatch(16, 16, 1);
		}
		PSM_CHECK(SubmitAndWait(c.w));
		for (uint32_t k = 0; k < batch; k++) {
			const auto img   = Fetch(out[k], 128, 128);
			uint32_t   empty = 0;
			for (uint32_t i = 0; i < 128 * 128; i++) empty += img.px[i * 4] == 0 && img.px[i * 4 + 1] == 0 && img.px[i * 4 + 2] == 0 && img.px[i * 4 + 3] == 0 ? 1 : 0;
			if (empty != 0) std::fprintf(stderr, "     batch of %u, texture %u: %u texels are empty\n", batch, k, empty);
			PSM_EQ(empty, 0u);
		}
	}
}

// A cube map of 6 linear faces... drawn as targets: each face its own colour, sampled by face.
PSM_TEST(target_cube_faces) {
	CONF_START();
	const uint64_t cube = Alloc(128ull * 128 * 4 * 6, 65536);
	const auto     t    = NewTarget(96, 16);
	Cmd::Target    face;
	face.address = cube, face.w = 64, face.h = 64;
	Cmd c = Begin(face);
	for (uint32_t f = 0; f < 6; f++) {
		c.Cx(Pm4::CB_COLOR0_VIEW, f | (f << 13u));
		Fill(c, {{f / 5.0f, 0.5f, 1 - f / 5.0f, 1}});
	}
	c.Barrier();
	auto sharp = TextureSharp(cube, 64, 64, F8888_UNORM, 0x1b);
	sharp.w[3] = (sharp.w[3] & 0x0fffffffu) | (11u << 28u); // cube
	sharp.w[4] = 5u;
	c.Color(0, t);
	c.Cx(Pm4::CB_COLOR0_VIEW, 0u);
	c.Viewport(96, 16);
	c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 1), 6));
	for (uint32_t f = 0; f < 6; f++) {
		c.Scissor(f * 16, 0, 16, 16);
		c.Ps(CONF_PS(ps_cube), Words({W(sharp), W(SamplerSharp(false)), W({static_cast<float>(f)})}));
		c.DrawAuto(6);
	}
	const auto img = Render(c, t, "target_cube_faces");
	for (uint32_t f = 0; f < 6; f++) EXPECT_RECT(img, f * 16, 0, f * 16 + 16, 16, {{f / 5.0f, 0.5f, 1 - f / 5.0f, 1}});
}

// --- depth and stencil ----------------------------------------------------------------------------

// A depth prepass and an EQUAL pass with another program of the same position: nothing may fail the test.
PSM_TEST(depth_equal_prepass) {
	CONF_START();
	const auto     t = NewTarget(128, 128);
	const uint64_t d = Alloc(128 * 128 * 4, 65536);
	Cmd            c = Begin(t);
	c.Depth(d, 128, 128, 7, true, true, 1.0f);
	Fill(c, {{0, 0, 0, 1}}, 1.0f);
	const auto user = Words({W(BufferSharp(Quad(-1.3f, -1.3f, 1.3f, 1.3f, 0.4f), 32, 6, F32x4_FLOAT)), W({0.9553f, 0.2955f})});
	c.Cx(Pm4::CB_TARGET_MASK, 0u);
	c.Depth(d, 128, 128, 1, true);
	c.Vs(CONF_VS(vs_rotate), user);
	c.Ps(CONF_PS(ps_color), W({1, 0, 0, 1}));
	c.DrawAuto(6);
	c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
	c.Depth(d, 128, 128, 2, false); // equal
	c.Vs(CONF_VS(vs_rotate2), user);
	c.Ps(CONF_PS(ps_color), W({0, 1, 0, 1}));
	c.DrawAuto(6);
	const auto img = Render(c, t, "depth_equal_prepass");
	EXPECT_RECT(img, 24, 24, 104, 104, {{0, 1, 0, 1}});
}

// A comparison sampler on a depth target: the left half is nearer than the reference, the right half is not.
PSM_TEST(depth_compare_sampler) {
	CONF_START();
	const auto     t = NewTarget(64, 64);
	const uint64_t d = Alloc(128 * 128 * 4, 65536);
	Cmd            c = Begin(t);
	c.Depth(d, 64, 64, 7, true, true, 1.0f);
	Fill(c, {{0, 0, 0, 1}}, 1.0f);
	c.Depth(d, 64, 64, 7, true);
	c.Scissor(0, 0, 32, 64);
	Fill(c, {{0, 0, 0, 1}}, 0.25f);
	c.Scissor(0, 0, 64, 64);
	c.Barrier();
	c.Cx(Pm4::DB_Z_INFO, 0u);
	c.Cx(Pm4::DB_DEPTH_CONTROL, 0u);
	auto sampler = SamplerSharp(false);
	sampler.w[0] |= 1u << 12u; // DEPTH_COMPARE_FUNC less: reference < texel
	c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 1), 6));
	c.Ps(CONF_PS(ps_shadow), Words({W(TextureSharp(d, 64, 64, F32_FLOAT, 0x18)), W(sampler), W({0.5f})}));
	c.DrawAuto(6);
	const auto img = Render(c, t, "depth_compare_sampler");
	EXPECT_RECT(img, 0, 0, 31, 64, {{0, 0, 0, 1}});
	EXPECT_RECT(img, 33, 0, 64, 64, {{1, 1, 1, 1}});
}

// Stencil: the left half marks 1; then only where it is 1 is drawn green, where it is not blue.
PSM_TEST(stencil_mark_and_test) {
	CONF_START();
	const auto     t = NewTarget(64, 64);
	const uint64_t d = Alloc(128 * 128 * 4, 65536), s = Alloc(256 * 256, 65536);
	Cmd            c = Begin(t);
	c.Depth(d, 64, 64, 7, true, false, 1.0f);
	c.Cx(Pm4::DB_STENCIL_INFO, 1u | (0x18u << 4u));
	c.Cx(Pm4::DB_STENCIL_READ_BASE, static_cast<uint32_t>(s >> 8u));
	c.Cx(Pm4::DB_STENCIL_WRITE_BASE, static_cast<uint32_t>(s >> 8u));
	c.Cx(Pm4::DB_STENCIL_CLEAR, 0u);
	c.Cx(Pm4::DB_RENDER_CONTROL, 3u); // clear depth and stencil
	Fill(c, {{0, 0, 0, 1}}, 1.0f);
	c.Cx(Pm4::DB_RENDER_CONTROL, 0u);
	const auto stencil = [&](uint32_t func, uint32_t pass_op, uint32_t ref) {
		c.Cx(Pm4::DB_DEPTH_CONTROL, 1u | (func << 8u) | (func << 20u) | (1u << 7u));
		c.Cx(Pm4::DB_STENCIL_CONTROL, (pass_op << 4u) | (pass_op << 16u));
		c.Cx(Pm4::DB_STENCILREFMASK, ref | (0xffu << 8u) | (0xffu << 16u) | (1u << 24u));
		c.Cx(Pm4::DB_STENCILREFMASK_BF, ref | (0xffu << 8u) | (0xffu << 16u) | (1u << 24u));
	};
	stencil(7, 3, 1); // always, replace with the reference
	c.Scissor(0, 0, 32, 64);
	Fill(c, {{1, 0, 0, 1}}, 0.5f);
	c.Scissor(0, 0, 64, 64);
	stencil(2, 0, 1); // equal 1, keep
	Fill(c, {{0, 1, 0, 1}}, 0.5f);
	stencil(5, 0, 1); // not equal 1
	Fill(c, {{0, 0, 1, 1}}, 0.5f);
	const auto img = Render(c, t, "stencil_mark_and_test");
	EXPECT_RECT(img, 0, 0, 32, 64, {{0, 1, 0, 1}});
	EXPECT_RECT(img, 32, 0, 64, 64, {{0, 0, 1, 1}});
}

// The same, but what marks the stencil is a shader for a mask of integers with its colours off: the pass it comes in has
// a colour target such a shader cannot go with. It marks all the same, and leaves the colours alone.
PSM_TEST(stencil_marked_by_a_mask_of_integers) {
	CONF_START();
	const auto     t = NewTarget(64, 64);
	const uint64_t d = Alloc(128 * 128 * 4, 65536), s = Alloc(256 * 256, 65536);
	for (const uint32_t format : {7u, 8u}) { // UINT16_ABGR, SINT16_ABGR
		Cmd c = Begin(t);
		c.Depth(d, 64, 64, 7, true, false, 1.0f);
		c.Cx(Pm4::DB_STENCIL_INFO, 1u | (0x18u << 4u));
		c.Cx(Pm4::DB_STENCIL_READ_BASE, static_cast<uint32_t>(s >> 8u));
		c.Cx(Pm4::DB_STENCIL_WRITE_BASE, static_cast<uint32_t>(s >> 8u));
		const auto stencil = [&](uint32_t func, uint32_t pass_op, uint32_t ref) {
			c.Cx(Pm4::DB_DEPTH_CONTROL, 1u | (func << 8u) | (func << 20u) | (1u << 7u));
			c.Cx(Pm4::DB_STENCIL_CONTROL, (pass_op << 4u) | (pass_op << 16u));
			c.Cx(Pm4::DB_STENCILREFMASK, ref | (0xffu << 8u) | (0xffu << 16u) | (1u << 24u));
			c.Cx(Pm4::DB_STENCILREFMASK_BF, ref | (0xffu << 8u) | (0xffu << 16u) | (1u << 24u));
		};
		stencil(7, 3, 0); // everything 0
		Fill(c, {{1, 0, 0, 1}}, 0.5f);
		stencil(7, 3, 1);
		c.Cx(Pm4::CB_TARGET_MASK, 0u);
		c.Cx(Pm4::SPI_SHADER_COL_FORMAT, format);
		c.Cx(Pm4::DB_SHADER_CONTROL, (1u << 4u) | (1u << 6u)); // KILL_ENABLE: the shader runs
		c.Scissor(0, 0, 32, 64);
		Fill(c, {{1, 1, 1, 1}}, 0.5f);
		c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
		c.Cx(Pm4::SPI_SHADER_COL_FORMAT, 0x99999999u);
		c.Cx(Pm4::DB_SHADER_CONTROL, 1u << 4u);
		c.Scissor(0, 0, 64, 48);
		stencil(2, 0, 1); // equal 1
		Fill(c, {{0, 1, 0, 1}}, 0.5f);
		const auto img = Render(c, t, format == 7 ? "stencil_marked_by_a_mask_of_integers" : nullptr);
		EXPECT_RECT(img, 0, 0, 32, 48, {{0, 1, 0, 1}});
		EXPECT_RECT(img, 32, 0, 64, 64, {{1, 0, 0, 1}});
		EXPECT_RECT(img, 0, 48, 32, 64, {{1, 0, 0, 1}});
	}
}

// Read-only depth: tested against while the pixel shader samples it.
PSM_TEST(depth_test_and_sample) {
	CONF_START();
	const auto     t = NewTarget(64, 64, Rgba16F);
	const uint64_t d = Alloc(128 * 128 * 4, 65536);
	Cmd            c = Begin(t);
	c.Depth(d, 64, 64, 7, true, true, 1.0f);
	Fill(c, {{0, 0, 0, 1}}, 1.0f);
	c.Depth(d, 64, 64, 7, true);
	c.Scissor(0, 0, 32, 64);
	Fill(c, {{0, 0, 0, 1}}, 0.25f);
	c.Scissor(0, 0, 64, 64);
	c.Barrier();
	c.Depth(d, 64, 64, 1, false); // less, no write
	c.Cx(Pm4::DB_DEPTH_VIEW, (1u << 24u) | (1u << 25u));
	c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 1, 0.5f), 6));
	c.Ps(CONF_PS(ps_tex), Words({W(TextureSharp(d, 64, 64, F32_FLOAT, 0x18, 4u | (4u << 3u) | (4u << 6u) | (1u << 9u))), W(SamplerSharp(false))}));
	c.DrawAuto(6);
	const auto img = Render(c, t, "depth_test_and_sample");
	EXPECT_RECT(img, 0, 0, 32, 64, {{0, 0, 0, 1}});
	EXPECT_RECT(img, 32, 0, 64, 64, {{1, 1, 1, 1}});
}

// --- queues, GDS, predication ---------------------------------------------------------------------

// The graphics queue waits (WAIT_REG_MEM) for a label the compute queue writes after its dispatch.
PSM_TEST(queue_async_compute) {
	CONF_START();
	const uint64_t a = Alloc(4096), b = Alloc(4096), label = Alloc(8, 8);
	Cmd            g;
	g.w.insert(g.w.end(), {0xc0053c00u, 0x13u, static_cast<uint32_t>(label), static_cast<uint32_t>(label >> 32u), 0x55u, 0xffffffffu, 10u});
	CopyCs(g, a, b, 1024, 0);
	Cmd k;
	k.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(a, 4, 1024, F32_UINT)), {60u}}), 64, 1, 1, 1);
	k.Dispatch(16, 1, 1);
	k.Label(label, 0x55u);
	const uint64_t done = Alloc(8, 8);
	g.Label(done, 0x66u);
	Submit(g.w);
	SubmitCompute(0, k.w);
	PSM_CHECK(WaitValue(done, 0x66u));
	PSM_CHECK(SubmitAndWait({}));
	CpuReads(b, 4096);
	int bad = 0;
	for (uint32_t i = 0; i < 1024; i++) bad += HostAs<uint32_t>(b)[i] != 60 + i;
	PSM_EQ(bad, 0);
}

// The queue that waits is there first, long before the one that writes the label: it really stops. Each way round.
PSM_TEST(queue_waits_for_a_later_one) {
	CONF_START();
	for (const bool graphics_waits : {true, false}) {
		const uint64_t a = Alloc(4096), b = Alloc(4096), label = Alloc(8, 8), done = Alloc(8, 8);
		Cmd            waits, writes;
		waits.w.insert(waits.w.end(),
		               {0xc0053c00u, 0x13u, static_cast<uint32_t>(label), static_cast<uint32_t>(label >> 32u), 0x55u, 0xffffffffu, 10u});
		CopyCs(waits, a, b, 1024, 0);
		waits.Label(done, 0x66u);
		writes.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(a, 4, 1024, F32_UINT)), {60u}}), 64, 1, 1, 1);
		writes.Dispatch(16, 1, 1);
		writes.Label(label, 0x55u);
		if (graphics_waits) Submit(waits.w);
		else SubmitCompute(1, waits.w);
		usleep(20000);
		CpuReads(done, 4);
		PSM_CHECK(*HostAs<uint32_t>(done) != 0x66u); // it has not run
		if (graphics_waits) SubmitCompute(0, writes.w);
		else Submit(writes.w);
		PSM_CHECK(WaitValue(done, 0x66u));
		PSM_CHECK(SubmitAndWait({}));
		CpuReads(b, 4096);
		int bad = 0;
		for (uint32_t i = 0; i < 1024; i++) bad += HostAs<uint32_t>(b)[i] != 60 + i;
		PSM_EQ(bad, 0);
	}
}

PSM_TEST(gds_counter) {
	CONF_START();
	const uint64_t dst = Alloc(64);
	Cmd            c;
	c.Dma((2u << 29u) | (1u << 20u) | (1u << 31u), 5, 0, 4); // GDS dword 0 = 5
	c.Cs(CONF_CS(cs_gds), {}, 64, 1, 1, 1);
	c.Dispatch(4, 1, 1);
	c.Barrier();
	c.Dma((1u << 29u) | (1u << 31u), 0, dst, 4); // GDS -> memory
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(dst, 4);
	PSM_EQ(*HostAs<uint32_t>(dst), 5u + 256u);
}

// SET_PREDICATION on a 64-bit value: draws are skipped when it says so.
PSM_TEST(predication_bool) {
	CONF_START();
	const auto     t = NewTarget(32, 32);
	const uint64_t yes[] = {1}, no[] = {0};
	const uint64_t ay = Upload(yes, 8, 16), an = Upload(no, 8, 16);
	Cmd            c = Begin(t);
	const auto     predicate = [&](uint64_t a, uint32_t op, uint32_t condition) {
		c.Packet(Pm4::IT_SET_PREDICATION, {(condition << 8u) | (op << 16u), static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32u)});
	};
	Fill(c, {{0, 0, 0, 1}});
	const auto draw = [&](uint32_t x, V4f colour) {
		c.Scissor(x, 0, 16, 32);
		c.Vs(CONF_VS(vs_full), W({0.0f}));
		c.Ps(CONF_PS(ps_color), W({colour.v[0], colour.v[1], colour.v[2], colour.v[3]}));
		c.w.insert(c.w.end(), {0xc0012d01u, 3u, 2u}); // DRAW_INDEX_AUTO with the predicate bit
	};
	predicate(ay, 3, 1);
	draw(0, {{1, 0, 0, 1}});
	predicate(an, 3, 1);
	draw(16, {{0, 1, 0, 1}});
	predicate(0, 0, 0);
	const auto img = Render(c, t, "predication_bool");
	EXPECT_RECT(img, 0, 0, 16, 32, {{1, 0, 0, 1}});
	EXPECT_RECT(img, 16, 0, 32, 32, {{0, 0, 0, 1}});
}

// --- metadata (fast clears) -----------------------------------------------------------------------

// The target's DCC memory is filled with a clear code; the next draw blends onto the cleared colour.
static void DccClear(const char* name, uint32_t word, V4f expected, bool compute, uint32_t clear0 = 0, uint32_t clear1 = 0) {
	const uint32_t n = 512;
	Cmd::Target    t;
	t.w = t.h = n;
	t.address          = Alloc(uint64_t {n} * n * 4, 65536);
	const uint64_t dcc = Alloc(4096, 65536);
	std::memset(Host(dcc), 0xff, 4096); // uncompressed
	CpuWrote(dcc, 4096);
	const auto bind = [&](Cmd& c) {
		c.Color(0, t, (1u << 28u)); // DCC_ENABLE
		c.Cx(Pm4::CB_COLOR0_DCC_CONTROL, 0x208u);
		c.Cx(Pm4::CB_COLOR0_DCC_BASE, static_cast<uint32_t>(dcc >> 8u));
		c.Cx(Pm4::CB_COLOR0_DCC_BASE_EXT, static_cast<uint32_t>(dcc >> 40u));
		c.Cx(Pm4::CB_COLOR0_CLEAR_WORD0, clear0);
		c.Cx(Pm4::CB_COLOR0_CLEAR_WORD1, clear1);
	};
	Cmd c = Begin(t);
	bind(c);
	Fill(c, {{0.6f, 0.6f, 0.6f, 0.6f}});
	for (int frame = 0; frame < 2; frame++) { // twice: the second frame clears what the first one drew
		c.Barrier();
		if (compute) {
			c.Cs(CONF_CS(cs_fill_sdk), Words({W(BufferSharp(dcc, 4, 1024, F32_UINT)), {word, word, word, word, 1024u}}), 64, 1, 1, 1);
			c.Dispatch(16, 1, 1);
		} else {
			c.DmaFill(dcc, word, 4096);
		}
		c.Barrier();
		c.Cx(Pm4::CB_BLEND0_CONTROL, 1u | (1u << 8u) | (1u << 30u));
		c.Scissor(0, 0, n / 2, n);
		Fill(c, {{0, 0, 0.25f, 0}});
		c.Scissor(0, 0, n, n);
	}
	const auto img = Render(c, t, name);
	Conf::ExpectRect(name, 1, img, n / 2, 0, n, n, expected, 0.006f);
	expected.v[2] = std::fmin(1, expected.v[2] + 0.25f);
	Conf::ExpectRect(name, 2, img, 0, 0, n / 2, n, expected, 0.006f);
}
PSM_TEST(meta_dcc_clear) {
	CONF_START();
	DccClear("meta_dcc_0000", 0x00000000u, {{0, 0, 0, 0}}, false);
	DccClear("meta_dcc_0001", 0x40404040u, {{0, 0, 0, 1}}, false);
	DccClear("meta_dcc_1110", 0x80808080u, {{1, 1, 1, 0}}, false);
	DccClear("meta_dcc_1111", 0xc0c0c0c0u, {{1, 1, 1, 1}}, false);
	DccClear("meta_dcc_reg", 0x20202020u, {{0, 1, 0, 1}}, false, 0xff00ff00u);
}
PSM_TEST(meta_dcc_clear_compute) {
	CONF_START();
	DccClear("meta_dcc_cs_0000", 0x00000000u, {{0, 0, 0, 0}}, true);
	DccClear("meta_dcc_cs_0001", 0x40404040u, {{0, 0, 0, 1}}, true);
	DccClear("meta_dcc_cs_reg", 0x20202020u, {{0, 1, 0, 1}}, true, 0xff00ff00u);
}
// A kernel copies one target's DCC memory over another's (an engine's copy of its scene colour: the texels by one
// dispatch, the DCC by another). Both hold a clear code from a frame ago: no clear of either.
PSM_TEST(meta_dcc_copied) {
	CONF_START();
	const uint32_t n = 512;
	Cmd::Target    t[2];
	uint64_t       dcc[2];
	Cmd            c;
	c.DrawDefaults();
	c.Viewport(n, n);
	c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
	const auto bind = [&](uint32_t i) {
		c.Color(0, t[i], (1u << 28u)); // DCC_ENABLE
		c.Cx(Pm4::CB_COLOR0_DCC_CONTROL, 0x208u);
		c.Cx(Pm4::CB_COLOR0_DCC_BASE, static_cast<uint32_t>(dcc[i] >> 8u));
		c.Cx(Pm4::CB_COLOR0_DCC_BASE_EXT, static_cast<uint32_t>(dcc[i] >> 40u));
	};
	for (uint32_t i = 0; i < 2; i++) {
		t[i].w = t[i].h = n;
		t[i].address    = Alloc(uint64_t {n} * n * 4, 65536);
		dcc[i]          = Alloc(4096, 65536);
		std::memset(Host(dcc[i]), 0, 4096);
		CpuWrote(dcc[i], 4096);
		bind(i);
		Fill(c, i == 0 ? V4f {{1, 0, 0, 1}} : V4f {{0, 1, 0, 1}});
	}
	c.Barrier();
	c.Cs(CONF_CS(cs_formatted), Words({W(BufferSharp(dcc[0], 16, 256, F32x4_FLOAT)), W(BufferSharp(dcc[1], 16, 256, F32x4_FLOAT))}), 64, 1, 1, 1);
	c.Dispatch(4, 1, 1);
	c.Barrier();
	c.DrawDefaults();
	c.Viewport(n, n);
	c.Cx(Pm4::CB_TARGET_MASK, 0xfu);
	bind(1);
	c.Cx(Pm4::CB_BLEND0_CONTROL, 1u | (1u << 8u) | (1u << 30u));
	c.Scissor(0, 0, n / 2, n);
	Fill(c, {{0, 0, 0.25f, 0}});
	const auto img = Render(c, t[1], "meta_dcc_copied");
	EXPECT_RECT(img, 0, 0, n / 2, n, {{0, 1, 0.25f, 1}}, 0.006f);
	EXPECT_RECT(img, n / 2, 0, n, n, {{0, 1, 0, 1}}, 0.006f);
}
// HTILE filled with a clear word: the depth is DB_DEPTH_CLEAR again.
static void HtileClear(const char* name, bool compute) {
	const uint32_t n = 512;
	const auto     t = NewTarget(n, n);
	const uint64_t d = Alloc(uint64_t {n} * n * 4, 65536), htile = Alloc(65536, 65536);
	const auto     depth = [&](Cmd& c, uint32_t func, bool write) {
        c.Depth(d, n, n, func, write, false, 0.0f);
        c.Cx(Pm4::DB_Z_INFO, 3u | (0x18u << 4u) | (1u << 29u)); // TILE_SURFACE_ENABLE
        c.Cx(Pm4::DB_HTILE_DATA_BASE, static_cast<uint32_t>(htile >> 8u));
        c.Cx(Pm4::DB_HTILE_DATA_BASE_HI, static_cast<uint32_t>(htile >> 40u));
	};
	Cmd c = Begin(t);
	for (int frame = 0; frame < 2; frame++) {
		c.Barrier();
		if (compute) {
			c.Cs(CONF_CS(cs_fill_sdk), Words({W(BufferSharp(htile, 4, 8192, F32_UINT)), {0xfffffff0u, 0xfffffff0u, 0xfffffff0u, 0xfffffff0u, 8192u}}), 64, 1, 1, 1);
			c.Dispatch(128, 1, 1);
		} else {
			c.DmaFill(htile, 0xfffffff0u, 32768);
		}
		c.Barrier();
		depth(c, 7, false);
		Fill(c, {{0, 0, 0, 1}});
		depth(c, 4, true); // greater (reverse Z): everything is in front of the clear
		c.Scissor(0, 0, n / 2, n);
		Fill(c, {{1, 0, 0, 1}}, 0.8f);
		c.Scissor(0, 0, n, n);
		Fill(c, {{0, 1, 0, 1}}, 0.3f); // behind the red half, in front of the clear
	}
	const auto img = Render(c, t, name);
	Conf::ExpectRect(name, 1, img, 0, 0, n / 2, n, {{1, 0, 0, 1}});
	Conf::ExpectRect(name, 2, img, n / 2, 0, n, n, {{0, 1, 0, 1}});
}
PSM_TEST(meta_htile_clear) {
	CONF_START();
	HtileClear("meta_htile_dma", false);
	HtileClear("meta_htile_cs", true);
}

// --- rasteriser kinds -----------------------------------------------------------------------------

PSM_TEST(raster_lines_points) {
	CONF_START();
	const auto t = NewTarget(64, 64);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	// A horizontal line through the centres of row 16, from x = 8 to 40.
	const float y = 1 - 2 * 16.5f / 64;
	c.Uc(Pm4::VGT_PRIMITIVE_TYPE, 2u);
	c.Cx(Pm4::PA_SU_LINE_CNTL, 8u);
	c.Vs(CONF_VS(vs_pull), VertexSharp(Vertices({{{2 * 8.0f / 64 - 1, y, 0, 1}, {1, 0, 0, 1}}, {{2 * 40.0f / 64 - 1, y, 0, 1}, {1, 0, 0, 1}}}), 2));
	c.Ps(CONF_PS(ps_attr), {0u});
	c.DrawAuto(2);
	const auto img = Render(c, t, "raster_lines_points");
	EXPECT_RECT(img, 10, 16, 38, 17, {{1, 0, 0, 1}});
	EXPECT_RECT(img, 0, 20, 64, 64, {{0, 0, 0, 1}});
	EXPECT_RECT(img, 44, 0, 64, 64, {{0, 0, 0, 1}});
}

// Slope-scaled and constant depth bias: the same quad drawn again nearer by the bias.
PSM_TEST(raster_depth_bias) {
	CONF_START();
	const auto     t = NewTarget(64, 64);
	const uint64_t d = Alloc(128 * 128 * 4, 65536);
	Cmd            c = Begin(t);
	c.Depth(d, 64, 64, 7, true, true, 1.0f);
	Fill(c, {{0, 0, 0, 1}}, 1.0f);
	c.Depth(d, 64, 64, 7, true);
	c.Vs(CONF_VS(vs_pull), VertexSharp(Quad(-1, -1, 1, 1, 0.5f), 6));
	c.Ps(CONF_PS(ps_color), W({1, 0, 0, 1}));
	c.DrawAuto(6);
	c.Depth(d, 64, 64, 1, false); // less
	c.Cx(Pm4::PA_SU_SC_MODE_CNTL, (1u << 11u) | (1u << 12u));
	c.Cx(Pm4::PA_SU_POLY_OFFSET_DB_FMT_CNTL, 0u);
	c.Cx(Pm4::PA_SU_POLY_OFFSET_CLAMP, 0u);
	const auto bias = [&](float offset) {
		c.Cx(Pm4::PA_SU_POLY_OFFSET_FRONT_SCALE, 0.0f);
		c.Cx(Pm4::PA_SU_POLY_OFFSET_BACK_SCALE, 0.0f);
		c.Cx(Pm4::PA_SU_POLY_OFFSET_FRONT_OFFSET, offset);
		c.Cx(Pm4::PA_SU_POLY_OFFSET_BACK_OFFSET, offset);
	};
	bias(-64.0f);
	c.Scissor(0, 0, 32, 64);
	c.Ps(CONF_PS(ps_color), W({0, 1, 0, 1}));
	c.DrawAuto(6); // nearer: passes
	bias(64.0f);
	c.Scissor(32, 0, 32, 64);
	c.DrawAuto(6); // farther: fails
	const auto img = Render(c, t, "raster_depth_bias");
	EXPECT_RECT(img, 0, 0, 32, 64, {{0, 1, 0, 1}});
	EXPECT_RECT(img, 32, 0, 64, 64, {{1, 0, 0, 1}});
}

// Vertices outside of 0..w in z are clipped (DX clip space), and kept with the clip disabled.
PSM_TEST(raster_z_clip) {
	CONF_START();
	const auto t = NewTarget(64, 32);
	Cmd        c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	c.Scissor(0, 0, 32, 32);
	Fill(c, {{1, 0, 0, 1}}, 1.5f); // behind the far plane
	c.Scissor(32, 0, 32, 32);
	c.Cx(Pm4::PA_CL_CLIP_CNTL, (1u << 19u) | (1u << 26u) | (1u << 27u)); // no near/far clip
	Fill(c, {{0, 1, 0, 1}}, 1.5f);
	const auto img = Render(c, t, "raster_z_clip");
	EXPECT_RECT(img, 0, 0, 32, 32, {{0, 0, 0, 1}});
	EXPECT_RECT(img, 32, 0, 64, 32, {{0, 1, 0, 1}});
}

// Perspective: attributes divided by w.
PSM_TEST(raster_perspective) {
	CONF_START();
	const auto     t = NewTarget(64, 64, Rgba16F);
	Cmd            c = Begin(t);
	// The left edge at w = 1, the right one at w = 4.
	const uint64_t v = Vertices({{{-1, 1, 0, 1}, {0, 0, 0, 1}}, {{4, 4, 0, 4}, {1, 0, 0, 1}}, {{-1, -1, 0, 1}, {0, 1, 0, 1}},
	                             {{-1, -1, 0, 1}, {0, 1, 0, 1}}, {{4, 4, 0, 4}, {1, 0, 0, 1}}, {{4, -4, 0, 4}, {1, 1, 0, 1}}});
	c.Vs(CONF_VS(vs_pull), VertexSharp(v, 6));
	c.Ps(CONF_PS(ps_attr), {0u});
	c.DrawAuto(6);
	const auto img = Render(c, t, "raster_perspective");
	for (const uint32_t x : {4u, 20u, 32u, 50u, 60u}) {
		const float s = (x + 0.5f) / 64, u = s / 4 / ((1 - s) + s / 4);
		const float* p = img.At(x, 40);
		PSM_NEAR(p[0], u, 0.01);
	}
}

// SPI_PS_INPUT_CNTL.FLAT_SHADE: the provoking (first) vertex's value over the whole triangle.
PSM_TEST(raster_flat_shade) {
	CONF_START();
	const auto t = NewTarget(64, 64, Rgba16F);
	Cmd        c = Begin(t);
	const uint64_t v = Vertices({{{-1, 1, 0, 1}, {1, 0, 0, 1}}, {{3, 1, 0, 1}, {0, 1, 0, 1}}, {{-1, -3, 0, 1}, {0, 0, 1, 1}}});
	c.Cx(Pm4::SPI_PS_INPUT_CNTL_0, 1u << 10u);
	c.Vs(CONF_VS(vs_pull), VertexSharp(v, 3));
	c.Ps(CONF_PS(ps_attr), {0u});
	c.DrawAuto(3);
	(void)Render(c, t, "raster_flat_shade"); // compared with the reference only
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
