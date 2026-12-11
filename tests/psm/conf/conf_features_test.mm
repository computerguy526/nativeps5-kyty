// psm-src: tests/psm/conf/conf_host.mm
// What the compute passes of an engine use: storage images of every format, arrays and volumes, device addresses, wave
// operations, divergent control flow; and clears of targets through their memory.
#include "conf/conf_case.h"

#include <algorithm>
#include <utility>
using namespace Conf;

static T8 Sharp2D(uint64_t a, uint32_t w, uint32_t h, uint32_t format, uint32_t tile = 0x1b, uint32_t sel = 0xfacu) { return TextureSharp(a, w, h, format, tile, sel); }
static std::vector<uint32_t> Address(uint64_t a) { return {static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32u)}; }
static Cmd::Target AsTarget(uint64_t a, uint32_t w, uint32_t h, uint32_t format, uint32_t tile) {
	Cmd::Target t;
	t.address = a, t.w = w, t.h = h, t.format = format, t.tile = tile;
	return t;
}

// --- clears of a target through its memory --------------------------------------------------------

// A compute shader fills the memory of a 64-bit target with a 64-bit pattern (0, 0, 0, 1 as half floats): the clear of a
// HUD layer. The next draws blend onto it. Every pixel must start from the pattern, whole surface and padding alike.
static void MemoryClear(const char* name, bool drawn_before, bool same_submit, uint32_t w, uint32_t h) {
	const auto     t     = NewTarget(w, h, Rgba16F);
	const uint64_t bytes = uint64_t {(w + 127) & ~127u} * ((h + 63) & ~63u) * 8;
	if (drawn_before) {
		Cmd c = Begin(t);
		Fill(c, {{9, 8, 7, 6}});
		PSM_CHECK(SubmitAndWait(c.w));
	}
	Cmd c = Begin(t);
	c.Cs(CONF_CS(cs_fill64), Words({W(BufferSharp(t.address, 8, static_cast<uint32_t>(bytes / 8), 64)), {0u, 0x3c000000u}}), 64, 1, 1, 1);
	c.Dispatch(static_cast<uint32_t>(bytes / 8 / 64), 1, 1);
	c.Barrier();
	if (!same_submit) {
		PSM_CHECK(SubmitAndWait(c.w));
		c = Begin(t);
	}
	// out = src + dst * src alpha... as a HUD is drawn: the left half is covered with alpha 0.5.
	c.Cx(Pm4::CB_BLEND0_CONTROL, 1u | (5u << 8u) | (0u << 16u) | (5u << 24u) | (1u << 29u) | (1u << 30u));
	c.Scissor(0, 0, w / 2, h);
	Fill(c, {{0.25f, 0, 0, 0.5f}});
	const auto img = Render(c, t, name);
	Conf::ExpectRect(name, 1, img, 0, 0, w / 2, h, {{0.25f, 0, 0, 0.5f}});
	Conf::ExpectRect(name, 2, img, w / 2, 0, w, h, {{0, 0, 0, 1}});
}
PSM_TEST(clear_memory_rgba16f) {
	CONF_START();
	MemoryClear("clear_memory_fresh", false, true, 128, 64);
	MemoryClear("clear_memory_redrawn", true, true, 128, 64);
	MemoryClear("clear_memory_next_submit", true, false, 128, 64);
	MemoryClear("clear_memory_big", true, true, 1280, 720);
}
// The clear leaves the target, which is only sampled then (no draw in between).
PSM_TEST(clear_memory_then_sampled) {
	CONF_START();
	const auto     t     = NewTarget(128, 64, Rgba16F);
	const uint64_t bytes = 128 * 64 * 8;
	Cmd            c     = Begin(t);
	Fill(c, {{9, 8, 7, 6}});
	c.Barrier();
	c.Cs(CONF_CS(cs_fill64), Words({W(BufferSharp(t.address, 8, bytes / 8, 64)), {0u, 0x3c000000u}}), 64, 1, 1, 1);
	c.Dispatch(bytes / 8 / 64, 1, 1);
	EXPECT_ALL(Render(c, t, "clear_memory_then_sampled"), {{0, 0, 0, 1}});
}
// The SDK's fill kernel: the four pattern dwords in the user data, thread i writes dword i.
PSM_TEST(clear_memory_sdk_kernel) {
	CONF_START();
	for (const uint32_t hi : {0x3c000000u, 0u}) {
		const auto     t     = NewTarget(128, 64, Rgba16F);
		const uint32_t words = 128 * 64 * 2;
		Cmd            c     = Begin(t);
		Fill(c, {{9, 8, 7, 6}});
		PSM_CHECK(SubmitAndWait(c.w));
		c = Begin(t);
		c.Cs(CONF_CS(cs_fill_sdk), Words({W(BufferSharp(t.address, 4, words, F32_UINT)), {0u, hi, 0u, hi, words}}), 64, 1, 1, 1);
		c.Dispatch(words / 64, 1, 1);
		c.Barrier();
		c.Cx(Pm4::CB_BLEND0_CONTROL, 1u | (5u << 8u) | (0u << 16u) | (5u << 24u) | (1u << 29u) | (1u << 30u));
		c.Scissor(0, 0, 64, 64);
		Fill(c, {{0.25f, 0, 0, 0.5f}});
		const auto img = Render(c, t, hi != 0 ? "clear_memory_sdk_0001" : "clear_memory_sdk_0000");
		EXPECT_RECT(img, 0, 0, 64, 64, {{0.25f, 0, 0, hi != 0 ? 0.5f : 0.0f}});
		EXPECT_RECT(img, 64, 0, 128, 64, {{0, 0, 0, hi != 0 ? 1.0f : 0.0f}});
	}
}
// The same with a 128-bit fill (two pixels a write), and of a 32-bit target with its packed colour.
PSM_TEST(clear_memory_other_widths) {
	CONF_START();
	{
		const auto t = NewTarget(128, 64, Rgba16F);
		Cmd        c = Begin(t);
		Fill(c, {{1, 1, 1, 1}});
		c.Barrier();
		c.Cs(CONF_CS(cs_fill128), Words({W(BufferSharp(t.address, 16, 128 * 64 / 2, F32x4_FLOAT)), {0x38000000u, 0x3c003400u, 0x38000000u, 0x3c003400u}}), 64, 1, 1, 1);
		c.Dispatch(128 * 64 / 2 / 64, 1, 1);
		EXPECT_ALL(Render(c, t, "clear_memory_128"), {{0, 0.5f, 0.25f, 1}});
	}
	{
		const auto t = NewTarget(128, 128);
		Cmd        c = Begin(t);
		Fill(c, {{1, 1, 1, 1}});
		c.Barrier();
		c.Cs(CONF_CS(cs_fill128), Words({W(BufferSharp(t.address, 16, 128 * 128 / 4, F32x4_FLOAT)), {0x80ff0000u, 0x80ff0000u, 0x80ff0000u, 0x80ff0000u}}), 64, 1, 1, 1);
		c.Dispatch(128 * 128 / 4 / 64, 1, 1);
		EXPECT_ALL(Render(c, t, "clear_memory_32"), {{0, 0, 1, 128 / 255.0f}});
	}
}
// Only a part of the target's memory is overwritten: the rest keeps what was drawn.
// (Neither library does it: both keep the whole picture. Not counted.)
PSM_TEST(clear_memory_partial) {
	CONF_START();
	if (std::getenv("PSM_CONF_KNOWN") == nullptr) { PsmTest::Skipped() = true; return; }
	const auto t = NewTarget(128, 128); // one 64 KiB block: the second half of the memory is some half of the pixels
	Cmd        c = Begin(t);
	Fill(c, {{1, 0, 0, 1}});
	c.Barrier();
	c.DmaFill(t.address + 32768, 0xff00ff00u, 32768);
	const auto img = Render(c, t, "clear_memory_partial");
	uint32_t   red = 0, green = 0;
	for (uint32_t i = 0; i < 128 * 128; i++) {
		red += NearPixel(&img.px[i * 4], {{1, 0, 0, 1}}, 0.01f) ? 1 : 0;
		green += NearPixel(&img.px[i * 4], {{0, 1, 0, 1}}, 0.01f) ? 1 : 0;
	}
	PSM_EQ(red, 8192u);
	PSM_EQ(green, 8192u);
}
// Fill by compute through an image (image_store of one colour over the whole target), then blend.
PSM_TEST(clear_image_store_then_blend) {
	CONF_START();
	const auto t = NewTarget(128, 64, Rgba16F);
	Cmd        c = Begin(t);
	Fill(c, {{9, 9, 9, 9}});
	c.Barrier();
	c.Cs(CONF_CS(cs_image_fill), Words({W(Sharp2D(t.address, 128, 64, t.format)), W({0, 0, 0, 1})}), 8, 8, 1, 2);
	c.Dispatch(16, 8, 1);
	c.Barrier();
	c.Cx(Pm4::CB_BLEND0_CONTROL, 1u | (1u << 8u) | (1u << 30u));
	Fill(c, {{0.5f, 0, 0, 0}});
	EXPECT_ALL(Render(c, t, "clear_image_store_then_blend"), {{0.5f, 0, 0, 1}});
}

// --- storage images -------------------------------------------------------------------------------

static void Storage(const char* name, uint32_t format, uint32_t tile, float scale, uint32_t components) {
	const uint64_t a = Alloc(256 * 1024, 65536);
	Cmd            c;
	c.Cs(CONF_CS(cs_image_pattern), Words({W(Sharp2D(a, 64, 32, format, tile)), W({scale}), {0u}}), 8, 8, 1, 2);
	c.Dispatch(8, 4, 1);
	const auto img = Render(c, AsTarget(a, 64, 32, format, tile), name);
	int        bad = 0;
	for (uint32_t y = 0; y < 32; y++) {
		for (uint32_t x = 0; x < 64; x++) {
			const float e[4] = {x * scale, y * scale, (x + y) * scale, scale};
			for (uint32_t k = 0; k < components; k++) bad += std::fabs(img.At(x, y)[k] - e[k]) > 0.02f * std::fmax(1, e[k]) ? 1 : 0;
		}
	}
	if (bad != 0) std::fprintf(stderr, "     %s: %d values wrong; (5,7) is %s\n", name, bad, PixelText(img.At(5, 7)).c_str());
	PSM_EQ(bad, 0);
}
PSM_TEST(storage_formats) {
	CONF_START();
	Storage("storage_rgba16f", F16x4_FLOAT, 0x1b, 0.5f, 4);
	Storage("storage_rgba16f_64k", F16x4_FLOAT, 0x09, 0.5f, 4);
	Storage("storage_rgba32f", F32x4_FLOAT, 0x09, 0.5f, 4);
	Storage("storage_rgba8", F8888_UNORM, 0x1b, 1 / 128.0f, 4);
	Storage("storage_rgb10a2", 50, 0x1b, 1 / 128.0f, 3);
	Storage("storage_rg16f", 29, 0x09, 0.5f, 2);
	Storage("storage_r16f", 13, 0x09, 0.5f, 1);
	Storage("storage_r32f", F32_FLOAT, 0x09, 0.5f, 1);
	Storage("storage_r8", 1, 0x09, 1 / 128.0f, 1);
	Storage("storage_rg8", 14, 0x09, 1 / 128.0f, 2);
	Storage("storage_linear", F8888_UNORM, 0x00, 1 / 128.0f, 4);
}

static int WrongUint(uint64_t buffer, uint32_t w, uint32_t h, uint32_t (*expected)(uint32_t, uint32_t)) {
	CpuReads(buffer, uint64_t {w} * h * 4);
	int bad = 0;
	for (uint32_t y = 0; y < h; y++) for (uint32_t x = 0; x < w; x++) {
		const uint32_t v = HostAs<uint32_t>(buffer)[y * w + x];
		if (v != expected(x, y) && bad++ == 0) std::fprintf(stderr, "     (%u,%u) is %u, expected %u\n", x, y, v, expected(x, y));
	}
	return bad;
}
static uint64_t UintOut(Cmd& c, const T8& sharp, uint32_t w, uint32_t h) {
	const uint64_t out = Alloc(uint64_t {w} * h * 4, 256);
	c.Barrier();
	c.Cs(CONF_CS(cs_uint_image_to_buffer), Words({W(sharp), W(BufferSharp(out, 4, w * h, F32_UINT)), {w}}), 8, 8, 1, 2);
	c.Dispatch(w / 8, h / 8, 1);
	return out;
}
PSM_TEST(storage_uint_and_atomics) {
	CONF_START();
	const uint64_t a = Alloc(65536, 65536);
	const auto     sharp = Sharp2D(a, 64, 32, F32_UINT, 0x09);
	Cmd            c;
	c.Cs(CONF_CS(cs_image_pattern_uint), Words({W(sharp), {7u, 0u}}), 8, 8, 1, 2);
	c.Dispatch(8, 4, 1);
	const uint64_t o0 = UintOut(c, sharp, 64, 32);
	c.Barrier();
	c.Cs(CONF_CS(cs_image_atomic), Words({W(sharp), {100000u, 0u}}), 8, 8, 1, 2); // 4 threads a texel of the 32 x 16 corner
	c.Dispatch(8, 4, 1);
	const uint64_t o1 = UintOut(c, sharp, 64, 32);
	PSM_CHECK(SubmitAndWait(c.w));
	PSM_EQ(WrongUint(o0, 64, 32, [](uint32_t x, uint32_t y) { return x + y * 256 + 7; }), 0);
	PSM_EQ(WrongUint(o1, 64, 32, [](uint32_t x, uint32_t y) { return x + y * 256 + 7 + (x < 32 && y < 16 ? 400000u : 0u); }), 0);
}

// The bits of a float target read as integers (another format of the same memory), and the other way round.
PSM_TEST(storage_reinterpreted) {
	CONF_START();
	const uint64_t a = Alloc(65536, 65536);
	Cmd            c;
	c.Cs(CONF_CS(cs_image_pattern), Words({W(Sharp2D(a, 64, 32, F32_FLOAT, 0x09)), W({1.0f}), {0u}}), 8, 8, 1, 2);
	c.Dispatch(8, 4, 1);
	const uint64_t o = UintOut(c, Sharp2D(a, 64, 32, F32_UINT, 0x09), 64, 32);
	PSM_CHECK(SubmitAndWait(c.w));
	PSM_EQ(WrongUint(o, 64, 32, [](uint32_t x, uint32_t) { return std::bit_cast<uint32_t>(static_cast<float>(x)); }), 0);
}

PSM_TEST(storage_volume) {
	CONF_START();
	const uint64_t a = Alloc(1 << 20, 65536);
	auto           sharp = Sharp2D(a, 16, 16, F16x4_FLOAT, 0x09);
	sharp.w[3] = (sharp.w[3] & 0x0fffffffu) | (10u << 28u);
	sharp.w[4] = 15u;
	Cmd c;
	c.Cs(CONF_CS(cs_volume_pattern), Words({W(sharp), W({0.25f}), {0u}}), 4, 4, 4, 3);
	c.Sh(Pm4::COMPUTE_PGM_RSRC2, (10u << 1u) | (7u << 7u) | (2u << 11u)); // three group ids, three thread ids
	c.Dispatch(4, 4, 4);
	c.Barrier();
	const uint64_t out = Alloc(16 * 16 * 16, 256);
	c.Cs(CONF_CS(cs_volume_to_buffer), Words({W(sharp), W(BufferSharp(out, 16, 256, F32x4_FLOAT)), {16u, 11u}}), 8, 8, 1, 2);
	c.Dispatch(2, 2, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	const auto img = Fetch(out, 16, 16, "storage_volume");
	for (const auto& [x, y] : {std::pair<uint32_t, uint32_t> {0, 0}, {5, 3}, {15, 15}}) EXPECT_PX(img, x, y, {{x * 0.25f, y * 0.25f, 11 * 0.25f, 0.25f}});
}
PSM_TEST(storage_array) {
	CONF_START();
	const uint64_t a = Alloc(1 << 20, 65536);
	auto           sharp = Sharp2D(a, 32, 32, F16x4_FLOAT, 0x09);
	sharp.w[3] = (sharp.w[3] & 0x0fffffffu) | (13u << 28u);
	sharp.w[4] = 3u;
	Cmd                   c;
	std::vector<uint64_t> out;
	for (uint32_t s = 0; s < 4; s++) {
		c.Cs(CONF_CS(cs_array_pattern), Words({W(sharp), W({0.5f}), {s}}), 8, 8, 1, 2);
		c.Dispatch(4, 4, 1);
	}
	c.Barrier();
	for (uint32_t s = 0; s < 4; s++) {
		out.push_back(Alloc(32 * 32 * 16, 256));
		c.Cs(CONF_CS(cs_array_to_buffer), Words({W(sharp), W(BufferSharp(out[s], 16, 1024, F32x4_FLOAT)), {32u, s}}), 8, 8, 1, 2);
		c.Dispatch(4, 4, 1);
	}
	PSM_CHECK(SubmitAndWait(c.w));
	for (uint32_t s = 0; s < 4; s++) EXPECT_PX(Fetch(out[s], 32, 32), 9, 21, {{4.5f, 10.5f, s * 0.5f, 0.5f}});
}
// One mip level written through a T# whose base and last level are that level (a bloom/downsample chain).
PSM_TEST(storage_mips) {
	CONF_START();
	const uint64_t a = Alloc(1 << 20, 65536);
	Cmd            c;
	for (uint32_t mip = 0; mip < 4; mip++) {
		auto sharp = Sharp2D(a, 128, 128, F16x4_FLOAT, 0x09);
		sharp.w[3] |= (mip << 12u) | (mip << 16u);
		sharp.w[5] = 3u << 4u;
		c.Cs(CONF_CS(cs_image_pattern), Words({W(sharp), W({static_cast<float>(mip + 1)}), {0u}}), 8, 8, 1, 2);
		c.Dispatch((128u >> mip) / 8, (128u >> mip) / 8, 1);
		c.Barrier();
	}
	auto all = Sharp2D(a, 128, 128, F16x4_FLOAT, 0x09);
	all.w[3] |= 3u << 16u;
	all.w[5] = 3u << 4u;
	std::vector<uint64_t> out;
	for (uint32_t mip = 0; mip < 4; mip++) {
		const uint32_t n = 128u >> mip;
		out.push_back(Alloc(uint64_t {n} * n * 16, 256));
		c.Cs(CONF_CS(cs_mip_to_buffer), Words({W(all), W(BufferSharp(out[mip], 16, n * n, F32x4_FLOAT)), {n, mip}}), 8, 8, 1, 2);
		c.Dispatch(n / 8, n / 8, 1);
	}
	PSM_CHECK(SubmitAndWait(c.w));
	for (uint32_t mip = 0; mip < 4; mip++) EXPECT_PX(Fetch(out[mip], 128u >> mip, 128u >> mip), 3, 5, {{3.0f * (mip + 1), 5.0f * (mip + 1), 8.0f * (mip + 1), static_cast<float>(mip + 1)}});
}

// --- sampling in compute --------------------------------------------------------------------------

PSM_TEST(compute_sample_gather) {
	CONF_START();
	const uint64_t a = Alloc(65536, 65536);
	const auto     sharp = Sharp2D(a, 64, 64, F16x4_FLOAT, 0x1b);
	const uint64_t o0 = Alloc(64 * 64 * 16, 256), o1 = Alloc(64 * 64 * 16, 256);
	Cmd            c;
	c.Cs(CONF_CS(cs_image_pattern), Words({W(sharp), W({1.0f}), {0u}}), 8, 8, 1, 2);
	c.Dispatch(8, 8, 1);
	c.Barrier();
	c.Cs(CONF_CS(cs_sample), Words({W(sharp), W(SamplerSharp(true)), W(BufferSharp(o0, 16, 4096, F32x4_FLOAT))}), 8, 8, 1, 2);
	c.Dispatch(8, 8, 1);
	c.Cs(CONF_CS(cs_gather), Words({W(sharp), W(SamplerSharp(false)), W(BufferSharp(o1, 16, 4096, F32x4_FLOAT))}), 8, 8, 1, 2);
	c.Dispatch(8, 8, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	const auto s = Fetch(o0, 64, 64, "compute_sample"), g = Fetch(o1, 64, 64, "compute_gather");
	EXPECT_PX(s, 20, 33, {{20, 33, 53, 1}});
	EXPECT_PX(s, 63, 0, {{63, 0, 63, 1}});
	// gather4 at the corner of texels (19,32) (20,33): (x, y+1) (x+1, y+1) (x+1, y) (x, y), red = x.
	EXPECT_PX(g, 20, 33, {{19, 20, 20, 19}});
}
PSM_TEST(compute_resinfo) {
	CONF_START();
	const uint64_t out = Alloc(64);
	auto           sharp = Sharp2D(Alloc(65536, 65536), 96, 40, F8888_UNORM, 0x09);
	sharp.w[3] |= 2u << 16u;
	sharp.w[5] = 2u << 4u;
	Cmd c;
	c.Cs(CONF_CS(cs_resinfo), Words({W(sharp), W(BufferSharp(out, 16, 4, F32x4_FLOAT))}), 1, 1, 1, 0);
	c.Dispatch(1, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(out, 16);
	const auto* p = HostAs<uint32_t>(out);
	PSM_EQ(p[0], 96u);
	PSM_EQ(p[1], 40u);
	PSM_EQ(p[3], 3u);
}

// --- device addresses -----------------------------------------------------------------------------

PSM_TEST(address_global_copy) {
	CONF_START();
	constexpr uint32_t N = 1024;
	const uint64_t     a = Alloc(N * 4, 65536), b = Alloc(N * 4, 65536);
	for (uint32_t i = 0; i < N; i++) HostAs<uint32_t>(a)[i] = i * 7;
	CpuWrote(a, N * 4);
	Cmd c;
	c.Cs(CONF_CS(cs_global_copy), Words({Address(a), {0u, 0u}, W(BufferSharp(b, 4, N, F32_UINT)), {0u}}), 64, 1, 1, 1);
	c.Dispatch(N / 64, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(b, N * 4);
	int bad = 0;
	for (uint32_t i = 0; i < N; i++) bad += HostAs<uint32_t>(b)[i] != i * 7;
	PSM_EQ(bad, 0);
}
// A pointer chase through memory the GPU wrote just before (a tree the engine builds on the GPU).
PSM_TEST(address_linked_list) {
	CONF_START();
	const uint64_t nodes = Alloc(16 * 1024 * 5, 16384), staging = Alloc(64 * 5, 256), out = Alloc(256);
	// Node k is at nodes + k * 16 KiB (its own page), and points to the next.
	Cmd c;
	for (uint32_t k = 0; k < 4; k++) {
		const uint64_t next = nodes + (k + 1) * 16384ull;
		const uint32_t node[4] = {static_cast<uint32_t>(next), static_cast<uint32_t>(next >> 32u), 10u + k, 0};
		std::memcpy(HostAs<uint32_t>(staging + k * 64), node, 16);
	}
	CpuWrote(staging, 320);
	for (uint32_t k = 0; k < 4; k++) {
		c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(staging + k * 64, 4, 4, F32_UINT)), W(BufferSharp(nodes + k * 16384ull, 4, 4, F32_UINT)), {0u}}), 64, 1, 1, 1);
		c.Dispatch(1, 1, 1);
	}
	c.Barrier();
	c.Cs(CONF_CS(cs_linked_list), Words({Address(nodes), {0u, 0u}, W(BufferSharp(out, 4, 64, F32_UINT))}), 64, 1, 1, 0);
	c.Dispatch(1, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(out, 256);
	PSM_EQ(HostAs<uint32_t>(out)[0], 10u + 11 + 12 + 13);
	PSM_EQ(HostAs<uint32_t>(out)[63], 10u + 11 + 12 + 13);
}

// All-ones words (a float NaN to a careless printer of constants) must stay what they are: "no hit", "no index".
PSM_TEST(wave_all_ones) {
	CONF_START();
	const uint32_t src[4] = {5, 0xffffffffu, 0x7fc00000u, 0xffffffffu};
	std::vector<uint32_t> words;
	for (uint32_t i = 0; i < 64; i++) words.push_back(src[i & 3]);
	const uint64_t out = Alloc(64 * 16, 256);
	Cmd            c;
	c.Cs(CONF_CS(cs_all_ones), Words({W(BufferSharp(out, 16, 64, F32x4_FLOAT)), W(BufferSharp(Upload(words.data(), 256), 4, 64, F32_UINT))}), 64, 1, 1, 1);
	c.Dispatch(1, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(out, 64 * 16);
	int bad = 0;
	for (uint32_t i = 0; i < 64; i++) {
		const auto* p = HostAs<uint32_t>(out) + i * 4;
		bad += p[0] != 0xffffffffu || p[1] != ((i & 1) != 0 ? 0xffffffffu : i) || p[2] != src[i & 3] || p[3] != (src[i & 3] == 0xffffffffu ? 1u : 0u);
	}
	PSM_EQ(bad, 0);
}

// Buffers that overlap each other in all ways, across a 16 MiB border of guest memory: what is written through one is
// read through another, in the same submit and in later ones (one page reached through two Metal buffers reads stale).
PSM_TEST(address_overlapping_buffers) {
	CONF_START();
	const uint64_t area   = Alloc(48ull << 20u, 16ull << 20u);
	const uint64_t border = area + (16ull << 20u);
	const struct {
		int64_t  at; // from the border
		uint32_t words;
	} views[] = {{-65536, 16384}, {-131072, 65536}, {0, 16384}, {-4096, 2048}, {-16384, 8192}, {-(8 << 20), 4u << 20u}, {4096, 1024}, {-65536, 32768}};
	const uint64_t out = Alloc(65536, 256);
	int            bad = 0;
	uint32_t       value = 1;
	for (const auto& w : views) {
		for (const auto& r : views) {
			// The words both hold.
			const int64_t lo = std::max(w.at, r.at), hi = std::min(w.at + int64_t {w.words} * 4, r.at + int64_t {r.words} * 4);
			if (hi <= lo) continue;
			const uint32_t n = static_cast<uint32_t>(std::min<int64_t>((hi - lo) / 4, 4096)) / 64 * 64;
			const uint32_t in_w = static_cast<uint32_t>((lo - w.at) / 4), in_r = static_cast<uint32_t>((lo - r.at) / 4);
			value += 100000;
			Cmd c;
			c.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(border + w.at, 4, w.words, F32_UINT)), {value}}), 64, 1, 1, 1);
			c.Dispatch(w.words / 64, 1, 1);
			c.Barrier();
			// Through the other view (its start, so the V# base differs): copy the common words out.
			c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(border + r.at + in_r * 4ull, 4, r.words - in_r, F32_UINT)), W(BufferSharp(out, 4, 16384, F32_UINT)), {0u}}), 64, 1, 1, 1);
			c.Dispatch(n / 64, 1, 1);
			PSM_CHECK(SubmitAndWait(c.w));
			CpuReads(out, n * 4);
			for (uint32_t i = 0; i < n; i++) {
				if (HostAs<uint32_t>(out)[i] != value + in_w + i && bad++ == 0) {
					std::fprintf(stderr, "     written at %lld + %u words, read at %lld: word %u is %u, expected %u\n", (long long)w.at, w.words, (long long)r.at, i, HostAs<uint32_t>(out)[i], value + in_w + i);
				}
			}
		}
	}
	PSM_EQ(bad, 0);
}

// The same for indices and for a texture: their bytes lie across a 16 MiB border of guest memory no buffer has crossed
// yet, and are written by dispatches of the same submit through one buffer on each side.
PSM_TEST(address_overlapping_draw_inputs) {
	CONF_START();
	for (const bool texture : {false, true}) {
		const uint64_t border = Alloc(32ull << 20u, 16ull << 20u) + (16ull << 20u);
		const auto     t      = NewTarget(64, 64);
		Cmd            c      = Begin(t);
		Fill(c, {{0, 0, 0, 1}});
		const uint32_t      n = texture ? 4096 : 96; // words, half on each side
		std::vector<uint32_t> words(n);
		if (texture) {
			for (auto& w : words) w = 0xff00ff00u; // green, 64 x 64 linear
		} else {
			for (uint32_t i = 0; i < n; i++) words[i] = (const uint32_t[]) {0, 1, 2, 2, 1, 3}[i % 6];
		}
		const uint64_t src = Upload(words.data(), n * 4), at = border - n * 2ull;
		for (uint32_t half = 0; half < 2; half++) {
			c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(src + half * n * 2ull, 4, n / 2, F32_UINT)), W(BufferSharp(at + half * n * 2ull, 4, n / 2, F32_UINT)), {0u}}), 64, 1, 1, 1);
			c.Dispatch((n / 2 + 63) / 64, 1, 1);
		}
		c.Barrier();
		if (texture) {
			c.Vs(CONF_VS(vs_full), W({0.0f}));
			c.Ps(CONF_PS(ps_tex), Words({W(Sharp2D(at, 64, 64, F8888_UNORM, 0)), W(SamplerSharp(false))}));
			c.DrawAuto(3);
		} else {
			const Vertex v[] = {{{-1, 1, 0, 1}, {0, 1, 0, 1}}, {{1, 1, 0, 1}, {0, 1, 0, 1}}, {{-1, -1, 0, 1}, {0, 1, 0, 1}}, {{1, -1, 0, 1}, {0, 1, 0, 1}}};
			c.Vs(CONF_VS(vs_pull), VertexSharp(Upload(v, sizeof v), 4));
			c.Ps(CONF_PS(ps_attr), {0u});
			c.DrawIndexed(at, n, 1);
		}
		EXPECT_ALL(Render(c, t, texture ? "overlapping_texture" : "overlapping_indices"), {{0, 1, 0, 1}});
	}
}

// --- waves and control flow -----------------------------------------------------------------------

PSM_TEST(wave_operations) {
	CONF_START();
	const uint64_t out = Alloc(128 * 16, 256);
	Cmd            c;
	c.Cs(CONF_CS(cs_wave), W(BufferSharp(out, 16, 128, F32x4_FLOAT)), 64, 1, 1, 1);
	c.Dispatch(2, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(out, 128 * 16);
	const auto* p = HostAs<uint32_t>(out);
	int         bad = 0;
	for (uint32_t i = 0; i < 128; i++) {
		const uint32_t lane = i & 63;
		const bool     ok   = p[i * 4] == lane && p[i * 4 + 1] == 64 && p[i * 4 + 2] == 0 && p[i * 4 + 3] == ((lane & 1) != 0 ? 7u : 9u);
		if (!ok && bad++ == 0) std::fprintf(stderr, "     thread %u: %u %u %u %u\n", i, p[i * 4], p[i * 4 + 1], p[i * 4 + 2], p[i * 4 + 3]);
	}
	PSM_EQ(bad, 0);
}
PSM_TEST(wave_divergent_loop) {
	CONF_START();
	const uint64_t out = Alloc(128 * 4, 256);
	Cmd            c;
	c.Cs(CONF_CS(cs_loop), W(BufferSharp(out, 4, 128, F32_UINT)), 64, 1, 1, 1);
	c.Dispatch(2, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(out, 512);
	int bad = 0;
	for (uint32_t i = 0; i < 128; i++) bad += HostAs<uint32_t>(out)[i] != (i & 63) * ((i & 63) + 1) / 2;
	PSM_EQ(bad, 0);
}
PSM_TEST(wave_waterfall_descriptors) {
	CONF_START();
	std::vector<uint32_t> table;
	for (uint32_t k = 0; k < 4; k++) {
		const uint64_t src = Alloc(64 * 4, 256);
		for (uint32_t i = 0; i < 64; i++) HostAs<uint32_t>(src)[i] = k * 1000 + i;
		CpuWrote(src, 256);
		const auto v = W(BufferSharp(src, 4, 64, F32_UINT));
		table.insert(table.end(), v.begin(), v.end());
	}
	const uint64_t t = Upload(table.data(), table.size() * 4, 256), out = Alloc(256, 256);
	Cmd            c;
	c.Cs(CONF_CS(cs_waterfall), Words({Address(t), {0u, 0u}, W(BufferSharp(out, 4, 64, F32_UINT))}), 64, 1, 1, 1);
	c.Dispatch(1, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(out, 256);
	int bad = 0;
	for (uint32_t i = 0; i < 64; i++) bad += HostAs<uint32_t>(out)[i] != (i & 3) * 1000 + i;
	PSM_EQ(bad, 0);
}
PSM_TEST(buffer_bytes) {
	CONF_START();
	std::vector<uint8_t> src(256);
	for (uint32_t i = 0; i < 256; i++) src[i] = static_cast<uint8_t>(i * 5 + 200);
	const uint64_t a = Upload(src.data(), 256, 256), out = Alloc(64 * 16, 256);
	Cmd            c;
	auto raw = BufferSharp(a, 0, 256, F32_UINT);
	raw.w[3] |= 3u << 28u; // OOB_SELECT raw
	c.Cs(CONF_CS(cs_bytes), Words({W(raw), W(BufferSharp(out, 16, 64, F32x4_FLOAT))}), 64, 1, 1, 1);
	c.Dispatch(1, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(out, 64 * 16);
	int bad = 0;
	for (uint32_t i = 0; i < 64; i++) {
		uint16_t h = 0;
		uint32_t d = 0;
		std::memcpy(&h, &src[i * 2], 2);
		std::memcpy(&d, &src[i * 4], 4);
		const auto* p = HostAs<uint32_t>(out) + i * 4;
		if (i == 1 && p[0] != src[1]) std::fprintf(stderr, "     thread 1: %x %x %x %x, bytes %x %x %x\n", p[0], p[1], p[2], p[3], src[1], h, d);
		bad += p[0] != src[i] || p[1] != static_cast<uint32_t>(static_cast<int8_t>(src[i])) || p[2] != h || p[3] != d;
	}
	PSM_EQ(bad, 0);
}
// USE_THREAD_DIMENSIONS: the counts are threads, the last group runs partly.
PSM_TEST(dispatch_thread_dimensions) {
	CONF_START();
	const uint64_t out = Alloc(192 * 4, 256);
	Cmd            c;
	c.Cs(CONF_CS(cs_thread_dims), W(BufferSharp(out, 4, 192, F32_UINT)), 64, 1, 1, 1);
	c.Packet(Pm4::IT_DISPATCH_DIRECT, {100u, 1u, 1u, 0x21u});
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(out, 192 * 4);
	int bad = 0;
	for (uint32_t i = 0; i < 192; i++) bad += HostAs<uint32_t>(out)[i] != (i < 100 ? 1u : 0u);
	PSM_EQ(bad, 0);
}

// --- 64-bit atomics (Apple9 and later; the row the maximum comes from must win over the other row's larger low dword)

PSM_TEST(atomic64_image_max) {
	CONF_START();
	const auto sharp = Sharp2D(Alloc(1 << 17, 65536), 16, 16, F32x2_UINT);
	Cmd        c;
	for (int i = 0; i < 2; i++) { // the second one changes nothing
		c.Cs(CONF_CS(cs_image_max64), Words({W(sharp)}), 8, 8, 1, 2);
		c.Dispatch(4, 4, 1);
		c.Barrier();
	}
	// A plain read of the same texture (two integers).
	const uint64_t out = Alloc(16 * 16 * 16, 256);
	c.Cs(CONF_CS(cs_image_to_buffer), Words({W(sharp), W(BufferSharp(out, 16, 256, F32x4_FLOAT)), {16u}}), 8, 8, 1, 2);
	c.Dispatch(2, 2, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(out, 16 * 16 * 16);
	const auto* p = HostAs<uint32_t>(out);
	for (uint32_t i = 0; i < 256; i += 37) {
		PSM_EQ(p[i * 4], (i % 16) * 2 + 1);
		PSM_EQ(p[i * 4 + 1], (i / 16) * 2 + 1);
	}
}

PSM_TEST(atomic64_buffer_max) {
	CONF_START();
	const uint64_t b = Alloc(256, 256);
	Cmd            c;
	c.Cs(CONF_CS(cs_buffer_max64), Words({W(BufferSharp(b, 8, 4, F32_UINT))}), 64, 1, 1, 1);
	c.Dispatch(1, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(b, 256);
	PSM_EQ(HostAs<uint32_t>(b)[0], 0u);
	PSM_EQ(HostAs<uint32_t>(b)[1], 63u);
}

// --- a prefix sum of a wave: every step reads lanes that fail the condition of the reading lane (the first of a row), so
// the wave operations have to run in all lanes, not only where the condition holds

PSM_TEST(wave_prefix_sum) {
	CONF_START();
	const uint64_t b = Alloc(256, 256);
	Cmd            c;
	c.Cs(CONF_CS(cs_wave_scan), Words({W(BufferSharp(b, 4, 64, F32_UINT))}), 64, 1, 1, 0);
	c.Dispatch(1, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(b, 256);
	int bad = 0;
	for (uint32_t i = 0; i < 64; i++) bad += HostAs<uint32_t>(b)[i] != (i + 1) * (i + 1) ? 1 : 0;
	PSM_EQ(bad, 0);
	PSM_EQ(HostAs<uint32_t>(b)[15], 256u);
	PSM_EQ(HostAs<uint32_t>(b)[63], 4096u);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
