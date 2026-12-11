// psmetal conformance: what the title profiles' words do, one case per word (the rules: psm_settings.h). The words that
// are on here are off in conf_words_off_test.mm, which holds the same streams to the behaviour without them.
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_words.h"

#include <bit>
#include <cstdlib>
using namespace Conf;

// The library reads them once.
static const bool g_env = [] {
	setenv("KYTY_COMPUTE_IMAGE_COPY", "1", 1);
	setenv("NPS5_PSM_BLOCK_VIEWS", "1", 1);
	setenv("KYTY_BACK_ADDRESS_BASES", "1", 1);
	setenv("KYTY_DMA_PREFAULT_EXTENT_KB", "4096", 1);
	setenv("KYTY_GDS_EOP_MODE", "defer", 1);
	setenv("KYTY_MESH_RESTART", "1", 1);
	setenv("NPS5_PSM_MESH_RESTART", "1", 1);
	setenv("KYTY_PREDICATION_NO_DRAIN", "2", 1);
	return true;
}();

// KYTY_PREDICATION_NO_DRAIN=2: a predicate a program of the same submit writes is the one that counts.
PSM_TEST(words_predicate_written_by_the_gpu) {
	CONF_START();
	const auto     t = NewTarget(32, 32);
	const uint64_t zero[] = {0}, one[] = {1};
	const uint64_t on = Upload(zero, 8, 16), off = Upload(one, 8, 16); // what the CPU left there is wrong
	Cmd            c = Begin(t);
	Fill(c, {{0, 0, 0, 1}});
	c.Barrier();
	CopyWords(c, Upload(one, 8, 16), on, 2);
	CopyWords(c, Upload(zero, 8, 16), off, 2);
	c.Barrier();
	Draw(c, t);
	for (int half = 0; half < 2; half++) {
		const uint64_t at = half == 0 ? on : off;
		c.Packet(Pm4::IT_SET_PREDICATION, {(1u << 8u) | (1u << 12u) | (3u << 16u), static_cast<uint32_t>(at), static_cast<uint32_t>(at >> 32u)});
		c.Scissor(half * 16, 0, 16, 32);
		c.Vs(CONF_VS(vs_full), W({0.0f}));
		c.Ps(CONF_PS(ps_color), W({0, 1, 0, 1}));
		c.w.insert(c.w.end(), {0xc0012d01u, 3u, 2u}); // DRAW_INDEX_AUTO with the predicate bit
	}
	c.Packet(Pm4::IT_SET_PREDICATION, {0u, 0u, 0u});
	const auto img = Render(c, t, "words_predicate_written_by_the_gpu");
	EXPECT_RECT(img, 0, 0, 16, 32, {{0, 1, 0, 1}});
	EXPECT_RECT(img, 16, 0, 32, 32, {{0, 0, 0, 1}});
}

// KYTY_MESH_RESTART: the two quads of a strip, and nothing between them.
PSM_TEST(words_mesh_restart) {
	CONF_START();
	const auto img = StripWithRestart("words_mesh_restart"); // quads at x 24..32 and 64..72
	EXPECT_RECT(img, 0, 0, 23, 32, {{0, 0, 0, 1}});
	EXPECT_RECT(img, 25, 0, 31, 32, {{1, 1, 0, 1}});
	EXPECT_RECT(img, 33, 0, 63, 32, {{0, 0, 0, 1}});
	EXPECT_RECT(img, 65, 0, 71, 32, {{1, 1, 0, 1}});
	EXPECT_RECT(img, 73, 0, 80, 32, {{0, 0, 0, 1}});
}

// KYTY_BACK_ADDRESS_BASES: a program that runs once reads a table through a pointer it loads (a colour table's
// parameters): all of it, the first time.
PSM_TEST(words_pointer_from_a_table) {
	CONF_START();
	PSM_EQ(ReadThroughPointer(ExtraBase + (1ull << 30u), true), 64u);
}
// KYTY_DMA_PREFAULT_EXTENT_KB: the same through a pointer in its user data.
PSM_TEST(words_pointer_in_user_data) {
	CONF_START();
	PSM_EQ(ReadThroughPointer(ExtraBase + (2ull << 30u), false), 64u);
}

// KYTY_GDS_EOP_MODE=defer: a counter of the GPU's own store arrives, without a wait for the GPU.
PSM_TEST(words_gds_at_end_of_pipe) {
	CONF_START();
	for (int i = 0; i < 100; i++) PSM_EQ(GdsAtEndOfPipe(), 5u + 256u); // more than there are slots for
}

// KYTY_COMPUTE_IMAGE_COPY: a drawn image copied as plain words by a compute program.
PSM_TEST(words_copy_drawn_image) {
	CONF_START();
	PSM_CHECK(g_env);
	const auto img = CopyDrawn(Rgba8, "words_copy_drawn_image");
	EXPECT_RECT(img, 0, 0, 32, 32, {{0, 1, 0, 1}});
	EXPECT_RECT(img, 32, 0, 64, 32, {{1, 0.5f, 0, 1}}, 0.003f);
}
PSM_TEST(words_copy_drawn_image_64) {
	CONF_START();
	const auto img = CopyDrawn(Rgba16F, "words_copy_drawn_image_64");
	EXPECT_RECT(img, 0, 0, 32, 32, {{0, 1, 0, 1}});
	EXPECT_RECT(img, 32, 0, 64, 32, {{1, 0.5f, 0, 1}}, 0.003f);
}
// The second of two copies in a frame gets what was drawn between them.
PSM_TEST(words_copy_drawn_image_twice) {
	CONF_START();
	const auto a = NewTarget(64, 32), b = NewTarget(64, 32);
	for (int round = 0; round < 2; round++) {
		for (const float red : {0.0f, 1.0f}) {
			Cmd c = Begin(a);
			Fill(c, {{red, 1.0f - red, 0, 1}});
			c.Barrier();
			CopyWords(c, a.address, b.address, SurfaceWords);
			EXPECT_ALL(Render(c, b, "words_copy_twice"), {{red, 1.0f - red, 0, 1}});
		}
	}
}
// Memory that something wrote after the draw is newer than the image: it is left alone.
PSM_TEST(words_copy_keeps_newer_memory) {
	CONF_START();
	const auto           a = NewTarget(64, 32), b = NewTarget(64, 32);
	std::vector<uint32_t> blue(SurfaceWords, 0xffff0000u);
	const uint64_t       src = Upload(blue.data(), blue.size() * 4);
	Cmd                  c   = Begin(a);
	Fill(c, {{1, 0, 0, 1}});
	c.Barrier();
	CopyWords(c, src, a.address, SurfaceWords); // the GPU, through a buffer
	c.Barrier();
	CopyWords(c, a.address, b.address, SurfaceWords);
	EXPECT_ALL(Render(c, b, "words_copy_newer_gpu"), {{0, 0, 1, 1}});
	Cmd d = Begin(a);
	Fill(d, {{1, 0, 0, 1}});
	PSM_CHECK(SubmitAndWait(d.w));
	std::fill(blue.begin(), blue.end(), 0xff00ff00u);
	std::memcpy(Host(a.address), blue.data(), blue.size() * 4); // the CPU
	CpuWrote(a.address, blue.size() * 4);
	Cmd e;
	CopyWords(e, a.address, b.address, SurfaceWords);
	EXPECT_ALL(Render(e, b, "words_copy_newer_cpu"), {{0, 1, 0, 1}});
}

// KYTY_CP_READ_IMAGE_SYNC: indirect arguments a program writes into memory an image was drawn to before (a transient
// allocator): the command processor reads the arguments, not the image's bytes and not what was there before.
PSM_TEST(words_args_over_drawn_image) {
	CONF_START();
	const auto     t = NewTarget(64, 32);
	const uint64_t dst = Alloc(256 * 4);
	const uint32_t src[] = {4, 1, 1, 0};
	Cmd            c = Begin(t);
	Fill(c, {{1, 1, 1, 1}});
	c.Barrier();
	CopyWords(c, Upload(src, sizeof src), t.address, 4);
	c.Barrier();
	c.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(dst, 4, 256, F32_UINT)), {21u}}), 64, 1, 1, 1);
	c.DispatchIndirect(t.address);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(dst, 1024);
	uint32_t wrong = 0;
	for (uint32_t i = 0; i < 256; i++) wrong += HostAs<uint32_t>(dst)[i] != 21u + i;
	PSM_EQ(wrong, 0u);
}

// KYTY_TEXCACHE_FORMAT_SEPARATE: a float target on the memory a uint image used (and back), every frame.
PSM_TEST(words_format_separate) {
	CONF_START();
	const Format r11g11b10 {7, 7, 0, 43, 4};
	const auto   t = NewTarget(64, 32, r11g11b10);
	for (int round = 0; round < 3; round++) {
		Cmd c;
		c.Cs(CONF_CS(cs_image_fill), Words({W(TextureSharp(t.address, 64, 32, F32_UINT, t.tile)), {7u + round, 0u, 0u, 0u}}), 8, 8, 1, 2);
		c.Dispatch(8, 4, 1);
		const uint64_t words = UintOut(c, t.address, 64, 32, t.tile);
		c.Barrier();
		Draw(c, t);
		Fill(c, {{0.5f, 2, 8, 1}});
		const auto img = Render(c, t, "words_format_separate");
		EXPECT_RECT(img, 0, 0, 64, 32, {{0.5f, 2, 8, 1}}, 0.02f);
		CpuReads(words, 64 * 32 * 4);
		PSM_EQ(HostAs<uint32_t>(words)[0], 7u + round);
		PSM_EQ(HostAs<uint32_t>(words)[64 * 32 - 1], 7u + round);
	}
}

// KYTY_PS_UINT32_TARGETS: a 32_ABGR export into an integer target keeps its bits.
PSM_TEST(words_uint32_target) {
	CONF_START();
	const auto t = NewTarget(64, 32, {4, 4, 0, F32_UINT, 4}); // COLOR_32, UINT
	Cmd        c = Begin(t);
	Fill(c, {{1.5f, 0, 0, 0}});
	const uint64_t out = UintOut(c, t.address, 64, 32, t.tile);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(out, 64 * 32 * 4);
	PSM_EQ(HostAs<uint32_t>(out)[0], std::bit_cast<uint32_t>(1.5f));
	PSM_EQ(HostAs<uint32_t>(out)[64 * 32 - 1], std::bit_cast<uint32_t>(1.5f));
}

// KYTY_DEPTH_GROW_RECREATE, for colour: a target that grows at its address draws over all of its new area.
PSM_TEST(words_target_grows) {
	CONF_START();
	auto t = NewTarget(128, 64);
	for (const uint32_t w : {32u, 96u, 128u}) {
		t.w   = w;
		Cmd c = Begin(t);
		Fill(c, {{0, w / 256.0f, 1, 1}});
		EXPECT_ALL(Render(c, t, "words_target_grows"), {{0, w / 256.0f, 1, 1}});
	}
}

// KYTY_CMASK_FILL_CLEAR: a target's fast clear whose CMASK lies inside another image's memory (a transient pool).
PSM_TEST(words_cmask_over_another_image) {
	CONF_START();
	const auto     a = NewTarget(512, 512), b = NewTarget(512, 512);
	const uint64_t cmask = b.address + 65536;
	Cmd            c = Begin(b);
	Fill(c, {{0.1f, 0.2f, 0.3f, 1}});
	for (int frame = 0; frame < 2; frame++) { // the second clears what the first one drew
		c.Barrier();
		c.DmaFill(cmask, 0, 65536);
		c.Barrier();
		Draw(c, a);
		c.Color(0, a, 1u << 13u); // FAST_CLEAR
		c.Cx(Pm4::CB_COLOR0_CMASK, static_cast<uint32_t>(cmask >> 8u));
		c.Cx(Pm4::CB_COLOR0_CMASK_BASE_EXT, static_cast<uint32_t>(cmask >> 40u));
		c.Cx(Pm4::CB_COLOR0_CLEAR_WORD0, 0xff0000ffu); // red
		c.Cx(Pm4::CB_COLOR0_CLEAR_WORD1, 0u);
		c.Cx(Pm4::CB_BLEND0_CONTROL, 1u | (1u << 8u) | (1u << 30u)); // added
		c.Scissor(0, 0, 256, 512);
		Fill(c, {{0, 0, 0.25f, 0}});
	}
	const auto img = Render(c, a, "words_cmask_over_another_image");
	EXPECT_RECT(img, 0, 0, 256, 512, {{1, 0, 0.25f, 1}}, 0.006f);
	EXPECT_RECT(img, 256, 0, 512, 512, {{1, 0, 0, 1}}, 0.006f);
}

// KYTY_HTILE_SLICE_CLEAR: filling one layer's HTILE clears that layer of a depth array, not the others.
PSM_TEST(words_htile_of_one_layer) {
	CONF_START();
	constexpr uint32_t n = 512;
	const auto         t = NewTarget(n, n);
	const uint64_t     d = Alloc(uint64_t {n} * n * 8, 65536), htile = Alloc(65536, 65536); // 32 KiB a layer
	Cmd                c = Begin(t);
	const auto         depth = [&](uint32_t layer, uint32_t func, bool write) {
		c.Depth(d, n, n, func, write);
		c.Cx(Pm4::DB_Z_INFO, 3u | (0x18u << 4u) | (1u << 29u)); // TILE_SURFACE_ENABLE
		c.Cx(Pm4::DB_HTILE_DATA_BASE, static_cast<uint32_t>(htile >> 8u));
		c.Cx(Pm4::DB_HTILE_DATA_BASE_HI, static_cast<uint32_t>(htile >> 40u));
		c.Cx(Pm4::DB_DEPTH_VIEW, layer | (layer << 13u));
	};
	for (const uint32_t layer : {1u, 0u}) {
		depth(layer, 7, true);
		Fill(c, {{0, 0, 0, 1}}, 0.5f);
	}
	c.Barrier();
	c.DmaFill(htile + 32768, 0xfffffff0u, 32768); // layer 1 is DB_DEPTH_CLEAR (0) again
	c.Barrier();
	depth(0, 4, false); // greater: hidden behind the 0.5 drawn there
	c.Scissor(0, 0, n / 2, n);
	Fill(c, {{1, 0, 0, 1}}, 0.3f);
	depth(1, 4, false); // in front of the clear
	c.Scissor(n / 2, 0, n / 2, n);
	Fill(c, {{0, 1, 0, 1}}, 0.3f);
	const auto img = Render(c, t, "words_htile_of_one_layer");
	EXPECT_RECT(img, 0, 0, n / 2, n, {{0, 0, 0, 1}});
	EXPECT_RECT(img, n / 2, 0, n, n, {{0, 1, 0, 1}});
}

// KYTY_STENCIL_WRITE_PARTIAL: a buffer write into a part of the stencil plane's memory (here: behind the image, in the
// same block) leaves the stencil that was drawn.
PSM_TEST(words_stencil_written_in_part) {
	CONF_START();
	const auto     t = NewTarget(64, 64);
	const uint64_t d = Alloc(128 * 128 * 4, 65536), s = Alloc(256 * 256, 65536);
	Cmd            c = Begin(t);
	const auto     stencil = [&](uint32_t func, uint32_t pass_op, uint32_t ref) {
		c.Depth(d, 64, 64, 7, false, false, 1.0f);
		c.Cx(Pm4::DB_STENCIL_INFO, 1u | (0x18u << 4u));
		c.Cx(Pm4::DB_STENCIL_READ_BASE, static_cast<uint32_t>(s >> 8u));
		c.Cx(Pm4::DB_STENCIL_WRITE_BASE, static_cast<uint32_t>(s >> 8u));
		c.Cx(Pm4::DB_STENCIL_CLEAR, 0u);
		c.Cx(Pm4::DB_DEPTH_CONTROL, 1u | (func << 8u) | (func << 20u) | (1u << 7u));
		c.Cx(Pm4::DB_STENCIL_CONTROL, (pass_op << 4u) | (pass_op << 16u));
		c.Cx(Pm4::DB_STENCILREFMASK, ref | (0xffu << 8u) | (0xffu << 16u) | (1u << 24u));
		c.Cx(Pm4::DB_STENCILREFMASK_BF, ref | (0xffu << 8u) | (0xffu << 16u) | (1u << 24u));
	};
	for (int frame = 0; frame < 2; frame++) {
		c.Barrier();
		Draw(c, t);
		stencil(7, 3, 0); // everything 0
		Fill(c, {{0, 0, 0, 1}}, 0.5f);
		stencil(7, 3, 1); // the left half 1
		c.Scissor(0, 0, 32, 64);
		Fill(c, {{0, 0, 0, 1}}, 0.5f);
		c.Barrier();
		CopyWords(c, Upload(std::vector<uint32_t>(1024, 0).data(), 4096), s + 65536 - 4096, 1024);
		c.Barrier();
		Draw(c, t);
		stencil(2, 0, 1); // equal 1
		Fill(c, {{0, 1, 0, 1}}, 0.5f);
	}
	const auto img = Render(c, t, "words_stencil_written_in_part");
	EXPECT_RECT(img, 0, 0, 32, 64, {{0, 1, 0, 1}});
	EXPECT_RECT(img, 32, 0, 64, 64, {{0, 0, 0, 1}});
}

// KYTY_TEXCACHE_OVERLAP_RESOLVE: one address as a texture with a mip chain and as one without: each reads its own layout.
PSM_TEST(words_two_mip_counts) {
	CONF_START();
	const std::vector<uint32_t> px(65536 / 4, 0xff00ff00u);
	const uint64_t              at = Upload(px.data(), 65536, 65536);
	auto                        chain = TextureSharp(at, 64, 64, F8888_UNORM, 0x09);
	chain.w[3] |= 6u << 16u; // LAST_LEVEL
	chain.w[5] |= 6u << 4u;  // MAX_MIP
	const uint64_t out = Alloc(64 * 64 * 16, 256);
	Cmd            c, e;
	c.Cs(CONF_CS(cs_mip_to_buffer), Words({W(chain), W(BufferSharp(out, 16, 64 * 64, F32x4_FLOAT)), {64u, 0u}}), 8, 8, 1, 2);
	c.Dispatch(8, 8, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	EXPECT_ALL(Fetch(out, 64, 64, "words_two_mip_counts"), {{0, 1, 0, 1}});
	Cmd::Target t;
	t.address = at, t.w = 64, t.h = 64, t.format = F8888_UNORM, t.tile = 0x09;
	EXPECT_ALL(Render(e, t, "words_two_mip_counts_one"), {{0, 1, 0, 1}});
}

// A block-compressed texture whose blocks a program writes as plain words (GPU-built virtual-texture pages): what is
// sampled follows every write. In the Vulkan renderer these are views of one image; here a copy (NPS5_PSM_BLOCK_VIEWS).
PSM_TEST(words_blocks_16) {
	CONF_START();
	EXPECT_ALL(Blocks(2048, 173, 75, {0xffffu, 0, 0xf800f800u, 0}, "words_bc3_red"), {{1, 0, 0, 1}});
}
PSM_TEST(words_blocks_8) {
	CONF_START();
	EXPECT_ALL(Blocks(256, 169, F32x2_UINT, {0x001f001fu, 0, 0, 0}, "words_bc1_blue"), {{0, 0, 1, 1}});
}
PSM_TEST(words_blocks_follow) {
	CONF_START();
	const uint64_t a = Alloc(1u << 20u, 65536);
	for (const uint32_t colour : {0xf800u, 0x07e0u, 0x001fu}) {
		Cmd c;
		WriteBlocks(c, a, 256, F32x2_UINT, {colour | (colour << 16u), 0, 0, 0});
		const auto img = Render(c, BlockTexture(a, 256, 169), "words_blocks_follow");
		EXPECT_ALL(img, {{colour == 0xf800u ? 1.0f : 0, colour == 0x07e0u ? 1.0f : 0, colour == 0x001fu ? 1.0f : 0, 1}});
	}
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
