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
	return true;
}();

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
