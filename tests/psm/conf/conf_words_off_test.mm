// psmetal conformance: the streams of conf_words_test.mm whose words are OFF here: the behaviour without them.
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_words.h"

#include <cstdlib>
using namespace Conf;

static const bool g_env = [] {
	unsetenv("KYTY_COMPUTE_IMAGE_COPY");
	unsetenv("NPS5_PSM_PUBLISH");
	unsetenv("NPS5_PSM_BLOCK_VIEWS");
	unsetenv("KYTY_BACK_ADDRESS_BASES");
	unsetenv("KYTY_BACK_ADDRESS_BASES_GFX");
	unsetenv("KYTY_DMA_PREFAULT_EXTENT_KB");
	unsetenv("KYTY_DMA_PREFAULT_BASES_KB");
	unsetenv("KYTY_BDA_FAULT_NEIGHBOURS_KB");
	unsetenv("KYTY_GDS_EOP_MODE");
	unsetenv("NPS5_PSM_BDA_EAGER");
	unsetenv("KYTY_MESH_RESTART");
	return true;
}();

// Without KYTY_MESH_RESTART: the marker is taken for an index, so there is something between the quads.
PSM_TEST(words_off_mesh_restart) {
	CONF_START();
	const auto img = StripWithRestart("words_off_mesh_restart");
	uint32_t   wrong = 0;
	for (uint32_t x = 0; x < 80; x++) {
		const bool quad = (x >= 24 && x < 32) || (x >= 64 && x < 72);
		for (uint32_t y = 1; y < 31; y++) wrong += (img.At(x, y)[0] > 0.5f) != quad;
	}
	PSM_CHECK(wrong != 0);
}

// Without KYTY_BACK_ADDRESS_BASES / KYTY_DMA_PREFAULT_EXTENT_KB: the first read through a pointer to memory nothing used
// yet gives zeros.
PSM_TEST(words_off_pointer_from_a_table) {
	CONF_START();
	PSM_EQ(ReadThroughPointer(ExtraBase + (1ull << 30u), true), 0u);
}
PSM_TEST(words_off_pointer_in_user_data) {
	CONF_START();
	PSM_EQ(ReadThroughPointer(ExtraBase + (2ull << 30u), false), 0u);
}

// Without KYTY_GDS_EOP_MODE: the same value (the command processor waits for the GPU).
PSM_TEST(words_off_gds_at_end_of_pipe) {
	CONF_START();
	for (int i = 0; i < 4; i++) PSM_EQ(GdsAtEndOfPipe(), 5u + 256u);
}

// Without KYTY_COMPUTE_IMAGE_COPY: the copy reads guest memory, where a drawn image never arrives.
PSM_TEST(words_off_copy_drawn_image) {
	CONF_START();
	PSM_CHECK(g_env);
	EXPECT_ALL(CopyDrawn(Rgba8, "words_off_copy_drawn_image"), {{0, 0, 0, 0}});
}

// Without NPS5_PSM_BLOCK_VIEWS=1: the block-compressed texture is made from guest memory.
PSM_TEST(words_off_blocks) {
	CONF_START();
	EXPECT_ALL(Blocks(256, 173, 75, {0xffffu, 0, 0xf800f800u, 0}, "words_off_bc3"), {{0, 0, 0, 0}});
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
