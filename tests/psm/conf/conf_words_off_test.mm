// psmetal conformance: the streams of conf_words_test.mm whose words are OFF here: the behaviour without them.
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_words.h"

#include <cstdlib>
using namespace Conf;

static const bool g_env = [] {
	unsetenv("KYTY_COMPUTE_IMAGE_COPY");
	unsetenv("NPS5_PSM_PUBLISH");
	unsetenv("NPS5_PSM_BLOCK_VIEWS");
	return true;
}();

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
