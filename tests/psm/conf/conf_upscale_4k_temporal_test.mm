// psmetal conformance: NPS5_PSM_METALFX_4K=1 (conf_upscale_4k.h). Own process: the words are read once.
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_upscale_4k.h"

#include <cstdlib>
using namespace Conf;

static const bool g_env = [] {
	setenv("KYTY_METALFX", "temporal", 1);
	setenv("KYTY_METALFX_PASS", "78763e11c67e87f0:1019", 1);
	setenv("NPS5_PSM_METALFX_4K", "1", 1);
	return true;
}();

PSM_TEST(upscale_4k_temporal) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	PSM_CHECK(g_env);
	CheckFull("upscale_4k_temporal", 1);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
