// psmetal conformance: NPS5_PSM_SEEN=3 (tests only) lists no triangle at all: where conf_seen_test's draws are cut short,
// they are gone. It proves that they are.
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_seen.h"

#include <cstdlib>
using namespace Conf;

static const bool g_env = [] {
	setenv("NPS5_PSM_SEEN", "3", 1);
	return true;
}();

PSM_TEST(seen_none) {
	CONF_START();
	PSM_CHECK(g_env);
	const auto p     = NewPlants();
	const auto first = DrawPlants(p, nullptr);
	uint32_t   bare  = Bare(first);
	PSM_CHECK(bare < 128u * 96u * 4u / 5u);
	for (int k = 0; k < 40 && bare != 128u * 96u; k++) {
		usleep(60000);
		bare = Bare(DrawPlants(p, nullptr));
	}
	PSM_EQ(bare, 128u * 96u);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
