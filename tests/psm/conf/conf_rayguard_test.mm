// psm-src: tests/psm/conf/conf_host.mm
// The ray guard (NPS5_PSM_RT_GUARD; on where a title's profile has KYTY_RT_BUDGET_GUARD=1): once rays have run out of their
// budget, ray kernels are left out for half a second, and for longer when it happens again. Own process: it remembers.
#include "conf/conf_rays.h"

#include <chrono>
#include <thread>
using namespace Conf;

static const bool g_env = [] {
	setenv("KYTY_RT_BUDGET_GUARD", "1", 1);
	unsetenv("NPS5_PSM_RT_GUARD");
	return true;
}();

PSM_TEST(ray_guard_leaves_out) {
	CONF_START();
	PSM_CHECK(g_env);
	const uint64_t good = NewHierarchy(), bad = NewHierarchy();
	SetBox(good, 0, BoxNode(1));
	SetBox(good, 1, 0xffffffffu);
	SetBox(bad, 0, BoxNode(0));
	PSM_EQ(Trace(good, BoxNode(0)).most, 2u);
	PSM_CHECK(Trace(bad, BoxNode(0)).least > 900); // the first it cannot help
	PSM_EQ(Trace(bad, BoxNode(0)).most, 7u);       // left out, also a good one: nobody knows
	PSM_EQ(Trace(good, BoxNode(0)).most, 7u);
	std::this_thread::sleep_for(std::chrono::milliseconds(600));
	PSM_EQ(Trace(good, BoxNode(0)).least, 2u); // and on again
	PSM_EQ(Trace(good, BoxNode(0)).most, 2u);
	PSM_CHECK(Trace(bad, BoxNode(0)).least > 900);
	PSM_EQ(Trace(good, BoxNode(0)).most, 7u);
	std::this_thread::sleep_for(std::chrono::milliseconds(600));
	PSM_EQ(Trace(good, BoxNode(0)).most, 7u); // a second this time
	std::this_thread::sleep_for(std::chrono::milliseconds(600));
	PSM_EQ(Trace(good, BoxNode(0)).most, 2u);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
