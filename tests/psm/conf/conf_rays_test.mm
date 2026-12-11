// psm-src: tests/psm/conf/conf_host.mm
// Ray kernels over a hierarchy that is not valid: not there yet, half written, another program's bytes (a level that still
// streams). The game's loop ends at a leaf, so it would not end: it has to within a number of node tests (1,024 a ray;
// valid walks are of less than 256) that is no more than a fraction of a second. NPS5_PSM_RAY_NODES=0: Kyty's 8,192.
#include "conf/conf_rays.h"
using namespace Conf;

static const bool g_env = [] {
	setenv("KYTY_RT_BUDGET_GUARD", "1", 0); // a title's profile says so
	setenv("NPS5_PSM_RT_GUARD", "0", 0);    // (conf_rayguard_test.mm)
	return true;
}();

namespace {
// Every ray ended within the budget.
void Ended(const char* file, int line, const Walked& w) {
	PsmTest::Checks()++;
	if (w.least < 1 || w.most > 1100) {
		PsmTest::Fail(file, line, ("rays tested " + std::to_string(w.least) + " to " + std::to_string(w.most) + " nodes").c_str());
	}
}
} // namespace
#define ENDED(w) Ended(__FILE__, __LINE__, w)

PSM_TEST(rays_through_a_hierarchy) {
	CONF_START();
	PSM_CHECK(g_env);
	const uint64_t h = NewHierarchy();
	for (uint32_t k = 0; k < 200; k++) SetBox(h, k, k == 199 ? 0xffffffffu : BoxNode(k + 1));
	const auto w = Trace(h, BoxNode(0));
	PSM_EQ(w.least, 200u);
	PSM_EQ(w.most, 200u);
	PSM_EQ(Trace(h, BoxNode(197)).most, 3u);
}

// A node that is its own child.
PSM_TEST(rays_around_a_loop) {
	CONF_START();
	const uint64_t h = NewHierarchy();
	for (uint32_t k = 0; k < 8; k++) SetBox(h, k, BoxNode((k + 1) % 8));
	const auto w = Trace(h, BoxNode(0));
	ENDED(w);
	PSM_CHECK(w.least > 900); // it is the budget that ends them
}

PSM_TEST(rays_through_zeros) {
	CONF_START();
	ENDED(Trace(NewHierarchy(), BoxNode(0)));
}

PSM_TEST(rays_through_garbage) {
	CONF_START();
	const uint64_t h = NewHierarchy();
	uint32_t       state = 0x2545f491u;
	for (uint32_t round = 0; round < 4; round++) {
		for (uint32_t i = 0; i < 16384; i++) {
			state ^= state << 13u, state ^= state >> 17u, state ^= state << 5u;
			HostAs<uint32_t>(h)[i] = state;
		}
		CpuWrote(h, 65536);
		ENDED(Trace(h, BoxNode(round * 7)));
		ENDED(Trace(h, (round * 8u) << 3u | (round % 4u))); // a triangle
		ENDED(Trace(h, (round * 8u) << 3u | (4u + round % 3u)));
	}
}

// The first nodes are written, the others not yet; or they are the last frame's.
PSM_TEST(rays_through_half_a_hierarchy) {
	CONF_START();
	const uint64_t h = NewHierarchy();
	for (uint32_t k = 0; k < 100; k++) SetBox(h, k, BoxNode(k + 1));
	ENDED(Trace(h, BoxNode(0)));
	for (uint32_t k = 100; k < 200; k++) SetBox(h, k, k == 199 ? BoxNode(3) : BoxNode(k + 1));
	ENDED(Trace(h, BoxNode(0)));
}

// A root past the hierarchy's end, and none.
PSM_TEST(rays_without_a_hierarchy) {
	CONF_START();
	const uint64_t h = NewHierarchy();
	for (const uint32_t root: {BoxNode(100000), 0u, 7u, 0xfffffff8u, 0xffffffffu}) ENDED(Trace(h, root));
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
