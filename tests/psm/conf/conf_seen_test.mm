// psmetal conformance: NPS5_PSM_SEEN=1 (off by default): a draw behind an equal depth test has only the triangles that the
// pre-pass left in sight. The pictures are the ones without it.
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_seen.h"

#include <cstdlib>
using namespace Conf;

// The library reads it once.
static const bool g_env = [] {
	setenv("NPS5_PSM_SEEN", "1", 0); // (3: these cases then fail, or they prove nothing)
	return true;
}();

PSM_TEST(seen_same_picture) {
	CONF_START();
	PSM_CHECK(g_env);
	const auto p     = NewPlants();
	const auto first = DrawPlants(p, "seen_first"); // nothing is known yet: as without the word
	const auto bare  = Bare(first);
	PSM_CHECK(bare > 128u * 96u / 5u && bare < 128u * 96u * 4u / 5u);
	for (int k = 0; k < 12; k++) {
		usleep(60000); // (its pipelines are built on the side)
		PSM_EQ(Differ(DrawPlants(p, nullptr), first, "seen: picture", k), 0u);
	}
}

// The plants move, the depth's pixel program has no outputs.
PSM_TEST(seen_moving) {
	CONF_START();
	auto p = NewPlants();
	for (int k = 0; k < 16; k++) {
		Place(p, k);
		const auto img = DrawPlants(p, nullptr, false, true);
		PSM_EQ(Differ(img, DrawPlants(p, nullptr, true, true), "seen: picture", k), 0u);
		usleep(40000);
	}
}

// Another buffer of the vertex program has an instance's size by chance, and the colours' draws have their instances in
// another order than the depth's: not to be taken for the matrices. (One that looks like them leaves the draw alone.)
PSM_TEST(seen_buffers_of_the_same_size) {
	CONF_START();
	auto p = NewPlants();
	for (int k = 0; k < 20; k++) {
		Place(p, k);
		const int  trap = k % 4 == 3 ? 2 : 1;
		const auto img  = DrawPlants(p, nullptr, false, false, trap);
		PSM_EQ(Differ(img, DrawPlants(p, nullptr, true, false, trap), "seen: picture", k), 0u);
		usleep(40000);
	}
}

// Two views in one depth buffer, one after the other: the plants of one are not those of the other. The last one draws the
// colours right away.
PSM_TEST(seen_two_views) {
	CONF_START();
	const auto  p = NewPlants();
	Cmd::Target t[4];
	for (auto& x : t) x = NewTarget(128, 96);
	for (int k = 0; k < 12; k++) {
		Image img[2][3];
		for (const bool wide : {false, true}) {
			Cmd c = Begin(t[0]);
			PlantsView {p, wide, false, 0}.Draw(c, t[0]);
			PlantsView {p, wide, false, 0.4f}.Draw(c, t[1]);
			PlantsView {p, wide, false, -0.3f}.Draw(c, t[2], true);
			uint64_t out[3];
			for (int v = 0; v < 3; v++) out[v] = CopyOut(c, t[v]);
			PSM_CHECK(SubmitAndWait(c.w));
			for (int v = 0; v < 3; v++) img[wide ? 1 : 0][v] = Fetch(out[v], 128, 96);
		}
		for (int v = 0; v < 3; v++) PSM_EQ(Differ(img[0][v], img[1][v], "seen: view", v), 0u);
		PSM_CHECK(Differ(img[0][0], img[0][1], "(two views)", k) != 0);
		usleep(60000);
	}
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
