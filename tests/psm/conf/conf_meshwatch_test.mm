// psm-src: tests/psm/conf/conf_host.mm
// NPS5_PSM_MESH_SAFE=2 (psm_records.h): the counts of draws that only the GPU reads are watched. Every draw is as without it,
// also one whose record is over the bounds that NPS5_PSM_MESH_SAFE=1 would put on it, and those are counted. Own process: the
// words are read once. NPS5_PSM_MESH_SAFE=0 in the environment: without it (the same pictures). CONF_BOUNDED=1: with the
// bounds (other pictures: the case fails).
#include "conf/conf_records.h"

#include <cstdlib>
#include <cstring>
using namespace Conf;

static const bool g_env = [] {
	const char* safe    = std::getenv("NPS5_PSM_MESH_SAFE");
	const bool  bounded = std::getenv("CONF_BOUNDED") != nullptr;
	setenv("NPS5_PSM_PLAY", "0", 1);
	setenv("NPS5_PSM_GUARD_ON", "1", 1);
	setenv("NPS5_PSM_NATIVE_MESH_INDIRECT", bounded ? "3" : "0", 1);
	setenv("NPS5_PSM_MESH_SAFE", bounded ? "1" : safe != nullptr && std::strcmp(safe, "0") == 0 ? "0" : "2", 1);
	return true;
}();

PSM_TEST(watched_records_draw_as_they_are) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	PSM_CHECK(g_env);
	const auto over = reinterpret_cast<uint64_t (*)()>(Symbol("_ZN4Libs8Graphics3Psm7Records9CountOverEv"));
	PSM_CHECK(over != nullptr);
	if (over == nullptr) return;
	const bool    watches = std::strcmp(std::getenv("NPS5_PSM_MESH_SAFE"), "0") != 0;
	const Records r(20, 4, true);
	bool          slow = false;
	// Right, more indices than the index buffer has (6), more than 65,536 instances, none.
	const std::vector<Counts> records {{3, 1, 0, 0, 0}, {9, 1, 0, 0, 0}, {3, 70000, 0, 0, 0}, {3, 0, 0, 0, 0}};
	for (int frame = 0; frame < 14; frame++) {
		PSM_EQ(Frame(r, records, slow, frame == 0 ? "watched_records_draw_as_they_are" : nullptr), 7u);
		PSM_CHECK(Flip());
	}
	PSM_CHECK(watches ? over() >= 4 : over() == 0);
	const auto before = over();
	for (int frame = 0; frame < 14; frame++) {
		PSM_EQ(Frame(r, {{3, 1, 0, 0, 0}, {6, 1, 0, 0, 0}, {3, 2, 0, 0, 0}, {3, 0, 0, 0, 0}}, slow), 7u);
		PSM_CHECK(Flip());
	}
	const auto after = over();
	PSM_CHECK(after - before <= 2 * 10); // (those that were still in flight)
	PSM_CHECK(!slow);
}

// Records that are somewhere else in every frame: their kernel is known by them, and what is over its bounds is counted.
PSM_TEST(watched_records_elsewhere) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const auto over  = reinterpret_cast<uint64_t (*)()>(Symbol("_ZN4Libs8Graphics3Psm7Records9CountOverEv"));
	const auto taken = reinterpret_cast<uint64_t (*)()>(Symbol("_ZN4Libs8Graphics3Psm7Records10CountTakenEv"));
	const auto free  = reinterpret_cast<uint64_t (*)()>(Symbol("_ZN4Libs8Graphics3Psm7Records9CountFreeEv"));
	PSM_CHECK(over != nullptr && taken != nullptr && free != nullptr);
	if (over == nullptr || taken == nullptr || free == nullptr) return;
	const bool                watches = std::strcmp(std::getenv("NPS5_PSM_MESH_SAFE"), "0") != 0;
	const uint64_t            pool    = Alloc(1024 * 256, 65536);
	const std::vector<Counts> right {{3, 1, 0, 0, 0}, {6, 1, 0, 0, 0}, {3, 2, 0, 0, 0}, {3, 1, 3, 0, 0}};
	bool                      slow = false;
	uint64_t                  before = 0, free_before = 0, taken_before = 0;
	for (uint32_t frame = 0; frame < 1000; frame++) {
		const bool bad = frame == 980;
		if (frame == 640) before = over(), free_before = free(), taken_before = taken();
		PSM_EQ(Frame(Records(20, 4, true, pool + frame * 256u), bad ? std::vector<Counts> {{9, 1, 0, 0, 0}, {3, 70000, 0, 0, 0}, {3, 1, 0, 0, 0}, {3, 0, 0, 0, 0}} : right, slow),
		       bad ? 7u : 0xfu);
		PSM_CHECK(Flip());
	}
	PSM_EQ(over() - before, watches ? uint64_t {2} : uint64_t {0});
	PSM_CHECK(!watches || (free() - free_before > 300 && taken() - taken_before > 4 * 340));
	PSM_CHECK(!slow);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
