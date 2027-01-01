// psm_walkprof: NPS5_PSM_WALKPROF's tallies and report line (psm_walkprof.h) on synthetic counts.
#include "graphics/psm/psm_walkprof.h"
#include "psm_test.h"

#include <string>

using namespace Libs::Graphics::Psm;
using WalkProf::Part;
using WalkProf::Stage;
using WalkProf::Tally;

namespace {
Tally Sample() {
	Tally t;
	t.lookups                           = 100;
	t.walks                             = 80;
	t.ns[static_cast<int>(Part::Key)]   = 10'000;
	t.ns[static_cast<int>(Part::Lock)]  = 5'000;
	t.ns[static_cast<int>(Part::Walk)]  = 80'000; // 1000 ns a walk
	t.ns[static_cast<int>(Part::Perm)]  = 2'000;
	t.ns[static_cast<int>(Part::Total)] = 100'000;
	t.reads                             = 800;
	t.words                             = 3200;
	t.sampled_walks                     = 10;
	t.sampled_walk_ns                   = 10'000;
	t.sampled_read_ns                   = 4'000; // 40 %
	t.sampled_reads                     = 100;
	t.perm_scanned                      = 160;
	return t;
}
} // namespace

PSM_TEST(parse) {
	PSM_CHECK(!WalkProf::ParseOn(nullptr));
	PSM_CHECK(!WalkProf::ParseOn("0"));
	PSM_CHECK(!WalkProf::ParseOn("2"));
	PSM_CHECK(!WalkProf::ParseOn(""));
	PSM_CHECK(WalkProf::ParseOn("1"));
}

PSM_TEST(means_and_read_share) {
	const Tally t = Sample();
	PSM_NEAR(t.Mean(Part::Key), 100.0, 1e-9);   // per lookup
	PSM_NEAR(t.Mean(Part::Walk), 1000.0, 1e-9); // per walk, not per lookup
	PSM_NEAR(t.Mean(Part::Total), 1000.0, 1e-9);
	PSM_NEAR(t.ReadShare(), 0.4, 1e-9);
	PSM_NEAR(t.ReadsMean(), 400.0, 1e-9);
	PSM_NEAR(t.NsPerRead(), 40.0, 1e-9);
}

PSM_TEST(empty_and_clamped) {
	Tally t;
	PSM_NEAR(t.Mean(Part::Walk), 0.0, 1e-12);
	PSM_NEAR(t.ReadShare(), 0.0, 1e-12);
	PSM_NEAR(t.NsPerRead(), 0.0, 1e-12);
	PSM_CHECK(WalkProf::Format(Stage::Ps, t).empty());
	t.sampled_walk_ns = 100;
	t.sampled_read_ns = 150; // clock noise: never above the walk
	PSM_NEAR(t.ReadShare(), 1.0, 1e-12);
}

PSM_TEST(add_and_clear) {
	Tally a = Sample(), b = Sample();
	a.Add(b);
	PSM_CHECK(a.lookups == 200 && a.walks == 160 && a.reads == 1600 && a.sampled_reads == 200);
	PSM_CHECK(a.ns[static_cast<int>(Part::Walk)] == 160'000);
	PSM_NEAR(a.ReadShare(), 0.4, 1e-9); // the share does not change by adding equal halves
	PSM_NEAR(a.Mean(Part::Walk), 1000.0, 1e-9);
	a.Clear();
	PSM_CHECK(a.lookups == 0 && a.ns[static_cast<int>(Part::Total)] == 0 && a.sampled_read_ns == 0);
}

PSM_TEST(format_line) {
	const std::string line = WalkProf::Format(Stage::Ps, Sample());
	PSM_CHECK(line.find("walk profile ps: 100 lookups, 80 walks") == 0);
	PSM_CHECK(line.find("total 1000") != std::string::npos);
	PSM_CHECK(line.find("walk 1000 ns a walk, reads ~400 (40 %, 10.0 reads 40.0 words a walk, 40 ns a read) other ~600") !=
	          std::string::npos);
	PSM_CHECK(line.find("perms scanned 2.00") != std::string::npos);
	PSM_CHECK(WalkProf::Format(Stage::Vs, Sample()).find("walk profile vs:") == 0);
	PSM_CHECK(std::string(WalkProf::StageName(Stage::Cs)) == "cs");
	PSM_CHECK(std::string(WalkProf::StageName(Stage::Other)) == "other");
}

PSM_TEST_MAIN()
