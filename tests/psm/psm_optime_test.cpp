// psm_optime.h: the totals of Metal object work for the long-frame line.
#include "graphics/psm/psm_optime.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm::OpTime;

PSM_TEST(off_counts_nothing_on_counts) {
	On() = false;
	{ Scope s(Op::TextureNew); s.Bytes(100); }
	PSM_CHECK(Of(Op::TextureNew).count.load() == 0);
	On() = true;
	{ Scope s(Op::TextureNew); s.Bytes(3u << 20u); }
	{ Scope s(Op::TextureNew); s.Bytes(1u << 20u); }
	PSM_CHECK(Of(Op::TextureNew).count.load() == 2 && Of(Op::TextureNew).bytes.load() == (4u << 20u));
	PSM_CHECK(Of(Op::TextureNew).ns.load() > 0);
	On() = false;
}

PSM_TEST(grown_names_what_grew_since_the_last_look) {
	Snapshot last;
	(void)Grown(last);
	PSM_CHECK(Grown(last).empty());
	Note(Op::StagingNew, 2'500'000, 64u << 20u);
	Note(Op::CbCommit, 0);
	const std::string line = Grown(last);
	PSM_CHECK(line == "made: staging make 1x 64.0 MiB 2.5 ms, command buffer commit 1x 0.0 MiB 0.0 ms");
	PSM_CHECK(Grown(last).empty());
}
PSM_TEST_MAIN()
