// psm_snapinputs: parsing and selection of NPS5_PSM_SNAP_INPUTS. Synthetic hashes.
#include "graphics/psm/psm_snapinputs.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm;

PSM_TEST(off) {
	const auto s = SnapInputs::Parse(nullptr, nullptr);
	PSM_CHECK(!s.On());
	PSM_CHECK(!s.Wants(0xc8202066634a4c62ull, 16));
	PSM_CHECK(!SnapInputs::Parse("", "100").On());
}

PSM_TEST(list) {
	const auto s = SnapInputs::Parse("c8202066634a4c62, 35bc2895dbbfa229", nullptr);
	PSM_CHECK(s.On());
	PSM_CHECK(s.hashes.size() == 2);
	PSM_CHECK(s.Wants(0xc8202066634a4c62ull, 16));
	PSM_CHECK(s.Wants(0x35bc2895dbbfa229ull, 65536));
	PSM_CHECK(!s.Wants(0x35bc2895dbbfa229ull, 65537)); // over the default limit
	PSM_CHECK(!s.Wants(0x1234ull, 16));
	PSM_CHECK(!s.Wants(0xc8202066634a4c62ull, 0));
}

PSM_TEST(all_and_bytes) {
	const auto s = SnapInputs::Parse("all", "4096");
	PSM_CHECK(s.all);
	PSM_CHECK(s.max_bytes == 4096);
	PSM_CHECK(s.Wants(0x1ull, 4096));
	PSM_CHECK(!s.Wants(0x1ull, 4097));
	PSM_CHECK(SnapInputs::Parse("all", "-5").max_bytes == 65536);
	PSM_CHECK(SnapInputs::Parse("zz", nullptr).hashes.empty());
}

PSM_TEST_MAIN()
