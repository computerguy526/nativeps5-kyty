// psm_dump_header: the first line of an NPS5_PSM_MSL_DUMP file. Synthetic values.
#include "graphics/psm/psm_dump_header.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm::DumpHeader;

PSM_TEST(line) {
	PSM_CHECK(Line(0x5a5092338cd94743ull, 0x1ull) == "// guest program 5a5092338cd94743 guest 0000000000000001\n");
	PSM_CHECK(Line(0, 0xffffffffffffffffull) == "// guest program 0000000000000000 guest ffffffffffffffff\n");
}

PSM_TEST(dump_text) {
	const std::string msl = "kernel void main0() {}\n";
	PSM_CHECK(Dump(msl, 0xabcull, 0) == msl); // guest unknown: untouched
	const auto text = Dump(msl, 0xabcull, 7);
	PSM_CHECK(text.size() > msl.size());
	PSM_CHECK(text.compare(0, 18, "// guest program 0") == 0);
	PSM_CHECK(text.compare(text.size() - msl.size(), msl.size(), msl) == 0); // the text follows whole
	PSM_CHECK(text.find("0000000000000abc") != std::string::npos);
}

PSM_TEST_MAIN()
