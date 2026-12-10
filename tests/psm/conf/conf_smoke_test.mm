// psm-src: tests/psm/conf/conf_host.mm
// The library starts headless without a game and a compute dispatch writes guest memory.
#include "psm_test.h"
#include "conf/conf_pm4.h"
#include "conf/conf_shaders.h"
using namespace Conf;

PSM_TEST(conf_label_only) {
	if (!Start()) { PsmTest::Skipped() = true; return; }
	PSM_CHECK(SubmitAndWait({}));
}

PSM_TEST(conf_compute_writes_buffer) {
	if (!Start()) { PsmTest::Skipped() = true; return; }
	const uint64_t dst = Alloc(256 * 4);
	Cmd c;
	c.Cs(Shader(0, Sh::cs_fill, std::size(Sh::cs_fill)), Words({W(BufferSharp(dst, 4, 256, F32_UINT)), {1000u}}), 64, 1, 1, 1);
	c.Dispatch(4, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(dst, 256 * 4);
	const auto* p = HostAs<uint32_t>(dst);
	int bad = 0;
	for (uint32_t i = 0; i < 256; i++) bad += p[i] != 1000u + i;
	PSM_EQ(bad, 0);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
