// psm-src: tests/psm/conf/conf_host.mm
// Wave operations in all lanes of their block (NPS5_PSM_WAVE_ALL). Own process: the word is read once.
#include "conf/conf_case.h"

#include <cstdlib>
using namespace Conf;

static const bool g_env = [] {
	setenv("NPS5_PSM_WAVE_ALL", "1", 0);
	return true;
}();

// A prefix sum of a wave: every step reads lanes that fail the condition of the reading lane (the first of a row), so the
// wave operations have to run in all lanes, not only where the condition holds.
PSM_TEST(wave_prefix_sum) {
	CONF_START();
	PSM_CHECK(g_env);
	if (const char* word = std::getenv("NPS5_PSM_WAVE_ALL"); IsPsm() && (word == nullptr || std::atoi(word) == 0)) {
		PsmTest::Skipped() = true;
		return;
	}
	const uint64_t b = Alloc(256, 256);
	Cmd            c;
	c.Cs(CONF_CS(cs_wave_scan), Words({W(BufferSharp(b, 4, 64, F32_UINT))}), 64, 1, 1, 0);
	c.Dispatch(1, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(b, 256);
	int bad = 0;
	for (uint32_t i = 0; i < 64; i++) bad += HostAs<uint32_t>(b)[i] != (i + 1) * (i + 1) ? 1 : 0;
	PSM_EQ(bad, 0);
	PSM_EQ(HostAs<uint32_t>(b)[15], 256u);
	PSM_EQ(HostAs<uint32_t>(b)[63], 4096u);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
