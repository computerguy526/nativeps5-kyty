// psm-src: tests/psm/conf/conf_host.mm
// NPS5_PSM_SHADER_OPT's bit 262144 (psm_compute.h DispatchLoopBudget): how many rounds of its loops a thread may run depends
// on how many threads the dispatch has, and it is the same whether the CPU knows the groups or only the GPU does. Own
// process: the words are read once; the limit is made tiny, so that a loop of 63 rounds is over it.
#include "conf/conf_case.h"

#include <cstdlib>
#include <vector>
using namespace Conf;

static const bool g_env = [] {
	setenv("NPS5_PSM_SHADER_OPT", "274735", 1); // 12591 (NPS5_PSM_FAST's) + 262144
	setenv("NPS5_PSM_DISPATCH_WORK", "1", 1);   // 2^20 words
	return true;
}();

namespace {

enum class By { Cpu, Memory, Gpu }; // who knows the groups: the packet, memory that the CPU wrote, memory that a kernel wrote

// cs_loop on `groups` groups of 64: thread i of a group needs i rounds. What the first group's threads have made.
std::vector<uint32_t> Rounds(uint32_t groups, By by) {
	const uint64_t dst = Alloc(groups * 256, 256, 0xcc);
	const uint32_t counts[4] {groups, 1, 1, 0};
	Cmd            c;
	uint64_t       args = 0;
	if (by == By::Memory) args = Upload(counts, sizeof counts);
	if (by == By::Gpu) {
		args = Alloc(16, 256);
		c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(Upload(counts, sizeof counts), 4, 4, F32_UINT)), W(BufferSharp(args, 4, 4, F32_UINT)), {0u}}), 64, 1, 1, 1);
		c.Dispatch(1, 1, 1);
		c.Barrier();
	}
	c.Cs(CONF_CS(cs_loop), W(BufferSharp(dst, 4, groups * 64, F32_UINT)), 64, 1, 1, 1);
	if (by == By::Cpu) {
		c.Dispatch(groups, 1, 1);
	} else {
		c.DispatchIndirect(args);
	}
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(dst, groups * 256);
	const auto* words = HostAs<uint32_t>(dst);
	return {words, words + 64};
}

} // namespace

PSM_TEST(loops_of_a_large_dispatch_are_cut) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	PSM_CHECK(g_env);
	const auto right = [](uint32_t i) { return i * (i + 1) / 2; };
	for (const By by: {By::Cpu, By::Memory, By::Gpu}) {
		const auto small = Rounds(1, by), large = Rounds(16, by), larger = Rounds(32, by);
		uint32_t   in_small = 0, in_large = 0, in_larger = 0; // right ones
		for (uint32_t i = 0; i < 64; i++) {
			in_small += small[i] == right(i);
			in_large += large[i] == right(i);
			in_larger += larger[i] == right(i);
			PSM_CHECK(large[i] <= right(i) && larger[i] <= right(i)); // (cut short, not anything)
		}
		PSM_EQ(in_small, 64u);
		PSM_CHECK(in_large >= 2 && in_large < 64);
		PSM_CHECK(in_larger >= 2 && in_larger < in_large);
		static std::vector<uint32_t> first; // by the CPU's number
		if (by == By::Cpu) first = large;
		PSM_CHECK(large == first);
	}
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
