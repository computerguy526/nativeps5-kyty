// psmetal conformance: the command processor's parser runs ahead of its executor (KYTY_CP_SEQ=1, as every title has it) and
// reads register tables and command buffers that a shader wrote (NPS5_PSM_TOUCHED=1).
// psm-src: tests/psm/conf/conf_host.mm
#include "conf/conf_case.h"

#include <cstdlib>
#include <cstring>
using namespace Conf;

// The library reads them once.
static const bool g_env = [] {
	setenv("KYTY_CP_SEQ", "1", 1);
	setenv("NPS5_PSM_TOUCHED", "1", 1);
	return true;
}();

static void Copy(Cmd& c, uint64_t src, uint64_t dst, uint32_t words) {
	c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(src, 4, words, F32_UINT)), W(BufferSharp(dst, 4, words, F32_UINT)), {0u}}), 64, 1, 1, 1);
	c.Dispatch((words + 63) / 64, 1, 1);
	c.Barrier();
}
static int Wrong(uint64_t address, uint32_t first) {
	CpuReads(address, 256);
	int bad = 0;
	for (uint32_t i = 0; i < 64; i++) bad += HostAs<uint32_t>(address)[i] != first + i;
	return bad;
}

// SET_SH_REG_INDIRECT: the user data of a dispatch, in memory a compute shader writes anew in every submit. (The first
// time nothing has told the parser yet that shaders write there.)
PSM_TEST(cpseq_registers_a_shader_wrote) {
	CONF_START();
	PSM_CHECK(g_env);
	const uint64_t dst = Alloc(1024, 256), other = Alloc(1024, 256), table = Alloc(4096, 4096);
	for (uint32_t round = 0; round < 5; round++) {
		const uint32_t        value = 4000 + round * 100;
		const auto            v     = W(BufferSharp(dst, 4, 64, F32_UINT));
		std::vector<uint32_t> pairs;
		for (uint32_t i = 0; i < 4; i++) pairs.insert(pairs.end(), {Pm4::COMPUTE_USER_DATA_0 + i, v[i]});
		pairs.insert(pairs.end(), {Pm4::COMPUTE_USER_DATA_0 + 4, value});
		Cmd c;
		Copy(c, Upload(pairs.data(), pairs.size() * 4, 256), table, static_cast<uint32_t>(pairs.size()));
		c.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(other, 4, 64, F32_UINT)), {9u}}), 64, 1, 1, 1);
		c.Packet(Pm4::IT_SET_SH_REG_INDIRECT, {static_cast<uint32_t>(table), static_cast<uint32_t>(table >> 32u), 0u, static_cast<uint32_t>(pairs.size() / 2)}, 2u);
		c.Dispatch(1, 1, 1);
		PSM_CHECK(SubmitAndWait(c.w));
		if (round != 0) PSM_EQ(Wrong(dst, value), 0);
	}
}

// INDIRECT_BUFFER: the called commands themselves.
PSM_TEST(cpseq_commands_a_shader_wrote) {
	CONF_START();
	const uint64_t dst = Alloc(1024, 256), called = Alloc(4096, 4096);
	for (uint32_t round = 0; round < 5; round++) {
		const uint32_t value = 700 + round * 100;
		Cmd            inner;
		inner.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(dst, 4, 64, F32_UINT)), {value}}), 64, 1, 1, 1);
		inner.Dispatch(1, 1, 1);
		const auto words = static_cast<uint32_t>(inner.w.size());
		if (round == 0) { // the parser may read it early: something harmless
			const std::vector<uint32_t> nops(words, 0x80000000u); // type-2 packets
			std::memcpy(HostAs<uint32_t>(called), nops.data(), words * 4);
			CpuWrote(called, words * 4);
		}
		Cmd c;
		Copy(c, Upload(inner.w.data(), words * 4, 256), called, words);
		c.Packet(Pm4::IT_INDIRECT_BUFFER, {static_cast<uint32_t>(called), static_cast<uint32_t>(called >> 32u), words});
		PSM_CHECK(SubmitAndWait(c.w));
		if (round != 0) PSM_EQ(Wrong(dst, value), 0);
	}
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
