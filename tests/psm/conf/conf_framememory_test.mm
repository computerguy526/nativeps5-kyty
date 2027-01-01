// psm-src: tests/psm/conf/conf_host.mm
// What a game may do to a frame's memory once sceAgcSuspendPoint has come back, while the GPU has not reached the frame: the
// counts and lists in it become anything at all. With NPS5_PSM_NATIVE_MESH_INDIRECT=3 nothing in a frame waits for the GPU,
// so all of the frame is exposed: work that runs over such counts took seconds (a GPU stall at a level's start). Own
// process: the words are read once.
#include "conf/conf_rays.h"

#include <cstdlib>
#include <vector>
using namespace Conf;

static const bool g_env = [] {
	setenv("NPS5_PSM_PLAY", "0", 1); // (it forbids the mode below)
	setenv("NPS5_PSM_NATIVE_MESH_INDIRECT", "3", 1);
	setenv("NPS5_PSM_MESH_SAFE", "1", 1); // (it is 0 without)
	setenv("NPS5_PSM_LABELS", "auto", 0);
	setenv("NPS5_PSM_MAX_THREADS", "1048576", 1);
	return true;
}();

namespace {

// A game's end of frame: two a frame.
void Suspend() {
	using Fn             = int (*)();
	static const auto fn = reinterpret_cast<Fn>(Entry("AgcSuspendPoint"));
	PSM_CHECK(fn != nullptr);
	if (fn != nullptr) {
		(void)fn();
		(void)fn();
	}
}

// The GPU has work for a while (some 50 ms).
void Work(Cmd& c) {
	static const uint64_t out = Alloc(4096 * 64 * 4, 65536);
	c.Cs(CONF_CS(cs_loop), W(BufferSharp(out, 4, 4096 * 64, F32_UINT)), 64, 1, 1, 1);
	for (int i = 0; i < 600; i++) {
		c.Dispatch(4096, 1, 1);
		c.Barrier();
	}
}

void Fill(uint64_t at, uint32_t count, uint32_t value) {
	for (uint32_t i = 0; i < count; i++) HostAs<uint32_t>(at)[i] = value;
	CpuWrote(at, count * 4);
}

int Wrong(uint64_t at, uint32_t count, uint32_t value, uint32_t step = 0) {
	CpuReads(at, count * 4);
	int wrong = 0;
	for (uint32_t i = 0; i < count; i++) wrong += HostAs<uint32_t>(at)[i] != value + i * step ? 1 : 0;
	return wrong;
}

} // namespace

// A list that the frame's kernel follows to its end gets no end.
PSM_TEST(frame_memory_is_left_to_the_gpu) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	PSM_CHECK(g_env);
	const uint64_t list = NewHierarchy(), out = Alloc(RayThreads * 4, 256);
	for (uint32_t k = 0; k < 200; k++) SetBox(list, k, k == 199 ? 0xffffffffu : BoxNode(k + 1));
	Fill(out, RayThreads, 7);
	const std::vector<uint32_t> sharp {static_cast<uint32_t>(list >> 8u), static_cast<uint32_t>(list >> 40u), 65536 / 64 - 1, 8u << 28u};
	{
		Cmd c; // (the pipelines are built)
		Work(c);
		PSM_CHECK(SubmitAndWait(c.w));
		(void)Trace(list, BoxNode(0));
	}
	Cmd c;
	Work(c);
	c.Cs(CONF_CS(cs_rays), Words({sharp, W(BufferSharp(out, 4, RayThreads, F32_UINT)), {BoxNode(0)}}), 64, 1, 1, 1);
	c.Dispatch(RayThreads / 64, 1, 1);
	Submit(c.w);
	Suspend();
	for (uint32_t k = 0; k < 200; k++) SetBox(list, k, BoxNode(k / 2)); // the next frame's: every way leads to node 0
	Cmd end;
	PSM_CHECK(SubmitAndWait(end.w, 20000));
	PSM_EQ(Wrong(out, RayThreads, 200), 0);
}

// The counts of an indirect dispatch, from the frame's memory: none, then a huge number.
PSM_TEST(frame_memory_counts_stay) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const uint64_t counts = Alloc(64, 256), args = Alloc(64, 256), dst = Alloc(256 * 4, 256);
	for (const uint32_t groups: {4u, 0u}) {
		Fill(counts, 4, 1);
		HostAs<uint32_t>(counts)[0] = groups;
		CpuWrote(counts, 16);
		Fill(dst, 256, 5);
		Cmd c;
		Work(c);
		c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(counts, 4, 4, F32_UINT)), W(BufferSharp(args, 4, 4, F32_UINT)), {0u}}), 64, 1, 1, 1);
		c.Dispatch(1, 1, 1);
		c.Barrier();
		c.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(dst, 4, 256, F32_UINT)), {9u}}), 64, 1, 1, 1);
		c.DispatchIndirect(args);
		Submit(c.w);
		Suspend();
		Fill(counts, 4, groups == 0 ? 1u : 0u);
		Cmd end;
		PSM_CHECK(SubmitAndWait(end.w, 20000));
		PSM_EQ(Wrong(dst, 256, groups == 0 ? 5u : 9u, groups == 0 ? 0u : 1u), 0);
	}
}

// Counts that the GPU reads and that nothing keeps right: more threads than a dispatch may have (NPS5_PSM_MAX_THREADS) are
// none; memory that is not there is none.
PSM_TEST(garbage_counts_are_none) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const uint64_t source = Alloc(64, 256), args = Alloc(64, 256), dst = Alloc(256 * 4, 256);
	const uint32_t garbage[][3] = {{0xffffffffu, 1, 1}, {0x3f800000u, 1, 1}, {65536, 1, 1}, {1, 0xffffu, 0xffffu}, {0x80000000u, 2, 1},
	                               {4096, 4096, 4096}, {0, 0xffffffffu, 0xffffffffu}};
	for (const auto& g: garbage) {
		std::memcpy(Host(source), g, 12);
		CpuWrote(source, 16);
		Fill(dst, 256, 5);
		Cmd c;
		c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(source, 4, 4, F32_UINT)), W(BufferSharp(args, 4, 4, F32_UINT)), {0u}}), 64, 1, 1, 1);
		c.Dispatch(1, 1, 1);
		c.Barrier();
		c.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(dst, 4, 256, F32_UINT)), {9u}}), 64, 1, 1, 1);
		c.DispatchIndirect(args);
		PSM_CHECK(SubmitAndWait(c.w));
		PSM_EQ(Wrong(dst, 256, 5), 0);
	}
	Cmd c;
	c.Cs(CONF_CS(cs_fill), Words({W(BufferSharp(dst, 4, 256, F32_UINT)), {9u}}), 64, 1, 1, 1);
	c.DispatchIndirect(ExtraBase + (64ull << 20u)); // not mapped
	PSM_CHECK(SubmitAndWait(c.w));
	PSM_EQ(Wrong(dst, 256, 5), 0);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
