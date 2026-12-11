// psm-src: tests/psm/conf/conf_host.mm
// The end of a game's frame. A game writes every frame's data into one of a few buffers and takes the oldest one again
// once sceAgcSuspendPoint has come back: on a PS5 the frame it waits for is finished then. Here the command processor
// has only read that frame's packets, and the GPU still reads the game's memory itself (nothing is copied).
// Own process: the words are read once.
#include "conf/conf_case.h"

#include <cstdlib>
#include <vector>
using namespace Conf;

static const bool g_env = [] {
	setenv("NPS5_PSM_FRAME_DONE", "1", 0);
	setenv("NPS5_PSM_LABELS", "auto", 0);
	return true;
}();

namespace {

constexpr uint32_t Dwords = 256;

void Suspend() {
	using Fn             = int (*)();
	static const auto fn = reinterpret_cast<Fn>(Entry("AgcSuspendPoint"));
	PSM_CHECK(fn != nullptr);
	if (fn != nullptr) (void)fn();
}
// The game's own use of it: two a frame (what it waits for is the frame it handed in last).
void FrameDone() {
	Suspend();
	Suspend();
}
std::vector<uint32_t> Sharp(uint64_t address, uint32_t dwords) { return W(BufferSharp(address, 4, dwords, F32_UINT)); }

void Delay(Cmd& c, int rounds) {
	static const uint64_t slow = Alloc(4096 * 64 * 4, 65536);
	c.Cs(CONF_CS(cs_loop), W(BufferSharp(slow, 4, 4096 * 64, F32_UINT)), 64, 1, 1, 1);
	for (int i = 0; i < rounds; i++) c.Dispatch(4096, 1, 1);
}
// A frame: much work for the GPU, and at its end something that reads the frame's data.
Cmd Frame(uint64_t data, uint64_t out, int rounds) {
	Cmd c;
	Delay(c, rounds);
	c.Barrier();
	c.Cs(CONF_CS(cs_copy), Words({Sharp(data, Dwords), Sharp(out, Dwords), {0u}}), 64, 1, 1, 1);
	c.Dispatch(Dwords / 64u, 1, 1);
	c.Barrier();
	return c;
}
void Write(uint64_t data, uint32_t value) {
	auto* p = HostAs<uint32_t>(data);
	for (uint32_t i = 0; i < Dwords; i++) p[i] = value;
	CpuWrote(data, Dwords * 4);
}
uint32_t Right(uint64_t out, uint32_t value) {
	CpuReads(out, Dwords * 4);
	const auto* p = HostAs<uint32_t>(out);
	uint32_t    n = 0;
	for (uint32_t i = 0; i < Dwords; i++) n += p[i] == value ? 1u : 0u;
	return n;
}
void Finish() {
	Cmd c;
	PSM_CHECK(SubmitAndWait(c.w, 20000));
}

} // namespace

// The frame's data is the game's again: what it writes now is not in the frame.
PSM_TEST(frame_done_frees_the_frames_memory) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	PSM_CHECK(g_env);
	const uint64_t data = Alloc(Dwords * 4, 256), out = Alloc(Dwords * 4, 256);
	Write(data, 0x11111111u);
	Submit(Frame(data, out, 24).w);
	FrameDone();
	Write(data, 0x22222222u);
	Finish();
	PSM_EQ(Right(out, 0x11111111u), Dwords);
}

// Frame after frame through three buffers, as games do it.
PSM_TEST(frame_done_of_every_frame) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	constexpr uint32_t Frames = 8;
	uint64_t           data[3], out[Frames];
	for (auto& d : data) d = Alloc(Dwords * 4, 256);
	for (auto& o : out) o = Alloc(Dwords * 4, 256);
	for (uint32_t f = 0; f < Frames; f++) {
		Write(data[f % 3u], 0x1000u + f);
		Submit(Frame(data[f % 3u], out[f], 8).w);
		FrameDone();
	}
	Finish();
	for (uint32_t f = 0; f < Frames; f++) PSM_EQ(Right(out[f], 0x1000u + f), Dwords);
}

// One suspend point does not wait for the frame it ends: the next one is prepared while the GPU works.
PSM_TEST(frame_done_leaves_a_frame_to_the_gpu) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const uint64_t data = Alloc(Dwords * 4, 256), out = Alloc(Dwords * 4, 256);
	Write(data, 7u);
	Finish();
	FrameDone();
	Submit(Frame(data, out, 48).w);
	Suspend();
	const uint32_t early = *HostAs<volatile uint32_t>(out);
	Finish();
	PSM_EQ(early, 0u);
	PSM_EQ(Right(out, 7u), Dwords);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int        main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
