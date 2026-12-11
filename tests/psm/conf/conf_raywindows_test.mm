// psm-src: tests/psm/conf/conf_host.mm
// A ray kernel that runs while the command processor records what comes behind it: the buffers over the guest memory it
// reads through pointers are made again (a range over two of them), or leave (memory next to it is unmapped). The page
// table it reads changes under it; what it reads must not.
#include "conf/conf_rays.h"

#include <chrono>
#include <thread>
using namespace Conf;

namespace {

constexpr uint32_t Rays = 3u << 21u, Nodes = 500; // about 150 ms
constexpr uint64_t Slot = 16ull << 20u;

void Chain(uint64_t h) {
	std::memset(Host(h), 0, 65536);
	for (uint32_t k = 0; k < Nodes; k++) SetBox(h, k, k == Nodes - 1 ? 0xffffffffu : BoxNode(k + 1));
	CpuWrote(h, 65536);
}

std::vector<uint32_t> RayPackets(uint64_t h, uint64_t out) {
	const std::vector<uint32_t> sharp {static_cast<uint32_t>(h >> 8u), static_cast<uint32_t>(h >> 40u), 65536 / 64 - 1, 8u << 28u};
	Cmd c;
	c.Cs(CONF_CS(cs_rays), Words({sharp, W(BufferSharp(out, 4, Rays, F32_UINT)), {BoxNode(0)}}), 64, 1, 1, 1);
	c.Dispatch(Rays / 64, 1, 1);
	return c.w;
}

// Reads all of [at, at + bytes).
std::vector<uint32_t> ReadPackets(uint64_t at, uint32_t bytes, uint64_t out) {
	Cmd c;
	c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(at, 4, bytes / 4, F32_UINT)), W(BufferSharp(out, 4, bytes / 4, F32_UINT)), {0u}}), 64, 1, 1, 1);
	c.Dispatch(bytes / 256, 1, 1);
	return c.w;
}

void Rearm(uint64_t out) {
	for (uint32_t i = 0; i < Rays; i++) HostAs<uint32_t>(out)[i] = 7;
	CpuWrote(out, Rays * 4);
}

void Check(const char* file, int line, uint64_t out) {
	CpuReads(out, Rays * 4);
	uint32_t wrong = 0, first = 0;
	for (uint32_t i = 0; i < Rays; i++) {
		if (HostAs<uint32_t>(out)[i] != Nodes) {
			first = wrong++ == 0 ? HostAs<uint32_t>(out)[i] : first;
		}
	}
	PsmTest::Checks()++;
	if (wrong != 0) {
		PsmTest::Fail(file, line, (std::to_string(wrong) + " rays went wrong (the first tested " + std::to_string(first) + " nodes)").c_str());
	}
}

double Seconds() {
	return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

} // namespace

PSM_TEST(ray_windows_merge_under_it) {
	CONF_START();
	const uint64_t out = Alloc(Rays * 4, 65536), scratch = Alloc(1 << 20u, 65536);
	double         longest = 0;
	for (const int delay_ms: {0, 5, 30}) {
		const uint64_t slots = Alloc(2 * Slot, Slot), h = slots;
		Chain(h);
		PSM_CHECK(SubmitAndWait(ReadPackets(h, 65536, scratch))); // a buffer of its own each
		PSM_CHECK(SubmitAndWait(ReadPackets(slots + Slot, 65536, scratch)));
		Rearm(out);
		PSM_CHECK(SubmitAndWait(RayPackets(h, out)));
		Check(__FILE__, __LINE__, out);
		Rearm(out);
		const double begin = Seconds();
		Submit(RayPackets(h, out));
		if (delay_ms != 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
		Submit(ReadPackets(slots + Slot - 65536, 131072, scratch)); // over the border: one buffer for both
		PSM_CHECK(SubmitAndWait(ReadPackets(slots + Slot, 65536, scratch)));
		longest = std::max(longest, Seconds() - begin);
		Check(__FILE__, __LINE__, out);
	}
	if (longest < 0.06) { // the rays have to be under way when the buffers change
		PsmTest::Fail(__FILE__, __LINE__, ("only " + std::to_string(longest * 1000) + " ms").c_str());
	}
}

// The game unmaps memory in the same buffer (a level streams): the other pages of it stay where they are. They were
// missing until the next draw or dispatch that reads through pointers was recorded; rays through what a missing page
// reads as do not end.
PSM_TEST(ray_windows_unmap_beside_it) {
	CONF_START();
	const uint64_t out = Alloc(Rays * 4, 65536), scratch = Alloc(1 << 20u, 65536), chain = Alloc(65536, 65536);
	Chain(chain);
	for (const int delay_ms: {0, 5, 30}) {
		const uint64_t at = ExtraBase + 4 * Slot * uint64_t(delay_ms);
		PSM_CHECK(MapExtra(at, Slot));
		std::memcpy(Extra(at), Host(chain), 65536);
		CpuWrote(at, 65536);
		PSM_CHECK(SubmitAndWait(ReadPackets(at, 65536, scratch)));
		Rearm(out);
		PSM_CHECK(SubmitAndWait(RayPackets(at, out)));
		Check(__FILE__, __LINE__, out);
		Rearm(out);
		Submit(RayPackets(at, out));
		if (delay_ms != 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
		UnmapExtra(at + Slot / 2, Slot / 2);
		PSM_CHECK(SubmitAndWait(ReadPackets(chain, 65536, scratch)));
		Check(__FILE__, __LINE__, out);
		if (delay_ms != 0) { // and the memory itself, which the rays go on reading
			Rearm(out);
			Submit(RayPackets(at, out));
			std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
		}
		UnmapExtra(at, Slot / 2);
		if (delay_ms != 0) {
			PSM_CHECK(SubmitAndWait(ReadPackets(chain, 65536, scratch)));
			Check(__FILE__, __LINE__, out);
		}
	}
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
