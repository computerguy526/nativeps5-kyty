// psm-src: tests/psm/conf/conf_host.mm
// When the game hears of its flips (NPS5_PSM_FLIP_NOW): each when its frame is done, also while the command processor holds
// what it records back (NPS5_PSM_FLUSH_HOLD) and goes on with the next frame. Own process: the words are read once.
#include "conf/conf_case.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>
using namespace Conf;

static const bool g_env = [] {
	setenv("NPS5_PSM_FLIP_NOW", "1", 0);
	setenv("NPS5_PSM_FLUSH_HOLD", "3", 0);
	setenv("NPS5_PSM_FRAME_DONE", "1", 0);
	setenv("NPS5_PSM_LABELS", "auto", 0);
	return true;
}();

namespace {

double Ms() {
	return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void Work(Cmd& c, int rounds) {
	static const uint64_t out = Alloc(4096 * 64 * 4, 65536);
	c.Cs(CONF_CS(cs_loop), W(BufferSharp(out, 4, 4096 * 64, F32_UINT)), 64, 1, 1, 1);
	for (int i = 0; i < rounds; i++) {
		c.Dispatch(4096, 1, 1);
		c.Barrier();
	}
}

// The dispatches that keep the GPU busy for about this long.
int RoundsFor(double ms) {
	double took = 0;
	int    rounds = 1;
	{
		Cmd c; // (its pipeline is built)
		Work(c, 1);
		PSM_CHECK(SubmitAndWait(c.w, 20000));
	}
	for (; rounds <= 1024; rounds *= 2) {
		Cmd c;
		Work(c, rounds);
		const double begin = Ms();
		PSM_CHECK(SubmitAndWait(c.w, 20000));
		took = Ms() - begin;
		if (took > ms / 2) break;
	}
	return std::max(1, static_cast<int>(rounds * ms / took + 0.5));
}

struct Screen {
	int      handle = 0;
	uint64_t Flips() const {
		using Status             = int (*)(int, uint64_t);
		static const auto     fn = reinterpret_cast<Status>(Entry("VideoOutGetFlipStatus"));
		static const uint64_t at = Alloc(256, 16);
		if (fn == nullptr || fn(handle, at) != 0) return 0;
		return *HostAs<volatile uint64_t>(at);
	}
};

Screen Open() {
	constexpr uint32_t Wide = 1280, High = 720;
	const uint64_t     attribute = Alloc(128, 16), list = Alloc(64, 16);
	for (int i = 0; i < 2; i++) HostAs<uint64_t>(list)[i * 4] = Alloc(1408ull * 768 * 4, 65536);
	CpuWrote(list, 64);
	using OpenFn   = int (*)(int, int, int, const void*);
	using SetAttr  = void (*)(uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint64_t, uint32_t, uint64_t);
	using Register = int (*)(int, int, int, uint64_t, int, uint64_t, int, uint64_t);
	const auto open = reinterpret_cast<OpenFn>(Entry("VideoOutOpen"));
	const auto attr = reinterpret_cast<SetAttr>(Entry("VideoOutSetBufferAttribute2"));
	const auto reg  = reinterpret_cast<Register>(Entry("VideoOutRegisterBuffers2"));
	PSM_CHECK(open != nullptr && attr != nullptr && reg != nullptr);
	Screen s;
	if (open == nullptr || attr == nullptr || reg == nullptr) return s;
	s.handle = open(255, 0, 0, nullptr);
	PSM_CHECK(s.handle > 0);
	attr(attribute, 0x8000000022000000ull, 0, Wide, High, 0, 0, 0);
	PSM_EQ(reg(s.handle, 0, 0, list, 2, attribute, 0, 0), 0);
	return s;
}

} // namespace

// Frames of about 60 ms, all handed in at once: the flips are heard of one after the other, not in pairs.
PSM_TEST(flips_are_not_held_back) {
	CONF_START();
	PSM_CHECK(g_env);
	const auto screen = Open();
	if (screen.handle <= 0) return;
	const int          rounds = RoundsFor(60);
	constexpr uint32_t Frames = 8;
	const uint64_t     before = screen.Flips();
	for (uint32_t k = 0; k < Frames; k++) {
		Cmd c;
		Work(c, rounds);
		c.w.insert(c.w.end(), {0xc004105cu, static_cast<uint32_t>(screen.handle), k & 1u, 1u, k, 0u});
		Submit(c.w);
	}
	std::vector<double> heard;
	for (const double end = Ms() + 8000; heard.size() < Frames && Ms() < end;) {
		const auto flips = screen.Flips() - before;
		while (heard.size() < std::min<uint64_t>(flips, Frames)) heard.push_back(Ms());
		std::this_thread::sleep_for(std::chrono::microseconds(500));
	}
	PSM_EQ(heard.size(), size_t {Frames});
	std::string text;
	std::vector<double> gaps;
	for (size_t i = 1; i < heard.size(); i++) {
		gaps.push_back(heard[i] - heard[i - 1]);
		text += std::to_string(static_cast<int>(gaps.back() + 0.5)) + " ";
	}
	std::sort(gaps.begin(), gaps.end());
	PsmTest::Checks()++;
	// Held back, the last two come together. (How long a frame takes is the machine's business: others may use it.)
	if (gaps.empty() || gaps.front() < 0.3 * gaps[gaps.size() / 2]) PsmTest::Fail(__FILE__, __LINE__, ("ms between flips: " + text).c_str());
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
