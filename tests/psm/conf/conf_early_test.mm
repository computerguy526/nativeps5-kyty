// psm-src: tests/psm/conf/conf_host.mm
// NPS5_PSM_EARLY_CHECK=1 (psm_early.h): memory that the game writes over before the GPU has read it is counted, other memory
// is not. Own process: the word is read once.
#include "conf/conf_case.h"

#include <chrono>
#include <cstdlib>
#include <thread>
#include <vector>
using namespace Conf;

static const bool g_env = [] {
	setenv("NPS5_PSM_EARLY_CHECK", "1", 0);
	return true;
}();

PSM_TEST(early_overwrite_is_counted) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	PSM_CHECK(g_env);
	const auto early = reinterpret_cast<uint64_t (*)()>(Symbol("_ZN4Libs8Graphics3Psm5Early10CountEarlyEv"));
	const auto seen  = reinterpret_cast<uint64_t (*)()>(Symbol("_ZN4Libs8Graphics3Psm5Early9CountSeenEv"));
	PSM_CHECK(early != nullptr && seen != nullptr);
	if (early == nullptr || seen == nullptr) return;
	constexpr uint32_t    Count = 160; // (one read in eight is watched)
	static const uint64_t busy  = Alloc(4096 * 64 * 4, 65536);
	const uint64_t        from = Alloc(Count * 256, 256), to = Alloc(Count * 256, 256);
	auto* const           host = HostAs<volatile uint32_t>(from);
	const auto            fill = [&](uint32_t base) {
		for (uint32_t i = 0; i < Count * 64; i++) host[i] = base + i;
	};
	const auto frame = [&](int rounds) { // the GPU is busy, then reads `Count` buffers
		Cmd c;
		c.Cs(CONF_CS(cs_loop), W(BufferSharp(busy, 4, 4096 * 64, F32_UINT)), 64, 1, 1, 1);
		for (int i = 0; i < rounds; i++) {
			c.Dispatch(65535, 1, 1);
			c.Barrier();
		}
		for (uint32_t k = 0; k < Count; k++) {
			c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(from + k * 256, 4, 64, F32_UINT)), W(BufferSharp(to + k * 256, 4, 64, F32_UINT)), {0u}}), 64, 1, 1, 1);
			c.Dispatch(1, 1, 1);
		}
		c.Barrier();
		return c;
	};
	const auto ms = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
	const Cmd  end;
	int        rounds = 1; // some 400 ms
	fill(1);
	for (; rounds < 4096; rounds *= 2) {
		const auto start = ms();
		PSM_CHECK(SubmitAndWait(frame(rounds).w, 20000));
		if (const double took = ms() - start; took > 100) {
			rounds = std::max(1, static_cast<int>(rounds * 400 / took));
			break;
		}
	}
	// Written once it is done: not one.
	PSM_CHECK(SubmitAndWait(frame(rounds).w, 20000));
	std::this_thread::sleep_for(std::chrono::milliseconds(20));
	PSM_CHECK(seen() >= Count / 16);
	PSM_EQ(early(), uint64_t {0});
	fill(1000000);
	std::this_thread::sleep_for(std::chrono::milliseconds(20));
	PSM_EQ(early(), uint64_t {0});
	// Written while it is busy.
	Submit(frame(rounds).w);
	std::this_thread::sleep_for(std::chrono::milliseconds(150));
	fill(2000000);
	PSM_CHECK(SubmitAndWait(end.w, 20000));
	std::this_thread::sleep_for(std::chrono::milliseconds(20));
	PSM_CHECK(early() >= Count / 16);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
