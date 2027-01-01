// The pad relay driven by the GCD ticker, end to end with real time: a scripted virtual pad presses buttons for 20 ms at known
// instants; every press must reach publish_pad, in order, and the publish latency must stay small (user-interactive QoS timer).
#include "keel/host/padrelay.h"
#include "keel/host/ticker.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)
using namespace Keel::Host;
using Clock = std::chrono::steady_clock;

static double NowMs() { return std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count(); }

struct Pad final : PadBackend {
	std::atomic<uint32_t> buttons {0};
	std::atomic<uint8_t>  stick {128};
	bool ReadState(PadSample& o) override { o.buttons = buttons.load(); o.sticks[0] = stick.load(); return true; }
	PadSensors Sensors() override { return {}; } PadMotionStatus Motion() override { return {}; }
	void SetVibration(uint8_t, uint8_t) override {} void SetLightBar(uint8_t, uint8_t, uint8_t) override {}
	void ResetLightBar() override {} void SetTriggerEffect(const uint8_t*) override {}
};

struct Seen { uint32_t buttons; uint8_t lx; double at_ms; };

int main() {
	Pad pad;
	std::mutex m; std::vector<Seen> seen;
	KytyGpuHostCallbacks cb {};
	cb.publish_pad = [](void* u, int, const KytyGpuPadState* s) {
		auto* t = static_cast<std::pair<std::mutex*, std::vector<Seen>*>*>(u);
		std::lock_guard l(*t->first);
		t->second->push_back({s->buttons, s->sticks[0], NowMs()});
	};
	std::pair<std::mutex*, std::vector<Seen>*> ctx {&m, &seen};
	cb.user = &ctx;
	PadRelay relay(pad, cb);
	TickerConfig tc; tc.period_ns = 4'000'000; tc.leeway_ns = 200'000; tc.qos = Qos::UserInteractive;
	Ticker k(tc, [&] { relay.Step(static_cast<uint64_t>(NowMs() * 1000.0)); });
	k.Start();
	std::this_thread::sleep_for(std::chrono::milliseconds(50));
	const uint32_t bits[] = {0x4000, 0x2000, 0x8000, 0x1000, 0x4000, 0x2000, 0x8000, 0x1000, 0x4000, 0x2000};
	std::vector<double> press_at;
	for (uint32_t b : bits) {
		press_at.push_back(NowMs());
		pad.buttons = b;
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
		pad.buttons = 0;
		std::this_thread::sleep_for(std::chrono::milliseconds(37));
	}
	pad.stick = 255;
	std::this_thread::sleep_for(std::chrono::milliseconds(30));
	k.Stop();
	std::lock_guard l(m);
	// every press arrived, in order
	std::vector<uint32_t> order; uint32_t last = 0;
	for (auto& s : seen) if (s.buttons != last) { if (s.buttons != 0) order.push_back(s.buttons); last = s.buttons; }
	CHECK(order.size() == 10);
	for (size_t i = 0; i < order.size() && i < 10; i++) CHECK(order[i] == bits[i]);
	// latency from the press to the first publish carrying it
	std::vector<double> lat;
	for (size_t i = 0; i < 10; i++) for (auto& s : seen) if (s.buttons == bits[i] && s.at_ms >= press_at[i]) { lat.push_back(s.at_ms - press_at[i]); break; }
	CHECK(lat.size() == 10);
	std::sort(lat.begin(), lat.end());
	std::printf("  press->publish latency: min %.2f p50 %.2f max %.2f ms\n", lat.front(), lat[lat.size() / 2], lat.back());
	CHECK(lat.back() < 15.0 && lat[lat.size() / 2] < 8.0);
	bool stick = false; for (auto& s : seen) stick |= s.lx == 255;
	CHECK(stick);
	std::printf(g_fail == 0 ? "KeelPadGcdTests: ok\n" : "KeelPadGcdTests: %d FAILED\n", g_fail);
	return g_fail == 0 ? 0 : 1;
}
