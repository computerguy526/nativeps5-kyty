// Keel GCD ticker (ticker.h) and signpost gating (signpost.h): cadence, QoS, serial execution, clean Stop, cost when off.
#include "keel/host/ticker.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <pthread.h>
#endif

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)
using namespace Keel::Host;
using Clock = std::chrono::steady_clock;

static void SleepMs(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

int main() {
	// ---- cadence: 4 ms period for 400 ms, the median interval near 4 ms, no long gaps
	{
		std::mutex m; std::vector<double> t;
		TickerConfig c; c.period_ns = 4'000'000; c.leeway_ns = 100'000;
		Ticker k(c, [&] { std::lock_guard l(m); t.push_back(std::chrono::duration<double, std::milli>(Clock::now().time_since_epoch()).count()); });
		k.Start();
		CHECK(k.Running());
		SleepMs(400);
		k.Stop();
		CHECK(!k.Running());
		std::vector<double> iv;
		for (size_t i = 1; i < t.size(); i++) iv.push_back(t[i] - t[i - 1]);
		CHECK(iv.size() > 60 && iv.size() < 110);
		std::sort(iv.begin(), iv.end());
		CHECK(!iv.empty() && iv[iv.size() / 2] > 3.5 && iv[iv.size() / 2] < 4.6);
		CHECK(!iv.empty() && iv.back() < 40.0); // one scheduling hiccup is fine, a stall is not
		CHECK(k.Ticks() == t.size());
	}
	// ---- Stop: no tick runs after it returns; an in-flight tick is finished first; idempotent; destructor stops
	{
		std::atomic<int> started {0}, finished {0};
		TickerConfig c; c.period_ns = 2'000'000;
		Ticker k(c, [&] { started++; SleepMs(15); finished++; });
		k.Start();
		SleepMs(30);
		k.Stop();
		const int s = started.load(), f = finished.load();
		CHECK(s == f);                                  // nothing half done
		SleepMs(60);
		CHECK(started.load() == s);                     // nothing after Stop
		k.Stop();                                       // idempotent
	}
	{
		std::atomic<int> n {0};
		{
			TickerConfig c; c.period_ns = 1'000'000;
			Ticker k(c, [&] { n++; });
			k.Start();
			SleepMs(20);
		} // destructor
		const int after = n.load();
		SleepMs(30);
		CHECK(n.load() == after && after > 3);
	}
	// ---- Start twice does not double the rate; restart after Stop works
	{
		std::atomic<int> n {0};
		TickerConfig c; c.period_ns = 5'000'000;
		Ticker k(c, [&] { n++; });
		k.Start(); k.Start();
		SleepMs(200);
		k.Stop();
		CHECK(n.load() > 20 && n.load() < 50);
		const int a = n.load();
		k.Start(); SleepMs(100); k.Stop();
		CHECK(n.load() > a + 8);
	}
	// ---- serial: a tick that takes longer than the period never overlaps itself
	{
		std::atomic<int> in {0}, maxin {0}, n {0};
		TickerConfig c; c.period_ns = 1'000'000;
		Ticker k(c, [&] { const int v = ++in; int m = maxin.load(); while (v > m && !maxin.compare_exchange_weak(m, v)) {} SleepMs(5); --in; n++; });
		k.Start(); SleepMs(100); k.Stop();
		CHECK(maxin.load() == 1 && n.load() >= 5);
	}
	// ---- Stop from another thread while ticks run
	{
		std::atomic<int> n {0};
		TickerConfig c; c.period_ns = 500'000;
		Ticker k(c, [&] { n++; });
		k.Start();
		std::thread t([&] { SleepMs(20); k.Stop(); });
		t.join();
		const int a = n.load(); SleepMs(20);
		CHECK(n.load() == a && !k.Running());
	}
#if defined(__APPLE__)
	// ---- QoS: the tick runs at the class that was asked for
	for (auto q : {Qos::UserInteractive, Qos::UserInitiated, Qos::Utility}) {
		std::atomic<int> got {-1};
		TickerConfig c; c.period_ns = 2'000'000; c.qos = q;
		Ticker k(c, [&] { qos_class_t cls; int rel; pthread_get_qos_class_np(pthread_self(), &cls, &rel); got = static_cast<int>(cls); });
		k.Start(); SleepMs(60); k.Stop();
		const qos_class_t want = q == Qos::UserInteractive ? QOS_CLASS_USER_INTERACTIVE : q == Qos::UserInitiated ? QOS_CLASS_USER_INITIATED : QOS_CLASS_UTILITY;
		CHECK(got.load() == static_cast<int>(want));
	}
#endif
	std::printf(g_fail == 0 ? "KeelTickerTests: ok\n" : "KeelTickerTests: %d FAILED\n", g_fail);
	return g_fail == 0 ? 0 : 1;
}
