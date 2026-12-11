#ifndef KEEL_HOST_TICKER_H_
#define KEEL_HOST_TICKER_H_

// A periodic callback on a GCD serial queue with an explicit QoS and timer leeway (Apple-native replacement for "a thread that
// sleeps for N microseconds in a loop"): the kernel can coalesce nothing it should not (small leeway), the queue runs at the QoS
// the input path wants (user-interactive by default), and Stop() returns only when no tick is running or will run.
// Non-Apple builds get a plain thread with the same contract (so the unit tests run anywhere).

#include <cstdint>
#include <functional>
#include <memory>

namespace Keel::Host {

enum class Qos : uint8_t { UserInteractive, UserInitiated, Default, Utility, Background };

struct TickerConfig {
	uint64_t period_ns = 4'000'000;
	uint64_t leeway_ns = 100'000;
	Qos      qos       = Qos::UserInteractive;
	const char* label  = "keel.ticker";
};

class Ticker {
public:
	Ticker(TickerConfig cfg, std::function<void()> tick);
	~Ticker(); // Stop()
	Ticker(const Ticker&)            = delete;
	Ticker& operator=(const Ticker&) = delete;

	void     Start();
	void     Stop();            // idempotent; may be called from any thread except inside a tick
	bool     Running() const;
	uint64_t Ticks() const;     // callbacks completed so far

private:
	struct Impl;
	std::unique_ptr<Impl> m;
};

} // namespace Keel::Host

#endif
