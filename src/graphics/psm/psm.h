#ifndef KYTY_GRAPHICS_PSM_PSM_H_
#define KYTY_GRAPHICS_PSM_PSM_H_

// psmetal: shared basics of the direct-Metal renderer (kyty_gpu_psm.dylib). Plain C++.
//  - guest addresses are uint64_t guest virtual addresses; NOT identity mapped: host pointer =
//    guest + Guest::Bias() (use psm_memory.h Read/Write/Resolve or LibKernel::Memory::GuestReadPtr);
//  - one recording thread (the CP/GPU thread) encodes; psm_device owns the command buffer and the
//    encoders (psm_device.h); every package keeps its own counters and a Format*/Get* getter that
//    the perf line reads;
//  - PSM_LOG(fmt, ...) -> stderr "[psm] ..."; Unsupported("what") counts and logs the first uses.

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <time.h>

namespace Libs::Graphics::Psm {

using GuestAddr = uint64_t;

#define PSM_LOG(...)                                                                               \
	do {                                                                                           \
		std::fprintf(stderr, "[psm] " __VA_ARGS__);                                                \
		std::fputc('\n', stderr);                                                                  \
	} while (0)

// Counts an unsupported case; logs "[psm] unsupported: <what>" the first 4 times per call site
// string and a total in the perf line. `what` must be a static string. Any thread.
void Unsupported(const char* what);
[[nodiscard]] uint64_t UnsupportedTotal() noexcept;

// Environment switches (NPS5_PSM_*), read once by the caller.
[[nodiscard]] inline int64_t EnvInt(const char* name, int64_t fallback) {
	const char* v = std::getenv(name);
	return (v != nullptr && *v != 0) ? std::strtoll(v, nullptr, 0) : fallback;
}
[[nodiscard]] inline bool EnvBool(const char* name, bool fallback) {
	return EnvInt(name, fallback ? 1 : 0) != 0;
}

// A clock for durations (any thread), in ns: the CPU's counter read directly, about 1 ns a call.
// std::chrono::steady_clock takes about 40, and a draw asks for the time ten times (a tenth of the
// draw's CPU time in a stack sample).
#if defined(__aarch64__)
namespace Detail {
[[nodiscard]] inline double NsPerTick() noexcept {
	uint64_t frequency = 0;
	__asm__ volatile("mrs %0, cntfrq_el0" : "=r"(frequency));
	return frequency != 0 ? 1e9 / static_cast<double>(frequency) : 0.0;
}
inline const double g_ns_per_tick = NsPerTick();
} // namespace Detail
[[nodiscard]] inline uint64_t ClockNs() noexcept {
	uint64_t ticks = 0;
	__asm__ volatile("mrs %0, cntvct_el0" : "=r"(ticks));
	return static_cast<uint64_t>(static_cast<double>(ticks) * Detail::g_ns_per_tick);
}
#endif

// The time the Mac has been awake, in ns (any thread), for what waits for the GPU: a closed lid is no stall.
// (std::chrono::steady_clock goes on while it sleeps.)
[[nodiscard]] inline uint64_t AwakeNs() noexcept {
	return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

// Fatal GPU error (command buffer error, watchdog): logs and stops the app. code: what it leaves with when there is no
// guard, which knows better (hybrid/exitReason.h's codes; 70: there is no GPU to render with).
[[noreturn]] void FatalGpu(const char* why, int code = 70);

// Frame totals kept by psm_device (the packages add to them where they have no own getter).
struct Counters {
	std::atomic<uint64_t> commits {0}, waits {0}, render_passes {0}, compute_encoders {0},
	    blit_encoders {0}, presents {0}, gpu_ns {0};
	std::atomic<uint64_t> gpu_busy_ns {0}; // since the start; command buffers that ran at the same time count once
	std::atomic<uint64_t> picture {0};     // the last one shown, width << 32 | height
};
Counters& GetCounters() noexcept;

} // namespace Libs::Graphics::Psm

#endif // KYTY_GRAPHICS_PSM_PSM_H_
