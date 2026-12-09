#ifndef EMULATOR_SRC_COMMON_LIMITER_H_
#define EMULATOR_SRC_COMMON_LIMITER_H_

#include "graphics/host_gpu/renderer/limiterLogic.h"

#include <atomic>
#include <cstdint>

// KYTY_LIMITER=0|1 (unset: on when KYTY_FLIGHTREC is on, so on in every local run and off for
// players): what limited each frame. Per frame a verdict (GPU / CP / SYNC:<reason> / GUEST / CAP /
// HITCH / MIXED) from the command-processor thread's wait buckets, written to the flight recorder
// (EvLimiter, EvLimiter2); every KYTY_LIMITER_INTERVAL_MS (default 10000) a console line "Limiter
// 10s: ..."; KYTY_LIMITER_LOG=<file> adds a CSV row per frame, written by a low-priority thread
// from a lock-free ring. Scopes cost two clock reads and only on the command-processor thread;
// every other thread, and every thread while the limiter is off, pays one thread-local flag test.
// No lock on the CP path. Design: smooth-design-2026-12-06 section 4. Logic and tests:
// renderer/limiterLogic.h.
namespace Common::Limiter {

using Bucket = Libs::Graphics::LimiterLogic::Bucket;

namespace Detail {
inline constinit thread_local bool t_cp = false; // set on the command-processor thread when enabled
inline std::atomic<int>            g_state {-1}; // -1 unset, 0 off, 1 on
bool                               Init() noexcept;
void                               Enter(Bucket bucket) noexcept;
void                               Exit() noexcept;
} // namespace Detail

[[nodiscard]] inline bool Enabled() noexcept {
	const int v = Detail::g_state.load(std::memory_order_relaxed);
	return v >= 0 ? v != 0 : Detail::Init();
}

// steady_clock nanoseconds (the limiter's clock).
[[nodiscard]] uint64_t NowNs() noexcept;

// Command-processor thread: start accounting on this thread (when enabled).
void AttachCpThread() noexcept;

// An exclusive timed region of the command-processor thread; a nested scope's time leaves its
// parent.
class Scope {
public:
	explicit Scope(Bucket bucket) noexcept {
		if (Detail::t_cp) [[unlikely]] {
			m_on = true;
			Detail::Enter(bucket);
		}
	}
	~Scope() {
		if (m_on) [[unlikely]] {
			Detail::Exit();
		}
	}
	Scope(const Scope&)            = delete;
	Scope& operator=(const Scope&) = delete;

private:
	bool m_on = false;
};

// Command-processor thread: a GPU wait whose tick is the newest submitted one (a full drain).
inline void NoteFullDrain() noexcept;
// Command-processor thread: a guest frame boundary (next to CpGaps::NoteFrame).
void NoteFrame() noexcept;
// Any thread: the GPU was busy in [begin, end) (reference-clock 10 ns ticks; now = the reference
// clock now).
void NoteGpuBusyRef(uint64_t begin, uint64_t end, uint64_t now) noexcept;
// Any thread: a flip waited `ns` for a frame limit / the vblank grid before it was presented.
void NoteHold(uint64_t ns) noexcept;
// Any thread: a frame was presented (interval since the previous one).
void NotePresented() noexcept;
// Command-processor thread: the first submission of a frame, enqueued by the guest at enqueue_ns
// (NowNs clock).
void NoteQueueAge(uint64_t enqueue_ns) noexcept;

namespace Detail {
void NoteFullDrainSlow() noexcept;
}
inline void NoteFullDrain() noexcept {
	if (Detail::t_cp) [[unlikely]] {
		Detail::NoteFullDrainSlow();
	}
}

} // namespace Common::Limiter

#endif // EMULATOR_SRC_COMMON_LIMITER_H_
