// SPDX-License-Identifier: GPL-2.0-only
// Owner: part sched. The one parking primitive of keel_cp (design 3.1): wait on a 32-bit word until it changes, wake by address.
// os_sync_wait_on_address (macOS 14.4+) with a mutex + condition-variable "parking lot" fallback chosen at start-up
// (KEEL_CP_PARK=cv forces the fallback, =os the system call). Also: the priority-donating lock (os_unfair_lock) and Signal, the
// "announce parked, re-check" protocol of Kyty's cpSequencer.h. Implementation: threads.mm.
#ifndef KEEL_CP_PARK_H_
#define KEEL_CP_PARK_H_

#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>

#if defined(__APPLE__)
#include <os/lock.h>
#endif

namespace Keel::Cp {

enum class ParkImpl : uint8_t { OsSync, CondVar };
[[nodiscard]] ParkImpl ParkImplementation() noexcept;
// Tests: choose the implementation (only while no thread is parked). false: OsSync is not available on this system.
bool ParkSelect(ParkImpl impl) noexcept;
// Sleeps while *w == expected. Returns false only when timeout_ns (0 = none) ran out; spurious returns are allowed.
bool ParkWait(const std::atomic<uint32_t>& w, uint32_t expected, uint64_t timeout_ns) noexcept;
void ParkWake(const std::atomic<uint32_t>& w, bool all) noexcept;

struct ParkCounters { // relaxed, process-wide
	std::atomic<uint64_t> waits {0}, wakes {0}, timeouts {0};
};
[[nodiscard]] ParkCounters& ParkStats() noexcept;

[[nodiscard]] inline uint64_t NowNs() noexcept {
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}
// A spin-wait hint: isb on arm64 (D146: not sched_yield), pause on x86.
inline void CpuRelax() noexcept {
#if defined(__aarch64__)
	asm volatile("isb" ::: "memory");
#elif defined(__x86_64__)
	asm volatile("pause" ::: "memory");
#else
	std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// The lock the game's Submit takes: short critical sections only. os_unfair_lock donates the waiter's priority to a
// preempted holder (a std::mutex on macOS does too, but spins less politely); elsewhere a std::mutex.
class UnfairLock {
public:
	UnfairLock() = default;
	UnfairLock(const UnfairLock&) = delete;
	UnfairLock& operator=(const UnfairLock&) = delete;
#if defined(__APPLE__)
	void Lock() noexcept { os_unfair_lock_lock(&m_lock); }
	void Unlock() noexcept { os_unfair_lock_unlock(&m_lock); }
	bool TryLock() noexcept { return os_unfair_lock_trylock(&m_lock); }
private:
	os_unfair_lock m_lock = OS_UNFAIR_LOCK_INIT;
#else
	void Lock() noexcept { m_lock.lock(); }
	void Unlock() noexcept { m_lock.unlock(); }
	bool TryLock() noexcept { return m_lock.try_lock(); }
private:
	std::mutex m_lock;
#endif
};
class LockGuard {
public:
	explicit LockGuard(UnfairLock& l) noexcept: m_l(l) { m_l.Lock(); }
	~LockGuard() { m_l.Unlock(); }
	LockGuard(const LockGuard&) = delete;
	LockGuard& operator=(const LockGuard&) = delete;
private:
	UnfairLock& m_l;
};

enum class WaitResult : uint8_t { Ready, Stopping, Timeout };

struct WaitPolicy {
	uint64_t spin_ns    = 0;           // spin this long before parking (checked every 64 spins)
	bool     may_spin   = true;
	uint64_t wake_at    = 0;           // first park: NotifyAt(value >= wake_at) wakes (0: every notification)
	uint64_t rewake_at  = 0;           // later parks (after a wake that found `ready` false)
	uint64_t timeout_ns = 0;           // 0: none
};

// One waiter side, any number of notifiers. The word changes with every notification; a waiter sleeps on it.
//   waiter:   observed = word; parked++ (seq_cst); if (!ready) sleep-while(word == observed); parked--
//   notifier: (state change) word++ (seq_cst); if (parked) wake
// Either the waiter's re-check sees the state change or the notifier sees the announcement: neither can miss the other.
class Signal {
public:
	[[nodiscard]] uint32_t Observe() const noexcept { return m_word.load(std::memory_order_seq_cst); }
	[[nodiscard]] bool     Parked() const noexcept { return m_parked.load(std::memory_order_seq_cst) != 0; }
	[[nodiscard]] const std::atomic<uint32_t>& Word() const noexcept { return m_word; }
	// Always bumps the word (use when the state the waiter reads is not otherwise ordered).
	void Notify() noexcept {
		m_word.fetch_add(1, std::memory_order_seq_cst);
		if (m_parked.load(std::memory_order_seq_cst) != 0) {
			ParkWake(m_word, true);
		}
	}
	// Bumps only when a waiter is parked (the state change must be a seq_cst store done before this call).
	void NotifyIfParked() noexcept {
		if (m_parked.load(std::memory_order_seq_cst) != 0) {
			m_word.fetch_add(1, std::memory_order_seq_cst);
			ParkWake(m_word, true);
		}
	}
	// A progress counter reached `value`: wakes a parked waiter whose threshold it meets.
	void NotifyAt(uint64_t value) noexcept {
		if (m_parked.load(std::memory_order_seq_cst) != 0 && value >= m_wake_at.load(std::memory_order_seq_cst)) {
			m_word.fetch_add(1, std::memory_order_seq_cst);
			ParkWake(m_word, true);
		}
	}

	// For waiters that decide under their own lock: announce (while holding it), unlock, ParkWait(Word(), observed, timeout),
	// EndPark(). A notifier that changes the state under (or after) the same lock and then calls NotifyIfParked cannot miss it.
	[[nodiscard]] uint32_t BeginPark() noexcept {
		m_parked.fetch_add(1, std::memory_order_seq_cst);
		return m_word.load(std::memory_order_seq_cst);
	}
	void EndPark() noexcept { m_parked.fetch_sub(1, std::memory_order_seq_cst); }

	template <typename Ready, typename Stopping>
	WaitResult Wait(Ready&& ready, Stopping&& stopping, WaitPolicy p) noexcept {
		if (ready()) {
			return WaitResult::Ready;
		}
		const uint64_t begin = NowNs();
		uint64_t       start = begin;
		for (uint32_t spins = 0;; spins++) {
			if (ready()) {
				return WaitResult::Ready;
			}
			if (stopping()) {
				return WaitResult::Stopping;
			}
			if (p.timeout_ns != 0 && (spins & 63u) == 63u && NowNs() - begin >= p.timeout_ns) {
				return WaitResult::Timeout;
			}
			if (p.may_spin && ((spins & 63u) != 63u || NowNs() - start < p.spin_ns)) {
				CpuRelax();
				continue;
			}
			m_wake_at.store(p.wake_at, std::memory_order_seq_cst);
			const uint32_t observed = m_word.load(std::memory_order_seq_cst);
			m_parked.fetch_add(1, std::memory_order_seq_cst);
			uint64_t remaining = 0;
			bool     expired   = false;
			if (p.timeout_ns != 0) {
				const uint64_t used = NowNs() - begin;
				expired             = used >= p.timeout_ns;
				remaining           = expired ? 0 : p.timeout_ns - used;
			}
			if (!expired && !ready() && !stopping()) {
				(void)ParkWait(m_word, observed, remaining);
			}
			m_parked.fetch_sub(1, std::memory_order_seq_cst);
			if (expired) {
				return ready() ? WaitResult::Ready : WaitResult::Timeout;
			}
			p.wake_at = p.rewake_at;
			start     = NowNs(); // spin again after a wake (it is early, e.g. before a lockstep answer)
		}
	}

private:
	alignas(128) std::atomic<uint32_t> m_word {0};
	std::atomic<uint32_t>              m_parked {0};
	std::atomic<uint64_t>              m_wake_at {0};
};

} // namespace Keel::Cp

#endif // KEEL_CP_PARK_H_
