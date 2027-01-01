#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_STAGE_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_STAGE_H_

// psmetal: a second stage behind one thread (the producer): a ring of slots that a thread of its own
// runs in order. Plain C++, no Metal (tests/psm/psm_stage_test.cpp runs it under ThreadSanitizer).
//
// Ownership: what the stage's thread touches belongs to it from Publish() until Drain() returned;
// after that it is the producer's again, until the next Publish(). Both hand-overs order memory.

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_qos.h"

#if defined(KEEL_GPU)
#include "keel/threads.h"
#endif
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <pthread.h>
#include <thread>
#include <utility>

namespace Libs::Graphics::Psm {

class StageQueue {
public:
	using Run = void (*)(void* context, uint32_t slot);

	// slots: a power of two. The thread starts here. records: it is the one that owns the renderer (OnStage), not one
	// that only prepares (OnAhead).
	StageQueue(uint32_t slots, Run run, void* context, const char* name, bool records = true,
	           bool park = EnvBool("NPS5_PSM_STAGE_PARK", false))
	    : m_mask(slots - 1u), m_run(run), m_context(context), m_records(records), m_park(park),
	      m_thread([this, name] { Loop(name); }) {}
	~StageQueue() {
		m_stop.store(true, std::memory_order_seq_cst);
		Wake();
		m_thread.join();
	}
	StageQueue(const StageQueue&)            = delete;
	StageQueue& operator=(const StageQueue&) = delete;

	// --- the producer ---
	// The slot to fill, once the stage is done with it. Not published: the next call gives it again.
	uint32_t Reserve() {
		const auto head = m_head.load(std::memory_order_relaxed);
		if (head - m_seen > m_mask) {
			m_seen = m_tail.load(std::memory_order_acquire);
			if (head - m_seen > m_mask) {
				full++;
				if (m_park) {
					m_seen = WaitForTail(head, m_mask);
				} else {
					Spin([&] { return head - (m_seen = m_tail.load(std::memory_order_acquire)) <= m_mask; });
				}
			}
		}
		return static_cast<uint32_t>(head) & m_mask;
	}
	void Publish() {
		t_producer = true;
		m_head.store(m_head.load(std::memory_order_relaxed) + 1u, std::memory_order_seq_cst);
		published++;
		if (m_parked.load(std::memory_order_seq_cst)) {
			Wake();
		}
	}
	// How much of what was published has run. Any thread.
	[[nodiscard]] uint64_t Done() const noexcept { return m_tail.load(std::memory_order_acquire); }
	// Waits until `done()`, a while away: it sleeps, 20 us at a time.
	template <typename F>
	static void SleepUntil(F&& done) {
		for (uint32_t i = 0; !done(); i++) {
			if (i < 200u) {
				Relax();
			} else {
				std::this_thread::sleep_for(std::chrono::microseconds(20));
			}
		}
	}
	// Whether something published may still run.
	[[nodiscard]] bool Busy() const noexcept {
		return m_tail.load(std::memory_order_acquire) != m_head.load(std::memory_order_relaxed);
	}
	// Returns when everything published has run.
	void Drain() {
		if (!Busy()) {
			return;
		}
		drains++;
		const auto begin = std::chrono::steady_clock::now();
		if (m_park) {
			WaitForTail(m_head.load(std::memory_order_relaxed), 0);
		} else {
			Spin([this] { return !Busy(); });
		}
		drain_ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
		                                      std::chrono::steady_clock::now() - begin)
		                                      .count());
	}

	// --- any thread ---
	// Whether the calling thread is a stage's own.
	[[nodiscard]] static bool OnStage() noexcept { return t_on_stage; }
	// Whether it is one that prepares for a stage.
	[[nodiscard]] static bool OnAhead() noexcept { return t_on_ahead; }
	// Whether it is one that publishes.
	[[nodiscard]] static bool OnProducer() noexcept { return t_producer; }

	// The producer's; read them drained.
	uint64_t published = 0, drains = 0, drain_ns = 0, full = 0;
	// The stage can enter its idle wait even while the producer reads the drained counters.
	std::atomic<uint64_t> parks {0};

private:
	static void Relax() {
#if defined(__aarch64__)
		__asm__ volatile("isb");
#endif
	}
	// Short waits spin; a long one (the stage compiles, or waits for the GPU) sleeps.
	template <typename Done>
	static void Spin(Done&& done) {
		for (uint32_t i = 0; !done(); i++) {
			if (i < 20000u) {
				Relax();
			} else {
				std::this_thread::sleep_for(std::chrono::microseconds(i < 21000u ? 20 : 200));
			}
		}
	}
	// One producer, so head is fixed until we return. Ask for exactly the completion that
	// frees a slot (or drains the queue), avoiding a wake per intervening draw. The two
	// store/load pairs here and in Loop must be seq_cst: either we see that completion or
	// it sees the request. wait checks the value again before sleeping. An old request is
	// harmless since tail advances once per job and cannot lap us while we're waiting.
	uint64_t WaitForTail(uint64_t head, uint64_t allowed) {
		for (uint32_t i = 0; i < 256u; i++) {
			const auto tail = Done();
			if (head - tail <= allowed) {
				return tail;
			}
			Relax();
		}
		m_wait_for.store(head - allowed, std::memory_order_seq_cst);
		auto tail = m_tail.load(std::memory_order_seq_cst);
		while (head - tail > allowed) {
			m_tail.wait(tail, std::memory_order_acquire);
			tail = Done();
		}
		return tail;
	}
	void Wake() {
		{
			const std::lock_guard lock(m_mutex); // the stage is in wait(), or has not looked yet
		}
		m_wake.notify_one();
	}
	void Loop(const char* name) {
		t_on_stage = m_records;
		t_on_ahead = !m_records;
		pthread_setname_np(name);
		pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#if defined(KEEL_GPU)
		(void)Keel::Threads::ApplyRole(Keel::Threads::Role::Recorder2, nullptr); // KEEL_QOS_ROLES=1 only
#endif
		Qos::RegisterThread(name); // NPS5_PSM_QOS_RT=1 with NPS5_QOS_GPU=rt only
		uint64_t   tail = 0;
		const auto work = [&] { return m_head.load(std::memory_order_acquire) != tail; };
		for (;;) {
			// Keep the same publication/stop handshake, but park sooner between bursts.
			const uint32_t spins = m_park ? 512u : 6000u;
			for (uint32_t i = 0; i < spins && !work(); i++) {
				Relax();
			}
			if (!work()) {
				std::unique_lock lock(m_mutex);
				m_parked.store(true, std::memory_order_seq_cst);
				while (m_head.load(std::memory_order_seq_cst) == tail) {
					if (m_stop.load(std::memory_order_seq_cst)) {
						return;
					}
					parks.fetch_add(1, std::memory_order_relaxed);
					m_wake.wait(lock);
				}
				m_parked.store(false, std::memory_order_relaxed);
			}
			m_run(m_context, static_cast<uint32_t>(tail) & m_mask);
			tail++;
			if (m_park) {
				m_tail.store(tail, std::memory_order_seq_cst);
				if (m_wait_for.load(std::memory_order_seq_cst) == tail) {
					m_tail.notify_one();
				}
			} else {
				m_tail.store(tail, std::memory_order_release);
			}
		}
	}

	inline static thread_local bool t_on_stage = false, t_on_ahead = false, t_producer = false;

	const uint64_t          m_mask;
	const Run               m_run;
	void* const             m_context;
	const bool              m_records;
	const bool              m_park;
	alignas(128) std::atomic<uint64_t> m_head {0}; // published
	std::atomic<uint64_t>   m_wait_for {0};
	uint64_t                m_seen = 0;            // the producer's last look at m_tail
	alignas(128) std::atomic<uint64_t> m_tail {0}; // run
	alignas(128) std::atomic<bool> m_parked {false};
	std::atomic<bool>       m_stop {false};
	std::mutex              m_mutex;
	std::condition_variable m_wake;
	std::thread             m_thread; // last: it uses the rest
};

// Where the shaders of queued draws have stored to so far. One thread adds, any asks.
class StoredRanges {
public:
	static constexpr uint32_t Most   = 256;    // ranges; with more: everywhere
	static constexpr uint64_t Lately = 100000; // draws

	// [lo, hi)
	void Add(uint64_t lo, uint64_t hi) noexcept {
		const auto n = m_count.load(std::memory_order_relaxed);
		for (uint32_t i = 0; i < n && i < Most; i++) {
			if (m_ranges[i].first <= lo && hi <= m_ranges[i].second) {
				return;
			}
		}
		if (n < Most) {
			m_ranges[n] = {lo, hi};
		}
		if (n <= Most) {
			m_count.store(n + 1u, std::memory_order_release);
		}
	}
	// The draw with this number (they count up) stores nobody knows where: for a while, anything may.
	void AddUnknown(uint64_t draw) noexcept { m_unknown.store(draw + 1u, std::memory_order_release); }
	// Whether a draw before the one with this number may store to [lo, hi), as far as that is known.
	[[nodiscard]] bool May(uint64_t lo, uint64_t hi, uint64_t draw) const noexcept {
		const auto unknown = m_unknown.load(std::memory_order_acquire);
		const auto n       = m_count.load(std::memory_order_acquire);
		if (n > Most || (unknown != 0 && draw < unknown + Lately)) {
			return true;
		}
		for (uint32_t i = 0; i < n; i++) {
			if (lo < m_ranges[i].second && m_ranges[i].first < hi) {
				return true;
			}
		}
		return false;
	}
	[[nodiscard]] uint32_t Count() const noexcept { return m_count.load(std::memory_order_relaxed); }

private:
	std::array<std::pair<uint64_t, uint64_t>, Most> m_ranges {}; // an entry is written once, before it is counted
	std::atomic<uint32_t>                           m_count {0};
	std::atomic<uint64_t>                           m_unknown {0};
};

// --- who may touch the renderer ---------------------------------------------------------------------
// NPS5_PSM_OWNER_CHECK=1 (2: and abort): what only the owner may do says so when the producer does it while
// something it published may still run. That is a race whether or not the two threads met in it, so a
// test needs no luck to find one (and no ThreadSanitizer, which the guest's addresses keep out).
struct OwnerCheck {
	std::atomic<const StageQueue*> queue {nullptr}; // null: off
	std::atomic<const StageQueue*> ahead {nullptr}; // the thread that prepares for it, if any
	std::atomic<bool>              fatal {false};
	std::atomic<uint64_t>          found {0};
};
inline OwnerCheck g_owner_check;

inline void CheckOwner(const char* what) noexcept {
	const auto* queue = g_owner_check.queue.load(std::memory_order_relaxed);
	if (queue == nullptr || StageQueue::OnStage() || !StageQueue::OnProducer()) [[likely]] {
		return;
	}
	const auto* ahead = g_owner_check.ahead.load(std::memory_order_relaxed);
	if (!queue->Busy() && (ahead == nullptr || StageQueue::OnAhead() || !ahead->Busy())) {
		return;
	}
	const auto found = g_owner_check.found.fetch_add(1, std::memory_order_relaxed);
	if (found < 32 || found % 10000u == 0) {
		std::fprintf(stderr, "[psm] owner check: RACE, %s beside the draw stage (%llu so far)\n", what,
		             static_cast<unsigned long long>(found + 1));
	}
	if (g_owner_check.fatal.load(std::memory_order_relaxed)) {
		std::abort();
	}
}

// --- the draw stage (psm_draw.mm) ------------------------------------------------------------------
// NPS5_PSM_THREADS=1 (default 0): the CP thread parses packets and finds a draw's programs and
// resources (about half of a draw's time); a second thread binds and records it. The second thread
// owns everything else of the renderer while draws are queued; every other piece of work of the CP
// thread first waits until it is done (DrainDraws). See DrawPacket for who calls it.
// =3: the CP thread finds a draw's targets and inputs, from its registers; a third thread its programs and resources, for
// the second. It never waits for the GPU and records nothing: a draw that would have it do so is left to the second as a
// whole.

// The CP thread, before anything that is not a direct draw: returns once every queued draw is
// recorded. Nothing on any other thread (the stage itself records as the CP thread would).
void DrainDraws() noexcept;
// The command processor, before each operation it executes on this thread (CommandProcessor::
// ExecuteOp: all its front ends come through there; a direct one also calls it before each packet).
// fence: DrawPacketKeeps for a direct draw or what touches nothing of the renderer; anything else
// (its kind, for the log) drains. Draws are only queued on a thread that calls this.
inline constexpr uint32_t DrawPacketKeeps = 0xffu;
inline constexpr uint32_t DrawPacketLabel = 93u; // an end-of-pipe label
void DrawPacket(uint32_t fence) noexcept;
// How often the CP thread waited for the third before it read memory (tests).
[[nodiscard]] uint64_t CountPrepareWaits() noexcept;
// DrainDraws, unless labels do not need it (NPS5_PSM_THREADS=2).
void DrainDrawsForLabel() noexcept;
// The CP thread: a guest barrier (Sync::BarrierKind) behind the queued draws: it goes with the next
// one, or runs as soon as they are drained.
void DrawBarrier(uint32_t kind) noexcept;

// NPS5_PSM_QUEUE_INDIRECT=1 (off): pure eligibility and args-span helpers for queueing GPU-read indirect
// draws on the draw stage (psm_draw.mm Queueable; unit-tested without Metal).
inline constexpr uint32_t kMaxQueuedIndirectCount = 4096u;

[[nodiscard]] inline uint64_t IndirectArgsSpan(bool indexed, uint32_t max_count, uint32_t stride) noexcept {
	const uint64_t record = indexed ? 20u : 16u;
	if (max_count <= 1u) {
		return record;
	}
	return uint64_t {max_count - 1u} * stride + record;
}

[[nodiscard]] inline uint64_t ClampedIndirectArgsSpan(uint64_t args_addr, bool indexed, uint32_t max_count,
                                                      uint32_t stride) noexcept {
	if (args_addr == 0 || max_count == 0 || max_count > kMaxQueuedIndirectCount) {
		return 0;
	}
	const uint64_t span = IndirectArgsSpan(indexed, max_count, stride);
	const uint64_t room = UINT64_MAX - args_addr;
	return span > room ? room : span;
}

[[nodiscard]] inline bool IndirectArgsQueueable(bool enabled, bool native_indirect, bool is_indirect,
                                                uint64_t args_addr, uint64_t count_addr, uint32_t max_count,
                                                uint64_t gpu_instance_address, bool records_on,
                                                bool records_known) noexcept {
	if (!enabled || !native_indirect || !is_indirect) {
		return false;
	}
	if (args_addr == 0 || count_addr != 0 || max_count == 0 || max_count > kMaxQueuedIndirectCount ||
	    gpu_instance_address != 0) {
		return false;
	}
	if (records_on && !records_known) {
		return false;
	}
	return true;
}

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_STAGE_H_
