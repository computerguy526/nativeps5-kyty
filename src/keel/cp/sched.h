// SPDX-License-Identifier: GPL-2.0-only
// Owner: part sched. The scheduler of keel_cp: 57 queues, admission, the frame fence, FrameEnd (bounded / frame-done rule), slices,
// run-on, service commands, and the two threads (parser and recorder). Behaviour follows Kyty's GuestGpu (graphicsRun.cpp, the live
// configuration of design 1.2) one to one; see the notes at each function. It knows nothing of PM4: what a slice does is the
// Executor's (the lead glues back.h into it), what the parser does is the ParserFn's (front.h).
//
// Locks: submit_lock (UnfairLock, the game's Submit/FrameEnd; priority donating) -> queue lock (UnfairLock, the recorder's) -> the
// parser's intake lock (leaf). Waiting is by Signal (parking word), never a condition variable.
#ifndef KEEL_CP_SCHED_H_
#define KEEL_CP_SCHED_H_

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

#include "keel/cp/cp_threads.h"
#include "keel/cp/opring.h"
#include "keel/cp/ops.h"
#include "keel/cp/park.h"

namespace Keel::Cp::sched {

inline constexpr uint32_t kComputeBase   = 0x20;
inline constexpr uint32_t kComputeQueues = 56; // 7 pipes x 8
inline constexpr uint32_t kQueueCount    = 1 + kComputeQueues;
inline constexpr uint32_t kBadQueue      = UINT32_MAX;
// Queue id (0 or 0x20..0x57) -> index 0..56, or kBadQueue.
[[nodiscard]] constexpr uint32_t QueueIndex(uint32_t queue_id) noexcept {
	if (queue_id == 0) return 0;
	if (queue_id >= kComputeBase && queue_id < kComputeBase + kComputeQueues) return 1 + (queue_id - kComputeBase);
	return kBadQueue;
}

enum class Kind : uint8_t { Graphics, Compute, FlipPreparation };

// One admitted submission. The addresses are the guest's command buffers (borrowed until it completes); the scheduler does not read them.
struct Submission {
	Kind     kind        = Kind::Graphics;
	uint32_t queue       = 0;       // index 0..56
	uint32_t queue_id    = 0;       // as the game gave it
	uint64_t addr        = 0;       // draw / compute command buffer
	uint64_t addr2       = 0;       // constant-engine buffer (graphics)
	uint32_t dwords      = 0, dwords2 = 0;
	uint32_t flags       = 0;       // opaque, passed through
	uint64_t request_id  = 0;       // flip preparation
	uint64_t flip_watermark = UINT64_MAX; // KYTY_FLIP_WATERMARK: next flip request id at admission (Executor::next_flip_request)
	bool     reset_processor = false; // first graphics submission after a FrameEnd
	// scheduler state
	uint64_t sequence    = 0;       // admission order
	uint64_t frame_fence = 0;       // last sequence admitted before the latest FrameEnd (0: none)
	uint64_t fence_hold_ns = 0;
	bool     started = false, blocked = false, slice_progress = false;
	bool     handoff = false;       // the recorder parses this one itself (constant engine): the executor's flag
};

enum class SliceEnd : uint8_t { Complete, Yielded, Blocked };
struct SliceResult {
	SliceEnd end      = SliceEnd::Complete;
	bool     progress = false; // the slice advanced something (a blocked queue's retry is useful again)
	uint64_t tick     = 0;     // Complete + frame-done mode: the GPU tick the submission ends in (0: none)
};

// What the recorder calls (all on the recorder thread unless noted). Only run_slice is required.
struct Executor {
	void* ctx = nullptr;
	SliceResult (*run_slice)(void* ctx, Submission& s)             = nullptr; // GuestGpu::Process
	void (*before_pick)(void* ctx)                                 = nullptr; // DrainQueuedDraws before every pick
	bool (*flush_held)(void* ctx)                                  = nullptr; // FlushHeld
	void (*release_held)(void* ctx)                                = nullptr; // ReleaseHeldFlush
	bool (*carry_pending)(void* ctx)                               = nullptr; // CarryPending
	void (*flush_carry)(void* ctx)                                 = nullptr; // FlushCarry
	void (*after_service)(void* ctx)                               = nullptr; // SyncEpoch::Advance and the like
	void (*on_recorder_start)(void* ctx)                           = nullptr; // thread-local state (profiler, limiter, live switches)
	void (*on_recorder_exit)(void* ctx)                            = nullptr; // BufferWait, DrainPriorityOperations
	void (*wait_frame_done)(void* ctx, uint64_t tick)              = nullptr; // FrameEnd: Psm::Sync::WaitFrameDone (any thread)
	void (*pace_frame_start)(void* ctx)                            = nullptr; // FrameEnd: VideoOut::PaceFrameStart (any thread)
	uint64_t (*next_flip_request)(void* ctx)                       = nullptr; // admission: flip watermark source
	uint64_t (*now_ns)(void* ctx)                                  = nullptr; // tests: a fake clock for the fence timeout
};

// The parser stage: called on keel:cp-parse for each queue-0 submission in admission order. Returns false when stopping.
using ParserFn = bool (*)(void* ctx, const Submission& s);

enum class DoneMode : uint8_t { Idle, Bounded };

struct Config {
	bool     frame_fence        = true;        // KYTY_FRAME_FENCE
	DoneMode done_mode          = DoneMode::Bounded; // KYTY_AGC_DONE_MODE
	bool     wakeups            = true;        // KYTY_CP_WAKEUPS
	uint64_t blocked_spin_ns    = 50'000;      // KYTY_CP_BLOCKED_SPIN_US
	uint64_t fence_timeout_ns   = 2'000'000'000; // a front held this long runs anyway (logged once, never fatal)
	uint64_t sync_spin_ns       = 0;           // KYTY_SYNC_COMMAND_SPIN_US
	bool     fence_trip         = false;       // KEEL_CP_FENCE_TRIP: fence_trip_count timeouts within fence_trip_window_ns turn the frame fence off
	uint32_t fence_trip_count   = 3;
	uint64_t fence_trip_window_ns = 10'000'000'000;
	uint64_t blocked_wait_ms    = 1000;        // sleep when every queue waits and the spin is over (100 with wakeups off)
	uint64_t blocked_wait_us    = 0;           // nonzero (KEEL_CP_WAKE_PARITY: 1000): the same sleep in MICROseconds as Kyty's WaitFor(1000), wakeups off: a tenth (Kyty 100 us); 0 = blocked_wait_ms
	uint64_t shutdown_grace_ns  = 2'000'000'000; // Stop(): queues that make no progress for this long are abandoned
	bool     parser_thread      = true;        // KYTY_CP_SEQ
	RingConfig ring;                           // the parser's op ring (+ KYTY_CP_SEQ_SPIN_US, _WAKE)
	uint32_t snapshots          = 64;          // KYTY_CP_SEQ_SNAPSHOTS (the ring's consumer side is back's; kept here for stats)
	uint64_t parser_intake_spin_ns = 0;
};
// Words of the live profiles -> Config (getenv by default); sched owns: KYTY_FRAME_FENCE, KYTY_AGC_DONE_MODE, KYTY_CP_WAKEUPS,
// KYTY_CP_BLOCKED_SPIN_US, KYTY_SYNC_COMMAND_SPIN_US, KYTY_CP_SEQ, KYTY_CP_SEQ_RING_KB, KYTY_CP_SEQ_SPIN_US, KYTY_CP_SEQ_RESOLVER_SPIN_US,
// KYTY_CP_SEQ_WAKE, KYTY_CP_SEQ_SNAPSHOTS, KEEL_CP_PARK, KEEL_SIGNPOSTS.
using EnvGetter = const char* (*)(const char*);
[[nodiscard]] Config ConfigFromEnv(EnvGetter get = nullptr) noexcept;

// psm's run-on rule (NPS5_PSM_RUN_ON): after `Most` times in a row without anything done the thread sleeps once. Pure.
class RunOnGate {
public:
	static constexpr uint32_t Most = 16;
	[[nodiscard]] bool GoesOn(bool can_run, uint64_t progress) noexcept {
		if (progress != m_progress || !can_run) { m_progress = progress; m_asked = 0; }
		if (!can_run) return false;
		if (m_asked >= Most) { m_asked = 0; return false; }
		m_asked++;
		return true;
	}
private:
	uint64_t m_progress = 0;
	uint32_t m_asked    = 0;
};

struct Stats { // relaxed counters, any thread may read
	std::atomic<uint64_t> submitted {0}, completed {0}, slices {0}, slice_blocked {0}, slice_yield {0}, fence_holds {0},
	    fence_timeouts {0}, fence_trips {0}, service_cmds {0}, done_waits {0}, blocked_spins {0}, blocked_sleeps {0}, progress_wakeups {0},
	    abandoned {0}, post_inline {0}, bad_queue {0}, idle_waits {0}, frame_done_waits {0};
};

// Snapshot of one non-empty queue head (and next queued submission if any) for KEEL_CP_WAIT_TRACE ReportStuck dump.
struct QueueHeadSnapshot {
	uint32_t queue = 0;
	uint32_t queue_id = 0;
	uint32_t depth = 0;
	uint64_t sequence = 0;
	uint64_t addr = 0;
	uint32_t dwords = 0;
	uint64_t frame_fence = 0;
	bool     started = false;
	bool     blocked = false;
	bool     active = false;
	uint64_t next_sequence = 0;
	uint64_t next_addr = 0;
	uint32_t next_dwords = 0;
};

// The pure rule: does a front started at admission with `frame_fence` pass? `oldest` = smallest in-flight sequence (0: none).
[[nodiscard]] constexpr bool FenceOpen(uint64_t frame_fence, bool started, uint64_t oldest_in_flight, bool timed_out) noexcept {
	return frame_fence == 0 || started || oldest_in_flight == 0 || oldest_in_flight > frame_fence || timed_out;
}

class Scheduler {
public:
	Scheduler(const Executor& exec, const Config& cfg);
	~Scheduler();
	Scheduler(const Scheduler&) = delete;
	Scheduler& operator=(const Scheduler&) = delete;

	// Starts the recorder thread (and the parser thread when cfg.parser_thread and `parser` is set). False: a thread failed.
	bool Start(ParserFn parser = nullptr, void* parser_ctx = nullptr);
	// Refuses new work, lets the recorder finish what is admitted (queues that make no progress for shutdown_grace_ns are
	// abandoned and counted), joins both threads. Safe to call twice.
	void Stop();

	// ---- any guest thread (cp.h Submit / SubmitFlipPreparation / FrameEnd) ----
	// Returns the admission sequence, 0 when nothing was admitted (empty buffer, bad queue, not accepting).
	uint64_t Submit(uint32_t queue_id, uint64_t addr, uint32_t dwords, uint32_t flags, uint64_t addr2 = 0, uint32_t dwords2 = 0);
	uint64_t SubmitFlipPreparation(uint64_t request_id);
	void     FrameEnd();
	[[nodiscard]] int FrameNumber() const noexcept { return m_done_num.load(std::memory_order_relaxed); }

	// ---- service commands: run on the recorder between submissions' slices, in order ----
	void Post(void (*fn)(void*), void* arg);
	void PostSync(void (*fn)(void*), void* arg);
	bool TryPost(void (*fn)(void*), void* arg);
	// A blocked queue may be able to go on (a label write, a tick completion, a service command).
	void NotifyProgress();
	[[nodiscard]] static bool IsRecordingThread() noexcept;
	// Recorder thread: can it do anything but wait? `progress` changes with everything done.
	[[nodiscard]] bool CanGoOn(uint64_t* progress);
	[[nodiscard]] bool HasRunnableComputeWork();
	[[nodiscard]] bool Stopping();

	[[nodiscard]] OpRing* Ring() noexcept { return m_ring.get(); } // null without a parser thread
	[[nodiscard]] Stats& GetStats() noexcept { return m_stats; }
	[[nodiscard]] const Config& GetConfig() const noexcept { return m_cfg; }
	int FormatStats(char* out, int size) const;
	// KEEL_CP_WAIT_TRACE: snapshot all non-empty queue heads (including the active executing submission).
	size_t SnapshotQueueHeads(QueueHeadSnapshot* out, size_t max_out, uint64_t* oldest_inflight = nullptr);

private:
	struct Sync { std::atomic<uint32_t> state {0}; };
	struct Command { void (*fn)(void*) = nullptr; void* arg = nullptr; Sync* sync = nullptr; };

	void     Enqueue(Submission s);
	void     RecorderMain();
	void     ParserMain();
	void     RunCommand(const Command& c);
	void     WaitForIdle();
	bool     FencePassedLocked(const Submission& s) const;
	uint64_t Now() const { return m_exec.now_ns != nullptr ? m_exec.now_ns(m_exec.ctx) : NowNs(); }
	void     PushCommand(const Command& c);
	void     AbandonAllLocked();

	Executor m_exec;
	Config   m_cfg;
	Stats    m_stats;
	ParserFn m_parser     = nullptr;
	void*    m_parser_ctx = nullptr;

	UnfairLock m_submit_lock;
	UnfairLock m_lock; // queues, commands, in-flight, ticks, flags below marked (L)
	Signal     m_work, m_idle, m_done_progress;

	std::array<std::deque<Submission>, kQueueCount> m_queues; // (L)
	std::deque<Command>      m_commands;                       // (L)
	std::atomic<uint32_t>    m_pending_commands {0};
	std::vector<uint64_t>    m_in_flight;                      // (L) sorted admission sequences not yet completed
	std::vector<std::pair<uint64_t, uint64_t>> m_consumed_ticks; // (L) sorted by sequence: the GPU tick each consumed submission ends in
	uint64_t m_next_sequence = 1;                              // (L)
	uint64_t m_done_boundary = 0;                              // (L)
	uint32_t m_done_waiters  = 0;                              // (L)
	uint32_t m_next_queue    = 0;                              // recorder
	uint32_t m_submission_count = 0;                           // (L)
	uint64_t m_progress      = 0;                              // recorder writes, CanGoOn reads (recorder)
	bool     m_processing = false, m_accepting = true, m_stopping = false; // (L)
	Submission m_active_sub {};                                            // (L) valid when m_has_active (KEEL_CP_WAIT_TRACE)
	bool       m_has_active = false;                                       // (L)
	std::atomic<bool> m_has_blocked {false};
	std::atomic<uint64_t> m_notify_epoch {0}; // NotifyProgress calls: a slice that saw one arrive while it ran is retried, not parked
	bool     m_graphics_done = true;                           // (submit lock)
	std::atomic<int> m_done_num {0};
	bool     m_stopped = false;
	std::atomic<bool> m_fence_logged {false};
	std::atomic<bool> m_fence_tripped {false}; // KEEL_CP_FENCE_TRIP: the fence is off for the session
	uint64_t m_fence_times[8] {};              // recent timeout times (ns), under m_lock
	uint32_t m_fence_n = 0;
	uint64_t m_last_admitted = 0; // (submit lock)

	std::unique_ptr<OpRing>  m_ring;
	std::unique_ptr<Intake<Submission>> m_intake;
	CpThread m_recorder, m_parser_thread;
	std::atomic<bool> m_recorder_running {false};
	std::atomic<bool> m_recorder_exited {false};
	friend struct SchedAccess;
};

[[nodiscard]] int StubVersion() noexcept;

} // namespace Keel::Cp::sched

#endif // KEEL_CP_SCHED_H_
