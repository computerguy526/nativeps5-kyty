// SPDX-License-Identifier: GPL-2.0-only
// Owner: part sched. See sched.h. Each function names the GuestGpu (graphicsRun.cpp) function it follows.
#include "keel/cp/sched.h"
#include "keel/stall.h"
#include "keel/cp/stats.h"
#include "keel/cp/waits.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace Keel::Cp::sched {

namespace {
thread_local bool t_recorder = false;

const char* Env(EnvGetter get, const char* name) { return get != nullptr ? get(name) : std::getenv(name); }
uint64_t EnvU(EnvGetter get, const char* name, uint64_t def, uint64_t lo, uint64_t hi) {
	const char* v = Env(get, name);
	if (v == nullptr || *v == '\0') return def;
	const uint64_t x = std::strtoull(v, nullptr, 10);
	return x < lo ? lo : (x > hi ? hi : x);
}
bool EnvOff(EnvGetter get, const char* name) { const char* v = Env(get, name); return v != nullptr && std::strcmp(v, "0") == 0; }
} // namespace

Config ConfigFromEnv(EnvGetter get) noexcept {
	Config c;
	c.frame_fence       = !EnvOff(get, "KYTY_FRAME_FENCE");
	const char* done    = Env(get, "KYTY_AGC_DONE_MODE");
	c.done_mode         = (done != nullptr && std::strcmp(done, "idle") == 0) ? DoneMode::Idle : DoneMode::Bounded;
	c.wakeups           = !EnvOff(get, "KYTY_CP_WAKEUPS");
	c.blocked_spin_ns   = EnvU(get, "KYTY_CP_BLOCKED_SPIN_US", 50, 0, 10000) * 1000u;
	c.sync_spin_ns      = EnvU(get, "KYTY_SYNC_COMMAND_SPIN_US", 0, 0, 10000) * 1000u;
	const char* seq     = Env(get, "KYTY_CP_SEQ");
	c.parser_thread     = seq != nullptr && std::strcmp(seq, "1") == 0;
	c.ring.capacity_bytes   = static_cast<uint32_t>(EnvU(get, "KYTY_CP_SEQ_RING_KB", 1024, 64, 1048576)) * 1024u;
	c.ring.producer_spin_ns = EnvU(get, "KYTY_CP_SEQ_SPIN_US", 200, 0, 1000000) * 1000u;
	c.ring.consumer_spin_ns = EnvU(get, "KYTY_CP_SEQ_RESOLVER_SPIN_US", 50, 0, 1000000) * 1000u;
	c.snapshots             = static_cast<uint32_t>(EnvU(get, "KYTY_CP_SEQ_SNAPSHOTS", 64, 4, 4096));
	c.ring.snapshot_wake    = static_cast<uint32_t>(std::min<uint64_t>(EnvU(get, "KYTY_CP_SEQ_WAKE", 0, 0, 4096), c.snapshots));
	return c;
}

Scheduler::Scheduler(const Executor& exec, const Config& cfg): m_exec(exec), m_cfg(cfg) {}

Scheduler::~Scheduler() { Stop(); }

bool Scheduler::Start(ParserFn parser, void* parser_ctx) {
	if (m_recorder.Joinable()) return false;
	if (m_cfg.parser_thread && parser != nullptr) {
		m_parser     = parser;
		m_parser_ctx = parser_ctx;
		m_ring       = std::make_unique<OpRing>(m_cfg.ring);
		m_intake     = std::make_unique<Intake<Submission>>();
		if (!m_parser_thread.Start(Keel::Threads::Role::Parser, "keel:cp-parse", [](void* p) { static_cast<Scheduler*>(p)->ParserMain(); }, this)) {
			return false;
		}
	}
	m_recorder_running.store(true);
	return m_recorder.Start(Keel::Threads::Role::Recorder1, "keel:cp-rec", [](void* p) { static_cast<Scheduler*>(p)->RecorderMain(); }, this, 16384);
}

void Scheduler::Stop() {
	if (m_stopped) return;
	m_stopped = true;
	{
		LockGuard g(m_lock);
		m_accepting = false;
		m_stopping  = true;
	}
	m_work.Notify();
	m_done_progress.Notify();
	m_idle.Notify();
	m_recorder.Join();
	if (m_ring) m_ring->Stop();
	if (m_intake) m_intake->Stop();
	m_parser_thread.Join();
}

bool Scheduler::Stopping() { LockGuard g(m_lock); return m_stopping; }
bool Scheduler::IsRecordingThread() noexcept { return t_recorder; }

// ---- admission (GuestGpu::Submit*, Enqueue) --------------------------------------------------------------------------------
uint64_t Scheduler::Submit(uint32_t queue_id, uint64_t addr, uint32_t dwords, uint32_t flags, uint64_t addr2, uint32_t dwords2) {
	const uint32_t index = QueueIndex(queue_id);
	if (index == kBadQueue) { m_stats.bad_queue.fetch_add(1, std::memory_order_relaxed); return 0; }
	if (dwords == 0) return 0; // Kyty: an empty command buffer is not a submission
	LockGuard g(m_submit_lock);
	Submission s;
	s.kind     = index == 0 ? Kind::Graphics : Kind::Compute;
	s.queue    = index;
	s.queue_id = queue_id;
	s.addr = addr; s.dwords = dwords; s.flags = flags; s.addr2 = addr2; s.dwords2 = dwords2;
	if (index == 0) {
		s.reset_processor = m_graphics_done;
		if (m_exec.next_flip_request != nullptr) s.flip_watermark = m_exec.next_flip_request(m_exec.ctx);
		m_graphics_done = false;
	}
	SignpostEvent(Sp::Label, 0, 0); // no-op unless signposts are on; the submission interval is the executor's
	Enqueue(s);
	return m_last_admitted;
}

uint64_t Scheduler::SubmitFlipPreparation(uint64_t request_id) {
	LockGuard g(m_submit_lock);
	Submission s;
	s.kind = Kind::FlipPreparation; s.queue = 0; s.queue_id = 0; s.request_id = request_id;
	s.reset_processor = m_graphics_done;
	m_graphics_done   = false;
	Enqueue(s);
	return m_last_admitted;
}

void Scheduler::Enqueue(Submission s) {
	{
		LockGuard g(m_lock);
		if (!m_accepting) { m_last_admitted = 0; return; }
		s.sequence    = m_next_sequence++;
		s.frame_fence = m_cfg.frame_fence ? m_done_boundary : 0;
		m_in_flight.push_back(s.sequence); // sequences grow: stays sorted
		if (m_intake != nullptr && s.queue == 0) {
			m_intake->Push(s); // admission order is the parser's order and the recorder's queue-0 order
		}
		m_last_admitted = s.sequence;
		m_queues[s.queue].push_back(s);
		m_submission_count++;
		m_stats.submitted.fetch_add(1, std::memory_order_relaxed);
	}
	m_work.Notify();
}

// ---- frame end (GuestGpu::Done) ----------------------------------------------------------------------------------------------
void Scheduler::WaitForIdle() {
	m_lock.Lock();
	while (m_processing || !m_commands.empty() || m_submission_count != 0) {
		m_stats.idle_waits.fetch_add(1, std::memory_order_relaxed);
		const uint32_t obs = m_idle.BeginPark();
		m_lock.Unlock();
		(void)ParkWait(m_idle.Word(), obs, 0);
		m_idle.EndPark();
		m_lock.Lock();
	}
	m_lock.Unlock();
}

void Scheduler::FrameEnd() {
	if (m_cfg.done_mode == DoneMode::Idle) {
		// The old rule: hold the submission lock until the recorder consumed everything (serialises the game with the CP).
		LockGuard g(m_submit_lock);
		if (!IsRecordingThread()) {
			SignpostScope sp(Sp::Wait, 1, 0);
			WaitForIdle();
		}
		m_graphics_done = true;
		m_done_num.fetch_add(1);
		return;
	}
	uint64_t target = 0;
	{
		// Admission order defines the frame boundary: every later graphics submission resets the processor first.
		LockGuard g(m_submit_lock);
		m_graphics_done = true;
		m_done_num.fetch_add(1);
		LockGuard q(m_lock);
		target          = m_done_boundary;
		m_done_boundary = m_next_sequence - 1;
	}
	if (IsRecordingThread() || target == 0) return;
	SignpostScope sp(Sp::Frame, static_cast<uint64_t>(m_done_num.load()), target);
	uint64_t gpu_tick = 0;
	m_lock.Lock();
	const auto prefix_done = [&] { return m_stopping || m_in_flight.empty() || m_in_flight.front() > target; };
	if (!prefix_done()) {
		m_stats.done_waits.fetch_add(1, std::memory_order_relaxed);
		++m_done_waiters;
		Stall::Scope waiting(Stall::Site::FrameDone, target);
		while (!prefix_done()) {
			const uint32_t obs = m_done_progress.BeginPark();
			m_lock.Unlock();
			(void)ParkWait(m_done_progress.Word(), obs, 0);
			m_done_progress.EndPark();
			m_lock.Lock();
		}
		--m_done_waiters;
	}
	auto it = m_consumed_ticks.begin();
	for (; it != m_consumed_ticks.end() && it->first <= target; ++it) gpu_tick = std::max(gpu_tick, it->second);
	m_consumed_ticks.erase(m_consumed_ticks.begin(), it);
	m_lock.Unlock();
	if (gpu_tick != 0 && m_exec.wait_frame_done != nullptr) {
		m_stats.frame_done_waits.fetch_add(1, std::memory_order_relaxed);
		m_exec.wait_frame_done(m_exec.ctx, gpu_tick);
	}
	if (m_exec.pace_frame_start != nullptr) m_exec.pace_frame_start(m_exec.ctx);
}

// ---- service commands (SendCommand, SendCommandSync, TrySendCommand, ProcessCommands) ------------------------------------
void Scheduler::PushCommand(const Command& c) { // (L)
	m_commands.push_back(c);
	m_pending_commands.fetch_add(1, std::memory_order_release);
}

void Scheduler::RunCommand(const Command& c) {
	c.fn(c.arg);
	if (c.sync != nullptr) {
		// States: 0 running, 1 done, 2 the caller sleeps. A wake on an address the caller already left is harmless.
		if (c.sync->state.exchange(1, std::memory_order_seq_cst) == 2) ParkWake(c.sync->state, true);
	}
}

void Scheduler::Post(void (*fn)(void*), void* arg) {
	if (IsRecordingThread()) { fn(arg); return; }
	{
		LockGuard g(m_lock);
		if (m_accepting) { PushCommand({fn, arg, nullptr}); goto wake; }
	}
	m_stats.post_inline.fetch_add(1, std::memory_order_relaxed); // after Stop: no recorder is left to race with
	fn(arg);
	return;
wake:
	m_work.Notify();
}

bool Scheduler::TryPost(void (*fn)(void*), void* arg) {
	{
		LockGuard g(m_lock);
		if (!m_accepting) return false;
		PushCommand({fn, arg, nullptr});
	}
	m_work.Notify();
	return true;
}

void Scheduler::PostSync(void (*fn)(void*), void* arg) {
	if (IsRecordingThread()) { fn(arg); return; }
	Sync sync;
	{
		LockGuard g(m_lock);
		if (!m_accepting) {
			m_stats.post_inline.fetch_add(1, std::memory_order_relaxed);
			fn(arg);
			return;
		}
		PushCommand({fn, arg, &sync});
	}
	m_work.Notify();
	SignpostScope sp(Sp::Wait, 2, 0);
	const uint64_t deadline = NowNs() + m_cfg.sync_spin_ns;
	for (uint32_t spins = 0; sync.state.load(std::memory_order_acquire) != 1; spins++) {
		if (m_cfg.sync_spin_ns == 0 || ((spins & 63u) == 63u && NowNs() >= deadline)) {
			uint32_t expected = 0;
			if (sync.state.compare_exchange_strong(expected, 2, std::memory_order_seq_cst)) {
				while (sync.state.load(std::memory_order_seq_cst) == 2) (void)ParkWait(sync.state, 2, 0);
			}
			break;
		}
		CpuRelax();
	}
	while (sync.state.load(std::memory_order_acquire) != 1) CpuRelax(); // the command is mid-flight: it finishes now
}

void Scheduler::NotifyProgress() {
	// The epoch first: a slice running now (its queue not yet marked blocked, so the exchange below finds nothing) sees it moved
	// and is retried instead of parking up to blocked_wait_ms on a wake that already happened.
	m_notify_epoch.fetch_add(1, std::memory_order_seq_cst);
	if (!m_has_blocked.exchange(false, std::memory_order_seq_cst)) return; // cheap when nothing is blocked
	m_stats.progress_wakeups.fetch_add(1, std::memory_order_relaxed);
	{
		LockGuard g(m_lock);
		for (auto& q : m_queues) if (!q.empty()) q.front().blocked = false;
	}
	m_work.Notify();
}

// ---- questions the recorder / psm asks ---------------------------------------------------------------------------------------
bool Scheduler::FencePassedLocked(const Submission& s) const {
	if (m_fence_tripped.load(std::memory_order_relaxed)) return true; // KEEL_CP_FENCE_TRIP
	const bool timed_out = s.fence_hold_ns != 0 && Now() - s.fence_hold_ns > m_cfg.fence_timeout_ns;
	return FenceOpen(s.frame_fence, s.started, m_in_flight.empty() ? 0 : m_in_flight.front(), timed_out);
}

bool Scheduler::HasRunnableComputeWork() {
	LockGuard g(m_lock);
	for (uint32_t i = 1; i < kQueueCount; i++) {
		if (!m_queues[i].empty() && !m_queues[i].front().blocked && FencePassedLocked(m_queues[i].front())) return true;
	}
	return false;
}

bool Scheduler::CanGoOn(uint64_t* progress) {
	if (progress != nullptr) *progress = m_progress;
	LockGuard g(m_lock);
	if (!m_commands.empty()) return true;
	for (const auto& q : m_queues) {
		if (!q.empty() && !q.front().blocked && FencePassedLocked(q.front())) return true;
	}
	return false;
}

void Scheduler::AbandonAllLocked() {
	for (auto& q : m_queues) {
		m_stats.abandoned.fetch_add(q.size(), std::memory_order_relaxed);
		q.clear();
	}
	m_in_flight.clear();
	m_submission_count = 0;
}

// ---- the parser thread -------------------------------------------------------------------------------------------------------
void Scheduler::ParserMain() {
	Submission s;
	while (m_intake->Pop(s, m_cfg.parser_intake_spin_ns)) {
		if (!m_parser(m_parser_ctx, s)) return; // stopping
	}
}

// ---- the recorder thread (GuestGpu::ThreadRun) -----------------------------------------------------------------------------
void Scheduler::RecorderMain() {
	t_recorder = true;
	if (m_exec.on_recorder_start != nullptr) m_exec.on_recorder_start(m_exec.ctx);
	uint64_t spin_deadline = 0; // 0: not spinning on blocked queues
	uint64_t stall_since   = 0; // shutdown: since when nothing could run
	for (;;) {
		Submission submission;
		Command    command;
		bool       has_command = false, has_submission = false, should_stop = false;
		if (m_exec.before_pick != nullptr) m_exec.before_pick(m_exec.ctx);
		m_lock.Lock();
		while (m_commands.empty() && m_submission_count == 0 && !m_stopping) {
			if (m_exec.flush_held != nullptr && m_exec.flush_held(m_exec.ctx)) { // nothing else would submit the held recording
				m_lock.Unlock(); m_exec.release_held(m_exec.ctx); m_lock.Lock(); continue;
			}
			if (m_exec.carry_pending != nullptr && m_exec.carry_pending(m_exec.ctx)) { // nothing will continue the carried instance
				m_lock.Unlock(); m_exec.flush_carry(m_exec.ctx); m_lock.Lock(); continue;
			}
			m_processing = false;
			m_idle.NotifyIfParked();
			const uint32_t obs = m_work.BeginPark();
			m_lock.Unlock();
			{
				stats::Timed tm(stats::Tm::Idle); // keeldrain diagnostics (KEEL_CP_STATS)
				SignpostScope sp(Sp::Wait, 0, 0);
				(void)ParkWait(m_work.Word(), obs, 0);
			}
			m_work.EndPark();
			m_lock.Lock();
		}
		if (m_stopping && m_commands.empty() && m_submission_count == 0) {
			m_processing = false;
			m_idle.NotifyIfParked();
			m_done_progress.NotifyIfParked();
			should_stop = true;
		} else if (!m_commands.empty()) {
			command = m_commands.front();
			m_commands.pop_front();
			m_pending_commands.fetch_sub(1, std::memory_order_acq_rel);
			m_processing = true;
			has_command  = true;
		} else {
			int  selected  = -1;
			bool fence_held = false;
			auto* tr = waits::ActiveWaitTrace();
			const uint64_t oldest_now = (tr != nullptr && !m_in_flight.empty()) ? m_in_flight.front() : 0;
			for (uint32_t offset = 0; offset < kQueueCount; offset++) {
				const uint32_t id = (m_next_queue + offset) % kQueueCount;
				auto&          q  = m_queues[id];
				if (q.empty() || q.front().blocked) continue;
				if (!FencePassedLocked(q.front())) {
					const bool first_hold = q.front().fence_hold_ns == 0;
					if (first_hold) q.front().fence_hold_ns = Now();
					if (tr != nullptr && first_hold) [[unlikely]] {
						waits::WaitTraceEntry e {};
						e.q = q.front().queue_id; e.sub = q.front().sequence;
						e.op = waits::WaitTraceOp::FenceHold;
						e.addr = q.front().addr; e.frame_fence = q.front().frame_fence;
						e.oldest_inflight = oldest_now;
						tr->Record(e);
					}
					fence_held = true;
					continue;
				}
				if (q.front().fence_hold_ns != 0 && Now() - q.front().fence_hold_ns > m_cfg.fence_timeout_ns) {
					m_stats.fence_timeouts.fetch_add(1, std::memory_order_relaxed);
					Stall::NoteFenceTimeout();
					if (tr != nullptr) [[unlikely]] {
						waits::WaitTraceEntry e {};
						e.q = q.front().queue_id; e.sub = q.front().sequence;
						e.op = waits::WaitTraceOp::FenceTimeout;
						e.addr = q.front().addr; e.frame_fence = q.front().frame_fence;
						e.oldest_inflight = oldest_now;
						tr->Record(e);
					}
					if (m_cfg.fence_trip && m_cfg.fence_trip_count >= 1 && m_cfg.fence_trip_count <= 8) {
						const uint64_t t = Now();
						m_fence_times[m_fence_n++ % 8] = t;
						uint32_t recent = 0;
						for (uint32_t i = 0; i < m_fence_n && i < 8; i++) if (t - m_fence_times[i] <= m_cfg.fence_trip_window_ns) recent++;
						if (recent >= m_cfg.fence_trip_count && !m_fence_tripped.exchange(true)) {
							m_stats.fence_trips.fetch_add(1, std::memory_order_relaxed);
							std::fprintf(stderr, "keel cp: FenceLoop: %u frame-fence timeouts within %llu s; the frame fence is off for the rest of the session (KEEL_CP_FENCE_TRIP)\n",
							             recent, static_cast<unsigned long long>(m_cfg.fence_trip_window_ns / 1'000'000'000ull));
						}
					}
					if (!m_fence_logged.exchange(true)) {
						std::fprintf(stderr, "keel cp: frame fence: queue %u waited over 2 s for the previous frame; running it anyway\n", id);
					}
				}
				selected = static_cast<int>(id);
				break;
			}
			if (fence_held && selected >= 0) m_stats.fence_holds.fetch_add(1, std::memory_order_relaxed);
			if (selected < 0 && m_exec.flush_held != nullptr && m_exec.flush_held(m_exec.ctx)) { // what every queue waits for may be held
				if (tr != nullptr) [[unlikely]] {
					waits::WaitTraceEntry e {};
					e.op = waits::WaitTraceOp::SchedReleaseHeld;
					e.held = 1; e.carry = (m_exec.carry_pending != nullptr && m_exec.carry_pending(m_exec.ctx)) ? 1u : 0u;
					e.oldest_inflight = oldest_now;
					tr->Record(e);
				}
				m_lock.Unlock(); m_exec.release_held(m_exec.ctx); m_lock.Lock(); m_lock.Unlock(); continue;
			}
			if (selected < 0 && m_exec.carry_pending != nullptr && m_exec.carry_pending(m_exec.ctx)) {
				if (tr != nullptr) [[unlikely]] {
					waits::WaitTraceEntry e {};
					e.op = waits::WaitTraceOp::SchedFlushCarry;
					e.held = 0; e.carry = 1;
					e.oldest_inflight = oldest_now;
					tr->Record(e);
				}
				m_lock.Unlock(); m_exec.flush_carry(m_exec.ctx); continue;
			}
			if (selected < 0) {
				// Every queue waits. Stop(): after shutdown_grace_ns without progress the rest is abandoned (Kyty would hang here).
				if (m_stopping) {
					const uint64_t now = Now();
					if (stall_since == 0) stall_since = now;
					if (now - stall_since > m_cfg.shutdown_grace_ns) {
						AbandonAllLocked();
						stall_since = 0;
						m_lock.Unlock();
						continue;
					}
				}
				m_processing = false;
				stats::Timed   park(stats::Tm::Park); // keeldrain diagnostics (KEEL_CP_STATS): every queue waits
				const uint64_t now = NowNs();
				const bool     stopping = m_stopping;
				uint64_t       sleep_ns = 0;
				if (!m_cfg.wakeups) {
					sleep_ns = m_cfg.blocked_wait_us != 0 ? m_cfg.blocked_wait_us * 100ull : 100ull * 1'000'000ull; // Kyty: 100 us
				} else {
					if (spin_deadline == 0) spin_deadline = now + m_cfg.blocked_spin_ns;
					if (now < spin_deadline) {
						m_stats.blocked_spins.fetch_add(1, std::memory_order_relaxed);
						m_lock.Unlock();
						std::this_thread::yield(); // Kyty parity: this retry loop yields (it is not a hot spin)
						m_lock.Lock();
					} else {
						m_stats.blocked_sleeps.fetch_add(1, std::memory_order_relaxed);
						sleep_ns = m_cfg.blocked_wait_us != 0 ? m_cfg.blocked_wait_us * 1'000ull : m_cfg.blocked_wait_ms * 1'000'000ull;
					}
				}
				if (sleep_ns != 0) {
					const uint32_t obs = m_work.BeginPark();
					m_lock.Unlock();
					{
						SignpostScope sp(Sp::Wait, 3, 0);
						Stall::Scope  parked(Stall::Site::Park, sleep_ns / 1000u);
						(void)ParkWait(m_work.Word(), obs, stopping ? std::min<uint64_t>(sleep_ns, 10'000'000ull) : sleep_ns);
					}
					m_work.EndPark();
					m_lock.Lock();
				}
				m_has_blocked.store(false, std::memory_order_release);
				for (auto& q : m_queues) if (!q.empty()) q.front().blocked = false;
				m_lock.Unlock();
				continue;
			}
			auto& q    = m_queues[static_cast<uint32_t>(selected)];
			submission = std::move(q.front());
			q.pop_front();
			m_submission_count--;
			m_next_queue   = (static_cast<uint32_t>(selected) + 1) % kQueueCount;
			m_processing   = true;
			has_submission = true;
			if (tr != nullptr) [[unlikely]] {
				m_active_sub = submission;
				m_has_active = true;
				auto& ctx = waits::CurrentWaitTraceContext();
				ctx.q = submission.queue_id; ctx.sub = submission.sequence; ctx.packet = 0;
				ctx.frame_fence = submission.frame_fence; ctx.oldest_inflight = oldest_now;
			}
		}
		m_lock.Unlock();

		if (should_stop) {
			if (m_exec.on_recorder_exit != nullptr) m_exec.on_recorder_exit(m_exec.ctx);
			t_recorder = false;
			m_recorder_exited.store(true);
			return;
		}
		if (has_command) {
			stall_since = 0;
			m_stats.service_cmds.fetch_add(1, std::memory_order_relaxed);
			RunCommand(command);
			if (m_exec.after_service != nullptr) m_exec.after_service(m_exec.ctx); // guest memory changed outside the stream
			spin_deadline = 0;
			m_progress++;
			LockGuard g(m_lock);
			m_processing = false;
			if (m_commands.empty() && m_submission_count == 0) m_idle.NotifyIfParked();
			continue;
		}

		SliceResult r;
		const uint64_t epoch = m_notify_epoch.load(std::memory_order_seq_cst);
		{
			SignpostScope sp(Sp::Slice, submission.queue, submission.sequence);
			m_stats.slices.fetch_add(1, std::memory_order_relaxed);
			r = m_exec.run_slice(m_exec.ctx, submission);
		}
		const bool complete = r.end == SliceEnd::Complete;
		if (complete || r.progress) {
			stall_since   = 0;
			spin_deadline = 0;
			m_progress++;
		}
		bool wake_done = false;
		m_lock.Lock();
		if (m_has_active) m_has_active = false;
		if (!complete) {
			submission.started = true;
			if (r.end == SliceEnd::Yielded) {
				m_stats.slice_yield.fetch_add(1, std::memory_order_relaxed);
			} else {
				m_stats.slice_blocked.fetch_add(1, std::memory_order_relaxed);
				m_has_blocked.store(true, std::memory_order_seq_cst);
				// A NotifyProgress during the slice (a label completed after the wait read its word) found no blocked queue to
				// wake: leave this one runnable so the next pick retries it.
				submission.blocked = m_notify_epoch.load(std::memory_order_seq_cst) == epoch;
				if (!submission.blocked) m_stats.progress_wakeups.fetch_add(1, std::memory_order_relaxed);
			}
			const uint32_t qi = submission.queue;
			m_queues[qi].push_front(std::move(submission));
			m_submission_count++;
		} else {
			for (auto& q : m_queues) if (!q.empty()) q.front().blocked = false;
			const auto pos = std::lower_bound(m_in_flight.begin(), m_in_flight.end(), submission.sequence);
			if (pos != m_in_flight.end() && *pos == submission.sequence) m_in_flight.erase(pos);
			if (r.tick != 0) {
				if (m_consumed_ticks.size() >= 4096) m_consumed_ticks.erase(m_consumed_ticks.begin()); // a game without suspend points
				const auto at = std::lower_bound(m_consumed_ticks.begin(), m_consumed_ticks.end(), std::make_pair(submission.sequence, uint64_t {0}));
				m_consumed_ticks.insert(at, {submission.sequence, r.tick});
			}
			m_stats.completed.fetch_add(1, std::memory_order_relaxed);
			wake_done = m_done_waiters != 0;
		}
		m_processing = false;
		const bool idle = m_commands.empty() && m_submission_count == 0;
		m_lock.Unlock();
		if (wake_done) m_done_progress.NotifyIfParked();
		if (idle) m_idle.NotifyIfParked();
	}
}

int Scheduler::FormatStats(char* out, int size) const {
	return std::snprintf(out, static_cast<size_t>(size),
	    "cp sched sub %llu done %llu slices %llu (blocked %llu yield %llu) fence_holds %llu svc %llu donewaits %llu progress_wakeups %llu abandoned %llu",
	    (unsigned long long)m_stats.submitted.load(), (unsigned long long)m_stats.completed.load(), (unsigned long long)m_stats.slices.load(),
	    (unsigned long long)m_stats.slice_blocked.load(), (unsigned long long)m_stats.slice_yield.load(), (unsigned long long)m_stats.fence_holds.load(),
	    (unsigned long long)m_stats.service_cmds.load(), (unsigned long long)m_stats.done_waits.load(),
	    (unsigned long long)m_stats.progress_wakeups.load(), (unsigned long long)m_stats.abandoned.load());
}

size_t Scheduler::SnapshotQueueHeads(QueueHeadSnapshot* out, size_t max_out, uint64_t* oldest_inflight) {
	LockGuard g(m_lock);
	if (oldest_inflight != nullptr) *oldest_inflight = m_in_flight.empty() ? 0 : m_in_flight.front();
	if (out == nullptr || max_out == 0) return 0;
	size_t n = 0;
	for (uint32_t qi = 0; qi < kQueueCount && n < max_out; ++qi) {
		const bool active_here = m_has_active && m_active_sub.queue == qi;
		const auto& q = m_queues[qi];
		if (!active_here && q.empty()) continue;
		QueueHeadSnapshot h {};
		h.queue = qi;
		if (active_here) {
			h.queue_id    = m_active_sub.queue_id;
			h.depth       = static_cast<uint32_t>(q.size() + 1u);
			h.sequence    = m_active_sub.sequence;
			h.addr        = m_active_sub.addr;
			h.dwords      = m_active_sub.dwords;
			h.frame_fence = m_active_sub.frame_fence;
			h.started     = true;
			h.blocked     = m_active_sub.blocked;
			h.active      = true;
			if (!q.empty()) {
				h.next_sequence = q.front().sequence;
				h.next_addr     = q.front().addr;
				h.next_dwords   = q.front().dwords;
			}
		} else {
			const auto& f = q.front();
			h.queue_id    = f.queue_id;
			h.depth       = static_cast<uint32_t>(q.size());
			h.sequence    = f.sequence;
			h.addr        = f.addr;
			h.dwords      = f.dwords;
			h.frame_fence = f.frame_fence;
			h.started     = f.started;
			h.blocked     = f.blocked;
			h.active      = false;
			if (q.size() > 1) {
				h.next_sequence = q[1].sequence;
				h.next_addr     = q[1].addr;
				h.next_dwords   = q[1].dwords;
			}
		}
		out[n++] = h;
	}
	return n;
}

int StubVersion() noexcept { return 1; }

} // namespace Keel::Cp::sched
