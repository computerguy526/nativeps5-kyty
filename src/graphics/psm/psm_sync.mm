// psm: timeline, completion operations, fences, CP memory packets (psm_sync.h).

#if defined(KEEL_GPU)
#include "keel/threads.h"
#endif
#include "graphics/psm/psm_texlife.h"
#include "graphics/psm/psm_sync.h"
#include "keel/stall.h"
#include "graphics/psm/psm_hold_logic.h"
#include "graphics/psm/psm_lead.h"

#include "graphics/psm/psm_guard.h"

#include "common/guestAddress.h"
#include "graphics/psm/psm.h"
#include "graphics/psm/psm_qos.h"
#include "graphics/psm/psm_flightrec.h"
#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_order.h"
#include "graphics/psm/psm_pass.h"
#include "graphics/psm/psm_query_batch.h"
#include "graphics/psm/psm_readwho.h"
#include "graphics/psm/psm_settings.h"
#include "graphics/psm/psm_stage.h"
#include "graphics/psm/psm_target.h"
#include "graphics/psm/psm_texture.h"
#include "hybrid/exitReason.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <deque>
#include <execinfo.h>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics::Psm {
void LogClampCounters() noexcept; // psm_draw.mm
void LogReadWatch(const char* when); // psm_pointer_reads.cpp (psm_read_watch.h)
}
namespace Libs::Graphics::Psm::Sync {

namespace {

uint64_t NowNs() {
	return AwakeNs();
}

struct Op {
	Common::UniqueFunction<void> fn;
	uint64_t                     tick  = 0;
	uint64_t                     after = 0; // the draws queued before it (SetDrawOrder)
	OpKind                       kind  = OpKind::Generic;
};

// A CPU fill/copy larger than this goes to the GPU even without pending GPU work on its range.
constexpr uint64_t CpuCopyLimit = uint64_t {1} << 20u;

template <typename E>
constexpr int N() {
	return static_cast<int>(E::Count);
}

struct AtomicStats {
	std::array<std::atomic<uint64_t>, N<FlushCause>()>  flushes {};
	std::array<std::atomic<uint64_t>, N<WaitReason>()>  waits {};
	std::array<std::atomic<uint64_t>, N<WaitReason>()>  wait_ns {};
	std::array<std::atomic<uint64_t>, N<BarrierKind>()> barriers {};
	std::atomic<uint64_t> flushes_held {0}, encoder_splits {0}, memory_barriers {0}, commits {0}, fills_cpu {0},
	    fills_gpu {0}, fills_held {0}, copies_cpu {0}, copies_gpu {0}, writes_gpu {0}, writes_cpu {0}, label_fills {0}, query_results {0}, query_flushes {0}, query_clears {0}, gpu_ns {0}, cb_errors {0},
	    ptr_reads {0}, ptr_ticks {0}, vertex_waits {0}, memory_passes {0}, vertex_samples {0}, vertex_needs {0},
	    order_none {0}, order_older {0}, order_newest {0}, loose_encoders {0}, loose_dispatches {0}, loose_none {0},
	    loose_older {0}, loose_newest {0}, dispatches_held {0}, held_across {0};
	std::atomic<uint64_t> progress_waits {0}, progress_ns {0}, run_ons {0};
	std::array<std::atomic<uint64_t>, N<VertexWhy>()> order_why {};
	std::array<std::atomic<uint64_t>, N<HoldNo>()>    hold_no {};
};

// The newest tick that reads each 16 KiB guest page (40-bit space): a lazily backed reservation.
struct ReadPages {
	static constexpr uint32_t Bits  = 14;
	static constexpr uint64_t Pages = uint64_t {1} << (40u - Bits);
	uint32_t* ticks = nullptr;

	ReadPages() {
		void* p = ::mmap(nullptr, Pages * sizeof(uint32_t), PROT_READ | PROT_WRITE,
		                 MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
		ticks   = p == MAP_FAILED ? nullptr : static_cast<uint32_t*>(p);
	}
	template <typename Fn>
	void ForPages(uint64_t address, uint64_t size, Fn&& fn) const {
		if (ticks == nullptr || size == 0) {
			return;
		}
		const auto first = address >> Bits;
		const auto last  = (address + size - 1) >> Bits;
		if (first >= Pages || last < first) {
			return;
		}
		// A huge (unbounded) read range: the first 64 MiB stand for it.
		const auto end = std::min({last, Pages - 1, first + 4096u});
		for (auto page = first; page <= end; page++) {
			fn(ticks[page]);
		}
	}
};

struct Range {
	uint64_t begin = 0, end = 0;
	bool     write = false;
	bool     image = false; // a texture's place in the CPU's memory
};

struct State {
	// Ticks.
	std::atomic<uint64_t>        current {1};
	std::atomic<uint64_t>        completed {0};
	std::atomic<uint64_t>        priority_tick {0};
	std::atomic<bool (*)()>      recording {nullptr};
	std::atomic<void (*)()>      drain {nullptr};
	std::atomic<uint64_t (*)()>  draw_queued {nullptr}, draw_recording {nullptr}; // SetDrawOrder
	std::atomic<uint64_t>*       mirror_current   = nullptr; // (mutex)
	std::atomic<uint64_t>*       mirror_completed = nullptr; // (mutex)
	std::atomic<bool>            lost {false};
	std::mutex                   mutex;
	std::condition_variable      runner_cv; // the runner
	std::condition_variable      done_cv;   // waiters (ticks, operations)
	std::map<uint64_t, uint64_t> in_flight; // tick -> commit time
	std::map<uint64_t, bool>     finished;  // out-of-order completions past `completed`
	// Operations (mutex).
	std::deque<Op>        priority;
	bool                  priority_active      = false;
	uint64_t              priority_active_tick = 0;
	std::deque<Op>        pending;
	std::atomic<uint64_t> pending_front {UINT64_MAX};
	ProgressHook          hook         = nullptr;
	void*                 hook_context = nullptr;
	bool                  stopping = false, running = false;
	std::thread           runner;
	id<MTLSharedEvent>    event = nil; // NPS5_PSM_EVENT_COMPLETE: the tick each command buffer ends with
	std::thread           event_thread;
	uint64_t              timeout_ns     = 0;
	bool                  error_continue = false;

	// Fences (recording thread).
	id<MTLFence> fence_all = nil; // after every encoder
	id<MTLFence> fence_mem = nil; // after encoders that stored to memory
	bool         all_valid = false, mem_valid = false;
	bool         pass_open = false, pass_writes = false;
	bool*        mirror_pass        = nullptr;
	uint64_t*    mirror_pass_serial = nullptr;
	uint64_t     vertex_images_until = 0; // passes' vertex stages wait for everything until this tick
	// NPS5_PSM_VERTEX_WAIT=1: the encoder up to which vertex stages are behind everything; whether the
	// next / the open pass waits for all earlier ones.
	bool         vertex_precise = false, vertex_turns = false;
	uint64_t     vertex_ordered = 0;
	bool         vertex_wait_next = false, pass_waits = false;
	// NPS5_PSM_VERTEX_WAIT=3, 4 (psm_order.h).
	std::unique_ptr<WriteMarks> marks; // nullptr: off
	PendingWrites               pending_writes;
	EncoderOrder                order;
	id<MTLFence>                order_fences[EncoderOrder::Fences] = {};
	std::array<uint64_t, 256>   tick_encoders {}; // by tick: the last encoder of its command buffer
	bool                        order_on = false, order_turns = false, compute_open = false;
	uint64_t                    blit_encoder = 0, order_newest = 0;
	VertexWhy                   order_why = VertexWhy::Count;
	// NPS5_PSM_COMPUTE_WAIT=1, 2: loose compute encoders.
	std::unique_ptr<WriteMarks>            reads;      // nullptr: off; by encoder, what strict ones read of what the GPU writes
	std::vector<std::pair<uint64_t, uint64_t>> read_ranges; // ... the draw or copy being recorded (first, behind the last)
	EncoderOrder                           loose_order;
	Mark                                   plan_needs;
	std::array<bool, 1024>                 is_loose {}; // by encoder
	uint64_t                               last_loose = 0;
	bool loose_turns = false, loose_next = false, compute_loose = false, loose_open = false, guest_dispatch = false, plan_reads_anywhere = false;
	bool         fences     = true;
	bool         sync_all   = false; // diagnosis: every stage of an encoder waits for all earlier ones
	bool              wait_order_on = false; // NPS5_PSM_WAIT_ORDER (psm_order.h WaitOrder)
	std::atomic<bool> wait_passed {false};   // a wait passed on a pending label since the last pass began (any thread)
	WaitOrder         wait_order;
	bool         serial     = false; // diagnosis: every flush waits for the GPU
	uint64_t     lead_max   = 0;     // NPS5_PSM_LEAD_MAX (psm_lead.h): 0 off
	bool         track      = false; // image hazards are Metal's (TrackImages)
	uint64_t     encoder_serial = 0;
	bool         concurrent = false, concurrent_turns = false, concurrent_open = false, collects = false;
	// Concurrent compute encoder: ranges accessed since its last barrier / by the next dispatch.
	std::vector<Range> encoder_ranges, dispatch_ranges;
	bool               encoder_unknown = false, force_barrier = false;

	// GDS.
	id<MTLBuffer>         gds = nil;
	std::atomic<uint64_t> gds_tick {0};

	// Addresses the command processor polls (labels): learned from its small reads that had to wait
	// for a fill on the GPU timeline. A small fill of one is a label write: on the CPU, at once, so
	// that the CP's own wait for it does not drain the GPU.
	std::mutex                   labels_mutex;
	std::unordered_set<uint64_t> labels;
	struct ReadWait {
		uint64_t size = 0, count = 0, ns = 0;
	};
	std::unordered_map<uint64_t, ReadWait> read_waits; // (labels_mutex) since the last report

	// Label-sized fills on the GPU timeline while a render pass is open: written by the next compute
	// encoder or at the commit, so that they do not cut the pass.
	struct SmallFill {
		uint64_t      address = 0;
		id<MTLBuffer> buffer  = nil;
		uint64_t      offset  = 0;
		uint32_t      dwords = 0, value = 0;
		id<MTLBuffer> src    = nil; // a staged write (NPS5_PSM_WD_HOLD): copied, not filled
		uint64_t      src_offset = 0;
	};
	std::vector<SmallFill> small_fills;

	// NPS5_PSM_HOLD_DISPATCH: the dispatches that wait for the open pass to end, with the ranges and images they use
	// (held_*); and those of the one that is being resolved (plan_*, while `plans`).
	struct ImageUse {
		const void* image = nullptr;
		bool        write = false;
	};
	bool                  hold = false, plans = false;
	uint32_t              hold_across = 0; // NPS5_PSM_HOLD_ACROSS: how many may stay held past a pass begin
	std::vector<std::function<void(id<MTLComputeCommandEncoder>)>> held;
	std::vector<Range>    held_ranges, plan_ranges;
	std::vector<ImageUse> held_images, plan_images;

	std::atomic<uint64_t> activity {0}; // the command processor's and the draw stage's
	ReadPages   read_pages;
	AtomicStats stats;
	Stats       printed;
};

State& S() {
	static auto* state = new State; // never destroyed: completion handlers may run at exit
	return *state;
}

thread_local bool t_runner = false;

const char* CauseName(FlushCause c) {
	static constexpr const char* names[] = {"slice", "eop",    "flip", "cpuread",
	                                        "proxy", "finish", "wait", "other", "pass", "dry"};
	return names[static_cast<int>(c)];
}

bool PriorityDoneLocked(const State& s, uint64_t tick) {
	if (s.priority_active && s.priority_active_tick <= tick) {
		return false;
	}
	return s.priority.empty() || s.priority.front().tick > tick;
}

// A command buffer completed (Metal's completion thread, and the event thread before it).
void Completed(uint64_t tick) {
	auto& s = S();
	{
		std::lock_guard lock(s.mutex);
		s.in_flight.erase(tick);
		if (TraceOn()) [[unlikely]] {
			Trace("GPU finished %llu", static_cast<unsigned long long>(tick));
		}
		auto done = s.completed.load(std::memory_order_relaxed);
		if (tick <= done) {
			return; // the event thread was first
		}
		s.finished[tick] = true;
		while (!s.finished.empty() && s.finished.begin()->first == done + 1) {
			done++;
			s.finished.erase(s.finished.begin());
		}
		s.completed.store(done, std::memory_order_release);
		if (s.mirror_completed != nullptr) {
			s.mirror_completed->store(done, std::memory_order_release);
		}
	}
	s.runner_cv.notify_one();
	s.done_cv.notify_all();
}

// NPS5_PSM_EVENT_COMPLETE=1: a tick completes when the GPU signals the event at the end of its
// command buffer; Metal calls completion handlers noticeably later. The handler still completes the
// tick when the signal never comes (a command buffer that failed).
void EventThread(id<MTLSharedEvent> event) {
	pthread_setname_np("psm events");
	pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#if defined(KEEL_GPU)
	(void)Keel::Threads::ApplyRole(Keel::Threads::Role::Completion, nullptr); // KEEL_QOS_ROLES=1 only
#endif
	Qos::RegisterThread("psm events"); // NPS5_PSM_QOS_RT=1 with NPS5_QOS_GPU=rt only
	auto& s = S();
	for (;;) {
		{
			std::lock_guard lock(s.mutex);
			if (s.stopping) {
				return;
			}
		}
		const auto next = s.completed.load(std::memory_order_acquire) + 1;
		@autoreleasepool {
			if ([event waitUntilSignaledValue:next timeoutMS:50]) {
				const uint64_t last = event.signaledValue;
				for (auto tick = next; tick <= last; tick++) {
					Completed(tick);
				}
			}
		}
	}
}

void RunnerThread() {
	t_runner = true;
	pthread_setname_np("psm completion");
	pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#if defined(KEEL_GPU)
	(void)Keel::Threads::ApplyRole(Keel::Threads::Role::Completion, nullptr); // KEEL_QOS_ROLES=1 only
#endif
	Qos::RegisterThread("psm completion"); // NPS5_PSM_QOS_RT=1 with NPS5_QOS_GPU=rt only
	auto&            s = S();
	std::unique_lock lock(s.mutex);
	for (;;) {
		const auto ready = [&] {
			return !s.priority.empty() &&
			       s.priority.front().tick <= s.completed.load(std::memory_order_relaxed);
		};
		if (!ready()) {
			if (s.stopping) {
				return;
			}
			s.runner_cv.wait_for(lock, std::chrono::milliseconds(250));
			// GPU watchdog: a command buffer that never completes takes the window server with
			// it. Stop the process first; the kernel then tears its GPU context down.
			if (s.timeout_ns != 0 && !s.in_flight.empty() && !s.lost.load()) {
				const auto& [tick, start] = *s.in_flight.begin();
				const auto  age           = NowNs() - start;
				if (age > s.timeout_ns) {
					s.lost.store(true);
					PSM_LOG("gpu: command buffer of tick %llu did not complete in %.1f s",
					        static_cast<unsigned long long>(tick), static_cast<double>(age) / 1e9);
					lock.unlock();
					FatalGpu("GPU command buffer timeout", Hybrid::ExitReason::Code(Hybrid::ExitReason::Reason::GpuStall));
				}
			}
			continue;
		}
		Op op = std::move(s.priority.front());
		s.priority.pop_front();
		s.priority_active      = true;
		s.priority_active_tick = op.tick;
		const auto hook         = s.hook;
		auto*      hook_context = s.hook_context;
		lock.unlock();
		@autoreleasepool {
			Keel::Stall::Scope running(Keel::Stall::Site::Priority, op.tick, 1); // (b 1: the runner runs it)
			if (op.kind == OpKind::EopInterrupt && Keel::Stall::Inject::Take(Keel::Stall::Inject::Where::Eop)) [[unlikely]] {
				PSM_LOG("NPS5_STALL_INJECT eop: the end-of-pipe interrupt operation of tick %llu blocks the runner (test)",
				        static_cast<unsigned long long>(op.tick));
				Keel::Stall::Inject::Hold();
			}
			op.fn();
			op.fn = {};
			if (hook != nullptr) {
				hook(hook_context);
			}
		}
		lock.lock();
		s.priority_active = false;
		s.done_cv.notify_all();
	}
}

void ReportCommandBufferError(uint64_t tick, id<MTLCommandBuffer> cb) {
	auto& s = S();
	s.stats.cb_errors.fetch_add(1, std::memory_order_relaxed);
	NSError* error = cb.error;
	PSM_LOG("gpu: command buffer error, tick %llu: %s (code %ld)",
	        static_cast<unsigned long long>(tick),
	        error != nil ? error.localizedDescription.UTF8String : "?",
	        error != nil ? static_cast<long>(error.code) : 0L);
	NSArray<id<MTLCommandBufferEncoderInfo>>* infos =
	    error.userInfo[MTLCommandBufferEncoderInfoErrorKey];
	for (id<MTLCommandBufferEncoderInfo> info in infos) {
		if (info.errorState != MTLCommandEncoderErrorStateCompleted) {
			PSM_LOG("gpu:   encoder '%s' state %ld",
			        info.label != nil ? info.label.UTF8String : "", static_cast<long>(info.errorState));
		}
	}
	LogReadWatch("at the error"); // NPS5_PSM_READ_WATCH (off: nothing)
	LogClampCounters(); // NPS5_PSM_CLAMP_DRAWS (off: nothing): what the records of indirect draws were like so far
	Memory::DumpMemLog(tick); // NPS5_PSM_MEMLOG (off): the windows of the faulting tick
	TexLife::DumpAtError(tick); // NPS5_PSM_TEXLIFE (off): texture objects destroyed while the tick was in flight
	// With the guard every error goes through its one door (psm_guard.h): it keeps the out-of-memory allowance,
	// writes what was in flight and which buffer was at fault, learns the deny entry and leaves the process itself.
	// Leaving here first (rc 70) left no report and no deny entry (a GPU recovery in a laptop run, 2026-12-11).
	switch (Guard::OnError(cb, "frame (sync)")) {
		case Guard::ErrorVerdict::Tolerated: return;
		case Guard::ErrorVerdict::Fatal: s.lost.store(true); return;
		case Guard::ErrorVerdict::NotGuarded: break;
	}
	// Out of memory is momentary (the machine is short of wired memory): the work of that buffer is
	// lost, a frame glitches. KosmicKrisp's guard tolerates the same, 32 of them a minute.
	if (error != nil && error.code == MTLCommandBufferErrorOutOfMemory) {
		static uint64_t window_start = 0;
		static uint32_t in_window    = 0;
		const auto      now          = NowNs();
		if (now - window_start > 60'000'000'000ull) {
			window_start = now;
			in_window    = 0;
		}
		if (++in_window <= 32) {
			return;
		}
	}
	if (!s.error_continue) {
		s.lost.store(true);
		FatalGpu("GPU command buffer error", Hybrid::ExitReason::Code(Hybrid::ExitReason::Reason::GpuError));
	}
}

} // namespace

// --- life cycle -------------------------------------------------------------------------------

void Initialize() {
	auto& s = S();
	{
		std::lock_guard lock(s.mutex);
		if (s.running) {
			return;
		}
		s.running  = true;
		s.stopping = false;
	}
	s.timeout_ns     = static_cast<uint64_t>(EnvInt("NPS5_PSM_GPU_TIMEOUT_MS", 6000)) * 1000000u;
	s.error_continue = EnvBool("NPS5_PSM_ERROR_CONTINUE", false);
	s.fences         = EnvBool("NPS5_PSM_FENCES", true);
	s.concurrent       = EnvInt("NPS5_PSM_CONCURRENT", 0) != 0;
	s.concurrent_turns = EnvInt("NPS5_PSM_CONCURRENT", 0) == 2;
	s.track          = EnvBool("NPS5_PSM_TRACK", false);
	s.hold           = EnvBool("NPS5_PSM_HOLD_DISPATCH", false);
	s.hold_across    = s.hold ? static_cast<uint32_t>(std::clamp<int64_t>(EnvInt("NPS5_PSM_HOLD_ACROSS", 0), 0, 64)) : 0u;
	s.sync_all      = EnvBool("NPS5_PSM_SYNC_ALL", false);
	s.wait_order_on = EnvBool("NPS5_PSM_WAIT_ORDER", false);
	if (s.wait_order_on) {
		PSM_LOG("sync: passes behind a wait passed on a pending label wait for everything before them (NPS5_PSM_WAIT_ORDER=1)");
	}
	s.vertex_turns   = EnvInt("NPS5_PSM_VERTEX_WAIT", 0) == 2;
	s.vertex_precise = EnvInt("NPS5_PSM_VERTEX_WAIT", 0) == 1;
	if (const auto mode = EnvInt("NPS5_PSM_VERTEX_WAIT", 0); mode == 3 || mode == 4) {
		s.vertex_precise = true; // when its turn is the other one
		s.order_on       = mode == 3;
		s.order_turns    = mode == 4;
		s.marks          = std::make_unique<WriteMarks>();
		for (auto& fence: s.order_fences) {
			fence       = [Device() newFence];
			fence.label = @"psm encoder";
		}
		// Only with 3 throughout: the passes of the other turns would not know of loose encoders.
		if (const auto loose = EnvInt("NPS5_PSM_COMPUTE_WAIT", 0); mode == 3 && s.fences && (loose == 1 || loose == 2)) {
			s.reads       = std::make_unique<WriteMarks>();
			s.loose_turns = loose == 2;
		}
	}
	s.serial         = EnvBool("NPS5_PSM_SERIAL", false);
	s.lead_max       = ParseLeadMax(std::getenv("NPS5_PSM_LEAD_MAX"));
	if (s.lead_max != 0) {
		PSM_LOG("sync: a flush waits for the GPU when the open tick is more than %llu ahead of the completed one (NPS5_PSM_LEAD_MAX)",
		        static_cast<unsigned long long>(s.lead_max));
	}
	id<MTLDevice> device = Device();
	s.fence_all       = [device newFence];
	s.fence_all.label = @"psm all";
	s.fence_mem       = [device newFence];
	s.fence_mem.label = @"psm memory";
	s.gds             = [device newBufferWithLength:GdsBytes
                                options:MTLResourceStorageModeShared |
                                        MTLResourceHazardTrackingModeUntracked];
	s.gds.label = @"psm gds";
	std::memset(s.gds.contents, 0, GdsBytes);
	Memory::AddResident(s.gds, Memory::ResidencyClass::Static);
	s.runner = std::thread(RunnerThread);
	if (EnvBool("NPS5_PSM_EVENT_COMPLETE", false)) {
		s.event = [device newSharedEvent];
		if (s.event != nil) {
			// Ticks count on after a restart; a new event starts at 0.
			s.event.signaledValue = s.completed.load(std::memory_order_relaxed);
			s.event_thread        = std::thread(EventThread, s.event);
		}
	}
}

void Shutdown() {
	auto& s = S();
	{
		std::lock_guard lock(s.mutex);
		if (!s.running) {
			return;
		}
	}
	(void)Flush(FlushCause::Finish, CurrentTickHasPriorityWork());
	Wait(CurrentTick() - 1, WaitReason::Shutdown);
	PopPendingOperations();
	if (CurrentTickHasPriorityWork()) {
		(void)Flush(FlushCause::Finish, true); // an operation deferred another one
	}
	DrainPriorityOperations();
	{
		std::lock_guard lock(s.mutex);
		s.stopping = true;
	}
	s.runner_cv.notify_all();
	if (s.runner.joinable()) {
		s.runner.join();
	}
	if (s.event_thread.joinable()) {
		s.event_thread.join();
	}
	s.event = nil;
	std::lock_guard lock(s.mutex);
	s.running = false;
	s.hook    = nullptr;
}

// --- ticks ------------------------------------------------------------------------------------

uint64_t CurrentTick() noexcept {
	return S().current.load(std::memory_order_acquire);
}

uint64_t KnownGpuTick() noexcept {
	return S().completed.load(std::memory_order_acquire);
}

const std::atomic<uint64_t>* CompletedTickWord() noexcept {
	return &S().completed;
}

void SetRecordingThreadCheck(bool (*is_recording_thread)()) noexcept {
	S().recording.store(is_recording_thread, std::memory_order_relaxed);
}

void SetDrawDrain(void (*drain)()) noexcept {
	S().drain.store(drain, std::memory_order_relaxed);
}

void SetDrawOrder(uint64_t (*queued)(), uint64_t (*recording)()) noexcept {
	S().draw_queued.store(queued, std::memory_order_relaxed);
	S().draw_recording.store(recording, std::memory_order_relaxed);
}

static bool Recording() noexcept {
	const auto check = S().recording.load(std::memory_order_relaxed);
	return !t_runner && (check == nullptr || check());
}

void SetPassMirror(bool* open, uint64_t* serial) noexcept {
	auto& s              = S();
	s.mirror_pass        = open;
	s.mirror_pass_serial = serial;
	if (open != nullptr) {
		*open = s.pass_open;
	}
}

void SetTickMirror(std::atomic<uint64_t>* current, std::atomic<uint64_t>* completed) noexcept {
	auto&           s = S();
	std::lock_guard lock(s.mutex);
	s.mirror_current   = current;
	s.mirror_completed = completed;
	if (current != nullptr) {
		current->store(s.current.load(), std::memory_order_release);
	}
	if (completed != nullptr) {
		completed->store(s.completed.load(), std::memory_order_release);
	}
}

uint64_t Backlog() noexcept {
	const auto submitted = CurrentTick() - 1;
	const auto done      = KnownGpuTick();
	return submitted > done ? submitted - done : 0;
}

bool DeviceLost() noexcept {
	return S().lost.load(std::memory_order_relaxed);
}

static std::atomic<CompletionTimes> g_completion_times {nullptr};

void SetCompletionTimes(CompletionTimes hook) noexcept {
	g_completion_times.store(hook, std::memory_order_relaxed);
}

uint64_t OnCommit(id<MTLCommandBuffer> cb) {
	auto&      s    = S();
	if (!s.small_fills.empty() || !s.held.empty()) {
		// The encoders ended: one of our own for them.
		id<MTLComputeCommandEncoder> encoder = [cb computeCommandEncoder];
		OnComputeEncoderBegin(encoder);
		OnComputeEncoderEnd(encoder);
		[encoder endEncoding];
	}
	const auto tick = s.current.load(std::memory_order_relaxed);
	s.tick_encoders[tick % s.tick_encoders.size()] = s.encoder_serial;
	{
		std::lock_guard lock(s.mutex);
		s.in_flight[tick] = NowNs();
	}
	if (TraceOn()) [[unlikely]] {
		Trace("commit %llu, GPU at %llu", static_cast<unsigned long long>(tick), static_cast<unsigned long long>(KnownGpuTick()));
	}
	if (s.event != nil) {
		[cb encodeSignalEvent:s.event value:tick]; // after everything in the buffer
	}
	[cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
		auto&      st     = S();
		const auto gpu_ns = (done.GPUEndTime - done.GPUStartTime) * 1e9;
		if (gpu_ns > 0) {
			st.stats.gpu_ns.fetch_add(static_cast<uint64_t>(gpu_ns), std::memory_order_relaxed);
			GetCounters().gpu_ns.fetch_add(static_cast<uint64_t>(gpu_ns),
			                               std::memory_order_relaxed);
		}
		if (done.status == MTLCommandBufferStatusError || Guard::Injected(done)) {
			ReportCommandBufferError(tick, done);
		}
		// NPS5_PSM_EOP_CBTIME: the tick's GPU times, before it counts as complete (psm_eop_clock.h).
		if (const auto times = g_completion_times.load(std::memory_order_relaxed); times != nullptr) [[unlikely]] {
			times(tick, done.GPUStartTime, done.GPUEndTime);
		}
		Completed(tick);
	}];
	s.stats.commits.fetch_add(1, std::memory_order_relaxed);
	{
		std::lock_guard lock(s.mutex);
		// The draw stage commits in the middle of a queued draw (an upload, a wait): what the
		// command processor deferred behind that draw waits for the rest of it, the next tick.
		if (const auto recording = s.draw_recording.load(std::memory_order_relaxed);
		    recording != nullptr) {
			if (const auto draw = recording(); draw != UINT64_MAX) {
				for (auto& op: s.priority) {
					if (op.tick == tick && op.after >= draw) {
						op.tick = tick + 1;
						s.priority_tick.store(tick + 1, std::memory_order_relaxed);
					}
				}
			}
		}
		s.current.store(tick + 1, std::memory_order_release);
		if (s.mirror_current != nullptr) {
			s.mirror_current->store(tick + 1, std::memory_order_release);
		}
	}
	s.encoder_ranges.clear();
	s.dispatch_ranges.clear();
	return tick;
}

// Before this thread commits or waits: what it queued for the draw stage is recorded.
static void DrainQueuedDraws() noexcept {
	if (const auto drain = S().drain.load(std::memory_order_relaxed); drain != nullptr) {
		drain();
	}
}

uint64_t Flush(FlushCause cause, bool force) {
	auto& s = S();
	DrainQueuedDraws();
	if (!force && !CommandBufferOpen() && !CurrentTickHasPriorityWork()) {
		return CurrentTick() - 1;
	}
	@autoreleasepool {
		if (!CommandBufferOpen()) {
			(void)CommandBuffer(); // operations wait for this tick: an empty buffer carries it
		}
		s.stats.flushes[static_cast<int>(cause)].fetch_add(1, std::memory_order_relaxed);
		(void)Commit(CauseName(cause));
	}
	// Retirements of completed ticks; and the recording may not run far ahead of the GPU (the
	// upload ring keeps every uncompleted tick's data).
	if (s.serial && !t_runner) {
		Wait(CurrentTick() - 1, WaitReason::Tick);
	}
	if (s.lead_max != 0 && !t_runner) {
		if (const auto tick = LeadWaitTick(CurrentTick(), KnownGpuTick(), s.lead_max); tick != 0) {
			Wait(tick, WaitReason::LeadBound);
		}
	}
	PopReadyOperations();
	constexpr uint64_t MaxLead = 128;
	if (CurrentTick() > MaxLead && !t_runner) {
		Wait(CurrentTick() - MaxLead, WaitReason::LeadBound);
	}
	return CurrentTick() - 1;
}

// The newest tick that a thread which cannot commit it waits for (FlipNow).
static std::atomic<uint64_t> g_wanted_tick {0};

void Wait(uint64_t tick, WaitReason reason) {
	auto& s = S();
	if (KnownGpuTick() >= tick) {
		return;
	}
	DrainQueuedDraws();
	const bool recording = Recording();
	if (tick >= CurrentTick() && (recording || reason == WaitReason::Shutdown)) {
		(void)Flush(reason == WaitReason::CpuRead ? FlushCause::CpuRead : FlushCause::Wait, true);
		tick = std::min(tick, CurrentTick() - 1);
	} else if (tick >= CurrentTick()) {
		for (auto old = g_wanted_tick.load(); old < tick && !g_wanted_tick.compare_exchange_weak(old, tick);) {
		}
	}
	const auto start = NowNs();
	{
		// KEEL_STALL_WATCH: registered only once the wait has blocked for one 20 ms period (a short wait never writes the table),
		// with the age of the whole wait.
		const uint64_t     stall_stamp = Keel::Stall::On() ? Keel::Stall::Stamp() : 0;
		Keel::Stall::LazyScope waiting;
		std::unique_lock   lock(s.mutex);
		while (s.completed.load(std::memory_order_relaxed) < tick && !s.lost.load()) {
			s.done_cv.wait_for(lock, std::chrono::milliseconds(20));
			if (stall_stamp != 0 && s.completed.load(std::memory_order_relaxed) < tick) {
				waiting.NoteSince(stall_stamp, Keel::Stall::Site::GpuTick, tick, static_cast<uint64_t>(reason));
			}
			if (!recording && tick >= s.current.load(std::memory_order_relaxed) &&
			    NowNs() - start > 100'000'000u) {
				break; // the recording thread did not commit it: it may wait for this thread
			}
		}
	}
	const auto r = static_cast<int>(reason);
	s.stats.waits[r].fetch_add(1, std::memory_order_relaxed);
	const auto waited = NowNs() - start;
	s.stats.wait_ns[r].fetch_add(waited, std::memory_order_relaxed);
	GetCounters().waits.fetch_add(1, std::memory_order_relaxed);
	Fr::Wait(static_cast<uint64_t>(r), waited / 1000u, tick, s.completed.load(std::memory_order_relaxed));
}

uint64_t Activity() noexcept {
	return S().activity.load(std::memory_order_relaxed);
}

void WaitProgress(uint32_t us) {
	auto&            s     = S();
	const auto       start = NowNs();
	std::unique_lock lock(s.mutex);
	const auto       done = s.completed.load(std::memory_order_relaxed);
	s.done_cv.wait_for(lock, std::chrono::microseconds(us), [&] {
		return s.completed.load(std::memory_order_relaxed) != done || s.lost.load();
	});
	lock.unlock();
	if (s.lost.load()) { // (nothing will progress: whoever waits asks again at once, until the process has ended)
		std::this_thread::sleep_for(std::chrono::microseconds(us));
	}
	s.stats.progress_waits.fetch_add(1, std::memory_order_relaxed);
	s.stats.progress_ns.fetch_add(NowNs() - start, std::memory_order_relaxed);
}

static std::atomic<uint64_t> g_flip_tick {0};

void NoteFlip() noexcept {
	g_flip_tick.store(CurrentTick(), std::memory_order_relaxed);
}

uint64_t FlipTick() noexcept {
	return g_flip_tick.load(std::memory_order_relaxed);
}

static const Settings::FrameWords& FrameWordsNow() noexcept {
	static const auto words = [] {
		const char* flip_now = std::getenv("NPS5_PSM_FLIP_NOW");
		const auto  w        = Settings::Frames(std::getenv("NPS5_PSM_FRAME_DONE"), flip_now, std::getenv("NPS5_PSM_NATIVE_MESH_INDIRECT"));
		if (Settings::On(flip_now, false) && !w.flip_now) {
			PSM_LOG("NPS5_PSM_FLIP_NOW=1 is left out: it needs NPS5_PSM_FRAME_DONE=1");
		}
		return w;
	}();
	return words;
}

bool FlipNow() noexcept {
	return FrameWordsNow().flip_now;
}

namespace {
std::atomic<int> g_trace {EnvInt("NPS5_PSM_CP_TRACE", -1) == 0 ? 1 : 0}; // 0: off, 1: on, 2: over
std::mutex       g_trace_mutex;
std::string*     g_trace_text = nullptr;

void TraceFrame() {
	static const int64_t from = EnvInt("NPS5_PSM_CP_TRACE", -1), frames = EnvInt("NPS5_PSM_CP_TRACE_FRAMES", 3);
	const auto           now  = static_cast<int64_t>(GetCounters().presents.load(std::memory_order_relaxed));
	if (from < 0 || g_trace.load(std::memory_order_relaxed) == 2) {
		return;
	}
	if (now < from) {
		return;
	}
	g_trace.store(now < from + frames ? 1 : 2, std::memory_order_relaxed);
	{ // (a frame at a time: what comes after may not get to the end)
		std::lock_guard lock(g_trace_mutex);
		if (g_trace_text != nullptr) {
			std::fwrite(g_trace_text->data(), 1, g_trace_text->size(), stderr);
			g_trace_text->clear();
		}
	}
	if (now < from + frames) {
		Trace("---- present %lld", static_cast<long long>(now));
	}
}
} // namespace

bool TraceOn() noexcept { return g_trace.load(std::memory_order_relaxed) == 1; }

void Trace(const char* format, ...) {
	char    line[320];
	va_list args;
	va_start(args, format);
	const int n = std::vsnprintf(line, sizeof(line), format, args);
	va_end(args);
	if (n <= 0) {
		return;
	}
	const double    ms = static_cast<double>(NowNs()) / 1e6;
	std::lock_guard lock(g_trace_mutex);
	if (g_trace_text == nullptr) {
		g_trace_text = new std::string;
	}
	char head[48];
	std::snprintf(head, sizeof(head), "[psm] cptrace %.3f ", ms);
	g_trace_text->append(head).append(line).append("\n");
	if (g_trace_text->size() > (static_cast<size_t>(GetCounters().presents.load(std::memory_order_relaxed) != 0 ? 256u : 4u) << 10u)) {
		std::fwrite(g_trace_text->data(), 1, g_trace_text->size(), stderr);
		g_trace_text->clear();
	}
}

void BoundFrames() {
	TraceFrame();
	static const auto lead = static_cast<uint64_t>(std::clamp<int64_t>(EnvInt("NPS5_PSM_FRAME_LEAD", 0), 0, 8));
	if (lead == 0) {
		return;
	}
	static std::array<uint64_t, 8> ticks {}; // the last flips'
	static uint64_t                flips = 0;
	if (flips >= lead) {
		Wait(ticks[(flips - lead) % ticks.size()], WaitReason::LeadBound);
	}
	ticks[flips++ % ticks.size()] = CurrentTick() - 1;
}

FlushQuestion FlushState() noexcept {
	static const int64_t   lazy = EnvInt("NPS5_PSM_LAZY_SUBMIT", 2);
	static const FlushWord hold {std::getenv("NPS5_PSM_FLUSH_HOLD")};
	FlushQuestion          q;
	q.backlog = Backlog();
	q.wanted  = FlipNow() && g_wanted_tick.load(std::memory_order_relaxed) >= CurrentTick();
	q.lazy    = lazy;
	q.hold    = hold.count == 0 ? 0 : hold.At(GetCounters().presents.load(std::memory_order_relaxed));
	return q;
}

void CommitBeforePass() {
	// (Not Flush: this may be the draw stage, which must not run the command processor's operations.)
	S().stats.flushes[static_cast<int>(FlushCause::Pass)].fetch_add(1, std::memory_order_relaxed);
	(void)Commit(CauseName(FlushCause::Pass));
}

void CommitDry() {
	S().stats.flushes[static_cast<int>(FlushCause::Dry)].fetch_add(1, std::memory_order_relaxed);
	(void)Commit(CauseName(FlushCause::Dry));
}

void NoteRunOn() noexcept {
	S().stats.run_ons.fetch_add(1, std::memory_order_relaxed);
}

void NoteFlushHeld() noexcept {
	S().stats.flushes_held.fetch_add(1, std::memory_order_relaxed);
}

bool FrameDoneWaits() noexcept {
	if (!FrameWordsNow().done) {
		return false;
	}
	static const bool turns = EnvInt("NPS5_PSM_MESH_TURNS", 0) == 2; // (measurement: psm_settings.h FrameDoneTurnOn)
	return !turns || Settings::FrameDoneTurnOn(true, GetCounters().presents.load(std::memory_order_relaxed));
}

uint64_t RecordedTick() noexcept {
	DrainQueuedDraws();
	return CommandBufferOpen() ? CurrentTick() : CurrentTick() - 1;
}

void WaitFrameDone(uint64_t tick) {
	Wait(tick, WaitReason::Idle);
}

void WaitIdle(WaitReason reason) {
	(void)Flush(FlushCause::Finish);
	Wait(CurrentTick() - 1, reason);
	PopPendingOperations();
}

// --- completion operations --------------------------------------------------------------------

void DeferPriorityOperation(Common::UniqueFunction<void>&& op, OpKind kind) {
	auto&      s      = S();
	const auto queued = s.draw_queued.load(std::memory_order_relaxed);
	const auto after  = queued != nullptr ? queued() : 0u;
	{
		std::lock_guard lock(s.mutex);
		const auto      tick = s.current.load(std::memory_order_relaxed);
		s.priority.push_back({std::move(op), tick, after, kind});
		s.activity.fetch_add(1, std::memory_order_relaxed);
		s.priority_tick.store(tick, std::memory_order_relaxed);
	}
	// The tick is still recording: its completion wakes the runner.
}

void DeferOperation(Common::UniqueFunction<void>&& op) {
	auto&           s = S();
	std::lock_guard lock(s.mutex);
	const auto      tick = s.current.load(std::memory_order_relaxed);
	if (s.pending.empty()) {
		s.pending_front.store(tick, std::memory_order_relaxed);
	}
	s.pending.push_back({std::move(op), tick});
}

static void PopOperations(bool wait_for_priority) {
	auto& s = S();
	for (;;) {
		if (s.pending_front.load(std::memory_order_relaxed) > KnownGpuTick()) {
			return;
		}
		Op op;
		{
			std::unique_lock lock(s.mutex);
			if (s.pending.empty() ||
			    s.pending.front().tick > s.completed.load(std::memory_order_relaxed)) {
				return;
			}
			const auto tick = s.pending.front().tick;
			if (!PriorityDoneLocked(s, tick)) {
				if (!wait_for_priority || t_runner) {
					return;
				}
				Keel::Stall::Scope waiting(Keel::Stall::Site::Drain, tick);
				s.done_cv.wait(lock, [&] { return PriorityDoneLocked(s, tick); });
			}
			op = std::move(s.pending.front());
			s.pending.pop_front();
			s.pending_front.store(s.pending.empty() ? UINT64_MAX : s.pending.front().tick,
			                      std::memory_order_relaxed);
		}
		op.fn();
	}
}

void PopReadyOperations() {
	PopOperations(false);
}

void PopPendingOperations() {
	PopOperations(true);
}

void WaitPriorityOperations(uint64_t tick) {
	if (t_runner) {
		return;
	}
	auto& s = S();
	if (tick >= CurrentTick() && CurrentTickHasPriorityWork() && Recording()) {
		(void)Flush(FlushCause::Wait);
	}
	const uint64_t     stall_stamp = Keel::Stall::On() ? Keel::Stall::Stamp() : 0; // registered once the first wait timed out
	Keel::Stall::LazyScope waiting;
	std::unique_lock   lock(s.mutex);
	while (!PriorityDoneLocked(s, tick) && !s.lost.load()) {
		if (stall_stamp != 0) waiting.NoteSince(stall_stamp, Keel::Stall::Site::Priority, tick, 0);
		s.done_cv.wait_for(lock, std::chrono::milliseconds(100));
	}
}

void DrainPriorityOperations() {
	WaitPriorityOperations(UINT64_MAX);
}

bool CurrentTickHasPriorityWork() noexcept {
	return S().priority_tick.load(std::memory_order_relaxed) == CurrentTick();
}

bool InDeferredOperation() noexcept {
	return t_runner;
}

void SetProgressHook(ProgressHook hook, void* context) {
	auto&           s = S();
	std::lock_guard lock(s.mutex);
	s.hook         = hook;
	s.hook_context = context;
}

// --- fences and barriers ----------------------------------------------------------------------

static uint64_t DoneEncoder() noexcept;

// Encoder `s.encoder_serial` has begun.
static void BeganEncoder(bool loose) {
	auto& s = S();
	s.is_loose[s.encoder_serial % s.is_loose.size()] = loose;
	if (s.marks != nullptr) {
		s.pending_writes.Began(s.encoder_serial, loose, *s.marks);
	}
}

static id<MTLFence> FenceOf(uint64_t encoder) {
	return S().order_fences[encoder % EncoderOrder::Fences];
}

// The fence of the loose encoders no strict one waits for yet, nil: none. What asks waits for it, and for
// fence_all, whose next update covers both.
static id<MTLFence> TakeLooseFence() {
	auto& s = S();
	return std::exchange(s.loose_open, false) ? FenceOf(s.last_loose) : nil;
}

void OnRenderEncoderBegin(id<MTLRenderCommandEncoder> encoder) {
	auto& s       = S();
	s.pass_open   = true;
	s.pass_writes = false;
	s.encoder_serial++;
	if (s.mirror_pass != nullptr) {
		*s.mirror_pass        = true;
		*s.mirror_pass_serial = s.encoder_serial;
	}
	if (s.vertex_turns) [[unlikely]] {
		s.vertex_precise = (GetCounters().presents.load(std::memory_order_relaxed) / 200u) % 2u == 1u;
	}
	bool turned = false;
	if (s.order_turns) [[unlikely]] {
		const bool on = (GetCounters().presents.load(std::memory_order_relaxed) / 200u) % 2u == 1u;
		turned        = on != s.order_on; // what its first draw needs was asked about in the other way
		s.order_on    = on;
	}
	BeganEncoder(false);
	if (s.wait_order_on && s.wait_passed.exchange(false, std::memory_order_acq_rel)) {
		s.wait_order.Passed(s.encoder_serial);
	}
	const bool all     = s.sync_all || turned || std::exchange(s.vertex_wait_next, false) ||
	                 (!s.vertex_precise && s.vertex_images_until > CurrentTick()) ||
	                 (s.wait_order_on && s.wait_order.Needs(DoneEncoder()));
	s.pass_waits       = all;
	if (!s.fences || s.fence_all == nil) {
		return;
	}
	s.stats.vertex_waits.fetch_add(all ? 1u : 0u, std::memory_order_relaxed);
	constexpr auto geometry = MTLRenderStageVertex | MTLRenderStageMesh | MTLRenderStageObject;
	if (s.order_on) {
		s.order.Begin(s.encoder_serial);
		s.order_newest = s.vertex_ordered;
		s.order_why    = VertexWhy::Count;
		const auto stages = all ? (geometry | MTLRenderStageFragment) : MTLRenderStageFragment;
		if (s.all_valid) {
			[encoder waitForFence:s.fence_all beforeStages:stages];
		}
		if (const auto loose = TakeLooseFence(); loose != nil) {
			[encoder waitForFence:loose beforeStages:stages];
		}
		if (all) {
			(void)s.order.Needs({AnyEncoder, 0}, 0);
		}
		return; // the vertex stages' waits come with the draws (VertexNeeds)
	}
	if (s.track) {
		// Render targets and storage images are declared per encoder (useResource): Metal orders
		// the passes that share one, and independent passes overlap. Buffers stay ours.
		if (s.mem_valid) {
			[encoder waitForFence:s.fence_mem beforeStages:geometry | MTLRenderStageFragment];
		}
		return;
	}
	if (s.all_valid) {
		[encoder waitForFence:s.fence_all
		         beforeStages:all ? (geometry | MTLRenderStageFragment) : MTLRenderStageFragment];
	}
	if (s.mem_valid) {
		[encoder waitForFence:s.fence_mem beforeStages:geometry];
	}
}

void OnRenderEncoderEnd(id<MTLRenderCommandEncoder> encoder) {
	auto& s     = S();
	s.pass_open = false;
	if (s.mirror_pass != nullptr) {
		*s.mirror_pass = false;
	}
	if (!s.fences || s.fence_all == nil) {
		return;
	}
	[encoder updateFence:s.fence_all afterStages:MTLRenderStageFragment];
	s.all_valid = true;
	if (s.marks != nullptr) {
		[encoder updateFence:FenceOf(s.encoder_serial) afterStages:MTLRenderStageFragment];
		if (s.order_on) {
			const auto waits = s.order.Strict();
			(waits == 0 ? s.stats.order_none : waits < s.order_newest ? s.stats.order_older : s.stats.order_newest)
			    .fetch_add(1, std::memory_order_relaxed);
			if (s.order_why != VertexWhy::Count) {
				s.stats.order_why[static_cast<int>(s.order_why)].fetch_add(1, std::memory_order_relaxed);
			}
		}
	}
	if (s.pass_writes) {
		[encoder updateFence:s.fence_mem afterStages:MTLRenderStageFragment];
		s.mem_valid      = true;
		s.vertex_ordered = s.encoder_serial;
		s.stats.memory_passes.fetch_add(1, std::memory_order_relaxed);
	}
}

static void EncodeSmallFills(id<MTLComputeCommandEncoder> encoder);
static void EncodeHeld(id<MTLComputeCommandEncoder> encoder);

void OnComputeEncoderBegin(id<MTLComputeCommandEncoder> encoder) {
	auto& s = S();
	s.encoder_ranges.clear(); // (the next dispatch's own ranges are noted already: dispatch_ranges)
	s.encoder_unknown = false;
	s.force_barrier   = false;
	s.compute_open    = true;
	s.compute_loose   = std::exchange(s.loose_next, false);
	s.guest_dispatch  = false;
	s.encoder_serial++;
	BeganEncoder(s.compute_loose);
	if (s.compute_loose) { // the rest of its waits come with the dispatches (LooseNeeds)
		s.loose_order.Begin(s.encoder_serial, s.last_loose);
		if (s.last_loose > DoneEncoder()) {
			[encoder waitForFence:FenceOf(s.last_loose)];
		}
		s.stats.loose_encoders.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	if (s.fences && s.all_valid) {
		[encoder waitForFence:s.fence_all];
	}
	if (const auto loose = TakeLooseFence(); loose != nil) {
		[encoder waitForFence:loose];
	}
	if (!s.held.empty()) { // (before the fills: one of those may be a label behind them)
		EncodeHeld(encoder);
	}
	if (!s.small_fills.empty()) {
		EncodeSmallFills(encoder);
	}
}

void OnComputeEncoderEnd(id<MTLComputeCommandEncoder> encoder) {
	auto& s        = S();
	s.compute_open = false;
	if (std::exchange(s.compute_loose, false)) {
		// Not fence_all: whoever waits for that waits for its last update only, and this one is behind nothing.
		[encoder updateFence:FenceOf(s.encoder_serial)];
		s.last_loose = s.encoder_serial;
		s.loose_open = true;
		const auto waits = s.loose_order.Strict();
		(waits == 0 ? s.stats.loose_none : waits + 4u < s.encoder_serial ? s.stats.loose_older : s.stats.loose_newest)
		    .fetch_add(1, std::memory_order_relaxed);
		return;
	}
	if (s.fences && s.fence_all != nil) {
		[encoder updateFence:s.fence_all];
		[encoder updateFence:s.fence_mem];
		if (s.marks != nullptr) {
			[encoder updateFence:FenceOf(s.encoder_serial)];
		}
		s.all_valid      = true;
		s.mem_valid      = true;
		s.vertex_ordered = s.encoder_serial;
	}
}

void OnBlitEncoderBegin(id<MTLBlitCommandEncoder> encoder) {
	auto& s = S();
	s.encoder_serial++;
	s.blit_encoder = s.encoder_serial;
	BeganEncoder(false);
	if (s.fences && s.all_valid) {
		[encoder waitForFence:s.fence_all];
	}
	if (const auto loose = TakeLooseFence(); loose != nil) {
		[encoder waitForFence:loose];
	}
}

void OnBlitEncoderEnd(id<MTLBlitCommandEncoder> encoder) {
	auto& s = S();
	if (s.fences && s.fence_all != nil) {
		[encoder updateFence:s.fence_all];
		[encoder updateFence:s.fence_mem];
		if (s.marks != nullptr) {
			[encoder updateFence:FenceOf(s.encoder_serial)];
		}
		s.all_valid      = true;
		s.mem_valid      = true;
		s.vertex_ordered = s.encoder_serial;
	}
}

bool ConcurrentCompute() noexcept {
	return S().concurrent;
}

bool OpenConcurrent() noexcept {
	auto& s           = S();
	s.concurrent_open = s.concurrent &&
	                    (!s.concurrent_turns ||
	                     (GetCounters().presents.load(std::memory_order_relaxed) / 400u) % 2u == 1u);
	return s.concurrent_open;
}

void BeginDispatchRanges() noexcept {
	auto& s = S();
	s.dispatch_ranges.clear();
	s.collects = s.concurrent || s.reads != nullptr;
	s.plan_ranges.clear();
	s.plan_images.clear();
	s.plans = s.hold && s.pass_open && !s.collects;
}

bool MayHoldDispatch() noexcept {
	const auto& s = S();
	return s.plans && s.pass_open && s.held.size() < HoldLogic::Cap(s.hold_across);
}

bool HoldWanted() noexcept {
	const auto& s = S();
	return s.hold && s.pass_open;
}

void NoteHoldRefused(HoldNo why) noexcept {
	S().stats.hold_no[static_cast<size_t>(why)].fetch_add(1, std::memory_order_relaxed);
}

void NoteHeldAcross() noexcept {
	S().stats.held_across.fetch_add(1, std::memory_order_relaxed);
}

uint32_t HoldAcross() noexcept {
	return S().hold_across;
}

bool HeldClearOf(const void* image, uint64_t address, uint64_t bytes) noexcept {
	const auto& s = S();
	return HoldLogic::ClearOfAttachment(s.held_ranges, s.held_images, image, address, bytes);
}

bool HoldsDispatches() noexcept {
	return !S().held.empty();
}

// Whether a held dispatch comes into the way of somebody who reads (or writes) the range.
static bool HeldTouches(uint64_t begin, uint64_t end, bool write) noexcept {
	const auto& ranges = S().held_ranges;
	return std::ranges::any_of(ranges, [&](const Range& r) { return (write || r.write) && begin < r.end && r.begin < end; });
}

bool HeldWrites(uint64_t address, uint64_t size) noexcept {
	return HeldTouches(address, address + size, false);
}

void NoteImage(const void* image, bool write) {
	auto& s = S();
	if (!s.held.empty() && std::ranges::any_of(s.held_images, [&](const auto& i) { return i.image == image && (write || i.write); })) {
		(void)ComputeEncoder(); // ends the open pass; the held ones go first
	}
	if (s.plans) {
		s.plan_images.push_back({image, write});
	}
}

void NeedsPassEnd() noexcept {
	S().plans = false;
}

void HoldDispatch(std::function<void(id<MTLComputeCommandEncoder>)> encode) {
	auto& s = S();
	s.held.push_back(std::move(encode));
	s.held_ranges.insert(s.held_ranges.end(), s.plan_ranges.begin(), s.plan_ranges.end());
	s.held_images.insert(s.held_images.end(), s.plan_images.begin(), s.plan_images.end());
	s.plans = false;
	s.activity.fetch_add(1, std::memory_order_relaxed);
	s.stats.dispatches_held.fetch_add(1, std::memory_order_relaxed);
}

static void EncodeHeld(id<MTLComputeCommandEncoder> encoder) {
	auto&      s    = S();
	const auto held = std::exchange(s.held, {});
	s.held_ranges.clear();
	s.held_images.clear();
	for (const auto& encode: held) {
		BeforeDispatch(encoder, true);
		encode(encoder);
	}
}

void EndDispatchRanges() noexcept {
	auto& s = S();
	s.plans = false;
	if (std::exchange(s.collects, false)) { // it was left out
		s.dispatch_ranges.clear();
	}
}

// A mark names the encoder it was noted for; one that turned out to be loose is not the strict one meant.
static Mark RealMark(Mark mark) {
	const auto& s = S();
	while (mark.strict != 0 && mark.strict <= s.encoder_serial && s.encoder_serial - mark.strict < s.is_loose.size() &&
	       s.is_loose[mark.strict % s.is_loose.size()]) {
		mark.strict--;
	}
	return mark;
}

bool KeepsCompute(bool loose) noexcept {
	const auto& s = S();
	// A strict one that has only driver work so far (a label before a frame's kernels) is ended for a loose one.
	return s.compute_loose ? loose : !loose || s.guest_dispatch;
}

bool TakeLoose() noexcept {
	return std::exchange(S().loose_next, false);
}

void BeginsLoose() noexcept {
	S().loose_next = true;
}

void PlanDispatch(const DispatchUse& use) {
	auto& s = S();
	if (s.reads == nullptr) {
		return;
	}
	Mark needs;
	bool known = true;
	for (const auto& r: s.dispatch_ranges) {
		if (r.image) {
			continue;
		}
		needs.Take(s.marks->Newest(r.begin, r.end));
		if (r.write) {
			needs.Take(s.reads->Newest(r.begin, r.end));
			known &= s.marks->Known(r.begin, r.end); // else nobody has noted what reads it
		}
	}
	if (use.images) {
		needs.strict = std::max({needs.strict, use.images_mark, s.blit_encoder});
	}
	const bool turn  = !s.loose_turns || (GetCounters().presents.load(std::memory_order_relaxed) / 200u) % 2u == 1u;
	// A blit encoder just before may have made something of ours that it reads (psm_fills).
	const bool loose = turn && known && !use.strict && s.small_fills.empty() && s.read_ranges.empty() &&
	                   needs.strict != AnyEncoder && s.blit_encoder != s.encoder_serial;
	s.loose_next          = loose;
	s.plan_needs          = needs;
	s.plan_reads_anywhere = use.reads_anywhere;
	const bool     same   = s.compute_open && KeepsCompute(loose);
	const uint64_t mark   = s.encoder_serial + (same ? 0u : 1u);
	for (const auto& r: s.dispatch_ranges) {
		if (r.write && !r.image) {
			s.pending_writes.Add(r.begin, r.end, mark, same ? s.compute_loose : loose, *s.marks);
		}
	}
}

// What is being recorded in the open encoder has read `s.read_ranges`.
static void SettleReads(bool anywhere) {
	auto& s = S();
	if (s.reads == nullptr) {
		return;
	}
	for (const auto& [lo, hi]: s.read_ranges) {
		s.reads->Note(lo, hi, s.encoder_serial);
	}
	s.read_ranges.clear();
	if (anywhere) {
		s.reads->NoteAnywhere(s.encoder_serial);
	}
}

void DrawEncoded(bool reads_anywhere) {
	SettleReads(reads_anywhere);
}

void NoteDrawRead(uint64_t address, uint64_t size) {
	auto& s = S();
	// Of memory no encoder has written: the first that does is behind everything (PlanDispatch).
	if (s.reads != nullptr && size != 0 && s.marks->Newest(address, address + size).Any()) {
		s.read_ranges.emplace_back(address, address + size);
	}
}

bool TrackImages() noexcept {
	return S().track;
}

uint64_t EncoderSerial() noexcept {
	return S().encoder_serial;
}

void NotePassWritesMemory() {
	auto& s = S();
	if (s.pass_open) {
		s.pass_writes = true;
		if (s.marks != nullptr) {
			s.pending_writes.Settle(s.encoder_serial, false, *s.marks);
		}
	}
}

void NoteWaitPassedAhead() noexcept {
	auto& s = S();
	if (s.wait_order_on) [[unlikely]] {
		s.wait_passed.store(true, std::memory_order_release);
	}
}

void NoteVertexReadsImages() {
	// Sticky for a while: the pass that samples is already open, its successors get the wait.
	S().vertex_images_until = CurrentTick() + 120;
}

uint64_t ImageWriteMark() noexcept {
	// The encoder that writes it may not have begun yet.
	return S().encoder_serial + 1u;
}

bool VertexSamples(uint64_t mark) noexcept {
	auto& s = S();
	s.stats.vertex_samples.fetch_add(1, std::memory_order_relaxed);
	if (mark <= s.vertex_ordered) {
		return false;
	}
	s.stats.vertex_needs.fetch_add(1, std::memory_order_relaxed);
	if (!s.vertex_precise || (s.pass_open && s.pass_waits)) {
		return false;
	}
	s.vertex_wait_next = true;
	return s.pass_open;
}

void AskVertexWait() noexcept {
	S().vertex_wait_next = true;
}

bool TracksWrites() noexcept {
	return S().marks != nullptr;
}

bool OrdersVertices() noexcept {
	return S().order_on;
}

Mark MemoryMark() noexcept {
	return {S().vertex_ordered, S().last_loose};
}

uint64_t BlitMark() noexcept {
	return S().blit_encoder;
}

Mark WriteMark(uint64_t address, uint64_t size) noexcept {
	auto& s = S();
	if (s.marks == nullptr || size == 0) {
		return {};
	}
	const auto mark = s.marks->Newest(address, address + size);
	return mark.strict == AnyEncoder ? MemoryMark() : mark; // too large to say
}

bool WrittenInPass(uint64_t mark) noexcept {
	const auto& s = S();
	return s.pass_open && mark != UINT64_MAX && mark > s.encoder_serial;
}

// The newest encoder of the command buffers the GPU is done with.
static uint64_t DoneEncoder() noexcept {
	const auto& s    = S();
	const auto  tick = KnownGpuTick();
	return tick == 0 || CurrentTick() - tick >= s.tick_encoders.size()
	           ? 0
	           : s.tick_encoders[tick % s.tick_encoders.size()];
}

// NPS5_PSM_NO_WAITS=1 (tests only): VERTEX_WAIT=3 and CONCURRENT without what they are ordered by; the conformance
// cases order_* must see it.
static bool NoWaits() noexcept {
	static const bool on = EnvBool("NPS5_PSM_NO_WAITS", false);
	return on;
}

void VertexNeeds(id<MTLRenderCommandEncoder> encoder, const Mark& mark, VertexWhy why) {
	auto& s = S();
	if (!s.order_on || !s.fences || !mark.Any()) {
		return;
	}
	const auto waits = s.order.Needs(RealMark(mark), DoneEncoder());
	if (!waits.Any() || NoWaits()) {
		return;
	}
	constexpr auto geometry = MTLRenderStageVertex | MTLRenderStageMesh | MTLRenderStageObject;
	if (waits.strict == AnyEncoder) {
		[encoder waitForFence:s.fence_all beforeStages:geometry];
		if (s.last_loose > DoneEncoder()) {
			[encoder waitForFence:FenceOf(s.last_loose) beforeStages:geometry];
		}
	} else if (waits.strict != 0) {
		[encoder waitForFence:FenceOf(waits.strict) beforeStages:geometry];
	}
	if (waits.loose != 0) {
		[encoder waitForFence:FenceOf(waits.loose) beforeStages:geometry];
	}
	if (waits.strict != 0 && waits.strict >= s.order_newest && s.order_why == VertexWhy::Count) {
		s.order_why = why;
	}
}

// A dispatch in a loose encoder: what it needs.
static void LooseNeeds(id<MTLComputeCommandEncoder> encoder) {
	auto&      s     = S();
	const auto waits = s.loose_order.Needs(RealMark(std::exchange(s.plan_needs, {})), DoneEncoder());
	if (NoWaits()) {
		return;
	}
	if (waits.strict == AnyEncoder) {
		[encoder waitForFence:s.fence_all];
	} else if (waits.strict != 0) {
		[encoder waitForFence:FenceOf(waits.strict)];
	}
	if (waits.loose != 0) {
		[encoder waitForFence:FenceOf(waits.loose)];
	}
}

void BeforeDispatch(id<MTLComputeCommandEncoder> encoder, bool unknown) {
	CheckOwner("BeforeDispatch");
	auto& s = S();
	if (s.marks != nullptr) {
		s.pending_writes.Settle(s.encoder_serial, s.compute_loose, *s.marks);
	}
	if (s.reads != nullptr) {
		s.guest_dispatch |= s.collects;
		if (s.compute_loose) {
			s.stats.loose_dispatches.fetch_add(1, std::memory_order_relaxed);
			LooseNeeds(encoder);
		} else { // what a loose encoder overwrites later (those are behind each other anyway)
			for (const auto& r: s.dispatch_ranges) {
				if (!r.write && !r.image) {
					NoteDrawRead(r.begin, r.end - r.begin);
				}
			}
			SettleReads(std::exchange(s.plan_reads_anywhere, false));
		}
	}
	s.collects = false;
	if (!s.concurrent_open) {
		s.dispatch_ranges.clear();
		return;
	}
	bool hazard = s.force_barrier || s.encoder_unknown || (unknown && !s.encoder_ranges.empty());
	for (size_t i = 0; !hazard && i < s.dispatch_ranges.size(); i++) {
		const auto& a = s.dispatch_ranges[i];
		hazard        = std::any_of(s.encoder_ranges.begin(), s.encoder_ranges.end(), [&](const Range& b) {
            return (a.write || b.write) && a.begin < b.end && b.begin < a.end;
        });
	}
	if (hazard && !NoWaits()) {
		[encoder memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
		s.stats.memory_barriers.fetch_add(1, std::memory_order_relaxed);
		s.encoder_ranges.clear();
		s.encoder_unknown = false;
		s.force_barrier   = false;
	}
	s.encoder_ranges.insert(s.encoder_ranges.end(), s.dispatch_ranges.begin(),
	                        s.dispatch_ranges.end());
	s.encoder_unknown |= unknown;
	s.dispatch_ranges.clear();
}

void Barrier(BarrierKind kind) {
	CheckOwner("Barrier");
	auto& s = S();
	s.stats.barriers[static_cast<int>(kind)].fetch_add(1, std::memory_order_relaxed);
	s.activity.fetch_add(1, std::memory_order_relaxed);
	if (kind != BarrierKind::CsPartialFlush) {
		NoteGuestFlush(); // what was drawn is meant to be read
	}
	if (kind == BarrierKind::AcquireMem) { // colour and depth write-back: no work of shaders
		return;
	}
	// Work of one encoder only: between encoders the fence chain orders everything.
	if (s.pass_open && s.pass_writes) {
		// Apple GPUs have no fragment-to-fragment memory barrier inside a pass: split it.
		NoteEndReason(EndReason::Barrier);
		EndEncoders();
		s.stats.encoder_splits.fetch_add(1, std::memory_order_relaxed);
	}
	// A concurrent compute encoder takes its barriers from the ranges (BeforeDispatch): a guest
	// barrier adds nothing unless a dispatch touched memory nobody noted.
}

// --- driver kernels -----------------------------------------------------------------------------

} // namespace Libs::Graphics::Psm::Sync

namespace Libs::Graphics::Psm::Compute {

namespace {
std::mutex                      g_builtin_mutex;
std::vector<std::string>        g_expected_builtins; // (g_builtin_mutex)
std::atomic<bool>               g_builtins_ready {false};
std::atomic<uint64_t>           g_lazy_builds {0};
} // namespace

void ExpectBuiltin(const char* key) {
	std::lock_guard lock(g_builtin_mutex);
	g_expected_builtins.emplace_back(key);
}
void MarkBuiltinsReady() {
	g_builtins_ready.store(true, std::memory_order_release);
}
uint64_t LazyBuiltinBuilds() {
	return g_lazy_builds.load(std::memory_order_relaxed);
}

id<MTLComputePipelineState> BuiltinPipeline(const char* key, NSString* source, NSString* function) {
	static std::unordered_map<std::string, id<MTLComputePipelineState>> cache;
	std::lock_guard                                                     lock(g_builtin_mutex);
	const auto it = cache.find(key);
	if (it != cache.end()) {
		return it->second;
	}
	if (g_builtins_ready.load(std::memory_order_acquire) &&
	    std::find(g_expected_builtins.begin(), g_expected_builtins.end(), key) != g_expected_builtins.end()) {
		g_lazy_builds.fetch_add(1, std::memory_order_relaxed);
		PSM_LOG("driver kernel %s built at its first use, not at start (lazy build)", key);
	}
	NSError*        error   = nil;
	id<MTLLibrary>  library = [Device() newLibraryWithSource:source options:nil error:&error];
	id<MTLFunction> fn      = library != nil ? [library newFunctionWithName:function] : nil;
	id<MTLComputePipelineState> pipeline =
	    fn != nil ? [Device() newComputePipelineStateWithFunction:fn error:&error] : nil;
	if (pipeline == nil) {
		PSM_LOG("driver kernel %s failed: %s", key,
		        error != nil ? error.localizedDescription.UTF8String : "no function");
	}
	cache.emplace(key, pipeline);
	return pipeline;
}

} // namespace Libs::Graphics::Psm::Compute

namespace Libs::Graphics::Psm::Sync {

namespace {

NSString* const g_kernels = @"#include <metal_stdlib>\n"
                             "using namespace metal;\n"
                             "kernel void psm_fill(device uint* d [[buffer(0)]],\n"
                             "                     constant uint& v [[buffer(1)]],\n"
                             "                     uint i [[thread_position_in_grid]]) { d[i] = v; }\n"
                             "kernel void psm_copy(device uint* d [[buffer(0)]],\n"
                             "                     const device uint* s [[buffer(1)]],\n"
                             "                     uint i [[thread_position_in_grid]]) { d[i] = s[i]; }\n"
                             // An occlusion query's counters: one of each of the 16 pairs.
                             "struct Query { ulong address, value; };\n"
                             "kernel void psm_query(const device Query* q [[buffer(0)]],\n"
                             "                      uint i [[thread_position_in_grid]]) {\n"
                             "  device ulong* d = reinterpret_cast<device ulong*>(q[i].address);\n"
                             "  for (uint k = 0; k < 16; k++) d[k * 2] = q[i].value; }\n"
                             // Pieces of 256 bytes (psm_query_batch.h): the dwords of the mask; both of a qword at once.
                             "struct QueryPiece { ulong address, mask; uint2 data[32]; };\n"
                             "kernel void psm_query_pieces(const device QueryPiece* p [[buffer(0)]],\n"
                             "                             uint i [[thread_position_in_grid]]) {\n"
                             "  const device QueryPiece& q = p[i / 32u];\n"
                             "  const uint k = i % 32u, m = uint(q.mask >> (k * 2u)) & 3u;\n"
                             "  device uint* d = reinterpret_cast<device uint*>(q.address) + k * 2u;\n"
                             "  if (m == 3u) *reinterpret_cast<device ulong*>(d) = as_type<ulong>(q.data[k]);\n"
                             "  else if (m == 1u) d[0] = q.data[k].x;\n"
                             "  else if (m == 2u) d[1] = q.data[k].y; }\n";

// The answers to occlusion queries that go behind recorded writes of their memory (psm_sync.h, QueryResult).
struct QueryQueue {
	struct Result {
		uint64_t address, value; // a GPU address
	};
	std::mutex                             mutex;
	std::unordered_map<uint64_t, uint64_t> writes; // 256-byte piece of guest memory -> tick of a recorded small write
	std::vector<Result>                    results;
	std::vector<uint64_t>                  guests; // ... their guest addresses
	std::unordered_set<uint64_t>           pieces; // of `results`
	// NPS5_PSM_QUERY_BATCH: the queries' clears and answers together, and the pieces that ever held an answer.
	QueryBatch                             batch;
	std::unordered_set<uint64_t>           known;
	std::atomic<bool>                      any {false};
};
QueryQueue& Queries() {
	static auto* queue = new QueryQueue;
	return *queue;
}
bool OrdersQueries() {
	static const bool on = EnvBool("NPS5_PSM_QUERY_ORDER", true);
	return on;
}
bool BatchesQueries() {
	static const bool on = OrdersQueries() && EnvBool("NPS5_PSM_QUERY_BATCH", false);
	return on;
}
constexpr uint64_t QuerySmallWrite = 4096;
constexpr size_t   QueryPiecesMost = 8192; // in a batch
// A recorded (GPU) write of guest memory by a packet: the answers waiting for this memory come before it.
void NoteSmallWrite(uint64_t address, uint64_t bytes) {
	if (!OrdersQueries() || bytes == 0 || bytes > QuerySmallWrite) {
		return;
	}
	auto& q     = Queries();
	bool  flush = false;
	{
		std::lock_guard lock(q.mutex);
		if (q.writes.size() > 65536) {
			q.writes.clear();
		}
		for (uint64_t piece = address >> 8u; piece <= (address + bytes - 1u) >> 8u; piece++) {
			q.writes[piece] = CurrentTick();
			flush |= q.pieces.contains(piece);
		}
		flush |= q.batch.Touches(address, bytes);
	}
	if (flush) {
		FlushQueryResults();
	}
}

// One dword kernel over `dwords` elements on the open compute encoder.
bool EncodeDwords(const char* function, id<MTLBuffer> dst, uint64_t dst_offset, id<MTLBuffer> src,
                  uint64_t src_offset, uint32_t value, uint64_t dwords) {
	const bool fill     = src == nil;
	auto       pipeline = Compute::BuiltinPipeline(function, g_kernels, @(function));
	if (pipeline == nil || dwords == 0 || dwords > UINT32_MAX) {
		return false;
	}
	@autoreleasepool {
		auto encoder = ComputeEncoder();
		BeforeDispatch(encoder, true);
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:dst offset:dst_offset atIndex:0];
		if (fill) {
			[encoder setBytes:&value length:sizeof(value) atIndex:1];
		} else {
			[encoder setBuffer:src offset:src_offset atIndex:1];
		}
		const auto group = std::min<uint64_t>(pipeline.maxTotalThreadsPerThreadgroup, 256);
		[encoder dispatchThreads:MTLSizeMake(dwords, 1, 1)
		    threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
	}
	return true;
}

bool ReadPending(uint64_t address, uint64_t size) {
	const auto done    = static_cast<uint32_t>(KnownGpuTick());
	bool       pending = false;
	S().read_pages.ForPages(address, size, [&](uint32_t& tick) { pending |= tick > done; });
	return pending;
}

bool GdsPending() {
	return S().gds_tick.load(std::memory_order_relaxed) > KnownGpuTick();
}

// GPU work was recorded or committed that has not completed. A CP packet then takes effect behind it,
// as on the hardware: with CP-visible labels (KYTY_LABEL_MODE=split) the command processor passes
// its own waits at record time, so its fills and copies may target memory that recorded draws still
// read in ways nobody notes (indirect arguments, vertex and index buffers, device addresses).
// NPS5_PSM_DMA_CPU=1: only for ranges known to be in use (faster, unsafe).
bool GpuBusy() {
	static const bool cpu = EnvBool("NPS5_PSM_DMA_CPU", false);
	return !cpu && (CommandBufferOpen() || Backlog() != 0);
}

bool IsPolledLabel(uint64_t address, uint64_t bytes) {
	auto& s = S();
	if (bytes > 8u) {
		return false;
	}
	std::lock_guard lock(s.labels_mutex);
	return s.labels.contains(address);
}

// A label-sized fill that overlaps the range is still held back.
bool SmallFillPending(uint64_t address, uint64_t size) {
	const auto& fills = S().small_fills;
	return std::any_of(fills.begin(), fills.end(), [&](const auto& fill) {
		return fill.address < address + size && address < fill.address + fill.dwords * 4u;
	});
}

// Host bytes of a whole guest range, writable (the write watch opened); null when unmapped.
uint8_t* HostWritable(uint64_t address, uint64_t size) {
	if (!Memory::IsMapped(address, size)) {
		return nullptr;
	}
	Memory::LogGuestWrite("a fill or copy on the CPU", address, size);
	(void)Memory::NoteCpuWrite(address, size);
	return Guest::Ptr<uint8_t>(address);
}

} // namespace

static void EncodeSmallFills(id<MTLComputeCommandEncoder> encoder) {
	auto& s        = S();
	auto  pipeline = Compute::BuiltinPipeline("psm_fill", g_kernels, @"psm_fill");
	if (pipeline != nil) {
		BeforeDispatch(encoder, true);
		[encoder setComputePipelineState:pipeline];
		bool first = true;
		bool copies = false; // the pipeline set is the fill's
		id<MTLComputePipelineState> copy_pipeline = nil; // (found with the first staged write)
		for (const auto& fill: s.small_fills) {
			if (s.concurrent_open && !std::exchange(first, false)) {
				[encoder memoryBarrierWithScope:MTLBarrierScopeBuffers]; // two may be to one address
			}
			if (s.marks != nullptr) {
				s.marks->Note(fill.address, fill.address + fill.dwords * 4u, s.encoder_serial);
			}
			if (fill.src != nil) {
				if (copy_pipeline == nil) {
					copy_pipeline = Compute::BuiltinPipeline("psm_copy", g_kernels, @"psm_copy");
				}
				if (copy_pipeline == nil) {
					continue;
				}
				if (!copies) {
					[encoder setComputePipelineState:copy_pipeline];
					copies = true;
				}
				[encoder setBuffer:fill.buffer offset:fill.offset atIndex:0];
				[encoder setBuffer:fill.src offset:fill.src_offset atIndex:1];
				const auto group = std::min<uint64_t>(copy_pipeline.maxTotalThreadsPerThreadgroup, 256);
				[encoder dispatchThreads:MTLSizeMake(fill.dwords, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint64_t>(group, fill.dwords), 1, 1)];
				continue;
			}
			if (copies) {
				[encoder setComputePipelineState:pipeline];
				copies = false;
			}
			[encoder setBuffer:fill.buffer offset:fill.offset atIndex:0];
			[encoder setBytes:&fill.value length:sizeof(fill.value) atIndex:1];
			[encoder dispatchThreads:MTLSizeMake(fill.dwords, 1, 1)
			    threadsPerThreadgroup:MTLSizeMake(fill.dwords, 1, 1)];
		}
	}
	s.small_fills.clear();
}

// --- CP memory packets ------------------------------------------------------------------------

static void PacketWrote(); // (MemoryHooks)

void FillBuffer(uint64_t dst, uint64_t bytes, uint32_t value, bool dst_gds) {
	auto&      s      = S();
	const auto dwords = bytes / 4u;
	if (dwords == 0) {
		return;
	}
	if (dst_gds) {
		if (dst >= GdsBytes || bytes > GdsBytes - dst) {
			Unsupported("gds fill out of range");
			return;
		}
		if (GdsPending() || GpuBusy()) {
			(void)EncodeDwords("psm_fill", s.gds, dst, nil, 0, value, dwords);
			NoteGdsUse();
			s.stats.fills_gpu.fetch_add(1, std::memory_order_relaxed);
		} else {
			std::fill_n(reinterpret_cast<uint32_t*>(GdsData() + dst), dwords, value);
			s.stats.fills_cpu.fetch_add(1, std::memory_order_relaxed);
		}
		return;
	}
	NoteSmallFill(dst, bytes, value);
	NoteMetadataWrite(dst, bytes, true, value);
	if (bytes >= 65536u && ConsumeSurfaceFill(dst, bytes, value)) {
		return; // a surface's next pass clears instead
	}
	static const bool cp_gpu_writes = EnvBool("NPS5_PSM_CP_GPU_WRITES", false); // psm_snapinputs.h (off)
	const bool gpu = (cp_gpu_writes && GpuBusy()) || Memory::IsGpuWritten(dst, bytes) ||
	                 (!IsPolledLabel(dst, bytes) &&
	                  (bytes > CpuCopyLimit || GpuBusy() || ReadPending(dst, bytes)));
	if (!gpu) {
		if (auto* host = HostWritable(dst, bytes); host != nullptr) {
			std::fill_n(reinterpret_cast<uint32_t*>(host), dwords, value);
			s.stats.fills_cpu.fetch_add(1, std::memory_order_relaxed);
			return;
		}
	}
	const auto ref = Memory::ResolveOrdered(dst, bytes);
	if (!ref) {
		Unsupported("dma fill of unmapped memory");
		return;
	}
	NoteGpuWrite(dst, ref.size);
	NoteSmallWrite(dst, bytes);
	if (bytes <= 8u && s.pass_open && s.small_fills.size() < 1024) {
		s.small_fills.push_back({dst, ref.buffer, ref.offset, static_cast<uint32_t>(ref.size / 4u), value});
		s.stats.fills_held.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	(void)EncodeDwords("psm_fill", ref.buffer, ref.offset, nil, 0, value, ref.size / 4u);
	s.stats.fills_gpu.fetch_add(1, std::memory_order_relaxed);
	PacketWrote();
}

bool FillOwn(uint64_t dst, uint64_t bytes, uint32_t value) {
	auto& s = S();
	if (bytes < 4u || ((dst | bytes) & 3u) != 0) {
		return false;
	}
	const auto ref = Memory::ResolveOrdered(dst, bytes);
	if (!ref || ref.size < bytes) {
		return false;
	}
	NoteGpuWrite(dst, bytes);
	NoteSmallWrite(dst, bytes);
	if (!EncodeDwords("psm_fill", ref.buffer, ref.offset, nil, 0, value, bytes / 4u)) {
		return false;
	}
	s.stats.fills_gpu.fetch_add(1, std::memory_order_relaxed);
	PacketWrote();
	return true;
}

bool LabelFill(uint64_t dst, uint64_t bytes, uint32_t value) {
	FlushQueryResults(); // who sees the label may read them
	auto& s = S();
	if (bytes == 0 || bytes > 8u || ((dst | bytes) & 3u) != 0 || !GpuBusy() ||
	    Memory::IsGpuWritten(dst, bytes)) {
		return false;
	}
	const auto ref = Memory::Resolve(dst, bytes);
	if (!ref || ref.size < bytes) {
		return false;
	}
	const auto dwords = static_cast<uint32_t>(bytes / 4u);
	if (s.pass_open) {
		s.small_fills.push_back({dst, ref.buffer, ref.offset, dwords, value});
	} else {
		if (s.marks != nullptr) { // not written by the GPU as far as the CPU knows, but by this encoder
			s.pending_writes.Add(dst, dst + bytes, s.encoder_serial + 1u, false, *s.marks);
		}
		(void)EncodeDwords("psm_fill", ref.buffer, ref.offset, nil, 0, value, dwords);
	}
	s.stats.label_fills.fetch_add(1, std::memory_order_relaxed);
	return true;
}

void CopyBuffer(uint64_t dst, uint64_t src, uint64_t bytes, bool dst_gds, bool src_gds) {
	if (BatchesQueries()) {
		FlushQueryResults(); // it may read or write them
	}
	auto& s = S();
	if (bytes == 0 || (dst_gds && src_gds)) {
		return;
	}
	if ((dst_gds && (dst >= GdsBytes || bytes > GdsBytes - dst)) ||
	    (src_gds && (src >= GdsBytes || bytes > GdsBytes - src))) {
		Unsupported("gds copy out of range");
		return;
	}
	if (!dst_gds) {
		NoteMetadataWrite(dst, bytes, true, 0xffffffffu); // a copy into metadata is not a clear
	}
	const bool pending = GpuBusy() || ((dst_gds || src_gds) && GdsPending()) ||
	                     (!src_gds && Memory::IsGpuWritten(src, bytes)) ||
	                     (!dst_gds && (Memory::IsGpuWritten(dst, bytes) || ReadPending(dst, bytes)));
	if (!pending && bytes <= CpuCopyLimit) {
		const uint8_t* from = src_gds ? GdsData() + src
		                      : Memory::IsMapped(src, bytes) ? Guest::Ptr<const uint8_t>(src)
		                                                     : nullptr;
		uint8_t*       to   = dst_gds ? GdsData() + dst : HostWritable(dst, bytes);
		if (from == nullptr || to == nullptr) {
			Unsupported("dma copy of unmapped memory");
			return;
		}
		std::memmove(to, from, bytes);
		s.stats.copies_cpu.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	id<MTLBuffer> from = s.gds, to = s.gds;
	uint64_t      from_offset = src, to_offset = dst, size = bytes;
	// Both ranges ordered (psm_memory.h) before either is used: each may commit and wait.
	if (!dst_gds) {
		(void)Memory::ResolveOrdered(dst, bytes);
	}
	if (!src_gds) {
		(void)Memory::ResolveOrdered(src, bytes);
	}
	if (!src_gds) {
		const auto ref = Memory::Resolve(src, bytes);
		if (!ref) {
			Unsupported("dma copy of unmapped memory");
			return;
		}
		from        = ref.buffer;
		from_offset = ref.offset;
		size        = std::min(size, ref.size);
		NoteGpuRead(src, size);
	}
	if (!dst_gds) {
		const auto ref = Memory::Resolve(dst, size);
		if (!ref) {
			Unsupported("dma copy to unmapped memory");
			return;
		}
		to        = ref.buffer;
		to_offset = ref.offset;
		size      = std::min(size, ref.size);
		NoteGpuWrite(dst, size);
	}
	if (dst_gds || src_gds) {
		NoteGdsUse();
	}
	if (((from_offset | to_offset | size) & 3u) == 0) {
		(void)EncodeDwords("psm_copy", to, to_offset, from, from_offset, 0, size / 4u);
	} else {
		if (!s.small_fills.empty()) {
			(void)ComputeEncoder(); // they come first
		}
		[BlitEncoder() copyFromBuffer:from
		                 sourceOffset:from_offset
		                     toBuffer:to
		            destinationOffset:to_offset
		                         size:size];
	}
	s.stats.copies_gpu.fetch_add(1, std::memory_order_relaxed);
	PacketWrote();
}

bool TryWriteDataGpu(uint64_t dst, const void* data, uint64_t bytes) {
	if (bytes == 0 || ((dst | bytes) & 3u) != 0 || bytes > CpuCopyLimit) {
		return false;
	}
	// A label-sized write goes to the GPU timeline only over memory recorded work writes or reads
	// (a label on the GPU timeline makes the command processor's own wait for it drain the GPU).
	// A larger one is data: always behind the recorded work.
	static const bool cp_gpu_writes = EnvBool("NPS5_PSM_CP_GPU_WRITES", false); // psm_snapinputs.h (off)
	if (!(cp_gpu_writes && GpuBusy()) && !Memory::IsGpuWritten(dst, bytes) && !ReadPending(dst, bytes) &&
	    (bytes <= 8u || !GpuBusy())) {
		S().stats.writes_cpu.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	const auto ref = Memory::Resolve(dst, bytes);
	if (!ref || ref.size < bytes) {
		return false;
	}
	static const bool wd_hold = EnvBool("NPS5_PSM_WD_HOLD", false);
	Memory::UploadRef staged;
	if (!wd_hold) { // (the word off: as it was, the upload first)
		staged = Memory::Upload(data, bytes, 16);
		if (staged.buffer == nil) {
			return false;
		}
	}
	NoteGpuWrite(dst, bytes);
	NoteSmallWrite(dst, bytes);
	if (auto& s = S(); HoldLogic::MayQueueWrite(wd_hold, s.pass_open, bytes, s.small_fills.size())) [[unlikely]] {
		staged = Memory::Upload(data, bytes, 16);
		if (staged.buffer != nil) {
			s.small_fills.push_back({dst, ref.buffer, ref.offset, static_cast<uint32_t>(bytes / 4u), 0, staged.buffer, staged.offset});
			s.stats.fills_held.fetch_add(1, std::memory_order_relaxed);
			s.stats.writes_gpu.fetch_add(1, std::memory_order_relaxed);
			PacketWrote();
			return true;
		}
	}
	if (wd_hold) {
		staged = Memory::Upload(data, bytes, 16);
		if (staged.buffer == nil) {
			return false;
		}
	}
	if (!EncodeDwords("psm_copy", ref.buffer, ref.offset, staged.buffer, staged.offset, 0,
	                  bytes / 4u)) {
		return false;
	}
	S().stats.writes_gpu.fetch_add(1, std::memory_order_relaxed);
	PacketWrote();
	return true;
}

static constexpr uint64_t QuerySpan = (16u * 2u - 1u) * sizeof(uint64_t); // 16 counters, 16 bytes apart

// More than fits: everything queued is recorded, and then the queries.
static void FlushFullQueries() {
	if (const auto drain = S().drain.load(std::memory_order_acquire); drain != nullptr) {
		drain();
	}
	FlushQueryResults();
}

// Into the batch: f(batch, where the range's pieces are for the GPU). False: nothing was done. Any thread, as QueryResult.
template <typename F>
static bool AddToBatch(uint64_t address, uint64_t bytes, F&& f) {
	constexpr uint64_t Piece = QueryBatch::PieceBytes;
	const uint64_t     first = QueryBatch::FirstPiece(address);
	const uint32_t     count = QueryBatch::PieceCount(address, bytes);
	uint64_t           gpu[QueryBatch::MostPieces];
	if (count > std::size(gpu)) {
		return false;
	}
	for (uint32_t i = 0; i < count; i++) {
		const auto ref = Memory::Resolve((first + i) * Piece, Piece);
		if (!ref || ref.size < Piece) {
			return false;
		}
		gpu[i] = ref.gpu_address;
	}
	auto& q      = Queries();
	bool  marked = false, full = false;
	{
		std::lock_guard lock(q.mutex);
		marked = q.batch.Covers(address, bytes); // (by what is in it)
		f(q.batch, gpu);
		full = q.batch.Size() >= QueryPiecesMost;
		q.any.store(true, std::memory_order_release);
	}
	if (!marked) {
		Memory::MarkGpuWritten(address, bytes); // a CPU read of it waits
	}
	if (full) {
		FlushFullQueries();
	}
	return true;
}

static thread_local std::pair<uint64_t, uint64_t> t_query_clear {0, 0}; // the one that was queued, for TakeQueryClear

bool QueueQueryClear(uint64_t dst, const void* data, uint64_t bytes) {
	t_query_clear = {0, 0};
	if (!BatchesQueries() || bytes < 16u || bytes > QueryBatch::MostBytes || ((dst | bytes) & 3u) != 0) {
		return false;
	}
	auto& q = Queries();
	{
		std::lock_guard lock(q.mutex);
		for (uint64_t piece = dst >> 8u; piece <= (dst + bytes - 1u) >> 8u; piece++) {
			if (!q.known.contains(piece)) {
				return false;
			}
		}
	}
	const auto* words = static_cast<const uint32_t*>(data);
	if (std::any_of(words, words + bytes / 4u, [](uint32_t word) { return word != 0; }) ||
	    !AddToBatch(dst, bytes, [&](QueryBatch& batch, const uint64_t* gpu) { batch.Write(dst, bytes, nullptr, gpu); })) {
		return false;
	}
	t_query_clear = {dst, bytes};
	S().stats.query_clears.fetch_add(1, std::memory_order_relaxed);
	return true;
}

bool TakeQueryClear(uint64_t dst, uint64_t bytes) noexcept {
	const bool queued = bytes != 0 && t_query_clear == std::pair {dst, bytes};
	t_query_clear     = {0, 0};
	return queued;
}

// On the command processor's thread while the draw stage records (events do not wait for it: DrawPacket): nothing
// of the renderer's but what any thread may use. FlushQueryResults does the rest, with the writes.
bool QueryResult(uint64_t address, uint64_t value) {
	constexpr uint64_t Span = QuerySpan;
	if (!OrdersQueries()) {
		return false;
	}
	auto&          q     = Queries();
	const uint64_t first = address >> 8u, last = (address + Span - 1u) >> 8u;
	{
		std::lock_guard lock(q.mutex);
		const auto      recorded = [&](uint64_t piece) {
            const auto it = q.writes.find(piece);
            return it != q.writes.end() && !IsFree(it->second);
		};
		if (BatchesQueries()) {
			if (q.known.size() > 262144) {
				q.known.clear();
			}
			q.known.insert({first, last});
		}
		if (!recorded(first) && !recorded(last) && !q.batch.Touches(address, Span)) {
			return false;
		}
	}
	if (BatchesQueries() && (address & 7u) == 0 &&
	    AddToBatch(address, Span, [&](QueryBatch& batch, const uint64_t* gpu) { batch.Count(address, 16, value, gpu); })) {
		S().stats.query_results.fetch_add(1, std::memory_order_relaxed);
		return true;
	}
	const auto ref = Memory::Resolve(address, Span);
	if (!ref || ref.size < Span) {
		return false;
	}
	Memory::MarkGpuWritten(address, Span); // a CPU read of it waits
	bool full = false;
	{
		std::lock_guard lock(q.mutex);
		q.results.push_back({ref.gpu_address, value});
		q.guests.push_back(address);
		q.pieces.insert(first);
		q.pieces.insert(last);
		full = q.results.size() >= 16384;
		q.any.store(true, std::memory_order_release);
	}
	S().stats.query_results.fetch_add(1, std::memory_order_relaxed);
	if (full) {
		FlushFullQueries();
	}
	return true;
}

static void RecordQueryBatch(const QueryBatch::Taken& taken) {
	constexpr size_t Most     = 4096; // pieces in one kernel: 1.1 MB
	auto             pipeline = Compute::BuiltinPipeline("psm_query_pieces", g_kernels, @"psm_query_pieces");
	if (pipeline == nil) {
		Unsupported("occlusion query batch");
		return;
	}
	@autoreleasepool {
		taken.ForEachRange([](uint64_t address, uint64_t bytes) { NoteGpuWrite(address, bytes); });
		for (size_t at = 0; at < taken.pieces.size(); at += Most) {
			const auto count  = std::min(Most, taken.pieces.size() - at);
			const auto staged = Memory::Upload(taken.pieces.data() + at, count * sizeof(QueryBatch::Piece), 16);
			if (staged.buffer == nil) {
				Unsupported("occlusion query batch");
				return;
			}
			auto encoder = ComputeEncoder();
			BeforeDispatch(encoder, true);
			[encoder setComputePipelineState:pipeline];
			[encoder setBuffer:staged.buffer offset:staged.offset atIndex:0];
			[encoder dispatchThreads:MTLSizeMake(count * 32u, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
		}
	}
	S().stats.query_flushes.fetch_add(1, std::memory_order_relaxed);
}

void FlushQueryResults() {
	auto& q = Queries();
	if (!q.any.load(std::memory_order_acquire)) {
		return;
	}
	std::vector<QueryQueue::Result> results;
	std::vector<uint64_t>           guests;
	QueryBatch::Taken               taken;
	{
		std::lock_guard lock(q.mutex);
		results.swap(q.results);
		guests.swap(q.guests);
		q.pieces.clear();
		taken = q.batch.Take();
		for (const auto guest: taken.guests) {
			q.writes[guest >> 8u] = CurrentTick();
		}
		q.any.store(false, std::memory_order_release);
	}
	if (!taken.pieces.empty()) {
		RecordQueryBatch(taken);
	}
	if (results.empty()) {
		return;
	}
	auto pipeline = Compute::BuiltinPipeline("psm_query", g_kernels, @"psm_query");
	const auto staged = Memory::Upload(results.data(), results.size() * sizeof(QueryQueue::Result), 16);
	if (pipeline == nil || staged.buffer == nil) {
		Unsupported("occlusion query results");
		return;
	}
	@autoreleasepool {
		for (const auto address: guests) { // for this encoder, and this tick
			NoteGpuWrite(address, QuerySpan);
		}
		auto encoder = ComputeEncoder();
		BeforeDispatch(encoder, true);
		[encoder setComputePipelineState:pipeline];
		[encoder setBuffer:staged.buffer offset:staged.offset atIndex:0];
		[encoder dispatchThreads:MTLSizeMake(results.size(), 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	}
	S().stats.query_flushes.fetch_add(1, std::memory_order_relaxed);
}

// --- CPU readback -----------------------------------------------------------------------------

static std::atomic<uint64_t> g_pointer_tick {0}; // the newest tick that stores through pointers
static MemoryHooks g_hooks[2];
static uint32_t    g_hooks_count = 0;

void AddMemoryHooks(const MemoryHooks& hooks) noexcept {
	if (g_hooks_count < std::size(g_hooks)) {
		g_hooks[g_hooks_count++] = hooks;
	}
}

static void PacketWrote() {
	for (uint32_t i = 0; i < g_hooks_count; i++) {
		if (g_hooks[i].packet_wrote != nullptr) {
			g_hooks[i].packet_wrote();
		}
	}
}

void NotePointerWrites() {
	g_pointer_tick.store(CurrentTick(), std::memory_order_relaxed);
	for (uint32_t i = 0; i < g_hooks_count; i++) {
		if (g_hooks[i].wrote_anywhere != nullptr) {
			g_hooks[i].wrote_anywhere();
		}
	}
	if (auto& s = S(); s.marks != nullptr) {
		s.marks->NoteAnywhere(s.encoder_serial + 3u); // (its encoder may not have begun)
	}
}

// The tick a CPU read must wait for because of pointer stores, 0: none (or only counted).
static uint64_t PointerWriteTick() noexcept {
	const auto tick = g_pointer_tick.load(std::memory_order_relaxed);
	if (tick == 0 || IsFree(tick)) {
		return 0;
	}
	static std::atomic<uint64_t> counted {0};
	auto&                        stats = S().stats;
	stats.ptr_reads.fetch_add(1, std::memory_order_relaxed);
	if (counted.exchange(tick, std::memory_order_relaxed) != tick) {
		stats.ptr_ticks.fetch_add(1, std::memory_order_relaxed);
	}
	static const bool wait = EnvBool("NPS5_PSM_PTR_WAIT", false);
	return wait ? tick : 0;
}

// Draws queued for the draw stage write guest memory: settle() records them when the calling thread
// queued them and they may write the range. Null while there are none.
static std::atomic<void (*)(uint64_t, uint64_t)> g_queued_writes {nullptr};

void SetQueuedWrites(void (*settle)(uint64_t address, uint64_t size)) noexcept {
	g_queued_writes.store(settle, std::memory_order_relaxed);
}

static void SettleQueuedWrites(uint64_t address, uint64_t size) noexcept {
	if (const auto settle = g_queued_writes.load(std::memory_order_relaxed); settle != nullptr)
	    [[unlikely]] {
		settle(address, size);
	}
}

bool OnCpuRead(uint64_t address, uint64_t size) {
	SettleQueuedWrites(address, size);
	const auto known = Memory::GpuWriteTick(address, size);
	const auto tick  = std::max(known, PointerWriteTick());
	if (tick == 0 || IsFree(tick)) {
		return false;
	}
	static std::atomic<uint32_t> logged {0};
	if (logged.fetch_add(1, std::memory_order_relaxed) < 12) {
		PSM_LOG("cpu read waits for the GPU: 0x%llx+0x%llx tick %llu (open %llu)",
		        static_cast<unsigned long long>(address), static_cast<unsigned long long>(size),
		        static_cast<unsigned long long>(tick),
		        static_cast<unsigned long long>(CurrentTick()));
		// NPS5_PSM_READ_WHO=1 (off): which reader it was (psm_readwho.h).
		static const bool who = EnvBool("NPS5_PSM_READ_WHO", false);
		if (who) {
			void*      frames[16];
			const int  n       = backtrace(frames, 16);
			char**     symbols = backtrace_symbols(frames, n);
			if (symbols != nullptr) {
				std::vector<std::string> lines(symbols + 1, symbols + n); // (not this function)
				std::free(symbols);
				PSM_LOG("  read by: %s", ReadWho::Chain(lines, 12).c_str());
			}
		}
	}
	if (size <= 8u && known != 0) {
		auto&           s = S();
		std::lock_guard lock(s.labels_mutex);
		if (s.labels.size() < 65536) {
			s.labels.insert(address);
		}
	}
	// NPS5_PSM_READ_WHO_MS=<ms> (off): the call chain of reads that waited at least that long (psm_readwho.h SlowReads).
	static const uint64_t slow_ns = static_cast<uint64_t>(std::max<int64_t>(EnvInt("NPS5_PSM_READ_WHO_MS", 0), 0)) * 1'000'000u;
	void*                 frames[16];
	const int             depth = slow_ns != 0 ? backtrace(frames, 16) : 0;
	const auto start = NowNs();
	Wait(tick, WaitReason::CpuRead);
	{
		auto&           s = S();
		std::lock_guard lock(s.labels_mutex);
		const auto      waited = NowNs() - start;
		if (s.read_waits.size() < 512 || s.read_waits.contains(address)) {
			auto& entry = s.read_waits[address];
			entry.size  = size;
			entry.count++;
			entry.ns += waited;
		}
		static ReadWho::SlowReads slow(slow_ns);
		// NPS5_PSM_READ_WHO_FROM=<presents> (0): only reads from that present on (steady state, not the level's first frames).
		static const uint64_t slow_from = static_cast<uint64_t>(std::max<int64_t>(EnvInt("NPS5_PSM_READ_WHO_FROM", 0), 0));
		if (depth > 1 && GetCounters().presents.load(std::memory_order_relaxed) >= slow_from && slow.Take(address, waited)) {
			if (char** symbols = backtrace_symbols(frames, depth); symbols != nullptr) {
				std::vector<std::string> lines(symbols + 1, symbols + depth);
				std::free(symbols);
				PSM_LOG("slow cpu read 0x%llx+0x%llx waited %.2f ms (tick %llu): %s", static_cast<unsigned long long>(address),
				        static_cast<unsigned long long>(size), static_cast<double>(waited) / 1e6, static_cast<unsigned long long>(tick),
				        ReadWho::Chain(lines, 14).c_str());
			}
		}
	}
	return true;
}

uint64_t PendingWriteTick(uint64_t address, uint64_t size) noexcept {
	SettleQueuedWrites(address, size);
	const auto tick = Memory::GpuWriteTick(address, size);
	return tick != 0 && !IsFree(tick) ? tick : 0;
}

bool GpuWritePending(uint64_t address, uint64_t size) noexcept {
	SettleQueuedWrites(address, size);
	const auto tick = std::max(Memory::GpuWriteTick(address, size), PointerWriteTick());
	return tick != 0 && !IsFree(tick);
}

// --- GDS --------------------------------------------------------------------------------------

uint8_t* GdsData() noexcept {
	auto& s = S();
	return s.gds != nil ? static_cast<uint8_t*>(s.gds.contents) : nullptr;
}

id<MTLBuffer> GdsBuffer() {
	return S().gds;
}

void NoteGdsUse() {
	S().gds_tick.store(CurrentTick(), std::memory_order_relaxed);
}

void ReadGds(uint32_t* dst, uint32_t dw_offset, uint32_t dw_count) {
	const auto offset = uint64_t {dw_offset} * 4u;
	const auto size   = uint64_t {dw_count} * 4u;
	if (dst == nullptr || offset > GdsBytes || size > GdsBytes - offset) {
		Unsupported("gds read out of range");
		return;
	}
	if (GdsPending()) {
		Wait(S().gds_tick.load(std::memory_order_relaxed), WaitReason::Gds);
	}
	std::memcpy(dst, GdsData() + offset, size);
}

static constexpr uint32_t GdsShots     = 64;
static constexpr uint64_t GdsShotBytes = 1024;
static id<MTLBuffer>      g_gds_shots  = nil;
static std::atomic<bool>  g_gds_taken[GdsShots] {};

const uint8_t* SnapshotGds(uint32_t dw_offset, uint32_t dw_count) {
	auto&      s      = S();
	const auto offset = uint64_t {dw_offset} * 4u;
	const auto size   = uint64_t {dw_count} * 4u;
	if (s.gds == nil || size == 0 || size > GdsShotBytes || offset > GdsBytes ||
	    size > GdsBytes - offset) {
		return nullptr;
	}
	if (g_gds_shots == nil) {
		g_gds_shots = [Device() newBufferWithLength:GdsShots * GdsShotBytes
		                                    options:MTLResourceStorageModeShared |
		                                            MTLResourceHazardTrackingModeUntracked];
		if (g_gds_shots == nil) {
			return nullptr;
		}
	}
	for (uint32_t i = 0; i < GdsShots; i++) {
		if (g_gds_taken[i].exchange(true, std::memory_order_acquire)) {
			continue;
		}
		if (!EncodeDwords("psm_copy", g_gds_shots, i * GdsShotBytes, s.gds, offset, 0, dw_count)) {
			g_gds_taken[i].store(false, std::memory_order_release);
			return nullptr;
		}
		NoteGdsUse();
		return static_cast<const uint8_t*>(g_gds_shots.contents) + i * GdsShotBytes;
	}
	return nullptr;
}

void ReleaseGds(const uint8_t* data) noexcept {
	const auto at = static_cast<uint64_t>(data - static_cast<const uint8_t*>(g_gds_shots.contents));
	g_gds_taken[(at / GdsShotBytes) % GdsShots].store(false, std::memory_order_release);
}

// --- hazard tracking --------------------------------------------------------------------------

void NoteGpuRead(uint64_t address, uint64_t size) {
	CheckOwner("NoteGpuRead");
	auto& s = S();
	if ((!s.small_fills.empty() && SmallFillPending(address, size)) ||
	    (!s.held.empty() && HeldTouches(address, address + size, false))) {
		(void)ComputeEncoder(); // ends the open pass; the fills go first
	}
	if (s.plans) {
		s.plan_ranges.push_back({address, address + size, false});
	}
	for (uint32_t i = 0; i < g_hooks_count; i++) {
		if (g_hooks[i].reads != nullptr) [[unlikely]] {
			g_hooks[i].reads(address, size);
		}
	}
	const auto tick = static_cast<uint32_t>(CurrentTick());
	s.activity.fetch_add(1, std::memory_order_relaxed);
	// A frame's draws bind the same few large buffers again and again: their pages say so already.
	struct Noted {
		uint64_t address = 0, size = 0;
		uint32_t tick = 0;
	};
	static Noted known[256]; // recording thread
	auto&        last = known[((address >> 4u) ^ (address >> 14u) ^ size) & 255u];
	if (last.address != address || last.size != size || last.tick != tick) {
		last = {address, size, tick};
		s.read_pages.ForPages(address, size, [&](uint32_t& t) { t = tick; });
	}
	if (s.collects && size != 0) {
		s.dispatch_ranges.push_back({address, address + size, false});
	} else {
		NoteDrawRead(address, size);
	}
}

// NPS5_PSM_WRITE_NOTE_ONCE=1 (off): the ranges noted in this tick and encoder, while nothing read page
// versions of them since (Memory::VersionsReadSince) and no surface changed how it takes buffer writes
// (MemoryNoteEpoch). A range noted again then would bump the versions of pages already bumped for the same
// tick, mark the same tick pending over the same pages and flag the same surfaces: a dispatch writing a
// buffer that others of the same command buffer write too. =2: noted all the same and checked that nothing
// but the versions moved. NPS5_PSM_RESOLVE_LAPS=1 counts the repeats without the word.
struct NotedWrite {
	uint64_t lo = 0, hi = 0, tick = 0, serial = 0, surfaces = 0, note = 0;
};
static NotedWrite g_noted[64]; // the owner thread's

// True: the range was noted as it would be now; the caller leaves Memory::MarkGpuWritten and
// NoteMemoryWritten out.
static bool WriteNotedAlready(const State& s, uint64_t address, uint64_t size) {
	const int once = Memory::WriteNoteOnce();
	if (size == 0 || (once == 0 && !Memory::ResolveLaps())) {
		return false;
	}
	Memory::CountResolve(Memory::ResolveCount::Notes);
	const NotedWrite now {address, address + size, CurrentTick(), s.encoder_serial, MemoryNoteEpoch(), 0};
	auto&            e = g_noted[(address >> 8u ^ size * 0x9e3779b97f4a7c15ull >> 58u) % std::size(g_noted)];
	bool             repeat = e.lo == now.lo && e.hi == now.hi && e.tick == now.tick && e.serial == now.serial &&
	                    e.surfaces == now.surfaces && e.note != 0;
	if (repeat && once != 0 && Memory::VersionsReadSince(address, size, e.note)) {
		Memory::CountResolve(Memory::ResolveCount::NoteResets);
		repeat = false;
	}
	if (!repeat) {
		e      = now;
		e.note = once != 0 ? Memory::BeginWriteNote() : 1; // before the notes the caller makes now
		return false;
	}
	Memory::CountResolve(Memory::ResolveCount::NoteRepeats);
	if (once == 1) {
		return true;
	}
	if (once == 2) {
		// Noted all the same: the pages must already be pending at this tick, and the surfaces must not change.
		const uint64_t pending = Memory::GpuWriteTick(address, size);
		const uint64_t changes = MemoryNoteChanges();
		Memory::MarkGpuWritten(address, size);
		NoteMemoryWritten(address, size);
		Memory::CountResolve(Memory::ResolveCount::NoteShadow);
		if (pending != now.tick || MemoryNoteChanges() != changes) {
			Memory::CountResolve(Memory::ResolveCount::NoteWrong);
			if (static int logged = 0; logged < 8) {
				logged++;
				PSM_LOG("write note once: WRONG 0x%llx+0x%llx tick %llu pending %llu surfaces changed %llu",
				        static_cast<unsigned long long>(address), static_cast<unsigned long long>(size),
				        static_cast<unsigned long long>(now.tick), static_cast<unsigned long long>(pending),
				        static_cast<unsigned long long>(MemoryNoteChanges() - changes));
			}
		}
		return true;
	}
	return false; // (counted only)
}

void NoteGpuWrite(uint64_t address, uint64_t size) {
	CheckOwner("NoteGpuWrite");
	auto& s = S();
	if ((!s.small_fills.empty() && SmallFillPending(address, size)) ||
	    (!s.held.empty() && HeldTouches(address, address + size, true))) {
		(void)ComputeEncoder();
	}
	if (s.plans) {
		s.plan_ranges.push_back({address, address + size, true});
	}
	for (uint32_t i = 0; i < g_hooks_count; i++) {
		if (g_hooks[i].wrote != nullptr) {
			g_hooks[i].wrote(address, size);
		}
	}
	if (!WriteNotedAlready(s, address, size)) {
		static const bool laps = Memory::ResolveLaps();
		const uint64_t    t0   = laps ? NowNs() : 0;
		Memory::MarkGpuWritten(address, size);
		const uint64_t t1 = laps ? NowNs() : 0;
		NoteMemoryWritten(address, size); // a whole target's memory: its texture follows
		if (laps) {
			Memory::CountResolve(Memory::ResolveCount::MarkNs, t1 - t0);
			Memory::CountResolve(Memory::ResolveCount::SurfacesNs, NowNs() - t1);
		}
	}
	if (s.marks != nullptr && !(s.reads != nullptr && s.collects)) { // (a dispatch's: PlanDispatch)
		const bool open = s.compute_open && !s.compute_loose; // else the next one
		s.pending_writes.Add(address, address + size, s.encoder_serial + (open ? 0u : 1u), false, *s.marks);
	}
	if (s.collects && size != 0) {
		s.dispatch_ranges.push_back({address, address + size, true});
	}
}

void NoteImageAccess(uint64_t address, bool write) {
	// One range per texture: two dispatches that name the same one conflict.
	if (auto& s = S(); s.collects) {
		s.dispatch_ranges.push_back({address, address + 1u, write, true});
	}
}

// --- statistics -------------------------------------------------------------------------------

Stats GetStats() noexcept {
	const auto& a = S().stats;
	Stats       r;
	for (int i = 0; i < N<FlushCause>(); i++) r.flushes[i] = a.flushes[i].load();
	for (int i = 0; i < N<WaitReason>(); i++) {
		r.waits[i]   = a.waits[i].load();
		r.wait_ns[i] = a.wait_ns[i].load();
	}
	for (int i = 0; i < N<BarrierKind>(); i++) r.barriers[i] = a.barriers[i].load();
	r.flushes_held    = a.flushes_held.load();
	r.encoder_splits  = a.encoder_splits.load();
	r.memory_barriers = a.memory_barriers.load();
	r.commits         = a.commits.load();
	r.fills_cpu       = a.fills_cpu.load();
	r.fills_gpu       = a.fills_gpu.load();
	r.fills_held      = a.fills_held.load();
	r.copies_cpu      = a.copies_cpu.load();
	r.copies_gpu      = a.copies_gpu.load();
	r.writes_gpu      = a.writes_gpu.load();
	r.query_results   = a.query_results.load();
	r.query_flushes   = a.query_flushes.load();
	r.query_clears    = a.query_clears.load();
	r.writes_cpu      = a.writes_cpu.load();
	r.label_fills     = a.label_fills.load();
	r.gpu_ns          = a.gpu_ns.load();
	r.cb_errors       = a.cb_errors.load();
	r.ptr_reads       = a.ptr_reads.load();
	r.ptr_ticks       = a.ptr_ticks.load();
	r.vertex_waits    = a.vertex_waits.load();
	r.memory_passes   = a.memory_passes.load();
	r.vertex_samples  = a.vertex_samples.load();
	r.vertex_needs    = a.vertex_needs.load();
	r.order_none      = a.order_none.load();
	r.order_older     = a.order_older.load();
	r.order_newest    = a.order_newest.load();
	r.loose_encoders   = a.loose_encoders.load();
	r.loose_dispatches = a.loose_dispatches.load();
	r.loose_none       = a.loose_none.load();
	r.loose_older      = a.loose_older.load();
	r.loose_newest     = a.loose_newest.load();
	r.dispatches_held  = a.dispatches_held.load();
	r.held_across      = a.held_across.load();
	for (int i = 0; i < N<HoldNo>(); i++) r.hold_no[i] = a.hold_no[i].load();
	r.progress_waits   = a.progress_waits.load();
	r.progress_ns      = a.progress_ns.load();
	r.run_ons          = a.run_ons.load();
	for (int i = 0; i < N<VertexWhy>(); i++) r.order_why[i] = a.order_why[i].load();
	return r;
}

int FormatStats(char* out, int size) {
	static constexpr const char* wait_names[]    = {"cpuread", "cpuwrite", "tick", "idle", "lead",
	                                                "upload",  "gds",      "unmap", "shutdown"};
	static constexpr const char* barrier_names[] = {"eop",     "csrel", "acquire", "cspf",
	                                                "pspf",    "dma",   "all"};
	static_assert(std::size(wait_names) == N<WaitReason>());
	static_assert(std::size(barrier_names) == N<BarrierKind>());
	auto&      s   = S();
	const auto now = GetStats();
	const auto& old = s.printed;
	std::string text;
	char        part[96];
	const auto  add = [&](const char* format, auto... args) {
        std::snprintf(part, sizeof(part), format, args...);
        text += part;
	};
	add("commits %llu gpu %.1fms", static_cast<unsigned long long>(now.commits - old.commits),
	    static_cast<double>(now.gpu_ns - old.gpu_ns) / 1e6);
	text += " | waits";
	for (int i = 0; i < N<WaitReason>(); i++) {
		if (const auto n = now.waits[i] - old.waits[i]; n != 0) {
			add(" %s=%llu/%.2fms", wait_names[i], static_cast<unsigned long long>(n),
			    static_cast<double>(now.wait_ns[i] - old.wait_ns[i]) / 1e6);
		}
	}
	if (const auto n = now.progress_waits - old.progress_waits; n != 0) {
		add(" progress=%llu/%.2fms", static_cast<unsigned long long>(n), static_cast<double>(now.progress_ns - old.progress_ns) / 1e6);
	}
	if (const auto n = now.run_ons - old.run_ons; n != 0) {
		add(" run-on=%llu", static_cast<unsigned long long>(n));
	}
	{
		std::lock_guard lock(s.labels_mutex);
		for (int top = 0; top < 4 && !s.read_waits.empty(); top++) {
			const auto worst = std::max_element(
			    s.read_waits.begin(), s.read_waits.end(),
			    [](const auto& a, const auto& b) { return a.second.ns < b.second.ns; });
			add(" [%llx+%llx %llux %.1fms]", static_cast<unsigned long long>(worst->first),
			    static_cast<unsigned long long>(worst->second.size),
			    static_cast<unsigned long long>(worst->second.count),
			    static_cast<double>(worst->second.ns) / 1e6);
			s.read_waits.erase(worst);
		}
		s.read_waits.clear();
	}
	text += " | flush";
	for (int i = 0; i < N<FlushCause>(); i++) {
		if (const auto n = now.flushes[i] - old.flushes[i]; n != 0) {
			add(" %s=%llu", CauseName(static_cast<FlushCause>(i)), static_cast<unsigned long long>(n));
		}
	}
	add(" held=%llu", static_cast<unsigned long long>(now.flushes_held - old.flushes_held));
	text += " | barriers";
	for (int i = 0; i < N<BarrierKind>(); i++) {
		if (const auto n = now.barriers[i] - old.barriers[i]; n != 0) {
			add(" %s=%llu", barrier_names[i], static_cast<unsigned long long>(n));
		}
	}
	add(" splits=%llu mem=%llu", static_cast<unsigned long long>(now.encoder_splits - old.encoder_splits),
	    static_cast<unsigned long long>(now.memory_barriers - old.memory_barriers));
	add(" | fill %llu/%llu/%llu", static_cast<unsigned long long>(now.fills_cpu - old.fills_cpu),
	    static_cast<unsigned long long>(now.fills_gpu - old.fills_gpu),
	    static_cast<unsigned long long>(now.fills_held - old.fills_held));
	if (const auto n = now.dispatches_held - old.dispatches_held; n != 0) {
		add(" held-cs %llu", static_cast<unsigned long long>(n));
	}
	if (S().hold) {
		static constexpr const char* no_names[] = {"plan", "full", "unknown", "indirect", "timed", "pointers", "tick", "busy"};
		static_assert(std::size(no_names) == N<HoldNo>());
		text += " | hold-no";
		for (int i = 0; i < N<HoldNo>(); i++) {
			if (const auto n = now.hold_no[i] - old.hold_no[i]; n != 0) {
				add(" %s=%llu", no_names[i], static_cast<unsigned long long>(n));
			}
		}
		if (const auto n = now.held_across - old.held_across; n != 0) {
			add(" across=%llu", static_cast<unsigned long long>(n));
		}
	}
	add(" label %llu wd-cpu %llu", static_cast<unsigned long long>(now.label_fills - old.label_fills),
	    static_cast<unsigned long long>(now.writes_cpu - old.writes_cpu));
	add(" copy %llu/%llu wd-gpu %llu", static_cast<unsigned long long>(now.copies_cpu - old.copies_cpu),
	    static_cast<unsigned long long>(now.copies_gpu - old.copies_gpu),
	    static_cast<unsigned long long>(now.writes_gpu - old.writes_gpu));
	add(" queries %llu/%llu", static_cast<unsigned long long>(now.query_results - old.query_results),
	    static_cast<unsigned long long>(now.query_flushes - old.query_flushes));
	if (now.query_clears != old.query_clears) {
		add(" (with %llu clears)", static_cast<unsigned long long>(now.query_clears - old.query_clears));
	}
	add(" ptr %llu/%llu", static_cast<unsigned long long>(now.ptr_reads - old.ptr_reads),
	    static_cast<unsigned long long>(now.ptr_ticks - old.ptr_ticks));
	add(" vertex waits %llu mem passes %llu samples %llu/%llu",
	    static_cast<unsigned long long>(now.vertex_waits - old.vertex_waits),
	    static_cast<unsigned long long>(now.memory_passes - old.memory_passes),
	    static_cast<unsigned long long>(now.vertex_samples - old.vertex_samples),
	    static_cast<unsigned long long>(now.vertex_needs - old.vertex_needs));
	if (TracksWrites()) {
		add(" | vertex order: none %llu older %llu newest %llu (", static_cast<unsigned long long>(now.order_none - old.order_none),
		    static_cast<unsigned long long>(now.order_older - old.order_older),
		    static_cast<unsigned long long>(now.order_newest - old.order_newest));
		static constexpr const char* why_names[] = {"range", "input", "index", "args", "image", "pointer", "mesh", "store"};
		for (int i = 0; i < N<VertexWhy>(); i++) {
			if (const auto n = now.order_why[i] - old.order_why[i]; n != 0) {
				add(" %s %llu", why_names[i], static_cast<unsigned long long>(n));
			}
		}
		text += " )";
	}
	if (S().reads != nullptr) {
		add(" | loose kernels: encoders %llu dispatches %llu, waits none %llu older %llu newest %llu",
		    static_cast<unsigned long long>(now.loose_encoders - old.loose_encoders),
		    static_cast<unsigned long long>(now.loose_dispatches - old.loose_dispatches),
		    static_cast<unsigned long long>(now.loose_none - old.loose_none),
		    static_cast<unsigned long long>(now.loose_older - old.loose_older),
		    static_cast<unsigned long long>(now.loose_newest - old.loose_newest));
	}
	if (now.cb_errors != 0) {
		add(" | CB ERRORS %llu", static_cast<unsigned long long>(now.cb_errors));
	}
	s.printed = now;
	const int n = std::snprintf(out, static_cast<size_t>(size), "%s", text.c_str());
	return std::min(n, size - 1);
}

} // namespace Libs::Graphics::Psm::Sync
