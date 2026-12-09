#include "common/limiter.h"

#include "common/flightRec.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

#if defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#endif

namespace Common::Limiter {

namespace L = Libs::Graphics::LimiterLogic;

namespace {

struct CsvRow {
	L::Frame   frame;
	L::Verdict verdict;
};
constexpr size_t kCsvRing = 1024;

// Command-processor-thread state (one thread; no locking).
struct State {
	L::BucketStack   stack;
	uint64_t         window_start = 0;
	bool             started      = false;
	L::PendingQueue  pending;
	uint32_t         frame_index = 0;
	L::RunningMedian median;
	L::Summary       summary;
	uint64_t         report_start  = 0;
	uint64_t         interval_ns   = 10'000'000'000ull;
	bool             warned_no_gpu = false;
	uint64_t         frames_total  = 0;
};

State* g_state_ptr = nullptr; // leaked on purpose: the CP thread may outlive static destruction

L::GpuIntervals       g_gpu;
std::atomic<uint64_t> g_hold_ns {0};
std::atomic<uint64_t> g_queue_age_ns {0};
std::atomic<uint64_t> g_last_present {0};
std::atomic<uint32_t> g_full_drains {0};

// Present intervals: SPSC ring, the present thread produces, the CP thread drains at each frame
// boundary.
constexpr size_t      kPresentRing = 256;
std::atomic<uint64_t> g_present_ring[kPresentRing];
std::atomic<uint64_t> g_present_head {0};
std::atomic<uint64_t> g_present_tail {0};

// CSV: SPSC ring, the CP thread produces, a low-priority thread writes. The mutex only serialises
// the writer thread with the exit flush.
struct Csv {
	FILE*                 file = nullptr;
	CsvRow                rows[kCsvRing] {};
	std::atomic<uint64_t> head {0};
	std::atomic<uint64_t> tail {0};
	std::atomic<uint64_t> dropped {0};
	std::mutex            write_mutex;
};
Csv* g_csv = nullptr;

void CsvDrain(Csv* csv) {
	std::lock_guard lock(csv->write_mutex);
	char            line[768];
	auto            tail = csv->tail.load(std::memory_order_relaxed);
	const auto      head = csv->head.load(std::memory_order_acquire);
	for (; tail != head; tail++) {
		const auto& row = csv->rows[tail % kCsvRing];
		L::FormatCsv(row.frame, row.verdict, line, sizeof(line));
		std::fputs(line, csv->file);
		std::fputc('\n', csv->file);
	}
	csv->tail.store(tail, std::memory_order_release);
	std::fflush(csv->file);
}

void CsvWriter(Csv* csv) {
#if defined(__APPLE__)
	pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0);
#endif
	for (;;) {
		std::this_thread::sleep_for(std::chrono::milliseconds(100));
		CsvDrain(csv);
	}
}

void CsvAtExit() {
	if (g_csv != nullptr) {
		CsvDrain(g_csv);
		if (const auto d = g_csv->dropped.load(); d != 0) {
			std::printf("Limiter: csv dropped %llu rows\n", static_cast<unsigned long long>(d));
			std::fflush(stdout);
		}
	}
}

void CsvPush(const L::Frame& f, const L::Verdict& v) noexcept {
	auto* csv = g_csv;
	if (csv == nullptr) {
		return;
	}
	const auto head = csv->head.load(std::memory_order_relaxed);
	if (head - csv->tail.load(std::memory_order_acquire) >= kCsvRing) {
		csv->dropped.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	csv->rows[head % kCsvRing] = {f, v};
	csv->head.store(head + 1, std::memory_order_release);
}

void Finalize(State& s, L::PendingFrame& p) noexcept {
	auto& f            = p.frame;
	f.gpu_busy_ns      = g_gpu.Busy(p.start, p.end);
	const auto verdict = L::Classify(f, s.median.Median(), s.median.Size());
	s.median.Add(f.window_ns);
	const auto p1 = L::Pack1(f, verdict);
	const auto p2 = L::Pack2(f);
	FlightRec::Rec(FlightRec::EvLimiter, p1.a[0], p1.a[1], p1.a[2], p1.a[3]);
	FlightRec::Rec(FlightRec::EvLimiter2, p2.a[0], p2.a[1], p2.a[2], p2.a[3]);
	s.summary.Add(f, verdict);
	CsvPush(f, verdict);
}

} // namespace

namespace Detail {

bool Init() noexcept {
	const int  parsed = L::ParseSwitch(std::getenv("KYTY_LIMITER"));
	const bool on     = parsed >= 0 ? parsed != 0 : FlightRec::On();
	g_state.store(on ? 1 : 0, std::memory_order_relaxed);
	return on;
}

void Enter(Bucket bucket) noexcept {
	if (auto* s = g_state_ptr) {
		s->stack.Enter(bucket, NowNs());
	}
}

void Exit() noexcept {
	if (auto* s = g_state_ptr) {
		s->stack.Exit(NowNs());
	}
}

void NoteFullDrainSlow() noexcept {
	g_full_drains.fetch_add(1, std::memory_order_relaxed);
}

} // namespace Detail

uint64_t NowNs() noexcept {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                 std::chrono::steady_clock::now().time_since_epoch())
	                                 .count());
}

void AttachCpThread() noexcept {
	if (!Enabled()) {
		return;
	}
	auto* s = new State();
	if (const char* ms = std::getenv("KYTY_LIMITER_INTERVAL_MS"); ms != nullptr && ms[0] != '\0') {
		const auto v   = std::strtoull(ms, nullptr, 10);
		s->interval_ns = std::clamp<uint64_t>(v, 250, 600000) * 1'000'000ull;
	}
	if (const char* path = std::getenv("KYTY_LIMITER_LOG");
	    path != nullptr && path[0] != '\0' && g_csv == nullptr) {
		if (FILE* f = std::fopen(path, "w")) {
			auto* csv = new Csv();
			csv->file = f;
			std::fprintf(f, "%s\n", L::CsvHeader());
			g_csv = csv;
			std::thread(CsvWriter, csv).detach();
			std::atexit(CsvAtExit);
		}
	}
	g_state_ptr  = s;
	Detail::t_cp = true;
	std::printf("Limiter: on (interval %llu ms%s)\n",
	            static_cast<unsigned long long>(s->interval_ns / 1'000'000ull),
	            g_csv != nullptr ? ", csv" : "");
	std::fflush(stdout);
}

void NoteFrame() noexcept {
	if (!Detail::t_cp) {
		return;
	}
	auto&      s   = *g_state_ptr;
	const auto now = NowNs();
	s.stack.Flush(now);
	// Present intervals seen since the last boundary: all of them go to the summary.
	uint64_t last_present = 0;
	{
		auto       tail = g_present_tail.load(std::memory_order_relaxed);
		const auto head = g_present_head.load(std::memory_order_acquire);
		if (head - tail > kPresentRing) {
			tail = head - kPresentRing;
		}
		for (; tail != head; tail++) {
			last_present = g_present_ring[tail % kPresentRing].load(std::memory_order_relaxed);
			s.summary.AddInterval(last_present);
		}
		g_present_tail.store(tail, std::memory_order_relaxed);
	}
	if (!s.started) {
		s.started      = true;
		s.window_start = now;
		s.report_start = now;
		s.stack.ResetCounts();
		return;
	}
	L::PendingFrame closed;
	closed.frame              = {};
	closed.frame.ns           = s.stack.ns;
	closed.frame.window_ns    = now - s.window_start;
	closed.frame.hold_ns      = g_hold_ns.exchange(0, std::memory_order_relaxed);
	closed.frame.queue_age_ns = g_queue_age_ns.exchange(0, std::memory_order_relaxed);
	closed.frame.present_ns   = last_present;
	closed.frame.full_drains  = g_full_drains.exchange(0, std::memory_order_relaxed);
	closed.frame.unmaps       = s.stack.calls[static_cast<size_t>(Bucket::WaitUnmap)];
	closed.frame.index        = ++s.frame_index;
	closed.start              = s.window_start;
	closed.end                = now;
	// A frame is finalized once the GPU-busy intervals of its window have been observed (or after
	// kFinalizeTimeoutFrames boundaries when the GPU pushes nothing).
	s.pending.Push(closed, g_gpu.NewestEnd(), [&](L::PendingFrame& p) { Finalize(s, p); });
	s.window_start = now;
	s.stack.ResetCounts();
	if (now - s.report_start >= s.interval_ns && !s.summary.Empty()) {
		s.summary.gpu_source = g_gpu.NewestEnd() != 0;
		if (!s.summary.gpu_source && !s.warned_no_gpu) {
			s.warned_no_gpu = true;
			std::printf("Limiter: no GPU-busy source (KYTY_EOP_TIMESTAMPS=cbtime is off): gpu n/a, "
			            "the GPU verdict is disabled\n");
		}
		if (g_csv != nullptr) {
			s.summary.csv_dropped = g_csv->dropped.load(std::memory_order_relaxed);
		}
		char line[1024];
		L::FormatSummary(s.summary, line, sizeof(line));
		std::printf("%s\n", line);
		std::fflush(stdout);
		s.summary.Reset();
		s.report_start = now;
	}
}

void NoteGpuBusyRef(uint64_t begin, uint64_t end, uint64_t now) noexcept {
	if (!Enabled()) {
		return;
	}
	const auto steady = static_cast<int64_t>(NowNs());
	const auto conv   = [&](uint64_t t) {
		return static_cast<uint64_t>(t <= now ? steady - static_cast<int64_t>(now - t) * 10
		                                      : steady + static_cast<int64_t>(t - now) * 10);
	};
	g_gpu.Push(conv(begin), conv(end));
}

void NoteHold(uint64_t ns) noexcept {
	if (Enabled()) {
		g_hold_ns.fetch_add(ns, std::memory_order_relaxed);
	}
}

void NotePresented() noexcept {
	if (!Enabled()) {
		return;
	}
	const auto now  = NowNs();
	const auto prev = g_last_present.exchange(now, std::memory_order_relaxed);
	if (prev != 0) {
		const auto head = g_present_head.load(std::memory_order_relaxed);
		g_present_ring[head % kPresentRing].store(now - prev, std::memory_order_relaxed);
		g_present_head.store(head + 1, std::memory_order_release);
	}
}

void NoteQueueAge(uint64_t enqueue_ns) noexcept {
	if (!Detail::t_cp || enqueue_ns == 0) {
		return;
	}
	const auto now = NowNs();
	if (now > enqueue_ns && g_queue_age_ns.load(std::memory_order_relaxed) == 0) {
		g_queue_age_ns.store(now - enqueue_ns, std::memory_order_relaxed);
	}
}

} // namespace Common::Limiter
