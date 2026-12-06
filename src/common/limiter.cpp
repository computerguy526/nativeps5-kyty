#include "common/limiter.h"

#include "common/flightRec.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace Common::Limiter {

namespace L = Libs::Graphics::LimiterLogic;

namespace {

constexpr size_t kMaxDepth = 8;

struct Open {
	L::Bucket bucket;
	uint64_t  start;
	uint64_t  child;
};

struct CsvRow {
	L::Frame   frame;
	L::Verdict verdict;
};
constexpr size_t kCsvRing = 1024;

// Command-processor-thread state (one thread; no locking).
struct State {
	Open                       stack[kMaxDepth] {};
	uint32_t                   depth     = 0;
	uint64_t                   window_start = 0;
	bool                       started   = false;
	L::Frame                   cur {};
	L::Frame                   pending {};
	uint64_t                   pending_start = 0, pending_end = 0;
	bool                       have_pending = false;
	uint32_t                   frame_index  = 0;
	L::RunningMedian           median;
	L::Summary                 summary;
	uint64_t                   report_start = 0;
	uint64_t                   interval_ns  = 10'000'000'000ull;
	std::array<uint32_t, L::BucketCount> calls {};
};

State* g_state_ptr = nullptr; // leaked on purpose: the CP thread may outlive static destruction

L::GpuIntervals          g_gpu;
std::atomic<uint64_t>    g_hold_ns {0};
std::atomic<uint64_t>    g_queue_age_ns {0};
std::atomic<uint64_t>    g_present_ns {0};
std::atomic<uint64_t>    g_last_present {0};
std::atomic<uint32_t>    g_full_drains {0};

// CSV: SPSC ring, CP thread produces, a low-priority thread writes.
struct Csv {
	FILE*                 file = nullptr;
	CsvRow                rows[kCsvRing] {};
	std::atomic<uint64_t> head {0};
	std::atomic<uint64_t> tail {0};
	std::atomic<uint64_t> dropped {0};
};
Csv* g_csv = nullptr;

void CsvWriter(Csv* csv) {
	char line[768];
	for (;;) {
		std::this_thread::sleep_for(std::chrono::milliseconds(100));
		auto tail = csv->tail.load(std::memory_order_relaxed);
		const auto head = csv->head.load(std::memory_order_acquire);
		for (; tail != head; tail++) {
			const auto& row = csv->rows[tail % kCsvRing];
			L::FormatCsv(row.frame, row.verdict, line, sizeof(line));
			std::fputs(line, csv->file);
			std::fputc('\n', csv->file);
		}
		csv->tail.store(tail, std::memory_order_release);
		std::fflush(csv->file);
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

// Charge the time every open scope has accumulated up to `now`, then restart them at `now`.
void Flush(State& s, uint64_t now) noexcept {
	const uint32_t depth = std::min<uint32_t>(s.depth, kMaxDepth);
	for (uint32_t i = depth; i-- > 0;) {
		auto&      o   = s.stack[i];
		const auto dur = now - o.start;
		s.cur.ns[static_cast<size_t>(o.bucket)] += dur - std::min(dur, o.child);
		if (i != 0) {
			s.stack[i - 1].child += dur;
		}
	}
	for (uint32_t i = 0; i < depth; i++) {
		s.stack[i].start = now;
		s.stack[i].child = 0;
	}
}

void Finalize(State& s) noexcept {
	auto& f = s.pending;
	f.gpu_busy_ns = g_gpu.Busy(s.pending_start, s.pending_end);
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
	const char*              env = std::getenv("KYTY_LIMITER");
	int                      on  = 0;
	if (env != nullptr && env[0] != '\0') {
		on = env[0] != '0' ? 1 : 0;
	} else {
		on = FlightRec::On() ? 1 : 0;
	}
	g_state.store(on, std::memory_order_relaxed);
	return on != 0;
}

void Enter(Bucket bucket) noexcept {
	auto* s = g_state_ptr;
	if (s == nullptr) {
		return;
	}
	s->calls[static_cast<size_t>(bucket)]++;
	if (s->depth < kMaxDepth) {
		s->stack[s->depth] = {bucket, NowNs(), 0};
	}
	s->depth++;
}

void Exit() noexcept {
	auto* s = g_state_ptr;
	if (s == nullptr || s->depth == 0) {
		return;
	}
	s->depth--;
	if (s->depth >= kMaxDepth) {
		return; // an overflowed scope was never pushed
	}
	const auto& o   = s->stack[s->depth];
	const auto  dur = NowNs() - o.start;
	s->cur.ns[static_cast<size_t>(o.bucket)] += dur - std::min(dur, o.child);
	if (s->depth != 0) {
		s->stack[s->depth - 1].child += dur;
	}
}

void NoteFullDrainSlow() noexcept {
	g_full_drains.fetch_add(1, std::memory_order_relaxed);
}

} // namespace Detail

uint64_t NowNs() noexcept {
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

void AttachCpThread() noexcept {
	if (!Enabled()) {
		return;
	}
	auto* s = new State();
	if (const char* ms = std::getenv("KYTY_LIMITER_INTERVAL_MS"); ms != nullptr && ms[0] != '\0') {
		const auto v = std::strtoull(ms, nullptr, 10);
		s->interval_ns = std::clamp<uint64_t>(v, 250, 600000) * 1'000'000ull;
	}
	if (const char* path = std::getenv("KYTY_LIMITER_LOG"); path != nullptr && path[0] != '\0' && g_csv == nullptr) {
		if (FILE* f = std::fopen(path, "w")) {
			auto* csv = new Csv();
			csv->file = f;
			std::fprintf(f, "%s\n", L::CsvHeader());
			g_csv = csv;
			std::thread(CsvWriter, csv).detach();
		}
	}
	g_state_ptr      = s;
	Detail::t_cp     = true;
	std::printf("Limiter: on (interval %llu ms%s)\n", static_cast<unsigned long long>(s->interval_ns / 1'000'000ull),
	            g_csv != nullptr ? ", csv" : "");
}

void NoteFrame() noexcept {
	if (!Detail::t_cp) {
		return;
	}
	auto& s   = *g_state_ptr;
	const auto now = NowNs();
	Flush(s, now);
	if (!s.started) {
		s.started      = true;
		s.window_start = now;
		s.report_start = now;
		s.cur          = {};
		s.calls        = {};
		return;
	}
	L::Frame closed = s.cur;
	closed.window_ns   = now - s.window_start;
	closed.hold_ns     = g_hold_ns.exchange(0, std::memory_order_relaxed);
	closed.queue_age_ns = g_queue_age_ns.exchange(0, std::memory_order_relaxed);
	closed.present_ns  = g_present_ns.load(std::memory_order_relaxed);
	closed.full_drains = g_full_drains.exchange(0, std::memory_order_relaxed);
	closed.unmaps      = s.calls[static_cast<size_t>(Bucket::WaitUnmap)];
	closed.index       = ++s.frame_index;
	// The previous frame is finalized one boundary late: its command buffers' completions (the GPU
	// intervals) are observed after the frame closed.
	if (s.have_pending) {
		Finalize(s);
	}
	s.pending       = closed;
	s.pending_start = s.window_start;
	s.pending_end   = now;
	s.have_pending  = true;
	s.window_start  = now;
	s.cur           = {};
	s.calls         = {};
	if (now - s.report_start >= s.interval_ns && !s.summary.Empty()) {
		char line[1024];
		L::FormatSummary(s.summary, line, sizeof(line));
		std::printf("%s\n", line);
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
		return static_cast<uint64_t>(t <= now ? steady - static_cast<int64_t>(now - t) * 10 : steady + static_cast<int64_t>(t - now) * 10);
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
		g_present_ns.store(now - prev, std::memory_order_relaxed);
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
