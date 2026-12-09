#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_LIMITERLOGIC_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_LIMITERLOGIC_H_

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>

// KYTY_LIMITER (common/limiter.h): what limited each frame. This header is the pure part, runtime
// free (no clock, no logging, no flight recorder), so the unit tests drive it with synthetic
// frames: buckets, the per-frame verdict, the running median, GPU-interval clipping, the two
// flight-recorder events' packing and the 10 s summary line.
//
// A frame is the window between two command-processor frame boundaries. Every bucket is wall time
// of the command-processor thread inside that window (exclusive of nested buckets), so the buckets
// plus `work` add up to the window.
namespace Libs::Graphics::LimiterLogic {

enum class Bucket : uint8_t {
	WaitDrain,     // CP blocked in MasterSemaphore::Wait, by Profiler::CurrentGpuWaitReason:
	WaitUnmap,     //   readback drain, unmap, occlusion publication, predication, GDS, other,
	WaitOcclusion, // BDA write settles (nps5 lazyset P0)
	WaitPredication,
	WaitGds,
	WaitOther,
	WaitBda,
	WaitLead, // the KYTY_CP_LEAD_MAX_MS bound (GPU evidence, never SYNC)
	Idle,     // no submission or command at all
	Blocked,  // every queue suspended on a wait
	Starved,  // the sequencer has not parsed the next op yet
	HeadWait, // waiting for a DrawPrep worker
	RecWait,  // recorder drains, ring-space waits, submit-dependency waits
	Compile,  // blocked on a shader / pipeline build
	Lock,     // reserved (VirtualRanges mutex); not hooked yet
	Count
};
constexpr size_t BucketCount  = static_cast<size_t>(Bucket::Count);
constexpr size_t kWaitReasons = 7; // WaitDrain .. WaitBda are the reasons, in this order

[[nodiscard]] constexpr bool IsGpuWait(Bucket b) noexcept {
	return static_cast<size_t>(b) < kWaitReasons;
}

[[nodiscard]] constexpr const char* BucketName(size_t b) noexcept {
	constexpr const char* names[] = {
	    "drain", "unmap",   "occlusion", "predication", "gds",     "other",   "bda",  "lead",
	    "idle",  "blocked", "starved",   "headwait",    "recwait", "compile", "lock", "work"};
	return b <= BucketCount ? names[b] : "?";
}

enum class Kind : uint8_t { Mixed, Gpu, Cp, Sync, Guest, Cap, Hitch, Count };

[[nodiscard]] constexpr const char* KindName(Kind k) noexcept {
	constexpr const char* names[] = {"MIXED", "GPU", "CP", "SYNC", "GUEST", "CAP", "HITCH"};
	return static_cast<size_t>(k) < static_cast<size_t>(Kind::Count) ? names[static_cast<size_t>(k)]
	                                                                 : "?";
}

// Thresholds, shares of the window W (smooth-design-2026-12-06 section 4).
constexpr double   kGpuShare       = 0.90;
constexpr double   kSyncShare      = 0.20;
constexpr double   kCpShare        = 0.80;
constexpr double   kGuestShare     = 0.25;
constexpr double   kCapShare       = 0.15;
constexpr double   kHitchFactor    = 2.0;
constexpr uint64_t kHitchAddNs     = 25'000'000;
constexpr size_t   kMedianFrames   = 120;
constexpr size_t   kHitchMinFrames = 16; // warm-up: the median of fewer frames is not trusted

// One closed frame: the window, the buckets, and the side readings.
struct Frame {
	uint64_t                          window_ns = 0;
	std::array<uint64_t, BucketCount> ns {};
	uint64_t                          gpu_busy_ns  = 0; // clipped to the window
	uint64_t                          hold_ns      = 0; // flip held by a frame limit / pacer
	uint64_t                          queue_age_ns = 0; // guest submit to CP start
	uint64_t                          present_ns   = 0; // present interval seen in the window
	uint32_t                          full_drains  = 0;
	uint32_t                          unmaps       = 0;
	uint32_t                          index        = 0;

	[[nodiscard]] uint64_t Accounted() const noexcept {
		uint64_t sum = 0;
		for (const auto v: ns) {
			sum += v;
		}
		return sum;
	}
	// The window minus every bucket (never negative: a bucket overrun is clamped away).
	[[nodiscard]] uint64_t Work() const noexcept {
		const auto sum = Accounted();
		return sum >= window_ns ? 0 : window_ns - sum;
	}
	// GPU waits without the lead bound.
	[[nodiscard]] uint64_t GpuWaits() const noexcept {
		uint64_t sum = 0;
		for (size_t i = 0; i < kWaitReasons; i++) {
			sum += ns[i];
		}
		return sum;
	}
	[[nodiscard]] uint64_t GuestIdle() const noexcept {
		return ns[static_cast<size_t>(Bucket::Idle)] + ns[static_cast<size_t>(Bucket::Starved)] +
		       ns[static_cast<size_t>(Bucket::Blocked)];
	}
};

struct Verdict {
	Kind    kind = Kind::Mixed;
	uint8_t reason =
	    0; // SYNC: the top wait reason (Bucket index); HITCH: largest bucket (BucketCount = work)
};

// Index of the largest GPU-wait bucket (WaitDrain when all are zero).
[[nodiscard]] inline uint8_t TopWait(const Frame& f) noexcept {
	size_t best = 0;
	for (size_t i = 1; i < kWaitReasons; i++) {
		if (f.ns[i] > f.ns[best]) {
			best = i;
		}
	}
	return static_cast<uint8_t>(best);
}

// Largest bucket including `work` (index BucketCount).
[[nodiscard]] inline uint8_t LargestBucket(const Frame& f) noexcept {
	size_t   best  = BucketCount;
	uint64_t value = f.Work();
	for (size_t i = 0; i < BucketCount; i++) {
		if (f.ns[i] > value) {
			value = f.ns[i];
			best  = i;
		}
	}
	return static_cast<uint8_t>(best);
}

// median_ns: running median of the previous frames' windows, samples: how many it holds. First
// match wins: HITCH, CAP, GPU, SYNC, CP, GUEST, MIXED.
[[nodiscard]] inline Verdict Classify(const Frame& f, uint64_t median_ns, size_t samples) noexcept {
	const auto W = static_cast<double>(f.window_ns);
	if (f.window_ns == 0) {
		return {};
	}
	if (samples >= kHitchMinFrames && median_ns != 0 &&
	    f.window_ns >
	        std::max<uint64_t>(static_cast<uint64_t>(kHitchFactor * static_cast<double>(median_ns)),
	                           median_ns + kHitchAddNs)) {
		return {Kind::Hitch, LargestBucket(f)};
	}
	if (static_cast<double>(f.hold_ns) >= kCapShare * W) {
		return {Kind::Cap, 0};
	}
	if (static_cast<double>(f.gpu_busy_ns) >= kGpuShare * W) {
		return {Kind::Gpu, 0};
	}
	if (static_cast<double>(f.GpuWaits()) >= kSyncShare * W) {
		return {Kind::Sync, TopWait(f)};
	}
	const auto cp = f.Work() + f.ns[static_cast<size_t>(Bucket::HeadWait)] +
	                f.ns[static_cast<size_t>(Bucket::RecWait)] +
	                f.ns[static_cast<size_t>(Bucket::Lock)];
	if (static_cast<double>(cp) >= kCpShare * W) {
		return {Kind::Cp, 0};
	}
	if (static_cast<double>(f.GuestIdle()) >= kGuestShare * W) {
		return {Kind::Guest, 0};
	}
	return {};
}

// Running median of the last kMedianFrames windows: a sorted array plus the arrival order, so a
// frame costs a binary search and a memmove of at most 120 words.
class RunningMedian {
public:
	void Add(uint64_t value) noexcept {
		if (m_count == kMedianFrames) {
			const auto old = m_order[m_next];
			const auto at  = std::lower_bound(m_sorted.begin(),
			                                  m_sorted.begin() + static_cast<long>(m_count), old);
			std::move(at + 1, m_sorted.begin() + static_cast<long>(m_count), at);
			m_count--;
		}
		const auto at = std::lower_bound(m_sorted.begin(),
		                                 m_sorted.begin() + static_cast<long>(m_count), value);
		std::move_backward(at, m_sorted.begin() + static_cast<long>(m_count),
		                   m_sorted.begin() + static_cast<long>(m_count) + 1);
		*at             = value;
		m_order[m_next] = value;
		m_next          = (m_next + 1) % kMedianFrames;
		m_count++;
	}
	[[nodiscard]] size_t   Size() const noexcept { return m_count; }
	[[nodiscard]] uint64_t Median() const noexcept {
		return m_count == 0 ? 0 : m_sorted[m_count / 2];
	}

private:
	std::array<uint64_t, kMedianFrames> m_sorted {};
	std::array<uint64_t, kMedianFrames> m_order {};
	size_t                              m_count = 0;
	size_t                              m_next  = 0;
};

// GPU-busy intervals [begin, end) in ns on the limiter clock, clipped to a window. The producer
// (any thread, but one at a time) pushes; the command-processor thread asks for a window. An
// interval that spans two windows contributes to each only its part inside; intervals are
// disjoint by construction (command-buffer groups chain), overlaps are merged defensively.
class GpuIntervals {
public:
	static constexpr size_t kCapacity = 1024;

	void Push(uint64_t begin, uint64_t end) noexcept {
		if (end <= begin) {
			return;
		}
		const auto h = m_head.load(std::memory_order_relaxed);
		m_begin[h % kCapacity].store(begin, std::memory_order_relaxed);
		m_end[h % kCapacity].store(end, std::memory_order_relaxed);
		if (end > m_newest.load(std::memory_order_relaxed)) {
			m_newest.store(end, std::memory_order_relaxed);
		}
		m_head.store(h + 1, std::memory_order_release);
	}
	// The latest interval end seen (0: nothing was ever pushed, i.e. no GPU-busy source).
	[[nodiscard]] uint64_t NewestEnd() const noexcept {
		return m_newest.load(std::memory_order_relaxed);
	}
	// Busy ns inside [ws, we): newest to oldest, stopping at the first interval that ended before
	// the window; overlapping intervals are merged.
	[[nodiscard]] uint64_t Busy(uint64_t ws, uint64_t we) const noexcept {
		if (we <= ws) {
			return 0;
		}
		const auto head = m_head.load(std::memory_order_acquire);
		const auto n    = std::min<uint64_t>(head, kCapacity);
		uint64_t   sum = 0, cursor = we;
		for (uint64_t i = head; i-- > head - n;) {
			const auto b = m_begin[i % kCapacity].load(std::memory_order_relaxed);
			const auto e = m_end[i % kCapacity].load(std::memory_order_relaxed);
			if (e <= ws) {
				break;
			}
			if (b >= cursor) {
				continue;
			}
			const auto hi = std::min(e, cursor);
			const auto lo = std::max(b, ws);
			if (hi > lo) {
				sum += hi - lo;
			}
			cursor = std::min(cursor, b);
		}
		return sum;
	}

private:
	std::array<std::atomic<uint64_t>, kCapacity> m_begin {};
	std::array<std::atomic<uint64_t>, kCapacity> m_end {};
	std::atomic<uint64_t>                        m_head {0};
	std::atomic<uint64_t>                        m_newest {0};
};

// Frames wait for the GPU-busy intervals of their window (completions are seen after the window
// closed). A frame is released once the newest interval end reaches the frame's end, after
// kFinalizeTimeoutFrames more boundaries (an idle GPU pushes nothing), or when the queue is full.
constexpr uint32_t kFinalizeTimeoutFrames = 3;
struct PendingFrame {
	Frame    frame;
	uint64_t start = 0, end = 0;
	uint32_t age = 0;
};
class PendingQueue {
public:
	static constexpr size_t kCapacity = 4;
	// Adds a closed frame and calls finalize(PendingFrame&) for every frame that is ready, in
	// order.
	template <typename Fn>
	void Push(const PendingFrame& frame, uint64_t newest_end, Fn&& finalize) {
		for (size_t i = 0; i < m_count; i++) {
			m_items[(m_first + i) % kCapacity].age++;
		}
		if (m_count == kCapacity) {
			Pop(finalize);
		}
		m_items[(m_first + m_count) % kCapacity] = frame;
		m_count++;
		while (m_count != 0) {
			auto& front = m_items[m_first];
			if (newest_end >= front.end || front.age >= kFinalizeTimeoutFrames) {
				Pop(finalize);
			} else {
				break;
			}
		}
	}
	[[nodiscard]] size_t Size() const noexcept { return m_count; }

private:
	template <typename Fn>
	void Pop(Fn&& finalize) {
		finalize(m_items[m_first]);
		m_first = (m_first + 1) % kCapacity;
		m_count--;
	}
	std::array<PendingFrame, kCapacity> m_items {};
	size_t                              m_first = 0, m_count = 0;
};

// Exclusive timed regions of one thread (the command processor): a nested region's time leaves its
// parent, so the buckets add up to the wall time. The clock is passed in (tests drive it).
class BucketStack {
public:
	static constexpr uint32_t kMaxDepth = 8;

	void Enter(Bucket bucket, uint64_t now) noexcept {
		calls[static_cast<size_t>(bucket)]++;
		if (m_depth < kMaxDepth) {
			m_stack[m_depth] = {bucket, now, 0};
		}
		m_depth++;
	}
	void Exit(uint64_t now) noexcept {
		if (m_depth == 0) {
			return;
		}
		m_depth--;
		if (m_depth >= kMaxDepth) {
			return; // an overflowed region was never pushed
		}
		const auto& o   = m_stack[m_depth];
		const auto  dur = now - o.start;
		ns[static_cast<size_t>(o.bucket)] += dur - std::min(dur, o.child);
		if (m_depth != 0) {
			m_stack[m_depth - 1].child += dur;
		}
	}
	// Charges the open regions up to `now` and restarts them there (a frame boundary inside a
	// region).
	void Flush(uint64_t now) noexcept {
		const uint32_t depth = std::min(m_depth, kMaxDepth);
		for (uint32_t i = depth; i-- > 0;) {
			auto&      o   = m_stack[i];
			const auto dur = now - o.start;
			ns[static_cast<size_t>(o.bucket)] += dur - std::min(dur, o.child);
			if (i != 0) {
				m_stack[i - 1].child += dur;
			}
		}
		for (uint32_t i = 0; i < depth; i++) {
			m_stack[i].start = now;
			m_stack[i].child = 0;
		}
	}
	[[nodiscard]] uint32_t Depth() const noexcept { return m_depth; }
	void                   ResetCounts() noexcept {
		ns    = {};
		calls = {};
	}

	std::array<uint64_t, BucketCount> ns {};
	std::array<uint32_t, BucketCount> calls {};

private:
	struct Open {
		Bucket   bucket;
		uint64_t start;
		uint64_t child;
	};
	std::array<Open, kMaxDepth> m_stack {};
	uint32_t                    m_depth = 0;
};

// KYTY_LIMITER value: unset/empty = default, "0", "off", "false", "no" (any case) = off, anything
// else on.
[[nodiscard]] inline int ParseSwitch(const char* value) noexcept {
	if (value == nullptr || value[0] == '\0') {
		return -1;
	}
	const auto eq = [&](const char* word) {
		size_t i = 0;
		for (; word[i] != '\0'; i++) {
			const char c = value[i];
			if ((c >= 'A' && c <= 'Z' ? c + 32 : c) != word[i]) {
				return false;
			}
		}
		return value[i] == '\0';
	};
	return eq("0") || eq("off") || eq("false") || eq("no") ? 0 : 1;
}

// --- flight recorder packing (EvLimiter, EvLimiter2) ---
constexpr uint64_t Sat32(uint64_t us) noexcept {
	return us > 0xFFFFFFFFull ? 0xFFFFFFFFull : us;
}
constexpr uint64_t Sat16(uint64_t v) noexcept {
	return v > 0xFFFFull ? 0xFFFFull : v;
}

struct Packed {
	uint64_t a[4] {};
};
struct Event1 {
	uint64_t frame = 0, window_us = 0, work_us = 0, wait_us = 0, guest_us = 0, gpu_us = 0,
	         hold_us = 0;
	uint8_t  verdict = 0, reason = 0, hitch = 0;
};
struct Event2 {
	uint64_t top_wait_us = 0, full_drains = 0, unmaps = 0, compile_us = 0, lock_us = 0,
	         queue_age_us = 0, guest_cpu_us = 0, present_us = 0, draws = 0;
};

// a0 frame (low 40 bits) | hitch bucket << 40 | top reason << 48 | verdict << 56
[[nodiscard]] constexpr Packed Pack(const Event1& e) noexcept {
	Packed p;
	p.a[0] = (e.frame & 0xFFFFFFFFFFull) | (static_cast<uint64_t>(e.hitch) << 40) |
	         (static_cast<uint64_t>(e.reason) << 48) | (static_cast<uint64_t>(e.verdict) << 56);
	p.a[1] = Sat32(e.window_us) | (Sat32(e.work_us) << 32);
	p.a[2] = Sat32(e.wait_us) | (Sat32(e.guest_us) << 32);
	p.a[3] = Sat32(e.gpu_us) | (Sat32(e.hold_us) << 32);
	return p;
}
[[nodiscard]] constexpr Event1 Unpack1(const Packed& p) noexcept {
	Event1 e;
	e.frame     = p.a[0] & 0xFFFFFFFFFFull;
	e.hitch     = static_cast<uint8_t>((p.a[0] >> 40) & 0xFF);
	e.reason    = static_cast<uint8_t>((p.a[0] >> 48) & 0xFF);
	e.verdict   = static_cast<uint8_t>(p.a[0] >> 56);
	e.window_us = p.a[1] & 0xFFFFFFFFull;
	e.work_us   = p.a[1] >> 32;
	e.wait_us   = p.a[2] & 0xFFFFFFFFull;
	e.guest_us  = p.a[2] >> 32;
	e.gpu_us    = p.a[3] & 0xFFFFFFFFull;
	e.hold_us   = p.a[3] >> 32;
	return e;
}
// a0 top-wait us | full drains << 32 | unmaps << 48, a1 compile us | lock us << 32,
// a2 queue age us | guest cpu us << 32, a3 present interval us | draws << 32
[[nodiscard]] constexpr Packed Pack(const Event2& e) noexcept {
	Packed p;
	p.a[0] = Sat32(e.top_wait_us) & 0xFFFFFFFFull;
	p.a[0] = p.a[0] | (Sat16(e.full_drains) << 32) | (Sat16(e.unmaps) << 48);
	p.a[1] = Sat32(e.compile_us) | (Sat32(e.lock_us) << 32);
	p.a[2] = Sat32(e.queue_age_us) | (Sat32(e.guest_cpu_us) << 32);
	p.a[3] = Sat32(e.present_us) | (Sat32(e.draws) << 32);
	return p;
}
[[nodiscard]] constexpr Event2 Unpack2(const Packed& p) noexcept {
	Event2 e;
	e.top_wait_us  = p.a[0] & 0xFFFFFFFFull;
	e.full_drains  = (p.a[0] >> 32) & 0xFFFF;
	e.unmaps       = p.a[0] >> 48;
	e.compile_us   = p.a[1] & 0xFFFFFFFFull;
	e.lock_us      = p.a[1] >> 32;
	e.queue_age_us = p.a[2] & 0xFFFFFFFFull;
	e.guest_cpu_us = p.a[2] >> 32;
	e.present_us   = p.a[3] & 0xFFFFFFFFull;
	e.draws        = p.a[3] >> 32;
	return e;
}

[[nodiscard]] inline Packed Pack1(const Frame& f, const Verdict& v) noexcept {
	Event1 e;
	e.frame     = f.index;
	e.window_us = f.window_ns / 1000;
	e.work_us   = f.Work() / 1000;
	e.wait_us   = f.GpuWaits() / 1000;
	e.guest_us  = f.GuestIdle() / 1000;
	e.gpu_us    = f.gpu_busy_ns / 1000;
	e.hold_us   = f.hold_ns / 1000;
	e.verdict   = static_cast<uint8_t>(v.kind);
	e.reason    = v.kind == Kind::Sync ? v.reason : (v.kind == Kind::Hitch ? TopWait(f) : 0);
	e.hitch     = v.kind == Kind::Hitch ? v.reason : 0;
	return Pack(e);
}
[[nodiscard]] inline Packed Pack2(const Frame& f) noexcept {
	Event2 e;
	e.top_wait_us  = f.ns[TopWait(f)] / 1000;
	e.full_drains  = f.full_drains;
	e.unmaps       = f.unmaps;
	e.compile_us   = f.ns[static_cast<size_t>(Bucket::Compile)] / 1000;
	e.lock_us      = f.ns[static_cast<size_t>(Bucket::Lock)] / 1000;
	e.queue_age_us = f.queue_age_ns / 1000;
	e.present_us   = f.present_ns / 1000;
	return Pack(e);
}

// --- the 10 s summary ---
class Summary {
public:
	static constexpr size_t kMaxIntervals = 4096;

	void Add(const Frame& f, const Verdict& v) noexcept {
		frames++;
		wall_ns += f.window_ns;
		for (size_t i = 0; i < BucketCount; i++) {
			bucket_ns[i] += f.ns[i];
		}
		work_ns += f.Work();
		gpu_ns += f.gpu_busy_ns;
		queue_age_ns += f.queue_age_ns;
		full_drains += f.full_drains;
		unmaps += f.unmaps;
		kinds[static_cast<size_t>(v.kind)]++;
		if (v.kind == Kind::Sync) {
			sync_reason[v.reason < kWaitReasons ? v.reason : kWaitReasons - 1]++;
		}
		if (v.kind == Kind::Hitch && v.reason <= BucketCount) {
			hitch_cause[v.reason]++;
		}
	}
	// Every present interval of the window (not one per frame).
	void AddInterval(uint64_t ns) noexcept {
		if (ns != 0 && n_intervals < kMaxIntervals) {
			intervals_us[n_intervals++] = static_cast<double>(ns) / 1000.0;
		}
	}
	[[nodiscard]] bool Empty() const noexcept { return frames == 0; }
	void               Reset() noexcept { *this = Summary(); }

	uint64_t frames = 0, wall_ns = 0, work_ns = 0, gpu_ns = 0, queue_age_ns = 0;
	uint64_t full_drains = 0, unmaps = 0;
	std::array<uint64_t, BucketCount>     bucket_ns {};
	std::array<uint64_t, 8>               kinds {};
	std::array<uint64_t, kWaitReasons>    sync_reason {};
	std::array<uint64_t, BucketCount + 1> hitch_cause {};
	std::array<double, kMaxIntervals>     intervals_us {};
	size_t                                n_intervals = 0;
	bool                                  gpu_source  = false; // a GPU-busy interval was ever seen
	uint64_t                              csv_dropped = 0;
};

struct IntervalStats {
	double p50 = 0, p90 = 0, p99 = 0, sd = 0, judder = 0; // ms
};

// judder = mean |interval_i - interval_{i-1}| (as presentInterval.h).
[[nodiscard]] inline IntervalStats Stats(const double* us, size_t n) noexcept {
	IntervalStats s;
	if (n == 0) {
		return s;
	}
	std::array<double, Summary::kMaxIntervals> sorted {};
	std::copy(us, us + n, sorted.begin());
	std::sort(sorted.begin(), sorted.begin() + static_cast<long>(n));
	const auto q = [&](double p) {
		return sorted[std::min(n - 1, static_cast<size_t>(p * static_cast<double>(n)))] / 1000.0;
	};
	s.p50      = q(0.50);
	s.p90      = q(0.90);
	s.p99      = q(0.99);
	double sum = 0, jd = 0;
	for (size_t i = 0; i < n; i++) {
		sum += us[i];
		if (i != 0) {
			jd += std::fabs(us[i] - us[i - 1]);
		}
	}
	const double mean = sum / static_cast<double>(n);
	double       sq   = 0;
	for (size_t i = 0; i < n; i++) {
		sq += (us[i] - mean) * (us[i] - mean);
	}
	s.sd     = std::sqrt(sq / static_cast<double>(n)) / 1000.0;
	s.judder = n > 1 ? jd / static_cast<double>(n - 1) / 1000.0 : 0.0;
	return s;
}

// "Limiter 10s: ..." (no newline). All averages are ms per frame.
inline int FormatSummary(const Summary& s, char* out, size_t cap) noexcept {
	if (s.frames == 0) {
		return std::snprintf(out, cap, "Limiter 10s: frames 0");
	}
	const double n     = static_cast<double>(s.frames);
	const auto   pc    = [&](uint64_t c) { return 100.0 * static_cast<double>(c) / n; };
	const auto   ms    = [&](uint64_t ns) { return static_cast<double>(ns) / 1e6 / n; };
	const auto   k     = [&](Kind kind) { return s.kinds[static_cast<size_t>(kind)]; };
	const auto   top   = [&](size_t i) { return s.hitch_cause[i]; };
	uint64_t     waits = 0;
	for (size_t i = 0; i < kWaitReasons; i++) {
		waits += s.bucket_ns[i];
	}
	const auto st = Stats(s.intervals_us.data(), s.n_intervals);
	char       gpu[48];
	if (s.gpu_source) {
		std::snprintf(gpu, sizeof(gpu), "%.2f (%.0f%%)", ms(s.gpu_ns),
		              s.wall_ns != 0
		                  ? 100.0 * static_cast<double>(s.gpu_ns) / static_cast<double>(s.wall_ns)
		                  : 0.0);
	} else {
		std::snprintf(gpu, sizeof(gpu), "n/a");
	}
	return std::snprintf(
	    out, cap,
	    "Limiter 10s: frames %llu wall %.2f ms/frame | GPU %.0f%% CP %.0f%% SYNC %.0f%% (drain "
	    "%.0f other %.0f unmap %.0f bda %.0f) "
	    "GUEST %.0f%% CAP %.0f%% MIXED %.0f%% HITCH %llu (top: compile %llu, unmap %llu) | work "
	    "%.2f waits %.2f idle %.2f "
	    "starved %.2f lead %.2f gpu %s ms/frame | interval p50 %.2f p90 %.2f p99 %.2f sd %.2f "
	    "judder %.2f ms | "
	    "queue_age %.2f ms | full drains/f %.2f unmaps/f %.2f | intervals %zu csv dropped %llu",
	    static_cast<unsigned long long>(s.frames), ms(s.wall_ns), pc(k(Kind::Gpu)), pc(k(Kind::Cp)),
	    pc(k(Kind::Sync)), pc(s.sync_reason[static_cast<size_t>(Bucket::WaitDrain)]),
	    pc(s.sync_reason[static_cast<size_t>(Bucket::WaitOther)]),
	    pc(s.sync_reason[static_cast<size_t>(Bucket::WaitUnmap)]),
	    pc(s.sync_reason[static_cast<size_t>(Bucket::WaitBda)]), pc(k(Kind::Guest)),
	    pc(k(Kind::Cap)), pc(k(Kind::Mixed)), static_cast<unsigned long long>(k(Kind::Hitch)),
	    static_cast<unsigned long long>(top(static_cast<size_t>(Bucket::Compile))),
	    static_cast<unsigned long long>(top(static_cast<size_t>(Bucket::WaitUnmap))), ms(s.work_ns),
	    ms(waits), ms(s.bucket_ns[static_cast<size_t>(Bucket::Idle)]),
	    ms(s.bucket_ns[static_cast<size_t>(Bucket::Starved)]),
	    ms(s.bucket_ns[static_cast<size_t>(Bucket::WaitLead)]), gpu, st.p50, st.p90, st.p99, st.sd,
	    st.judder, ms(s.queue_age_ns), static_cast<double>(s.full_drains) / n,
	    static_cast<double>(s.unmaps) / n, s.n_intervals,
	    static_cast<unsigned long long>(s.csv_dropped));
}

// One CSV row per frame (header: CsvHeader).
[[nodiscard]] inline const char* CsvHeader() noexcept {
	return "frame,verdict,reason,window_us,work_us,wait_drain_us,wait_unmap_us,wait_occlusion_us,"
	       "wait_predication_us,"
	       "wait_gds_us,wait_other_us,wait_bda_us,wait_lead_us,idle_us,blocked_us,starved_us,"
	       "headwait_us,recwait_us,compile_us,"
	       "lock_us,gpu_us,hold_us,queue_age_us,present_us,full_drains,unmaps";
}
inline int FormatCsv(const Frame& f, const Verdict& v, char* out, size_t cap) noexcept {
	const char* reason = v.kind == Kind::Sync    ? BucketName(v.reason)
	                     : v.kind == Kind::Hitch ? BucketName(v.reason)
	                                             : "-";
	return std::snprintf(
	    out, cap,
	    "%u,%s,%s,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%"
	    "llu,%llu,%llu,%llu,%llu,%u,%u",
	    f.index, KindName(v.kind), reason, static_cast<unsigned long long>(f.window_ns / 1000),
	    static_cast<unsigned long long>(f.Work() / 1000),
	    static_cast<unsigned long long>(f.ns[0] / 1000),
	    static_cast<unsigned long long>(f.ns[1] / 1000),
	    static_cast<unsigned long long>(f.ns[2] / 1000),
	    static_cast<unsigned long long>(f.ns[3] / 1000),
	    static_cast<unsigned long long>(f.ns[4] / 1000),
	    static_cast<unsigned long long>(f.ns[5] / 1000),
	    static_cast<unsigned long long>(f.ns[6] / 1000),
	    static_cast<unsigned long long>(f.ns[7] / 1000),
	    static_cast<unsigned long long>(f.ns[8] / 1000),
	    static_cast<unsigned long long>(f.ns[9] / 1000),
	    static_cast<unsigned long long>(f.ns[10] / 1000),
	    static_cast<unsigned long long>(f.ns[11] / 1000),
	    static_cast<unsigned long long>(f.ns[12] / 1000),
	    static_cast<unsigned long long>(f.ns[13] / 1000),
	    static_cast<unsigned long long>(f.ns[14] / 1000),
	    static_cast<unsigned long long>(f.gpu_busy_ns / 1000),
	    static_cast<unsigned long long>(f.hold_ns / 1000),
	    static_cast<unsigned long long>(f.queue_age_ns / 1000),
	    static_cast<unsigned long long>(f.present_ns / 1000), f.full_drains, f.unmaps);
}

} // namespace Libs::Graphics::LimiterLogic

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_LIMITERLOGIC_H_
