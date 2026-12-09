#pragma once

// KYTY_UNMAP_DRAIN_SKIP=2 and =verify (default off): the precise guest-unmap drain.
//
// A guest unmap of GPU-mapped memory (RenderContext::UnmapMemory) drains the whole GPU: the
// current recording is submitted, every tick waited for, then the priority operations. A game that
// hands its per-frame transient memory back in 64 KiB pages unmaps about 180 times per frame: 55 ms
// of drains per frame. KYTY_UNMAP_DRAIN_SKIP=1 skips the drain when nothing in the range is owned
// by GPU work or written by a pending completion (GPU-dirty buffer bytes, GPU-modified images,
// pending backing publications, deferred label writes). Two readers of the range's guest bytes that
// the full drain also finished are not looked at by =1:
//  - deferred stream copies (KYTY_STREAM_COPY_DEFER): the recorder thread copies small CPU-dirty
//    read bindings later, in stream order; an unmapped source reads as zeros, a re-mapped one as
//    another page's bytes (a draw then reads zeros or another frame's constants);
//  - StagingCopier jobs (KYTY_TEXTURE_ASYNC_STAGING): texture refresh copies on a host worker; an
//    unmapped source is zero-filled ("StagingCopier: failed to read guest image backing").
// =2 keeps the four conditions of =1 (any of them: the full drain) and, when they are clear, makes
// only the overlapping readers finish: the recorder drain (no GPU wait) for a pending stream copy
// over the range, the host wait for the newest overlapping StagingCopier job. Readers =2 has no
// precise query for (upload DMA host copies, KYTY_INPLACE windows, KYTY_BDA_LIVE_PAGES imported
// backing) keep the full drain, and so does an unmap that does not run on the GPU thread
// (teardown), where the recorder and cache state may not be read.
// =verify takes the full drain as with the switch unset, evaluates the =2 decision first, and
// watches which readers of the range the drain actually finished (NoteGuestRead in the recorder's
// host copy and in the StagingCopier job): a reader that ran after the decision and that =2 would
// not have waited for is a miss (must stay 0); one that ran while the decision was being made is
// counted as raced (a possible miss).
// With =2 and =verify, one "UnmapDrain 10s:" line every 10 s (stdout) and a total at exit, with the
// host copies that raced an unmap and read zeros (recorder, staging, upload).
// =2 and =verify also turn on KYTY_UNMAP_GPU_FIRST (the renderer unmaps a hosted range before it is
// unregistered), KYTY_UNMAP_SAFE_READS (buffer uploads never fault on a page the guest just
// unmapped) and KYTY_UNMAP_JOIN (one renderer unmap per contiguous span, alias swap for a cut's
// outer part); each can be set to 0 or 1 on its own.
//
// The decisions are here (pure, CPU-tested: tests/UnmapDrainPreciseTests.cpp); RenderContext
// supplies the facts and performs the steps. Unset or =1: RenderContext's previous code path.

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace Libs::Graphics::UnmapDrain {

enum class Mode : uint8_t {
	Drain,   // unset (or any other value): the full drain at every unmap of GPU-mapped memory
	Skip,    // =1
	Precise, // =2
	Verify,  // =verify
};

[[nodiscard]] constexpr bool SameText(const char* a, const char* b) {
	while (*a != '\0' && *a == *b) {
		a++;
		b++;
	}
	return *a == *b;
}

// KYTY_UNMAP_DRAIN_SKIP: "1", "2" and "verify" exactly; everything else is the full drain.
[[nodiscard]] constexpr Mode ParseMode(const char* value) {
	if (value == nullptr) {
		return Mode::Drain;
	}
	if (SameText(value, "1")) {
		return Mode::Skip;
	}
	if (SameText(value, "2")) {
		return Mode::Precise;
	}
	if (SameText(value, "verify")) {
		return Mode::Verify;
	}
	return Mode::Drain;
}

// KYTY_UNMAP_GPU_FIRST (kernel/hostedRanges.h UnregisterGpuFirst): in hosted memory the renderer's
// unmap (with its drain or the =2 waits) runs while the range is still registered, instead of after
// the registration is gone: only then can the readers the drain waits for still read it. "1" on,
// "0" off; unset (or any other value) follows KYTY_UNMAP_DRAIN_SKIP: on with =2 and =verify.
[[nodiscard]] constexpr bool GpuFirst(const char* gpu_first, Mode mode) {
	if (gpu_first != nullptr && SameText(gpu_first, "1")) {
		return true;
	}
	if (gpu_first != nullptr && SameText(gpu_first, "0")) {
		return false;
	}
	return mode == Mode::Precise || mode == Mode::Verify;
}

[[nodiscard]] inline bool GpuFirstEnabled() {
	static const bool on = GpuFirst(std::getenv("KYTY_UNMAP_GPU_FIRST"),
	                                ParseMode(std::getenv("KYTY_UNMAP_DRAIN_SKIP")));
	return on;
}

// KYTY_UNMAP_SAFE_READS (kernel/guestReadNoFault.h): a buffer upload reads guest bytes the host has
// not registered (or registered without an alias) without faulting; an unreadable page (the guest
// unmapped it a moment ago and has not re-mapped it, or Kyty watches it) reads as zero and is
// counted, instead of SIGBUS on the GPU thread or a tracker re-entry exit. Same values as
// KYTY_UNMAP_GPU_FIRST: unset follows the mode (on with =2 and =verify).
[[nodiscard]] constexpr bool SafeReads(const char* value, Mode mode) {
	return GpuFirst(value, mode);
}

[[nodiscard]] inline bool SafeReadsEnabled() {
	static const bool on = SafeReads(std::getenv("KYTY_UNMAP_SAFE_READS"),
	                                 ParseMode(std::getenv("KYTY_UNMAP_DRAIN_SKIP")));
	return on;
}

// KYTY_UNMAP_JOIN (kernel/hostedRanges.h JoinContiguous, SwapAlias): an unregister of adjacent
// registered ranges unmaps them in the renderer as one span per contiguous run (one drain /
// decision instead of one per 64 KiB range), and the host's re-registration of a cut's outer part
// (same range, same flags, no alias) only takes the new alias instead of unmapping and mapping it
// in the renderer. Same values as KYTY_UNMAP_GPU_FIRST: unset follows the mode (on with =2 and
// =verify).
[[nodiscard]] constexpr bool Join(const char* value, Mode mode) {
	return GpuFirst(value, mode);
}

[[nodiscard]] inline bool JoinEnabled() {
	static const bool on =
	    Join(std::getenv("KYTY_UNMAP_JOIN"), ParseMode(std::getenv("KYTY_UNMAP_DRAIN_SKIP")));
	return on;
}

// Host copies of guest bytes that found (part of) their source unreadable and read it as zero: the
// recorder's deferred stream copy, a StagingCopier job, a buffer upload (KYTY_UNMAP_SAFE_READS).
// Each is a copy that raced an unmap. Counted in every mode (failure paths only), printed in the
// =2 / =verify lines.
enum class Unreadable : uint8_t { Recorder, Staging, Upload, Count };
inline std::atomic<uint64_t> g_unreadable[static_cast<int>(Unreadable::Count)] {};
inline void                  NoteUnreadable(Unreadable which) noexcept {
	g_unreadable[static_cast<int>(which)].fetch_add(1, std::memory_order_relaxed);
}

[[nodiscard]] constexpr const char* ModeName(Mode mode) {
	switch (mode) {
		case Mode::Drain: return "drain";
		case Mode::Skip: return "1";
		case Mode::Precise: return "2";
		case Mode::Verify: return "verify";
	}
	return "?";
}

// [a, a + a_size) and [b, b + b_size) share a byte. Empty ranges overlap nothing; touching ranges
// do not overlap; an end past the top of the address space is clamped to it.
[[nodiscard]] constexpr bool Overlaps(uint64_t a, uint64_t a_size, uint64_t b, uint64_t b_size) {
	if (a_size == 0 || b_size == 0) {
		return false;
	}
	const uint64_t a_end = a_size > UINT64_MAX - a ? UINT64_MAX : a + a_size;
	const uint64_t b_end = b_size > UINT64_MAX - b ? UINT64_MAX : b + b_size;
	return a < b_end && b < a_end;
}

// The newest value among `jobs` (queued or running StagingCopier jobs, in enqueue order: each has
// `value` and `ranges` of {guest_address, size}) that reads a byte of [address, address + size);
// 0 when none does. Jobs complete in order, so waiting for that value waits for all of them.
template <typename Jobs>
[[nodiscard]] uint64_t NewestOverlappingJob(const Jobs& jobs, uint64_t address, uint64_t size) {
	uint64_t newest = 0;
	for (const auto& job: jobs) {
		for (const auto& range: job.ranges) {
			if (Overlaps(range.guest_address, range.size, address, size)) {
				newest = std::max<uint64_t>(newest, job.value);
				break;
			}
		}
	}
	return newest;
}

// Whether one of the deferred stream copies [first, last) (each with `begin` and `end`: the guest
// bytes it reads, not executed by the recorder yet) reads a byte of [address, address + size).
template <typename It>
[[nodiscard]] bool AnyCopyOverlaps(It first, It last, uint64_t address, uint64_t size) {
	for (; first != last; ++first) {
		if (first->end > first->begin &&
		    Overlaps(first->begin, first->end - first->begin, address, size)) {
			return true;
		}
	}
	return false;
}

// What RenderContext knows about one unmap of GPU-mapped memory.
struct Facts {
	bool active     = false; // the command scheduler is active (a drain is possible at all)
	bool valid      = false; // GuestRange {vaddr, size}.Valid()
	bool gpu_thread = false; // the unmap runs on the GPU thread (the =2 queries read its state)
	// The four conditions of =1 (any of them: the full drain).
	bool gpu_dirty           = false; // BufferCache::HasGpuDirtyBytes
	bool image_gpu_modified  = false; // TextureCache::IsRegionGpuModified
	bool pending_publication = false; // BufferCache::HasPendingBackingPublication
	bool deferred_label      = false; // GuestGpu::DeferredLabelTick != 0
	// =2 only.
	bool unchecked_reader = false; // upload DMA host copies, KYTY_INPLACE, KYTY_BDA_LIVE_PAGES
	bool recorder_overlap = false; // a deferred stream copy the recorder has not made reads it
	bool staging_overlap  = false; // a queued or running StagingCopier job reads it
};

// Why an unmap takes (or does not take) the full drain.
enum class Reason : uint8_t {
	Inactive,           // the scheduler is not active: nothing to drain
	ModeDrains,         // unset and =verify drain at every unmap
	Invalid,            // the range is not a valid guest range
	NotGpuThread,       // =2: the queries need the GPU thread (teardown)
	GpuDirty,           // the four conditions of =1, in its order
	ImageGpuModified,   //
	PendingPublication, //
	DeferredLabel,      //
	UncheckedReader,    // =2: a reader without a precise query
	Clear,              // no condition: no full drain
	Count
};

struct Decision {
	bool   full_drain     = false; // CommandScheduler::Finish + WaitPriorityOperations
	bool   recorder_drain = false; // =2: CommandRecorder::Drain (the pending stream copies)
	bool   staging_wait   = false; // =2: StagingCopier::WaitHost (the newest overlapping job)
	Reason reason         = Reason::Inactive;
	// The full drain was avoided (=1 and =2).
	[[nodiscard]] constexpr bool Skipped() const { return reason == Reason::Clear; }
};

// The first of the =1 conditions that holds, in its order (Clear when none does).
[[nodiscard]] constexpr Reason SkipConditions(const Facts& f) {
	if (!f.valid) {
		return Reason::Invalid;
	}
	if (f.gpu_dirty) {
		return Reason::GpuDirty;
	}
	if (f.image_gpu_modified) {
		return Reason::ImageGpuModified;
	}
	if (f.pending_publication) {
		return Reason::PendingPublication;
	}
	if (f.deferred_label) {
		return Reason::DeferredLabel;
	}
	return Reason::Clear;
}

[[nodiscard]] constexpr Decision Decide(Mode mode, const Facts& f) {
	Decision d;
	if (!f.active) {
		d.reason = Reason::Inactive;
		return d;
	}
	switch (mode) {
		case Mode::Drain:
		case Mode::Verify:
			d.full_drain = true;
			d.reason     = Reason::ModeDrains;
			return d;
		case Mode::Skip:
			// =1 as RenderContext::UnmapMemory has it: valid and none of the four conditions.
			d.reason     = SkipConditions(f);
			d.full_drain = d.reason != Reason::Clear;
			return d;
		case Mode::Precise:
			d.reason = SkipConditions(f);
			if (d.reason == Reason::Clear && !f.gpu_thread) {
				d.reason = Reason::NotGpuThread;
			}
			if (d.reason == Reason::Clear && f.unchecked_reader) {
				d.reason = Reason::UncheckedReader;
			}
			d.full_drain     = d.reason != Reason::Clear;
			d.recorder_drain = !d.full_drain && f.recorder_overlap;
			d.staging_wait   = !d.full_drain && f.staging_overlap;
			return d;
	}
	d.full_drain = true;
	d.reason     = Reason::ModeDrains;
	return d;
}

// =verify: what the full drain of one unmap finished over the range (NoteGuestRead hits).
struct Observed {
	uint32_t recorder_deciding = 0; // recorder host copies of the range made while deciding
	uint32_t staging_deciding  = 0; // StagingCopier ranges of it copied while deciding
	uint32_t recorder_decided  = 0; // ... made after the decision (pending at the decision)
	uint32_t staging_decided   = 0;
};

enum class Verdict : uint8_t {
	Clean,   // the drain finished no reader of the range
	Covered, // it did, and the =2 decision would have waited for each of them
	Raced,   // a reader =2 would not have waited for ran while the decision was being made
	Missed,  // a reader =2 would not have waited for was still pending after the decision
};

[[nodiscard]] constexpr Verdict Judge(const Decision& precise, const Observed& o) {
	const bool recorder_covered = precise.full_drain || precise.recorder_drain;
	const bool staging_covered  = precise.full_drain || precise.staging_wait;
	if ((o.recorder_decided != 0 && !recorder_covered) ||
	    (o.staging_decided != 0 && !staging_covered)) {
		return Verdict::Missed;
	}
	if ((o.recorder_deciding != 0 && !recorder_covered) ||
	    (o.staging_deciding != 0 && !staging_covered)) {
		return Verdict::Raced;
	}
	const bool any = o.recorder_deciding != 0 || o.staging_deciding != 0 ||
	                 o.recorder_decided != 0 || o.staging_decided != 0;
	return any ? Verdict::Covered : Verdict::Clean;
}

struct Counts {
	uint64_t unmaps    = 0; // N: unmaps of GPU-mapped memory with an active scheduler
	uint64_t skippable = 0; // S: no full drain under =2 (=2: skipped; =verify: would skip)
	uint64_t recorder  = 0; // R: of S, a pending stream copy overlapped (recorder drain)
	uint64_t staging   = 0; // T: of S, a StagingCopier job overlapped (staging wait)
	uint64_t drained   = 0; // D: full drains under =2, by first reason below
	uint64_t by_reason[static_cast<int>(Reason::Count)] {};
	uint64_t inactive = 0; // unmaps with an inactive scheduler (no drain in any mode)
	// =verify: drains that finished an overlapping reader, and their verdicts.
	uint64_t needed_recorder = 0;
	uint64_t needed_staging  = 0;
	uint64_t missed          = 0;
	uint64_t raced           = 0;
	// Time (ns): full drains taken, recorder drains and staging waits (=2), and with =verify the
	// full-drain time of the S unmaps (what =2 saves).
	uint64_t drain_ns    = 0;
	uint64_t recorder_ns = 0;
	uint64_t staging_ns  = 0;
	uint64_t saved_ns    = 0;
	// Host copies that read part of their source as zero (g_unreadable, by Unreadable), filled in
	// by the printer.
	uint64_t unreadable[static_cast<int>(Unreadable::Count)] {};
};

// One unmap's =2 decision (with =2 the decision taken, with =verify the one evaluated).
inline void Count(Counts& c, const Decision& precise) {
	if (precise.reason == Reason::Inactive) {
		c.inactive++;
		return;
	}
	c.unmaps++;
	if (precise.full_drain) {
		c.drained++;
		c.by_reason[static_cast<int>(precise.reason)]++;
		return;
	}
	c.skippable++;
	c.recorder += precise.recorder_drain ? 1 : 0;
	c.staging += precise.staging_wait ? 1 : 0;
}

// =verify: what the drain of the same unmap finished. Returns the verdict.
inline Verdict CountVerify(Counts& c, const Decision& precise, const Observed& o) {
	c.needed_recorder += (o.recorder_decided != 0 || o.recorder_deciding != 0) ? 1 : 0;
	c.needed_staging += (o.staging_decided != 0 || o.staging_deciding != 0) ? 1 : 0;
	const auto verdict = Judge(precise, o);
	c.missed += verdict == Verdict::Missed ? 1 : 0;
	c.raced += verdict == Verdict::Raced ? 1 : 0;
	return verdict;
}

inline void Add(Counts& into, const Counts& c) {
	into.unmaps += c.unmaps;
	into.skippable += c.skippable;
	into.recorder += c.recorder;
	into.staging += c.staging;
	into.drained += c.drained;
	for (int i = 0; i < static_cast<int>(Reason::Count); i++) {
		into.by_reason[i] += c.by_reason[i];
	}
	into.inactive += c.inactive;
	into.needed_recorder += c.needed_recorder;
	into.needed_staging += c.needed_staging;
	into.missed += c.missed;
	into.raced += c.raced;
	into.drain_ns += c.drain_ns;
	into.recorder_ns += c.recorder_ns;
	into.staging_ns += c.staging_ns;
	into.saved_ns += c.saved_ns;
	for (int i = 0; i < static_cast<int>(Unreadable::Count); i++) {
		into.unreadable[i] += c.unreadable[i];
	}
}

// "UnmapDrain <label> (=<mode>): N unmaps, S skippable, R recorder-overlap, T staging-overlap,
// D drained (dirty / image / publication / label / unchecked / other); ms ...; unreadable recorder
// .. staging .. upload .." and with =verify "; verify: needed recorder .. staging .., missed ..,
// raced .., saved .. ms". Returns the length snprintf reports.
inline int FormatLine(char* out, size_t capacity, const char* label, Mode mode, const Counts& c) {
	const auto reason = [&c](Reason r) { return c.by_reason[static_cast<int>(r)]; };
	const auto other  = reason(Reason::Invalid) + reason(Reason::NotGpuThread);
	const auto ms     = [](uint64_t ns) { return static_cast<double>(ns) / 1e6; };
	int        n =
	    std::snprintf(out, capacity,
	                  "UnmapDrain %s (=%s): %" PRIu64 " unmaps, %" PRIu64 " skippable, %" PRIu64
	                  " recorder-overlap, %" PRIu64 " staging-overlap, %" PRIu64
	                  " drained (dirty %" PRIu64 " / image %" PRIu64 " / publication %" PRIu64
	                  " / label %" PRIu64 " / unchecked %" PRIu64 " / other %" PRIu64
	                  "); ms: drain %.2f, recorder %.2f, staging %.2f; unreadable recorder %" PRIu64
	                  " staging %" PRIu64 " upload %" PRIu64,
	                  label, ModeName(mode), c.unmaps, c.skippable, c.recorder, c.staging,
	                  c.drained, reason(Reason::GpuDirty), reason(Reason::ImageGpuModified),
	                  reason(Reason::PendingPublication), reason(Reason::DeferredLabel),
	                  reason(Reason::UncheckedReader), other, ms(c.drain_ns), ms(c.recorder_ns),
	                  ms(c.staging_ns), c.unreadable[static_cast<int>(Unreadable::Recorder)],
	                  c.unreadable[static_cast<int>(Unreadable::Staging)],
	                  c.unreadable[static_cast<int>(Unreadable::Upload)]);
	if (mode == Mode::Verify && n >= 0 && static_cast<size_t>(n) < capacity) {
		n += std::snprintf(out + n, capacity - static_cast<size_t>(n),
		                   "; verify: needed recorder %" PRIu64 " staging %" PRIu64
		                   ", missed %" PRIu64 ", raced %" PRIu64 ", saved %.2f ms",
		                   c.needed_recorder, c.needed_staging, c.missed, c.raced, ms(c.saved_ns));
	}
	return n;
}

// ---- =verify watch: the readers of the range one drain finishes ----
// One unmap is watched at a time (the GPU thread decides them one after the other). The hooks
// cost one acquire load when nothing is watched.
enum class Reader : uint8_t { Recorder, Staging };

struct WatchState {
	std::atomic<uint32_t> phase {0}; // 0 off, 1 deciding, 2 decided (the drain runs)
	std::atomic<uint64_t> begin {0};
	std::atomic<uint64_t> size {0};
	std::atomic<uint32_t> hits[2][2] {}; // [reader][phase - 1]
};
inline WatchState g_watch;

// A reader of guest bytes [address, address + size) runs now (any thread).
inline void NoteGuestRead(Reader reader, uint64_t address, uint64_t size) noexcept {
	const auto phase = g_watch.phase.load(std::memory_order_acquire);
	if (phase == 0) [[likely]] {
		return;
	}
	if (!Overlaps(address, size, g_watch.begin.load(std::memory_order_relaxed),
	              g_watch.size.load(std::memory_order_relaxed))) {
		return;
	}
	g_watch.hits[static_cast<int>(reader)][phase == 1 ? 0 : 1].fetch_add(1,
	                                                                     std::memory_order_relaxed);
}

// Arms the watch over [begin, begin + size) (phase deciding), Decided() before the drain, Finish()
// after it (also on destruction).
class VerifyWatch {
public:
	VerifyWatch(uint64_t begin, uint64_t size) {
		for (auto& reader: g_watch.hits) {
			for (auto& hit: reader) {
				hit.store(0, std::memory_order_relaxed);
			}
		}
		g_watch.begin.store(begin, std::memory_order_relaxed);
		g_watch.size.store(size, std::memory_order_relaxed);
		g_watch.phase.store(1, std::memory_order_seq_cst);
	}
	~VerifyWatch() { (void)Finish(); }
	VerifyWatch(const VerifyWatch&)            = delete;
	VerifyWatch& operator=(const VerifyWatch&) = delete;

	void     Decided() { g_watch.phase.store(2, std::memory_order_seq_cst); }
	Observed Finish() {
		if (!m_finished) {
			m_finished = true;
			g_watch.phase.store(0, std::memory_order_seq_cst);
			const auto hit = [](Reader r, int phase) {
				return g_watch.hits[static_cast<int>(r)][phase].load(std::memory_order_relaxed);
			};
			m_observed.recorder_deciding = hit(Reader::Recorder, 0);
			m_observed.staging_deciding  = hit(Reader::Staging, 0);
			m_observed.recorder_decided  = hit(Reader::Recorder, 1);
			m_observed.staging_decided   = hit(Reader::Staging, 1);
		}
		return m_observed;
	}

private:
	Observed m_observed;
	bool     m_finished = false;
};

} // namespace Libs::Graphics::UnmapDrain
