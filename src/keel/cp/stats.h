// SPDX-License-Identifier: GPL-2.0-only
// keel_cp statistics (part back). Three things:
//  1. Scope/Region: the recorder's exclusive time regions. Under KEEL_CP_CPGAPS (set by CMake for keel_gpu) a region IS a
//     CpGaps::Scope of the category Kyty's ExecuteOp used, so the "CpGaps 10s:" line and the limiter buckets (the lines tools
//     parse: tools-host/limtable.py, cpwaitsplit.py, runstats.py) keep their text by construction: same code prints them.
//     Pure tests install their own hook and check the Region -> category-name table (the names the parsers match).
//  2. Counters: relaxed atomics, one per thing the KEEL_CP_STATS line and Keel::Cp::FormatStats report.
//  3. Meter + FormatStatsLine: recorder ns a frame split into own / inside renderer calls / waits by reason (design 8.2-4).
#ifndef KEEL_CP_STATS_H_
#define KEEL_CP_STATS_H_

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "keel/cp/ops.h"
#include "keel/render.h"

namespace Keel::Cp::stats {

// ---- 1. regions ------------------------------------------------------------------------------------------------------
// One per CpGaps category the back (or sched) enters. The name is CpGaps::CatName of the category Kyty uses at that point.
enum class Region : uint8_t {
	DrawOp, DispatchOp, EndOfPipe, EventWrite, WriteData, DmaData, WaitOp, FlipOp, OtherOp, // Kyty ExecuteOp's op scopes
	Resolver, Starved, Service, Slice, Flush, Idle, Blocked, RecorderWait,
	Count
};
[[nodiscard]] const char* RegionName(Region r) noexcept; // "drawop", "disp.other", "eop", ... (what the parsers see)
[[nodiscard]] Region      RegionOf(OpKind k) noexcept;   // the scope Kyty's ExecuteOp opens for this op kind

// Hook: how a region is timed. storage is 64 bytes of scope-local space.
struct ScopeHook {
	void (*enter)(Region, void* storage) = nullptr;
	void (*leave)(void* storage)         = nullptr;
	void (*frame)()                      = nullptr; // a guest frame boundary (CpGaps::NoteFrame)
	void (*attach)()                     = nullptr; // the calling thread is the recorder (CpGaps::AttachThread)
};
void SetScopeHook(const ScopeHook* hook) noexcept; // null: regions cost one predicted branch
void InstallCpGapsHook() noexcept;                 // the CpGaps-backed hook; no-op unless built with KEEL_CP_CPGAPS
void NoteFrame() noexcept;                         // FrameEnd -> hook.frame
void AttachRecorderThread() noexcept;              // recorder thread start -> hook.attach

namespace detail { extern const ScopeHook* g_hook; }

class Scope {
public:
	explicit Scope(Region r) noexcept {
		if (const ScopeHook* h = detail::g_hook; h != nullptr && h->enter != nullptr) [[unlikely]] {
			m_leave = h->leave;
			h->enter(r, m_storage);
		}
	}
	~Scope() {
		if (m_leave != nullptr) [[unlikely]] {
			m_leave(m_storage);
		}
	}
	Scope(const Scope&)            = delete;
	Scope& operator=(const Scope&) = delete;

private:
	void (*m_leave)(void*) = nullptr;
	alignas(8) unsigned char m_storage[64];
};

// ---- 2. counters -----------------------------------------------------------------------------------------------------
enum class Ctr : uint8_t {
	Ops, Draws, Dispatches, Indirect, IndirectCpuPath, IndirectSkipped, Dma, WriteData, WriteDataCpu, Events, Eop, Labels,
	Interrupts, Flips, FlipsWaitedSlot, LodStats, Snapshots,
	WaitsLabel, WaitsFlip, WaitsReg, WaitsOther, WaitsPassed,
	Predication, CondExec, Branch,
	FlushRequests, FlushesTaken, FlushesHeld, FlushesSkippedInPass, SliceYields,
	DrainsDraws, DrainsLabel, DrainsPriority, CpuReadSettles,
	Submissions, Carries, BadPackets, QueryResults, QueryClears, CpuReadsNow, WaitNowFlushes,
	BundleCompacts, IndirectThreadReads, PredicationClean,
	LabelCpuNow, LabelTimeline, LabelBehind,
	// keeldrain 12-14 (KEEL_CP_STATS diagnostics): forced commits by source, failed WAIT_REG_MEM evaluations by class, asks
	FlushForcedWaitLabel, FlushForcedOwed, FlushForcedOther, CarryFlushes, WaitFailLabel, WaitFailOwed, WaitFailPlain,
	WaitAsks, AsksNoProgress, CarryAsks, CarryStale, CarryAtCompute,
	IndirectFenceKept, IndirectFenceFallback,
	AskCacheHits,
	Count
};
[[nodiscard]] const char* CtrName(Ctr c) noexcept;

struct Counters {
	std::atomic<uint64_t> v[static_cast<size_t>(Ctr::Count)] {};
	std::atomic<uint64_t> ops_by_kind[static_cast<size_t>(OpKind::Count)] {};
	std::atomic<uint64_t> frames {0};
	void Add(Ctr c, uint64_t n = 1) noexcept { v[static_cast<size_t>(c)].fetch_add(n, std::memory_order_relaxed); }
	void NoteOp(OpKind k) noexcept {
		Add(Ctr::Ops);
		ops_by_kind[static_cast<size_t>(k)].fetch_add(1, std::memory_order_relaxed);
	}
	[[nodiscard]] uint64_t Get(Ctr c) const noexcept { return v[static_cast<size_t>(c)].load(std::memory_order_relaxed); }
	void Reset() noexcept;
};
Counters& Global() noexcept;

// ---- 3. time split + the KEEL_CP_STATS line -----------------------------------------------------------------------------
enum class Slot : uint8_t { Own, Renderer, WaitCpuRead, WaitLabel, WaitFlip, WaitUnmap, WaitIdle, WaitShutdown, WaitTick, Parse, Count };
[[nodiscard]] Slot SlotOf(WaitReason r) noexcept;

// Exclusive time of one thread: Switch(slot, now) closes the running slot. Enter/Leave nest like Limiter scopes. The clock is a
// parameter so tests drive it; recorder_ns/parser_ns accumulate per slot.
class Meter {
public:
	void     Enter(Slot s, uint64_t now) noexcept;
	void     Leave(uint64_t now) noexcept;
	void     Flush(uint64_t now) noexcept; // charge the running slot up to now
	uint64_t Ns(Slot s) const noexcept { return m_ns[static_cast<size_t>(s)]; }
	void     Reset() noexcept { for (auto& n : m_ns) n = 0; }
private:
	static constexpr int kDepth = 8;
	Slot     m_stack[kDepth] {};
	int      m_depth = 0;
	uint64_t m_last  = 0;
	uint64_t m_ns[static_cast<size_t>(Slot::Count)] {};
	Slot     Cur() const noexcept { return m_depth > 0 ? m_stack[m_depth - 1 < kDepth ? m_depth - 1 : kDepth - 1] : Slot::Own; }
};
[[nodiscard]] uint64_t NowNs() noexcept;
Meter& RecorderMeter() noexcept; // the recorder thread's (only that thread touches it; the reporter runs there too)
Meter& ParserMeter() noexcept;

// keeldrain 12-14: wall time of the recorder's non-op parts (KEEL_CP_STATS only; off: one relaxed load per scope).
// Park: every queue waits (sched spin + sleep). Idle: no submission. Drain: drain_draws (pick + slice end). Ask: slice_end.
// Flush: a commit the back takes itself. Fence: draw_packet that settles the draw stage. Susp*: a suspended WAIT_REG_MEM, first
// failed evaluation to its pass, by the class of the first failure (label pending / word the GPU owes / neither).
enum class Tm : uint8_t { Park, Idle, Drain, Ask, Flush, Fence, SuspLabel, SuspOwed, SuspPlain, Count };
struct Timers {
	std::atomic<uint64_t> ns[static_cast<size_t>(Tm::Count)] {};
	std::atomic<uint64_t> n[static_cast<size_t>(Tm::Count)] {};
	void Add(Tm t, uint64_t d) noexcept {
		ns[static_cast<size_t>(t)].fetch_add(d, std::memory_order_relaxed);
		n[static_cast<size_t>(t)].fetch_add(1, std::memory_order_relaxed);
	}
};
Timers& GlobalTimers() noexcept;
namespace detail { extern std::atomic<bool> g_timing; }
void EnableTiming(bool on) noexcept;
[[nodiscard]] inline bool TimingOn() noexcept { return detail::g_timing.load(std::memory_order_relaxed); }
class Timed {
public:
	explicit Timed(Tm t) noexcept : m_t(t), m_start(TimingOn() ? NowNs() : 0) {}
	~Timed() { if (m_start != 0) GlobalTimers().Add(m_t, NowNs() - m_start); }
	Timed(const Timed&)            = delete;
	Timed& operator=(const Timed&) = delete;
private:
	Tm       m_t;
	uint64_t m_start;
};

struct Snapshot {
	uint64_t c[static_cast<size_t>(Ctr::Count)] {};
	uint64_t ns[static_cast<size_t>(Slot::Count)] {};
	uint64_t tm_ns[static_cast<size_t>(Tm::Count)] {};
	uint64_t tm_n[static_cast<size_t>(Tm::Count)] {};
	uint64_t frames = 0;
};
[[nodiscard]] Snapshot Take(const Counters&, const Meter& recorder, const Meter& parser) noexcept;
// "KeelCp 100f: rec own 2.310 renderer 5.100 wait 1.200 (cpread 0.1 label 0.7 ...) ms/f | parse 1.100 ms/f | ops/f ..." (no newline)
int FormatStatsLine(const Snapshot& now, const Snapshot& before, char* out, size_t cap) noexcept;
// Called at each frame boundary by the recorder: prints through `sink` every `every` frames when enabled; returns true when it did.
bool ReportFrame(uint32_t every, void (*sink)(const char*)) noexcept;
// Where Keel::Cp::FrameEnd's KEEL_CP_STATS line goes: default (nullptr) "[keel-cp] <line>\n" on stderr. Tests set their own.
void SetReportSink(void (*sink)(const char*)) noexcept;
[[nodiscard]] void (*ReportSink() noexcept)(const char*);
// "ops 3110 draws .. waits 22 (label 19 flip 1 reg 2 other 0) flushes ..": the tail of Keel::Cp::FormatStats
int FormatSummary(const Counters&, char* out, size_t cap) noexcept;

} // namespace Keel::Cp::stats

#endif // KEEL_CP_STATS_H_
