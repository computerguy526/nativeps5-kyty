// SPDX-License-Identifier: GPL-2.0-only
// keel_cp statistics (part back); see stats.h.
#include "keel/cp/stats.h"

#include <chrono>
#include <cstdio>
#include <new>

#if defined(KEEL_CP_CPGAPS)
#include "graphics/host_gpu/renderer/drawPrep/cpGaps.h"
#endif

namespace Keel::Cp::stats {

namespace detail { const ScopeHook* g_hook = nullptr; }

const char* RegionName(Region r) noexcept {
	static const char* const names[] = {"drawop", "disp.other", "eop", "eventwrite", "writedata", "dma", "wait", "flip", "otherop",
	                                    "resolver", "starved", "service", "slice", "flush", "idle", "blocked", "recorder"};
	static_assert(sizeof(names) / sizeof(names[0]) == static_cast<size_t>(Region::Count));
	return static_cast<size_t>(r) < static_cast<size_t>(Region::Count) ? names[static_cast<size_t>(r)] : "?";
}

Region RegionOf(OpKind k) noexcept {
	switch (k) {
		case OpKind::DrawIndex: case OpKind::DrawAuto: case OpKind::DrawIndirect: case OpKind::DrawIndirectMulti: return Region::DrawOp;
		case OpKind::DispatchDirect: case OpKind::DispatchIndirect: case OpKind::BundleCompact: return Region::DispatchOp;
		case OpKind::EndOfPipe: case OpKind::ReleaseMem: return Region::EndOfPipe;
		case OpKind::EventWrite: return Region::EventWrite;
		case OpKind::WriteData: case OpKind::ReferenceClock: return Region::WriteData;
		case OpKind::DmaData: return Region::DmaData;
		case OpKind::WaitRegMem: case OpKind::WaitFlipDone: return Region::WaitOp;
		case OpKind::Flip: return Region::FlipOp;
		default: return Region::OtherOp;
	}
}

void SetScopeHook(const ScopeHook* hook) noexcept { detail::g_hook = hook; }
void NoteFrame() noexcept {
	if (detail::g_hook != nullptr && detail::g_hook->frame != nullptr) detail::g_hook->frame();
}
void AttachRecorderThread() noexcept {
	if (detail::g_hook != nullptr && detail::g_hook->attach != nullptr) detail::g_hook->attach();
}

#if defined(KEEL_CP_CPGAPS)
namespace {
using Cat = Libs::Graphics::CpGaps::Cat;
using GapScope = Libs::Graphics::CpGaps::Scope;
static_assert(sizeof(GapScope) <= 64 && alignof(GapScope) <= 8);
Cat CatOf(Region r) noexcept {
	switch (r) {
		case Region::DrawOp: return Cat::DrawOp;
		case Region::DispatchOp: return Cat::DispatchOp;
		case Region::EndOfPipe: return Cat::EndOfPipe;
		case Region::EventWrite: return Cat::EventWrite;
		case Region::WriteData: return Cat::WriteData;
		case Region::DmaData: return Cat::DmaData;
		case Region::WaitOp: return Cat::WaitOp;
		case Region::FlipOp: return Cat::FlipOp;
		case Region::OtherOp: return Cat::OtherOp;
		case Region::Resolver: return Cat::Resolver;
		case Region::Starved: return Cat::Starved;
		case Region::Service: return Cat::Service;
		case Region::Slice: return Cat::Slice;
		case Region::Flush: return Cat::Flush;
		case Region::Idle: return Cat::Idle;
		case Region::Blocked: return Cat::Blocked;
		case Region::RecorderWait: return Cat::RecorderWait;
		default: return Cat::OtherOp;
	}
}
void GapEnter(Region r, void* s) { new (s) GapScope(CatOf(r)); }
void GapLeave(void* s) { static_cast<GapScope*>(s)->~GapScope(); }
void GapFrame() { Libs::Graphics::CpGaps::NoteFrame(); }
void GapAttach() { Libs::Graphics::CpGaps::AttachThread(); }
const ScopeHook g_gap_hook {GapEnter, GapLeave, GapFrame, GapAttach};
} // namespace
void InstallCpGapsHook() noexcept { SetScopeHook(&g_gap_hook); }
#else
void InstallCpGapsHook() noexcept {}
#endif

// ---- counters --------------------------------------------------------------------------------------------------------
const char* CtrName(Ctr c) noexcept {
	static const char* const n[] = {"ops", "draws", "dispatches", "indirect", "indirect-cpu", "indirect-skipped", "dma", "write-data",
	    "write-data-cpu", "events", "eop", "labels", "interrupts", "flips", "flip-slot-waits", "lod-stats", "snapshots", "wait-label",
	    "wait-flip", "wait-reg", "wait-other", "wait-passed", "predication", "cond-exec", "branch", "flush-requests", "flushes",
	    "flushes-held", "flushes-in-pass", "slice-yields", "drains-draws", "drains-label", "drains-priority", "cpu-read-settles",
	    "submissions", "carries", "bad-packets", "query-results", "query-clears", "cpu-reads-now", "wait-now-flushes",
	    "bundle-compacts", "indirect-thread-reads", "predication-clean",
	    "label-cpu-now", "label-timeline", "label-behind",
	    "flush-forced-wait-label", "flush-forced-owed", "flush-forced-other", "carry-flushes", "wait-fail-label", "wait-fail-owed",
	    "wait-fail-plain", "wait-asks", "asks-no-progress", "carry-asks", "carry-stale", "carry-at-compute",
	    "indirect-fence-kept", "indirect-fence-fallback", "ask-cache-hits"};
	static_assert(sizeof(n) / sizeof(n[0]) == static_cast<size_t>(Ctr::Count));
	return static_cast<size_t>(c) < static_cast<size_t>(Ctr::Count) ? n[static_cast<size_t>(c)] : "?";
}
void Counters::Reset() noexcept {
	for (auto& x : v) x.store(0, std::memory_order_relaxed);
	for (auto& x : ops_by_kind) x.store(0, std::memory_order_relaxed);
	frames.store(0, std::memory_order_relaxed);
}
Counters& Global() noexcept {
	static Counters c;
	return c;
}

// ---- meter -----------------------------------------------------------------------------------------------------------
Slot SlotOf(WaitReason r) noexcept {
	switch (r) {
		case WaitReason::CpuRead: return Slot::WaitCpuRead;
		case WaitReason::Label: return Slot::WaitLabel;
		case WaitReason::Flip: return Slot::WaitFlip;
		case WaitReason::Unmap: return Slot::WaitUnmap;
		case WaitReason::Idle: return Slot::WaitIdle;
		case WaitReason::Shutdown: return Slot::WaitShutdown;
		case WaitReason::Tick: return Slot::WaitTick;
	}
	return Slot::WaitIdle;
}
void Meter::Flush(uint64_t now) noexcept {
	if (m_last != 0 && now > m_last) m_ns[static_cast<size_t>(Cur())] += now - m_last;
	m_last = now;
}
void Meter::Enter(Slot s, uint64_t now) noexcept {
	Flush(now);
	if (m_depth < kDepth) m_stack[m_depth] = s;
	m_depth++;
}
void Meter::Leave(uint64_t now) noexcept {
	Flush(now);
	if (m_depth > 0) m_depth--;
}
uint64_t NowNs() noexcept {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}
Meter& RecorderMeter() noexcept { static Meter m; return m; }
namespace detail { std::atomic<bool> g_timing {false}; }
void EnableTiming(bool on) noexcept { detail::g_timing.store(on, std::memory_order_relaxed); }
Timers& GlobalTimers() noexcept { static Timers t; return t; }
Meter& ParserMeter() noexcept { static Meter m; return m; }

Snapshot Take(const Counters& c, const Meter& rec, const Meter& parser) noexcept {
	Snapshot s;
	for (size_t i = 0; i < static_cast<size_t>(Ctr::Count); i++) s.c[i] = c.v[i].load(std::memory_order_relaxed);
	for (size_t i = 0; i < static_cast<size_t>(Slot::Count); i++) s.ns[i] = (i == static_cast<size_t>(Slot::Parse)) ? parser.Ns(Slot::Own) : rec.Ns(static_cast<Slot>(i));
	for (size_t i = 0; i < static_cast<size_t>(Tm::Count); i++) {
		s.tm_ns[i] = GlobalTimers().ns[i].load(std::memory_order_relaxed);
		s.tm_n[i]  = GlobalTimers().n[i].load(std::memory_order_relaxed);
	}
	s.frames = c.frames.load(std::memory_order_relaxed);
	return s;
}

int FormatStatsLine(const Snapshot& n, const Snapshot& b, char* out, size_t cap) noexcept {
	const uint64_t fr = n.frames > b.frames ? n.frames - b.frames : 0;
	if (fr == 0) return std::snprintf(out, cap, "KeelCp 0f");
	const double f = static_cast<double>(fr);
	auto ms  = [&](Slot s) { const auto i = static_cast<size_t>(s); return static_cast<double>(n.ns[i] - b.ns[i]) / 1e6 / f; };
	auto per = [&](Ctr c) { const auto i = static_cast<size_t>(c); return static_cast<double>(n.c[i] - b.c[i]) / f; };
	const double wait = ms(Slot::WaitCpuRead) + ms(Slot::WaitLabel) + ms(Slot::WaitFlip) + ms(Slot::WaitUnmap) + ms(Slot::WaitIdle) +
	                    ms(Slot::WaitShutdown) + ms(Slot::WaitTick);
	const int len = std::snprintf(out, cap,
	    "KeelCp %lluf: rec own %.3f renderer %.3f wait %.3f (cpread %.3f label %.3f flip %.3f unmap %.3f idle %.3f tick %.3f) ms/f | "
	    "parse %.3f ms/f | ops/f %.1f draws %.1f dispatches %.1f snap %.1f drains %.2f (label %.2f) flushes %.2f (held %.2f) "
	    "waits %.2f (label %.2f flip %.2f reg %.2f other %.2f) eop %.1f labels %.1f flips %.2f bad %llu",
	    static_cast<unsigned long long>(fr), ms(Slot::Own), ms(Slot::Renderer), wait, ms(Slot::WaitCpuRead), ms(Slot::WaitLabel),
	    ms(Slot::WaitFlip), ms(Slot::WaitUnmap), ms(Slot::WaitIdle), ms(Slot::WaitTick), ms(Slot::Parse), per(Ctr::Ops),
	    per(Ctr::Draws), per(Ctr::Dispatches), per(Ctr::Snapshots), per(Ctr::DrainsDraws) + per(Ctr::DrainsLabel) + per(Ctr::DrainsPriority),
	    per(Ctr::DrainsLabel), per(Ctr::FlushesTaken), per(Ctr::FlushesHeld),
	    per(Ctr::WaitsLabel) + per(Ctr::WaitsFlip) + per(Ctr::WaitsReg) + per(Ctr::WaitsOther), per(Ctr::WaitsLabel), per(Ctr::WaitsFlip),
	    per(Ctr::WaitsReg), per(Ctr::WaitsOther), per(Ctr::Eop), per(Ctr::Labels), per(Ctr::Flips),
	    static_cast<unsigned long long>(n.c[static_cast<size_t>(Ctr::BadPackets)]));
	if (len < 0 || static_cast<size_t>(len) >= cap) return len;
	// keeldrain 12-14 tail: recorder wall split (ms/f, count/f) + forced commits by source + failed waits by class.
	auto tm  = [&](Tm t) { const auto i = static_cast<size_t>(t); return static_cast<double>(n.tm_ns[i] - b.tm_ns[i]) / 1e6 / f; };
	auto tn  = [&](Tm t) { const auto i = static_cast<size_t>(t); return static_cast<double>(n.tm_n[i] - b.tm_n[i]) / f; };
	const int more = std::snprintf(out + len, cap - static_cast<size_t>(len),
	    " | t park %.3f (%.1f) idle %.3f (%.1f) drain %.3f (%.1f) ask %.3f (%.1f) flush %.3f (%.1f) fence %.3f (%.1f) ms/f"
	    " | susp label %.3f (%.1f) owed %.3f (%.1f) plain %.3f (%.1f) ms/f"
	    " | forced wait-label %.2f owed %.2f other %.2f carry %.2f | fail label %.2f owed %.2f plain %.2f | asks wait %.2f noprog %.2f"
	    " | carry asks %.2f stale %.2f at-compute %.2f | ind kept %.1f fb %.1f | ask cache %.1f",
	    tm(Tm::Park), tn(Tm::Park), tm(Tm::Idle), tn(Tm::Idle), tm(Tm::Drain), tn(Tm::Drain), tm(Tm::Ask), tn(Tm::Ask), tm(Tm::Flush),
	    tn(Tm::Flush), tm(Tm::Fence), tn(Tm::Fence), tm(Tm::SuspLabel), tn(Tm::SuspLabel), tm(Tm::SuspOwed), tn(Tm::SuspOwed),
	    tm(Tm::SuspPlain), tn(Tm::SuspPlain), per(Ctr::FlushForcedWaitLabel), per(Ctr::FlushForcedOwed), per(Ctr::FlushForcedOther),
	    per(Ctr::CarryFlushes), per(Ctr::WaitFailLabel), per(Ctr::WaitFailOwed), per(Ctr::WaitFailPlain), per(Ctr::WaitAsks),
	    per(Ctr::AsksNoProgress), per(Ctr::CarryAsks), per(Ctr::CarryStale), per(Ctr::CarryAtCompute),
	    per(Ctr::IndirectFenceKept), per(Ctr::IndirectFenceFallback), per(Ctr::AskCacheHits));
	return more < 0 ? len : len + more;
}

bool ReportFrame(uint32_t every, void (*sink)(const char*)) noexcept {
	static Snapshot last;
	Counters&       c = Global();
	const uint64_t  fr = c.frames.fetch_add(1, std::memory_order_relaxed) + 1;
	if (every == 0 || sink == nullptr || fr - last.frames < every) return false;
	RecorderMeter().Flush(NowNs());
	const Snapshot now = Take(c, RecorderMeter(), ParserMeter());
	char           line[1536];
	FormatStatsLine(now, last, line, sizeof(line));
	sink(line);
	last = now;
	return true;
}

namespace {
void StderrSink(const char* line) { std::fprintf(stderr, "[keel-cp] %s\n", line); }
std::atomic<void (*)(const char*)> g_report_sink {nullptr};
} // namespace
void SetReportSink(void (*sink)(const char*)) noexcept { g_report_sink.store(sink, std::memory_order_release); }
void (*ReportSink() noexcept)(const char*) {
	auto* s = g_report_sink.load(std::memory_order_acquire);
	return s != nullptr ? s : &StderrSink;
}

int FormatSummary(const Counters& c, char* out, size_t cap) noexcept {
	auto g = [&](Ctr k) { return static_cast<unsigned long long>(c.Get(k)); };
	return std::snprintf(out, cap,
	    "ops %llu draws %llu dispatches %llu snap %llu waits %llu (label %llu flip %llu reg %llu other %llu) eop %llu labels %llu "
	    "flushes %llu (held %llu) bad %llu",
	    g(Ctr::Ops), g(Ctr::Draws), g(Ctr::Dispatches), g(Ctr::Snapshots), g(Ctr::WaitsLabel) + g(Ctr::WaitsFlip) + g(Ctr::WaitsReg) + g(Ctr::WaitsOther),
	    g(Ctr::WaitsLabel), g(Ctr::WaitsFlip), g(Ctr::WaitsReg), g(Ctr::WaitsOther), g(Ctr::Eop), g(Ctr::Labels), g(Ctr::FlushesTaken),
	    g(Ctr::FlushesHeld), g(Ctr::BadPackets));
}

} // namespace Keel::Cp::stats
