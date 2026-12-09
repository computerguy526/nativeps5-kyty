#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWPREP_CPGAPS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWPREP_CPGAPS_H_

#include "common/fastTicks.h"
#include "common/limiter.h"
#include "common/onceValue.h"
#include "graphics/host_gpu/renderer/drawPrep/gpuWaitSites.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <x86intrin.h>
#endif

#include <chrono>

// KYTY_CP_GAP_STATS=1 (diagnostic, default off): where the command processor thread's time goes
// between draw commits (KYTY_CP_COMMIT_STATS' "gap"), as exclusive time per cause.
//
// Every instrumented region on the GPU thread is a scope with a category; a scope's time minus the
// time of the scopes nested in it is its own (exclusive) time, so the categories add up to the
// thread's wall time; what no scope covers is the scheduler loop ("loop"). Regions:
//  - commit: DrawPrep::Engine::Commit / ExecuteIndirect's draw (what CommitStats calls a commit);
//  - headself / headwait: ReadyHead preparing the head itself or waiting for (and stealing next to)
//    the worker that holds it, by the window state the wait began with (barrier: the head is the
//    first draw after a draw-prep stop; start: the first after a run start; shallow: at most two
//    slots published; deep: more);
//  - ops by kind (CommandProcessor::ExecuteOp): draw ops outside their commit (serial fallbacks,
//    slot bookkeeping, indirect argument reads), dispatches split into program (GetComputeProgram:
//    SRT materialization), pipeline, bind (PrepareBindings + FindBuffers), bda (PrepareBda and BDA
//    write preparation), rebind (RebindImages/Buffers), emit (descriptors, barriers, the dispatch,
//    the BDA settle) and the rest; end-of-pipe/release-mem, event writes, WRITE_DATA, DMA_DATA,
//    waits, flips and other ops;
//  - the resolver's own loop (KYTY_CP_SEQ=1), its starvation (the sequencer has not parsed the
//    next op yet), service commands, other queues' slices, command-buffer flushes, the garbage
//    collector;
//  - nested anywhere: GPU waits (MasterSemaphore::Wait, by ScopedGpuWaitReason: drains = readbacks,
//    occlusion publication, other), CP recorder drains and ring-space waits, submit-dependency
//    waits, texture uploads, protection calls and write faults on this thread (FaultCost);
//  - idle: no submission or command at all; blocked: every queue suspended on a wait.
// The nested categories also report the part of them inside commits ("in commit").
// One console line every 10 s (KYTY_CP_GAP_STATS_INTERVAL_MS) at a guest frame boundary,
// "CpGaps <seconds>s: ..." in ms per frame.
// Costs two TSC reads per op and region (~0.2-0.4 ms per frame at 6,000 draws).
namespace Libs::Graphics::CpGaps {

enum class Cat : uint8_t {
	Commit,
	HeadSelf,
	HeadWait,      // a wait that began right after a stop, with a shallow or a deep window:
	HeadWaitStart, // (DrawPrepCommitWaits{Barrier,Start,Shallow,Deep}); HeadWait = barrier
	HeadWaitShallow,
	HeadWaitDeep,
	DrawOp,
	DispatchProgram,
	ProgPrepare,     // nested program-lookup parts (any caller on this thread): PrepareProgram,
	ProgKey,         // ProgramCache key + source memo, materialization (SRT walk), permutation
	ProgMaterialize, // lookup
	ProgPermutation,
	DispatchPipeline,
	DispatchBind,
	DispatchBda,
	DispatchRebind,
	DispatchEmit,
	DispatchOp,
	EndOfPipe,
	EventWrite,
	WriteData,
	DmaData,
	WaitOp,
	FlipOp,
	OtherOp,
	Resolver,
	Starved,
	Service,
	Slice,
	Flush,
	Gc,
	GpuWaitDrain,
	GpuWaitOcclusion,
	GpuWaitOther,
	// nps5 saroscp: waits tagged by their caller (Profiler::FrameWait), split out of gpuwait.other.
	GpuWaitUnmap,
	GpuWaitPredication,
	GpuWaitGds,
	// nps5 lazyset P0: BDA write settles (synchronous, early finish of a pending one, downloads).
	GpuWaitBda,
	RecorderWait,
	SubmitWait,
	TextureUpload,
	Protect,
	Fault,
	Idle,
	Blocked,
	Count
};

constexpr size_t CatCount = static_cast<size_t>(Cat::Count);

[[nodiscard]] const char* CatName(Cat cat) noexcept;

// The accounting itself (one thread; the clock is passed in, so tests drive it).
class Ledger {
public:
	static constexpr uint32_t MaxDepth = 24;

	void Enter(Cat cat, uint64_t now) noexcept {
		m_calls[Index(cat)]++;
		if (m_depth >= MaxDepth) {
			m_depth++;
			m_overflows++;
			return;
		}
		auto& frame   = m_stack[m_depth++];
		frame.cat     = cat;
		frame.start   = now;
		frame.segment = now;
		frame.child   = 0;
		if (cat == Cat::Commit) {
			m_commit_depth++;
		}
	}
	// The innermost scope's category from `now` on (its time so far stays with the old one).
	void Switch(Cat cat, uint64_t now) noexcept {
		if (m_depth == 0 || m_depth > MaxDepth) {
			return;
		}
		auto& frame = m_stack[m_depth - 1];
		if (frame.cat == cat) {
			return;
		}
		Account(frame, now, InsideCommit(frame));
		if (frame.cat == Cat::Commit) {
			m_commit_depth--;
		}
		if (cat == Cat::Commit) {
			m_commit_depth++;
		}
		frame.cat     = cat;
		frame.segment = now;
		frame.child   = 0;
	}
	void Exit(uint64_t now) noexcept {
		if (m_depth == 0) {
			return;
		}
		if (m_depth > MaxDepth) {
			m_depth--;
			return;
		}
		auto& frame = m_stack[m_depth - 1];
		Account(frame, now, InsideCommit(frame));
		if (frame.cat == Cat::Commit) {
			m_commit_depth--;
		}
		const auto duration = now - frame.start;
		m_depth--;
		if (m_depth != 0 && m_depth <= MaxDepth) {
			m_stack[m_depth - 1].child += duration;
		}
	}
	// The innermost scope's whole time so far and from now on belongs to `cat` (a category known
	// only at the scope's end). Not for commits.
	void Relabel(Cat cat) noexcept {
		if (m_depth == 0 || m_depth > MaxDepth || cat == Cat::Commit) {
			return;
		}
		auto& frame = m_stack[m_depth - 1];
		if (frame.cat != Cat::Commit) {
			frame.cat = cat;
		}
	}
	// Time measured elsewhere (`ticks`) that belongs to `cat` and lies inside the current scope.
	void AddNested(Cat cat, uint64_t ticks) noexcept {
		m_calls[Index(cat)]++;
		m_ticks[Index(cat)] += ticks;
		if (m_commit_depth != 0) {
			m_in_commit[Index(cat)] += ticks;
		}
		if (m_depth != 0 && m_depth <= MaxDepth) {
			m_stack[m_depth - 1].child += ticks;
		}
	}

	[[nodiscard]] uint64_t Ticks(Cat cat) const noexcept { return m_ticks[Index(cat)]; }
	[[nodiscard]] uint64_t InCommit(Cat cat) const noexcept { return m_in_commit[Index(cat)]; }
	[[nodiscard]] uint64_t Calls(Cat cat) const noexcept { return m_calls[Index(cat)]; }
	[[nodiscard]] uint32_t Depth() const noexcept { return m_depth; }
	[[nodiscard]] uint64_t Overflows() const noexcept { return m_overflows; }
	// Totals of the closed (and closed parts of the open) scopes; open scopes keep running.
	void ResetTotals() noexcept {
		m_ticks     = {};
		m_in_commit = {};
		m_calls     = {};
		m_overflows = 0;
	}
	// Brings every open scope's time up to `now` into the totals (before a report) so that a long
	// open scope (an idle wait across the report) is not reported in a later interval at once.
	void Flush(uint64_t now) noexcept {
		const auto depth = m_depth < MaxDepth ? m_depth : MaxDepth;
		// Outer scopes first: an open inner scope's time so far is nested time of its parent.
		uint32_t commits = 0;
		for (uint32_t i = 0; i < depth; i++) {
			auto& frame = m_stack[i];
			if (i + 1 < depth) {
				frame.child += now - m_stack[i + 1].start;
			}
			Account(frame, now, commits != 0);
			commits += frame.cat == Cat::Commit ? 1u : 0u;
		}
		// Everything up to `now` is accounted: every open scope continues from here.
		for (uint32_t i = 0; i < depth; i++) {
			m_stack[i].start   = now;
			m_stack[i].segment = now;
			m_stack[i].child   = 0;
		}
	}
	// The scope chain's categories, innermost last (tests).
	[[nodiscard]] Cat At(uint32_t level) const noexcept { return m_stack[level].cat; }

private:
	struct Frame {
		Cat      cat     = Cat::Count;
		uint64_t start   = 0; // the scope's start (its parent's child time at exit)
		uint64_t segment = 0; // the current category's start
		uint64_t child   = 0; // nested time inside the current segment
	};
	static constexpr size_t Index(Cat cat) noexcept { return static_cast<size_t>(cat); }
	// The innermost scope `frame` lies inside a commit (an enclosing one, not itself).
	[[nodiscard]] bool InsideCommit(const Frame& frame) const noexcept {
		return m_commit_depth > (frame.cat == Cat::Commit ? 1u : 0u);
	}
	void Account(const Frame& frame, uint64_t now, bool inside_commit) noexcept {
		const auto elapsed = now - frame.segment;
		const auto own     = elapsed > frame.child ? elapsed - frame.child : 0;
		m_ticks[Index(frame.cat)] += own;
		if (inside_commit) {
			m_in_commit[Index(frame.cat)] += own;
		}
	}

	std::array<Frame, MaxDepth>      m_stack {};
	uint32_t                         m_depth        = 0;
	uint32_t                         m_commit_depth = 0;
	uint64_t                         m_overflows    = 0;
	std::array<uint64_t, CatCount>   m_ticks {};
	std::array<uint64_t, CatCount>   m_in_commit {};
	std::array<uint64_t, CatCount>   m_calls {};
};

[[nodiscard]] inline bool Enabled() noexcept {
	static std::atomic<int64_t> enabled_once {Common::OnceUnset};
	const auto enabled = static_cast<bool>(Common::Once(enabled_once, [] {
		const auto* value = std::getenv("KYTY_CP_GAP_STATS");
		return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
	}));
	return enabled;
}

[[nodiscard]] inline uint64_t Tsc() noexcept {
	return Common::FastTicks(); // nps5 cpcommit: arm64 = CNTVCT_EL0, not steady_clock
}

// Counted events (per frame in the line): guest readbacks the command processor served by a
// drain (a write; bytes of the current recording; an address-writing shader in it; another
// reason; a read of this thread), and KYTY_READBACK_FLUSH_SIDE's flushes and the side copies
// they made possible.
enum class Event : uint8_t {
	DrainWrite,
	DrainCurrentWriter,
	DrainUnbounded,
	DrainOther,
	DrainGpuThread,
	SideFlushes,
	SideFlushCopies,
	Count
};
constexpr size_t EventCount = static_cast<size_t>(Event::Count);

// nps5 ryS3: named call sites whose wall time (inclusive: the GPU wait, the readback's recording
// and its publication) is measured where they are entered, so a pass's nested GPU waits can be
// attributed to the caller (CpPass "nested_<site>_ms/frame", one "CpGapsSites" line per interval):
// DccReadback / CmaskReadback = TextureCache's CPU fallback of a colour fast-clear decision (and
// KYTY_DCC_ALIAS_EXACT=verify's readback), a BufferCache::ReadMemory of the metadata on this
// thread; CpRead = RenderContext::SynchronizeGpuBackingForRead (the CP's own reads of GPU-written
// guest bytes: decision packets, indirect / instance counts, SRT readiness); SrtReady = the part of
// those made for shader resource readiness (PipelineCache's missing-range synchronization).
enum class Site : uint8_t { DccReadback, CmaskReadback, CpRead, SrtReady, Count };
constexpr size_t                    SiteCount = static_cast<size_t>(Site::Count);
[[nodiscard]] constexpr const char* SiteName(Site site) noexcept {
	switch (site) {
		case Site::DccReadback: return "dcc";
		case Site::CmaskReadback: return "cmask";
		case Site::CpRead: return "cpread";
		case Site::SrtReady: return "srt";
		case Site::Count: break;
	}
	return "?";
}

// Outermost-entry wall time and calls per site (a site re-entered inside itself counts once).
struct SiteLedger {
	std::array<uint64_t, SiteCount> ticks {};
	std::array<uint64_t, SiteCount> calls {};
	std::array<uint32_t, SiteCount> depth {};

	// True when this entry is the outermost one of `site` (the caller times it).
	[[nodiscard]] bool Enter(Site site) noexcept { return depth[static_cast<size_t>(site)]++ == 0; }
	void               Exit(Site site, bool outermost, uint64_t elapsed) noexcept {
		const auto i = static_cast<size_t>(site);
		depth[i]--;
		if (outermost) {
			ticks[i] += elapsed;
			calls[i]++;
		}
	}
	// Ticks since `start` (a copy of `ticks`) per site.
	[[nodiscard]] std::array<uint64_t, SiteCount>
	Since(const std::array<uint64_t, SiteCount>& start) const noexcept {
		std::array<uint64_t, SiteCount> delta {};
		for (size_t i = 0; i < SiteCount; i++) {
			delta[i] = ticks[i] > start[i] ? ticks[i] - start[i] : 0;
		}
		return delta;
	}
};

// The GPU thread's ledger (null on every other thread, and while the diagnostic is off).
// KYTY_CP_PASS_STATS=1 (with KYTY_CP_GAP_STATS=1): draw commits by the final draw's attachment
// signature.
struct DrawPassKey {
	uint32_t width        = 0;
	uint32_t height       = 0;
	uint32_t colors       = 0;
	uint32_t color_format = 0;
	uint32_t depth_format = 0;

	bool operator==(const DrawPassKey&) const = default;
};

struct DrawPassSample {
	DrawPassKey key;
	uint64_t    binding_ticks          = 0;
	uint64_t    descriptor_ticks       = 0;
	uint64_t    rebind_ticks           = 0;
	uint64_t    shader_table_bindings  = 0;
	uint64_t    shader_table_bytes     = 0;
	int64_t     shader_table_reduction = 0;
	int64_t     shader_byte_reduction  = 0;
	// nps5 saroscp: ledger time nested in this commit (protect, drains, side copies, uploads,
	// faults).
	uint64_t nested_protect = 0;
	uint64_t nested_drain   = 0;
	uint64_t nested_side    = 0;
	uint64_t nested_upload  = 0;
	uint64_t nested_fault   = 0;
	// nps5 ryS3: SiteLedger ticks inside this commit, per site.
	std::array<uint64_t, SiteCount> nested_site {};
};

struct DrawPassTotals {
	DrawPassKey key;
	uint64_t    draws                  = 0;
	uint64_t    ticks                  = 0;
	uint64_t    binding_ticks          = 0;
	uint64_t    descriptor_ticks       = 0;
	uint64_t    rebind_ticks           = 0;
	uint64_t    shader_table_bindings  = 0;
	uint64_t    shader_table_bytes     = 0;
	int64_t     shader_table_reduction = 0;
	int64_t     shader_byte_reduction  = 0;
	uint64_t    nested_protect         = 0;
	uint64_t    nested_drain           = 0;
	uint64_t    nested_side            = 0;
	uint64_t    nested_upload          = 0;
	uint64_t    nested_fault           = 0;
	std::array<uint64_t, SiteCount> nested_site {};
};

struct ThreadState {
	Ledger                           ledger;
	double                           ticks_per_ns = 1.0;
	std::array<uint64_t, EventCount> events {};
	// KYTY_CP_GAP_CPU=1: inclusive thread CPU cycles and wall TSC ticks of the outermost scope of
	// each category in CpuCats (commits, faults, drains, service commands, draw ops), so the line
	// tells how much of their wall time the thread was on a processor.
	std::array<uint64_t, CatCount> cpu_cycles {};
	std::array<uint64_t, CatCount> cpu_wall {};
	std::array<uint32_t, CatCount> cpu_depth {};
	DrawPassSample*                draw_pass_sample = nullptr;
	SiteLedger                     sites;      // nps5 ryS3
	GpuWaitSites::Ledger           wait_sites; // nps5 lazyset P0: "GpuWaitSites" line
	// Last entry is the overflow bucket.
	std::array<DrawPassTotals, 33> draw_pass_totals {};
};
inline constinit thread_local ThreadState* t_state = nullptr;

// nps5 lazyset P0: the CpGaps category of a GPU wait by its caller's Profiler::FrameWait reason
// (MasterSemaphore::Wait). A template so the unit tests use a stand-in enum with the same names.
template <typename Reason>
[[nodiscard]] constexpr Cat GapCatOf(Reason reason) noexcept {
	switch (reason) {
		case Reason::GpuWaitDrain: return Cat::GpuWaitDrain;
		case Reason::GpuWaitOcclusion: return Cat::GpuWaitOcclusion;
		case Reason::GpuWaitUnmap: return Cat::GpuWaitUnmap;
		case Reason::GpuWaitPredication: return Cat::GpuWaitPredication;
		case Reason::GpuWaitGds: return Cat::GpuWaitGds;
		case Reason::GpuWaitBda: return Cat::GpuWaitBda;
		default: return Cat::GpuWaitOther;
	}
}

// nps5 lazyset P0: books one blocking GPU wait of this thread under its site (no-op off the GPU
// thread and while KYTY_CP_GAP_STATS is off).
inline void NoteWaitSite(GpuWaitSites::Site site, uint64_t wait_ns, bool full_drain) noexcept {
	if (t_state != nullptr) [[unlikely]] {
		t_state->wait_sites.Note(site, wait_ns, full_drain);
	}
}

// KYTY_CP_GAP_CPU (diagnostic, default off; needs KYTY_CP_GAP_STATS=1).
[[nodiscard]] inline bool CpuEnabled() noexcept {
	static const bool enabled = [] {
		const auto* value = std::getenv("KYTY_CP_GAP_CPU");
		return value != nullptr && value[0] == '1';
	}();
	return enabled;
}
// The calling thread's CPU cycles (set by AttachThread on the GPU thread; null elsewhere).
inline uint64_t (*g_thread_cycles)() noexcept = nullptr;
[[nodiscard]] inline uint64_t ThreadCycles() noexcept {
	return g_thread_cycles != nullptr ? g_thread_cycles() : 0;
}
[[nodiscard]] constexpr bool CpuCat(Cat cat) noexcept {
	return cat == Cat::Commit || cat == Cat::Fault || cat == Cat::GpuWaitDrain ||
	       cat == Cat::Service || cat == Cat::DrawOp || cat == Cat::HeadWaitDeep;
}

// KYTY_LIMITER (common/limiter.h): the scopes that are command-processor waits. Constant-folded at
// every call site with a literal category, so the other scopes (draw ops, dispatch phases, ...) pay
// nothing.
[[nodiscard]] constexpr bool LimiterBucketOf(Cat cat, Common::Limiter::Bucket& out) noexcept {
	using B = Common::Limiter::Bucket;
	switch (cat) {
		case Cat::GpuWaitDrain: out = B::WaitDrain; return true;
		case Cat::GpuWaitUnmap: out = B::WaitUnmap; return true;
		case Cat::GpuWaitOcclusion: out = B::WaitOcclusion; return true;
		case Cat::GpuWaitPredication: out = B::WaitPredication; return true;
		case Cat::GpuWaitGds: out = B::WaitGds; return true;
		case Cat::GpuWaitBda: out = B::WaitBda; return true;
		case Cat::GpuWaitOther: out = B::WaitOther; return true;
		case Cat::Idle: out = B::Idle; return true;
		case Cat::Blocked: out = B::Blocked; return true;
		case Cat::Starved: out = B::Starved; return true;
		case Cat::HeadWait:
		case Cat::HeadWaitStart:
		case Cat::HeadWaitShallow:
		case Cat::HeadWaitDeep: out = B::HeadWait; return true;
		case Cat::RecorderWait:
		case Cat::SubmitWait: out = B::RecWait; return true;
		default: return false;
	}
}

class Scope {
public:
	explicit Scope(Cat cat) noexcept {
		if (Common::Limiter::Bucket bucket {}; LimiterBucketOf(cat, bucket)) {
			if (Common::Limiter::Detail::t_cp) [[unlikely]] {
				m_limiter = true;
				Common::Limiter::Detail::Enter(bucket);
			}
		}
		if (Enabled()) [[unlikely]] {
			m_state = t_state;
			if (m_state != nullptr) {
				const auto now = Tsc();
				m_state->ledger.Enter(cat, now);
				if (CpuCat(cat) && CpuEnabled()) {
					m_cat_seen = cat;
					if (m_state->cpu_depth[static_cast<size_t>(cat)]++ == 0) {
						m_cat    = cat;
						m_cycles = ThreadCycles();
						m_tsc    = now;
					}
				}
			}
		}
	}
	~Scope() {
		if (m_limiter) [[unlikely]] {
			Common::Limiter::Detail::Exit();
		}
		if (m_state != nullptr) [[unlikely]] {
			const auto now = Tsc();
			m_state->ledger.Exit(now);
			if (m_tsc != 0) {
				const auto i = static_cast<size_t>(m_cat);
				m_state->cpu_cycles[i] += ThreadCycles() - m_cycles;
				m_state->cpu_wall[i] += now - m_tsc;
			}
			if (m_cat_seen != Cat::Count) {
				m_state->cpu_depth[static_cast<size_t>(m_cat_seen)]--;
			}
		}
	}
	Scope(const Scope&)            = delete;
	Scope& operator=(const Scope&) = delete;

private:
	ThreadState* m_state    = nullptr;
	Cat          m_cat      = Cat::Count;
	Cat          m_cat_seen = Cat::Count;
	uint64_t     m_cycles   = 0;
	uint64_t     m_tsc      = 0;
	bool         m_limiter  = false;
};

// nps5 saroscp: the in-commit ledger totals the per-pass nested split reads (protect, drain,
// gpuwait.other (side-copy waits included), upload, fault), in this order.
inline constexpr std::array<Cat, 5> kPassNestedCats = {
    Cat::Protect, Cat::GpuWaitDrain, Cat::GpuWaitOther, Cat::TextureUpload, Cat::Fault};

// KYTY_CP_PASS_STATS=1 with KYTY_CP_GAP_STATS=1 records the same inclusive commit
// boundary by the final draw's attachment signature. Non-draw commits remain unclassified.
class DrawCommitScope {
public:
	DrawCommitScope() noexcept;
	~DrawCommitScope();
	DrawCommitScope(const DrawCommitScope&)            = delete;
	DrawCommitScope& operator=(const DrawCommitScope&) = delete;

private:
	Scope                   m_gap {Cat::Commit};
	ThreadState*            m_state    = nullptr;
	DrawPassSample*         m_previous = nullptr;
	DrawPassSample          m_sample;
	uint64_t                m_start = 0;
	std::array<uint64_t, 5> m_nested_start {};
	std::array<uint64_t, SiteCount> m_site_start {};
};

// nps5 ryS3: times one entry of a named site on the GPU thread (nothing elsewhere or while
// KYTY_CP_GAP_STATS is off).
class SiteScope {
public:
	explicit SiteScope(Site site) noexcept: m_site(site) {
		if (Enabled()) [[unlikely]] {
			m_state = t_state;
			if (m_state != nullptr) {
				m_outermost = m_state->sites.Enter(site);
				if (m_outermost) {
					m_start = Tsc();
				}
			}
		}
	}
	~SiteScope() {
		if (m_state != nullptr) [[unlikely]] {
			m_state->sites.Exit(m_site, m_outermost, m_outermost ? Tsc() - m_start : 0);
		}
	}
	SiteScope(const SiteScope&)            = delete;
	SiteScope& operator=(const SiteScope&) = delete;

private:
	ThreadState* m_state = nullptr;
	uint64_t     m_start = 0;
	Site         m_site;
	bool         m_outermost = false;
};

[[nodiscard]] inline DrawPassSample* CurrentDrawPassSample() noexcept {
	return t_state != nullptr ? t_state->draw_pass_sample : nullptr;
}

// The innermost scope continues as `cat` (dispatch phases).
inline void Phase(Cat cat) noexcept {
	if (Enabled()) [[unlikely]] {
		if (auto* state = t_state; state != nullptr) {
			state->ledger.Switch(cat, Tsc());
		}
	}
}

inline void Note(Event event) noexcept {
	if (Enabled()) [[unlikely]] {
		if (auto* state = t_state; state != nullptr) {
			state->events[static_cast<size_t>(event)]++;
		}
	}
}

// The innermost scope is `cat` (all of its time).
inline void Relabel(Cat cat) noexcept {
	if (Enabled()) [[unlikely]] {
		if (auto* state = t_state; state != nullptr) {
			state->ledger.Relabel(cat);
		}
	}
}

// Externally timed work of this thread (steady_clock nanoseconds) inside the current scope.
inline void NestedNs(Cat cat, uint64_t ns) noexcept {
	if (Enabled()) [[unlikely]] {
		if (auto* state = t_state; state != nullptr) {
			state->ledger.AddNested(cat, static_cast<uint64_t>(static_cast<double>(ns) *
			                                                   state->ticks_per_ns));
		}
	}
}

// The sequencer's parse stops (any thread; the line's "stops/f"): lockstep ops by kind, and the
// pending-write stops. A lockstep read also records its guest address (the 2 MiB regions most
// read).
enum class Stop : uint8_t {
	WaitSelfLabel,
	WaitOther,
	FlipWait,
	Predication,
	CondExec,
	Branch,
	RegisterRead,          // LockstepRead of register pairs (GPU-touched pages)
	CommandBytes,          // LockstepRead of command bytes
	PendingWrite,          // a front read under a pending CP write
	RegisterReadFineClean, // diagnostic: a RegisterRead the 1 KiB marks call untouched
	// KYTY_CLEAN_UNTOUCHED_DIAG: the marking sources of a RegisterRead's pages
	// (GpuTouched::DiagSource order)
	RegisterReadByBufferDirty,
	RegisterReadByTrackerGpu,
	RegisterReadByImageGpu,
	RegisterReadByPublication,
	Count
};
constexpr size_t StopCount = static_cast<size_t>(Stop::Count);
void             NoteStopSlow(Stop stop, uint64_t address) noexcept;
inline void      NoteStop(Stop stop, uint64_t address = 0) noexcept {
	if (Enabled()) [[unlikely]] {
		NoteStopSlow(stop, address);
	}
}

// GPU thread: starts the accounting on the calling thread (when enabled).
void AttachThread();
// GPU thread: a guest frame boundary (the processor reset after sceAgcSuspendPoint); prints the
// line every 10 s.
void NoteFrame();

} // namespace Libs::Graphics::CpGaps

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWPREP_CPGAPS_H_
