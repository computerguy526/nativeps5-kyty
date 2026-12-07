#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWPREP_GPUWAITSITES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWPREP_GPUWAITSITES_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>

// nps5 lazyset P0 (cpdesign-2026-12-07 section 5): where the command processor's GPU waits come from.
// With KYTY_CP_GAP_STATS=1 every blocking MasterSemaphore::Wait on the GPU thread (and the
// KYTY_CP_LEAD_MAX_MS bound's own wait) is booked once under a site: the innermost ScopedWaitSite
// of the calling thread, else the caller's Profiler::ScopedGpuWaitReason (drain, unmap, bda, ...),
// else "other" (still unnamed). One console line per CpGaps interval:
//   "GpuWaitSites 10s: <site> <waits>/f <ms>/f full <full drains>/f ..." (zero rows omitted)
// where a full drain is a wait on the newest submitted tick. Pure header: no clock, no logging, so
// the unit tests (tests/GpuWaitSitesTests.cpp) drive it directly.
namespace Libs::Graphics::GpuWaitSites {

enum class Site : uint8_t {
	None, // no explicit site: the wait reason names it
	// explicit call sites (ScopedWaitSite)
	BdaSettle,       // BufferCache::SettleBdaWrites: the synchronous settle after a BDA-writing dispatch
	BdaPending,      // BufferCache::ProcessPendingBdaSettles(true): an async/lazy settle finished early
	BdaTail,         // FaultManager::FetchBdaStoreLogTail: the store-log entries past the prefix
	BdaMerge,        // KYTY_BDA_CPU_MERGE: the page download
	PublicationWait, // BufferCache::WaitBackingPublications (direct reads of published bytes)
	CpRead,          // RenderContext::SynchronizeGpuBackingForRead's publication wait
	WriteBacks,      // RenderContext::WaitWriteBacks (image write-backs)
	GcDownload,      // BufferCache garbage collector's synchronous download
	FaultArea,       // FaultManager::ProcessFaultBuffer reusing a fault area
	InplaceHeap,     // KYTY_INPLACE heap slot reuse
	BufferLive,      // KYTY_BDA_LIVE_PAGES (bufferCacheLive.cpp)
	RtReadback,      // native ray tracing readback
	FlushAndWait,    // CommandProcessor::BufferFlushAndWait / BufferWait, TextureCache flush-and-wait
	FrameDump,       // swapchain frame dump (diagnostic)
	Lead,            // KYTY_CP_LEAD_MAX_MS bound (its own semaphore wait)
	// reason-derived names (no explicit site; Profiler::FrameWait of the caller)
	ReasonDrain,
	ReasonOcclusion,
	ReasonStreamWrap,
	ReasonLodStats,
	ReasonUnmap,
	ReasonPredication,
	ReasonGds,
	ReasonSideCopy,
	ReasonBda,
	Other, // untagged and unnamed
	Count
};
constexpr size_t SiteCount = static_cast<size_t>(Site::Count);

[[nodiscard]] constexpr const char* SiteName(Site site) noexcept {
	constexpr const char* names[] = {"none",       "bda.settle",  "bda.pending", "bda.tail",     "bda.merge",
	                                 "pubwait",    "cpread",      "writebacks",  "gc.download",  "faultarea",
	                                 "inplace",    "bdalive",     "rt",          "flushwait",    "framedump",
	                                 "lead",       "drain",       "occlusion",   "streamwrap",   "lodstats",
	                                 "unmap",      "predication", "gds",         "sidecopy",     "bda",
	                                 "other"};
	static_assert(sizeof(names) / sizeof(names[0]) == SiteCount, "one name per site");
	const auto i = static_cast<size_t>(site);
	return i < SiteCount ? names[i] : "?";
}

// The site a wait is booked under: the explicit one, else the reason's. `Reason` is
// Profiler::FrameWait in the renderer; a template so the unit tests use a stand-in enum with the
// same enumerator names (common/profiler.h is not a standalone header).
template <typename Reason>
[[nodiscard]] constexpr Site SiteOf(Site explicit_site, Reason reason) noexcept {
	if (explicit_site != Site::None) {
		return explicit_site;
	}
	switch (reason) {
		case Reason::GpuWaitDrain: return Site::ReasonDrain;
		case Reason::GpuWaitOcclusion: return Site::ReasonOcclusion;
		case Reason::GpuWaitStreamWrap: return Site::ReasonStreamWrap;
		case Reason::GpuWaitLodStats: return Site::ReasonLodStats;
		case Reason::GpuWaitUnmap: return Site::ReasonUnmap;
		case Reason::GpuWaitPredication: return Site::ReasonPredication;
		case Reason::GpuWaitGds: return Site::ReasonGds;
		case Reason::GpuWaitSideCopy: return Site::ReasonSideCopy;
		case Reason::GpuWaitBda: return Site::ReasonBda;
		default: return Site::Other;
	}
}

// The calling thread's explicit site (innermost ScopedWaitSite wins; restored on exit).
inline constinit thread_local Site t_site = Site::None;

class ScopedWaitSite {
public:
	explicit ScopedWaitSite(Site site) noexcept: m_previous(t_site) { t_site = site; }
	~ScopedWaitSite() { t_site = m_previous; }
	ScopedWaitSite(const ScopedWaitSite&)            = delete;
	ScopedWaitSite& operator=(const ScopedWaitSite&) = delete;

private:
	Site m_previous;
};

[[nodiscard]] inline Site CurrentSite() noexcept {
	return t_site;
}

// Waits, wall ns and full drains per site (one thread: the GPU thread's CpGaps state).
struct Ledger {
	std::array<uint64_t, SiteCount> calls {};
	std::array<uint64_t, SiteCount> ns {};
	std::array<uint64_t, SiteCount> full {};

	void Note(Site site, uint64_t wait_ns, bool full_drain) noexcept {
		const auto i = static_cast<size_t>(site) < SiteCount ? static_cast<size_t>(site)
		                                                     : static_cast<size_t>(Site::Other);
		calls[i]++;
		ns[i] += wait_ns;
		full[i] += full_drain ? 1u : 0u;
	}
	[[nodiscard]] uint64_t TotalCalls() const noexcept {
		uint64_t sum = 0;
		for (const auto c: calls) {
			sum += c;
		}
		return sum;
	}
	void Reset() noexcept { *this = Ledger(); }
};

// "GpuWaitSites <s>s: <site> <n>/f <ms>/f full <n>/f ..." sorted by time (largest first), rows with
// no wait omitted; "GpuWaitSites <s>s: none" when nothing waited. Returns the snprintf result of
// the last write (the line is truncated to `cap`).
inline int FormatLine(const Ledger& ledger, double seconds, double frames, char* out, size_t cap) noexcept {
	if (cap == 0) {
		return 0;
	}
	const double f = frames > 0.0 ? frames : 1.0;
	int          n = std::snprintf(out, cap, "GpuWaitSites %.0fs:", seconds);
	std::array<size_t, SiteCount> order {};
	size_t                        count = 0;
	for (size_t i = 0; i < SiteCount; i++) {
		if (ledger.calls[i] != 0) {
			order[count++] = i;
		}
	}
	// insertion sort by ns, descending (at most SiteCount rows)
	for (size_t i = 1; i < count; i++) {
		for (size_t j = i; j > 0 && ledger.ns[order[j]] > ledger.ns[order[j - 1]]; j--) {
			const auto t = order[j];
			order[j]     = order[j - 1];
			order[j - 1] = t;
		}
	}
	if (count == 0 && n >= 0 && static_cast<size_t>(n) < cap) {
		n += std::snprintf(out + n, cap - static_cast<size_t>(n), " none");
	}
	for (size_t k = 0; k < count && n >= 0 && static_cast<size_t>(n) < cap; k++) {
		const auto i = order[k];
		n += std::snprintf(out + n, cap - static_cast<size_t>(n), " %s %.2f/f %.3f ms/f full %.2f/f",
		                   SiteName(static_cast<Site>(i)), static_cast<double>(ledger.calls[i]) / f,
		                   static_cast<double>(ledger.ns[i]) * 1e-6 / f, static_cast<double>(ledger.full[i]) / f);
	}
	return n;
}

} // namespace Libs::Graphics::GpuWaitSites

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DRAWPREP_GPUWAITSITES_H_
