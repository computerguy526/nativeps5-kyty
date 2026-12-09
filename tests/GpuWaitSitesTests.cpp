// nps5 lazyset P0: GPU wait naming (renderer/drawPrep/gpuWaitSites.h + the category / Limiter bucket
// mapping in drawPrep/cpGaps.h), synthetic, no GPU. Standalone:
//   clang++ -std=c++20 -O2 -Isrc tests/GpuWaitSitesTests.cpp -o /tmp/gpu_wait_sites_tests && /tmp/gpu_wait_sites_tests
// CMake target: gpu_wait_sites_tests.
#include "graphics/host_gpu/renderer/drawPrep/cpGaps.h"
#include "graphics/host_gpu/renderer/drawPrep/gpuWaitSites.h"

#include <cstdio>
#include <cstring>
#include <string>

using namespace Libs::Graphics;
using GpuWaitSites::Site;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                   \
	do {                                                                                           \
		g_checks++;                                                                                \
		if (!(c)) {                                                                                \
			g_failed++;                                                                            \
			std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                              \
		}                                                                                          \
	} while (0)

// Stand-in for Profiler::FrameWait (common/profiler.h is not standalone): same enumerator names,
// a different order, so a mapping that relied on the numeric value would fail here.
enum class FakeWait : uint32_t {
	ReadMemory,
	GpuWaitOther,
	GpuWaitBda,
	GpuWaitGds,
	GpuWaitPredication,
	GpuWaitUnmap,
	GpuWaitLodStats,
	GpuWaitStreamWrap,
	GpuWaitOcclusion,
	GpuWaitDrain,
	GpuWaitSideCopy,
	BdaSettle,
	Count
};

// What MasterSemaphore::Wait does per blocking wait: one booking under SiteOf(current site, reason).
static void Wait(GpuWaitSites::Ledger& ledger, FakeWait reason, uint64_t ns, bool full) {
	ledger.Note(GpuWaitSites::SiteOf(GpuWaitSites::CurrentSite(), reason), ns, full);
}

int main() {
	// category mapping: every tagged reason to its own category, the rest to gpuwait.other
	{
		CHECK(CpGaps::GapCatOf(FakeWait::GpuWaitBda) == CpGaps::Cat::GpuWaitBda);
		CHECK(CpGaps::GapCatOf(FakeWait::GpuWaitDrain) == CpGaps::Cat::GpuWaitDrain);
		CHECK(CpGaps::GapCatOf(FakeWait::GpuWaitOcclusion) == CpGaps::Cat::GpuWaitOcclusion);
		CHECK(CpGaps::GapCatOf(FakeWait::GpuWaitUnmap) == CpGaps::Cat::GpuWaitUnmap);
		CHECK(CpGaps::GapCatOf(FakeWait::GpuWaitPredication) == CpGaps::Cat::GpuWaitPredication);
		CHECK(CpGaps::GapCatOf(FakeWait::GpuWaitGds) == CpGaps::Cat::GpuWaitGds);
		CHECK(CpGaps::GapCatOf(FakeWait::GpuWaitOther) == CpGaps::Cat::GpuWaitOther);
		CHECK(CpGaps::GapCatOf(FakeWait::GpuWaitStreamWrap) == CpGaps::Cat::GpuWaitOther);
		CHECK(CpGaps::GapCatOf(FakeWait::GpuWaitSideCopy) == CpGaps::Cat::GpuWaitOther);
		CHECK(CpGaps::GapCatOf(FakeWait::BdaSettle) == CpGaps::Cat::GpuWaitOther);
	}
	// Limiter bucket of the new category: a SYNC reason of its own, not "other"
	{
		Common::Limiter::Bucket b {};
		CHECK(CpGaps::LimiterBucketOf(CpGaps::Cat::GpuWaitBda, b) && b == Common::Limiter::Bucket::WaitBda);
		CHECK(CpGaps::LimiterBucketOf(CpGaps::Cat::GpuWaitOther, b) && b == Common::Limiter::Bucket::WaitOther);
		CHECK(CpGaps::LimiterBucketOf(CpGaps::Cat::GpuWaitUnmap, b) && b == Common::Limiter::Bucket::WaitUnmap);
		CHECK(!CpGaps::LimiterBucketOf(CpGaps::Cat::DispatchBda, b));
		CHECK(LimiterLogic::IsGpuWait(Common::Limiter::Bucket::WaitBda));
	}
	// site naming: explicit site first, else the reason, else "other"
	{
		CHECK(GpuWaitSites::SiteOf(Site::None, FakeWait::GpuWaitBda) == Site::ReasonBda);
		CHECK(GpuWaitSites::SiteOf(Site::None, FakeWait::GpuWaitStreamWrap) == Site::ReasonStreamWrap);
		CHECK(GpuWaitSites::SiteOf(Site::None, FakeWait::GpuWaitLodStats) == Site::ReasonLodStats);
		CHECK(GpuWaitSites::SiteOf(Site::None, FakeWait::GpuWaitSideCopy) == Site::ReasonSideCopy);
		CHECK(GpuWaitSites::SiteOf(Site::None, FakeWait::GpuWaitUnmap) == Site::ReasonUnmap);
		CHECK(GpuWaitSites::SiteOf(Site::None, FakeWait::GpuWaitOther) == Site::Other);
		CHECK(GpuWaitSites::SiteOf(Site::None, FakeWait::ReadMemory) == Site::Other);
		CHECK(GpuWaitSites::SiteOf(Site::BdaSettle, FakeWait::GpuWaitBda) == Site::BdaSettle);
		CHECK(GpuWaitSites::SiteOf(Site::FlushAndWait, FakeWait::GpuWaitOcclusion) == Site::FlushAndWait);
		CHECK(std::strcmp(GpuWaitSites::SiteName(Site::BdaSettle), "bda.settle") == 0);
		CHECK(std::strcmp(GpuWaitSites::SiteName(Site::Other), "other") == 0);
		CHECK(std::strcmp(GpuWaitSites::SiteName(Site::Lead), "lead") == 0);
		CHECK(std::strcmp(GpuWaitSites::SiteName(Site::Count), "?") == 0);
	}
	// scopes: innermost wins, restored on exit (also after nesting), a wait inside is booked once
	{
		GpuWaitSites::Ledger ledger;
		CHECK(GpuWaitSites::CurrentSite() == Site::None);
		{
			const GpuWaitSites::ScopedWaitSite outer(Site::FlushAndWait);
			CHECK(GpuWaitSites::CurrentSite() == Site::FlushAndWait);
			{
				const GpuWaitSites::ScopedWaitSite inner(Site::BdaSettle);
				Wait(ledger, FakeWait::GpuWaitBda, 4'900'000, true);
				CHECK(GpuWaitSites::CurrentSite() == Site::BdaSettle);
			}
			CHECK(GpuWaitSites::CurrentSite() == Site::FlushAndWait);
			Wait(ledger, FakeWait::GpuWaitOther, 1'000'000, false);
		}
		CHECK(GpuWaitSites::CurrentSite() == Site::None);
		Wait(ledger, FakeWait::GpuWaitOther, 500'000, false);
		Wait(ledger, FakeWait::GpuWaitBda, 300'000, false); // a tagged wait outside any site
		const auto at = [&](Site s) { return static_cast<size_t>(s); };
		CHECK(ledger.calls[at(Site::BdaSettle)] == 1 && ledger.ns[at(Site::BdaSettle)] == 4'900'000 &&
		      ledger.full[at(Site::BdaSettle)] == 1);
		CHECK(ledger.calls[at(Site::FlushAndWait)] == 1 && ledger.full[at(Site::FlushAndWait)] == 0);
		CHECK(ledger.calls[at(Site::Other)] == 1 && ledger.ns[at(Site::Other)] == 500'000);
		CHECK(ledger.calls[at(Site::ReasonBda)] == 1);
		CHECK(ledger.TotalCalls() == 4);
		ledger.Note(Site::Count, 7, false); // out of range books as "other", never past the arrays
		CHECK(ledger.calls[at(Site::Other)] == 2);
		ledger.Reset();
		CHECK(ledger.TotalCalls() == 0);
	}
	// line format: sorted by time, zero rows omitted, per frame
	{
		GpuWaitSites::Ledger ledger;
		char                 line[1024];
		GpuWaitSites::FormatLine(ledger, 10.0, 300, line, sizeof(line));
		CHECK(std::strcmp(line, "GpuWaitSites 10s: none") == 0);
		for (int i = 0; i < 690; i++) {
			ledger.Note(Site::BdaSettle, 4'900'000, true); // 2.3 per frame over 300 frames
		}
		for (int i = 0; i < 30; i++) {
			ledger.Note(Site::ReasonUnmap, 1'000'000, false);
		}
		GpuWaitSites::FormatLine(ledger, 10.0, 300, line, sizeof(line));
		const std::string s = line;
		CHECK(s.rfind("GpuWaitSites 10s: bda.settle 2.30/f 11.270 ms/f full 2.30/f unmap 0.10/f 0.100 ms/f full 0.00/f", 0) == 0);
		CHECK(s.find("other") == std::string::npos && s.find("lead") == std::string::npos);
		char tiny[24];
		GpuWaitSites::FormatLine(ledger, 10.0, 300, tiny, sizeof(tiny)); // truncates, never overruns
		CHECK(std::strlen(tiny) == sizeof(tiny) - 1);
	}
	std::printf("gpu_wait_sites_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
