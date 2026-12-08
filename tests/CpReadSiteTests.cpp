// nps5 ryrestart: KYTY_CP_FAULT_WRITERS raw-read sites (graphics/host_gpu/watchRange.h,
// WatchRange::CpReadSiteScope): the default outside any scope, nested scopes and their restore
// order, the detail value, and per-thread isolation. Header only, no renderer.
#include "graphics/host_gpu/watchRange.h"

#include <cstdio>
#include <cstring>
#include <thread>

using namespace Libs::Graphics::WatchRange;

static int g_failures = 0;

static void Check(bool ok, const char* what) {
	if (!ok) {
		std::printf("FAIL: %s\n", what);
		g_failures++;
	}
}

static bool Is(const char* site, uint64_t detail) {
	return std::strcmp(CurrentCpReadSite(), site) == 0 && CurrentCpReadDetail() == detail;
}

int main() {
	Check(Is("-", 0), "default site '-' with detail 0");
	{
		const CpReadSiteScope outer("draw.index");
		Check(Is("draw.index", 0), "outer scope");
		{
			const CpReadSiteScope inner("srt.materialize", 0x1234u);
			Check(Is("srt.materialize", 0x1234u), "inner scope with detail");
			{
				const CpReadSiteScope innermost("buf.obtain");
				Check(Is("buf.obtain", 0), "innermost scope resets the detail");
			}
			Check(Is("srt.materialize", 0x1234u), "innermost restores the inner site and detail");
		}
		Check(Is("draw.index", 0), "inner restores the outer site");
		// Another thread starts at the default and does not see this thread's scope.
		bool other_default = false, other_scoped = false;
		std::thread worker([&] {
			other_default = Is("-", 0);
			const CpReadSiteScope scope("dispatch", 7u);
			other_scoped = Is("dispatch", 7u);
		});
		worker.join();
		Check(other_default, "a new thread starts at the default");
		Check(other_scoped, "a scope on another thread");
		Check(Is("draw.index", 0), "another thread's scope leaves this thread's site");
	}
	Check(Is("-", 0), "every scope restored at the end");
	std::printf("cp_read_site_tests: %d failures\n", g_failures);
	return g_failures == 0 ? 0 : 1;
}
