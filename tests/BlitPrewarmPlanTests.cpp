// KYTY_HELPER_PREWARM blit helper plan: unit tests of the pure model (renderer/image/blitPrewarmPlan.h). Standalone:
//   clang++ -std=c++20 -O2 -Isrc tests/BlitPrewarmPlanTests.cpp -o /tmp/blit_prewarm_plan_tests && /tmp/blit_prewarm_plan_tests
// CMake target: blit_prewarm_plan_tests. SYNTHETIC device capabilities only.
#include "graphics/host_gpu/renderer/image/blitPrewarmPlan.h"

#include <cstdio>

using Libs::Graphics::BlitPrewarm::PlanFor;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                   \
	do {                                                                                           \
		g_checks++;                                                                                \
		if (!(c)) {                                                                                \
			g_failed++;                                                                            \
			std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                              \
		}                                                                                          \
	} while (0)

int main() {
	// A device that can render to both depth formats and built the reinterpretation objects:
	// both colour32 -> depth pipelines are prewarmed (the live compile seen in play = this one).
	{
		const auto p = PlanFor(true, true, true);
		CHECK(p.d32);
		CHECK(p.d32_s8);
		CHECK(p.Count() == 2);
	}
	// No reinterpretation support (no push descriptors / R32_UINT storage): the helper never
	// serves the copy, nothing to prewarm whatever the depth formats can do.
	{
		const auto p = PlanFor(false, true, true);
		CHECK(!p.d32 && !p.d32_s8);
		CHECK(p.Count() == 0);
	}
	// A depth format the device cannot render to is skipped, the other one stays.
	{
		const auto p = PlanFor(true, true, false);
		CHECK(p.d32 && !p.d32_s8);
		CHECK(p.Count() == 1);
		const auto q = PlanFor(true, false, true);
		CHECK(!q.d32 && q.d32_s8);
		CHECK(q.Count() == 1);
	}
	// Neither format renderable.
	CHECK(PlanFor(true, false, false).Count() == 0);
	// constexpr: usable in static_assert (no runtime state).
	static_assert(PlanFor(true, true, true).Count() == 2);
	static_assert(PlanFor(false, true, true).Count() == 0);
	std::printf("blit_prewarm_plan_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
