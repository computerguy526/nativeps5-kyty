// KYTY_RT_HW prewarm plan: unit tests of the pure model (renderer/rtPrewarmPlan.h). Standalone:
//   clang++ -std=c++20 -O2 -Isrc tests/RtPrewarmPlanTests.cpp -o /tmp/rt_prewarm_plan_tests && /tmp/rt_prewarm_plan_tests
// CMake target: rt_prewarm_plan_tests. SYNTHETIC addresses and switches only.
#include "graphics/host_gpu/renderer/rtPrewarmPlan.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace RtPrewarm = Libs::Graphics::RtPrewarm;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                   \
	do {                                                                                           \
		g_checks++;                                                                                \
		if (!(c)) {                                                                                \
			g_failed++;                                                                            \
			std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                              \
		}                                                                                          \
	} while (0)

// Compile-time checks: the plan is usable in constant expressions.
static_assert(RtPrewarm::Wanted(true, true, nullptr));
static_assert(RtPrewarm::MetaCopyChunk(0x1000, 0x2000, 16) == 16);
static_assert(RtPrewarm::ChunksReached(0x10000, 0x20000) == RtPrewarm::NativeChunks);
static_assert(RtPrewarm::FirstFailure(nullptr, nullptr) == nullptr && RtPrewarm::Adopt(true, true));

int main() {
	// The switch: only where NativeRayTracing would be enabled; KYTY_RT_HW_PREWARM=0 turns it off,
	// any other value (or none) keeps it on.
	{
		CHECK(RtPrewarm::Wanted(true, true, nullptr));
		CHECK(RtPrewarm::Wanted(true, true, "1"));
		CHECK(RtPrewarm::Wanted(true, true, ""));
		CHECK(RtPrewarm::Wanted(true, true, "01"));
		CHECK(!RtPrewarm::Wanted(true, true, "0"));
		// A device without ray queries (M1/M2, KK_RAYTRACING=0) or KYTY_RT_HW off: other titles and
		// those Macs build nothing new.
		CHECK(!RtPrewarm::Wanted(false, true, nullptr));
		CHECK(!RtPrewarm::Wanted(true, false, nullptr));
		CHECK(!RtPrewarm::Wanted(false, false, "1"));
	}
	// vk_meta's chunk rule: the lowest set bit of src | dst | size, at most 16.
	{
		CHECK(RtPrewarm::MetaCopyChunk(0x100, 0x100, 64) == 16);
		CHECK(RtPrewarm::MetaCopyChunk(0x100, 0x108, 8) == 8);
		CHECK(RtPrewarm::MetaCopyChunk(0x100, 0x104, 4) == 4);
		CHECK(RtPrewarm::MetaCopyChunk(0x100, 0x100, 12) == 4);
		CHECK(RtPrewarm::MetaCopyChunk(0x102, 0x100, 16) == 2);
		CHECK(RtPrewarm::MetaCopyChunk(0x101, 0x100, 16) == 1);
		CHECK(RtPrewarm::MetaCopyChunk(0, 0, 0) == 16);
		CHECK(RtPrewarm::MetaCopyChunk(0x10000, 0x20000, 0x40000) == 16);
	}
	// The prewarm's updates fit the target, are dword multiples at dword offsets (UpdateBuffer's
	// rule) and do not overlap.
	{
		uint32_t end = 0;
		for (const auto& u: RtPrewarm::Updates()) {
			CHECK(u.size != 0 && u.size <= 65536);
			CHECK((u.size & 3u) == 0 && (u.offset & 3u) == 0);
			CHECK(u.offset >= end);
			end = u.offset + u.size;
			CHECK(end <= RtPrewarm::TargetBytes);
		}
	}
	// They reach every chunk size NativeRayTracing's updates can reach, wherever the target and the
	// driver's upload memory are (both at least 16-byte aligned).
	{
		for (uint64_t base: {0x10ull, 0x40ull, 0x100ull, 0x1000ull, 0x10000ull, 0x7fff0ull}) {
			for (uint64_t src: {0x10ull, 0x100ull, 0x4000ull}) {
				CHECK(RtPrewarm::ChunksReached(base, src) == RtPrewarm::NativeChunks);
			}
		}
	}
	// NativeChunks is complete: every dword offset and dword multiple size (UpdateBuffer, up to
	// 64 KiB) with 16-byte aligned upload memory picks one of the prewarmed chunk sizes.
	{
		uint32_t seen = 0;
		bool     only = true;
		for (uint64_t offset = 0; offset < 256; offset += 4) {
			for (uint64_t size = 4; size <= 65536; size += (size < 256 ? 4 : 1020)) {
				const auto chunk = RtPrewarm::MetaCopyChunk(0x4000, 0x100000 + offset, size);
				seen |= chunk;
				only = only && (chunk & RtPrewarm::NativeChunks) == chunk;
			}
		}
		CHECK(only);
		CHECK(seen == RtPrewarm::NativeChunks);
	}
	// The top-level build has exactly one instance (a count of 0 skips KosmicKrisp's conversion
	// kernel, the pipeline it has to build).
	{
		CHECK(RtPrewarm::TlasInstances == 1);
	}
	// Best effort: the stdout line names the first failure (the walk pipelines before the driver
	// helpers), "ok" when both parts are done.
	{
		const char* walk    = "create native ray tracing pipeline";
		const char* helpers = "create TLAS";
		CHECK(RtPrewarm::FirstFailure(nullptr, nullptr) == nullptr);
		CHECK(RtPrewarm::FirstFailure(walk, nullptr) == walk);
		CHECK(RtPrewarm::FirstFailure(nullptr, helpers) == helpers);
		CHECK(RtPrewarm::FirstFailure(walk, helpers) == walk);
		CHECK(std::strcmp(RtPrewarm::Status(nullptr), "ok") == 0);
		CHECK(std::strcmp(RtPrewarm::Status(helpers), "FAILED at ") == 0);
	}
	// NativeRayTracing adopts only a complete set made on its own device; anything else (a failed
	// prewarm, a device made again) and it builds its own at the first ray tracing work.
	{
		CHECK(RtPrewarm::Adopt(true, true));
		CHECK(!RtPrewarm::Adopt(false, true));
		CHECK(!RtPrewarm::Adopt(true, false));
		CHECK(!RtPrewarm::Adopt(false, false));
	}

	std::printf("rt_prewarm_plan_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
