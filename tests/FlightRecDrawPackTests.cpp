// KYTY_FLIGHTREC EvDraw a2 packing (renderer/flightRecDrawPack.h, pure). Standalone:
//   clang++ -std=c++20 -O2 -Isrc tests/FlightRecDrawPackTests.cpp -o /tmp/frdp && /tmp/frdp
// CMake target: flightrec_draw_pack_tests. SYNTHETIC values only.
#include "graphics/host_gpu/renderer/flightRecDrawPack.h"

#include <cstdio>

using namespace Libs::Graphics::FlightRecDraw;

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
	// the fields readers took before the count are unchanged (decode.py: a2 >> 32, bit 31, a2 & 0xff)
	const uint64_t a = PackA2(1234, true, 3072, 2);
	CHECK((a >> 32) == 1234 && ((a >> 31) & 1) == 1 && (a & 0xff) == 2 && A2Count(a) == 3072);
	const uint64_t b = PackA2(7, false, 0, 1);
	CHECK(b == ((7ull << 32) | 1) && A2Count(b) == 0); // count 0 = the word of the old format
	// saturation: never spills into the keyed bit or the index
	const uint64_t c = PackA2(5, false, 0xffffffffull, 2);
	CHECK(A2Count(c) == kCountMax && ((c >> 31) & 1) == 0 && (c >> 32) == 5 && (c & 0xff) == 2);
	CHECK(A2Count(PackA2(0, false, kCountMax, 0)) == kCountMax && A2Count(PackA2(0, false, kCountMax - 1, 0)) == kCountMax - 1);
	// stages above 8 bits do not leak into the count
	CHECK(A2Count(PackA2(0, false, 9, 0x1ff)) == 9 && (PackA2(0, false, 9, 0x1ff) & 0xff) == 0xff);
	static_assert(PackA2(1, true, 1, 1) == ((1ull << 32) | (1ull << 31) | (1ull << 8) | 1));
	std::printf("FlightRecDrawPackTests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
