// 16 GB Mac rule of the self memory limit (hybrid/compressedCount.h): synthetic numbers, no GPU.
#include "hybrid/compressedCount.h"

#include <cstdint>
#include <cstdio>

namespace {

using namespace Hybrid;

constexpr uint64_t MiB = 1024ull * 1024;
constexpr uint64_t GiB = 1024 * MiB;

int g_failures = 0;

void Expect(bool condition, const char* what) {
	if (!condition) {
		std::printf("CompressedCountTests: failed: %s\n", what);
		g_failures++;
	}
}

void Gate() {
	Expect(CompressedCountEnabled(nullptr, 16 * GiB), "16 GiB Mac: on");
	Expect(CompressedCountEnabled(nullptr, 8 * GiB), "8 GiB Mac: on");
	Expect(!CompressedCountEnabled(nullptr, 24 * GiB), "24 GiB Mac: old rule");
	Expect(!CompressedCountEnabled(nullptr, 16 * GiB + 1), "just over 16 GiB: old rule");
	Expect(!CompressedCountEnabled(nullptr, 0), "unknown RAM: old rule");
	Expect(CompressedCountEnabled("1", 24 * GiB), "env 1 forces on (tests on a big Mac)");
	Expect(!CompressedCountEnabled("0", 16 * GiB), "env 0 forces off");
	Expect(CompressedCountEnabled("", 16 * GiB), "empty env: automatic");
	Expect(!CompressedCountEnabled("yes", 24 * GiB), "other text: automatic (big Mac stays old)");
	Expect(CompressedCountEnabled("10", 16 * GiB), "other text: automatic (16 GiB on)");
}

void Counting() {
	// off: the footprint in full, whatever the ratio
	Expect(CountedFootprintBytes(14 * GiB, 8 * GiB, 1000, 500, false) == 14 * GiB, "off counts in full");
	// the USER's 16-min play: 14 GiB footprint, 8 GiB compressed at 0.5 -> 10 GiB
	Expect(CountedFootprintBytes(14 * GiB, 8 * GiB, 1000, 500, true) == 10 * GiB, "ratio 0.5");
	// nothing compressed: unchanged
	Expect(CountedFootprintBytes(9 * GiB, 0, 1000, 500, true) == 9 * GiB, "nothing compressed");
	// no usable ratio: in full (stored 0; occupied >= stored)
	Expect(CountedFootprintBytes(12 * GiB, 4 * GiB, 0, 0, true) == 12 * GiB, "stored 0");
	Expect(CountedFootprintBytes(12 * GiB, 4 * GiB, 1000, 1000, true) == 12 * GiB, "ratio 1");
	Expect(CountedFootprintBytes(12 * GiB, 4 * GiB, 1000, 2000, true) == 12 * GiB, "ratio > 1 never adds");
	// compressed above the footprint (racy samples): clamped, never below 0, never above footprint
	const uint64_t c = CountedFootprintBytes(4 * GiB, 6 * GiB, 1000, 250, true);
	Expect(c == 1 * GiB, "compressed clamped to the footprint");
	// never above the footprint, never below the uncompressed part
	for (uint64_t occ = 1; occ < 4000; occ += 37) {
		const uint64_t v = CountedFootprintBytes(13 * GiB, 5 * GiB, 4000, occ, true);
		Expect(v <= 13 * GiB && v >= 8 * GiB, "bounds");
	}
	// monotonic in the ratio
	uint64_t prev = 0;
	for (uint64_t occ = 0; occ < 1000; occ += 10) {
		const uint64_t v = CountedFootprintBytes(13 * GiB, 5 * GiB, 1000, occ, true);
		Expect(v >= prev, "monotonic in occupied pages");
		prev = v;
	}
	// exactness with a remainder (real-sized numbers: 5,082 MiB compressed, 365,000 stored, 203,000 occupied)
	const uint64_t comp = 5082 * MiB, st = 365000, oc = 203000;
	const uint64_t got  = CountedFootprintBytes(9769 * MiB, comp, st, oc, true);
	const uint64_t want = 9769 * MiB - comp + static_cast<uint64_t>((static_cast<unsigned __int128>(comp) * oc) / st);
	Expect(got == want, "exact with remainder");
	// no overflow at synthetic extremes
	const uint64_t big = CountedFootprintBytes(UINT64_MAX, UINT64_MAX / 2, UINT32_MAX, UINT32_MAX - 1, true);
	Expect(big <= UINT64_MAX && big > UINT64_MAX / 2, "no overflow");
	// a guard decision: 12,629 MiB limit (16 GiB x 37/48)
	const uint64_t limit = 12629 * MiB;
	Expect(CountedFootprintBytes(15247 * MiB, 7900 * MiB, 1850, 1000, false) > limit, "old rule: the 15.2 GB peak trips");
	Expect(CountedFootprintBytes(15247 * MiB, 7900 * MiB, 1850, 1000, true) < limit, "16 GB rule: the same peak (ratio 1.85:1) stays");
	Expect(CountedFootprintBytes(15247 * MiB, 1000 * MiB, 1850, 1000, true) > limit, "16 GB rule still fires on real growth");
}

} // namespace

int main() {
	Gate();
	Counting();
	if (g_failures != 0) {
		std::printf("CompressedCountTests: %d failure(s)\n", g_failures);
		return 1;
	}
	std::printf("CompressedCountTests: all passed\n");
	return 0;
}
