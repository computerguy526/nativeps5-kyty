#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_BDAFENCEEXACT_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_BDAFENCEEXACT_H_

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

// KYTY_BDA_FENCE_EXACT=0|1|verify|exit (live, default 0; nps5 ryrestart). A certified lazy fence
// settle (KYTY_BDA_FENCE=1, bdaFence.h F3) takes GPU ownership at record time (bdaLazySettle.h R1)
// of every 16 KiB cache page its fence ranges touch, and a pending backing publication (R2) over
// every 4 KiB page of them. Bytes of those pages outside the fence are then GPU-dirty until the
// settle finishes, although the certificate bounds the dispatch's stores to the fence ranges (the
// union of its store V#s' extents under the emitter's OOB rules). Rayman PPSA34056: shader code
// shares a cache page with the fence of a per-frame BDA program; every program preparation then
// hashes that code through the guest view (the clean backing read is refused), faults and waits
// for the dispatch (~1 CP read fault per frame, 6-10 ms each).
//
// 1: R1 takes only the fence bytes inside those pages and R2 publishes only the fence bytes (both
//    widened to whole dwords: the store log lands as dwords). The pages stay in the prediction, so
//    the finish's late-page rule (R5) and the F7 miss check are unchanged. The written set is the
//    one a writable binding with a proven write range records: bytes outside it keep their state
//    and read clean from the backing. Exact under the fence's own premise (the certificate).
// verify (2): 1, and when the settle finishes, the bytes of the taken pages outside the fence that
//    are neither CPU-dirty, GPU-dirty, pending a publication nor under a GPU-modified image are
//    compared between the cache buffer and the backing: a difference is a GPU store outside the
//    fence (counted, logged). exit (3): verify, stopping at the first difference.
//
// Header only, no project includes: tests/BdaFenceExactTests.cpp builds it alone.
namespace Libs::Graphics::BdaFenceExact {

enum class Mode : uint8_t { Off = 0, On = 1, Verify = 2, VerifyExit = 3 };

[[nodiscard]] inline Mode ParseMode(const char* value) noexcept {
	if (value == nullptr || value[0] == '\0') {
		return Mode::Off;
	}
	if (std::strcmp(value, "1") == 0 || std::strcmp(value, "on") == 0) {
		return Mode::On;
	}
	if (std::strcmp(value, "2") == 0 || std::strcmp(value, "verify") == 0) {
		return Mode::Verify;
	}
	if (std::strcmp(value, "3") == 0 || std::strcmp(value, "exit") == 0) {
		return Mode::VerifyExit;
	}
	return Mode::Off;
}

using Ranges = std::vector<std::pair<uint64_t, uint64_t>>; // [begin, end)

// The fence ranges sorted, widened outward to whole dwords and merged (overlapping or touching);
// empty ranges are dropped. A range whose dword widening would pass the address space end is
// clamped to it.
[[nodiscard]] inline Ranges Normalize(const Ranges& in) {
	Ranges out;
	out.reserve(in.size());
	for (const auto& [begin, end]: in) {
		if (end <= begin) {
			continue;
		}
		const uint64_t b = begin & ~uint64_t {3};
		const uint64_t e = end > UINT64_MAX - 3u ? UINT64_MAX : (end + 3u) & ~uint64_t {3};
		out.emplace_back(b, e);
	}
	std::sort(out.begin(), out.end());
	Ranges merged;
	merged.reserve(out.size());
	for (const auto& r: out) {
		if (!merged.empty() && r.first <= merged.back().second) {
			merged.back().second = std::max(merged.back().second, r.second);
		} else {
			merged.push_back(r);
		}
	}
	return merged;
}

// emit(b, e) for every non-empty part of [begin, end) inside `exact` (Normalize'd), in order.
template <typename Emit>
void ForEachInside(const Ranges& exact, uint64_t begin, uint64_t end, Emit&& emit) {
	if (end <= begin) {
		return;
	}
	auto it = std::upper_bound(exact.begin(), exact.end(), begin,
	                           [](uint64_t a, const std::pair<uint64_t, uint64_t>& r) { return a < r.first; });
	if (it != exact.begin()) {
		--it;
	}
	for (; it != exact.end() && it->first < end; ++it) {
		const uint64_t b = std::max(begin, it->first);
		const uint64_t e = std::min(end, it->second);
		if (b < e) {
			emit(b, e);
		}
	}
}

// emit(b, e) for every non-empty part of [begin, end) outside `exact` (Normalize'd), in order.
template <typename Emit>
void ForEachOutside(const Ranges& exact, uint64_t begin, uint64_t end, Emit&& emit) {
	uint64_t cursor = begin;
	ForEachInside(exact, begin, end, [&](uint64_t b, uint64_t e) {
		if (cursor < b) {
			emit(cursor, b);
		}
		cursor = e;
	});
	if (cursor < end) {
		emit(cursor, end);
	}
}

// Bytes of [begin, end) inside `exact`.
[[nodiscard]] inline uint64_t BytesInside(const Ranges& exact, uint64_t begin, uint64_t end) {
	uint64_t bytes = 0;
	ForEachInside(exact, begin, end, [&](uint64_t b, uint64_t e) { bytes += e - b; });
	return bytes;
}

} // namespace Libs::Graphics::BdaFenceExact

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_BDAFENCEEXACT_H_ */
