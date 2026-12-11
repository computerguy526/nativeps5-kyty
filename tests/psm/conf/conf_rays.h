// psmetal conformance: a hand-made ray hierarchy (box nodes of 128 bytes, one child each) and a kernel that walks it.
#pragma once
#include "conf/conf_case.h"

#include <limits>

namespace Conf {

constexpr uint32_t RayThreads = 4096;

// The pointer to box node k.
inline uint32_t BoxNode(uint32_t k) { return (k * 2u) << 3u | 5u; }

// Box node k with one child, which every ray of cs_rays meets. 0xffffffff: none.
inline void SetBox(uint64_t hierarchy, uint32_t k, uint32_t child) {
	auto* node = HostAs<uint32_t>(hierarchy + k * 128u);
	for (uint32_t c = 0; c < 4; c++) {
		node[c] = c == 0 ? child : 0xffffffffu;
		for (uint32_t i = 0; i < 6; i++) {
			const float bound = c != 0 ? std::numeric_limits<float>::quiet_NaN() : (i < 3 ? -1.0f : 1.0f);
			std::memcpy(&node[4 + c * 6 + i], &bound, 4);
		}
	}
	CpuWrote(hierarchy + k * 128u, 128);
}

// A hierarchy's memory, of 64 KiB, zero. A kernel has read it: it is in the page table that rays read through.
inline uint64_t NewHierarchy() {
	const uint64_t at = Alloc(65536, 65536), out = Alloc(65536, 65536);
	std::memset(Host(at), 0, 65536);
	CpuWrote(at, 65536);
	Cmd c;
	c.Cs(CONF_CS(cs_copy), Words({W(BufferSharp(at, 4, 16384, F32_UINT)), W(BufferSharp(out, 4, 16384, F32_UINT)), {0u}}), 64, 1, 1, 1);
	c.Dispatch(256, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	return at;
}

// The rays; the fewest and the most nodes one tested (7, 7: the kernel did not run).
struct Walked {
	uint32_t least = UINT32_MAX, most = 0;
};
inline Walked Trace(uint64_t hierarchy, uint32_t root) {
	const uint64_t out = Alloc(RayThreads * 4, 256);
	for (uint32_t i = 0; i < RayThreads; i++) HostAs<uint32_t>(out)[i] = 7;
	CpuWrote(out, RayThreads * 4);
	const std::vector<uint32_t> sharp {static_cast<uint32_t>(hierarchy >> 8u), static_cast<uint32_t>(hierarchy >> 40u), 65536 / 64 - 1, 8u << 28u};
	Cmd c;
	c.Cs(CONF_CS(cs_rays), Words({sharp, W(BufferSharp(out, 4, RayThreads, F32_UINT)), {root}}), 64, 1, 1, 1);
	c.Dispatch(RayThreads / 64, 1, 1);
	PSM_CHECK(SubmitAndWait(c.w));
	CpuReads(out, RayThreads * 4);
	Walked w;
	for (uint32_t i = 0; i < RayThreads; i++) {
		w.least = std::min(w.least, HostAs<uint32_t>(out)[i]);
		w.most  = std::max(w.most, HostAs<uint32_t>(out)[i]);
	}
	return w;
}

} // namespace Conf
