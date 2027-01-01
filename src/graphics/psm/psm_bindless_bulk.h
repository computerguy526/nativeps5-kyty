// psm: reading the T#s of a bindless heap's keys in a few clustered guest reads (NPS5_PSM_BINDLESS_BULK, default 0).
// Pure: tests/psm/psm_bindless_bulk_test.cpp.
//
// BindlessTable::Update reads the T# (32 bytes) of every key of a heap again in every tick that uses the heap
// (wolvperf22: ~1,700 keys, ~50 ticks a frame in the Wolverine jungle; Memory::Read -> GuestReadCopyNoFault was ~70 % of
// Update's CP samples, Update ~30 % of the CP thread's draw time). The old bulk read only covers a heap whose keys lie
// within 256 bytes a key of each other; the other heaps read key by key. A plan splits the keys, sorted by index, into
// clusters: neighbours at most `max_gap` bytes apart share one read of at most `max_bytes`; a key alone is one read as
// before. The plan depends only on the key indices, so a heap keeps it until a key is added or forgotten.
#ifndef KYTY_GRAPHICS_PSM_PSM_BINDLESS_BULK_H_
#define KYTY_GRAPHICS_PSM_PSM_BINDLESS_BULK_H_

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace Libs::Graphics::Psm::BindlessBulk {

inline constexpr uint32_t KeyBytes = 32; // a T#
inline constexpr uint32_t NoCluster = UINT32_MAX;

struct Cluster {
	uint32_t low_index = 0;  // key index of the first T#
	uint32_t high_index = 0; // key index of the last T#
	uint64_t offset = 0;     // in the scratch buffer
	uint64_t bytes  = 0;
	uint32_t keys   = 0;
};

struct Plan {
	std::vector<Cluster>  clusters;
	std::vector<uint32_t> cluster_of; // per key position (as given): its cluster, NoCluster for a key read alone
	std::vector<uint64_t> offset_of;  // per key position: where its T# is in the scratch buffer
	uint64_t              total = 0;  // scratch bytes
};

[[nodiscard]] inline bool Enabled(const char* text) {
	return text != nullptr && std::strtol(text, nullptr, 10) == 1;
}

// `indices`: the key indices in any order (all distinct). Clusters of one key are not made: such a key stays at
// NoCluster and is read alone.
[[nodiscard]] inline Plan Make(const std::vector<uint32_t>& indices, uint32_t stride, uint32_t max_gap, uint64_t max_bytes) {
	Plan plan;
	plan.cluster_of.assign(indices.size(), NoCluster);
	plan.offset_of.assign(indices.size(), 0);
	if (indices.size() < 2 || stride < KeyBytes) {
		return plan;
	}
	std::vector<uint32_t> order(indices.size());
	for (uint32_t i = 0; i < order.size(); i++) {
		order[i] = i;
	}
	std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return indices[a] < indices[b]; });
	size_t at = 0;
	while (at < order.size()) {
		size_t end = at + 1;
		while (end < order.size()) {
			const uint64_t gap  = uint64_t {indices[order[end]] - indices[order[end - 1]]} * stride - KeyBytes; // bytes between T#s
			const uint64_t span = uint64_t {indices[order[end]] - indices[order[at]]} * stride + KeyBytes;
			if (gap > max_gap || span > max_bytes) {
				break;
			}
			end++;
		}
		if (end - at >= 2) {
			Cluster c;
			c.low_index  = indices[order[at]];
			c.high_index = indices[order[end - 1]];
			c.bytes      = uint64_t {c.high_index - c.low_index} * stride + KeyBytes;
			c.offset     = plan.total;
			c.keys       = static_cast<uint32_t>(end - at);
			plan.total += (c.bytes + 15u) & ~uint64_t {15};
			const auto id = static_cast<uint32_t>(plan.clusters.size());
			for (size_t i = at; i < end; i++) {
				plan.cluster_of[order[i]] = id;
				plan.offset_of[order[i]]  = c.offset + uint64_t {indices[order[i]] - c.low_index} * stride;
			}
			plan.clusters.push_back(c);
		}
		at = end;
	}
	return plan;
}

} // namespace Libs::Graphics::Psm::BindlessBulk

#endif // KYTY_GRAPHICS_PSM_PSM_BINDLESS_BULK_H_
