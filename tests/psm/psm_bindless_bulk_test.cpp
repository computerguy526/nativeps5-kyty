// psm_bindless_bulk: the clustered read plan for a bindless heap's T#s (NPS5_PSM_BINDLESS_BULK). Synthetic guest table.
#include "graphics/psm/psm_bindless_bulk.h"
#include "psm_test.h"

#include <cstring>
#include <random>

using namespace Libs::Graphics::Psm::BindlessBulk;

namespace {
// A "guest table": T# of key i = 8 dwords seeded by i, at i * stride.
std::vector<uint8_t> Table(uint32_t keys, uint32_t stride) {
	std::vector<uint8_t> t(uint64_t {keys} * stride + 64, 0xEE);
	for (uint32_t i = 0; i < keys; i++) {
		for (uint32_t b = 0; b < KeyBytes; b++) {
			t[uint64_t {i} * stride + b] = static_cast<uint8_t>(i * 7u + b);
		}
	}
	return t;
}
// What Update does with a plan: read the clusters, take each key's words from the scratch.
bool SameWords(const std::vector<uint32_t>& idx, uint32_t stride, uint32_t gap, uint64_t max, uint64_t* reads) {
	const auto table = Table(*std::max_element(idx.begin(), idx.end()) + 1u, stride);
	const auto plan  = Make(idx, stride, gap, max);
	std::vector<uint8_t> scratch(plan.total + 16);
	for (const auto& c: plan.clusters) {
		std::memcpy(scratch.data() + c.offset, table.data() + uint64_t {c.low_index} * stride, c.bytes);
		(*reads)++;
	}
	for (size_t p = 0; p < idx.size(); p++) {
		const uint8_t* got = plan.cluster_of[p] == NoCluster ? table.data() + uint64_t {idx[p]} * stride
		                                                     : scratch.data() + plan.offset_of[p];
		if (plan.cluster_of[p] == NoCluster) {
			(*reads)++;
		}
		if (std::memcmp(got, table.data() + uint64_t {idx[p]} * stride, KeyBytes) != 0) {
			return false;
		}
	}
	return true;
}
} // namespace

PSM_TEST(parse) {
	PSM_CHECK(!Enabled(nullptr));
	PSM_CHECK(!Enabled("0"));
	PSM_CHECK(Enabled("1"));
	PSM_CHECK(!Enabled("2"));
}

PSM_TEST(tiny) {
	PSM_CHECK(Make({}, 32, 1024, 1 << 20).clusters.empty());
	const auto one = Make({5}, 32, 1024, 1 << 20);
	PSM_CHECK(one.clusters.empty() && one.cluster_of[0] == NoCluster);
	PSM_CHECK(Make({1, 2}, 16, 1024, 1 << 20).clusters.empty()); // stride below a T#: no plan
}

PSM_TEST(neighbours_share_a_read) {
	// keys 10,11,12 contiguous at stride 32; key 400 alone; unsorted input.
	const auto plan = Make({400, 12, 10, 11}, 32, 256, 1 << 20);
	PSM_CHECK(plan.clusters.size() == 1);
	PSM_CHECK(plan.clusters[0].low_index == 10 && plan.clusters[0].high_index == 12 && plan.clusters[0].keys == 3);
	PSM_CHECK(plan.clusters[0].bytes == 2u * 32u + 32u);
	PSM_CHECK(plan.cluster_of[0] == NoCluster && plan.cluster_of[1] == 0 && plan.cluster_of[2] == 0 && plan.cluster_of[3] == 0);
	PSM_CHECK(plan.offset_of[2] == 0 && plan.offset_of[3] == 32 && plan.offset_of[1] == 64);
}

PSM_TEST(gap_and_size_limits) {
	// stride 64: T#s 32 bytes of gap apart.
	PSM_CHECK(Make({0, 1}, 64, 31, 1 << 20).clusters.empty());
	PSM_CHECK(Make({0, 1}, 64, 32, 1 << 20).clusters.size() == 1);
	// ten keys in a row, cap 3 keys' worth: clusters of at most (2*32+32) bytes.
	std::vector<uint32_t> idx;
	for (uint32_t i = 0; i < 10; i++) idx.push_back(i);
	const auto plan = Make(idx, 32, 256, 96);
	for (const auto& c: plan.clusters) PSM_CHECK(c.bytes <= 96 && c.keys >= 2);
	PSM_CHECK(plan.clusters.size() == 3); // 3 + 3 + 3, the tenth alone
	PSM_CHECK(plan.cluster_of[9] == NoCluster);
}

PSM_TEST(random_tables_read_the_same_words) {
	std::mt19937 rng(7);
	uint64_t     checks = 0, reads = 0, keys = 0;
	for (int round = 0; round < 300; round++) {
		const uint32_t stride = 32u * (1u + rng() % 4u);
		const uint32_t n      = 2u + rng() % 400u;
		std::vector<uint32_t> idx;
		uint32_t at = rng() % 8u;
		for (uint32_t i = 0; i < n; i++) {
			idx.push_back(at);
			at += 1u + (rng() % 5u == 0 ? rng() % 200u : rng() % 3u);
		}
		std::shuffle(idx.begin(), idx.end(), rng);
		PSM_CHECK(SameWords(idx, stride, 128u * (rng() % 8u), 4096u + 4096u * (rng() % 4u), &reads));
		keys += n;
		checks++;
	}
	PSM_CHECK(checks == 300);
	PSM_CHECK(reads < keys); // fewer guest reads than keys
	std::printf("psm_bindless_bulk: 300 tables, %llu keys, %llu reads\n", (unsigned long long)keys, (unsigned long long)reads);
}

PSM_TEST_MAIN()
