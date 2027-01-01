// psm_bdascan: the wide scan of the BDA fault bitmap (NPS5_PSM_BDA_SCAN_WIDE) reports the same words in the same
// order as the word-by-word scan. Synthetic bitmaps.
#include "graphics/psm/psm_bdascan.h"
#include "psm_test.h"

#include <map>
#include <random>
#include <vector>

using namespace Libs::Graphics::Psm::BdaScan;

namespace {
std::vector<uint64_t> Scan(bool wide, const std::vector<uint32_t>& words, uint64_t first, uint64_t last) {
	std::vector<uint64_t> found;
	EachSetWord(wide, words.data(), first, last, [&](uint64_t w) { found.push_back(w); });
	return found;
}
} // namespace

PSM_TEST(parse) {
	PSM_CHECK(!ParseWide(nullptr));
	PSM_CHECK(!ParseWide(""));
	PSM_CHECK(!ParseWide("0"));
	PSM_CHECK(!ParseWide("2"));
	PSM_CHECK(ParseWide("1"));
}

PSM_TEST(empty_and_single) {
	std::vector<uint32_t> words(64, 0);
	PSM_CHECK(Scan(true, words, 0, 63).empty());
	PSM_CHECK(Scan(true, words, 5, 4).empty()); // first > last: nothing
	words[0] = 1;
	words[63] = 0x80000000u;
	words[17] = 4;
	PSM_CHECK((Scan(true, words, 0, 63) == std::vector<uint64_t> {0, 17, 63}));
	PSM_CHECK((Scan(true, words, 1, 62) == std::vector<uint64_t> {17}));
	PSM_CHECK((Scan(true, words, 17, 17) == std::vector<uint64_t> {17}));
	PSM_CHECK((Scan(true, words, 63, 63) == std::vector<uint64_t> {63}));
}

PSM_TEST(edges_of_blocks) {
	// Every single set word, every [first, last] around it: unaligned heads, whole blocks and tails.
	for (uint64_t set = 0; set < 40; set++) {
		std::vector<uint32_t> words(40, 0);
		words[set] = 0x10u;
		for (uint64_t first = 0; first < 40; first++) {
			for (uint64_t last = first; last < 40; last++) {
				PSM_CHECK(Scan(true, words, first, last) == Scan(false, words, first, last));
			}
		}
	}
}

PSM_TEST(random_bitmaps) {
	std::mt19937_64 rng(14);
	uint64_t        compared = 0;
	for (int round = 0; round < 2000; round++) {
		const size_t          n = 1 + rng() % 300;
		std::vector<uint32_t> words(n, 0);
		const int             density = static_cast<int>(rng() % 4); // none, sparse, some, dense
		for (auto& w: words) {
			const uint64_t r = rng() % 100;
			if ((density == 1 && r < 2) || (density == 2 && r < 20) || (density == 3 && r < 80)) {
				w = static_cast<uint32_t>(rng()) | 1u;
			}
		}
		const uint64_t a = rng() % n, b = rng() % n;
		const uint64_t first = std::min(a, b), last = std::max(a, b);
		PSM_CHECK(Scan(true, words, first, last) == Scan(false, words, first, last));
		compared++;
	}
	PSM_CHECK(compared == 2000);
}

PSM_TEST(unaligned_base) {
	// A bitmap that does not start on an 8-byte boundary (the loads are memcpy).
	std::vector<uint32_t> storage(101, 0);
	const uint32_t*       words = storage.data() + 1;
	storage[1 + 9]              = 3;
	storage[1 + 99]             = 3;
	std::vector<uint64_t> found;
	EachSetWord(true, words, 0, 99, [&](uint64_t w) { found.push_back(w); });
	PSM_CHECK((found == std::vector<uint64_t> {9, 99}));
}

// The merged word ranges of the runs visit exactly the words the per-run loop visits (once each, rising).
PSM_TEST(merged_ranges_match_runs) {
	std::mt19937_64 rng(21);
	for (int round = 0; round < 3000; round++) {
		std::map<uint64_t, uint64_t> runs; // as g_runs: disjoint [lo, hi), sorted
		uint64_t                     at = rng() % (1u << 20);
		const int                    n  = static_cast<int>(rng() % 40);
		for (int i = 0; i < n; i++) {
			at += (rng() % 4 == 0 ? 0 : 1 + rng() % (1u << 21)); // touching or apart
			const uint64_t size = 1 + rng() % (1u << 20);
			runs[at] = at + size;
			at += size;
		}
		const unsigned shift = 19; // 16 KiB pages, 32 to a word
		std::vector<uint64_t> per_run, merged_words;
		uint64_t              last = UINT64_MAX;
		for (const auto& [lo, hi]: runs) {
			for (uint64_t w = lo >> shift; w <= (hi - 1) >> shift; w++) {
				if (w != last) per_run.push_back(w); // (ScanBdaFaults' last_word: a run's first word may be the last one's)
				last = w;
			}
		}
		std::vector<std::pair<uint64_t, uint64_t>> merged;
		MergeWordRanges(runs, shift, merged);
		for (size_t i = 1; i < merged.size(); i++) {
			PSM_CHECK(merged[i].first > merged[i - 1].second + 1u); // apart, rising
		}
		for (const auto& [f, l]: merged) {
			for (uint64_t w = f; w <= l; w++) merged_words.push_back(w);
		}
		PSM_CHECK(per_run == merged_words);
	}
	std::vector<std::pair<uint64_t, uint64_t>> merged {{1, 2}};
	MergeWordRanges(std::map<uint64_t, uint64_t> {}, 19, merged);
	PSM_CHECK(merged.empty());
}

PSM_TEST(negative_control) {
	// The check sees a difference: a scan that skips a word.
	std::vector<uint32_t> words(16, 0);
	words[3] = 1;
	words[12] = 1;
	auto wrong = Scan(true, words, 0, 15);
	wrong.pop_back();
	PSM_CHECK(wrong != Scan(false, words, 0, 15));
}

PSM_TEST_MAIN()
