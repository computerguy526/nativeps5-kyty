// psm: the scan of the BDA fault bitmap (Memory::ScanBdaFaults) over the mapped runs, word by word or eight words
// at a time over the runs' word ranges kept merged until the guest map changes (NPS5_PSM_BDA_SCAN_WIDE=1, default
// off). Pure: tests/psm/psm_bdascan_test.cpp.
//
// wolvperf14 (Wolverine forest): ~25 scans a frame at ~145 us each with the wide word loop alone, 3.7 ms a frame:
// the cost is the copy of the ~9,300-entry run map and the per-run loop, not the words (~26,000 a scan). The merged
// ranges are rebuilt only when the map generation moves.
//
// The GPU sets one bit per host page a shader pointer met missing; the CP thread looks at the words of every
// mapped run at most every 2 ms of commits and at every flip. Nearly every word is 0: on a title with ~13 GB
// mapped that is ~26,000 words a scan and ~1.5 ms a frame of the CP thread (Wolverine forest, wolvperf14 sample).
// The wide form reads 32 bytes at once and looks at single words only where they are not all 0. It reports the
// same words in the same (rising) order; a word the GPU sets while the scan passes it is found now or by the next
// scan, as with the word-by-word form (neither reads a word twice).
#ifndef KYTY_GRAPHICS_PSM_PSM_BDASCAN_H_
#define KYTY_GRAPHICS_PSM_PSM_BDASCAN_H_

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>
#include <algorithm>

namespace Libs::Graphics::Psm::BdaScan {

[[nodiscard]] inline bool ParseWide(const char* text) {
	return text != nullptr && std::strtol(text, nullptr, 10) == 1;
}

// f(word) for every word index in [first, last] (inclusive) whose word is not 0, rising. The word-by-word form.
template <typename F>
void EachSetWordPlain(const uint32_t* words, uint64_t first, uint64_t last, F&& f) {
	for (uint64_t w = first; w <= last; w++) {
		if (words[w] != 0) {
			f(w);
		}
	}
}

// The same, eight words a step where they are all 0.
template <typename F>
void EachSetWordWide(const uint32_t* words, uint64_t first, uint64_t last, F&& f) {
	uint64_t w = first;
	// Single words up to an 8-word boundary (the loads below are then 32-byte aligned when the bitmap is).
	while (w <= last && (w & 7u) != 0) {
		if (words[w] != 0) {
			f(w);
		}
		w++;
	}
	while (w + 7u <= last) {
		uint64_t q[4];
		std::memcpy(q, words + w, sizeof(q));
		if ((q[0] | q[1] | q[2] | q[3]) != 0) {
			for (uint64_t i = 0; i < 8; i++) {
				if (words[w + i] != 0) {
					f(w + i);
				}
			}
		}
		w += 8;
	}
	for (; w <= last; w++) {
		if (words[w] != 0) {
			f(w);
		}
	}
}

// The word ranges [first, last] of runs [lo, hi) (sorted by lo, hi > lo), with `shift` = log2(bytes a word covers),
// overlapping and touching ranges merged: every word the runs touch, once, rising - what the per-run loop visits.
template <typename Runs>
void MergeWordRanges(const Runs& runs, unsigned shift, std::vector<std::pair<uint64_t, uint64_t>>& out) {
	out.clear();
	for (const auto& [lo, hi]: runs) {
		if (hi <= lo) {
			continue;
		}
		const uint64_t first = lo >> shift, last = (hi - 1) >> shift;
		if (!out.empty() && first <= out.back().second + 1u) {
			out.back().second = std::max(out.back().second, last);
		} else {
			out.emplace_back(first, last);
		}
	}
}

template <typename F>
void EachSetWord(bool wide, const uint32_t* words, uint64_t first, uint64_t last, F&& f) {
	if (first > last) {
		return;
	}
	if (wide) {
		EachSetWordWide(words, first, last, f);
	} else {
		EachSetWordPlain(words, first, last, f);
	}
}

} // namespace Libs::Graphics::Psm::BdaScan

#endif // KYTY_GRAPHICS_PSM_PSM_BDASCAN_H_
