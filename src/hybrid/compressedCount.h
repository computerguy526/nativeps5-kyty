#ifndef KYTY_HYBRID_COMPRESSEDCOUNT_H_
#define KYTY_HYBRID_COMPRESSEDCOUNT_H_

// 16 GB Mac rule for the self memory limit (USER 2026-12-03, mem16): on Macs with 16 GiB of RAM or
// less, the pages macOS has compressed count at their compressed size, not in full.
// phys_footprint counts a compressed page as a whole page, but on such a Mac the compressor
// holds most of the game's cold guest memory at about half its size or less. Counted in full, a
// long session ends with exit 86 although the machine still has RAM.
//
//   counted = phys_footprint - task_compressed + task_compressed x (occupied / stored)
//
// The task's own compression ratio is not exposed, so the system compressor's ratio is used as
// an estimate (occupied = pages the compressor uses, stored = pages it holds). Only an
// accounting change: the limit value stays the same, and bigger Macs keep the old rule.
// NPS5_SELF_MEM_COUNT_COMPRESSED=1 forces the rule on, =0 forces it off (tests, other Macs);
// unset = on when RAM <= 16 GiB. Header only: tests/CompressedCountTests.cpp.

#include <cstdint>

namespace Hybrid {

constexpr uint64_t CompressedCountMaxRamBytes = 16ull * 1024 * 1024 * 1024;

// Whether the rule applies. `env` = NPS5_SELF_MEM_COUNT_COMPRESSED (nullptr when unset),
// `ram_bytes` = hw.memsize (0 when unknown: the old rule).
[[nodiscard]] inline bool CompressedCountEnabled(const char* env, uint64_t ram_bytes) {
	if (env != nullptr && env[0] != '\0') {
		if (env[0] == '1' && env[1] == '\0') {
			return true;
		}
		if (env[0] == '0' && env[1] == '\0') {
			return false;
		}
		// anything else: the automatic choice below
	}
	return ram_bytes != 0 && ram_bytes <= CompressedCountMaxRamBytes;
}

// The bytes the self limit counts. Never more than `phys_footprint` and never less than the
// part that is not compressed. Without a usable system ratio (stored 0, or occupied >= stored)
// the footprint is counted in full.
[[nodiscard]] inline uint64_t CountedFootprintBytes(uint64_t phys_footprint, uint64_t task_compressed,
                                                    uint64_t stored_pages, uint64_t occupied_pages,
                                                    bool enabled) {
	if (!enabled || stored_pages == 0 || occupied_pages >= stored_pages || task_compressed == 0) {
		return phys_footprint;
	}
	const uint64_t compressed = task_compressed < phys_footprint ? task_compressed : phys_footprint;
	const uint64_t rest       = phys_footprint - compressed;
	// compressed x occupied / stored without overflow: compressed < 2^50 and occupied < 2^32 in
	// any real case, but split the product to stay safe for synthetic extremes.
	const uint64_t whole = (compressed / stored_pages) * occupied_pages;
	const uint64_t part  = (compressed % stored_pages) * occupied_pages / stored_pages;
	return rest + whole + part;
}

} // namespace Hybrid

#endif // KYTY_HYBRID_COMPRESSEDCOUNT_H_
