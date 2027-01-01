#ifndef KYTY_GRAPHICS_PSM_MASKCOPY_H_
#define KYTY_GRAPHICS_PSM_MASKCOPY_H_

// psm: what a "masked copy" kernel writes to metadata, from the words the dispatch carries (NPS5_PSM_META_MASKCOPY).
//
// An engine's general set/copy kernel does
//
//     if (i < count) dst[i] = src[i & mask]          (32-bit elements, i = the thread's number)
//
// with count and mask in two words of the dispatch's flattened resource table. With mask 0 it is a fill with src[0],
// otherwise a copy; and it writes count elements, not the binding. The recompiler's proof of a fill (uniform_fill) does not
// take it: the word comes from a buffer. Without this a dispatch of it over a block of several targets' metadata was a write
// of an unknown word to all of that block: the word was then looked up in guest memory (what the GPU had got to by then,
// psm_target.mm LastFillWord), and every range in the binding took it, also those behind the count.
//
// The word (off, per title): <kernel hash>:maskcopy:<src buffer>:<dst buffer>:<count word>:<mask word>[,...], the form of
// KYTY_CS_STORE_FORWARD's rule (the hashes and numbers are a title's data, this code is not).
//
// Pure: tests/psm/psm_maskcopy_test.cpp.

#include <bit>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <vector>

namespace Libs::Graphics::Psm::MaskCopy {

struct Rule {
	uint64_t hash       = 0;
	uint32_t src        = 0; // buffer bindings
	uint32_t dst        = 0;
	uint32_t count_word = 0; // of the flattened table
	uint32_t mask_word  = 0;
};

// Rules that do not read as one are left out (rejected counts them).
[[nodiscard]] inline std::vector<Rule> Parse(const char* text, uint32_t& rejected) {
	std::vector<Rule> rules;
	rejected = 0;
	if (text == nullptr) {
		return rules;
	}
	const char* at = text;
	while (*at != 0) {
		const char* end = std::strchr(at, ',');
		if (end == nullptr) {
			end = at + std::strlen(at);
		}
		Rule  rule;
		bool  good = false;
		char* stop = nullptr;
		rule.hash  = std::strtoull(at, &stop, 16);
		constexpr char kind[] = ":maskcopy:";
		if (stop != at && stop - at <= 16 && end - stop > static_cast<long>(sizeof(kind) - 1) &&
		    std::strncmp(stop, kind, sizeof(kind) - 1) == 0) {
			const char* p = stop + sizeof(kind) - 1;
			uint32_t*   fields[] {&rule.src, &rule.dst, &rule.count_word, &rule.mask_word};
			good = true;
			for (uint32_t i = 0; i < 4 && good; i++) {
				const auto v = std::strtoul(p, &stop, 10);
				good         = stop != p && stop <= end && v < 4096 && (i == 3 ? stop == end : *stop == ':');
				*fields[i]   = static_cast<uint32_t>(v);
				p            = stop + 1;
			}
			good = good && rule.src != rule.dst && rule.src < 32 && rule.dst < 32;
		}
		if (good) {
			rules.push_back(rule);
		} else if (end != at) {
			rejected++;
		}
		at = *end != 0 ? end + 1 : end;
	}
	return rules;
}

[[nodiscard]] inline const Rule* Find(std::span<const Rule> rules, uint64_t hash, uint32_t dst) {
	for (const auto& rule: rules) {
		if (rule.hash == hash && rule.dst == dst) {
			return &rule;
		}
	}
	return nullptr;
}

struct Write {
	bool     known = false; // the rule could be read off this dispatch
	bool     fill  = false; // every element written is src[0]
	uint32_t mask  = 0;     // a copy: element i is src[i & mask]
	uint64_t bytes = 0;     // from the binding's start; 0: nothing is written
};

// table: the dispatch's flattened resource table; records: 32-bit elements of the destination binding; threads: how many
// the dispatch runs (0: not known, the count alone bounds it).
[[nodiscard]] inline Write Decide(const Rule& rule, std::span<const uint32_t> table, uint64_t records, uint64_t threads) {
	Write w;
	if (rule.count_word >= table.size() || rule.mask_word >= table.size()) {
		return w;
	}
	uint64_t n = table[rule.count_word];
	if (threads != 0 && threads < n) {
		n = threads;
	}
	if (records < n) {
		n = records;
	}
	w.known = true;
	w.fill  = table[rule.mask_word] == 0;
	w.bytes = n * 4u;
	w.mask = table[rule.mask_word];
	return w;
}

// Where in the source the elements [first, first + count) of the destination come from, when that is one run of it: its first
// element. False: the piece wraps in the source (it is then not one piece of memory; the caller leaves it alone).
[[nodiscard]] inline bool SourceRun(uint32_t mask, uint64_t first, uint64_t count, uint64_t& source_first) {
	if (count == 0) {
		return false;
	}
	const uint64_t last = first + count - 1u;
	// Every index of the piece keeps its low part and loses the same high part: the bits the mask drops are the same for all
	// of them, and the mask keeps every bit below the highest one that changes.
	const uint64_t changing = first ^ last;
	const uint64_t low      = changing == 0 ? 0 : std::bit_ceil(changing + 1u) - 1u;
	if ((mask & low) != low) {
		return false;
	}
	source_first = first & mask;
	return true;
}

// How many elements of the source a copy of count elements reads, when they are its first ones (the mask is 2^k - 1: the
// source repeats, or is longer than the count). 0: another mask.
[[nodiscard]] inline uint64_t SourceWords(uint32_t mask, uint64_t count) {
	const uint64_t period = uint64_t {mask} + 1u;
	return (period & mask) != 0 ? 0 : count < period ? count : period;
}

// The rules of NPS5_PSM_META_MASKCOPY (read once).
[[nodiscard]] inline const std::vector<Rule>& EnvRules(uint32_t* rejected = nullptr) {
	static uint32_t   bad   = 0;
	static const auto rules = Parse(std::getenv("NPS5_PSM_META_MASKCOPY"), bad);
	if (rejected != nullptr) {
		*rejected = bad;
	}
	return rules;
}

// The one word that all of a piece of the source holds; false: it is mixed (or empty).
[[nodiscard]] inline bool UniformWord(std::span<const uint32_t> words, uint32_t& word) {
	if (words.empty()) {
		return false;
	}
	for (const auto w: words) {
		if (w != words[0]) {
			return false;
		}
	}
	word = words[0];
	return true;
}

} // namespace Libs::Graphics::Psm::MaskCopy

#endif // KYTY_GRAPHICS_PSM_MASKCOPY_H_
