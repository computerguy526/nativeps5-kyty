// psm_progmemo.h: the program-lookup memo (exact keys, never hash alone) and the shadow tally.
#include "graphics/psm/psm_progmemo.h"
#include "psm_test.h"

#include <vector>

using namespace Libs::Graphics::Psm::ProgMemo;

namespace {
struct Key {
	uint64_t              hash = 0;
	std::vector<uint32_t> state;
	bool                  operator==(const Key&) const = default;
};
} // namespace

PSM_TEST(hit_after_put_miss_before) {
	Table<Key, int, 64> t;
	const Key a {0x1234, {1, 2, 3}};
	PSM_CHECK(t.Find(7, a) == nullptr);
	t.Put(7, a, 42);
	const int* v = t.Find(7, a);
	PSM_CHECK(v != nullptr && *v == 42);
	PSM_CHECK(t.Hits() == 1 && t.Misses() == 1);
}

PSM_TEST(same_hash_other_key_is_a_miss_not_a_wrong_answer) {
	// Two sources whose key hashes collide (forced): different register state.
	Table<Key, int, 64> t;
	const Key a {0x1234, {1, 2, 3}}, b {0x1234, {1, 2, 4}};
	t.Put(99, a, 1);
	PSM_CHECK(t.Find(99, b) == nullptr); // a hash-only memo would answer 1 here: the wrong program
	t.Put(99, b, 2);
	PSM_CHECK(*t.Find(99, b) == 2 && t.Find(99, a) == nullptr && t.Evictions() == 1);
}

PSM_TEST(slot_by_hash_low_bits_other_slots_untouched) {
	Table<Key, int, 4> t;
	for (uint32_t i = 0; i < 4; i++) {
		t.Put(i, Key {i, {i}}, static_cast<int>(i));
	}
	for (uint32_t i = 0; i < 4; i++) {
		PSM_CHECK(*t.Find(i, Key {i, {i}}) == static_cast<int>(i));
	}
	t.Put(4, Key {4, {4}}, 4); // slot 0 again
	PSM_CHECK(t.Find(0, Key {0, {0}}) == nullptr && *t.Find(1, Key {1, {1}}) == 1);
}

PSM_TEST(tally_counts_wrong_only_for_disagreeing_answers) {
	Tally t;
	int   p1 = 0, p2 = 0;
	PSM_CHECK(!t.Compare(&p1, 8, &p1, 8));   // same program, same cursor
	PSM_CHECK(!t.Compare(nullptr, 0, &p1, 8)); // memo had nothing: a miss, not wrong
	PSM_CHECK(t.Compare(&p1, 8, &p2, 8));    // negative control: another program
	PSM_CHECK(t.Compare(&p1, 8, &p1, 12));   // negative control: another push-data cursor
	PSM_CHECK(t.compared == 4 && t.missed == 1 && t.fast == 3 && t.wrong == 2);
}

PSM_TEST(last_permutation_answers_only_the_same_permutation) {
	const std::vector<uint8_t> s1 {1, 0, 0, 0}, s2 {2, 0, 0, 0};
	PSM_CHECK(LastFits(16u, 16u, s1, s1));
	PSM_CHECK(!LastFits(16u, 16u, s1, s2)); // other specialization: the program changed
	PSM_CHECK(!LastFits(16u, 20u, s1, s1)); // other push-data start (draw's cursor moved)
}

PSM_TEST(program_change_invalidates_then_rebinds) {
	// Model of psm_program.cpp: the memo maps key -> source; the source keeps its last bound permutation. A draw asking
	// another permutation must miss (ordinary lookup), which binds that permutation as the new last.
	struct Program {
		std::vector<uint8_t> spec;
		uint32_t             start = 0;
	};
	struct Source {
		std::vector<Program> programs;
		const Program*       last = nullptr;
	};
	Source src;
	src.programs = {{{1}, 8}, {{2}, 8}};
	Table<Key, Source*, 16> memo;
	Tally                   tally;
	const Key               key {0xbad108e7, {1}};
	uint64_t                full_lookups = 0;
	const auto get = [&](const std::vector<uint8_t>& want, uint32_t start) -> const Program* {
		const Program* fast = nullptr;
		if (Source* const* s = memo.Find(5, key); s != nullptr && (*s)->last != nullptr &&
		                                         LastFits((*s)->last->start, start, (*s)->last->spec, want)) {
			fast = (*s)->last;
		}
		full_lookups++; // shadow: the ordinary lookup always runs
		const Program* full = nullptr;
		for (const auto& p: src.programs) {
			if (p.spec == want && p.start == start) {
				full = &p;
			}
		}
		if (full != nullptr) {
			src.last = full;
			memo.Put(5, key, &src);
		}
		tally.Compare(fast, start, full, start);
		return full;
	};
	PSM_CHECK(get({1}, 8) == &src.programs[0]); // cold: miss
	PSM_CHECK(get({1}, 8) == &src.programs[0]); // hit
	PSM_CHECK(get({2}, 8) == &src.programs[1]); // program change: memo has P1, must not answer it
	PSM_CHECK(get({2}, 8) == &src.programs[1]); // rebound: hit on P2
	PSM_CHECK(get({1}, 8) == &src.programs[0]); // back: miss again
	PSM_CHECK(tally.compared == 5 && tally.fast == 2 && tally.missed == 3 && tally.wrong == 0);
	// negative control: a memo that ignored the permutation would hand back P1 for a P2 draw = one wrong in shadow
	Tally bad;
	bad.Compare(&src.programs[0], 8, &src.programs[1], 8);
	PSM_CHECK(bad.wrong == 1);
}

PSM_TEST_MAIN()
