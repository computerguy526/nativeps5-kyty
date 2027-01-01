// KYTY_GUEST_WORDS (common/guestWords.h): the word list and the all-or-nothing write. Synthetic memory. No GPU.
#include "common/guestWords.h"
#include "psm_test.h"

#include <map>

using GuestWords::Word;

PSM_TEST(parse) {
	std::vector<Word> w;
	PSM_CHECK(GuestWords::Parse("0x9b7e898=1664:1280,0x9b7e89c=936:720", w) && w.size() == 2);
	PSM_CHECK(w[0].address == 0x9b7e898 && w[0].old_value == 1664 && w[0].new_value == 1280);
	PSM_CHECK(w[1].address == 0x9b7e89c && w[1].old_value == 936 && w[1].new_value == 720);
	PSM_CHECK(GuestWords::Parse("4096=0x10:0xffffffff", w) && w.size() == 1 && w[0].new_value == 0xffffffffu);
}

PSM_TEST(parse_rejects) {
	std::vector<Word> w;
	PSM_CHECK(!GuestWords::Parse(nullptr, w) && w.empty());
	PSM_CHECK(!GuestWords::Parse("", w));
	PSM_CHECK(!GuestWords::Parse("0x10=1", w));                  // no new value
	PSM_CHECK(!GuestWords::Parse("0x10=1:2,", w) && w.empty());  // trailing comma
	PSM_CHECK(!GuestWords::Parse("0x11=1:2", w));                // unaligned
	PSM_CHECK(!GuestWords::Parse("0=1:2", w));                   // null
	PSM_CHECK(!GuestWords::Parse("0x10=0x100000000:2", w));      // not 32 bits
	PSM_CHECK(!GuestWords::Parse("0x10=1:2;0x14=1:2", w));       // separator
	PSM_CHECK(!GuestWords::Parse("x10=1:2", w));
}

namespace {
struct Memory {
	std::map<uint64_t, uint32_t> words;
	uint32_t* operator()(uint64_t a) {
		auto it = words.find(a);
		return it == words.end() ? nullptr : &it->second;
	}
};
} // namespace

PSM_TEST(writes_all_when_all_match) {
	Memory m {{{0x100, 1664}, {0x104, 936}}};
	std::vector<Word> w;
	PSM_CHECK(GuestWords::Parse("0x100=1664:1280,0x104=936:720", w));
	const auto r = GuestWords::Apply(w, [&](uint64_t a) { return m(a); });
	PSM_CHECK(!r.refused && r.written == 2 && r.already == 0);
	PSM_CHECK(m.words[0x100] == 1280 && m.words[0x104] == 720);
	const auto again = GuestWords::Apply(w, [&](uint64_t a) { return m(a); }); // a second start: already done
	PSM_CHECK(!again.refused && again.written == 0 && again.already == 2);
}

PSM_TEST(one_mismatch_writes_nothing) {
	Memory m {{{0x100, 1664}, {0x104, 999}}}; // another build of the game
	std::vector<Word> w;
	PSM_CHECK(GuestWords::Parse("0x100=1664:1280,0x104=936:720", w));
	const auto r = GuestWords::Apply(w, [&](uint64_t a) { return m(a); });
	PSM_CHECK(r.refused && r.written == 0 && r.bad.address == 0x104 && r.bad_found == 999);
	PSM_CHECK(m.words[0x100] == 1664 && m.words[0x104] == 999);
	Memory unmapped {{{0x100, 1664}}};
	const auto u = GuestWords::Apply(w, [&](uint64_t a) { return unmapped(a); });
	PSM_CHECK(u.refused && unmapped.words[0x100] == 1664);
}

PSM_TEST_MAIN()
