// psm_maskcopy.h: the rule's text and what a dispatch of a masked-copy kernel writes. Synthetic numbers only.
#include "graphics/psm/psm_maskcopy.h"
#include "psm_test.h"

#include <array>

using namespace Libs::Graphics::Psm;

PSM_TEST(parse_one) {
	uint32_t   rejected = 9;
	const auto rules    = MaskCopy::Parse("00000000deadbeef:maskcopy:0:1:12:13", rejected);
	PSM_CHECK(rejected == 0);
	PSM_CHECK(rules.size() == 1);
	PSM_CHECK(rules[0].hash == 0xdeadbeefull && rules[0].src == 0 && rules[0].dst == 1);
	PSM_CHECK(rules[0].count_word == 12 && rules[0].mask_word == 13);
}

PSM_TEST(parse_list_and_bad_ones) {
	uint32_t   rejected = 0;
	const auto rules    = MaskCopy::Parse("a1:maskcopy:2:0:4:5,zz:maskcopy:0:1:2:3,b2:copy:0:1:2:3,c3:maskcopy:1:1:2:3,"
	                                      "d4:maskcopy:0:1:2,e5:maskcopy:0:1:2:3x,f6:maskcopy:0:1:2:3",
	                                      rejected);
	PSM_CHECK(rules.size() == 2);
	PSM_CHECK(rejected == 5);
	PSM_CHECK(rules[0].hash == 0xa1 && rules[0].src == 2 && rules[0].dst == 0 && rules[0].count_word == 4);
	PSM_CHECK(rules[1].hash == 0xf6);
	PSM_CHECK(MaskCopy::Parse(nullptr, rejected).empty() && rejected == 0);
	PSM_CHECK(MaskCopy::Parse("", rejected).empty() && rejected == 0);
	PSM_CHECK(MaskCopy::Parse("11112222333344445:maskcopy:0:1:2:3", rejected).empty() && rejected == 1); // 17 digits
}

PSM_TEST(find_by_hash_and_destination) {
	uint32_t   rejected = 0;
	const auto rules    = MaskCopy::Parse("a1:maskcopy:0:1:12:13,b2:maskcopy:1:0:2:3", rejected);
	PSM_CHECK(MaskCopy::Find(rules, 0xa1, 1) == &rules[0]);
	PSM_CHECK(MaskCopy::Find(rules, 0xa1, 0) == nullptr); // the source binding is no write
	PSM_CHECK(MaskCopy::Find(rules, 0xb2, 0) == &rules[1]);
	PSM_CHECK(MaskCopy::Find(rules, 0xc3, 1) == nullptr);
}

PSM_TEST(fill_of_the_count) {
	const MaskCopy::Rule    rule {.hash = 1, .src = 0, .dst = 1, .count_word = 12, .mask_word = 13};
	std::array<uint32_t, 16> table {};
	table[12] = 4096; // elements
	table[13] = 0;
	auto w = MaskCopy::Decide(rule, table, 1u << 20u, 0);
	PSM_CHECK(w.known && w.fill && w.bytes == 4096u * 4u); // not the binding's 4 MiB
	w = MaskCopy::Decide(rule, table, 1024, 0);
	PSM_CHECK(w.known && w.fill && w.bytes == 1024u * 4u); // the binding ends first
	w = MaskCopy::Decide(rule, table, 1u << 20u, 640);
	PSM_CHECK(w.known && w.bytes == 640u * 4u); // the dispatch runs fewer threads
}

PSM_TEST(copy_and_nothing) {
	const MaskCopy::Rule    rule {.hash = 1, .src = 0, .dst = 1, .count_word = 2, .mask_word = 3};
	std::array<uint32_t, 4> table {0, 0, 64, 0xffffffffu};
	auto                    w = MaskCopy::Decide(rule, table, 1000, 0);
	PSM_CHECK(w.known && !w.fill && w.bytes == 256);
	table[3] = 63;
	w        = MaskCopy::Decide(rule, table, 1000, 0);
	PSM_CHECK(w.known && !w.fill);
	table[2] = 0;
	w        = MaskCopy::Decide(rule, table, 1000, 4096);
	PSM_CHECK(w.known && w.bytes == 0);
}

PSM_TEST(short_table_is_not_known) {
	const MaskCopy::Rule    rule {.hash = 1, .src = 0, .dst = 1, .count_word = 12, .mask_word = 13};
	std::array<uint32_t, 13> table {};
	PSM_CHECK(!MaskCopy::Decide(rule, table, 100, 0).known);
	PSM_CHECK(!MaskCopy::Decide(rule, {}, 100, 0).known);
}

PSM_TEST(source_run) {
	uint64_t at = 99;
	PSM_CHECK(MaskCopy::SourceRun(0xffffffffu, 1000, 24, at) && at == 1000); // every index kept
	PSM_CHECK(MaskCopy::SourceRun(0x1fffff, 1376000, 256, at) && at == 1376000);
	PSM_CHECK(MaskCopy::SourceRun(0xfff, 0x5010, 16, at) && at == 0x10); // one period of 4096, inside it
	PSM_CHECK(MaskCopy::SourceRun(0xfff, 0x5000, 4096, at) && at == 0);  // exactly one period
	PSM_CHECK(!MaskCopy::SourceRun(0xfff, 0x5ff8, 16, at));              // over the period's end: wraps
	PSM_CHECK(!MaskCopy::SourceRun(0xfff, 0, 4097, at));
	PSM_CHECK(!MaskCopy::SourceRun(0xffe, 0x10, 2, at));                 // a low bit is dropped inside the piece
	PSM_CHECK(MaskCopy::SourceRun(0xffe, 0x10, 1, at) && at == 0x10);
	PSM_CHECK(MaskCopy::SourceRun(0, 7, 1, at) && at == 0);
	PSM_CHECK(!MaskCopy::SourceRun(0xffffffffu, 0, 0, at));
	const MaskCopy::Rule    rule {.hash = 1, .src = 0, .dst = 1, .count_word = 0, .mask_word = 1};
	std::array<uint32_t, 2> table {4096, 0x3ff};
	PSM_CHECK(MaskCopy::Decide(rule, table, 1u << 20u, 0).mask == 0x3ff);
}

PSM_TEST(source_words) {
	PSM_CHECK(MaskCopy::SourceWords(3, 1376256) == 4);    // a pattern of four
	PSM_CHECK(MaskCopy::SourceWords(0, 100) == 1);
	PSM_CHECK(MaskCopy::SourceWords(0xfff, 100) == 100);  // the count ends first
	PSM_CHECK(MaskCopy::SourceWords(0xffffffffu, 64) == 64);
	PSM_CHECK(MaskCopy::SourceWords(5, 100) == 0);        // not 2^k - 1
	PSM_CHECK(MaskCopy::SourceWords(3, 0) == 0);
}

PSM_TEST(uniform_word) {
	std::array<uint32_t, 5> words {7, 7, 7, 7, 7};
	uint32_t                word = 0;
	PSM_CHECK(MaskCopy::UniformWord(words, word) && word == 7);
	words[4] = 8;
	PSM_CHECK(!MaskCopy::UniformWord(words, word));
	PSM_CHECK(MaskCopy::UniformWord(std::span<const uint32_t>(words).first(4), word) && word == 7);
	PSM_CHECK(!MaskCopy::UniformWord({}, word));
}

PSM_TEST_MAIN()
