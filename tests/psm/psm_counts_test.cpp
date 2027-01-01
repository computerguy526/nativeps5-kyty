// psm_counts.h: NPS5_PSM_COUNT_LOG's text, what it finds in a kernel's table and memory, and what it says of it. No GPU.
#include "graphics/psm/psm_counts.h"
#include "psm_test.h"

#include <cstring>
#include <string>
#include <vector>

using namespace Libs::Graphics::Psm::Counts;

namespace {

// The game's memory: so many words from 0x10_0000_1000 on.
struct Ram {
	static constexpr uint64_t Begin = 0x1000001000ull;
	std::vector<uint32_t>     words;
	mutable uint64_t          reads = 0;

	bool operator()(uint64_t address, void* out, uint64_t bytes) const {
		reads++;
		if (address < Begin || address + bytes > Begin + words.size() * 4) return false;
		std::memcpy(out, reinterpret_cast<const uint8_t*>(words.data()) + (address - Begin), bytes);
		return true;
	}
};

std::vector<uint32_t> Table(uint32_t size, uint64_t address) {
	std::vector<uint32_t> table(size, 0);
	table[0] = static_cast<uint32_t>(address);
	table[1] = static_cast<uint32_t>(address >> 32u);
	return table;
}

Count Records(uint32_t offset, uint32_t stride, uint32_t most, uint32_t said = Count::None) {
	Count c;
	c.memory = true;
	c.offset = offset;
	c.stride = stride;
	c.most   = most;
	c.said   = said;
	return c;
}

} // namespace

PSM_TEST(the_word_names_kernels_and_their_counts) {
	uint32_t   rejected = 9;
	const auto k        = Parse("41643ecf9b8c4b1a:w90:w98:r0+812/16x100@90,61477bd83d759bfb:w262", rejected);
	PSM_CHECK(rejected == 0 && k.size() == 2);
	PSM_CHECK(k[0].hash == 0x41643ecf9b8c4b1aull && k[0].counts.size() == 3);
	PSM_CHECK(!k[0].counts[0].memory && k[0].counts[0].word == 90 && k[0].counts[0].Name() == "w90");
	PSM_CHECK(k[0].counts[2] == Records(812, 16, 100, 90) && k[0].counts[2].Name() == "r0+812");
	PSM_CHECK(k[1].hash == 0x61477bd83d759bfbull && k[1].counts.size() == 1 && k[1].counts[0].word == 262);
	PSM_CHECK(Parse(nullptr, rejected).empty() && rejected == 0);
	PSM_CHECK(Parse("", rejected).empty() && rejected == 0);
}

PSM_TEST(what_it_does_not_understand_is_left_out) {
	// (a hash with no count; a short one; counts that are none; unaligned; too much memory; something behind it)
	for (const char* bad: {"41643ecf9b8c4b1a", "41643ecf9b8c4b1a:", "41643ecf:w1", "41643ecf9b8c4b1a:x1", "41643ecf9b8c4b1a:w", "41643ecf9b8c4b1a:w-1",
	                       "41643ecf9b8c4b1a:w4294967295", "41643ecf9b8c4b1a:r0", "41643ecf9b8c4b1a:r0+8", "41643ecf9b8c4b1a:r0+8/16",
	                       "41643ecf9b8c4b1a:r0+8/16x", "41643ecf9b8c4b1a:r0+2/16x1", "41643ecf9b8c4b1a:r0+8/6x1", "41643ecf9b8c4b1a:r0+8/0x1",
	                       "41643ecf9b8c4b1a:r0+8/16x0", "41643ecf9b8c4b1a:r0+8/16x9@", "41643ecf9b8c4b1a:r0+8/16x1025", "41643ecf9b8c4b1a:w1 ",
	                       "41643ecf9b8c4b1a:w1:", "1"}) {
		uint32_t   rejected = 0;
		const auto k        = Parse(bad, rejected);
		if (!k.empty() || rejected != 1) std::fprintf(stderr, "  (%s: %zu kernels, %u rejected)\n", bad, k.size(), rejected);
		PSM_CHECK(k.empty() && rejected == 1);
	}
	uint32_t   rejected = 0;
	const auto k        = Parse("nonsense,41643ecf9b8c4b1a:w1:r0+8/16x1024,61477bd83d759bfb:w1:q,", rejected);
	PSM_CHECK(rejected == 2 && k.size() == 1 && k[0].counts.size() == 2);
}

PSM_TEST(a_word_of_the_table) {
	Ram        ram;
	const auto table = std::vector<uint32_t> {5, 6, 7};
	Count      c;
	c.word   = 2;
	auto got = Look(c, table, ram);
	PSM_CHECK(got.read && got.looked == 1 && got.largest == 7 && got.address == 0 && got.bytes == 0 && ram.reads == 0);
	c.word = 3; // another program's table
	got    = Look(c, table, ram);
	PSM_CHECK(!got.read && got.looked == 0 && got.largest == 0);
}

PSM_TEST(numbers_in_memory) {
	Ram ram;
	ram.words.assign(64, 0xffffffffu); // (what is between them is not looked at)
	for (uint32_t i = 0; i < 4; i++) ram.words[2 + i * 4] = i == 1 ? 77u : i;
	auto table = Table(8, Ram::Begin);
	auto got   = Look(Records(8, 16, 4), table, ram);
	PSM_CHECK(got.read && got.looked == 4 && got.largest == 77 && got.which == 1 && got.address == Ram::Begin + 24);
	PSM_CHECK(got.begin == Ram::Begin + 8 && got.bytes == 52 && ram.reads == 1);
	// the upper half of an address's second word is something else's
	table[1] |= 0x00100000u;
	PSM_CHECK(Look(Records(8, 16, 4), table, ram).largest == 77);
	// only as many as a word says
	table[5] = 1;
	got      = Look(Records(8, 16, 4, 5), table, ram);
	PSM_CHECK(got.read && got.looked == 1 && got.largest == 0 && got.bytes == 4);
	table[5] = 1000;
	PSM_CHECK(Look(Records(8, 16, 4, 5), table, ram).looked == 4);
	table[5] = 0;
	ram.reads = 0;
	got       = Look(Records(8, 16, 4, 5), table, ram);
	PSM_CHECK(got.read && got.looked == 0 && got.largest == 0 && got.bytes == 0 && ram.reads == 0);
	// garbage in the first: it is the largest
	ram.words[2] = 0xdeadbeefu;
	got          = Look(Records(8, 16, 4), table, ram);
	PSM_CHECK(got.largest == 0xdeadbeefu && got.which == 0);
}

PSM_TEST(memory_that_is_not_there) {
	Ram ram;
	ram.words.assign(16, 0xffffffffu);
	const Tally none;
	for (const uint64_t at: {uint64_t {0}, Ram::Begin - 4, Ram::Begin + 60}) {
		const auto got = Look(Records(0, 16, 2), Table(8, at), ram);
		PSM_CHECK(!got.read && got.looked == 0 && got.largest == 0 && got.address == 0);
		Tally t = none;
		PSM_CHECK(!t.Note(got, 10, false) && t.unread == 1 && t.over == 0);
	}
	PSM_CHECK(!Look(Records(0, 16, 2), std::vector<uint32_t> {1}, ram).read); // (no second word)
	PSM_CHECK(!Look(Records(0, 16, 2, 8), Table(8, Ram::Begin), ram).read);   // (no word that says how many)
	// the most it may ask for
	ram.words.assign(MostBytes / 4, 3u);
	PSM_CHECK(Look(Records(0, 4, MostBytes / 4), Table(8, Ram::Begin), ram).looked == MostBytes / 4);
}

PSM_TEST(what_it_says) {
	Count c;
	c.word = 90;
	Tally t;
	Found f;
	f.read    = true;
	f.largest = 10000;
	PSM_CHECK(!t.Note(f, 10000, false)); // at the limit: not over it
	PSM_CHECK(Line(c, t) == " | w90 at most 10000");
	f.largest = 10001;
	PSM_CHECK(t.Note(f, 10000, true));
	t.late = 3;
	PSM_CHECK(Line(c, t) == " | w90 at most 10001, over the limit 1, still being written 1, over it when the GPU was done 3");
	f.read = false;
	PSM_CHECK(!t.Note(f, 10000, false) && Line(c, t).find("not readable 1") != std::string::npos);
}

PSM_TEST(the_clamp_is_off_unless_it_is_asked_for) {
	PSM_CHECK(Iterations(true, 0) == UINT32_MAX && Iterations(false, 0) == UINT32_MAX);
	PSM_CHECK(Iterations(false, 1024) == UINT32_MAX && Iterations(true, 1024) == 1024);
}

PSM_TEST(a_title_has_words_of_its_own) {
	// Only when they are asked for, and only its own.
	PSM_CHECK(WordOf(nullptr, "PPSA34056") == nullptr);
	PSM_CHECK(WordOf("title", nullptr) == nullptr && WordOf("title", "") == nullptr && WordOf("title", "PPSA00000") == nullptr);
	const char* own = "0123456789abcdef:w1";
	PSM_CHECK(WordOf(own, "PPSA34056") == own && std::strcmp(WordOf("", "PPSA34056"), "") == 0);
	// Every row is right.
	for (const auto& title: TitleCounts) {
		uint32_t   rejected = 9;
		const auto kernels  = Parse(WordOf("title", title.id), rejected);
		PSM_CHECK(rejected == 0 && !kernels.empty());
		for (const auto& k: kernels) PSM_CHECK(k.hash != 0 && !k.counts.empty());
	}
}

PSM_TEST(a_garbage_number_of_a_title_is_found) {
	uint32_t   rejected = 9;
	const auto kernels  = Parse(WordOf("title", "PPSA34056"), rejected);
	PSM_CHECK(kernels.size() == 3 && kernels[0].counts.size() == 3 && kernels[1].counts.size() == 2 && kernels[2].counts.size() == 2);
	Ram ram;
	ram.words.assign(1024, 4u); // numbers as they should be
	auto table = Table(300, Ram::Begin);
	table[90] = 100; // records
	table[98] = 12;
	const auto over = [&](const Kernel& kernel) {
		bool any = false;
		for (const auto& count: kernel.counts) {
			Tally t;
			any |= t.Note(Look(count, table, ram), DefaultLimit, false);
			PSM_CHECK(t.unread == 0);
		}
		return any;
	};
	for (const auto& k: kernels) PSM_CHECK(!over(k));
	// A word of the table.
	table[98] = 0xffffffffu;
	PSM_CHECK(over(kernels[0]));
	table[98] = 12;
	// The number in the last record, and one behind it, which no loop runs to.
	ram.words[(812 + 99 * 16) / 4] = 0x3f800000u;
	PSM_CHECK(over(kernels[0]));
	ram.words[(812 + 99 * 16) / 4] = 4;
	ram.words[(812 + 100 * 16) / 4] = 0x3f800000u;
	PSM_CHECK(!over(kernels[0]));
	for (const uint32_t word: {262u, 285u}) {
		table[word] = DefaultLimit + 1;
		PSM_CHECK(over(kernels[1]) && !over(kernels[0]) && !over(kernels[2]));
		table[word] = DefaultLimit;
		PSM_CHECK(!over(kernels[1]));
	}
	for (const uint32_t word: {257u, 290u}) {
		table[word] = 0xdeadbeefu;
		PSM_CHECK(over(kernels[2]));
		table[word] = 0;
	}
	// What such a dispatch may run then.
	PSM_CHECK(Iterations(true, 1024) == 1024 && Iterations(true, 0) == UINT32_MAX);
}

PSM_TEST_MAIN()
