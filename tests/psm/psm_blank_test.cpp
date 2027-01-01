// psm_blank.h: which blank / black video-out flips psm shows as a black picture, the counts and the line rule.
// Synthetic inputs only.
#include "graphics/psm/psm_blank.h"
#include "psm_test.h"

#include <cstring>

using namespace Libs::Graphics::Psm::Blank;

PSM_TEST(blank_flip_after_a_picture_is_shown) {
	PSM_CHECK(Decide(true, true, 1, false) == Verdict::Show);
	PSM_CHECK(Decide(true, true, 12345, false) == Verdict::Show);
}

// Negative controls: each guard alone keeps the old behaviour (no present).
PSM_TEST(blank_flip_word_off_keeps_the_picture) {
	PSM_CHECK(Decide(false, true, 100, false) == Verdict::Off);
	PSM_CHECK(Decide(false, false, 0, true) == Verdict::Off); // the word goes first
}
PSM_TEST(blank_flip_without_command_buffer_is_not_shown) {
	PSM_CHECK(Decide(true, false, 100, false) == Verdict::NoProducer);
}
PSM_TEST(blank_flip_before_the_first_picture_is_not_shown) {
	PSM_CHECK(Decide(true, true, 0, false) == Verdict::BeforePicture);
}
PSM_TEST(blank_flip_after_another_bus_is_not_shown) {
	PSM_CHECK(Decide(true, true, 100, true) == Verdict::OtherBus);
	PSM_CHECK(Decide(true, true, 100, false) != Verdict::OtherBus);
}

PSM_TEST(blank_counts_by_verdict_and_kind) {
	Counts c;
	PSM_CHECK(c.Total() == 0);
	PSM_CHECK(c.Note(Verdict::BeforePicture, true) == 1);
	PSM_CHECK(c.Note(Verdict::Show, true) == 2);
	PSM_CHECK(c.Note(Verdict::Show, false) == 3);
	PSM_CHECK(c.Of(Verdict::Show) == 2);
	PSM_CHECK(c.Of(Verdict::BeforePicture) == 1);
	PSM_CHECK(c.Of(Verdict::Off) == 0);
	PSM_CHECK(c.black.load() == 2 && c.blank.load() == 1);
	char text[256];
	PSM_CHECK(c.Text(text, sizeof(text)) > 0);
	PSM_CHECK(std::strstr(text, "3 (black 2, blank 1): shown 2") == text);
	PSM_CHECK(std::strstr(text, "before picture 1") != nullptr);
}

PSM_TEST(blank_line_rule) {
	for (uint64_t i = 1; i <= 8; i++) {
		PSM_CHECK(LineDue(i, false));
	}
	PSM_CHECK(!LineDue(9, false));
	PSM_CHECK(!LineDue(63, false));
	PSM_CHECK(LineDue(64, false));
	PSM_CHECK(LineDue(65, true)); // a verdict change always prints
	int lines = 0;
	for (uint64_t i = 1; i <= 6400; i++) {
		lines += LineDue(i, false) ? 1 : 0;
	}
	PSM_CHECK(lines == 8 + 100 - 0); // 64..6400 step 64 = 100 lines (none of them <= 8)
}

PSM_TEST(blank_verdict_names_are_distinct) {
	const Verdict all[] = {Verdict::Show, Verdict::Off, Verdict::NoProducer, Verdict::BeforePicture, Verdict::OtherBus};
	for (auto a: all) {
		for (auto b: all) {
			PSM_CHECK((a == b) == (std::strcmp(Name(a), Name(b)) == 0));
		}
	}
}

PSM_TEST_MAIN()
