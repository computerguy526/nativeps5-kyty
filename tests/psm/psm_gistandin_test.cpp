// psm_gistandin.h: which levels have no light probe, and what their bounce light is.
#include "graphics/psm/psm_gistandin.h"
#include "psm_test.h"

using namespace Libs::Graphics::Psm::GiStandin;

namespace {
const char* const Word = "a1:13:26.6:0.40:6.02:6.02:0:60";
Setup Make(const char* luma = "0.5", const char* marker = "b2") { return Parse(Word, "c3:9,d4:11", luma, marker); }
} // namespace

PSM_TEST(words_are_read) {
	const auto s = Make();
	PSM_CHECK(s.On() && s.source == 0xa1 && s.slot == 13 && s.every == 60 && s.marker == 0xb2 && s.targets.size() == 2);
	PSM_CHECK(s.IsTarget(0xc3, 9) && s.IsTarget(0xd4, 11) && !s.IsTarget(0xc3, 11) && !s.IsTarget(0xa1, 13));
	PSM_CHECK(!Parse(nullptr, "c3:9", "0.5", nullptr).On() && !Parse(Word, nullptr, "0.5", nullptr).On());
	PSM_CHECK(!Parse(Word, "c3:9", nullptr, nullptr).On() && !Parse(Word, "c3", "0.5", nullptr).On());
	PSM_CHECK(!Make("x").On() && !Make("0").On() && !Make("-1").On() && !Make("200").On());
	PSM_CHECK(!Parse("a1:13:26.6", "c3:9", "0.5", nullptr).On() && !Parse("zz:13:1:1", "c3:9", "0.5", nullptr).On());
	PSM_CHECK(Parse(Word, "c3:9", "0.5", nullptr).On() && Make("0.5", "nothex").marker == 0);
}

// The fill of the level in the sun (luma 6.02) is the one the title's own fill words carry.
PSM_TEST(words_of_a_fill) {
	PSM_CHECK((Words(Make("6.02")) == std::pair<uint32_t, uint32_t> {0x4a00u, 0x80000000u}));
	PSM_CHECK((Words(Make("0.5")) == std::pair<uint32_t, uint32_t> {0x3c00u, 0x80000000u}));
	const auto fine = Parse("a1:13:26.6:0.40:6.02:6.02:0:60:ff:0", "c3:9", "1.5", nullptr);
	PSM_CHECK((Words(fine) == std::pair<uint32_t, uint32_t> {0x3e00u, 0xff000000u}));
	const auto carry = Parse("a1:13:26.6:0.40:6.02:6.02:0:60:ff:0", "c3:9", "1.99999", nullptr);
	PSM_CHECK((Words(carry) == std::pair<uint32_t, uint32_t> {0x4000u, 0xff000000u}));
}

PSM_TEST(a_program_marks_the_level) {
	const auto s = Make();
	Level      level;
	PSM_CHECK(!level.WithoutProbe(s, 0));
	level.Note(s, 0xb2, 10, UINT64_MAX);
	PSM_CHECK(level.WithoutProbe(s, 10) && level.WithoutProbe(s, 130) && !level.WithoutProbe(s, 131));
	level.Note(s, 0xb2, 400, UINT64_MAX);
	PSM_CHECK(level.WithoutProbe(s, 401));
	Level      other;
	const auto unmarked = Make("0.5", nullptr);
	other.Note(unmarked, 0, 10, UINT64_MAX);
	PSM_CHECK(!other.WithoutProbe(unmarked, 10));
}

PSM_TEST(a_placeholder_marks_the_level) {
	const auto s = Make();
	Level      level;
	for (int i = 0; i < 60; i++) level.Note(s, 0xa1, 5, 1);
	PSM_CHECK(!level.WithoutProbe(s, 5)); // it may still load
	level.Note(s, 0xa1, 6, 1);
	PSM_CHECK(level.WithoutProbe(s, 6));
	level.Note(s, 0xc3, 6, UINT64_MAX); // (another program says nothing)
	PSM_CHECK(level.WithoutProbe(s, 6));
	level.Note(s, 0xa1, 7, 65536);
	PSM_CHECK(!level.WithoutProbe(s, 7));
}

PSM_TEST_MAIN()
