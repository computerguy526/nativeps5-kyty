// The '=' key's capture (psm_capture.h): which presents are saved and whose passes, CPU only.

#include "graphics/psm/psm_capture.h"
#include "psm_test.h"

#include <vector>

using namespace Libs::Graphics::Psm;

namespace {

struct Seen {
	std::vector<uint64_t> frames, passes, last;
};

// `presents` presents; the key is pressed after the presents in `presses_after`. As psm_device.mm and psm_dump.mm
// ask: passes while drawing (presents so far), then the picture, then AfterPresent.
Seen Run(int frames, int passes, uint64_t presents, std::vector<uint64_t> presses_after) {
	CapturePlan plan;
	plan.Configure(frames, passes);
	Seen     seen;
	uint32_t presses = 0;
	for (uint64_t p = 0; p < presents; p++) {
		if (plan.PassesDue(p)) seen.passes.push_back(p + 1); // the passes of the frame that becomes present p + 1
		const uint64_t done = p + 1;
		if (plan.FrameDue(done)) seen.frames.push_back(done);
		if (plan.LastFrame(done)) seen.last.push_back(done);
		for (const auto at: presses_after) presses += at == done ? 1 : 0;
		plan.AfterPresent(done, presses);
	}
	return seen;
}

std::vector<uint64_t> Range(uint64_t first, uint64_t last) {
	std::vector<uint64_t> r;
	for (uint64_t k = first; k <= last; k++) r.push_back(k);
	return r;
}

} // namespace

PSM_TEST(nothing_without_the_key) {
	const auto seen = Run(60, 2, 500, {});
	PSM_CHECK(seen.frames.empty() && seen.passes.empty() && seen.last.empty());
}

PSM_TEST(one_press_saves_the_next_frames_and_the_passes_of_the_first_two) {
	const auto seen = Run(60, 2, 500, {100});
	PSM_CHECK(seen.frames == Range(101, 160));
	PSM_CHECK((seen.passes == std::vector<uint64_t> {101, 102}));
	PSM_CHECK((seen.last == std::vector<uint64_t> {160}));
}

PSM_TEST(a_press_during_a_capture_starts_the_next_after_it) {
	const auto seen = Run(10, 2, 200, {50, 55});
	auto       want = Range(51, 60);
	for (const auto k: Range(61, 70)) want.push_back(k);
	PSM_CHECK(seen.frames == want);
	PSM_CHECK((seen.passes == std::vector<uint64_t> {51, 52, 61, 62}));
	PSM_CHECK((seen.last == std::vector<uint64_t> {60, 70}));
}

PSM_TEST(two_presses_far_apart_are_two_captures) {
	const auto seen = Run(5, 1, 300, {10, 200});
	auto       want = Range(11, 15);
	for (const auto k: Range(201, 205)) want.push_back(k);
	PSM_CHECK(seen.frames == want);
	PSM_CHECK((seen.passes == std::vector<uint64_t> {11, 201}));
}

PSM_TEST(passes_never_more_than_frames) {
	const auto seen = Run(3, 10, 100, {20});
	PSM_CHECK(seen.frames == Range(21, 23));
	PSM_CHECK(seen.passes == Range(21, 23));
}

PSM_TEST_MAIN()
