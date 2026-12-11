// psm_upscale_logic.h: a title's own upscale pass, frame after frame: what MetalFX does with it, when it starts again, and what
// the log says. No GPU.
#include "graphics/psm/psm_upscale_logic.h"
#include "psm_test.h"

#include <cstdint>

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;
using Upscale::TitleFrame;

namespace {

// The pass's constants of frame `number`.
TitleFrame Frame(uint32_t number, uint32_t in_w = 1280, uint32_t in_h = 720, uint32_t out_w = 2432, uint32_t out_h = 1368, bool cut = false,
                 bool motion = true) {
	uint32_t words[Upscale::TitleConstantBytes / 4] {};
	words[4] = out_w, words[5] = out_h, words[6] = in_w, words[7] = in_h, words[10] = cut ? 1u : 0u, words[11] = number, words[13] = motion ? 1u : 0u;
	return Upscale::ParseTitleFrame(words);
}
Upscale::TitleAction Decide(const TitleFrame& f, const char*& why) {
	return Upscale::DecideTitle(Upscale::TitleLayout::V1019, MetalFx::Mode::Temporal, false, f, true, 3, 1920, why);
}

} // namespace

PSM_TEST(a_camera_cut_starts_the_history_again) {
	Upscale::TitleHistory h;
	PSM_CHECK(h.Observe(Frame(10)));
	PSM_CHECK(!h.Observe(Frame(11)));
	PSM_CHECK(Frame(12, 1280, 720, 2432, 1368, true).cut && !Frame(12).cut);
	PSM_CHECK(h.Observe(Frame(12, 1280, 720, 2432, 1368, true))); // its number follows the last one's all the same
	PSM_CHECK(!h.Observe(Frame(13)));
}

// Frames that the title draws at another of its sizes are the title's own; MetalFX then starts again.
PSM_TEST(frames_of_another_size_are_the_titles_own) {
	Upscale::TitleHistory h;
	const char*           why = nullptr;
	PSM_CHECK(Decide(Frame(1), why) == Upscale::TitleAction::Scale && why == nullptr);
	(void)h.Observe(Frame(1));
	for (const auto& f : {Frame(2, 2432, 1368, 3840, 2160), Frame(3, 3840, 2160, 3840, 2160), Frame(4, 1280, 720, 1280, 720)}) {
		PSM_CHECK(Decide(f, why) == Upscale::TitleAction::Draw && why != nullptr);
		h.Reset(); // (as the renderer does)
	}
	PSM_CHECK(Decide(Frame(5), why) == Upscale::TitleAction::Scale);
	PSM_CHECK(h.Observe(Frame(5)));
	PSM_CHECK(!h.Observe(Frame(6)));
	PSM_CHECK(Decide(Frame(7, 1280, 720, 2432, 1368, false, false), why) == Upscale::TitleAction::Draw && why != nullptr); // no motion vectors
}

PSM_TEST(the_log_says_when_the_pass_changes) {
	Upscale::TitleChanges c;
	uint32_t              frames = 99, told = 0;
	PSM_CHECK(c.Observe(Frame(1), true, frames) && frames == 0);
	for (uint32_t n = 2; n <= 40; n++) told += c.Observe(Frame(n), true, frames) ? 1 : 0;
	PSM_EQ(told, 0u);
	PSM_CHECK(c.Observe(Frame(41, 2432, 1368, 3840, 2160), false, frames) && frames == 40);
	for (uint32_t n = 42; n <= 46; n++) told += c.Observe(Frame(n, 2432, 1368, 3840, 2160), false, frames) ? 1 : 0;
	PSM_EQ(told, 0u);
	PSM_CHECK(c.Observe(Frame(47), true, frames) && frames == 6);
	PSM_CHECK(c.Observe(Frame(48, 1280, 720, 2432, 1368, true), true, frames) && frames == 1); // a cut
	PSM_CHECK(c.Observe(Frame(49), true, frames));
	PSM_CHECK(c.Observe(Frame(50), false, frames)); // MetalFX could not
	for (uint32_t n = 51; n < 2000; n++) told += c.Observe(Frame(n), n % 2 == 0, frames) ? 1 : 0;
	PSM_EQ(told, Upscale::TitleChanges::Most - 6u);
}

PSM_TEST_MAIN()
