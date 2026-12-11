// psm_upscale_logic.h: a title's own FSR3 passes under dynamic resolution, frame after frame: MetalFX takes their place at every
// size from a third of the output up to all of it, and its history goes on. No GPU.
#include "graphics/psm/psm_upscale_logic.h"
#include "psm_test.h"

#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;
using Upscale::ImageClass;
using Upscale::UeAction;
using Upscale::UeImage;

namespace {

Upscale::UeSettings Words(std::map<std::string, std::string> words) {
	return Upscale::ParseUeSettings([&](const char* name) -> const char* {
		const auto it = words.find(name);
		return it == words.end() ? nullptr : it->second.c_str();
	});
}
Upscale::UeSettings Fsr30() {
	return Words({{"KYTY_METALFX", "temporal"}, {"KYTY_METALFX_UE", "fsr30"}, {"KYTY_METALFX_UE_ROLES", "color=a1:2,depth=a1:0,motion=a1:1:uv,output=b2:1,keep=a1"}});
}

// A game whose pictures are up to 1440x810, in textures of that size.
struct Game {
	Upscale::UeAdapter adapter;
	uint64_t           flip = 0;
	Upscale::UeJob     job;

	explicit Game(const Upscale::UeSettings& settings): adapter(settings) {}
	// The pass that makes the picture, in a frame drawn at this size.
	UeAction Frame(uint32_t w, uint32_t h) {
		const std::vector<UeImage> inputs {{1, 1440, 810, ImageClass::R32F}, {2, 1440, 810, ImageClass::RG16F}, {3, 1440, 810, ImageClass::HdrColor}};
		const std::vector<UeImage> outputs {{0, 0, 0, ImageClass::Other}, {7, 1440, 810, ImageClass::HdrColor}};
		MetalFx::Fsr3Frame f;
		f.in_w = w, f.in_h = h, f.max_w = f.out_w = 1440, f.max_h = f.out_h = 810;
		f.mv_scale[0] = 0.5f, f.mv_scale[1] = -0.5f;
		f.has_prev_jitter = false;
		f.word31 = static_cast<uint32_t>(++flip);
		PSM_CHECK(adapter.OnDispatch(0xa1, flip, &f, inputs, job) == UeAction::Run);
		other             = adapter.OnDispatch(0xc3, flip, &f, {}, job);
		const auto action = adapter.OnDispatch(0xb2, flip, &f, outputs, job);
		if (action == UeAction::Scale) {
			adapter.Done(flip, true);
		}
		return action;
	}
	UeAction other = UeAction::Run; // what became of the passes that nothing needs then
};

} // namespace

// A menu: the size is at its top in most frames, and a little under it in between.
PSM_TEST(a_size_that_reaches_the_outputs_is_still_metalfxs) {
	Game game(Fsr30());
	const uint32_t sizes[][2] = {{1440, 810}, {1440, 810}, {1419, 798}, {1440, 810}, {1436, 808}, {1440, 810}, {1280, 720}, {1440, 810}};
	for (int frame = 0; frame < 64; frame++) {
		const auto& size = sizes[frame % 8];
		PSM_CHECK(game.Frame(size[0], size[1]) == UeAction::Scale);
		PSM_CHECK(game.job.reset == (frame == 0)); // the history goes on
		PSM_CHECK(game.job.content && game.job.frame.in_w == size[0]);
		PSM_CHECK(game.other == (frame < 8 ? UeAction::Run : UeAction::Skip)); // and the title's filter stays away
	}
	PSM_CHECK(game.adapter.scaled == 64 && game.adapter.failed == 0);
}

PSM_TEST(what_is_no_upscale_stays_the_titles) {
	Game game(Fsr30());
	PSM_CHECK(game.Frame(1440, 811) == UeAction::Run && std::strcmp(game.adapter.last_failure, "no upscale") == 0); // larger than its output
	PSM_CHECK(game.Frame(479, 270) == UeAction::Run);  // less than a third
	PSM_CHECK(game.Frame(480, 270) == UeAction::Scale);
	Game narrow([] { auto s = Fsr30(); s.max_in_w = 1280; return s; }());
	PSM_CHECK(narrow.Frame(1281, 720) == UeAction::Run && narrow.Frame(1280, 720) == UeAction::Scale);
}

// MetalFX measures the exposure as in the normal version (metalfx.cpp): on, unless the word says 0.
PSM_TEST(auto_exposure_is_the_normal_versions) {
	PSM_CHECK(Words({}).auto_exposure);
	PSM_CHECK(Words({{"KYTY_METALFX", "temporal"}}).auto_exposure);
	PSM_CHECK(!Words({{"KYTY_METALFX_AUTO_EXPOSURE", "0"}}).auto_exposure);
	PSM_CHECK(Words({{"KYTY_METALFX_AUTO_EXPOSURE", "1"}}).auto_exposure);
}

PSM_TEST_MAIN()
