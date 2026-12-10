// psm-src: src/graphics/host_gpu/renderer/foliageLever.cpp
// psm-src: src/graphics/shader/shaderStaticKey.cpp
// psm-flags: -Wno-invalid-offsetof
// The wind detail (KYTY_WIND_STEPS) on psm's draws, CPU only, with a made-up table: the count a listed
// vertex program gets in its input info, next to the foliage lever's own effects.

#include "graphics/host_gpu/renderer/windSteps.h"
#include "graphics/psm/psm_foliage.h"
#include "psm_test.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace Common { // (shaderStaticKey.cpp's checks)
void DbgExitIfHandler(const char* expr, const char*, int line) {
	std::fprintf(stderr, "exit if %s (%d)\n", expr, line);
	std::abort();
}
} // namespace Common

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;

namespace {

constexpr uint64_t Wind = 0x1111, Both = 0x2222, Other = 0x3333;

void Start() {
	static const bool done = [] {
		const auto path = std::filesystem::temp_directory_path() / "psm_wind_test.tsv";
		std::ofstream(path) << "steps\t*\t1111\t-\t92\n"
		                       "still\t*\t1111\t-\t196,200\n"
		                       "steps\t*\t2222\t-\t56\n"
		                       "fast\t*\t2222\t-\tnostore\n";
		setenv("KYTY_FOLIAGE_FILE", path.c_str(), 1);
		setenv("KYTY_FOLIAGE_START", "still=0,fast=1", 1);
		setenv("KYTY_WIND_STEPS", "2", 1);
		return true;
	}();
	(void)done;
	FoliageLever::OnScene("");
}

ShaderVertexInputInfo Info(uint64_t vertex) {
	ShaderVertexInputInfo info;
	info.logical_stage = ShaderType::Vertex;
	ApplyFoliage(info, vertex, 0);
	return info;
}
std::vector<uint32_t> Key(const ShaderVertexInputInfo& info) {
	std::vector<uint32_t> key;
	BuildStageStaticKey(info, key);
	return key;
}

} // namespace

PSM_TEST(a_listed_program_gets_the_count) {
	Start();
	const auto wind = Info(Wind);
	PSM_EQ(wind.cb_pin_count, 1u);
	PSM_EQ(WindSteps::PinOf(wind), WindSteps::PinWord(92, 2));
	PSM_EQ(wind.wind_ops, 0u);
	const auto both = Info(Both);
	PSM_EQ(WindSteps::PinOf(both), WindSteps::PinWord(56, 2));
	PSM_EQ(both.wind_ops, FoliageLever::kOpNoStore);
}

PSM_TEST(another_program_has_none_and_keeps_its_key) {
	Start();
	const auto other = Info(Other);
	PSM_EQ(WindSteps::PinOf(other), 0u);
	ShaderVertexInputInfo stock;
	stock.logical_stage = ShaderType::Vertex;
	PSM_CHECK(Key(other) == Key(stock) && Key(Info(Wind)) != Key(stock));
}

PSM_TEST(a_list_and_a_cache_give_it_back) {
	Start();
	ShaderVertexInputInfo again;
	again.logical_stage = ShaderType::Vertex;
	PSM_CHECK(ShaderRestoreFoliageWords(again, Key(Info(Wind))));
	PSM_EQ(WindSteps::PinOf(again), WindSteps::PinWord(92, 2));
}

// No sway (the STILL key) and fewer steps together: the cheapest plants.
PSM_TEST(no_sway_keeps_the_count) {
	Start();
	const auto  swaying = Key(Info(Wind));
	std::string a, b;
	FoliageLever::OnKey(a, b);
	const auto still = Info(Wind);
	PSM_EQ(still.cb_pin_count, 3u);
	PSM_EQ(WindSteps::PinOf(still), WindSteps::PinWord(92, 2));
	uint32_t plain = 0;
	for (uint32_t i = 0; i < still.cb_pin_count; i++) {
		plain += still.cb_pin_offsets[i] == 196 || still.cb_pin_offsets[i] == 200 ? 1u : 0u;
	}
	PSM_EQ(plain, 2u); // the wind's time, this frame's and the last one's
	PSM_CHECK(Key(still) != swaying);
	FoliageLever::OnKey(a, b);
	PSM_CHECK(Key(Info(Wind)) == swaying);
}

PSM_TEST_MAIN()
