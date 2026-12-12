// psm-src: src/graphics/host_gpu/renderer/foliageLever.cpp
// psm-src: src/graphics/shader/shaderStaticKey.cpp
// psm-src: src/graphics/shader/recompiler/frontend/decode/ExportOps.cpp
// psm-src: src/graphics/shader/recompiler/frontend/decode/ImageOps.cpp
// psm-src: src/graphics/shader/recompiler/frontend/decode/MemoryOps.cpp
// psm-src: src/graphics/shader/recompiler/frontend/decode/ScalarAluOps.cpp
// psm-src: src/graphics/shader/recompiler/frontend/decode/ShaderDecoder.cpp
// psm-src: src/graphics/shader/recompiler/frontend/decode/VectorAluOps.cpp
// psm-flags: -Wno-invalid-offsetof -DFMT_HEADER_ONLY
// The wind detail (KYTY_WIND_STEPS) on psm's draws, CPU only, with a made-up table: the count a listed
// vertex program gets in its input info, next to the foliage lever's own effects.

#include "graphics/host_gpu/renderer/windSteps.h"
#include "graphics/psm/psm_foliage.h"
#include "psm_test.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string_view>

namespace Common { // (shaderStaticKey.cpp's checks)
void DbgExitIfHandler(const char* expr, const char*, int line) {
	std::fprintf(stderr, "exit if %s (%d)\n", expr, line);
	std::abort();
}
// (the feedback-store detector's decoder, psm_foliage.h)
[[noreturn]] void DbgExitHandler(const char*, int, std::string_view) {
	std::abort();
}
[[noreturn]] void DbgNotImplementedHandler(const char*, const char*, int) {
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
		std::ofstream(path) << "steps\t*\t1111\t-\t92\t100\n"
		                       "still\t*\t1111\t-\t196,200\n"
		                       "steps\t*\t2222\t-\t56\n"
		                       "fast\t*\t2222\t-\tnostore\n";
		setenv("KYTY_FOLIAGE_FILE", path.c_str(), 1);
		setenv("KYTY_FOLIAGE_START", "still=0,fast=1", 1);
		setenv("KYTY_WIND_STEPS", "off", 1);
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

// Both pins of the no-sway state, in the order of the key.
bool NoSway(const ShaderVertexInputInfo& info, uint32_t count, uint32_t factor) {
	uint32_t found = 0;
	for (uint32_t i = 0; i < info.cb_pin_count; i++) {
		found |= info.cb_pin_offsets[i] == WindSteps::PinWord(count, 1) ? 1u : 0u;
		found |= factor != 0 && info.cb_pin_offsets[i] == WindSteps::PinWord(factor, WindSteps::kFactorCode) ? 2u : 0u;
	}
	return found == (factor != 0 ? 3u : 1u);
}

PSM_TEST(a_listed_program_stands_still) {
	Start();
	const auto wind = Info(Wind);
	PSM_EQ(wind.cb_pin_count, 2u);
	PSM_CHECK(NoSway(wind, 92, 100));
	PSM_EQ(wind.wind_ops, 0u);
	const auto both = Info(Both); // its row names no factor: fewer steps only
	PSM_CHECK(both.cb_pin_count == 1 && NoSway(both, 56, 0));
	PSM_EQ(both.wind_ops, FoliageLever::kOpNoStore);
}

PSM_TEST(every_pass_gets_the_same) { // a depth prepass (no pixel program), a shadow, the G-buffer
	Start();
	std::vector<uint32_t> first;
	for (const uint64_t pixel: {uint64_t {0}, uint64_t {0x9999}, uint64_t {0x8888}}) {
		ShaderVertexInputInfo info;
		info.logical_stage = ShaderType::Vertex;
		ApplyFoliage(info, Wind, pixel);
		if (first.empty()) first = Key(info);
		PSM_CHECK(Key(info) == first);
	}
}

PSM_TEST(another_program_has_none_and_keeps_its_key) {
	Start();
	const auto other = Info(Other);
	PSM_CHECK(!WindSteps::HasPin(other));
	ShaderVertexInputInfo stock;
	stock.logical_stage = ShaderType::Vertex;
	PSM_CHECK(Key(other) == Key(stock) && Key(Info(Wind)) != Key(stock));
}

PSM_TEST(a_list_and_a_cache_give_it_back) {
	Start();
	ShaderVertexInputInfo again;
	again.logical_stage = ShaderType::Vertex;
	PSM_CHECK(ShaderRestoreFoliageWords(again, Key(Info(Wind))));
	PSM_CHECK(NoSway(again, 92, 100));
}

// The STILL key (the wind's time pinned) with it: all four pins of a program.
PSM_TEST(with_the_still_key) {
	Start();
	const auto  before = Key(Info(Wind));
	std::string a, b;
	FoliageLever::OnKey(a, b);
	const auto still = Info(Wind);
	PSM_EQ(still.cb_pin_count, 4u);
	PSM_CHECK(NoSway(still, 92, 100) && Key(still) != before);
	FoliageLever::OnKey(a, b);
	PSM_CHECK(Key(Info(Wind)) == before);
}

PSM_TEST_MAIN()
