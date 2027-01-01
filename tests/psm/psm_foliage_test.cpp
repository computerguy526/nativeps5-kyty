// psm-src: src/graphics/host_gpu/renderer/foliageLever.cpp
// psm-src: src/graphics/shader/shaderStaticKey.cpp
// psm-src: src/graphics/shader/recompiler/frontend/decode/ExportOps.cpp
// psm-src: src/graphics/shader/recompiler/frontend/decode/ImageOps.cpp
// psm-src: src/graphics/shader/recompiler/frontend/decode/MemoryOps.cpp
// psm-src: src/graphics/shader/recompiler/frontend/decode/ScalarAluOps.cpp
// psm-src: src/graphics/shader/recompiler/frontend/decode/ShaderDecoder.cpp
// psm-src: src/graphics/shader/recompiler/frontend/decode/VectorAluOps.cpp
// psm-flags: -Wno-invalid-offsetof -DFMT_HEADER_ONLY
// The foliage lever on psm's draws (psm_foliage.h), CPU only, with a made-up table: what a draw's
// vertex program gets, that everything else keeps its key, and a list's variants.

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

constexpr uint64_t Wind = 0x1111, WindFor = 0x2222, Pixel = 0x3333, Other = 0x4444;

// The launch state of the profile: no feedback store, wind on. (Read once by the lever.)
void Start() {
	static const bool done = [] {
		const auto path = std::filesystem::temp_directory_path() / "psm_foliage_test.tsv";
		std::ofstream(path) << "still\t*\t1111\t-\t196,200\n"
		                       "fast\t*\t1111\t-\tnostore\n"
		                       "fast\t*\t2222\t3333\tnostore,1w=0x\n";
		setenv("KYTY_FOLIAGE_FILE", path.c_str(), 1);
		setenv("KYTY_FOLIAGE_START", "still=0,fast=1", 1);
		return true;
	}();
	(void)done;
}

ShaderVertexInputInfo Info(ShaderType stage = ShaderType::Vertex) {
	ShaderVertexInputInfo info;
	info.logical_stage = stage;
	return info;
}

std::vector<uint32_t> Key(uint64_t vertex, uint64_t pixel, ShaderType stage = ShaderType::Vertex) {
	auto info = Info(stage);
	ApplyFoliage(info, vertex, pixel);
	std::vector<uint32_t> key;
	BuildStageStaticKey(info, key);
	return key;
}

} // namespace

PSM_TEST(a_draw_gets_the_launch_state) {
	Start();
	const auto stock = Key(Other, Pixel);
	PSM_CHECK(Key(Wind, Pixel) == stock); // (the lever publishes at the first flip)
	FoliageLever::OnScene("");
	auto info = Info();
	ApplyFoliage(info, Wind, Pixel);
	PSM_CHECK(info.wind_ops == FoliageLever::kOpNoStore && info.cb_pin_count == 0);
	const auto wind = Key(Wind, Pixel);
	PSM_CHECK(wind.size() == stock.size() + 1);
	PSM_CHECK(Key(Wind, 0) == wind); // a depth-only draw too
	// What a program cache or a list replays of it.
	auto again = Info();
	PSM_CHECK(ShaderRestoreFoliageWords(again, wind) && again.wind_ops == info.wind_ops);
}

PSM_TEST(other_draws_keep_their_programs) {
	Start();
	FoliageLever::OnScene("");
	const auto stock = Key(Other, Pixel);
	PSM_CHECK(Key(WindFor, Other) == stock && Key(WindFor, 0) == stock); // its row names a pixel program
	PSM_CHECK(Key(WindFor, Pixel) == Key(Wind, Pixel));
	for (const auto stage: {ShaderType::Mesh, ShaderType::Local}) {
		PSM_CHECK(Key(Wind, Pixel, stage) == Key(Other, Pixel, stage));
	}
}

PSM_TEST(an_effect_leaves_nothing_of_the_last_one) {
	FoliageLever::Effect effect;
	effect.pins      = {2, {196, 200}, 7};
	effect.ops       = FoliageLever::kOpNoStore | FoliageLever::kOpAlias;
	effect.alias     = {1, {7}, {1}};
	auto info        = Info();
	ApplyFoliageEffect(info, effect);
	PSM_CHECK(info.cb_pin_count == 2 && info.cb_pin_offsets[1] == 200 && info.cb_pin_value == 7);
	PSM_CHECK(info.wind_alias_count == 1 && info.wind_alias_dst[0] == 7 && info.wind_alias_src[0] == 1);
	ApplyFoliageEffect(info, {});
	std::vector<uint32_t> key, stock;
	BuildStageStaticKey(info, key);
	BuildStageStaticKey(Info(), stock);
	PSM_CHECK(key == stock && info.cb_pin_offsets[1] == 0 && info.wind_alias_dst[0] == 0);
}

// A list: one wind pipeline and one other; stand-ins of PipelineList::File / Resolved.
struct TestSource {
	bool                  vertex = true;
	uint64_t              hash   = 0;
	std::vector<uint32_t> static_state;
	std::vector<uint8_t>  input_info;
};
struct TestList {
	struct Shader {
		std::vector<uint32_t> static_state;
	};
	struct Permutation {
		uint32_t shader = 0;
	};
	struct Stage {
		uint32_t permutation = 0;
	};
	struct Pipeline {
		std::vector<Stage> stages;
	};
	std::vector<Shader>      shaders;
	std::vector<Permutation> permutations;
	std::vector<Pipeline>    pipelines;
};
struct TestResolved {
	struct Entry {
		uint32_t source = 0;
	};
	std::vector<TestSource> sources;
	std::vector<bool>       usable, pending;
	std::vector<uint64_t>   offsets, back_offsets;
	std::vector<Entry>      entries;
	std::vector<uint32_t>   entry_permutation, permutation_entry;
};

PSM_TEST(a_list_gets_the_launch_state) {
	Start();
	TestList     list;
	TestResolved resolved;
	const auto   info = Info();
	for (const auto& [vertex, hash]: {std::pair {true, Wind}, {true, Other}, {false, Pixel}}) {
		TestSource s;
		s.vertex = vertex;
		s.hash   = hash;
		s.input_info.resize(ShaderStoredInputInfoSize<ShaderVertexInputInfo>());
		std::memcpy(s.input_info.data(), static_cast<const void*>(&info), s.input_info.size());
		if (vertex) BuildStageStaticKey(info, s.static_state);
		const auto n = static_cast<uint32_t>(resolved.sources.size());
		list.shaders.push_back({s.static_state});
		list.permutations.push_back({n});
		resolved.sources.push_back(std::move(s));
		resolved.usable.push_back(true);
		resolved.entries.push_back({n});
		resolved.entry_permutation.push_back(n);
		resolved.permutation_entry.push_back(n);
	}
	list.pipelines = {{{{0}, {2}}}, {{{1}, {2}}}};
	const auto stats = ExpandFoliageList<TestSource>(
	    list, resolved, [](const TestSource& s) { return s.vertex; },
	    [](const TestSource& s) { return !s.vertex; });
	PSM_CHECK(stats.pipelines_seen == 1 && stats.pipelines_added == 1 && list.pipelines.size() == 3);
	bool launch = false;
	FoliageLever::OnScene("");
	const auto wind = Key(Wind, Pixel);
	for (size_t i = 2; i < list.pipelines.size(); i++) {
		const auto p = list.pipelines[i].stages[0].permutation;
		const auto s = resolved.entries[resolved.permutation_entry[p]].source;
		PSM_CHECK(resolved.sources[s].hash == Wind && list.pipelines[i].stages[1].permutation == 2);
		PSM_CHECK(list.shaders[s].static_state == resolved.sources[s].static_state);
		launch |= resolved.sources[s].static_state == wind;
	}
	PSM_CHECK(launch); // the program a draw asks for
}

PSM_TEST(the_keys_switch_it) {
	Start();
	FoliageLever::OnScene("");
	const auto  stock = Key(Other, Pixel);
	std::string a, b;
	FoliageLever::OnKey(a, b); // still
	auto info = Info();
	ApplyFoliage(info, Wind, Pixel);
	PSM_CHECK(info.cb_pin_count == 2 && info.wind_ops == FoliageLever::kOpNoStore);
	FoliageLever::OnKey(a, b);
	FoliageLever::OnFastKey(a, b); // 1 -> 2
	FoliageLever::OnFastKey(a, b); // 2 -> off
	PSM_CHECK(Key(Wind, Pixel) == stock);
	FoliageLever::OnFastKey(a, b); // off -> 1
	PSM_CHECK(Key(Wind, Pixel) != stock);
}

PSM_TEST_MAIN()
