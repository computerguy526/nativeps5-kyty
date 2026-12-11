// psm-src: src/graphics/host_gpu/renderer/foliageLever.cpp
// psm-src: src/graphics/shader/shaderStaticKey.cpp
// psm-src: src/graphics/shader/recompiler/frontend/decode/ExportOps.cpp
// psm-src: src/graphics/shader/recompiler/frontend/decode/ImageOps.cpp
// psm-src: src/graphics/shader/recompiler/frontend/decode/MemoryOps.cpp
// psm-src: src/graphics/shader/recompiler/frontend/decode/ScalarAluOps.cpp
// psm-src: src/graphics/shader/recompiler/frontend/decode/ShaderDecoder.cpp
// psm-src: src/graphics/shader/recompiler/frontend/decode/VectorAluOps.cpp
// psm-flags: -Wno-invalid-offsetof -DFMT_HEADER_ONLY
// Plants that stand still by default (psm_plants.h), CPU only: the words, the rows of the titles' wind programs, and that
// none is missing: the captured ones (psm_plants_captured.inc), and with PSM_PLANTS_CODE=<title>=<file>[,...] every vertex
// program of a game's executable that looks like one (a local file: u64 hash, u32 words, u32 0, the words; repeated).

#include "graphics/psm/psm_foliage.h"
#include "graphics/psm/psm_plants.h"
#include "psm_test.h"

#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace Common {
void DbgExitIfHandler(const char* expr, const char*, int line) {
	std::fprintf(stderr, "exit if %s (%d)\n", expr, line);
	std::abort();
}
[[noreturn]] void DbgExitHandler(const char*, int, std::string_view) {
	throw std::runtime_error("not decoded");
}
[[noreturn]] void DbgNotImplementedHandler(const char*, const char*, int) {
	throw std::runtime_error("not decoded");
}
} // namespace Common

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;

namespace {

struct Environment {
	std::map<std::string, std::string> words;
	const Plants::Title*               Apply() {
		return Plants::Apply(
		    [&](const char* name) -> const char* {
			    const auto it = words.find(name);
			    return it == words.end() ? nullptr : it->second.c_str();
		    },
		    [&](const char* name, const char* value) { words[name] = value; });
	}
};

std::set<uint64_t> Programs(const char* title) {
	std::set<uint64_t> out;
	if (const auto* found = Plants::Of(title); found != nullptr) {
		for (const auto& group: found->groups) {
			out.insert(group.programs.begin(), group.programs.end());
		}
	}
	return out;
}

} // namespace

PSM_TEST(no_sway_is_the_default_of_these_titles) {
	for (const char* name: {"NPS5_TITLE_ID", "ASTROHYBRID_CACHE_TITLE_ID"}) {
		for (const char* title: {"PPSA21567", "PPSA01325"}) {
			Environment env;
			env.words[name] = title;
			const auto* found = env.Apply();
			PSM_CHECK(found != nullptr && std::strcmp(found->id, title) == 0);
			PSM_CHECK(env.words["KYTY_WIND_STEPS"] == "off");
			PSM_CHECK(env.words["KYTY_WIND_STEPS_KEY"] == "1" && env.words["KYTY_SCENE_KEYS"] == "1"); // Shift+4
			PSM_EQ(env.words.size(), size_t {4});
		}
	}
}

PSM_TEST(a_word_of_the_user_wins) {
	Environment env;
	env.words = {{"NPS5_TITLE_ID", "PPSA21567"}, {"KYTY_WIND_STEPS", "0"}, {"KYTY_SCENE_KEYS", "0"}};
	PSM_CHECK(env.Apply() != nullptr);
	PSM_CHECK(env.words["KYTY_WIND_STEPS"] == "0" && env.words["KYTY_SCENE_KEYS"] == "0");
}

PSM_TEST(other_titles_are_left_alone) {
	for (const char* title: {"PPSA34056", "PPSA2156", ""}) {
		Environment env;
		env.words["NPS5_TITLE_ID"] = title;
		PSM_CHECK(env.Apply() == nullptr && env.words.size() == 1);
	}
	Environment none;
	PSM_CHECK(none.Apply() == nullptr && none.words.empty());
}

PSM_TEST(every_captured_wind_program_has_a_row) {
	struct Captured {
		const char* title;
		uint64_t    program;
	};
	static constexpr Captured captured[] = {
#include "psm_plants_captured.inc"
	};
	for (const auto& c: captured) {
		if (!Programs(c.title).contains(c.program)) {
			std::fprintf(stderr, "%s: wind program %016llx has no row\n", c.title, static_cast<unsigned long long>(c.program));
			PSM_CHECK(false);
		}
	}
	PSM_EQ(std::size(captured), size_t {21});
}

// The table as a run has it: the profile's file (with its own rows of some of them) and the title's.
PSM_TEST(every_program_stands_still_in_every_pass) {
	const std::string path = std::string(std::getenv("TMPDIR") != nullptr ? std::getenv("TMPDIR") : "/tmp") + "/psm_plants_test.tsv";
	const auto*       astro = Plants::Of("PPSA21567");
	const auto        first = astro->groups[1].programs[0];
	char              both[200];
	std::snprintf(both, sizeof(both), "steps\t*\t%016llx\t-\t92\t80\nfast\t*\t%016llx\t-\tnostore", static_cast<unsigned long long>(first),
	              static_cast<unsigned long long>(first));
	std::ofstream(path) << both; // (no line end)
	setenv("KYTY_FOLIAGE_FILE", path.c_str(), 1);
	setenv("KYTY_FOLIAGE_START", "still=0,fast=1", 1);
	setenv("KYTY_WIND_STEPS", "off", 1);
	FoliageLever::SetDefaultRows(Plants::Rows(*astro) + Plants::Rows(*Plants::Of("PPSA01325")));
	FoliageLever::OnScene("");
	size_t programs = 0;
	for (const auto& title: Plants::Titles) {
		for (const auto& group: title.groups) {
			for (const auto program: group.programs) {
				programs++;
				for (const uint64_t pixel: {uint64_t {0}, uint64_t {0x1234}}) { // a depth pass, the G-buffer
					ShaderVertexInputInfo info;
					info.logical_stage = ShaderType::Vertex;
					ApplyFoliage(info, program, pixel);
					uint32_t found = 0;
					for (uint32_t i = 0; i < info.cb_pin_count; i++) {
						found |= info.cb_pin_offsets[i] == WindSteps::PinWord(group.count, 1) ? 1u : 0u;
						found |= info.cb_pin_offsets[i] == WindSteps::PinWord(group.factor, WindSteps::kFactorCode) ? 2u : 0u;
					}
					PSM_CHECK(info.cb_pin_count == 2 && found == 3);
					PSM_EQ(info.wind_ops, program == first ? FoliageLever::kOpNoStore : 0u);
				}
			}
		}
	}
	PSM_EQ(programs, size_t {70});
	// A list gets that state, and no other.
	const auto launch = FoliageLever::LaunchEffectsLoaded(first, 0, false);
	PSM_CHECK(launch.size() == 1 && launch[0] == FoliageLever::ForDraw(first, 0, false));
	PSM_CHECK(FoliageLever::LaunchEffectsLoaded(0x1234, 0, false).empty());
}

// The rule on made-up programs: a count and a factor of 16 products are a wind program, less are not.
PSM_TEST(the_rule) {
	const auto program = [](uint32_t products, bool count) {
		std::vector<uint32_t> c;
		const auto            load = [&](uint32_t sdst, uint32_t offset) {
            c.push_back(0xF4000000u | (8u << 18u) | (sdst << 6u) | (64u >> 1u));
            c.push_back((125u << 25u) | offset);
		};
		load(40, 60);
		load(41, 20);
		c.push_back(0x7E000000u | (1u << 17u) | ((count ? 5u : 1u) << 9u) | 40u); // v_cvt_f32_i32 or v_mov
		for (uint32_t i = 0; i < products; i++) {
			c.push_back((8u << 25u) | ((2u + i) << 17u) | (1u << 9u) | 41u); // v_mul
		}
		c.push_back(0xBF810000u);
		return c;
	};
	Plants::Wind wind;
	PSM_CHECK(Plants::FindWind(program(16, true), wind) && wind.count == 60 && wind.factor == 20);
	PSM_CHECK(!Plants::FindWind(program(15, true), wind));
	PSM_CHECK(!Plants::FindWind(program(16, false), wind));
}

PSM_TEST(every_wind_program_of_the_executable_has_a_row) {
	const char* files = std::getenv("PSM_PLANTS_CODE");
	if (files == nullptr) {
		PsmTest::Skipped() = true;
		return;
	}
	std::stringstream list(files);
	for (std::string one; std::getline(list, one, ',');) {
		const auto    at    = one.find('=');
		const auto    title = one.substr(0, at);
		const auto    rows  = Programs(title.c_str());
		std::ifstream in(one.substr(at + 1), std::ios::binary);
		size_t        programs = 0, winds = 0, undecoded = 0;
		for (;;) {
			uint64_t hash = 0;
			uint32_t size[2] {};
			if (!in.read(reinterpret_cast<char*>(&hash), 8) || !in.read(reinterpret_cast<char*>(size), 8)) {
				break;
			}
			std::vector<uint32_t> code(size[0]);
			in.read(reinterpret_cast<char*>(code.data()), std::streamsize(code.size() * 4));
			programs++;
			Plants::Wind wind;
			bool         found = false;
			try {
				found = Plants::FindWind(code, wind);
			} catch (const std::exception&) {
				undecoded++;
			}
			winds += found ? 1 : 0;
			if (found != rows.contains(hash)) {
				std::fprintf(stderr, "%s: %016llx %s (%u, %u)\n", title.c_str(), static_cast<unsigned long long>(hash),
				             found ? "sways and has no row" : "has a row and does not sway", wind.count, wind.factor);
				PSM_CHECK(false);
			}
		}
		std::fprintf(stderr, "%s: %zu vertex programs, %zu sway, %zu not decoded\n", title.c_str(), programs, winds, undecoded);
		PSM_EQ(winds, rows.size());
	}
}

PSM_TEST_MAIN()
