#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_PLANTS_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_PLANTS_H_

// psm: plants stand still by default, in every level of the titles below (no words needed): the wind
// does not sway them, they still bend when something pushes them, and the wind's part of their vertex
// programs is left out. It is the foliage lever's no-sway state (host_gpu/renderer/foliageLever.h, `steps`
// rows): the rows of the title's wind programs are added to its table, and these words are set where
// the environment says nothing:
//   KYTY_WIND_STEPS=off      (0: the game's own sway)
//   KYTY_WIND_STEPS_KEY=1, KYTY_SCENE_KEYS=1: Shift+4 switches it (Shift+7 / Shift+8 as before)
//
// The rows are every vertex program of the title's executable that bends a plant (FindWind; checked by
// tests/psm/psm_plants_test.cpp), for prepass, shadow and G-buffer alike, so all passes put a plant in
// the same place. A program that looks like one and has no row is named in the log when it is first
// translated ("plants: ...").

#include "graphics/host_gpu/renderer/windSteps.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <string>
#include <utility>

namespace Libs::Graphics::Psm::Plants {

// Programs that keep the number of steps they bend a branch in and the wind's strength at these byte
// offsets of a constant buffer.
struct Group {
	uint32_t                  count  = 0;
	uint32_t                  factor = 0;
	std::span<const uint64_t> programs;
};
struct Title {
	const char*            id = nullptr;
	std::span<const Group> groups;
};

inline constexpr uint64_t Astro56[] = {
    0x25fde1808610e1d1ull, 0x7430aed9bfb83425ull, 0x977341379220c149ull, 0xb4a79c58f4dca2f8ull,
};
inline constexpr uint64_t Astro92[] = {
    0x02a7b585424acbceull, 0x02d3a2a20b20f497ull, 0x0434b84744af35fdull, 0x0cc6bfd977a41c9full,
    0x10ccb6db19b23242ull, 0x1366a5a25569e651ull, 0x16d327bf8a9fa8f7ull, 0x335437d689963202ull,
    0x3a12b9a535b6126aull, 0x3f4ade30dbfc6e0eull, 0x4f22f999a876bb89ull, 0x5107394443bd7e8aull,
    0x54c6592a0c317265ull, 0x56e815e3e50fb3d0ull, 0x5c11550e985179f9ull, 0x5d19bd625018ebcbull,
    0x645af3d9979cc702ull, 0x675c48355a9ded25ull, 0x67e85597375300ceull, 0x6be99bcc20b865eeull,
    0x6c91cb5083103bc1ull, 0x726af89a0bd907cfull, 0x7c5921c705e23c93ull, 0x8014e1fb3fc9b872ull,
    0x8333117ace4082ceull, 0x8521fc28108ecc1dull, 0x8abb56912b8288daull, 0x8ea215b7a849c9a9ull,
    0x91201b4066b2954eull, 0x92d274bbade9fe0aull, 0x99fc7a068726c9b6ull, 0x9a9ef8365040f4d7ull,
    0xa2f418eb623b22bfull, 0xa93d2973527d02e9ull, 0xb9b8ac8b7d2c3956ull, 0xbae9b280916a8598ull,
    0xbbae5f950ef2df8eull, 0xbdced4877bc49b0bull, 0xc2a6b8e28f52cbbfull, 0xc82b4f066f235615ull,
    0xd03c46f15e62eb35ull, 0xd3ae8473533c1488ull, 0xda1eb600927a5d42ull, 0xdc05b1133cc9eba8ull,
    0xe4435856abb12773ull, 0xe5fb40c9ce02d593ull, 0xe6d11bb2d0c59a4aull, 0xeff78c3b836763edull,
    0xf5d5a9a4fc56cad1ull, 0xfa8a625737826062ull,
};
inline constexpr uint64_t Playroom56[] = {
    0x09e09fe6eba8d202ull, 0x2b272d97068a1c66ull, 0xa030010563f62c8aull, 0xd98e529c802f20ffull,
};
inline constexpr uint64_t Playroom152[] = {
    0x007251c914d0b314ull, 0x13efd33e80fabf40ull, 0x31ac17fc805caf62ull, 0x4233430b115d2b66ull,
    0x513ce10ad2fd0807ull, 0x5f47a54a2241fb02ull, 0x6d8b3171fd93748eull, 0x7e433afe63f6aec5ull,
    0xaafffc7cb792d123ull, 0xc8933de51741d33eull, 0xc93f52be3cbb0535ull, 0xf41271c9389a55f9ull,
};
inline constexpr Group AstroGroups[] = {{56, 48, Astro56}, {92, 80, Astro92}};
inline constexpr Group PlayroomGroups[] = {{56, 48, Playroom56}, {152, 144, Playroom152}};
inline constexpr Title Titles[] = {{"PPSA21567", AstroGroups}, {"PPSA01325", PlayroomGroups}};

[[nodiscard]] inline const Title* Of(const char* id) {
	for (const auto& title: Titles) {
		if (id != nullptr && std::strcmp(id, title.id) == 0) {
			return &title;
		}
	}
	return nullptr;
}

// The foliage lever's rows of a title.
[[nodiscard]] inline std::string Rows(const Title& title) {
	std::string out;
	for (const auto& group: title.groups) {
		for (const auto program: group.programs) {
			char line[64];
			std::snprintf(line, sizeof(line), "steps\t*\t%016llx\t-\t%u\t%u\n",
			              static_cast<unsigned long long>(program), group.count, group.factor);
			out += line;
		}
	}
	return out;
}

// The title whose plants stand still, after its words are set. get(name): the environment's text or
// null; set(name, value).
template <typename Get, typename Set>
const Title* Apply(Get&& get, Set&& set) {
	const auto  is_set = [](const char* text) { return text != nullptr && *text != 0; };
	const char* id     = get("NPS5_TITLE_ID");
	const auto* title  = Of(is_set(id) ? id : get("ASTROHYBRID_CACHE_TITLE_ID"));
	if (title == nullptr) {
		return nullptr;
	}
	constexpr std::pair<const char*, const char*> words[] = {
	    {"KYTY_WIND_STEPS", "off"}, {"KYTY_WIND_STEPS_KEY", "1"}, {"KYTY_SCENE_KEYS", "1"}};
	for (const auto& [name, value]: words) {
		if (!is_set(get(name))) {
			set(name, value);
		}
	}
	return title;
}

// Whether a vertex program bends a plant in the wind: one constant that it only uses as a count of
// steps, and one that at least 16 products scale.
struct Wind {
	uint32_t count = 0, factor = 0;
};
[[nodiscard]] inline bool FindWind(std::span<const uint32_t> code, Wind& wind) {
	using namespace WindSteps::Detail;
	constexpr size_t                   MinReaders = 16;
	ShaderRecompiler::Decoder::Program program;
	DecodeProgram(code, program);
	const auto& insts  = program.instructions;
	uint32_t    counts = 0, factors = 0;
	for (size_t i = 0; i < insts.size(); i++) {
		const auto offset = static_cast<uint32_t>(insts[i].offset);
		if (!LoadsDword(insts[i], offset)) {
			continue;
		}
		if (LoadsCount(insts, i)) {
			wind.count = offset;
			counts++;
		} else if (FactorReaders(insts, i).size() >= MinReaders) {
			wind.factor = offset;
			factors++;
		}
	}
	return counts == 1 && factors == 1;
}

// The title whose plants stand still (none: nullptr), once the words are set.
inline const char* g_title = nullptr;

// A vertex program that was just translated: a wind program of that title without a row.
inline void NoteTranslated(uint64_t hash, std::span<const uint32_t> code) {
	constexpr size_t MinWords = 1000; // (the smallest has 2,000)
	if (g_title == nullptr || code.size() < MinWords) {
		return;
	}
	for (const auto& group: Of(g_title)->groups) {
		for (const auto program: group.programs) {
			if (program == hash) {
				return;
			}
		}
	}
	if (Wind wind; FindWind(code, wind)) {
		std::fprintf(stderr, "[psm] plants: vertex program %016llx sways and has no row (steps %u, wind %u)\n",
		             static_cast<unsigned long long>(hash), wind.count, wind.factor);
	}
}

} // namespace Libs::Graphics::Psm::Plants

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_PLANTS_H_
