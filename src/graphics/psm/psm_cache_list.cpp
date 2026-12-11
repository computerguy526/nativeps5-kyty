// psmetal: KYPLST1 lists -> journal records (psm_cache_list.h).

#include "graphics/psm/psm_cache_list.h"

#include "graphics/host_gpu/renderer/pipeline/liveKeyDiag.h"
#include "graphics/psm/psm_cache_state.h"

#include <string>
#include <unordered_map>

namespace Libs::Graphics::Psm::Cache {

uint32_t ColorFormatOf(uint32_t vk) {
	static const std::unordered_map<uint32_t, uint32_t> formats {
	    {9, 10},    {10, 12},   {13, 13},   {14, 14},   // R8 unorm, snorm, uint, sint
	    {16, 30},   {17, 32},   {20, 33},   {21, 34},   // RG8
	    {37, 70},   {38, 72},   {41, 73},   {42, 74},   {43, 71}, // RGBA8, srgb
	    {44, 80},   {50, 81},   // BGRA8, srgb
	    {58, 94},   {64, 90},   {68, 91},   // BGR10A2, RGB10A2, uint
	    {70, 20},   {71, 22},   {74, 23},   {75, 24},   {76, 25},   // R16
	    {77, 60},   {78, 62},   {81, 63},   {82, 64},   {83, 65},   // RG16
	    {91, 110},  {92, 112},  {95, 113},  {96, 114},  {97, 115},  // RGBA16
	    {98, 53},   {99, 54},   {100, 55},  // R32
	    {101, 103}, {102, 104}, {103, 105}, // RG32
	    {107, 123}, {108, 124}, {109, 125}, // RGBA32
	    {122, 92},  {123, 93},  // RG11B10, RGB9E5
	};
	const auto it = formats.find(vk);
	return it != formats.end() ? it->second : 0;
}

uint32_t VertexFormatOf(uint32_t vk) {
	// A scaled format is its integer twin (Metal converts for a float attribute).
	static const std::unordered_map<uint32_t, uint32_t> formats {
	    {9, 47},  {10, 48}, {11, 45}, {12, 46}, {13, 45}, {14, 46}, // R8 unorm, snorm, uscaled, sscaled, uint, sint
	    {16, 7},  {17, 10}, {18, 1},  {19, 4},  {20, 1},  {21, 4},  // RG8
	    {23, 8},  {24, 11}, {25, 2},  {26, 5},  {27, 2},  {28, 5},  // RGB8
	    {37, 9},  {38, 12}, {39, 3},  {40, 6},  {41, 3},  {42, 6},  // RGBA8
	    {44, 42}, // BGRA8
	    {64, 41}, {65, 40}, // RGB10A2
	    {70, 51}, {71, 52}, {72, 49}, {73, 50}, {74, 49}, {75, 50}, {76, 53}, // R16
	    {77, 19}, {78, 22}, {79, 13}, {80, 16}, {81, 13}, {82, 16}, {83, 25}, // RG16
	    {84, 20}, {85, 23}, {86, 14}, {87, 17}, {88, 14}, {89, 17}, {90, 26}, // RGB16
	    {91, 21}, {92, 24}, {93, 15}, {94, 18}, {95, 15}, {96, 18}, {97, 27}, // RGBA16
	    {98, 36}, {99, 32}, {100, 28}, {101, 37}, {102, 33}, {103, 29}, // R32, RG32
	    {104, 38}, {105, 34}, {106, 30}, {107, 39}, {108, 35}, {109, 31}, // RGB32, RGBA32
	    {122, 54}, {123, 55},
	};
	const auto it = formats.find(vk);
	return it != formats.end() ? it->second : 0;
}

uint8_t BlendFactorOf(uint32_t vk) {
	// VkBlendFactor 0..18 -> MTLBlendFactor
	static constexpr uint8_t factors[] {0, 1, 2, 3, 6, 7, 4, 5, 8, 9, 11, 12, 13, 14, 10, 15, 16, 17, 18};
	return vk < std::size(factors) ? factors[vk] : 0;
}

StateResult StateFromVulkan(std::span<const uint32_t> words, uint32_t snapshot_words, PipelineKey& out) {
	out = PipelineKey {};
	std::unordered_map<std::string, uint32_t> fields;
	for (const auto& f: LiveKeyDiag::Describe(words, snapshot_words)) {
		fields.emplace(f.name, f.value);
	}
	if (!fields.contains("basePipelineIndex")) {
		return StateResult::Bad; // (unnamed words: not a snapshot)
	}
	const auto get = [&](const std::string& name) {
		const auto it = fields.find(name);
		return it != fields.end() ? it->second : 0u;
	};
	const auto at = [](const char* base, uint32_t i, const char* field) {
		return std::string(base) + "[" + std::to_string(i) + "]" + field;
	};
	bool fragment = false, rects = false;
	for (uint32_t i = 0; i < get("stage.count"); i++) {
		const auto stage = get(at("stage", i, ".stage"));
		fragment |= stage == 0x10u;
		rects |= stage == 0x02u || stage == 0x04u;
	}
	out.fragment_key = fragment ? 1 : 0;
	out.mesh         = get("mesh") != 0 ? 1 : 0;
	out.samples      = static_cast<uint8_t>(std::max(get("multisample.samples"), 1u));
	out.alpha_to_coverage = get("multisample.alphaToCoverage") != 0 ? 1 : 0;
	switch (get("topology")) { // VkPrimitiveTopology -> MTLPrimitiveTopologyClass
		case 0: out.topology = 1; break;
		case 1:
		case 2: out.topology = 2; break;
		default: out.topology = 3; break; // (a patch list: rectangles)
	}
	(void)rects;
	for (uint32_t i = 0; i < get("color.count") && i < 8; i++) {
		const auto vk = get(at("color", i, ".format"));
		if (vk == 0) {
			continue;
		}
		out.color_format[i] = ColorFormatOf(vk);
		if (out.color_format[i] == 0) {
			return StateResult::UnknownFormat;
		}
		auto&      b    = out.blend[i];
		const auto mask = get(at("blend", i, ".writeMask")); // R 1, G 2, B 4, A 8 -> R 8, G 4, B 2, A 1
		b.write_mask    = static_cast<uint8_t>((mask & 1u) << 3u | (mask & 2u) << 1u | (mask & 4u) >> 1u | (mask & 8u) >> 3u);
		b.enable        = get(at("blend", i, ".enable")) != 0 && !FormatIsInteger(out.color_format[i]) ? 1 : 0;
		b.src           = BlendFactorOf(get(at("blend", i, ".srcColor")));
		b.dst           = BlendFactorOf(get(at("blend", i, ".dstColor")));
		b.op            = static_cast<uint8_t>(get(at("blend", i, ".colorOp"))); // the same numbers
		b.asrc          = BlendFactorOf(get(at("blend", i, ".srcAlpha")));
		b.adst          = BlendFactorOf(get(at("blend", i, ".dstAlpha")));
		b.aop           = static_cast<uint8_t>(get(at("blend", i, ".alphaOp")));
	}
	// Depth and stencil are separate textures here.
	switch (get("depthFormat")) {
		case 0: break;
		case 124:
		case 128: out.depth_format = 250; break; // 16 bits
		default: out.depth_format = 252; break;  // 32-bit float
	}
	out.stencil_format = get("stencilFormat") != 0 ? 253 : 0;
	for (uint32_t i = 0; i < get("vertex.bindings"); i++) {
		const auto binding = get(at("vertex.binding", i, ".binding"));
		if (binding >= PipelineKey::MaxVertexBuffers) {
			return StateResult::Bad;
		}
		auto& buffer  = out.buffers[binding];
		buffer.used   = 1;
		buffer.stride = static_cast<uint16_t>(get(at("vertex.binding", i, ".stride")));
		buffer.step   = buffer.stride == 0 ? 0 : get(at("vertex.binding", i, ".inputRate")) != 0 ? 2 : 1;
	}
	for (uint32_t i = 0; i < get("vertex.attributes"); i++) {
		const auto location = get(at("vertex.attribute", i, ".location"));
		const auto binding  = get(at("vertex.attribute", i, ".binding"));
		const auto format   = VertexFormatOf(get(at("vertex.attribute", i, ".format")));
		if (location >= PipelineKey::MaxAttributes || binding >= PipelineKey::MaxVertexBuffers) {
			return StateResult::Bad;
		}
		if (format == 0) {
			return StateResult::UnknownFormat;
		}
		out.attributes[location] = {static_cast<uint16_t>(get(at("vertex.attribute", i, ".offset"))),
		                            static_cast<uint8_t>(format), static_cast<uint8_t>(binding)};
	}
	SettleVertexInput(out, UINT32_MAX);
	out = NormalizeKey(out);
	return StateResult::Ok;
}

void FromPipelineList(const PipelineList::File& list, Records& out, ListStats& stats) {
	const auto shader_of = [&](uint32_t permutation, bool rects) {
		const auto&  p = list.permutations[permutation];
		const auto&  s = list.shaders[p.shader];
		ShaderRecord r;
		r.guest = GuestShader(s.stage, s.hash, s.user_data_count, s.code_size, s.wave_size, s.user_data_base,
		                      p.push_data_cursor, s.static_state, p.specialization);
		r.program = s.hash;
		r.stage   = s.stage;
		r.variant = rects ? VariantRectList : VariantNone;
		return r;
	};
	const auto usable = [&](uint32_t permutation) {
		return permutation < list.permutations.size() && list.permutations[permutation].shader < list.shaders.size();
	};
	stats.permutations += list.permutations.size();
	for (const auto& p: list.pipelines) {
		const auto number = stats.pipelines++;
		uint32_t vertex = UINT32_MAX, fragment = UINT32_MAX;
		bool     rects = false;
		const char* why = p.stages.empty() ? "no stages" : nullptr;
		for (const auto& stage: p.stages) {
			if (PipelineList::IsGeneratedStage(stage)) {
				rects = true;
				continue;
			}
			if (!usable(stage.permutation)) {
				why = "a stage that is not in the list";
				break;
			}
			const auto type = static_cast<ShaderType>(list.shaders[list.permutations[stage.permutation].shader].stage);
			if (type == ShaderType::Pixel) {
				fragment = stage.permutation;
			} else if (vertex == UINT32_MAX) {
				vertex = stage.permutation;
			} else {
				why = "guest tessellation"; // (not drawn by this renderer yet)
			}
		}
		if (why == nullptr && vertex == UINT32_MAX) {
			why = "no vertex stage";
		}
		PipelineKey key;
		if (why != nullptr) {
			stats.unresolved++;
		} else if (const auto result = StateFromVulkan(p.words, p.snapshot_words, key); result != StateResult::Ok) {
			(result == StateResult::Bad ? stats.bad_state : stats.unknown_format)++;
			why = result == StateResult::Bad ? "its state cannot be read" : "a format without a Metal one";
		}
		if (why != nullptr) {
			stats.left_out.push_back("pipeline " + std::to_string(number) + ": " + why);
			continue;
		}
		const auto     vs = shader_of(vertex, rects);
		PipelineRecord record;
		record.vertex = vs.Key();
		stats.shaders += out.Add(vs) ? 1 : 0;
		if (fragment != UINT32_MAX) {
			const auto ps   = shader_of(fragment, false);
			record.fragment = ps.Key();
			stats.shaders += out.Add(ps) ? 1 : 0;
		}
		record.state = EncodeState(key);
		stats.rect_lists += rects ? 1 : 0;
		if (out.Add(record)) {
			stats.converted++;
		} else {
			stats.merged++;
		}
		for (const auto level: p.levels) {
			if (level < list.levels.size()) {
				auto& levels = out.usage[record.Key()].levels;
				if (std::find(levels.begin(), levels.end(), list.levels[level]) == levels.end()) {
					levels.push_back(list.levels[level]);
				}
			}
		}
	}
	// Kernels, and stages no pipeline of the list names.
	for (uint32_t i = 0; i < list.permutations.size(); i++) {
		if (usable(i)) {
			stats.shaders += out.Add(shader_of(i, false)) ? 1 : 0;
		}
	}
}

} // namespace Libs::Graphics::Psm::Cache
