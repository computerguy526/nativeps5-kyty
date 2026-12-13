// psmetal: KYPLST1 lists -> journal records (psm_cache_list.h).

#include "graphics/psm/psm_cache_list.h"

#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/host_gpu/renderer/pipeline/liveKeyDiag.h"
#include "graphics/psm/psm_cache_state.h"
#include "graphics/shader/shader.h"
#include "graphics/shader/shaderCompiler.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>

namespace Libs::Graphics::Psm::Cache {

uint32_t ColorFormatOf(uint32_t vk) {
	static const std::unordered_map<uint32_t, uint32_t> formats {
	    {9, 10},    {10, 12},   {13, 13},   {14, 14},   // R8 unorm, snorm, uint, sint
	    {16, 30},   {17, 32},   {20, 33},   {21, 34},   // RG8
	    {37, 70},   {38, 72},   {41, 73},   {42, 74},   {43, 71}, // RGBA8, srgb
	    {44, 70},   {45, 72},   {50, 71},   // BGRA8, snorm, srgb: RGBA8 here (psm_format.h), see MatchDraws
	    {58, 90},   {64, 90},   {68, 91},   // BGR10A2 (as RGB10A2), RGB10A2, uint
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

namespace {

using Fields = std::unordered_map<std::string, uint32_t>;
Fields FieldsOf(std::span<const uint32_t> words, uint32_t snapshot_words) {
	Fields fields;
	for (const auto& f: LiveKeyDiag::Describe(words, snapshot_words)) {
		fields.emplace(f.name, f.value);
	}
	return fields;
}

// A colour target that the Vulkan renderer keeps in an image of blue before red.
bool BlueFirst(uint32_t vk) {
	return vk == 44 || vk == 45 || vk == 50 || vk == 58;
}

// The target that export i of a pixel stage goes to (shader.cpp ShaderPixelExportTarget).
uint32_t ExportTarget(uint32_t mask, uint32_t i) {
	if (mask == UINT32_MAX) {
		return i;
	}
	for (uint32_t slot = 0; slot < 8; slot++) {
		if ((mask >> (slot * 4u) & 0xfu) != 0 && i-- == 0) {
			return slot;
		}
	}
	return 8;
}

template <typename T>
bool ReadAt(const std::vector<uint8_t>& bytes, size_t at, T& value) {
	if (bytes.size() < at + sizeof(T)) {
		return false;
	}
	std::memcpy(static_cast<void*>(&value), bytes.data() + at, sizeof(T));
	return true;
}

template <typename T>
void WriteAt(std::vector<uint8_t>& bytes, size_t at, const T& value) {
	std::memcpy(bytes.data() + at, static_cast<const void*>(&value), sizeof(T));
}

// The pixel stage that a draw here asks for to write a pipeline's targets (psm_draw.mm ApplyPixelState,
// psm_format.h). False: the list's own, or its inputs are not what its key says.
bool PixelForTargets(const PipelineList::Shader& shader, const Fields& fields, std::vector<uint32_t>& state, std::vector<uint8_t>& bytes) {
	const auto info = std::make_unique<ShaderPixelInputInfo>();
	if (!ReadAt(shader.input_info, 0, *info)) {
		return false;
	}
	info->stage = {};
	ShaderSanitizeStoredInputInfo(*info);
	if (info->input_num > std::size(info->interpolator_settings)) {
		return false;
	}
	BuildStageStaticKey(*info, state);
	if (state != shader.static_state) {
		return false;
	}
	const auto mapping = info->target_export_mapping;
	const auto modes   = std::to_array(info->target_output_mode);
	for (uint32_t i = 0; i < 8; i++) {
		const auto target = fields.find("color[" + std::to_string(ExportTarget(info->target_shader_mask, i)) + "].format");
		auto&      mode   = info->target_output_mode[i];
		if (mode == 0 || target == fields.end()) {
			continue;
		}
		const auto vk = target->second;
		if (BlueFirst(vk) && info->target_export_mapping[i].IsIdentity()) {
			info->target_export_mapping[i] = Prospero::ColorMappingBgra;
		}
		if (FormatIsInteger(ColorFormatOf(vk)) && (mode == 1 || mode == 2 || mode == 3 || mode == 9)) {
			const bool sint = vk == 14 || vk == 21 || vk == 42 || vk == 75 || vk == 82 || vk == 96 || vk == 99 || vk == 102 || vk == 108;
			mode            = sint ? 10 : 7;
		}
	}
	if (info->dual_source_blending) {
		info->target_export_mapping[1] = info->target_export_mapping[0];
	}
	if (info->target_export_mapping == mapping && std::to_array(info->target_output_mode) == modes) {
		return false;
	}
	BuildStageStaticKey(*info, state);
	bytes = shader.input_info;
	WriteAt(bytes, offsetof(ShaderPixelInputInfo, target_export_mapping), info->target_export_mapping);
	WriteAt(bytes, offsetof(ShaderPixelInputInfo, target_output_mode), info->target_output_mode);
	return true;
}

// A shader of the list once more, with another state: its number.
uint32_t AddShader(PipelineList::File& list, PipelineList::Resolved& r, uint32_t from, std::vector<uint32_t> state, std::vector<uint8_t> info) {
	const auto number = static_cast<uint32_t>(list.shaders.size());
	const auto again  = [&](auto& values) {
		if (values.size() == number) {
			const auto value = values[from];
			values.push_back(value);
		}
	};
	again(r.usable);
	again(r.pending);
	again(r.offsets);
	again(r.back_offsets);
	if (r.sources.size() == number) {
		auto source         = r.sources[from];
		source.static_state = state;
		source.input_info   = info;
		r.sources.push_back(std::move(source));
	}
	auto shader         = list.shaders[from];
	shader.static_state = std::move(state);
	shader.input_info   = std::move(info);
	list.shaders.push_back(std::move(shader));
	return number;
}

uint32_t AddPermutation(PipelineList::File& list, PipelineList::Resolved& r, uint32_t from, uint32_t shader, uint32_t push) {
	const auto number       = static_cast<uint32_t>(list.permutations.size());
	auto       permutation  = list.permutations[from];
	permutation.shader      = shader;
	permutation.push_data_cursor = push;
	list.permutations.push_back(std::move(permutation));
	if (r.permutation_entry.size() == number) {
		const auto entry = r.permutation_entry[from];
		if (entry == UINT32_MAX) {
			r.permutation_entry.push_back(UINT32_MAX);
		} else {
			auto copy             = r.entries[entry];
			copy.source           = shader;
			copy.push_data_cursor = push;
			r.permutation_entry.push_back(static_cast<uint32_t>(r.entries.size()));
			r.entries.push_back(std::move(copy));
			r.entry_permutation.push_back(number);
		}
	}
	return number;
}

} // namespace

MatchStats MatchDraws(PipelineList::File& list, PipelineList::Resolved& resolved) {
	MatchStats stats;
	std::map<std::pair<uint32_t, std::vector<uint32_t>>, uint32_t> shaders; // (shader, state) -> its twin
	std::map<std::tuple<uint32_t, uint32_t, uint32_t>, uint32_t> permutations; // (permutation, shader, push) -> its twin
	const auto twin = [&](uint32_t permutation, uint32_t shader, uint32_t push) {
		const auto [it, added] = permutations.try_emplace({permutation, shader, push}, 0u);
		if (added) {
			it->second = AddPermutation(list, resolved, permutation, shader, push);
			stats.permutations++;
		}
		return it->second;
	};
	for (auto& pipeline: list.pipelines) {
		uint32_t mesh = UINT32_MAX, pixel = UINT32_MAX; // indices of its stages
		for (uint32_t i = 0; i < pipeline.stages.size(); i++) {
			const auto& stage = pipeline.stages[i];
			if (PipelineList::IsGeneratedStage(stage) || stage.permutation >= list.permutations.size() ||
			    list.permutations[stage.permutation].shader >= list.shaders.size()) {
				continue;
			}
			switch (static_cast<ShaderType>(list.shaders[list.permutations[stage.permutation].shader].stage)) {
				case ShaderType::Mesh: mesh = i; break;
				case ShaderType::Pixel: pixel = i; break;
				default: break;
			}
		}
		bool changed = false;
		// A mesh draw's push data is a word longer there (the first group of a split draw).
		uint32_t split = 0;
		if (mesh != UINT32_MAX) {
			const auto& info = list.shaders[list.permutations[pipeline.stages[mesh].permutation].shader].input_info;
			(void)ReadAt(info, offsetof(ShaderVertexInputInfo, mesh) + offsetof(ShaderMeshInputInfo, split_groups), split);
		}
		for (const auto at: {mesh, pixel}) {
			if (split == 0 || at == UINT32_MAX) {
				continue;
			}
			auto&      permutation = pipeline.stages[at].permutation;
			const auto push        = list.permutations[permutation].push_data_cursor;
			if (push != 0) {
				permutation = twin(permutation, list.permutations[permutation].shader, push - 1u);
				changed     = true;
			}
		}
		if (pixel != UINT32_MAX) {
			auto&                 permutation = pipeline.stages[pixel].permutation;
			const auto            from        = list.permutations[permutation].shader;
			std::vector<uint32_t> state;
			std::vector<uint8_t>  info;
			if (PixelForTargets(list.shaders[from], FieldsOf(pipeline.words, pipeline.snapshot_words), state, info)) {
				const auto [it, added] = shaders.try_emplace({from, state}, 0u);
				if (added) {
					it->second = AddShader(list, resolved, from, std::move(state), std::move(info));
					stats.shaders++;
				}
				permutation = twin(permutation, it->second, list.permutations[permutation].push_data_cursor);
				changed     = true;
			}
		}
		stats.pipelines += changed ? 1 : 0;
	}
	return stats;
}

uint32_t AddPixelForm(PipelineList::File& list, uint32_t permutation, uint64_t guest, uint32_t max_push) {
	if (permutation >= list.permutations.size() || list.permutations[permutation].shader >= list.shaders.size()) {
		return UINT32_MAX;
	}
	const auto from = list.permutations[permutation].shader;
	const auto own  = list.permutations[permutation].push_data_cursor;
	if (static_cast<ShaderType>(list.shaders[from].stage) != ShaderType::Pixel) {
		return UINT32_MAX;
	}
	const auto info = std::make_unique<ShaderPixelInputInfo>();
	if (!ReadAt(list.shaders[from].input_info, 0, *info)) {
		return UINT32_MAX;
	}
	info->stage = {};
	ShaderSanitizeStoredInputInfo(*info);
	if (info->input_num > std::size(info->interpolator_settings)) {
		return UINT32_MAX;
	}
	std::vector<uint32_t> state;
	BuildStageStaticKey(*info, state);
	if (state != list.shaders[from].static_state) {
		return UINT32_MAX;
	}
	const auto            mapping = info->target_export_mapping;
	const auto            modes   = std::to_array(info->target_output_mode);
	std::vector<uint32_t> written;
	for (uint32_t i = 0; i < 8; i++) {
		if (modes[i] != 0) {
			written.push_back(i);
		}
	}
	if (written.empty()) {
		return UINT32_MAX;
	}
	// A written target: its channels as they are or swapped, by what it writes as it is, unsigned or signed integers
	// (more than four targets: their channels only, 256 forms at most).
	const uint32_t Forms = written.size() <= 4 ? 6 : 2;
	uint32_t       count = 1;
	for (size_t i = 0; i < written.size(); i++) {
		count *= Forms;
	}
	for (uint32_t form = 1; form < count; form++) { // (0: the list's own)
		info->target_export_mapping = mapping;
		std::ranges::copy(modes, info->target_output_mode);
		bool possible = true;
		auto rest     = form;
		for (const auto i: written) {
			const auto choice = rest % Forms;
			rest /= Forms;
			if ((choice & 1u) != 0) {
				possible = possible && mapping[i].IsIdentity();
				info->target_export_mapping[i] = Prospero::ColorMappingBgra;
			}
			if (const auto integers = choice / 2; integers != 0) {
				possible = possible && (modes[i] == 1 || modes[i] == 2 || modes[i] == 3 || modes[i] == 9);
				info->target_output_mode[i] = integers == 1 ? 7 : 10;
			}
		}
		if (!possible) {
			continue;
		}
		if (info->dual_source_blending) {
			info->target_export_mapping[1] = info->target_export_mapping[0];
		}
		BuildStageStaticKey(*info, state);
		for (uint32_t n = 0; n <= max_push + 1; n++) {
			const auto push = n == 0 ? own : n - 1; // its own first
			if (n != 0 && push == own) {
				continue;
			}
			const auto& s = list.shaders[from];
			if (GuestShader(s.stage, s.hash, s.user_data_count, s.code_size, s.wave_size, s.user_data_base, push, state,
			                list.permutations[permutation].specialization) != guest) {
				continue;
			}
			auto bytes = s.input_info;
			WriteAt(bytes, offsetof(ShaderPixelInputInfo, target_export_mapping), info->target_export_mapping);
			WriteAt(bytes, offsetof(ShaderPixelInputInfo, target_output_mode), info->target_output_mode);
			PipelineList::Resolved none;
			const auto             shader = AddShader(list, none, from, std::move(state), std::move(bytes));
			return AddPermutation(list, none, permutation, shader, push);
		}
	}
	return UINT32_MAX;
}

size_t AddLearned(const PipelineList::File& list, Records& records) {
	const auto before = records.pipelines.size();
	for (const auto& [id, bytes]: list.others) {
		if (id == static_cast<uint32_t>(PipelineList::SectionId::MetalPipelines)) {
			Records learned;
			DecodeRecords(bytes, learned);
			records.Merge(learned);
		}
	}
	return records.pipelines.size() - before;
}

namespace {

// The formats of a pass: colours, depth, stencil; samples.
using Targets = std::array<uint32_t, 11>;
Targets TargetsOf(const PipelineKey& key) {
	Targets t {};
	std::copy(std::begin(key.color_format), std::end(key.color_format), t.begin());
	t[8]  = key.depth_format;
	t[9]  = key.stencil_format;
	t[10] = key.samples;
	return t;
}

// `b` has all targets of `a`, and others.
bool IsLarger(const Targets& a, const Targets& b) {
	for (size_t i = 0; i < 10; i++) {
		if (a[i] != 0 && a[i] != b[i]) {
			return false;
		}
	}
	return a[10] == b[10] && a != b;
}

// The key of a draw in a pass with these targets: it writes none of the others.
PipelineKey WithTargets(PipelineKey key, const Targets& t) {
	for (size_t i = 0; i < 8; i++) {
		if (key.color_format[i] != t[i]) {
			key.color_format[i] = t[i];
			key.blend[i]        = {};
		}
	}
	key.depth_format   = t[8];
	key.stencil_format = t[9];
	return key;
}

} // namespace

size_t AddMergedPasses(Records& records, size_t listed) {
	const auto total = records.pipelines.size();
	listed           = std::min(listed, total);
	// (Stages by what they are made from: a learned record's pixel stage may name inputs that it misses.)
	using Stages        = std::array<uint64_t, 4>;
	const auto stage_of = [&](uint64_t key, Stages& out, size_t at) {
		if (const auto it = records.shader_index.find(key); it != records.shader_index.end()) {
			out[at]     = records.shaders[it->second].guest;
			out[at + 1] = records.shaders[it->second].variant;
		}
	};
	const auto stages_of = [&](const PipelineRecord& p) {
		Stages out {};
		stage_of(p.vertex, out, 0);
		stage_of(p.fragment, out, 2);
		return out;
	};
	std::map<Stages, std::vector<size_t>>  own; // the list's
	std::vector<PipelineKey>               keys(total);
	std::vector<bool>                      good(total);
	for (size_t i = 0; i < total; i++) {
		good[i] = DecodeState(records.pipelines[i].state, keys[i]);
		keys[i].fragment_key = records.pipelines[i].fragment; // (without one nothing is blended)
		if (good[i] && i < listed) {
			own[stages_of(records.pipelines[i])].push_back(i);
		}
	}
	std::set<std::pair<Targets, Targets>> pairs;
	for (size_t i = listed; i < total; i++) {
		auto stages = stages_of(records.pipelines[i]);
		auto it     = good[i] ? own.find(stages) : own.end();
		if (good[i] && it == own.end()) { // (its pixel stage with the mip statistics?)
			stages[2] ^= CountingTwin;
			it = own.find(stages);
		}
		if (it == own.end()) {
			continue;
		}
		for (const auto k: it->second) {
			const auto small = TargetsOf(keys[k]), large = TargetsOf(keys[i]);
			if (IsLarger(small, large) && EncodeState(WithTargets(keys[k], large)) == EncodeState(keys[i])) {
				pairs.emplace(small, large);
			}
		}
	}
	for (size_t i = 0; i < listed; i++) {
		if (!good[i]) {
			continue;
		}
		const auto small = TargetsOf(keys[i]);
		for (auto it = pairs.lower_bound({small, Targets {}}); it != pairs.end() && it->first == small; ++it) {
			auto       record = records.pipelines[i];
			const auto from   = records.usage.find(record.Key());
			const auto levels = from != records.usage.end() ? from->second.levels : std::vector<std::string> {};
			const auto key    = WithTargets(keys[i], it->second);
			if (BlendProblem(key) != nullptr) {
				continue; // (such a draw leaves that pass)
			}
			record.state = EncodeState(key);
			if (records.Add(record) && !levels.empty()) {
				records.usage[record.Key()].levels = levels;
			}
		}
	}
	return records.pipelines.size() - total;
}

size_t AddCounting(Records& records, size_t listed, CountingStages which) {
	constexpr auto     pixel = static_cast<uint32_t>(ShaderType::Pixel);
	std::set<uint64_t> plain; // guest shaders of the list's own pixel stages
	for (size_t i = 0; i < std::min(listed, records.shaders.size()); i++) {
		if (records.shaders[i].stage == pixel) {
			plain.insert(records.shaders[i].guest);
		}
	}
	const auto counts = [&](const ShaderRecord& s) {
		return s.stage == pixel && !plain.contains(s.guest) && plain.contains(s.guest ^ CountingTwin);
	};
	if (which == CountingStages::None) {
		Records left;
		for (const auto& item: records.order) {
			if (!item.pipeline) {
				if (!counts(records.shaders[item.index])) {
					(void)left.Add(records.shaders[item.index]);
				}
				continue;
			}
			const auto& p  = records.pipelines[item.index];
			const auto  it = records.shader_index.find(p.fragment);
			if (it == records.shader_index.end() || !counts(records.shaders[it->second])) {
				(void)left.Add(p);
			}
		}
		left.usage = std::move(records.usage);
		records    = std::move(left);
		return 0;
	}
	std::set<uint64_t> seen; // plain guest shaders whose counting one was drawn with
	for (const auto& s: records.shaders) {
		if (counts(s)) {
			seen.insert(s.guest ^ CountingTwin);
		}
	}
	if (!seen.empty() && which == CountingStages::All) {
		seen = plain;
	}
	const auto total = records.pipelines.size();
	for (size_t i = 0; i < total; i++) {
		auto       record = records.pipelines[i];
		const auto it     = records.shader_index.find(record.fragment);
		if (it == records.shader_index.end()) {
			continue;
		}
		auto stage = records.shaders[it->second];
		if (stage.stage != pixel || !seen.contains(stage.guest)) {
			continue;
		}
		const auto from   = records.usage.find(record.Key());
		const auto levels = from != records.usage.end() ? from->second.levels : std::vector<std::string> {};
		stage.guest ^= CountingTwin;
		(void)records.Add(stage);
		record.fragment = stage.Key();
		if (records.Add(record) && !levels.empty()) {
			records.usage[record.Key()].levels = levels;
		}
	}
	return records.pipelines.size() - total;
}

StateResult StateFromVulkan(std::span<const uint32_t> words, uint32_t snapshot_words, PipelineKey& out) {
	out = PipelineKey {};
	const auto fields = FieldsOf(words, snapshot_words);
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
		auto mask = get(at("blend", i, ".writeMask")); // R 1, G 2, B 4, A 8 -> R 8, G 4, B 2, A 1
		if (BlueFirst(vk)) {
			mask = Prospero::ColorMappingBgra.ApplyMask(mask);
		}
		b.write_mask   = static_cast<uint8_t>((mask & 1u) << 3u | (mask & 2u) << 1u | (mask & 4u) >> 1u | (mask & 8u) >> 3u);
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
		auto           vs = shader_of(vertex, rects);
		PipelineRecord record;
		if (const auto fields = FieldsOf(p.words, p.snapshot_words); fields.contains("depthClipControl.negativeOneToOne") &&
		                                                             fields.at("depthClipControl.negativeOneToOne") != 0) {
			vs.variant |= VariantFixupClip; // a clip space of -1 to 1
		}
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
