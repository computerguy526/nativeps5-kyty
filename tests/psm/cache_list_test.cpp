// psm-src: src/graphics/psm/psm_cache.cpp
// psm-src: src/graphics/psm/psm_cache_list.cpp
// psm-src: src/graphics/host_gpu/renderer/pipeline/pipelineList.cpp
// psm-src: src/graphics/shader/shaderStaticKey.cpp
// psm-flags: -DXXH_INLINE_ALL -Wno-invalid-offsetof /opt/homebrew/lib/libzstd.a
// The Vulkan renderer's pipeline lists as records of this renderer (psm_cache_list.h): synthetic
// lists.

#include "graphics/psm/psm_cache_list.h"
#include "graphics/psm/psm_cache_state.h"
#include "graphics/shader/shader.h"
#include "graphics/shader/shaderCompiler.h"
#include "psm_test.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

namespace Libs::Graphics::Psm {
bool FormatIsInteger(uint32_t f) {
	switch (f) { // (psm_pipeline.mm's, without Metal)
		case 53:
		case 54:
		case 73:
		case 103:
		case 123:
		case 124: return true;
		default: return false;
	}
}
} // namespace Libs::Graphics::Psm

namespace Common { // (shaderStaticKey.cpp's checks)
void DbgExitIfHandler(const char* expr, const char*, int line) {
	std::fprintf(stderr, "exit if %s (%d)\n", expr, line);
	std::abort();
}
} // namespace Common

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;
using namespace Libs::Graphics::Psm::Cache;

namespace {

struct Vk { // a Vulkan pipeline's state, as GraphicsPipelineSnapshot::Serialize writes it
	uint32_t              mesh = 0, depth = 0, stencil = 0, topology = 3, samples = 1, coverage = 0;
	std::vector<uint32_t> colors {37};
	std::vector<uint32_t> stages {1, 0x10};
	struct Attribute {
		uint32_t location, binding, format, offset;
	};
	std::vector<std::array<uint32_t, 3>> bindings;
	std::vector<Attribute>               attributes;
	std::vector<std::array<uint32_t, 8>> blends {{0, 0, 0, 0, 0, 0, 0, 15}};

	[[nodiscard]] std::vector<uint32_t> Words() const {
		std::vector<uint32_t> w {0x324e5350u, mesh, 0, depth, stencil, static_cast<uint32_t>(colors.size())};
		const auto add = [&](std::initializer_list<uint32_t> values) { w.insert(w.end(), values); };
		w.insert(w.end(), colors.begin(), colors.end());
		add({static_cast<uint32_t>(stages.size())});
		for (const auto s: stages) add({s, 0, 0, 4, 0x6e69616du, 0}); // module, "main", subgroup
		add({static_cast<uint32_t>(bindings.size())});
		for (const auto& b: bindings) add({b[0], b[1], b[2]});
		add({static_cast<uint32_t>(attributes.size())});
		for (const auto& a: attributes) add({a.location, a.binding, a.format, a.offset});
		add({topology, 0, 1, 1, 1, 0}); // restart, viewports, scissors, clip control
		for (int i = 0; i < 14; i++) add({0}); // rasterizer
		add({0, samples, 0, 0, coverage, 0}); // multisample
		for (int i = 0; i < 7; i++) add({0}); // depth-stencil
		for (int i = 0; i < 14; i++) add({0}); // faces
		for (int i = 0; i < 9; i++) add({0}); // bounds, blend constants
		add({static_cast<uint32_t>(blends.size())});
		for (const auto& b: blends) w.insert(w.end(), b.begin(), b.end());
		add({0, 0, 0, 0xffffffffu, 0x00444e45u}); // colour write, dynamic, base, end
		return w;
	}
};

PipelineList::File List() {
	PipelineList::File f;
	f.levels = {"hub", "sky"};
	for (uint32_t i = 0; i < 3; i++) {
		PipelineList::Shader s;
		s.stage           = static_cast<uint32_t>(i == 0 ? ShaderType::Vertex : i == 1 ? ShaderType::Pixel : ShaderType::Compute);
		s.hash            = 0xa000u + i;
		s.code_size       = 10 + i;
		s.user_data_count = 4;
		s.wave_size       = 32;
		s.static_state    = {i};
		f.shaders.push_back(s);
		f.permutations.push_back({i, i * 4u, {static_cast<uint8_t>(i)}});
	}
	PipelineList::Pipeline p;
	p.stages         = {{0, false, 1}, {1, true, 2}};
	p.words          = Vk {}.Words();
	p.snapshot_words = static_cast<uint32_t>(p.words.size());
	p.words.push_back(0); // the layout signature
	p.levels = {1};
	f.pipelines.push_back(p);
	return f;
}

PipelineKey Key(const Vk& vk, StateResult wanted = StateResult::Ok) {
	PipelineKey key;
	const auto  words = vk.Words();
	PSM_CHECK(StateFromVulkan(words, static_cast<uint32_t>(words.size()), key) == wanted);
	return key;
}

} // namespace

PSM_TEST(a_list_becomes_records) {
	Records   r;
	ListStats s;
	FromPipelineList(List(), r, s);
	PSM_EQ(s.pipelines, uint64_t {1});
	PSM_EQ(s.converted, uint64_t {1});
	PSM_EQ(s.unresolved + s.bad_state + s.unknown_format, uint64_t {0});
	PSM_EQ(r.shaders.size(), size_t {3});
	PSM_EQ(r.pipelines.size(), size_t {1});
	PSM_EQ(r.pipelines[0].vertex, r.shaders[0].Key());
	PSM_EQ(r.pipelines[0].fragment, r.shaders[1].Key());
	PSM_CHECK(r.usage.at(r.pipelines[0].Key()).levels == std::vector<std::string> {"sky"});
	// Exactly what a running game's program is called (psm_program.cpp).
	const uint32_t state[] {1};
	const uint8_t  specialization[] {1};
	PSM_EQ(r.shaders[1].guest, GuestShader(2, 0xa001u, 4, 11, 32, 0, 4, state, specialization));
	PSM_EQ(r.shaders[1].program, uint64_t {0xa001u});
	PSM_EQ(r.shaders[2].stage, 4u);
}

// Our guest identity is the Vulkan renderer's own (pipelineList.cpp).
PSM_TEST(guest_identity_agrees_with_the_lists) {
	const uint32_t state[] {5, 6, 7};
	const uint8_t  specialization[] {1, 2, 3, 4, 5};
	PSM_EQ(GuestShader(2, 0x123456789abcdefull, 8, 99, 64, 8, 12, state, specialization),
	       PermutationIdentity(2, 0x123456789abcdefull, 8, 99, 64, 8, false, 12, state, specialization));
	PSM_EQ(GuestShader(4, 1, 0, 0, 0, 0, 0, {}, {}), PermutationIdentity(4, 1, 0, 0, 0, 0, false, 0, {}, {}));
}

// The pixel stage's mip-statistics form and its plain twin are one pipeline here.
PSM_TEST(twins_fall_together) {
	auto f = List();
	f.pipelines.push_back(f.pipelines[0]);
	f.pipelines[1].stages[1].plain = false;
	f.pipelines[1].levels          = {0};
	Records   r;
	ListStats s;
	FromPipelineList(f, r, s);
	PSM_EQ(s.converted, uint64_t {1});
	PSM_EQ(s.merged, uint64_t {1});
	PSM_CHECK(r.usage.at(r.pipelines[0].Key()).levels == (std::vector<std::string> {"sky", "hub"}));
}

PSM_TEST(a_list_survives_its_file) {
	const auto         bytes = PipelineList::Encode(List(), 3);
	PipelineList::File back;
	PSM_CHECK(PipelineList::Decode(bytes, back));
	Records   a, b;
	ListStats s;
	FromPipelineList(List(), a, s);
	FromPipelineList(back, b, s);
	PSM_CHECK(a.shaders == b.shaders);
	PSM_CHECK(a.pipelines == b.pipelines);
	// Two lists: the union.
	FromPipelineList(back, a, s);
	PSM_EQ(a.order.size(), b.order.size());
}

PSM_TEST(rect_list_pipelines_name_the_rect_variant) {
	auto f = List();
	auto vk = Vk {};
	vk.stages   = {1, 2, 4, 0x10};
	vk.topology = 10;
	f.pipelines[0].stages = {{0, false, 1}, {PipelineList::GeneratedStageFlag | 1u, false, 3}, {PipelineList::GeneratedStageFlag | 2u, false, 3}, {1, false, 2}};
	f.pipelines[0].words  = vk.Words();
	f.pipelines[0].snapshot_words = static_cast<uint32_t>(f.pipelines[0].words.size());
	Records   r;
	ListStats s;
	FromPipelineList(f, r, s);
	PSM_EQ(s.rect_lists, uint64_t {1});
	PSM_EQ(r.pipelines.size(), size_t {1});
	PSM_EQ(r.shaders[0].variant, uint32_t(VariantRectList));
	PipelineKey key;
	PSM_CHECK(DecodeState(r.pipelines[0].state, key));
	PSM_EQ(uint32_t(key.topology), 3u);
}

PSM_TEST(broken_rows_are_left_out) {
	auto f = List();
	f.pipelines[0].stages[1].permutation = 77; // no such permutation
	auto no_stage = List().pipelines[0];
	no_stage.stages.clear();
	auto two_vertex = List().pipelines[0];
	two_vertex.stages.push_back({0, false, 0});
	auto cut = List().pipelines[0];
	cut.snapshot_words -= 3;
	f.pipelines.push_back(no_stage);
	f.pipelines.push_back(two_vertex);
	f.pipelines.push_back(cut);
	f.permutations.push_back({99, 0, {}}); // no such shader
	Records   r;
	ListStats s;
	FromPipelineList(f, r, s);
	PSM_EQ(s.unresolved, uint64_t {3});
	PSM_EQ(s.bad_state, uint64_t {1});
	PSM_EQ(r.pipelines.size(), size_t {0});
	PSM_EQ(r.shaders.size(), size_t {3}); // the list's shaders are known all the same
	PSM_CHECK(s.left_out == (std::vector<std::string> {"pipeline 0: a stage that is not in the list", "pipeline 1: no stages",
	                                                   "pipeline 2: guest tessellation", "pipeline 3: its state cannot be read"}));
}

PSM_TEST(vulkan_state_to_metal) {
	auto vk     = Vk {};
	vk.colors   = {37, 0, 97};
	vk.blends   = {{1, 6, 7, 0, 1, 0, 4, 15}, {1, 1, 1, 1, 1, 1, 1, 15}, {0, 3, 4, 1, 2, 2, 2, 1}};
	vk.depth    = 130;
	vk.stencil  = 130;
	vk.samples  = 4;
	vk.coverage = 1;
	const auto key = Key(vk);
	PSM_EQ(key.color_format[0], 70u); // RGBA8
	PSM_EQ(key.color_format[1], 0u);  // a gap
	PSM_EQ(key.color_format[2], 115u);
	PSM_EQ(key.depth_format, 252u); // separate textures here
	PSM_EQ(key.stencil_format, 253u);
	PSM_EQ(uint32_t(key.samples), 4u);
	PSM_EQ(uint32_t(key.alpha_to_coverage), 1u);
	PSM_EQ(uint32_t(key.blend[0].enable), 1u);
	PSM_EQ(uint32_t(key.blend[0].src), 4u); // source alpha
	PSM_EQ(uint32_t(key.blend[0].dst), 5u); // one minus source alpha
	PSM_EQ(uint32_t(key.blend[0].aop), 4u); // max
	PSM_EQ(uint32_t(key.blend[0].write_mask), 15u);
	PSM_EQ(uint32_t(key.blend[1].write_mask), 0u); // no target, no blending
	PSM_EQ(uint32_t(key.blend[2].write_mask), 8u); // red
	PSM_EQ(uint32_t(key.blend[2].src), 0u);        // does not blend
}

PSM_TEST(vulkan_vertex_input_to_metal) {
	auto vk       = Vk {};
	vk.bindings   = {{0, 32, 0}, {2, 16, 1}, {3, 0, 0}, {5, 8, 0}};
	vk.attributes = {{0, 0, 106, 0}, {1, 0, 37, 12}, {4, 2, 109, 0}, {6, 3, 100, 4}};
	const auto key = Key(vk);
	PSM_EQ(uint32_t(key.attributes[0].format), 30u); // float3
	PSM_EQ(uint32_t(key.attributes[1].format), 9u);  // uchar4 normalized
	PSM_EQ(uint32_t(key.attributes[1].offset), 12u);
	PSM_EQ(uint32_t(key.attributes[4].binding), 2u);
	PSM_EQ(uint32_t(key.buffers[0].step), 1u); // per vertex
	PSM_EQ(uint32_t(key.buffers[2].step), 2u); // per instance
	PSM_EQ(uint32_t(key.buffers[3].step), 0u); // constant
	PSM_EQ(uint32_t(key.buffers[3].stride), 8u); // (Metal ends the process at a stride of 0)
	PSM_CHECK(KeyProblem(key) == nullptr);
	PSM_EQ(uint32_t(key.buffers[0].stride), 32u);
	PSM_EQ(uint32_t(key.buffers[5].used), 0u); // nothing reads it
}

PSM_TEST(vulkan_topologies) {
	for (const auto& [vk_topology, metal]: {std::pair {0u, 1u}, {1u, 2u}, {2u, 2u}, {3u, 3u}, {4u, 3u}, {5u, 3u}, {10u, 3u}}) {
		auto vk     = Vk {};
		vk.topology = vk_topology;
		PSM_EQ(uint32_t(Key(vk).topology), metal);
	}
	auto mesh   = Vk {};
	mesh.mesh   = 1;
	mesh.stages = {0x80, 0x10};
	PSM_EQ(uint32_t(Key(mesh).mesh), 1u);
	PSM_EQ(uint32_t(Key(mesh).topology), 0u);
}

PSM_TEST(unknown_formats_are_not_guessed) {
	auto vk   = Vk {};
	vk.colors = {999};
	(void)Key(vk, StateResult::UnknownFormat);
	vk            = Vk {};
	vk.bindings   = {{0, 4, 0}};
	vk.attributes = {{0, 0, 999, 0}};
	(void)Key(vk, StateResult::UnknownFormat);
	vk.attributes = {{0, 60, 100, 0}}; // no such buffer here
	(void)Key(vk, StateResult::Bad);
}

PSM_TEST(integer_targets_do_not_blend) {
	auto vk   = Vk {};
	vk.colors = {98};
	vk.blends = {{1, 1, 1, 0, 1, 1, 0, 1}};
	PSM_EQ(uint32_t(Key(vk).blend[0].enable), 0u);
}

PSM_TEST(depth_only_pipelines) {
	auto vk   = Vk {};
	vk.stages = {1};
	vk.colors = {};
	vk.blends = {};
	vk.depth  = 124;
	const auto key = Key(vk);
	PSM_EQ(key.depth_format, 250u);
	PSM_EQ(key.stencil_format, 0u);
	PSM_EQ(key.fragment_key, uint64_t {0});
}

namespace {

template <typename T>
std::vector<uint8_t> Bytes(const T& value) {
	const auto* first = reinterpret_cast<const uint8_t*>(&value);
	return {first, first + sizeof(T)};
}

// List() with a pixel stage of `targets` colour targets (Vulkan formats) and two interpolators.
PipelineList::File PixelList(const std::vector<uint32_t>& targets, uint32_t mask = UINT32_MAX) {
	auto                 f = List();
	ShaderPixelInputInfo info;
	info.input_num                = 2;
	info.interpolator_settings[0] = 7;
	info.interpolator_settings[1] = 8;
	info.target_shader_mask       = mask;
	for (auto& mode: info.target_output_mode) mode = 9; // (four floats)
	f.shaders[1].input_info = Bytes(info);
	BuildStageStaticKey(info, f.shaders[1].static_state);
	auto vk   = Vk {};
	vk.colors = targets;
	vk.blends.assign(targets.size(), {0, 0, 0, 0, 0, 0, 0, 1}); // (writes red)
	f.pipelines[0].words          = vk.Words();
	f.pipelines[0].snapshot_words = static_cast<uint32_t>(f.pipelines[0].words.size());
	return f;
}

const PipelineList::Shader& PixelOf(const PipelineList::File& f, size_t pipeline) {
	return f.shaders[f.permutations[f.pipelines[pipeline].stages[1].permutation].shader];
}

// The inputs of a pixel stage, which its key agrees with.
ShaderPixelInputInfo InfoOf(const PipelineList::Shader& shader) {
	ShaderPixelInputInfo info;
	std::memcpy(static_cast<void*>(&info), shader.input_info.data(), sizeof(info));
	std::vector<uint32_t> key;
	BuildStageStaticKey(info, key);
	PSM_CHECK(key == shader.static_state);
	return info;
}

Prospero::ColorComponentMapping MappingOf(const PipelineList::Shader& shader, uint32_t i) {
	return InfoOf(shader).target_export_mapping[i];
}

} // namespace

// A target in blue before red is one in red before blue here, which the pixel stage writes swapped.
PSM_TEST(blue_first_targets_are_red_first_here) {
	for (const auto& [vk, metal]: {std::pair {44u, 70u}, {45u, 72u}, {50u, 71u}, {58u, 90u}}) {
		auto f = PixelList({37, vk});
		PipelineList::Resolved r;
		r.sources.resize(3);
		r.usable = {true, true, true};
		r.entries.resize(2);
		r.entry_permutation = {0, 1};
		r.permutation_entry = {0, 1, UINT32_MAX};
		const auto stats = MatchDraws(f, r);
		PSM_EQ(stats.shaders, 1u);
		PSM_EQ(stats.permutations, 1u);
		PSM_EQ(stats.pipelines, 1u);
		PSM_CHECK(MappingOf(PixelOf(f, 0), 0).IsIdentity());
		PSM_CHECK(MappingOf(PixelOf(f, 0), 1) == Prospero::ColorMappingBgra);
		PSM_CHECK(MappingOf(f.shaders[1], 1).IsIdentity()); // the list's own stays
		// The resolved side is in step.
		PSM_EQ(r.sources.size(), f.shaders.size());
		PSM_EQ(r.usable.size(), f.shaders.size());
		PSM_EQ(r.permutation_entry.size(), f.permutations.size());
		PSM_EQ(r.entries[r.permutation_entry[3]].source, 3u);
		PSM_EQ(r.entry_permutation[r.permutation_entry[3]], 3u);
		PSM_CHECK(r.sources[3].static_state == f.shaders[3].static_state);
		// Red is written where blue is there.
		PipelineKey key;
		const auto& p = f.pipelines[0];
		PSM_CHECK(StateFromVulkan(p.words, p.snapshot_words, key) == StateResult::Ok);
		PSM_EQ(key.color_format[1], metal);
		PSM_EQ(uint32_t(key.blend[0].write_mask), 8u);
		PSM_EQ(uint32_t(key.blend[1].write_mask), 2u);
	}
}

PSM_TEST(other_targets_keep_their_pixel_stage) {
	auto                   f = PixelList({37, 64});
	PipelineList::Resolved r;
	const auto             stats = MatchDraws(f, r);
	PSM_EQ(stats.shaders + stats.permutations + stats.pipelines, 0u);
	PSM_EQ(f.shaders.size(), size_t {3});
}

// Two pipelines of one pixel stage: one twin.
PSM_TEST(a_swapped_pixel_stage_is_made_once) {
	auto f = PixelList({44});
	f.pipelines.push_back(f.pipelines[0]);
	PipelineList::Resolved r;
	const auto             stats = MatchDraws(f, r);
	PSM_EQ(stats.shaders, 1u);
	PSM_EQ(stats.permutations, 1u);
	PSM_EQ(stats.pipelines, 2u);
	PSM_EQ(f.pipelines[0].stages[1].permutation, f.pipelines[1].stages[1].permutation);
}

// Export 0 of a shader that writes target 1 only goes to target 1 (CB_SHADER_MASK).
PSM_TEST(a_swapped_export_follows_the_shader_mask) {
	auto                   f = PixelList({44, 37}, 0xf0u);
	PipelineList::Resolved r;
	PSM_EQ(MatchDraws(f, r).pipelines, 0u);
	f = PixelList({37, 44}, 0xf0u);
	PSM_EQ(MatchDraws(f, r).pipelines, 1u);
	PSM_CHECK(MappingOf(PixelOf(f, 0), 0) == Prospero::ColorMappingBgra);
}

namespace {

// PixelList({37}) whose pixel stage writes two targets only; the number of its permutation.
uint32_t TwoTargets(PipelineList::File& f) {
	auto info = InfoOf(f.shaders[1]);
	for (uint32_t i = 2; i < 8; i++) info.target_output_mode[i] = 0;
	f.shaders[1].input_info = Bytes(info);
	BuildStageStaticKey(info, f.shaders[1].static_state);
	return f.pipelines[0].stages[1].permutation;
}

// What a session calls that stage with these forms and this push data.
uint64_t SessionKey(const PipelineList::File& f, uint32_t permutation, bool swap0, int mode1, uint32_t push, std::vector<uint32_t>* state_out = nullptr) {
	const auto& s    = f.shaders[f.permutations[permutation].shader];
	auto        info = InfoOf(s);
	if (swap0) info.target_export_mapping[0] = Prospero::ColorMappingBgra;
	if (mode1 != 0) info.target_output_mode[1] = static_cast<uint8_t>(mode1);
	std::vector<uint32_t> state;
	BuildStageStaticKey(info, state);
	if (state_out != nullptr) *state_out = state;
	return GuestShader(s.stage, s.hash, s.user_data_count, s.code_size, s.wave_size, s.user_data_base, push, state, f.permutations[permutation].specialization);
}

} // namespace

// A session drew a listed pixel stage to targets of another channel order in a pipeline no list has: its form is
// found from the session's key alone, and joins the list (cache_tool harvest).
PSM_TEST(a_pixel_stage_for_other_targets_is_found_by_its_key) {
	auto       f     = PixelList({37});
	const auto pixel = TwoTargets(f);
	const auto own   = f.permutations[pixel].push_data_cursor;
	const auto shaders = f.shaders.size(), permutations = f.permutations.size();
	std::vector<uint32_t> state;
	const auto            guest = SessionKey(f, pixel, true, 0, own, &state);
	const auto            added = AddPixelForm(f, pixel, guest);
	PSM_EQ(added, uint32_t(permutations));
	PSM_EQ(f.shaders.size(), shaders + 1);
	PSM_EQ(f.permutations.size(), permutations + 1);
	const auto& twin = f.shaders[f.permutations[added].shader];
	PSM_CHECK(twin.static_state == state);
	PSM_CHECK(MappingOf(twin, 0) == Prospero::ColorMappingBgra);
	PSM_CHECK(MappingOf(twin, 1).IsIdentity());
	PSM_EQ(twin.hash, f.shaders[1].hash);
	PSM_EQ(f.permutations[added].push_data_cursor, own);
	PSM_CHECK(MappingOf(f.shaders[1], 0).IsIdentity()); // the list's own stays
	// What the converter makes of the new permutation is the session's name for it.
	const auto& p = f.permutations[added];
	PSM_EQ(GuestShader(twin.stage, twin.hash, twin.user_data_count, twin.code_size, twin.wave_size, twin.user_data_base, p.push_data_cursor,
	                   twin.static_state, p.specialization),
	       guest);
}

// Integers in one target, and other push data, at once.
PSM_TEST(a_pixel_form_with_integers_and_other_push_data) {
	auto       f     = PixelList({37});
	const auto pixel = TwoTargets(f);
	const auto own   = f.permutations[pixel].push_data_cursor;
	const auto guest = SessionKey(f, pixel, true, 7, own + 3);
	const auto added = AddPixelForm(f, pixel, guest);
	PSM_CHECK(added != UINT32_MAX);
	const auto& twin = f.shaders[f.permutations[added].shader];
	PSM_EQ(int(InfoOf(twin).target_output_mode[1]), 7);
	PSM_CHECK(MappingOf(twin, 0) == Prospero::ColorMappingBgra);
	PSM_EQ(f.permutations[added].push_data_cursor, own + 3);
	PSM_EQ(AddPixelForm(f, pixel, SessionKey(f, pixel, false, 10, own + 50), 40), UINT32_MAX); // push data past the limit
}

// Negative controls: another key, the list's own form, a vertex stage, a key of another layout: nothing is added.
PSM_TEST(a_key_no_pixel_form_makes_adds_nothing) {
	auto       f     = PixelList({37});
	const auto pixel = TwoTargets(f);
	const auto own   = f.permutations[pixel].push_data_cursor;
	const auto shaders = f.shaders.size(), permutations = f.permutations.size();
	PSM_EQ(AddPixelForm(f, pixel, SessionKey(f, pixel, true, 0, own) ^ 1u), UINT32_MAX);
	PSM_EQ(AddPixelForm(f, pixel, SessionKey(f, pixel, false, 0, own)), UINT32_MAX); // (the list has it: not a new form)
	PSM_EQ(AddPixelForm(f, f.pipelines[0].stages[0].permutation, SessionKey(f, pixel, true, 0, own)), UINT32_MAX);
	PSM_EQ(AddPixelForm(f, uint32_t(permutations) + 7, 1), UINT32_MAX);
	const auto guest = SessionKey(f, pixel, true, 0, own);
	f.shaders[1].static_state.push_back(1); // its key is not what its inputs make
	PSM_EQ(AddPixelForm(f, pixel, guest), UINT32_MAX);
	PSM_EQ(f.shaders.size(), shaders);
	PSM_EQ(f.permutations.size(), permutations);
}

// Metal refuses a pipeline whose pixel stage writes floats to an integer target.
PSM_TEST(integer_targets_take_integer_outputs) {
	for (const auto& [vk, mode]: {std::pair {98u, 7}, {99u, 10}, {101u, 7}, {107u, 7}, {108u, 10}, {100u, 9}, {109u, 9}}) {
		auto                   f = PixelList({vk, 37});
		PipelineList::Resolved r;
		PSM_EQ(MatchDraws(f, r).pipelines, mode == 9 ? 0u : 1u);
		PSM_EQ(int(InfoOf(PixelOf(f, 0)).target_output_mode[0]), mode);
		PSM_EQ(int(InfoOf(PixelOf(f, 0)).target_output_mode[1]), 9);
	}
}

// An export that is off has neither.
PSM_TEST(an_export_that_is_off_keeps_its_form) {
	auto f    = PixelList({44});
	auto info = InfoOf(f.shaders[1]);
	info.target_output_mode[0] = 0;
	f.shaders[1].input_info    = Bytes(info);
	BuildStageStaticKey(info, f.shaders[1].static_state);
	PipelineList::Resolved r;
	PSM_EQ(MatchDraws(f, r).pipelines, 0u);
}

// A key or input info of another layout is left as it is.
PSM_TEST(a_pixel_stage_of_another_layout_is_left) {
	for (int broken = 0; broken < 3; broken++) {
		auto f = PixelList({44});
		if (broken == 0) f.shaders[1].static_state = {0, 99};
		if (broken == 1) f.shaders[1].input_info.resize(16);
		if (broken == 2) f.shaders[1].static_state[4]++;
		PipelineList::Resolved r;
		PSM_EQ(MatchDraws(f, r).pipelines, 0u);
	}
}

// The push data of a mesh draw that can be split there is a word shorter here, for both stages.
PSM_TEST(mesh_stages_push_a_word_less) {
	for (const uint32_t split: {0u, 1u}) {
		auto                  f    = List();
		auto                  info = std::make_unique<ShaderVertexInputInfo>();
		info->logical_stage        = ShaderType::Mesh;
		info->mesh.split_groups    = split;
		f.shaders[0].stage         = static_cast<uint32_t>(ShaderType::Mesh);
		f.shaders[0].input_info    = Bytes(*info);
		f.shaders[0].input_info.resize(ShaderStoredInputInfoSize<ShaderVertexInputInfo>());
		f.permutations[0].push_data_cursor = 22;
		f.permutations[1].push_data_cursor = 7;
		PipelineList::Resolved r;
		const auto             stats = MatchDraws(f, r);
		const auto             push  = [&](size_t stage) { return f.permutations[f.pipelines[0].stages[stage].permutation].push_data_cursor; };
		PSM_EQ(stats.pipelines, split);
		PSM_EQ(push(0), 22u - split);
		PSM_EQ(push(1), 7u - split);
	}
}

// What this renderer's sessions learned is in the list: a section of its own, which every reader keeps.
PSM_TEST(a_list_holds_what_sessions_learned) {
	auto      f = List();
	Records   own;
	ListStats s;
	FromPipelineList(f, own, s);
	PipelineKey key;
	PSM_CHECK(DecodeState(own.pipelines[0].state, key));
	key.depth_format = 252; // (it is drawn in a pass with depth)
	Records learned;
	for (const auto& shader: own.shaders) (void)learned.Add(shader);
	auto more  = own.pipelines[0];
	more.state = EncodeState(key);
	(void)learned.Add(own.pipelines[0]); // (known)
	(void)learned.Add(more);
	learned.usage[more.Key()].levels = {"sky"};
	f.others.emplace_back(static_cast<uint32_t>(PipelineList::SectionId::MetalPipelines), EncodeRecords(learned));
	f.others.emplace_back(4711u, std::vector<uint8_t> {1, 2, 3});
	PipelineList::File read, again;
	PSM_CHECK(PipelineList::Decode(PipelineList::Encode(f), read));
	PSM_CHECK(PipelineList::Decode(PipelineList::Encode(read), again));
	PSM_CHECK(again.others == f.others);
	PSM_EQ(again.pipelines.size(), f.pipelines.size());
	Records   r;
	ListStats t;
	FromPipelineList(again, r, t);
	PSM_EQ(r.pipelines.size(), size_t {1});
	PSM_EQ(AddLearned(again, r), size_t {1});
	PSM_CHECK(r.pipelines[1] == more);
	PSM_CHECK(r.usage[more.Key()].levels == std::vector<std::string> {"sky"});
	PSM_EQ(AddLearned(List(), r), size_t {0});
}

// Draws of one set of targets are drawn in passes of another, larger one: learned from one pipeline, it
// holds for every pipeline of that set. What they write stays the same.
PSM_TEST(learned_passes_hold_for_all_pipelines) {
	const ShaderRecord vs[] {{1, 1, 1}, {2, 2, 1}}, ps {3, 3, 2};
	Records            r;
	for (const auto& v: vs) (void)r.Add(v);
	(void)r.Add(ps);
	const auto add = [&](const ShaderRecord& v, const ShaderRecord& p, PipelineKey key) {
		PipelineRecord record;
		record.vertex   = v.Key();
		record.fragment = p.Key();
		record.state    = EncodeState(key);
		(void)r.Add(record);
		return record;
	};
	PipelineKey colour {}, other {}, plain {};
	colour.color_format[0]     = 115;
	colour.depth_format        = 252;
	colour.blend[0].write_mask = 15;
	colour.fragment_key        = 1;
	plain = other = colour;
	plain.color_format[0] = 70; // another set
	(void)add(vs[0], ps, colour);
	other.blend[0].write_mask = 8;
	const auto b              = add(vs[1], ps, other);
	(void)add(vs[1], ps, plain);
	r.usage[b.Key()].levels = {"sky"};
	const auto listed = r.pipelines.size();
	// A session drew the first one in a pass with a second colour target, its pixel stage without an input.
	auto missing = ps;
	missing.missing = 4;
	(void)r.Add(missing);
	auto merged             = colour;
	merged.color_format[1] = 115;
	(void)add(vs[0], missing, merged);
	// Something else is different too: not such a pass.
	auto odd               = colour;
	odd.color_format[2]    = 115;
	odd.blend[0].write_mask = 1;
	(void)add(vs[0], ps, odd);
	auto smaller            = colour;
	smaller.depth_format    = 0;
	(void)add(vs[0], ps, smaller);
	const auto before = r.pipelines.size();
	PSM_EQ(AddMergedPasses(r, listed), size_t {2}); // (the first one's too: with all its inputs)
	const auto& last = r.pipelines.back();
	PipelineKey key;
	PSM_CHECK(DecodeState(last.state, key));
	PSM_EQ(last.vertex, vs[1].Key());
	PSM_EQ(key.color_format[0], 115u);
	PSM_EQ(key.color_format[1], 115u);
	PSM_EQ(uint32_t(key.blend[0].write_mask), 8u);
	PSM_EQ(uint32_t(key.blend[1].write_mask), 0u);
	PSM_CHECK(r.usage[last.Key()].levels == std::vector<std::string> {"sky"});
	PSM_EQ(r.pipelines.size(), before + 2);
	PSM_EQ(AddMergedPasses(r, listed), size_t {0}); // once
	Records none;
	PSM_EQ(AddMergedPasses(none, 5), size_t {0});
}

// Pixel stages with the mip statistics: what one session drew with one of them goes for all of that stage's pipelines.
PSM_TEST(a_pixel_stage_that_counts_has_all_pipelines_of_the_plain_one) {
	const ShaderRecord vs[] {{1, 1, 1}, {2, 2, 1}}, ps {3, 3, 2}, other {4, 4, 2}, cs {5, 5, 4};
	Records            r;
	for (const auto& s: {vs[0], vs[1], ps, other, cs}) (void)r.Add(s);
	PipelineKey key {}, larger {};
	key.color_format[0]     = 115;
	key.depth_format        = 252;
	key.blend[0].write_mask = 15;
	key.fragment_key        = 1;
	larger                  = key;
	larger.color_format[1]  = 70;
	const auto add = [&](const ShaderRecord& v, const ShaderRecord* p, const PipelineKey& k) {
		const PipelineRecord record {v.Key(), p != nullptr ? p->Key() : 0, EncodeState(k)};
		(void)r.Add(record);
		return record;
	};
	(void)add(vs[0], &ps, key);
	const auto b = add(vs[1], &ps, key);
	(void)add(vs[0], &other, key);
	(void)add(vs[0], nullptr, key);
	r.usage[b.Key()].levels = {"sky"};
	const auto listed = r.pipelines.size(), stages = r.shaders.size();
	Records    same = r;
	PSM_EQ(AddCounting(same, stages, CountingStages::All), size_t {0}); // nobody counted
	PSM_EQ(same.pipelines.size(), listed);
	// A session: in a pass with more targets, counting.
	auto counting = ps;
	counting.guest ^= CountingTwin;
	(void)r.Add(counting);
	const auto seen = add(vs[0], &counting, larger);
	Records    off  = r;
	PSM_EQ(AddMergedPasses(r, listed), size_t {4}); // the list's four of that set: learned from it all the same
	PSM_EQ(AddCounting(r, stages, CountingStages::Seen), size_t {3}); // both vertex stages x both sets of targets, one of which was seen
	for (const auto& v: vs) {
		for (const auto* k: {&key, &larger}) {
			const PipelineRecord record {v.Key(), counting.Key(), EncodeState(*k)};
			PSM_CHECK(r.pipeline_index.contains(record.Key()));
		}
	}
	const PipelineRecord like_b {vs[1].Key(), counting.Key(), EncodeState(key)};
	PSM_CHECK(r.usage[like_b.Key()].levels == std::vector<std::string> {"sky"});
	PSM_EQ(AddCounting(r, stages, CountingStages::Seen), size_t {0}); // once
	// A level nobody played yet may ask for any pixel stage's: the other one's two sets.
	PSM_EQ(AddCounting(r, stages, CountingStages::All), size_t {2});
	PSM_EQ(AddCounting(r, stages, CountingStages::All), size_t {0});
	// Without the statistics (NPS5_PSM_LODSTATS=0) none is left, and all else is.
	PSM_EQ(AddCounting(off, stages, CountingStages::None), size_t {0});
	PSM_EQ(off.pipelines.size(), listed);
	PSM_EQ(off.shaders.size(), stages);
	PSM_CHECK(!off.pipeline_index.contains(seen.Key()));
	PSM_CHECK(off.usage[b.Key()].levels == std::vector<std::string> {"sky"});
}

// A clip space of -1 to 1 is corrected in the vertex stage.
PSM_TEST(a_clip_space_of_minus_one_names_the_fixed_vertex_stage) {
	auto  f     = List();
	auto& words = f.pipelines[0].words;
	// (Words(): the header, one colour, two stages, no buffers, then topology, 0, 1, 1, 1, *0*.)
	const size_t at = 6 + 1 + 1 + 2 * 6 + 1 + 1 + 5;
	words[at]       = 1;
	Records   r;
	ListStats s;
	FromPipelineList(f, r, s);
	PSM_EQ(r.pipelines.size(), size_t {1});
	PSM_EQ(r.shaders[0].variant, uint32_t(VariantFixupClip));
	PSM_EQ(r.shaders[1].variant, 0u);
}

PSM_TEST(every_blend_factor_has_a_metal_one) {
	for (uint32_t i = 0; i < 19; i++) {
		for (uint32_t k = 0; k < i; k++) PSM_CHECK(BlendFactorOf(i) != BlendFactorOf(k));
	}
	PSM_EQ(uint32_t(BlendFactorOf(99)), 0u);
}

PSM_TEST_MAIN()
