// psm-src: src/graphics/psm/psm_cache.cpp
// psm-src: src/graphics/psm/psm_cache_list.cpp
// psm-src: src/graphics/host_gpu/renderer/pipeline/pipelineList.cpp
// psm-flags: -DXXH_INLINE_ALL -Wno-invalid-offsetof /opt/homebrew/lib/libzstd.a
// The Vulkan renderer's pipeline lists as records of this renderer (psm_cache_list.h): synthetic
// lists.

#include "graphics/psm/psm_cache_list.h"
#include "graphics/psm/psm_cache_state.h"
#include "psm_test.h"

#include <string>

namespace Libs::Graphics::Psm {
bool FormatIsInteger(uint32_t f) {
	return f == 53 || f == 73; // (psm_pipeline.mm's, without Metal)
}
} // namespace Libs::Graphics::Psm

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

PSM_TEST(every_blend_factor_has_a_metal_one) {
	for (uint32_t i = 0; i < 19; i++) {
		for (uint32_t k = 0; k < i; k++) PSM_CHECK(BlendFactorOf(i) != BlendFactorOf(k));
	}
	PSM_EQ(uint32_t(BlendFactorOf(99)), 0u);
}

PSM_TEST_MAIN()
