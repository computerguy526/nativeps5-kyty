// psm-src: src/graphics/psm/psm_cache.cpp
// psm-flags: -DXXH_INLINE_ALL
// Identity of shaders and pipelines (psm_cache.h, psm_cache_state.h): what must change a key, what
// must not. Synthetic values.

#include "graphics/psm/psm_cache.h"
#include "graphics/psm/psm_cache_state.h"
#include "psm_test.h"

#include <functional>
#include <set>
#include <string>

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;
using namespace Libs::Graphics::Psm::Cache;

namespace {

struct Guest {
	uint32_t              stage = 1;
	uint64_t              hash  = 0x1122334455667788ull;
	uint32_t              user_data = 8, code_size = 100, wave = 32, base = 8, push = 0;
	std::vector<uint32_t> state {1, 2, 3};
	std::vector<uint8_t>  spec {9, 8, 7};
	[[nodiscard]] uint64_t Key() const { return GuestShader(stage, hash, user_data, code_size, wave, base, push, state, spec); }
};

PipelineKey SampleKey() {
	PipelineKey key {};
	key.vertex_key          = 11;
	key.fragment_key        = 22;
	key.color_format[0]     = 70;
	key.color_format[1]     = 115;
	key.depth_format        = 252;
	key.samples             = 1;
	key.blend[0].write_mask = 15;
	key.blend[1].write_mask = 7;
	key.blend[1].enable     = 1;
	key.blend[1].src        = 4;
	key.blend[1].dst        = 5;
	key.blend[1].asrc       = 1;
	key.attributes[0].format  = 30;
	key.attributes[0].binding = 2;
	key.attributes[1].format  = 29;
	key.attributes[1].offset  = 12;
	key.attributes[1].binding = 2;
	key.buffers[2].used       = 1;
	key.buffers[2].stride     = 20;
	key.buffers[2].step       = 1;
	return key;
}

} // namespace

// The same guest shader in any session, build or on any machine is the same number: a fixed vector.
PSM_TEST(guest_key_is_fixed) {
	PSM_EQ(Guest {}.Key(), Guest {}.Key());
	const auto once = Guest {}.Key();
	for (int i = 0; i < 3; i++) {
		Guest g; // other storage, same contents
		g.state.reserve(1000);
		g.spec.reserve(1000);
		PSM_EQ(g.Key(), once);
	}
	ShaderRecord r {0x0123456789abcdefull, 7, 2, VariantRectList, 5};
	PSM_EQ(r.Key(), (ShaderRecord {0x0123456789abcdefull, 7, 2, VariantRectList, 5}.Key()));
}

PSM_TEST(guest_key_changes_with_every_guest_input) {
	const std::vector<std::pair<const char*, std::function<void(Guest&)>>> changes {
	    {"stage", [](Guest& g) { g.stage = 2; }},
	    {"program", [](Guest& g) { g.hash ^= 1; }},
	    {"program high half", [](Guest& g) { g.hash ^= 1ull << 63u; }},
	    {"user data", [](Guest& g) { g.user_data++; }},
	    {"code size", [](Guest& g) { g.code_size++; }},
	    {"wave size", [](Guest& g) { g.wave = 64; }},
	    {"user data base", [](Guest& g) { g.base = 0; }},
	    {"push cursor", [](Guest& g) { g.push = 4; }},
	    {"static state word", [](Guest& g) { g.state[1] = 9; }},
	    {"static state length", [](Guest& g) { g.state.push_back(0); }},
	    {"specialization byte", [](Guest& g) { g.spec[0] = 1; }},
	    {"specialization length", [](Guest& g) { g.spec.push_back(0); }},
	    {"no specialization", [](Guest& g) { g.spec.clear(); }},
	};
	std::set<uint64_t> seen {Guest {}.Key()};
	for (const auto& [name, change]: changes) {
		Guest g;
		change(g);
		if (!seen.insert(g.Key()).second) {
			PsmTest::Fail(__FILE__, __LINE__, name);
		}
		PsmTest::Checks()++;
	}
}

PSM_TEST(shader_record_key) {
	const ShaderRecord base {100, 200, 2, 0, 0};
	auto               r = base;
	r.program            = 201; // information only
	PSM_EQ(r.Key(), base.Key());
	std::set<uint64_t> seen {base.Key()};
	for (const auto& other: {ShaderRecord {101, 200, 2, 0, 0}, ShaderRecord {100, 200, 1, 0, 0},
	                         ShaderRecord {100, 200, 2, VariantRectList, 0}, ShaderRecord {100, 200, 2, VariantFlipY, 0},
	                         ShaderRecord {100, 200, 2, 0, 1}}) {
		PSM_CHECK(seen.insert(other.Key()).second);
	}
}

// Our own options are in no record: only the guest's variants are.
PSM_TEST(our_options_are_not_in_a_record) {
	for (const uint32_t flag: {uint32_t(ShaderFlagUnchecked), uint32_t(ShaderFlagFastHalf), uint32_t(ShaderFlagNearUnchecked),
	                           uint32_t(ShaderFlagConstantReads), uint32_t(ShaderFlagWaveAll)}) {
		PSM_EQ(VariantOf(flag), 0u);
		PSM_EQ(VariantOf(flag | ShaderFlagRectList), uint32_t(VariantRectList));
	}
	for (const uint32_t flag: {uint32_t(ShaderFlagFixupClipSpace), uint32_t(ShaderFlagFlipY), uint32_t(ShaderFlagRectList),
	                           uint32_t(ShaderFlagRayLimit), uint32_t(ShaderFlagNoDepthExport)}) {
		PSM_CHECK(VariantOf(flag) != 0);
		PSM_EQ(FlagsOf(VariantOf(flag)), flag);
	}
}

// NPS5_PSM_DROP_DEPTH_EXPORT's pixel variant is a record of its own (a prepare builds it, not the program with the depth export
// that Metal refuses without a depth target), and a program without the flag keeps its old record.
PSM_TEST(no_depth_export_is_a_variant_of_its_own) {
	PSM_EQ(VariantOf(ShaderFlagNoDepthExport), uint32_t(VariantNoDepthExport));
	PSM_EQ(VariantOf(ShaderFlagNoDepthExport | ShaderFlagRectList), uint32_t(VariantNoDepthExport | VariantRectList));
	PSM_EQ(VariantOf(0), 0u);
	const ShaderRecord base {100, 200, 4, 0, 0}, dropped {100, 200, 4, VariantNoDepthExport, 0};
	PSM_CHECK(base.Key() != dropped.Key());
	PSM_EQ(FlagsOf(dropped.variant), uint32_t(ShaderFlagNoDepthExport));
	PSM_EQ(FlagsOf(base.variant), 0u);
}

// What Metal does not read leaves the key as it is.
PSM_TEST(pipeline_state_ignores_what_metal_does_not_read) {
	const auto reference = NormalizeKey(SampleKey());
	const std::vector<std::pair<const char*, std::function<void(PipelineKey&)>>> changes {
	    {"blend of a slot without a target", [](PipelineKey& k) { k.blend[5] = {15, 1, 2, 3, 1, 4, 5, 1}; }},
	    {"factors of a slot that does not blend", [](PipelineKey& k) { k.blend[0].src = 3; k.blend[0].dst = 4; k.blend[0].aop = 2; }},
	    {"a vertex buffer no attribute reads", [](PipelineKey& k) { k.buffers[7] = {64, 1, 1}; }},
	    {"an attribute without a format", [](PipelineKey& k) { k.attributes[9].offset = 44; k.attributes[9].binding = 3; }},
	    {"alpha to coverage of one sample", [](PipelineKey& k) { k.alpha_to_coverage = 1; }},
	    {"sample count 0", [](PipelineKey& k) { k.samples = 0; }},
	};
	for (const auto& [name, change]: changes) {
		auto key = SampleKey();
		change(key);
		PsmTest::Checks()++;
		if (!(NormalizeKey(key) == reference) || EncodeState(key) != EncodeState(SampleKey())) {
			PsmTest::Fail(__FILE__, __LINE__, name);
		}
	}
	// Once more changes nothing.
	PSM_CHECK(NormalizeKey(reference) == reference);
}

PSM_TEST(pipeline_state_changes_with_what_metal_reads) {
	const std::vector<std::pair<const char*, std::function<void(PipelineKey&)>>> changes {
	    {"colour format", [](PipelineKey& k) { k.color_format[0] = 80; }},
	    {"one more target", [](PipelineKey& k) { k.color_format[4] = 70; }},
	    {"depth format", [](PipelineKey& k) { k.depth_format = 260; }},
	    {"stencil format", [](PipelineKey& k) { k.stencil_format = 260; }},
	    {"samples", [](PipelineKey& k) { k.samples = 4; }},
	    {"topology", [](PipelineKey& k) { k.topology = 2; }},
	    {"mesh", [](PipelineKey& k) { k.mesh = 1; }},
	    {"write mask", [](PipelineKey& k) { k.blend[0].write_mask = 1; }},
	    {"no writes", [](PipelineKey& k) { k.blend[0].write_mask = 0; }},
	    {"blending on", [](PipelineKey& k) { k.blend[0].enable = 1; }},
	    {"blending off", [](PipelineKey& k) { k.blend[1].enable = 0; }},
	    {"blend factor", [](PipelineKey& k) { k.blend[1].dst = 1; }},
	    {"blend operation", [](PipelineKey& k) { k.blend[1].op = 2; }},
	    {"alpha factor", [](PipelineKey& k) { k.blend[1].asrc = 0; }},
	    {"alpha operation", [](PipelineKey& k) { k.blend[1].aop = 3; }},
	    {"stride", [](PipelineKey& k) { k.buffers[2].stride = 24; }},
	    {"step", [](PipelineKey& k) { k.buffers[2].step = 2; }},
	    {"attribute format", [](PipelineKey& k) { k.attributes[0].format = 31; }},
	    {"attribute offset", [](PipelineKey& k) { k.attributes[0].offset = 4; }},
	    {"attribute buffer", [](PipelineKey& k) { k.attributes[1].binding = 3; k.buffers[3] = {20, 1, 1}; }},
	    {"one attribute less", [](PipelineKey& k) { k.attributes[1].format = 0; }},
	};
	std::set<StateWords> seen {EncodeState(SampleKey())};
	for (const auto& [name, change]: changes) {
		auto key = SampleKey();
		change(key);
		PsmTest::Checks()++;
		if (!seen.insert(EncodeState(key)).second) {
			PsmTest::Fail(__FILE__, __LINE__, name);
		}
	}
}

// Nothing is written without a pixel stage, so blending cannot tell two such keys apart.
PSM_TEST(depth_only_and_mesh_normal_forms) {
	auto a = SampleKey(), b = SampleKey();
	a.fragment_key = b.fragment_key = 0;
	b.blend[0].write_mask = 3;
	b.blend[1].src        = 9;
	PSM_CHECK(NormalizeKey(a) == NormalizeKey(b));
	a = SampleKey();
	b = SampleKey();
	a.mesh = b.mesh = 1;
	b.topology            = 1;
	b.attributes[4].format = 3;
	b.buffers[0].used      = 1;
	PSM_CHECK(NormalizeKey(a) == NormalizeKey(b));
	// Coverage with more samples counts.
	a = SampleKey();
	a.samples = 4;
	b = a;
	b.alpha_to_coverage = 1;
	PSM_CHECK(!(NormalizeKey(a) == NormalizeKey(b)));
}

// A key from another renderer's list becomes a draw's: what the vertex stage reads, and constant
// buffers of a size.
PSM_TEST(a_lists_vertex_input_becomes_a_draws) {
	auto key = SampleKey(); // attribute 0 float3 and 1 float2 (at 12) in buffer 2
	SettleVertexInput(key, 3);
	PSM_CHECK(key == SampleKey());
	SettleVertexInput(key, 1); // the stage reads no attribute 1
	PSM_EQ(uint32_t(key.attributes[1].format), 0u);
	PSM_EQ(uint32_t(key.buffers[2].stride), 20u); // the draw's own stride stays
	key.attributes[3] = {4, 8, 5}; // three bytes at 4 of a constant buffer
	key.buffers[5]    = {0, 0, 1};
	key.buffers[6]    = {16, 1, 1}; // nothing reads it
	SettleVertexInput(key, 9);
	PSM_EQ(uint32_t(key.buffers[5].stride), 8u);
	PSM_EQ(uint32_t(key.buffers[5].step), 0u);
	PSM_EQ(uint32_t(key.buffers[6].used), 0u);
	SettleVertexInput(key, 0);
	PSM_CHECK(NormalizeKey(key).buffers[2].used == 0 && KeyProblem(key) == nullptr);
	PSM_EQ(VertexFormatBytes(30), 12u); // float3
	PSM_EQ(VertexFormatBytes(24), 8u);  // short4 normalized
	PSM_EQ(VertexFormatBytes(53), 2u);  // half
	PSM_EQ(VertexFormatBytes(55), 4u);
	PSM_EQ(VertexFormatBytes(56), 0u);
	PSM_EQ(VertexFormatBytes(43), 0u);
}

// What Metal ends the process for is refused before it is asked.
PSM_TEST(keys_that_metal_would_not_take) {
	PSM_CHECK(KeyProblem(SampleKey()) == nullptr);
	auto key              = SampleKey();
	key.buffers[2].stride = 0;
	PSM_CHECK(KeyProblem(key) != nullptr);
	key.mesh = 1; // (a mesh pipeline has no vertex input)
	PSM_CHECK(KeyProblem(key) == nullptr);
	key                   = SampleKey();
	key.buffers[2].stride = 16; // attribute 1 ends at 20
	PSM_CHECK(KeyProblem(key) != nullptr);
	key.buffers[2].stride = 21;
	PSM_CHECK(KeyProblem(key) != nullptr);
	key                      = SampleKey();
	key.attributes[0].format = 200;
	PSM_CHECK(KeyProblem(key) != nullptr);
	// Two blend sources: with one colour target only.
	for (uint8_t factor = 0; factor < 20; factor++) {
		for (int place = 0; place < 4; place++) {
			PipelineKey k {};
			k.fragment_key    = 1;
			k.color_format[0] = 70;
			k.blend[0]        = {15, 1, 1, 0, 0, 1, 0, 0};
			(place == 0 ? k.blend[0].src : place == 1 ? k.blend[0].dst : place == 2 ? k.blend[0].asrc : k.blend[0].adst) = factor;
			PSM_CHECK(KeyProblem(k) == nullptr);
			k.color_format[3] = 115; // (not written)
			PSM_CHECK((KeyProblem(k) != nullptr) == (factor >= 15 && factor <= 18));
			k.blend[0].enable = 0;
			PSM_CHECK(KeyProblem(k) == nullptr);
		}
	}
}

PSM_TEST(state_words_round_trip) {
	const auto  key = NormalizeKey(SampleKey());
	PipelineKey back;
	PSM_CHECK(DecodeState(EncodeState(key), back));
	back.vertex_key   = key.vertex_key;
	back.fragment_key = key.fragment_key;
	PSM_CHECK(back == key);
	// The shaders are not in the words.
	auto other         = key;
	other.vertex_key   = 99;
	PSM_CHECK(EncodeState(other) == EncodeState(key));
}

PSM_TEST(damaged_state_words_are_refused) {
	const auto  words = EncodeState(SampleKey());
	PipelineKey back;
	for (size_t n = 0; n < words.size(); n++) {
		PSM_CHECK(!DecodeState(std::span(words).first(n), back));
	}
	auto longer = words;
	longer.push_back(0);
	PSM_CHECK(!DecodeState(longer, back));
	auto version = words;
	version[0]   = StateVersion + 1;
	PSM_CHECK(!DecodeState(version, back));
	auto wild = words;
	for (auto& w: wild) {
		w = 0xffffffffu;
	}
	PSM_CHECK(!DecodeState(wild, back));
}

PSM_TEST(state_words_have_names) {
	const auto fields = DescribeState(EncodeState(SampleKey()));
	PSM_EQ(fields.size(), EncodeState(SampleKey()).size());
	std::set<std::string> names;
	for (const auto& f: fields) {
		PSM_CHECK(names.insert(f.name).second);
	}
	PSM_CHECK(names.contains("color[1].src"));
	PSM_CHECK(names.contains("buffer[2].stride"));
	PSM_CHECK(DescribeState({1, 2, 3}).empty());
}

PSM_TEST(pipeline_record_key) {
	const PipelineRecord base {1, 2, EncodeState(SampleKey())};
	PSM_EQ(base.Key(), (PipelineRecord {1, 2, EncodeState(SampleKey())}.Key()));
	auto state = SampleKey();
	state.samples = 2;
	std::set<uint64_t> seen {base.Key()};
	PSM_CHECK(seen.insert(PipelineRecord {3, 2, base.state}.Key()).second);
	PSM_CHECK(seen.insert(PipelineRecord {1, 3, base.state}.Key()).second);
	PSM_CHECK(seen.insert(PipelineRecord {2, 1, base.state}.Key()).second);
	PSM_CHECK(seen.insert(PipelineRecord {1, 0, base.state}.Key()).second);
	PSM_CHECK(seen.insert(PipelineRecord {1, 2, EncodeState(state)}.Key()).second);
}

PSM_TEST(a_live_build_names_what_differs) {
	Records            known;
	const ShaderRecord vs {10, 1000, 1, 0, 0}, ps {20, 2000, 2, 0, 0};
	known.Add(vs);
	known.Add(ps);
	known.Add(PipelineRecord {vs.Key(), ps.Key(), EncodeState(SampleKey())});
	auto key               = SampleKey();
	key.blend[1].src       = 9;
	key.blend[0].write_mask = 1;
	auto text = ExplainMiss(PipelineRecord {vs.Key(), ps.Key(), EncodeState(key)}, known, DescribeState);
	PSM_CHECK(text.find("2 field(s) differ") != std::string::npos);
	PSM_CHECK(text.find("color[1].src=9 (known: 4)") != std::string::npos);
	PSM_CHECK(text.find("color[0].writeMask=1 (known: 15)") != std::string::npos);
	text = ExplainMiss(PipelineRecord {vs.Key(), 77, EncodeState(key)}, known, DescribeState);
	PSM_CHECK(text.find("1 with the vertex stage") != std::string::npos);
	text = ExplainMiss(PipelineRecord {76, 77, EncodeState(key)}, known, DescribeState);
	PSM_CHECK(text.find("names either stage") != std::string::npos);
	text = ExplainMiss(ShaderRecord {20, 2000, 2, 0, 6}, known);
	PSM_CHECK(text.find("missing=6 (known: 0)") != std::string::npos);
	text = ExplainMiss(ShaderRecord {21, 2000, 2, 0, 0}, known);
	PSM_CHECK(text.find("other guest state") != std::string::npos);
	text = ExplainMiss(ShaderRecord {30, 3000, 2, 0, 0}, known);
	PSM_CHECK(text.find("no record names") != std::string::npos);
	text = ExplainMiss(ps, known);
	PSM_CHECK(text.find("not in the store") != std::string::npos);
}

PSM_TEST_MAIN()
