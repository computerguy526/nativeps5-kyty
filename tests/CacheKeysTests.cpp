// nps5 cachekeys: pipeline key hygiene and the live-key diagnostic (synthetic data, no device).
//  1. Key padding: the pipeline journal / list record encoders
//  (GraphicsPipelineSnapshot::Serialize,
//     EncodePipelineJournalPayload, PermutationIdentity) give identical keys for equal state
//     whatever the padding bytes of the Vulkan structures hold (RyGT FIX-SGT-135, nxnative
//     6a3fe5bd1: garbage in unused bytes split keys).
//  2. KYTY_DIAG_LIVE_KEYS (pipeline/liveKeyDiag.h): naming the record words, the nearest row of a
//     live pipeline (same state, same stages, bindings, mip-statistics twin, one stage, none) and
//     the fields that differ.
#include "graphics/host_gpu/renderer/pipeline/liveKeyDiag.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineLibrary.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineList.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>
#include <xxhash.h>

using namespace Libs::Graphics;

static int g_failed = 0;
#define CHECK(expr)                                                                                \
	do {                                                                                           \
		if (!(expr)) {                                                                             \
			std::printf("CacheKeysTests: FAILED: %s (line %d)\n", #expr, __LINE__);                \
			++g_failed;                                                                            \
		}                                                                                          \
	} while (0)

namespace {

template <typename Handle>
Handle FakeHandle(uint64_t value) {
	return Handle(reinterpret_cast<typename Handle::CType>(value));
}

uint64_t HashOf(vk::ShaderModule module) {
	const auto value = reinterpret_cast<uint64_t>(static_cast<VkShaderModule>(module));
	return value == 0 ? 0 : value * 0x9E3779B97F4A7C15ull;
}

// A create info shaped like CreatePipelineInternal's (pipeline/shaders.cpp), owning its arrays.
struct Example {
	vk::Format colors[2] = {vk::Format::eR8G8B8A8Unorm, vk::Format::eR16G16B16A16Sfloat};
	vk::PipelineRenderingCreateInfo          rendering {};
	vk::PipelineShaderStageCreateInfo        stages[2] {};
	vk::VertexInputBindingDescription        binding {};
	vk::VertexInputAttributeDescription      attributes[2] {};
	vk::PipelineVertexInputStateCreateInfo   vertex_input {};
	vk::PipelineInputAssemblyStateCreateInfo input_assembly {};
	vk::PipelineViewportStateCreateInfo      viewport {};
	vk::PipelineRasterizationStateCreateInfo rasterization {};
	vk::PipelineMultisampleStateCreateInfo   multisample {};
	vk::PipelineDepthStencilStateCreateInfo  depth_stencil {};
	vk::PipelineColorBlendAttachmentState    blend[2] {};
	vk::PipelineColorBlendStateCreateInfo    color_blend {};
	vk::DynamicState                   dynamic_states[2] = {vk::DynamicState::eViewportWithCount,
	                                                        vk::DynamicState::eScissorWithCount};
	vk::PipelineDynamicStateCreateInfo dynamic {};
	vk::GraphicsPipelineCreateInfo     info {};

	Example() {
		rendering.colorAttachmentCount    = 2;
		rendering.pColorAttachmentFormats = colors;
		rendering.depthAttachmentFormat   = vk::Format::eD32Sfloat;
		stages[0].stage                   = vk::ShaderStageFlagBits::eVertex;
		stages[0].module                  = FakeHandle<vk::ShaderModule>(0x1000);
		stages[0].pName                   = "main";
		stages[1].stage                   = vk::ShaderStageFlagBits::eFragment;
		stages[1].module                  = FakeHandle<vk::ShaderModule>(0x2000);
		stages[1].pName                   = "main";
		binding       = vk::VertexInputBindingDescription {0, 48, vk::VertexInputRate::eVertex};
		attributes[0] = vk::VertexInputAttributeDescription {0, 0, vk::Format::eR32G32B32Sfloat, 0};
		attributes[1] = vk::VertexInputAttributeDescription {3, 0, vk::Format::eR8G8B8A8Unorm, 36};
		vertex_input.vertexBindingDescriptionCount   = 1;
		vertex_input.pVertexBindingDescriptions      = &binding;
		vertex_input.vertexAttributeDescriptionCount = 2;
		vertex_input.pVertexAttributeDescriptions    = attributes;
		input_assembly.topology                      = vk::PrimitiveTopology::eTriangleList;
		viewport.viewportCount                       = 1;
		viewport.scissorCount                        = 1;
		rasterization.polygonMode                    = vk::PolygonMode::eFill;
		rasterization.cullMode                       = vk::CullModeFlagBits::eBack;
		rasterization.lineWidth                      = 1.0f;
		multisample.rasterizationSamples             = vk::SampleCountFlagBits::e1;
		multisample.minSampleShading                 = 1.0f;
		depth_stencil.maxDepthBounds                 = 1.0f;
		blend[0].blendEnable                         = VK_TRUE;
		blend[0].srcColorBlendFactor                 = vk::BlendFactor::eSrcAlpha;
		blend[0].dstColorBlendFactor                 = vk::BlendFactor::eOneMinusSrcAlpha;
		blend[0].colorWriteMask = vk::ColorComponentFlagBits::eR | vk::ColorComponentFlagBits::eA;
		blend[1].colorWriteMask = vk::ColorComponentFlagBits::eG;
		color_blend.logicOp     = vk::LogicOp::eCopy;
		color_blend.attachmentCount = 2;
		color_blend.pAttachments    = blend;
		dynamic.dynamicStateCount   = 2;
		dynamic.pDynamicStates      = dynamic_states;
		info.pNext                  = &rendering;
		info.stageCount             = 2;
		info.pStages                = stages;
		info.pVertexInputState      = &vertex_input;
		info.pInputAssemblyState    = &input_assembly;
		info.pViewportState         = &viewport;
		info.pRasterizationState    = &rasterization;
		info.pMultisampleState      = &multisample;
		info.pDepthStencilState     = &depth_stencil;
		info.pColorBlendState       = &color_blend;
		info.pDynamicState          = &dynamic;
		info.layout                 = FakeHandle<vk::PipelineLayout>(0x77);
		info.basePipelineIndex      = -1;
	}
};

// An Example built in storage that was filled with `fill` first: every padding byte of every
// Vulkan structure keeps that value (members are initialized one by one).
struct Placed {
	explicit Placed(uint8_t fill) {
		std::memset(storage, fill, sizeof(storage));
		example = new (storage) Example();
	}
	~Placed() { example->~Example(); }
	alignas(Example) unsigned char storage[sizeof(Example)];
	Example* example = nullptr;
};

// Snapshot words + layout signature (DescribeGraphicsPipeline, pipelineCache.cpp), and the content
// key.
std::vector<uint32_t> Words(const vk::GraphicsPipelineCreateInfo& info,
                            uint32_t* snapshot_words = nullptr, bool list_row = false) {
	const auto            snapshot = GraphicsPipelineSnapshot::Capture(info, true);
	std::vector<uint32_t> words;
	if (snapshot == nullptr || !snapshot->Serialize(words, HashOf)) return {};
	if (list_row) {
		// A list row stores module hashes as 0 (Pipeline::words): clear the words Describe marks.
		const auto fields = LiveKeyDiag::Describe(words, static_cast<uint32_t>(words.size()));
		for (size_t i = 0; i < fields.size() && i < words.size(); i++) {
			if (fields[i].module) words[i] = 0;
		}
	}
	if (snapshot_words != nullptr) *snapshot_words = static_cast<uint32_t>(words.size());
	const uint32_t signature[] = {1, 0, 0x11, 128, 0, 6, 1, 0x11};
	words.push_back(static_cast<uint32_t>(std::size(signature)));
	words.insert(words.end(), std::begin(signature), std::end(signature));
	return words;
}

uint64_t ContentKey(const std::vector<uint32_t>& words) {
	return XXH3_64bits(words.data(), words.size() * sizeof(uint32_t));
}

bool Names(const std::vector<LiveKeyDiag::Difference>& d, const char* name) {
	for (const auto& x: d)
		if (x.name == name) return true;
	return false;
}

void KeyPadding() {
	Placed     zero(0x00), garbage(0xA5), other(0x5A);
	uint32_t   sw0 = 0, sw1 = 0;
	const auto w0 = Words(zero.example->info, &sw0);
	const auto w1 = Words(garbage.example->info, &sw1);
	const auto w2 = Words(other.example->info);
	CHECK(!w0.empty());
	// The structures really differ in their padding bytes only (sType is followed by 4 bytes before
	// pNext).
	CHECK(std::memcmp(&zero.example->stages[0], &garbage.example->stages[0],
	                  sizeof(vk::PipelineShaderStageCreateInfo)) != 0);
	CHECK(zero.example->stages[0] == garbage.example->stages[0]);
	CHECK(w0 == w1 && w0 == w2 && sw0 == sw1);
	CHECK(ContentKey(w0) == ContentKey(w1));
	// The journal record payload of the same state: identical bytes.
	const std::vector<std::pair<uint64_t, uint64_t>> ids {{0x11, 0xb1}, {0x22, 0xb2}};
	const auto p0 = EncodePipelineJournalPayload("level_a", w0, sw0, ids);
	const auto p1 = EncodePipelineJournalPayload("level_a", w1, sw1, ids);
	CHECK(p0 == p1);
	PipelineJournalPayload decoded;
	CHECK(DecodePipelineJournalPayload(p0, decoded));
	CHECK(decoded.words == w0 && decoded.snapshot_words == sw0 && decoded.identities == ids);
	// A copy of the create info structs (Capture copies them by assignment) serializes the same.
	Example copy                                   = *garbage.example;
	copy.info.pNext                                = &copy.rendering;
	copy.rendering.pColorAttachmentFormats         = copy.colors;
	copy.info.pStages                              = copy.stages;
	copy.vertex_input.pVertexBindingDescriptions   = &copy.binding;
	copy.vertex_input.pVertexAttributeDescriptions = copy.attributes;
	copy.info.pVertexInputState                    = &copy.vertex_input;
	copy.info.pInputAssemblyState                  = &copy.input_assembly;
	copy.info.pViewportState                       = &copy.viewport;
	copy.info.pRasterizationState                  = &copy.rasterization;
	copy.info.pMultisampleState                    = &copy.multisample;
	copy.info.pDepthStencilState                   = &copy.depth_stencil;
	copy.color_blend.pAttachments                  = copy.blend;
	copy.info.pColorBlendState                     = &copy.color_blend;
	copy.dynamic.pDynamicStates                    = copy.dynamic_states;
	copy.info.pDynamicState                        = &copy.dynamic;
	CHECK(Words(copy.info) == w0);
	// A real state change does change the key (the test sees state, not just bytes).
	copy.blend[1].colorWriteMask = vk::ColorComponentFlagBits::eB;
	CHECK(Words(copy.info) != w0);

	// Permutation identity: only the values count, not where they are stored.
	const std::vector<uint32_t> state_a {1, 2, 3};
	const uint32_t              state_b[] = {1, 2, 3};
	const std::vector<uint8_t>  spec_a {9, 8, 7, 6, 5};
	std::vector<uint8_t>        spec_b;
	spec_b.reserve(64);
	spec_b = {9, 8, 7, 6, 5};
	CHECK(PermutationIdentity(1, 0xabc, 4, 100, 64, 0, false, 12, state_a, spec_a) ==
	      PermutationIdentity(1, 0xabc, 4, 100, 64, 0, false, 12, state_b, spec_b));
	CHECK(PermutationIdentity(1, 0xabc, 4, 100, 64, 0, false, 12, state_a, spec_a) !=
	      PermutationIdentity(1, 0xabc, 4, 100, 64, 0, true, 12, state_a, spec_a));
}

void LiveKeys() {
	using namespace LiveKeyDiag;
	Example    base;
	uint32_t   sw         = 0;
	const auto live_words = Words(base.info, &sw);
	CHECK(!live_words.empty());

	// Describe: the walk places every word (no "word[...]" names), module hashes are marked.
	const auto fields = Describe(live_words, sw);
	CHECK(fields.size() == live_words.size());
	size_t modules = 0, unplaced = 0;
	bool   layout = false, blend0 = false;
	for (const auto& f: fields) {
		modules += f.module ? 1 : 0;
		unplaced += f.name.starts_with("word[") ? 1 : 0;
		layout |= f.name == "layout.size";
		blend0 |= f.name == "blend[0].srcColor";
	}
	CHECK(modules == 4 && unplaced == 0 && layout && blend0);
	// Malformed snapshot words are named by position, the layout still by name.
	{
		std::vector<uint32_t> bad = live_words;
		bad[0]                    = 0x12345678u;
		const auto f              = Describe(bad, sw);
		CHECK(f.size() == bad.size() && f[0].name == "word[0]" && f[sw].name == "layout.size");
	}

	const Identities live_ids {{0x11, 0xb1}, {0x22, 0xb2}};
	Index            index;
	// An unrelated row.
	{
		Example  other;
		uint32_t s                 = 0;
		other.blend[0].blendEnable = VK_FALSE;
		index.Add({.key            = 0x0f,
		           .identities     = {{0x91, 0xb1}, {0x92, 0xb2}},
		           .words          = Words(other.info, &s),
		           .snapshot_words = s,
		           .source         = "list"});
	}
	CHECK(index.Find(live_ids, live_words, sw).match == Match::None);
	CHECK(index.Find(live_ids, live_words, sw).nearest == nullptr);

	// Same pixel stage only, then same vertex stage only.
	{
		uint32_t s = 0;
		index.Add({.key            = 0x1f,
		           .identities     = {{0x81, 0xb1}, {0x22, 0xb2}},
		           .words          = Words(base.info, &s),
		           .snapshot_words = s,
		           .source         = "list"});
	}
	CHECK(index.Find(live_ids, live_words, sw).match == Match::SameLast);
	{
		uint32_t s = 0;
		index.Add({.key            = 0x2f,
		           .identities     = {{0x11, 0xb1}, {0x82, 0xb2}},
		           .words          = Words(base.info, &s),
		           .snapshot_words = s,
		           .source         = "journal"});
	}
	{
		const auto r = index.Find(live_ids, live_words, sw);
		CHECK(r.match == Match::SameFirst && r.nearest != nullptr && r.nearest->key == 0x2f);
	}
	// The pixel stage's other mip-statistics form (KYTY_PIPELINE_LIST_TWINS).
	{
		uint32_t s = 0;
		index.Add({.key            = 0x3f,
		           .identities     = {{0x11, 0xb1}, {0x22 ^ TwinSalt, 0xb2}},
		           .words          = Words(base.info, &s),
		           .snapshot_words = s,
		           .source         = "list"});
	}
	{
		const auto r = index.Find(live_ids, live_words, sw);
		CHECK(r.match == Match::Twin && r.nearest->key == 0x3f && r.differences.empty());
		const auto line = Format(0x1234, live_ids, r);
		CHECK(line.find("twin") != std::string::npos &&
		      line.find("stage 1 identity") != std::string::npos);
	}
	// The same shaders, another bindings hash.
	{
		uint32_t s = 0;
		index.Add({.key            = 0x4f,
		           .identities     = {{0x11, 0xb1}, {0x22, 0xbb}},
		           .words          = Words(base.info, &s),
		           .snapshot_words = s,
		           .source         = "list"});
	}
	{
		const auto r = index.Find(live_ids, live_words, sw);
		CHECK(r.match == Match::Bindings && r.nearest->key == 0x4f);
		CHECK(Format(0x1234, live_ids, r).find("stage 1 bindings") != std::string::npos);
	}
	// Same stages, the state differs in two fields: the nearest row is the one with fewer
	// differences.
	{
		Example  far;
		uint32_t s                       = 0;
		far.blend[0].srcColorBlendFactor = vk::BlendFactor::eOne;
		far.colors[1]                    = vk::Format::eR8G8B8A8Unorm;
		far.rasterization.cullMode       = vk::CullModeFlagBits::eNone;
		index.Add({.key            = 0x5f,
		           .identities     = live_ids,
		           .words          = Words(far.info, &s),
		           .snapshot_words = s,
		           .source         = "list"});
		Example near_row;
		near_row.blend[0].srcColorBlendFactor = vk::BlendFactor::eOne;
		near_row.colors[1]                    = vk::Format::eR8G8B8A8Unorm;
		index.Add({.key            = 0x6f,
		           .identities     = live_ids,
		           .words          = Words(near_row.info, &s),
		           .snapshot_words = s,
		           .source         = "predicted"});
	}
	{
		const auto r = index.Find(live_ids, live_words, sw);
		CHECK(r.match == Match::SameStages && r.nearest->key == 0x6f);
		CHECK(r.differences.size() == 2);
		CHECK(Names(r.differences, "blend[0].srcColor") && Names(r.differences, "color[1].format"));
		const auto line = Format(0x1234, live_ids, r);
		CHECK(line.find("same shader pair, state differs") != std::string::npos);
		CHECK(line.find("nearest predicted row 000000000000006f") != std::string::npos);
		CHECK(line.find("blend[0].srcColor=") != std::string::npos &&
		      line.find("color[1].format=") != std::string::npos);
		CHECK(line.find("2 field(s) differ") != std::string::npos);
	}
	// A list row (module hashes 0) of exactly this state: "not built by the replay", no field
	// differs.
	{
		uint32_t s = 0;
		index.Add({.key            = 0x7f,
		           .identities     = live_ids,
		           .words          = Words(base.info, &s, true),
		           .snapshot_words = s,
		           .source         = "list"});
		const auto r = index.Find(live_ids, live_words, sw);
		CHECK(r.match == Match::SameState && r.nearest->key == 0x7f && r.differences.empty());
	}
	// A different attachment count: the extra fields are named on both sides.
	{
		Example one;
		one.rendering.colorAttachmentCount = 1;
		one.color_blend.attachmentCount    = 1;
		uint32_t   s                       = 0;
		const auto w                       = Words(one.info, &s);
		const auto d                       = Diff(Describe(live_words, sw), Describe(w, s));
		CHECK(Names(d, "color.count") && Names(d, "color[1].format") &&
		      Names(d, "blend[1].writeMask"));
	}
	// Empty identities: no search.
	CHECK(index.Find({}, live_words, sw).nearest == nullptr);
	// Through the journal payload the words read back the same.
	{
		const auto             payload = EncodePipelineJournalPayload("", live_words, sw, live_ids);
		PipelineJournalPayload decoded;
		CHECK(DecodePipelineJournalPayload(payload, decoded, PipelineJournalStagesMax));
		CHECK(index.Find(decoded.identities, decoded.words, decoded.snapshot_words).match ==
		      Match::SameState);
	}
	CHECK(index.Size() == 8);
}

} // namespace

int main() {
	static_assert(LiveKeyDiag::TwinSalt == PlainModuleIdentitySalt);
	KeyPadding();
	LiveKeys();
	if (g_failed == 0) std::printf("CacheKeysTests: all passed\n");
	return g_failed == 0 ? 0 : 1;
}
