// kyty_pipeline_list predict (tools/pipeline-list/predictClone.h) and the predicted level of a list
// (pipelineList.h, PipelineList::IsPredictedLevels):
//  - clone mode: a group member the list does not hold takes the source row and permutations of a drawn member of its
//    group with the same class (with its own code hashes) and one pipeline per pipeline of every drawn member; vertex
//    stage = its pair partner when the list has it as a vertex stage, else the donor's; no class donor / no code = not
//    predicted; groups without a drawn member give nothing; duplicates and the cap;
//  - the side-car tables parse (group key, chunk kinds, classes, bad rows, missing headers);
//  - the output round-trips and merges with the list, the predicted level surviving the merge (and dropping out for a
//    record merged with a recorded one).
// Synthetic data only: pseudo-random "code", no game bytes.
#include "graphics/host_gpu/renderer/pipeline/generatedStage.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineLibrary.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineList.h"
#include "predictClone.h"

#include <cstdint>
#include <cstdio>
#include <map>
#include <random>
#include <string>
#include <vector>
#include <xxhash.h>

using namespace Libs::Graphics;
using PipelineList::Hash128;

static int g_failed = 0;
#define CHECK(expr)                                                                         \
	do {                                                                                    \
		if (!(expr)) {                                                                      \
			std::printf("PipelinePredictTests: FAILED: %s (line %d)\n", #expr, __LINE__); \
			++g_failed;                                                                     \
		}                                                                                   \
	} while (0)

namespace {

template <typename Handle>
Handle FakeHandle(uint64_t value) {
	return Handle(reinterpret_cast<typename Handle::CType>(value));
}

// Snapshot words of a minimal two-stage create info (as CreatePipelineInternal shapes it), module hashes cleared as a
// list stores them, then a layout signature. `cull` varies the state.
std::vector<uint32_t> StateWords(uint32_t& snapshot_words, bool cull) {
	vk::Format                               colors[1] = {vk::Format::eR8G8B8A8Unorm};
	vk::PipelineRenderingCreateInfo          rendering {};
	vk::PipelineShaderStageCreateInfo        stages[2] {};
	vk::VertexInputAttributeDescription      attribute {0, 0, vk::Format::eR32G32B32Sfloat, 0};
	vk::VertexInputBindingDescription        binding {0, 12, vk::VertexInputRate::eVertex};
	vk::PipelineVertexInputStateCreateInfo   vertex_input {};
	vk::PipelineInputAssemblyStateCreateInfo input_assembly {};
	vk::PipelineViewportStateCreateInfo      viewport {};
	vk::PipelineRasterizationStateCreateInfo rasterization {};
	vk::PipelineMultisampleStateCreateInfo   multisample {};
	vk::PipelineColorBlendAttachmentState    blend {};
	vk::PipelineColorBlendStateCreateInfo    color_blend {};
	vk::DynamicState dynamic_states[2] = {vk::DynamicState::eViewportWithCount, vk::DynamicState::eScissorWithCount};
	vk::PipelineDynamicStateCreateInfo dynamic {};
	vk::GraphicsPipelineCreateInfo     info {};
	rendering.colorAttachmentCount               = 1;
	rendering.pColorAttachmentFormats            = colors;
	stages[0].stage                              = vk::ShaderStageFlagBits::eVertex;
	stages[0].module                             = FakeHandle<vk::ShaderModule>(0x1000);
	stages[0].pName                              = "main";
	stages[1].stage                              = vk::ShaderStageFlagBits::eFragment;
	stages[1].module                             = FakeHandle<vk::ShaderModule>(0x2000);
	stages[1].pName                              = "main";
	vertex_input.vertexBindingDescriptionCount   = 1;
	vertex_input.pVertexBindingDescriptions      = &binding;
	vertex_input.vertexAttributeDescriptionCount = 1;
	vertex_input.pVertexAttributeDescriptions    = &attribute;
	input_assembly.topology                      = vk::PrimitiveTopology::eTriangleList;
	viewport.viewportCount                       = 1;
	viewport.scissorCount                        = 1;
	rasterization.lineWidth                      = 1.0f;
	rasterization.cullMode                       = cull ? vk::CullModeFlagBits::eBack : vk::CullModeFlagBits::eNone;
	multisample.rasterizationSamples             = vk::SampleCountFlagBits::e1;
	blend.colorWriteMask                         = vk::ColorComponentFlagBits::eR;
	color_blend.attachmentCount                  = 1;
	color_blend.pAttachments                     = &blend;
	dynamic.dynamicStateCount                    = 2;
	dynamic.pDynamicStates                       = dynamic_states;
	info.pNext                                   = &rendering;
	info.stageCount                              = 2;
	info.pStages                                 = stages;
	info.pVertexInputState                       = &vertex_input;
	info.pInputAssemblyState                     = &input_assembly;
	info.pViewportState                          = &viewport;
	info.pRasterizationState                     = &rasterization;
	info.pMultisampleState                       = &multisample;
	info.pColorBlendState                        = &color_blend;
	info.pDynamicState                           = &dynamic;
	info.layout                                  = FakeHandle<vk::PipelineLayout>(0x77);
	const auto            snapshot               = GraphicsPipelineSnapshot::Capture(info);
	std::vector<uint32_t> words;
	if (snapshot == nullptr || !snapshot->Serialize(words, [](vk::ShaderModule) { return uint64_t {0x5555}; })) return {};
	(void)PipelineList::RewriteSnapshotModules(words, [](uint32_t) { return uint64_t {0}; });
	snapshot_words                        = static_cast<uint32_t>(words.size());
	const std::vector<uint32_t> signature = {1, 0, 0x11, 64, 0, 7, 1, 0x10};
	words.push_back(static_cast<uint32_t>(signature.size()));
	words.insert(words.end(), signature.begin(), signature.end());
	return words;
}

std::vector<uint8_t> CodeBytes(uint32_t seed, uint32_t words) {
	std::mt19937         random(seed);
	std::vector<uint8_t> code(words * 4);
	for (auto& b: code) b = static_cast<uint8_t>(random());
	return code;
}

PipelineList::Shader ShaderRow(const std::vector<uint8_t>& code, ShaderJournal::Kind kind, uint32_t stage, PipelineList::CodeFile file,
                               uint32_t static_tag) {
	PipelineList::Shader s;
	s.file        = file;
	s.offset      = 0;
	s.code_size   = static_cast<uint32_t>(code.size() / 4);
	const auto h  = PipelineList::CodeHash(code);
	s.code_hash_low  = h.low;
	s.code_hash_high = h.high;
	s.prefix_hash    = PipelineList::CodePrefixHash(code);
	s.stage          = stage;
	s.kind           = kind;
	s.hash           = XXH3_64bits(code.data(), code.size());
	s.user_data_count = 16;
	s.wave_size       = 32;
	s.static_state    = {stage, static_tag, 9};
	s.input_info.assign(kind == ShaderJournal::Kind::Vertex ? 96 : 64, static_cast<uint8_t>(static_tag));
	return s;
}

Hash128 HashOf(const std::vector<uint8_t>& code) {
	return PipelineList::CodeHash(code);
}

// The world of the tests: a list with a drawn PS (class 1) in two pipelines (VS0 and VS2), and a store with the codes of
// the unseen programs.
struct World {
	std::vector<uint8_t>             vs0, ps1, vs2, ps_u, ps_v, ps_w, ps_x;
	PipelineList::File               list;
	std::map<std::pair<uint64_t, uint64_t>, std::vector<uint8_t>> store;
	std::map<std::pair<uint64_t, uint64_t>, uint64_t>             classes;

	World() {
		vs0 = CodeBytes(1, 100);
		ps1 = CodeBytes(2, 80);
		vs2 = CodeBytes(3, 120);
		ps_u = CodeBytes(4, 90);  // unseen, class 1, partner vs2: predicted
		ps_v = CodeBytes(5, 70);  // unseen, class 2: no donor of its class
		ps_w = CodeBytes(6, 60);  // unseen, not in the store
		ps_x = CodeBytes(7, 50);  // unseen, class 1, in a group without a drawn member
		list.info.title_id         = "PPSA00000";
		list.info.app_version      = "01.000.000";
		list.info.input_info_sizes = {96, 64, 48};
		list.info.state_format     = PipelineList::StateFormat;
		list.files                 = {"data/one.bin", PipelineList::RuntimeFileName};
		const auto runtime         = PipelineList::CodeFile {2};
		list.shaders = {ShaderRow(vs0, ShaderJournal::Kind::Vertex, 1, PipelineList::CodeFile::Executable, 3),
		                ShaderRow(ps1, ShaderJournal::Kind::Pixel, 2, runtime, 5),
		                ShaderRow(vs2, ShaderJournal::Kind::Vertex, 1, runtime, 4)};
		list.shaders[0].offset = 4096;
		list.permutations = {{0, 4, {1, 2}}, {1, 7, {9, 8, 7}}, {2, 4, {1, 2}}, {1, 7, {6}}};
		uint32_t   sw_a = 0, sw_b = 0;
		const auto a = StateWords(sw_a, false);
		const auto b = StateWords(sw_b, true);
		PipelineList::Pipeline p0;
		p0.key            = 0x100;
		p0.levels         = {0};
		p0.stages         = {{0, false, 0x51}, {1, true, 0x52}};
		p0.words          = a;
		p0.snapshot_words = sw_a;
		PipelineList::Pipeline p1 = p0;
		p1.key            = 0x101;
		p1.stages         = {{2, false, 0x61}, {3, true, 0x62}};
		p1.words          = b;
		p1.snapshot_words = sw_b;
		list.pipelines    = {p0, p1};
		list.levels       = {"level_a"};
		for (const auto* code: {&ps_u, &ps_v, &ps_x}) {
			const auto h = HashOf(*code);
			store[{h.low, h.high}] = *code;
		}
		classes[{HashOf(ps1).low, HashOf(ps1).high}]   = 1;
		classes[{HashOf(ps_u).low, HashOf(ps_u).high}] = 1;
		classes[{HashOf(ps_v).low, HashOf(ps_v).high}] = 2;
		classes[{HashOf(ps_w).low, HashOf(ps_w).high}] = 1;
		classes[{HashOf(ps_x).low, HashOf(ps_x).high}] = 1;
	}

	PipelineListTool::PredictInput Input() const {
		PipelineListTool::PredictInput in;
		PipelineListTool::PredictGroup g1, g2;
		g1.members = {{HashOf(ps1), HashOf(vs0)}, {HashOf(ps_u), HashOf(vs2)}, {HashOf(ps_v), std::nullopt}, {HashOf(ps_w), std::nullopt}};
		g2.members = {{HashOf(ps_x), std::nullopt}};
		in.groups  = {g2, g1};
		in.source_class = [this](const Hash128& h) -> uint64_t {
			const auto f = classes.find({h.low, h.high});
			return f == classes.end() ? 0 : f->second;
		};
		in.code_bytes = [this](const Hash128& h) -> uint32_t {
			const auto f = store.find({h.low, h.high});
			return f == store.end() ? 0u : static_cast<uint32_t>(f->second.size());
		};
		in.read_code = [this](const Hash128& h, uint32_t bytes, std::span<uint8_t> out) {
			const auto f = store.find({h.low, h.high});
			if (f == store.end() || f->second.size() != bytes || out.size() != bytes) return false;
			std::copy(f->second.begin(), f->second.end(), out.begin());
			return true;
		};
		return in;
	}
};

void TestCloneMode() {
	World                          w;
	PipelineListTool::PredictStats stats;
	const auto                     out = PipelineListTool::PredictClones(w.list, w.Input(), stats);
	CHECK(stats.groups == 2 && stats.groups_with_donor == 1);
	CHECK(stats.unseen == 3 && stats.no_class_donor == 1 && stats.no_code == 1);
	CHECK(stats.sources == 1 && stats.permutations == 2 && stats.pipelines == 2);
	CHECK(stats.vs_partner == 2 && stats.vs_donor == 0 && stats.duplicates == 0 && stats.capped == 0);
	CHECK(out.levels.size() == 1 && out.levels[0] == PipelineList::PredictedLevelName);
	CHECK(out.files == w.list.files && PipelineList::RuntimeFileOf(out) == PipelineList::CodeFile {2});
	CHECK(out.info.title_id == w.list.info.title_id && out.info.app_version == w.list.info.app_version &&
	      out.info.input_info_sizes == w.list.info.input_info_sizes && out.info.state_format == w.list.info.state_format);
	// The cloned source: the donor's identity fields, the target's code.
	const auto& donor = w.list.shaders[1];
	const auto* row   = static_cast<const PipelineList::Shader*>(nullptr);
	for (const auto& s: out.shaders)
		if (Hash128 {s.code_hash_low, s.code_hash_high} == HashOf(w.ps_u)) row = &s;
	CHECK(row != nullptr);
	if (row != nullptr) {
		CHECK(row->file == PipelineList::CodeFile {2} && row->offset == 0 && row->code_size == w.ps_u.size() / 4);
		CHECK(row->hash == XXH3_64bits(w.ps_u.data(), w.ps_u.size()) && row->prefix_hash == PipelineList::CodePrefixHash(w.ps_u));
		CHECK(row->kind == ShaderJournal::Kind::Pixel && row->stage == donor.stage && row->static_state == donor.static_state &&
		      row->input_info == donor.input_info && row->user_data_count == donor.user_data_count &&
		      row->wave_size == donor.wave_size && row->back_code_size == 0);
	}
	// Pipelines: the donor pipelines' state, levels {~pred}, pixel stage = a clone of the donor permutation with the same
	// cursor and specialization, vertex stage = the partner vs2 (its own bindings), plain flags kept.
	for (size_t i = 0; i < out.pipelines.size(); i++) {
		const auto& p      = out.pipelines[i];
		const auto& source = w.list.pipelines[i];
		CHECK(p.levels == std::vector<uint16_t> {0} && p.words == source.words && p.snapshot_words == source.snapshot_words);
		CHECK(p.key != source.key && p.stages.size() == 2);
		if (p.stages.size() != 2) continue;
		const auto& ps_perm = out.permutations[p.stages[1].permutation];
		const auto& was     = w.list.permutations[source.stages[1].permutation];
		CHECK((Hash128 {out.shaders[ps_perm.shader].code_hash_low, out.shaders[ps_perm.shader].code_hash_high} == HashOf(w.ps_u)));
		CHECK(ps_perm.push_data_cursor == was.push_data_cursor && ps_perm.specialization == was.specialization);
		CHECK(p.stages[1].plain == source.stages[1].plain && p.stages[1].bindings == source.stages[1].bindings);
		const auto& vs_perm = out.permutations[p.stages[0].permutation];
		CHECK((Hash128 {out.shaders[vs_perm.shader].code_hash_low, out.shaders[vs_perm.shader].code_hash_high} == HashOf(w.vs2)));
		CHECK(p.stages[0].bindings == 0x61 && vs_perm.push_data_cursor == 4 && vs_perm.specialization == std::vector<uint8_t>({1, 2}));
	}
	// The copied vertex row is the list's row (file and offset kept).
	for (const auto& s: out.shaders)
		if (Hash128 {s.code_hash_low, s.code_hash_high} == HashOf(w.vs2)) CHECK(s.static_state == w.list.shaders[2].static_state);
}

void TestDonorVertexAndDuplicates() {
	World w;
	auto  in = w.Input();
	// No partner: the donor's vertex stage. Both list pipelines then differ only by their own vertex stage and state.
	in.groups[1].members[1].vs = std::nullopt;
	PipelineListTool::PredictStats stats;
	auto                           out = PipelineListTool::PredictClones(w.list, in, stats);
	CHECK(stats.pipelines == 2 && stats.vs_donor == 2 && stats.vs_partner == 0);
	for (size_t i = 0; i < out.pipelines.size(); i++) CHECK(out.pipelines[i].stages[0].bindings == w.list.pipelines[i].stages[0].bindings);
	// Two drawn pipelines with the same state and partner vertex stage collapse to one predicted pipeline.
	World same;
	same.list.pipelines[1].words          = same.list.pipelines[0].words;
	same.list.pipelines[1].snapshot_words = same.list.pipelines[0].snapshot_words;
	same.list.pipelines[1].stages[1]      = same.list.pipelines[0].stages[1];
	PipelineListTool::PredictStats dup;
	out = PipelineListTool::PredictClones(same.list, same.Input(), dup);
	CHECK(dup.pipelines == 1 && dup.duplicates == 1);
	// The cap stops everything.
	in.max_pipelines = 1;
	PipelineListTool::PredictStats capped;
	out = PipelineListTool::PredictClones(w.list, in, capped);
	CHECK(capped.pipelines == 1 && capped.capped == 1 && out.pipelines.size() == 1);
	// Nothing to clone: an empty list of rows (levels still {~pred}).
	PipelineListTool::PredictInput empty;
	PipelineListTool::PredictStats none;
	out = PipelineListTool::PredictClones(w.list, empty, none);
	CHECK(out.shaders.empty() && out.pipelines.empty() && none.sources == 0);
	// A list without a `<runtime>` entry gets one for the clones.
	World exe;
	exe.list.files = {"data/one.bin"};
	exe.list.shaders[1].file = PipelineList::CodeFile::Executable;
	exe.list.shaders[2].file = PipelineList::CodeFile::Executable;
	PipelineListTool::PredictStats rt;
	out = PipelineListTool::PredictClones(exe.list, exe.Input(), rt);
	CHECK(rt.sources == 1 && out.files.size() == 2 && PipelineList::RuntimeFileOf(out) == PipelineList::CodeFile {2});
}

void TestRoundTripAndMerge() {
	World                          w;
	PipelineListTool::PredictStats stats;
	const auto                     out = PipelineListTool::PredictClones(w.list, w.Input(), stats);
	PipelineList::File             decoded;
	CHECK(PipelineList::Decode(PipelineList::Encode(out), decoded));
	CHECK(decoded.shaders.size() == out.shaders.size() && decoded.pipelines.size() == 2 && decoded.levels == out.levels);
	CHECK(PipelineList::IsPredictedLevels(decoded.pipelines[0].levels, decoded.levels));
	// Merged with the list: the list's pipelines keep their level, the predicted ones only "~pred".
	PipelineList::ExportStats es;
	PipelineList::Builder     builder(w.list.info);
	builder.AddList(w.list, es);
	builder.AddList(decoded, es);
	const auto merged = builder.Finish();
	CHECK(merged.pipelines.size() == 4 && merged.shaders.size() == 4);
	uint32_t predicted = 0;
	for (const auto& p: merged.pipelines) predicted += PipelineList::IsPredictedLevels(p.levels, merged.levels) ? 1 : 0;
	CHECK(predicted == 2);
	// A predicted record equal to a recorded one is merged into it and is no longer predicted.
	auto copy = decoded;
	copy.pipelines.clear();
	auto recorded   = w.list.pipelines[0];
	recorded.levels = {0};
	copy.shaders    = w.list.shaders;
	copy.permutations = w.list.permutations;
	copy.pipelines  = {recorded};
	PipelineList::Builder again(w.list.info);
	again.AddList(w.list, es);
	again.AddList(copy, es);
	const auto both = again.Finish();
	CHECK(both.pipelines.size() == 2);
	for (const auto& p: both.pipelines) CHECK(!PipelineList::IsPredictedLevels(p.levels, both.levels));
}

// A donor pipeline with generated stages (a rect-list pipeline, generatedStage.h): the clone keeps them as they are.
void TestGeneratedStagesPassThrough() {
	World      w;
	const auto gen = *GeneratedStage::RectListIdentities({{1, 0, false}});
	const auto c   = *GeneratedStage::ListStage(gen[0].first, gen[0].second);
	const auto e   = *GeneratedStage::ListStage(gen[1].first, gen[1].second);
	auto       rect = w.list.pipelines[0];
	rect.key        = 0x200;
	rect.stages     = {{0, false, 0x51}, {c.first, false, c.second}, {e.first, false, e.second}, {1, true, 0x52}};
	w.list.pipelines.push_back(rect);
	auto in                    = w.Input();
	in.groups[1].members[1].vs = std::nullopt;
	PipelineListTool::PredictStats stats;
	const auto                     out = PipelineListTool::PredictClones(w.list, in, stats);
	CHECK(stats.pipelines == 3 && out.pipelines.size() == 3);
	if (out.pipelines.size() != 3) return;
	const auto& p = out.pipelines.back();
	CHECK(p.stages.size() == 4 && p.stages[1].permutation == c.first && p.stages[1].bindings == c.second &&
	      p.stages[2].permutation == e.first && p.stages[2].bindings == e.second);
	CHECK(PipelineList::IsGeneratedStage(p.stages[1]) && !PipelineList::IsGeneratedStage(p.stages[3]) &&
	      p.stages[3].permutation < out.permutations.size() && p.stages[0].permutation < out.permutations.size());
}

void TestPredictedLevels() {
	const std::vector<std::string> names = {"level_a", PipelineList::PredictedLevelName};
	CHECK(PipelineList::IsPredictedLevels(std::vector<uint16_t> {1}, names));
	CHECK(!PipelineList::IsPredictedLevels(std::vector<uint16_t> {0, 1}, names));
	CHECK(!PipelineList::IsPredictedLevels(std::vector<uint16_t> {}, names));
	CHECK(!PipelineList::IsPredictedLevels(std::vector<uint16_t> {0}, names));
	CHECK(!PipelineList::IsPredictedLevels(std::vector<uint16_t> {7}, names)); // out of range: not predicted
}

void TestSideCar() {
	const std::string codes = "code_id\thash_low\thash_high\tbytes\n"
	                          "aaaa\t0000000000000001\t0000000000000002\t64\n"
	                          "bbbb\t0000000000000003\t0000000000000004\t64\n"
	                          "cccc\t0000000000000005\t0000000000000006\t64\n"
	                          "dddd\tzz\t1\t64\n";
	const std::string hdr = "code_id\tstage\tkind\tclassA\tclassB\tclassC\n"
	                        "aaaa\tps\t3\t1\t00000000abcd\t3\n"
	                        "bbbb\tps\t3\t1\t00000000abcd\t3\n"
	                        "cccc\tvs\t0\t1\t000000000001\t3\n"
	                        "eeee\tps\t3\t1\tnothex\t3\n";
	const std::string pairs = "object\tpass\tkwset\tvs\tps\n"
	                          "o1\t1\tk1\t0:cccc\t3:aaaa,4:ffff\n"
	                          "o1\t1\tk2\t0:cccc\t3:bbbb\n"
	                          "o1\t2\tk1\t\t3:aaaa\n"
	                          "o2\t1\tk1\t0:cccc\t4:aaaa\n"
	                          "short\trow\n";
	PipelineListTool::PredictSideCar side;
	std::string                      error;
	CHECK(PipelineListTool::ParsePredictSideCar(codes, pairs, hdr, "classB", 3, side, error));
	CHECK(side.rows == 4 && side.members == 3 && side.members_without_code == 1 && side.bad_rows == 3);
	CHECK(side.groups.size() == 3); // (o1,1) (o1,2) (o2,1): the keyword set is not part of the group
	CHECK(side.groups[0].members.size() == 2 && side.groups[1].members.size() == 1 && side.groups[2].members.empty());
	CHECK(side.groups[0].members[0].ps == (Hash128 {1, 2}) && side.groups[0].members[0].vs == (Hash128 {5, 6}));
	CHECK(side.groups[0].members[1].ps == (Hash128 {3, 4}) && !side.groups[1].members[0].vs.has_value());
	CHECK(side.classes.at(Hash128 {1, 2}) == side.classes.at(Hash128 {3, 4}) && side.classes.at(Hash128 {1, 2}) != 0);
	CHECK(side.classes.at(Hash128 {5, 6}) != side.classes.at(Hash128 {1, 2}));
	// Missing headers / columns are errors.
	PipelineListTool::PredictSideCar bad;
	CHECK(!PipelineListTool::ParsePredictSideCar("x\ty\n", pairs, hdr, "classB", 3, bad, error) && !error.empty());
	CHECK(!PipelineListTool::ParsePredictSideCar(codes, pairs, hdr, "classZ", 3, bad, error));
	CHECK(!PipelineListTool::ParsePredictSideCar(codes, "object\tpass\tkwset\tps\tvs\n", hdr, "classB", 3, bad, error));
	// The second pixel form (kind 4) when asked for.
	PipelineListTool::PredictSideCar four;
	CHECK(PipelineListTool::ParsePredictSideCar(codes, pairs, hdr, "classB", 4, four, error));
	CHECK(four.members == 1 && four.groups[2].members.size() == 1 && four.groups[2].members[0].ps == (Hash128 {1, 2}));
}

} // namespace

int main() {
	TestCloneMode();
	TestDonorVertexAndDuplicates();
	TestRoundTripAndMerge();
	TestGeneratedStagesPassThrough();
	TestPredictedLevels();
	TestSideCar();
	if (g_failed != 0) {
		std::printf("PipelinePredictTests: %d check(s) failed\n", g_failed);
		return 1;
	}
	std::printf("PipelinePredictTests: all passed\n");
	return 0;
}
