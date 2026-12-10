// Generated stages in journals and lists (generatedStage.h, KYTY_JOURNAL_GENERATED_STAGES): a rect-list pipeline's
// tessellation pair is named by its recipe (the rect-list parameters), not by code:
//  - recipe <-> module identity and <-> list stage: round trips at every size, refusals (too many parameters, a location
//    above 31, a foreign identity with the marker, stray bits), the two stages of one recipe differ;
//  - lists: a 4-stage rect-list record exports (journal -> list) with its generated stages, lands in the
//    GeneratedPipelines section (the Pipelines section a pre-generated reader parses stays 1-2 stage), round-trips,
//    merges (generated stages are not renumbered), resolves (generated stages need no permutation), retargets; a record
//    of more than two program stages is still refused; a list with the section decodes for a reader of the old section
//    set (the section is skipped).
// Synthetic data only: pseudo-random "code", no game bytes.
#include "graphics/host_gpu/renderer/pipeline/generatedStage.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineLibrary.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineList.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <xxhash.h>

using namespace Libs::Graphics;
namespace GS = Libs::Graphics::GeneratedStage;

static int g_failed = 0;
#define CHECK(expr)                                                                       \
	do {                                                                                  \
		if (!(expr)) {                                                                    \
			std::printf("GeneratedStageTests: FAILED: %s (line %d)\n", #expr, __LINE__); \
			++g_failed;                                                                   \
		}                                                                                 \
	} while (0)

namespace {

std::vector<RectListParameter> Params(uint32_t n, uint32_t seed) {
	std::mt19937                   random(seed);
	std::vector<RectListParameter> out;
	for (uint32_t i = 0; i < n; i++) out.push_back({random() % 32u, random() % 32u, (random() & 1u) != 0});
	return out;
}

void TestRecipeIdentity() {
	for (uint32_t n = 0; n <= GS::MaxParameters; n++) {
		for (uint32_t seed = 1; seed <= 20; seed++) {
			for (const auto kind: {GS::Kind::RectListControl, GS::Kind::RectListEvaluation}) {
				const GS::Recipe recipe {kind, Params(n, seed * 31 + n)};
				const auto       id = GS::Identity(recipe);
				CHECK(id.has_value());
				if (!id.has_value()) continue;
				CHECK((id->first & 0xffffffff00000000ull) == GS::Marker && (id->second >> 63u) == 0);
				const auto back = GS::FromIdentity(id->first, id->second);
				CHECK(back.has_value() && *back == recipe && GS::IsIdentity(id->first, id->second));
				const auto list = GS::ListStage(id->first, id->second);
				CHECK(list.has_value() && GS::IsListStage(list->first) && (list->first & PipelineList::GeneratedStageFlag) != 0);
				if (list.has_value()) {
					const auto again = GS::IdentityOfListStage(list->first, list->second);
					CHECK(again.has_value() && *again == *id);
					PipelineList::Stage stage {list->first, false, list->second};
					CHECK(PipelineList::IsGeneratedStage(stage));
				}
			}
			// The two stages of one recipe have different identities; different parameters too.
			const auto ids = GS::RectListIdentities(Params(n, seed));
			CHECK(ids.has_value() && (*ids)[0] != (*ids)[1]);
			if (n > 0) {
				auto other = Params(n, seed);
				other[0].flat = !other[0].flat;
				CHECK(*GS::RectListIdentities(other) != *ids);
			}
		}
	}
	// Refusals: too many parameters, a location above 31.
	CHECK(!GS::Identity({GS::Kind::RectListControl, Params(GS::MaxParameters + 1, 3)}).has_value());
	CHECK(!GS::RectListIdentities(Params(GS::MaxParameters + 1, 3)).has_value());
	CHECK(!GS::Identity({GS::Kind::RectListControl, {{32, 0, false}}}).has_value());
	CHECK(!GS::Identity({GS::Kind::RectListControl, {{0, 40, false}}}).has_value());
	// Not a recipe: an ordinary permutation identity, the marker with stray bits or a bad kind / count, a list
	// stage index without the flag.
	CHECK(!GS::IsIdentity(0x1234567890abcdefull, 0x51) && !GS::IsIdentity(0, 0));
	const auto id = *GS::Identity({GS::Kind::RectListEvaluation, Params(2, 9)});
	CHECK(!GS::IsIdentity(id.first, id.second | (uint64_t {1} << 40u)));  // a bit after the last parameter
	CHECK(!GS::IsIdentity(id.first, id.second | (uint64_t {1} << 63u)));
	CHECK(!GS::IsIdentity(id.first, id.second ^ (uint64_t {1} << (GS::CheckAt - 32u))));  // the check field
	CHECK(!GS::IsIdentity(id.first ^ 0x40u, id.second));                                     // a parameter bit
	CHECK(!GS::IsIdentity(GS::Marker | 0u, 0));                           // kind 0
	CHECK(!GS::IsIdentity(GS::Marker | 3u, 0));                           // kind 3
	CHECK(!GS::IsIdentity(GS::Marker | 1u | (15u << 2u), 0));             // 15 parameters
	CHECK(!GS::IsListStage(7) && !GS::IdentityOfListStage(7, 0).has_value());
	CHECK(GS::ListStageFlag == PipelineList::GeneratedStageFlag);
	// Random identities that carry the marker are almost never taken for a recipe.
	std::mt19937_64 random(5);
	uint32_t        taken = 0;
	for (int i = 0; i < 100000; i++) taken += GS::IsIdentity(GS::Marker | (random() & 0xffffffffull), random()) ? 1 : 0;
	CHECK(taken == 0);
}

template <typename Handle>
Handle FakeHandle(uint64_t value) {
	return Handle(reinterpret_cast<typename Handle::CType>(value));
}

// Snapshot words of a rect-list create info (vertex, tessellation control + evaluation, fragment; patch list of 3), module
// hashes 0x1000.. per stage, then a layout signature.
std::vector<uint32_t> RectListWords(uint32_t& snapshot_words) {
	vk::Format                               colors[1] = {vk::Format::eR8G8B8A8Unorm};
	vk::PipelineRenderingCreateInfo          rendering {};
	vk::PipelineShaderStageCreateInfo        stages[4] {};
	vk::PipelineVertexInputStateCreateInfo   vertex_input {};
	vk::PipelineInputAssemblyStateCreateInfo input_assembly {};
	vk::PipelineTessellationStateCreateInfo  tessellation {};
	vk::PipelineViewportStateCreateInfo      viewport {};
	vk::PipelineRasterizationStateCreateInfo rasterization {};
	vk::PipelineMultisampleStateCreateInfo   multisample {};
	vk::PipelineColorBlendAttachmentState    blend {};
	vk::PipelineColorBlendStateCreateInfo    color_blend {};
	vk::DynamicState dynamic_states[2] = {vk::DynamicState::eViewportWithCount, vk::DynamicState::eScissorWithCount};
	vk::PipelineDynamicStateCreateInfo dynamic {};
	vk::GraphicsPipelineCreateInfo     info {};
	const vk::ShaderStageFlagBits      kinds[4] = {vk::ShaderStageFlagBits::eVertex, vk::ShaderStageFlagBits::eTessellationControl,
	                                               vk::ShaderStageFlagBits::eTessellationEvaluation, vk::ShaderStageFlagBits::eFragment};
	for (uint32_t i = 0; i < 4; i++) {
		stages[i].stage  = kinds[i];
		stages[i].module = FakeHandle<vk::ShaderModule>(0x1000u * (i + 1));
		stages[i].pName  = "main";
	}
	rendering.colorAttachmentCount    = 1;
	rendering.pColorAttachmentFormats = colors;
	input_assembly.topology           = vk::PrimitiveTopology::ePatchList;
	tessellation.patchControlPoints   = 3;
	viewport.viewportCount            = 1;
	viewport.scissorCount             = 1;
	rasterization.lineWidth           = 1.0f;
	multisample.rasterizationSamples  = vk::SampleCountFlagBits::e1;
	blend.colorWriteMask              = vk::ColorComponentFlagBits::eR;
	color_blend.attachmentCount       = 1;
	color_blend.pAttachments          = &blend;
	dynamic.dynamicStateCount         = 2;
	dynamic.pDynamicStates            = dynamic_states;
	info.pNext                        = &rendering;
	info.stageCount                   = 4;
	info.pStages                      = stages;
	info.pVertexInputState            = &vertex_input;
	info.pInputAssemblyState          = &input_assembly;
	info.pTessellationState           = &tessellation;
	info.pViewportState               = &viewport;
	info.pRasterizationState          = &rasterization;
	info.pMultisampleState            = &multisample;
	info.pColorBlendState             = &color_blend;
	info.pDynamicState                = &dynamic;
	info.layout                       = FakeHandle<vk::PipelineLayout>(0x77);
	const auto            snapshot    = GraphicsPipelineSnapshot::Capture(info, true);
	std::vector<uint32_t> words;
	if (snapshot == nullptr ||
	    !snapshot->Serialize(words, [](vk::ShaderModule m) { return reinterpret_cast<uint64_t>(static_cast<VkShaderModule>(m)); }))
		return {};
	snapshot_words                        = static_cast<uint32_t>(words.size());
	const std::vector<uint32_t> signature = {1, 0, 0x11, 64, 0, 7, 1, 0x10};
	words.push_back(static_cast<uint32_t>(signature.size()));
	words.insert(words.end(), signature.begin(), signature.end());
	return words;
}

std::vector<uint32_t> Code(uint32_t seed, uint32_t words) {
	std::mt19937          random(seed);
	std::vector<uint32_t> code(words);
	for (auto& word: code) word = random();
	return code;
}

ShaderJournal::Source SourceOf(std::vector<uint32_t> code, ShaderJournal::Kind kind, uint32_t stage, size_t input_bytes) {
	ShaderJournal::Source source;
	source.stage           = stage;
	source.kind            = kind;
	source.hash            = XXH3_64bits(code.data(), code.size() * 4);
	source.user_data_count = 16;
	source.code_size       = static_cast<uint32_t>(code.size());
	source.wave_size       = 32;
	source.static_state    = {stage, 7, 9};
	source.code            = std::move(code);
	source.input_info.assign(input_bytes, 0);
	source.input_info[0] = static_cast<uint8_t>(stage);
	return source;
}

void TestListRoundTrip() {
	uint32_t   snapshot_words = 0;
	const auto words          = RectListWords(snapshot_words);
	CHECK(!words.empty());
	if (words.empty()) return;
	// A recording: VS + PS sources, one permutation each, and one rect-list record (VS, control, evaluation, PS) plus one
	// record of three program stages (refused as before).
	std::vector<ShaderJournal::Source> sources = {SourceOf(Code(1, 64), ShaderJournal::Kind::Vertex, 1, 96),
	                                              SourceOf(Code(2, 48), ShaderJournal::Kind::Pixel, 2, 64)};
	std::vector<ShaderJournal::Entry>  entries = {{0, 4, {1, 2}}, {1, 0, {9}}};
	const auto                         vs      = PermutationIdentity(sources[0], entries[0]);
	const auto                         ps      = PermutationIdentity(sources[1], entries[1]);
	const auto                         gen     = *GS::RectListIdentities(Params(3, 77));
	const std::vector<std::pair<uint64_t, uint64_t>> rect = {{vs, 0x51}, gen[0], gen[1], {ps, 0x52}};
	const std::vector<std::pair<uint64_t, uint64_t>> three = {{vs, 0x51}, {vs, 0x51}, {vs, 0x51}, {ps, 0x52}};
	std::vector<PipelineJournal::Record> records = {{0x77, EncodePipelineJournalPayload("lvl_rect", words, snapshot_words, rect)},
	                                                {0x78, EncodePipelineJournalPayload("lvl_rect", words, snapshot_words, three)}};
	PipelineList::Info info;
	info.title_id         = "PPSA00000";
	info.app_version      = "01.000.000";
	info.input_info_sizes = {96, 64, 48};
	info.state_format     = PipelineList::StateFormat;
	PipelineList::Builder     builder(info);
	PipelineList::ExportStats stats;
	uint64_t                  offset = 4096;
	builder.AddJournals(sources, entries, records,
	                    [&](std::span<const uint32_t>) -> std::optional<PipelineList::Builder::Location> {
		                    offset += 4096;
		                    return PipelineList::Builder::Location {PipelineList::CodeFile::Executable, offset};
	                    },
	                    stats);
	const auto file = builder.Finish();
	CHECK(stats.pipelines == 2 && stats.pipelines_kept == 1 && stats.pipelines_bad == 1);
	CHECK(file.pipelines.size() == 1);
	if (file.pipelines.size() != 1) return;
	const auto& p = file.pipelines[0];
	CHECK(p.stages.size() == 4 && !PipelineList::IsGeneratedStage(p.stages[0]) && PipelineList::IsGeneratedStage(p.stages[1]) &&
	      PipelineList::IsGeneratedStage(p.stages[2]) && !PipelineList::IsGeneratedStage(p.stages[3]));
	CHECK(GS::IdentityOfListStage(p.stages[1].permutation, p.stages[1].bindings) == gen[0]);
	CHECK(GS::IdentityOfListStage(p.stages[2].permutation, p.stages[2].bindings) == gen[1]);
	// The list keeps no module hash (the generated ones included).
	CHECK(GraphicsPipelineSnapshot::SerializedModules(std::span(p.words).first(p.snapshot_words)) ==
	      std::vector<uint64_t>(4, 0));
	// Encoded: the rect-list pipeline is in its own section; decode gives it back.
	const auto bytes = PipelineList::Encode(file);
	std::vector<std::pair<uint32_t, std::vector<uint8_t>>> sections;
	CHECK(PipelineList::DecodeSections(bytes, sections));
	bool has_generated = false;
	for (const auto& [id, raw]: sections) {
		if (id == static_cast<uint32_t>(PipelineList::SectionId::GeneratedPipelines)) has_generated = true;
		if (id == static_cast<uint32_t>(PipelineList::SectionId::Pipelines)) CHECK(raw.size() == 4); // count 0: empty
	}
	CHECK(has_generated);
	PipelineList::File decoded;
	std::string        error;
	CHECK(PipelineList::Decode(bytes, decoded, &error));
	CHECK(decoded.pipelines.size() == 1 && decoded.pipelines[0].stages.size() == 4 &&
	      decoded.pipelines[0].stages[1].permutation == p.stages[1].permutation &&
	      decoded.pipelines[0].stages[2].bindings == p.stages[2].bindings && decoded.pipelines[0].words == p.words);
	// Merge (another list first: the program permutations are renumbered, the generated stages are not).
	PipelineList::File other = decoded;
	other.pipelines.clear();
	other.shaders.insert(other.shaders.begin(), other.shaders[0]);
	other.shaders[0].hash ^= 1u;
	other.shaders[0].offset += 1;
	other.permutations.insert(other.permutations.begin(), {0, 99, {5}});
	for (size_t i = 1; i < other.permutations.size(); i++) other.permutations[i].shader++;
	PipelineList::Builder merge(info);
	PipelineList::ExportStats ms;
	merge.AddList(PipelineList::File {other}, ms);
	merge.AddList(decoded, ms);
	const auto merged = merge.Finish();
	CHECK(merged.pipelines.size() == 1 && merged.permutations.size() == 3);
	if (merged.pipelines.size() == 1) {
		const auto& m = merged.pipelines[0];
		CHECK(m.stages[1].permutation == p.stages[1].permutation && m.stages[2].permutation == p.stages[2].permutation);
		CHECK(m.stages[0].permutation < merged.permutations.size() && m.stages[3].permutation < merged.permutations.size());
		CHECK(merged.permutations[m.stages[0].permutation].push_data_cursor == 4);
	}
	// Resolve: generated stages need no permutation; Retarget keeps them.
	PipelineList::ResolveStats rs;
	std::vector<uint8_t>       image(64 * 1024, 0);
	const auto                 resolved = PipelineList::Resolve(
        decoded, info.input_info_sizes,
        [&](PipelineList::CodeFile, uint64_t at, std::span<uint8_t> out) {
            const auto& src = at == decoded.shaders[0].offset ? sources[0] : sources[1];
            if (out.size() != src.code.size() * 4) return false;
            std::memcpy(out.data(), src.code.data(), out.size());
            return true;
        },
        [](PipelineList::CodeFile) { return std::vector<uint8_t> {}; }, rs);
	CHECK(rs.resolved == 2 && rs.pipelines == 1 && rs.pipelines_kept == 1);
	PipelineList::RetargetStats ts;
	const auto                  re = PipelineList::Retarget(decoded, resolved, ts);
	CHECK(ts.pipelines_kept == 1 && re.pipelines.size() == 1 && re.pipelines[0].stages[1].permutation == p.stages[1].permutation);
	// A reader of the old section set: drop the section and the rest still decodes (what an older Kyty sees: no rect-list
	// rows, the list otherwise intact).
	PipelineList::File without = decoded;
	without.pipelines.clear();
	PipelineList::File old;
	CHECK(PipelineList::Decode(PipelineList::Encode(without), old) && old.pipelines.empty() && old.shaders.size() == 2);

	// revB: the bytes themselves, as a reader without the section sees them. A list of one 2-stage row and the rect-list
	// row; section 7's id is changed to one no reader knows (its checksum covers the payload only): the list still
	// decodes with the 2-stage row (the Pipelines section) and nothing else, which is what an older Kyty finds in a list
	// with the GeneratedPipelines section. Section 5 carries 1-2 stage rows only, as every older decoder requires.
	PipelineList::File mixed = decoded;
	auto               plain = decoded.pipelines[0];
	plain.stages             = {decoded.pipelines[0].stages[0], decoded.pipelines[0].stages[3]};
	mixed.pipelines.push_back(plain);
	const auto mixed_bytes = PipelineList::Encode(mixed);
	auto       patched     = mixed_bytes;
	size_t     position    = sizeof(PipelineList::FileMagic) + 8;
	uint32_t   count       = 0;
	std::memcpy(&count, patched.data() + 12, 4);
	bool renamed = false;
	for (uint32_t i = 0; i < count && position + 32 <= patched.size(); i++) {
		uint32_t id     = 0;
		uint64_t stored = 0;
		std::memcpy(&id, patched.data() + position, 4);
		std::memcpy(&stored, patched.data() + position + 8, 8);
		if (id == static_cast<uint32_t>(PipelineList::SectionId::GeneratedPipelines)) {
			const uint32_t unknown = 0x7fffu;
			std::memcpy(patched.data() + position, &unknown, 4);
			renamed = true;
		}
		position += 32 + static_cast<size_t>(stored);
	}
	CHECK(renamed && position == patched.size());
	PipelineList::File older, newer;
	CHECK(PipelineList::Decode(patched, older, &error));
	CHECK(older.pipelines.size() == 1 && older.pipelines[0].stages.size() == 2 && older.shaders.size() == 2);
	for (const auto& pipeline: older.pipelines)
		for (const auto& stage: pipeline.stages) CHECK(!PipelineList::IsGeneratedStage(stage));
	CHECK(PipelineList::Decode(mixed_bytes, newer, &error) && newer.pipelines.size() == 2);
	// A list without generated rows encodes as before: no section 7, byte-identical through a decode.
	PipelineList::File plain_only;
	CHECK(PipelineList::Decode(PipelineList::Encode(older), plain_only));
	CHECK(PipelineList::Encode(plain_only) == PipelineList::Encode(older));
	std::vector<std::pair<uint32_t, std::vector<uint8_t>>> plain_sections;
	CHECK(PipelineList::DecodeSections(PipelineList::Encode(older), plain_sections));
	for (const auto& [id, raw]: plain_sections) CHECK(id != static_cast<uint32_t>(PipelineList::SectionId::GeneratedPipelines));
}

// revB: the replay takes the generated module it made, never the module registry's identity index. Two recipes of three
// parameters that differ after payload bit 31 share the identity's first word, so an index keyed by that word holds
// one of them only (PinIdentity then refuses the other for its bindings word): the replay's use of the module made.
void TestReplayModuleUse() {
	const GS::Recipe a {GS::Kind::RectListControl, {{0, 0, false}, {1, 1, false}, {2, 2, false}}};
	GS::Recipe       b = a;
	b.parameters[2].output_location = 3; // payload bits 33..37
	const auto ia = GS::Identity(a), ib = GS::Identity(b);
	CHECK(ia.has_value() && ib.has_value());
	if (ia.has_value() && ib.has_value()) {
		CHECK(ia->first == ib->first && ia->second != ib->second);
		CHECK(GS::FromIdentity(ia->first, ia->second) == a && GS::FromIdentity(ib->first, ib->second) == b);
		CHECK(GS::ListStage(ia->first, ia->second) != GS::ListStage(ib->first, ib->second));
	}
	// Two parameters or fewer never share it (the whole recipe is in bits 0..27).
	const GS::Recipe c {GS::Kind::RectListControl, {{0, 0, false}, {1, 1, false}}};
	GS::Recipe       d = c;
	d.parameters[1].flat = true;
	CHECK(GS::Identity(c)->first != GS::Identity(d)->first);
	// The policy: the recorded code, a list record (no hash), other code only when retargeting, never a module without a hash.
	using GS::ReplayUse;
	CHECK(GS::ReplayModuleUse(0xabc, 0xabc, false) == ReplayUse::Exact);
	CHECK(GS::ReplayModuleUse(0xabc, 0xabc, true) == ReplayUse::Exact);
	CHECK(GS::ReplayModuleUse(0, 0xabc, false) == ReplayUse::Retargeted);
	CHECK(GS::ReplayModuleUse(0, 0xabc, true) == ReplayUse::Retargeted);
	CHECK(GS::ReplayModuleUse(0xdef, 0xabc, true) == ReplayUse::Retargeted);
	CHECK(GS::ReplayModuleUse(0xdef, 0xabc, false) == ReplayUse::None);
	CHECK(GS::ReplayModuleUse(0xabc, 0, true) == ReplayUse::None && GS::ReplayModuleUse(0, 0, true) == ReplayUse::None);
}

// revB: a list row as the replay queues it (PipelineList::ReplayRowIdentities): identities per stage (plain salted,
// generated by recipe, wave size 0), unresolved rows, and a row of more stages than the replay decodes set aside
// (OverStageLimit) instead of queued to fail its decode.
void TestReplayRowIdentities() {
	const auto gen   = *GS::RectListIdentities(Params(3, 21));
	const auto ctrl  = *GS::ListStage(gen[0].first, gen[0].second);
	const auto eval  = *GS::ListStage(gen[1].first, gen[1].second);
	const std::vector<uint64_t> identities = {0xa0, 0xb0};
	const std::vector<uint32_t> waves_of   = {64, 32};
	PipelineList::Pipeline      rect;
	rect.stages = {{0, false, 0x51}, {ctrl.first, false, ctrl.second}, {eval.first, false, eval.second}, {1, true, 0x52}};
	std::vector<std::pair<uint64_t, uint64_t>> out;
	std::vector<uint32_t>                      waves;
	CHECK(PipelineList::ReplayRowIdentities(rect, identities, waves_of, 4, out, waves) == PipelineList::ReplayRow::Usable);
	const std::vector<std::pair<uint64_t, uint64_t>> want = {
	    {0xa0, 0x51}, gen[0], gen[1], {0xb0 ^ PlainModuleIdentitySalt, 0x52}};
	CHECK(out == want && waves == (std::vector<uint32_t> {64, 0, 0, 32}));
	CHECK(PipelineList::ReplayRowIdentities(rect, identities, waves_of, 5, out, waves) == PipelineList::ReplayRow::Usable);
	// Under the default limit the row is set aside: its record would not decode in the replay.
	CHECK(PipelineList::ReplayRowIdentities(rect, identities, waves_of, PipelineJournalStagesDefault, out, waves) ==
	      PipelineList::ReplayRow::OverStageLimit);
	const std::vector<uint32_t> snapshot_words = {0x11u, 0x22u, 2u, 0xaau, 0xbbu};
	PipelineJournalPayload      payload;
	CHECK(!DecodePipelineJournalPayload(EncodePipelineJournalPayload({}, snapshot_words, 2, want), payload,
	                                    PipelineJournalStagesDefault));
	CHECK(DecodePipelineJournalPayload(EncodePipelineJournalPayload({}, snapshot_words, 2, want), payload, 4));
	// A 2-stage row: usable at the default limit, as before.
	PipelineList::Pipeline two;
	two.stages = {{0, false, 0x51}, {1, false, 0x52}};
	CHECK(PipelineList::ReplayRowIdentities(two, identities, waves_of, 2, out, waves) == PipelineList::ReplayRow::Usable);
	CHECK(out == (std::vector<std::pair<uint64_t, uint64_t>> {{0xa0, 0x51}, {0xb0, 0x52}}) &&
	      waves == (std::vector<uint32_t> {64, 32}));
	// Unresolved: a permutation without identity in this run, one past the list, a generated stage naming no recipe;
	// unresolved wins over the stage limit. A missing wave size reads as 0.
	CHECK(PipelineList::ReplayRowIdentities(two, std::vector<uint64_t> {0xa0, 0}, waves_of, 2, out, waves) ==
	      PipelineList::ReplayRow::Unresolved);
	CHECK(PipelineList::ReplayRowIdentities(two, std::vector<uint64_t> {0xa0}, waves_of, 2, out, waves) ==
	      PipelineList::ReplayRow::Unresolved);
	CHECK(PipelineList::ReplayRowIdentities(rect, std::vector<uint64_t> {0, 0xb0}, waves_of, 2, out, waves) ==
	      PipelineList::ReplayRow::Unresolved);
	auto bad      = rect;
	bad.stages[1] = {PipelineList::GeneratedStageFlag | 3u, false, 0};
	CHECK(PipelineList::ReplayRowIdentities(bad, identities, waves_of, 5, out, waves) == PipelineList::ReplayRow::Unresolved);
	CHECK(PipelineList::ReplayRowIdentities(two, identities, std::vector<uint32_t> {64}, 2, out, waves) ==
	          PipelineList::ReplayRow::Usable &&
	      waves == (std::vector<uint32_t> {64, 0}));
	CHECK(PipelineList::ReplayRowIdentities(PipelineList::Pipeline {}, identities, waves_of, 2, out, waves) ==
	      PipelineList::ReplayRow::Unresolved);
}

// revB: export of records of three or more program stages: bad whether or not their identities resolve (before the stage
// limit was raised none of them decoded); a rect-list record whose program stages do not resolve is unresolved.
void TestExportProgramStages() {
	uint32_t   snapshot_words = 0;
	const auto words          = RectListWords(snapshot_words);
	CHECK(!words.empty());
	if (words.empty()) return;
	std::vector<ShaderJournal::Source> sources = {SourceOf(Code(1, 64), ShaderJournal::Kind::Vertex, 1, 96),
	                                              SourceOf(Code(2, 48), ShaderJournal::Kind::Pixel, 2, 64)};
	std::vector<ShaderJournal::Entry>  entries = {{0, 4, {1, 2}}, {1, 0, {9}}};
	const auto                         vs      = PermutationIdentity(sources[0], entries[0]);
	const auto                         ps      = PermutationIdentity(sources[1], entries[1]);
	const auto                         gen     = *GS::RectListIdentities(Params(2, 5));
	const std::vector<std::pair<uint64_t, uint64_t>> three_unresolved = {{vs, 0x51}, {0x999, 0x51}, {0x998, 0x51}, {ps, 0x52}};
	const std::vector<std::pair<uint64_t, uint64_t>> rect_unresolved  = {{0x999, 0x51}, gen[0], gen[1], {ps, 0x52}};
	std::vector<PipelineJournal::Record>             records          = {
        {0x81, EncodePipelineJournalPayload("lvl", words, snapshot_words, three_unresolved)},
        {0x82, EncodePipelineJournalPayload("lvl", words, snapshot_words, rect_unresolved)}};
	PipelineList::Info info;
	info.title_id         = "PPSA00000";
	info.app_version      = "01.000.000";
	info.input_info_sizes = {96, 64, 48};
	info.state_format     = PipelineList::StateFormat;
	PipelineList::Builder     builder(info);
	PipelineList::ExportStats stats;
	uint64_t                  offset = 4096;
	builder.AddJournals(sources, entries, records,
	                    [&](std::span<const uint32_t>) -> std::optional<PipelineList::Builder::Location> {
		                    offset += 4096;
		                    return PipelineList::Builder::Location {PipelineList::CodeFile::Executable, offset};
	                    },
	                    stats);
	CHECK(stats.pipelines == 2 && stats.pipelines_bad == 1 && stats.pipelines_unresolved == 1 && stats.pipelines_kept == 0);
}

} // namespace

int main() {
	TestRecipeIdentity();
	TestListRoundTrip();
	TestReplayModuleUse();
	TestReplayRowIdentities();
	TestExportProgramStages();
	if (g_failed != 0) {
		std::printf("GeneratedStageTests: %d check(s) failed\n", g_failed);
		return 1;
	}
	std::printf("GeneratedStageTests: all passed\n");
	return 0;
}
