// kyty_pipeline_list predict (clone mode): keys-only list rows for pixel programs no recording session drew, cloned from
// programs that were drawn (design: nps5 work/research/shiprebuild-2026-12-10.md section 4, step E2).
//
// A pixel program's list rows are its source (stage, user data, static state, input info), its permutations (push-data
// cursor, encoded specialization) and the pipelines that use it (state words, layout signature, the other stages). None of
// that is in the program's code: the recording run knew it from the draw. Clone mode borrows it from a drawn sibling:
//  - groups: programs that share draw state (the caller's engine rule; Unity: the vertex/pixel programs of one pass, one
//    member per keyword set);
//  - source class: a key of the program header (the caller's rule) under which drawn programs agree on their source rows;
//  - a member that is not in the list and whose code the store holds takes the source row and permutations of a drawn
//    member of its group WITH THE SAME CLASS (none: not predicted), with its own code hashes, and one pipeline per pipeline
//    of every drawn member of the group: the pixel stage is the new program, the vertex stage its pair partner when the list
//    has that vertex program, else the donor's.
// Nothing here computes a run-time key: the loader turns the rows into permutation identities and pipeline keys with the
// same code as for recorded rows, so a wrong guess is a pipeline no draw asks for (prepare time and disk), never a wrong
// picture. Every predicted pipeline carries the level "~pred" only; the replay orders such records last and counts them
// apart (pipelineCache.cpp, PipelineList::IsPredictedLevel).
#ifndef KYTY_TOOLS_PIPELINE_LIST_PREDICTCLONE_H_
#define KYTY_TOOLS_PIPELINE_LIST_PREDICTCLONE_H_

#include "graphics/host_gpu/renderer/pipeline/pipelineList.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <xxhash.h>

namespace PipelineListTool {

struct PredictMember {
	Libs::Graphics::PipelineList::Hash128                ps; // the pixel program's code (XXH3-128)
	std::optional<Libs::Graphics::PipelineList::Hash128> vs; // its pair partner's code, when known
};
struct PredictGroup {
	std::vector<PredictMember> members;
};
struct PredictInput {
	std::vector<PredictGroup> groups;
	// The source class of a pixel program (0: unknown, never a donor nor a target).
	std::function<uint64_t(const Libs::Graphics::PipelineList::Hash128&)> source_class;
	// The code store: its size in bytes (0: not stored) and the code.
	std::function<uint32_t(const Libs::Graphics::PipelineList::Hash128&)> code_bytes;
	Libs::Graphics::PipelineList::ReadHashFn                              read_code;
	uint64_t                                                              max_pipelines = 0; // 0: no cap
};
struct PredictStats {
	uint64_t groups = 0, groups_with_donor = 0;
	uint64_t unseen = 0, no_code = 0, no_class_donor = 0, sources = 0, permutations = 0;
	uint64_t pipelines = 0, vs_partner = 0, vs_donor = 0, duplicates = 0, capped = 0;
};

namespace PredictDetail {
struct HashOf {
	size_t operator()(const Libs::Graphics::PipelineList::Hash128& h) const noexcept {
		return static_cast<size_t>(h.low ^ (h.high * 0x9E3779B97F4A7C15ull));
	}
};
} // namespace PredictDetail

// The predicted rows for `list` (a self-contained list: the cloned sources, their permutations, the predicted pipelines and
// copies of the other stages' rows they use; files table as `list`'s plus `<runtime>`; levels {"~pred"}). Groups are
// taken in order of their drawn pipelines (most first) and the cap stops the whole prediction.
[[nodiscard]] inline Libs::Graphics::PipelineList::File PredictClones(const Libs::Graphics::PipelineList::File& list,
                                                                     const PredictInput& in, PredictStats& stats) {
	using namespace Libs::Graphics;
	using PipelineList::Hash128;
	using Kind = ShaderJournal::Kind;

	PipelineList::File out;
	out.info   = list.info;
	out.files  = list.files;
	out.levels = {PipelineList::PredictedLevelName};
	auto runtime = PipelineList::RuntimeFileOf(out);
	if (runtime == PipelineList::CodeFile::Executable) {
		out.files.emplace_back(PipelineList::RuntimeFileName);
		runtime = static_cast<PipelineList::CodeFile>(out.files.size());
	}

	// The list: shaders by code, the pipelines of each pixel program (its last stage).
	std::unordered_map<Hash128, uint32_t, PredictDetail::HashOf> by_code;
	for (uint32_t i = 0; i < list.shaders.size(); i++) by_code.emplace(Hash128 {list.shaders[i].code_hash_low, list.shaders[i].code_hash_high}, i);
	const auto shader_of = [&](uint32_t permutation) -> uint32_t {
		return permutation < list.permutations.size() ? list.permutations[permutation].shader : UINT32_MAX;
	};
	std::unordered_map<uint32_t, std::vector<uint32_t>> pixel_pipelines; // list shader -> list pipelines
	std::unordered_map<uint32_t, std::pair<uint32_t, uint64_t>> vertex_use; // list shader -> (permutation, bindings) of a stage 0
	for (uint32_t p = 0; p < list.pipelines.size(); p++) {
		const auto& stages = list.pipelines[p].stages;
		if (stages.size() < 2) continue;
		const auto ps = shader_of(stages.back().permutation);
		if (ps < list.shaders.size() && list.shaders[ps].kind == Kind::Pixel) pixel_pipelines[ps].push_back(p);
		const auto vs = shader_of(stages.front().permutation);
		if (vs < list.shaders.size()) vertex_use.emplace(vs, std::make_pair(stages.front().permutation, stages.front().bindings));
	}
	const auto drawn = [&](const Hash128& code) -> uint32_t {
		const auto found = by_code.find(code);
		if (found == by_code.end() || list.shaders[found->second].kind != Kind::Pixel || !pixel_pipelines.contains(found->second))
			return UINT32_MAX;
		return found->second;
	};

	// Rows copied from the list on first use, by list index.
	std::unordered_map<uint32_t, uint32_t> shader_copy, permutation_copy;
	const auto import_permutation = [&](uint32_t permutation) -> uint32_t {
		if (const auto found = permutation_copy.find(permutation); found != permutation_copy.end()) return found->second;
		const auto source = list.permutations[permutation].shader;
		auto       shader = shader_copy.find(source);
		if (shader == shader_copy.end()) {
			out.shaders.push_back(list.shaders[source]);
			shader = shader_copy.emplace(source, static_cast<uint32_t>(out.shaders.size() - 1)).first;
		}
		auto row   = list.permutations[permutation];
		row.shader = shader->second;
		out.permutations.push_back(std::move(row));
		return permutation_copy.emplace(permutation, static_cast<uint32_t>(out.permutations.size() - 1)).first->second;
	};

	// Groups with the most drawn pipelines first (stable: side-car order within a count).
	std::vector<std::pair<uint64_t, size_t>> order;
	for (size_t g = 0; g < in.groups.size(); g++) {
		uint64_t n = 0;
		std::unordered_set<uint32_t> counted;
		for (const auto& m: in.groups[g].members) {
			const auto d = drawn(m.ps);
			if (d != UINT32_MAX && counted.insert(d).second) n += pixel_pipelines[d].size();
		}
		order.emplace_back(n, g);
	}
	std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

	std::unordered_set<Hash128, PredictDetail::HashOf> predicted; // targets already cloned (a program in several groups)
	std::set<std::tuple<std::vector<uint64_t>, std::vector<uint32_t>>> digests;
	bool full = false;
	for (const auto& [count, g]: order) {
		stats.groups++;
		if (count == 0 || full) continue;
		stats.groups_with_donor++;
		const auto& members = in.groups[g].members;
		std::vector<uint32_t> donors; // list shaders, group order, each once
		for (const auto& m: members) {
			const auto d = drawn(m.ps);
			if (d != UINT32_MAX && std::find(donors.begin(), donors.end(), d) == donors.end()) donors.push_back(d);
		}
		for (const auto& m: members) {
			if (full) break;
			if (by_code.contains(m.ps) || predicted.contains(m.ps)) continue;
			stats.unseen++;
			const auto bytes = in.code_bytes ? in.code_bytes(m.ps) : 0u;
			if (bytes == 0 || bytes % 4 != 0) {
				stats.no_code++;
				continue;
			}
			const auto cls   = in.source_class ? in.source_class(m.ps) : 0u;
			uint32_t   donor = UINT32_MAX;
			for (const auto d: donors) {
				const Hash128 code {list.shaders[d].code_hash_low, list.shaders[d].code_hash_high};
				if (cls != 0 && in.source_class(code) == cls) {
					donor = d;
					break;
				}
			}
			if (donor == UINT32_MAX) {
				stats.no_class_donor++;
				continue;
			}
			std::vector<uint8_t> code(bytes);
			if (!in.read_code || !in.read_code(m.ps, bytes, code)) {
				stats.no_code++;
				continue;
			}
			predicted.insert(m.ps);
			// The source row: the donor's, with this program's code.
			auto row           = list.shaders[donor];
			row.file           = runtime;
			row.offset         = 0;
			row.code_size      = bytes / 4;
			row.code_hash_low  = m.ps.low;
			row.code_hash_high = m.ps.high;
			row.prefix_hash    = PipelineList::CodePrefixHash(code);
			row.hash           = XXH3_64bits(code.data(), code.size());
			row.back_offset = row.back_code_size = 0;
			row.back_hash_low = row.back_hash_high = row.back_prefix_hash = 0;
			out.shaders.push_back(std::move(row));
			const auto target = static_cast<uint32_t>(out.shaders.size() - 1);
			stats.sources++;
			// Its permutations: the donor's (cursor and specialization), in list order.
			std::vector<std::pair<uint32_t, uint32_t>> clones; // donor list permutation -> target out permutation
			for (uint32_t p = 0; p < list.permutations.size(); p++) {
				if (list.permutations[p].shader != donor) continue;
				auto perm   = list.permutations[p];
				perm.shader = target;
				out.permutations.push_back(std::move(perm));
				clones.emplace_back(p, static_cast<uint32_t>(out.permutations.size() - 1));
				stats.permutations++;
			}
			if (clones.empty()) continue;
			const auto clone_for = [&](uint32_t list_permutation) -> uint32_t {
				for (const auto& [from, to]: clones)
					if (from == list_permutation) return to;
				const auto& want = list.permutations[list_permutation];
				for (const auto& [from, to]: clones) {
					const auto& have = list.permutations[from];
					if (have.push_data_cursor == want.push_data_cursor && have.specialization == want.specialization) return to;
				}
				return clones.front().second;
			};
			// The partner vertex program, when the list has it as a vertex stage.
			std::optional<std::pair<uint32_t, uint64_t>> partner;
			if (m.vs.has_value()) {
				if (const auto vs = by_code.find(*m.vs); vs != by_code.end()) {
					if (const auto use = vertex_use.find(vs->second); use != vertex_use.end()) partner = use->second;
				}
			}
			for (const auto d: donors) {
				for (const auto p: pixel_pipelines[d]) {
					if (in.max_pipelines != 0 && stats.pipelines >= in.max_pipelines) {
						stats.capped++;
						full = true;
						break;
					}
					const auto&            source = list.pipelines[p];
					PipelineList::Pipeline pipeline;
					pipeline.levels         = {0};
					pipeline.words          = source.words;
					pipeline.snapshot_words = source.snapshot_words;
					pipeline.key            = source.key ^ (XXH3_64bits(&m.ps, sizeof(m.ps)) | 1u);
					for (size_t s = 0; s < source.stages.size(); s++) {
						auto stage = source.stages[s];
						if (PipelineList::IsGeneratedStage(stage)) {
							// A generated stage (rect-list pair) names its recipe, no list row: kept as it is.
						} else if (s + 1 == source.stages.size()) {
							stage.permutation = clone_for(stage.permutation);
						} else if (s == 0 && partner.has_value()) {
							stage.permutation = import_permutation(partner->first);
							stage.bindings    = partner->second;
						} else {
							stage.permutation = import_permutation(stage.permutation);
						}
						pipeline.stages.push_back(stage);
					}
					std::vector<uint64_t> ids;
					for (const auto& stage: pipeline.stages)
						ids.insert(ids.end(), {uint64_t {stage.permutation}, uint64_t {stage.plain ? 1u : 0u}, stage.bindings});
					if (!digests.emplace(std::move(ids), pipeline.words).second) {
						stats.duplicates++;
						continue;
					}
					(partner.has_value() ? stats.vs_partner : stats.vs_donor)++;
					out.pipelines.push_back(std::move(pipeline));
					stats.pipelines++;
				}
				if (full) break;
			}
		}
	}
	return out;
}

// ---- the side-car tables (an engine extractor writes them next to the code store; hashes only, never shipped) ----------
//   codes.tsv  code_id, hash_low, hash_high (XXH3-128 of the code, hex), bytes
//   hdr.tsv    code_id, stage, kind, <class columns...> (header classes, hex)
//   pairs.tsv  group key columns..., vs, ps   (vs / ps: "kind:code_id" items, comma separated; the group is every column
//              before vs except the last one, the keyword-set id: Unity object + pass)
// code_id is the extractor's own name for a code; only codes.tsv ties it to the store's hash.
struct PredictSideCar {
	std::vector<PredictGroup>                                                        groups;
	std::unordered_map<Libs::Graphics::PipelineList::Hash128, uint64_t, PredictDetail::HashOf> classes;
	uint64_t rows = 0, members = 0, members_without_code = 0, bad_rows = 0;
};

namespace PredictDetail {
inline std::vector<std::string> Split(const std::string& line, char sep) {
	std::vector<std::string> out;
	size_t                   at = 0;
	while (true) {
		const auto next = line.find(sep, at);
		out.push_back(line.substr(at, next == std::string::npos ? std::string::npos : next - at));
		if (next == std::string::npos) break;
		at = next + 1;
	}
	return out;
}
inline bool Hex(const std::string& text, uint64_t& out) {
	if (text.empty() || text.size() > 16) return false;
	uint64_t value = 0;
	for (const char c: text) {
		const int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
		if (d < 0) return false;
		value = (value << 4) | static_cast<uint64_t>(d);
	}
	out = value;
	return true;
}
inline std::vector<std::string> Lines(const std::string& text) {
	std::vector<std::string> out;
	for (auto& line: Split(text, '\n')) {
		if (!line.empty() && line.back() == '\r') line.pop_back();
		if (!line.empty()) out.push_back(std::move(line));
	}
	return out;
}
} // namespace PredictDetail

// False (and `error`) when a table lacks its header columns. Rows that do not parse are counted (bad_rows), not fatal.
[[nodiscard]] inline bool ParsePredictSideCar(const std::string& codes_tsv, const std::string& pairs_tsv, const std::string& hdr_tsv,
                                              const std::string& class_column, uint32_t ps_kind, PredictSideCar& out,
                                              std::string& error) {
	using namespace PredictDetail;
	using Libs::Graphics::PipelineList::Hash128;
	std::unordered_map<std::string, Hash128> codes;
	{
		const auto lines = Lines(codes_tsv);
		if (lines.empty() || Split(lines[0], '\t').size() < 4 || Split(lines[0], '\t')[0] != "code_id") {
			error = "codes table: no header (code_id, hash_low, hash_high, bytes)";
			return false;
		}
		for (size_t i = 1; i < lines.size(); i++) {
			const auto f = Split(lines[i], '\t');
			Hash128    h;
			if (f.size() < 4 || !Hex(f[1], h.low) || !Hex(f[2], h.high)) {
				out.bad_rows++;
				continue;
			}
			codes.emplace(f[0], h);
		}
	}
	{
		const auto lines = Lines(hdr_tsv);
		if (lines.empty()) {
			error = "header table: empty";
			return false;
		}
		const auto head   = Split(lines[0], '\t');
		const auto column = std::find(head.begin(), head.end(), class_column);
		if (head.empty() || head[0] != "code_id" || column == head.end()) {
			error = "header table: no code_id or no column " + class_column;
			return false;
		}
		const auto at = static_cast<size_t>(column - head.begin());
		for (size_t i = 1; i < lines.size(); i++) {
			const auto f = Split(lines[i], '\t');
			uint64_t   cls = 0;
			if (f.size() <= at || !Hex(f[at], cls)) {
				out.bad_rows++;
				continue;
			}
			if (const auto code = codes.find(f[0]); code != codes.end()) out.classes[code->second] = cls | (1ull << 63u); // never 0
		}
	}
	const auto lines = Lines(pairs_tsv);
	if (lines.empty()) {
		error = "pairs table: empty";
		return false;
	}
	const auto head = Split(lines[0], '\t');
	if (head.size() < 4 || head[head.size() - 2] != "vs" || head.back() != "ps") {
		error = "pairs table: the last columns must be vs and ps";
		return false;
	}
	const size_t                            group_columns = head.size() - 3; // without the keyword-set id
	std::map<std::vector<std::string>, size_t> group_of;
	const auto code_of = [&](const std::string& items, std::optional<uint32_t> kind) -> std::optional<Hash128> {
		std::optional<std::pair<uint32_t, Hash128>> best;
		for (const auto& item: Split(items, ',')) {
			const auto colon = item.find(':');
			if (colon == std::string::npos) continue;
			const auto digits = item.substr(0, colon);
			if (digits.empty() || digits.size() > 9 || digits.find_first_not_of("0123456789") != std::string::npos) continue;
			const auto k = static_cast<uint64_t>(std::stoul(digits)); // the chunk kind, decimal
			const auto code = codes.find(item.substr(colon + 1));
			if (code == codes.end()) continue;
			if (kind.has_value() ? k == *kind : (!best.has_value() || k < best->first)) best = std::make_pair(static_cast<uint32_t>(k), code->second);
		}
		if (!best.has_value()) return std::nullopt;
		return best->second;
	};
	for (size_t i = 1; i < lines.size(); i++) {
		const auto f = Split(lines[i], '\t');
		if (f.size() != head.size()) {
			out.bad_rows++;
			continue;
		}
		out.rows++;
		const std::vector<std::string> key(f.begin(), f.begin() + static_cast<std::ptrdiff_t>(group_columns));
		auto                           group = group_of.find(key);
		if (group == group_of.end()) {
			out.groups.emplace_back();
			group = group_of.emplace(key, out.groups.size() - 1).first;
		}
		const auto ps = code_of(f[f.size() - 1], ps_kind);
		if (!ps.has_value()) {
			out.members_without_code++;
			continue;
		}
		out.groups[group->second].members.push_back({*ps, code_of(f[f.size() - 2], std::nullopt)});
		out.members++;
	}
	return true;
}

} // namespace PipelineListTool

#endif // KYTY_TOOLS_PIPELINE_LIST_PREDICTCLONE_H_
