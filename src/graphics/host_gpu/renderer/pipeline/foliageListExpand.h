#pragma once

// nps5 foliage prewarm (KYTY_FOLIAGE_PREWARM, with KYTY_FOLIAGE_FILE): a pipeline list holds the
// wind pipelines as the game draws them (stock vertex program). The foliage keys switch those
// programs to variants (STILL pins, FAST nostore / export aliases) whose static key differs, so
// the first draw after a key press compiled them in play. ExpandListVariants adds, before the list
// is replayed, one vertex source + permutation + pipeline per variant state of every list pipeline
// whose vertex program has table rows: the same code, input info and specialization, the variant
// static key, the pipeline's state words and other stages unchanged. Generic: the variants follow
// from the list and the table, no level harvest.
//
// Duck-typed over the list types (PipelineList::File / Resolved, ShaderJournal::Source) so the
// tests use small stand-ins:
//   effects_for(const Source& vs, const Source* ps) -> std::vector<E>   (the variant states)
//   make_variant(const Source& stock, const E& e, Source& out) -> bool   (out = stock with the
//                                                                         variant static key)
// A variant whose key equals the stock key is skipped; each (source, key) is added once, each
// (permutation, variant source) once, each (pipeline, variant permutation) once.

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

namespace Libs::Graphics::FoliageListExpand {

struct Stats {
	uint32_t pipelines_seen     = 0; // list pipelines whose vertex program has variants
	uint32_t sources_added      = 0;
	uint32_t permutations_added = 0;
	uint32_t pipelines_added    = 0;
};

template <typename Vec>
void PushAligned(Vec& v, size_t aligned_size, size_t from) {
	if (v.size() == aligned_size && from < v.size()) {
		const typename Vec::value_type copy = v[from]; // a value (vector<bool> proxies alias)
		v.push_back(copy);
	}
}

template <typename File, typename Resolved, typename IsVertex, typename IsPixel,
          typename EffectsFor, typename MakeVariant>
Stats ExpandListVariants(File& file, Resolved& r, IsVertex&& is_vertex, IsPixel&& is_pixel,
                         EffectsFor&& effects_for, MakeVariant&& make_variant) {
	Stats              st;
	constexpr uint32_t kNone     = UINT32_MAX;
	const size_t       pipelines = file.pipelines.size();
	std::map<std::pair<uint32_t, std::vector<uint32_t>>, uint32_t> source_of; // (stock, key) -> new
	std::map<std::pair<uint32_t, uint32_t>, uint32_t>
	                                      permutation_of; // (stock perm, new src) -> new
	std::set<std::pair<size_t, uint32_t>> pipeline_done;  // (pipeline, new perm)
	const auto                            source_of_permutation = [&](uint32_t p) -> uint32_t {
		if (p >= r.permutation_entry.size()) return kNone;
		const auto k = r.permutation_entry[p];
		if (k == kNone || k >= r.entries.size()) return kNone;
		const auto s = r.entries[k].source;
		return s < r.sources.size() && s < r.usable.size() && r.usable[s] ? s : kNone;
	};
	for (size_t pi = 0; pi < pipelines; pi++) {
		if (file.pipelines[pi].stages.empty()) continue;
		const uint32_t p0 = file.pipelines[pi].stages[0].permutation;
		const uint32_t s0 = source_of_permutation(p0);
		if (s0 == kNone || !is_vertex(r.sources[s0])) continue;
		uint32_t ps_source = kNone;
		for (const auto& stage: file.pipelines[pi].stages) {
			const auto s = source_of_permutation(stage.permutation);
			if (s != kNone && is_pixel(r.sources[s])) ps_source = s;
		}
		// effects_for may see r.sources grow below: take what it needs first.
		const auto effects =
		    effects_for(r.sources[s0], ps_source != kNone ? &r.sources[ps_source] : nullptr);
		if (effects.empty()) continue;
		st.pipelines_seen++;
		for (const auto& e: effects) {
			auto variant = r.sources[s0];
			if (!make_variant(r.sources[s0], e, variant)) continue;
			if (variant.static_state == r.sources[s0].static_state) continue;
			// New source (the list shader record and the resolved source, index-aligned).
			const auto skey = std::make_pair(s0, variant.static_state);
			uint32_t   s1   = kNone;
			if (const auto found = source_of.find(skey); found != source_of.end()) {
				s1 = found->second;
			} else {
				const size_t aligned = r.sources.size();
				s1                   = static_cast<uint32_t>(aligned);
				PushAligned(r.usable, aligned, s0);
				PushAligned(r.pending, aligned, s0);
				PushAligned(r.offsets, aligned, s0);
				PushAligned(r.back_offsets, aligned, s0);
				if (file.shaders.size() == aligned) {
					auto shader         = file.shaders[s0];
					shader.static_state = variant.static_state;
					file.shaders.push_back(std::move(shader));
				}
				r.sources.push_back(std::move(variant));
				if (r.usable.size() != r.sources.size()) r.usable.resize(r.sources.size(), true);
				source_of.emplace(skey, s1);
				st.sources_added++;
			}
			// New permutation of it (the stock permutation's push data and specialization).
			const auto pkey = std::make_pair(p0, s1);
			uint32_t   p1   = kNone;
			if (const auto found = permutation_of.find(pkey); found != permutation_of.end()) {
				p1 = found->second;
			} else {
				p1                 = static_cast<uint32_t>(file.permutations.size());
				auto permutation   = file.permutations[p0];
				permutation.shader = s1;
				file.permutations.push_back(std::move(permutation));
				auto entry   = r.entries[r.permutation_entry[p0]];
				entry.source = s1;
				r.entries.push_back(std::move(entry));
				r.entry_permutation.push_back(p1);
				r.permutation_entry.resize(file.permutations.size(), kNone);
				r.permutation_entry[p1] = static_cast<uint32_t>(r.entries.size() - 1);
				permutation_of.emplace(pkey, p1);
				st.permutations_added++;
			}
			if (!pipeline_done.insert({pi, p1}).second) continue;
			auto pipeline                  = file.pipelines[pi];
			pipeline.stages[0].permutation = p1;
			file.pipelines.push_back(std::move(pipeline));
			st.pipelines_added++;
		}
	}
	return st;
}

} // namespace Libs::Graphics::FoliageListExpand
