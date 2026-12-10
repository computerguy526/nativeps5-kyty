#pragma once

// nps5 cachekeys: KYTY_DIAG_LIVE_KEYS (diagnostic, default off; header only, no Vulkan, unit-tested
// by tests/LiveKeyDiagTests.cpp).
//
// A pipeline the game creates that the launch replay did not build (its content key is neither a
// loaded journal record nor a pipeline the list replay built) compiles live. This finds the
// list or journal row nearest to it and names the fields that differ, so a key mismatch between
// what prepare built and what play needs shows in one run (RyGT FIX-SGT-309: the same pipeline
// built by a draw and by the next start's precompile hashed to different cache names; nxnative
// b34fd0980: one default flag differed between prepare and play, 0 % hits).
//
// The record format is the pipeline journal's (EncodePipelineJournalPayload, pipelineList.h): per
// stage (permutation identity, bindings hash), then GraphicsPipelineSnapshot::Serialize words
// (pipelineSnapshot.cpp), the layout signature length and the signature. Describe() walks the
// same format and names every word; module hash words are marked, since list rows store 0 there
// and the stage identities already name the shaders.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics::LiveKeyDiag {

// PipelineList::PlainModuleIdentitySalt (pipelineList.h; pipelineCache.cpp asserts they are equal):
// the mip-statistics "plain" module of a permutation has identity ^ this.
inline constexpr uint64_t TwinSalt = 0x9E3779B97F4A7C15ull;

struct Field {
	std::string name;
	uint32_t    value  = 0;
	bool        module = false; // a shader module hash word (not compared)
};

namespace Detail {

class Walker {
public:
	Walker(std::span<const uint32_t> words, std::vector<Field>& out): m_words(words), m_out(out) {}
	bool Take(const std::string& name, uint32_t* value = nullptr, bool module = false) {
		if (m_at >= m_words.size()) return m_ok = false;
		if (value != nullptr) *value = m_words[m_at];
		m_out.push_back({name, m_words[m_at++], module});
		return true;
	}
	[[nodiscard]] bool   Ok() const { return m_ok; }
	[[nodiscard]] size_t At() const { return m_at; }
	void                 Fail() { m_ok = false; }

private:
	std::span<const uint32_t> m_words;
	std::vector<Field>&       m_out;
	size_t                    m_at = 0;
	bool                      m_ok = true;
};

inline std::string Idx(const char* base, uint32_t i, const char* field = "") {
	return std::string(base) + "[" + std::to_string(i) + "]" + field;
}

inline void Stencil(Walker& w, const char* face) {
	for (const char* f: {".failOp", ".passOp", ".depthFailOp", ".compareOp", ".compareMask",
	                     ".writeMask", ".reference"}) {
		w.Take(std::string("depthStencil.") + face + f);
	}
}

// The snapshot words (pipelineSnapshot.cpp Serialize); false when they do not parse.
inline bool Snapshot(Walker& w) {
	constexpr uint32_t Magic = 0x324e5350u, MagicTess = 0x334e5350u, Mixed = 0x584d5350u,
	                   Spec = 0x50535350u, End = 0x00444e45u;
	uint32_t           magic = 0, n = 0;
	if (!w.Take("format", &magic) || (magic != Magic && magic != MagicTess)) return false;
	w.Take("mesh");
	w.Take("viewMask");
	w.Take("depthFormat");
	w.Take("stencilFormat");
	if (!w.Take("color.count", &n) || n > 8) return false;
	for (uint32_t i = 0; i < n; i++)
		w.Take(Idx("color", i, ".format"));
	if (!w.Take("stage.count", &n) || n > 5) return false;
	for (uint32_t i = 0; i < n; i++) {
		uint32_t length = 0;
		w.Take(Idx("stage", i, ".stage"));
		w.Take(Idx("stage", i, ".module.lo"), nullptr, true);
		w.Take(Idx("stage", i, ".module.hi"), nullptr, true);
		if (!w.Take(Idx("stage", i, ".entry.length"), &length) || length > 256) return false;
		for (uint32_t k = 0; k < (length + 3u) / 4u; k++)
			w.Take(Idx("stage", i, ".entry") + Idx("", k));
		w.Take(Idx("stage", i, ".subgroup"));
	}
	if (magic == MagicTess) w.Take("tessellation.patchControlPoints");
	if (!w.Take("vertex.bindings", &n) || n > 64) return false;
	for (uint32_t i = 0; i < n; i++) {
		w.Take(Idx("vertex.binding", i, ".binding"));
		w.Take(Idx("vertex.binding", i, ".stride"));
		w.Take(Idx("vertex.binding", i, ".inputRate"));
	}
	if (!w.Take("vertex.attributes", &n) || n > 64) return false;
	for (uint32_t i = 0; i < n; i++) {
		w.Take(Idx("vertex.attribute", i, ".location"));
		w.Take(Idx("vertex.attribute", i, ".binding"));
		w.Take(Idx("vertex.attribute", i, ".format"));
		w.Take(Idx("vertex.attribute", i, ".offset"));
	}
	for (const char* f: {"topology",
	                     "primitiveRestart",
	                     "viewportCount",
	                     "scissorCount",
	                     "depthClipControl",
	                     "depthClipControl.negativeOneToOne",
	                     "raster.depthClamp",
	                     "raster.discard",
	                     "raster.polygonMode",
	                     "raster.cullMode",
	                     "raster.frontFace",
	                     "raster.depthBias",
	                     "raster.depthBiasConstant",
	                     "raster.depthBiasClamp",
	                     "raster.depthBiasSlope",
	                     "raster.lineWidth",
	                     "raster.provokingVertex",
	                     "raster.provokingVertexMode",
	                     "raster.depthClip",
	                     "raster.depthClipEnable",
	                     "multisample.flags",
	                     "multisample.samples",
	                     "multisample.sampleShading",
	                     "multisample.minSampleShading",
	                     "multisample.alphaToCoverage",
	                     "multisample.alphaToOne",
	                     "depthStencil",
	                     "depthStencil.flags",
	                     "depthStencil.depthTest",
	                     "depthStencil.depthWrite",
	                     "depthStencil.depthCompareOp",
	                     "depthStencil.depthBoundsTest",
	                     "depthStencil.stencilTest"}) {
		w.Take(f);
	}
	Stencil(w, "front");
	Stencil(w, "back");
	for (const char* f: {"depthStencil.minDepthBounds", "depthStencil.maxDepthBounds",
	                     "blend.flags", "blend.logicOpEnable", "blend.logicOp", "blend.constant[0]",
	                     "blend.constant[1]", "blend.constant[2]", "blend.constant[3]"}) {
		w.Take(f);
	}
	if (!w.Take("blend.attachments", &n) || n > 8) return false;
	for (uint32_t i = 0; i < n; i++) {
		for (const char* f: {".enable", ".srcColor", ".dstColor", ".colorOp", ".srcAlpha",
		                     ".dstAlpha", ".alphaOp", ".writeMask"}) {
			w.Take(Idx("blend", i, f));
		}
	}
	w.Take("colorWrite");
	if (!w.Take("colorWrite.count", &n) || n > 8) return false;
	for (uint32_t i = 0; i < n; i++)
		w.Take(Idx("colorWrite", i));
	if (!w.Take("dynamic.count", &n) || n > 128) return false;
	for (uint32_t i = 0; i < n; i++)
		w.Take(Idx("dynamic", i));
	w.Take("basePipelineIndex");
	uint32_t block = 0;
	if (!w.Take("block", &block)) return false;
	if (block == Mixed) {
		w.Take("mixed.reduction");
		w.Take("mixed.reductionMode");
		w.Take("mixed.sampleCount");
		w.Take("mixed.depthStencilSamples");
		if (!w.Take("mixed.colorSamples.count", &n) || n > 8) return false;
		for (uint32_t i = 0; i < n; i++)
			w.Take(Idx("mixed.colorSamples", i));
		if (!w.Take("block", &block)) return false;
	}
	if (block == Spec) {
		uint32_t stages = 0;
		if (!w.Take("spec.stages", &stages) || stages > 5) return false;
		for (uint32_t s = 0; s < stages; s++) {
			const auto base = Idx("spec", s);
			if (!w.Take(base + ".entries", &n) || n > 256) return false;
			for (uint32_t i = 0; i < n; i++) {
				w.Take(base + Idx(".entry", i, ".id"));
				w.Take(base + Idx(".entry", i, ".offset"));
				w.Take(base + Idx(".entry", i, ".size"));
			}
			uint32_t bytes = 0;
			if (!w.Take(base + ".data.bytes", &bytes) || bytes > 4096) return false;
			for (uint32_t i = 0; i < (bytes + 3u) / 4u; i++)
				w.Take(base + Idx(".data", i));
		}
		if (!w.Take("block", &block)) return false;
	}
	return w.Ok() && block == End;
}

} // namespace Detail

// Every word of a record's `words` (snapshot words, then the layout signature length and the
// signature), named. Words the walk cannot place are named "word[<index>]".
[[nodiscard]] inline std::vector<Field> Describe(std::span<const uint32_t> words,
                                                 uint32_t                  snapshot_words) {
	std::vector<Field> out;
	const auto         snapshot = words.subspan(0, std::min<size_t>(snapshot_words, words.size()));
	Detail::Walker     w(snapshot, out);
	size_t             at = 0;
	if (Detail::Snapshot(w) && w.At() == snapshot.size()) {
		at = snapshot.size();
	} else {
		out.clear();
	}
	for (; at < snapshot.size(); at++)
		out.push_back({Detail::Idx("word", static_cast<uint32_t>(at)), words[at]});
	if (words.size() > snapshot.size()) {
		out.push_back({"layout.size", words[snapshot.size()]});
		for (size_t i = snapshot.size() + 1; i < words.size(); i++) {
			out.push_back(
			    {Detail::Idx("layout", static_cast<uint32_t>(i - snapshot.size() - 1)), words[i]});
		}
	}
	return out;
}

struct Difference {
	std::string name;
	uint32_t    live = 0, row = 0;
	bool        live_only = false, row_only = false;
};

// The fields whose values differ (module hash words left out), in the live record's order, then
// the row's extra fields.
[[nodiscard]] inline std::vector<Difference> Diff(const std::vector<Field>& live,
                                                  const std::vector<Field>& row) {
	std::unordered_map<std::string, const Field*> by_name;
	for (const auto& f: row)
		by_name.emplace(f.name, &f);
	std::vector<Difference> out;
	for (const auto& f: live) {
		if (f.module) continue;
		const auto it = by_name.find(f.name);
		if (it == by_name.end()) {
			out.push_back({f.name, f.value, 0, true, false});
		} else if (it->second->value != f.value) {
			out.push_back({f.name, f.value, it->second->value, false, false});
		}
	}
	std::unordered_map<std::string, bool> in_live;
	for (const auto& f: live)
		in_live.emplace(f.name, true);
	for (const auto& f: row) {
		if (!f.module && !in_live.contains(f.name))
			out.push_back({f.name, 0, f.value, false, true});
	}
	return out;
}

using Identities = std::vector<std::pair<uint64_t, uint64_t>>; // per stage: identity, bindings

struct Record {
	uint64_t              key = 0;
	Identities            identities;
	std::vector<uint32_t> words;
	uint32_t              snapshot_words = 0;
	std::string           source; // "journal", "list", "twin", "predicted"
};

enum class Match {
	SameState,  // a row with these stages and this state: not built by the replay (or not yet)
	SameStages, // a row with these stages (identities and bindings); its state differs
	Bindings,   // the same shaders, other bindings hashes
	Twin,       // the same stages but the pixel stage's other mip-statistics form
	SameFirst,  // a row with this vertex (or mesh) stage only
	SameLast,   // a row with this pixel stage only
	None,       // no row shares a stage
};

[[nodiscard]] inline const char* MatchName(Match m) {
	switch (m) {
		case Match::SameState: return "a row with this state exists (not built by the replay)";
		case Match::SameStages: return "same shader pair, state differs";
		case Match::Bindings: return "same shaders, bindings hash differs";
		case Match::Twin: return "pixel stage is the other mip-statistics form (twin)";
		case Match::SameFirst: return "only the vertex stage matches";
		case Match::SameLast: return "only the pixel stage matches";
		case Match::None: return "no row shares a stage";
	}
	return "?";
}

struct Report {
	Match                   match   = Match::None;
	const Record*           nearest = nullptr;
	std::vector<Difference> differences;
};

// The replay's rows (journal records and list rows of this start), searched by stage identities.
class Index {
public:
	void Add(Record record) {
		const auto i = static_cast<uint32_t>(m_records.size());
		if (!record.identities.empty()) {
			m_by_stages[StagesKey(record.identities, true)].push_back(i);
			m_by_shaders[StagesKey(record.identities, false)].push_back(i);
			m_by_first[record.identities.front().first].push_back(i);
			m_by_last[record.identities.back().first].push_back(i);
		}
		m_records.push_back(std::move(record));
	}
	[[nodiscard]] size_t Size() const { return m_records.size(); }

	[[nodiscard]] Report Find(const Identities& identities, std::span<const uint32_t> words,
	                          uint32_t snapshot_words) const {
		Report report;
		if (identities.empty()) return report;
		const auto live = Describe(words, snapshot_words);
		const auto pick = [&](const std::vector<uint32_t>* rows, Match match) {
			if (rows == nullptr || rows->empty()) return false;
			size_t best = SIZE_MAX;
			size_t seen = 0;
			for (const auto i: *rows) {
				if (++seen > MaxCandidates) break;
				const auto& row  = m_records[i];
				auto        diff = Diff(live, Describe(row.words, row.snapshot_words));
				if (diff.size() < best) {
					best               = diff.size();
					report.nearest     = &row;
					report.differences = std::move(diff);
				}
			}
			report.match = match == Match::SameStages && best == 0 ? Match::SameState : match;
			return true;
		};
		if (pick(Lookup(m_by_stages, StagesKey(identities, true)), Match::SameStages))
			return report;
		if (pick(Lookup(m_by_shaders, StagesKey(identities, false)), Match::Bindings))
			return report;
		auto twin = identities;
		twin.back().first ^= TwinSalt;
		if (pick(Lookup(m_by_shaders, StagesKey(twin, false)), Match::Twin)) return report;
		if (identities.size() > 1 &&
		    pick(Lookup(m_by_first, identities.front().first), Match::SameFirst))
			return report;
		if (pick(Lookup(m_by_last, identities.back().first), Match::SameLast)) return report;
		return report;
	}

	static constexpr size_t MaxCandidates = 4096;

private:
	static uint64_t StagesKey(const Identities& identities, bool with_bindings) {
		uint64_t   h   = 1469598103934665603ull;
		const auto mix = [&](uint64_t v) {
			for (int b = 0; b < 8; b++) {
				h ^= (v >> (8 * b)) & 0xffu;
				h *= 1099511628211ull;
			}
		};
		mix(identities.size());
		for (const auto& [identity, bindings]: identities) {
			mix(identity);
			mix(with_bindings ? bindings : 0);
		}
		return h;
	}
	static const std::vector<uint32_t>*
	Lookup(const std::unordered_map<uint64_t, std::vector<uint32_t>>& map, uint64_t key) {
		const auto it = map.find(key);
		return it == map.end() ? nullptr : &it->second;
	}

	std::vector<Record>                                 m_records;
	std::unordered_map<uint64_t, std::vector<uint32_t>> m_by_stages, m_by_shaders, m_by_first,
	    m_by_last;
};

// One log line (without the "Live key:" prefix the caller adds): the live pipeline, the match
// class, the nearest row and up to `max_fields` differing fields as name live/row.
[[nodiscard]] inline std::string Format(uint64_t key, const Identities& identities,
                                        const Report& report, size_t max_fields = 8) {
	char buf[160];
	std::snprintf(buf, sizeof(buf), "pipeline %016llx stages %zu",
	              static_cast<unsigned long long>(key), identities.size());
	std::string out = buf;
	for (size_t i = 0; i < identities.size(); i++) {
		std::snprintf(buf, sizeof(buf), " %016llx/%016llx",
		              static_cast<unsigned long long>(identities[i].first),
		              static_cast<unsigned long long>(identities[i].second));
		out += buf;
	}
	out += ": ";
	out += MatchName(report.match);
	if (report.nearest == nullptr) return out;
	std::snprintf(buf, sizeof(buf), "; nearest %s row %016llx", report.nearest->source.c_str(),
	              static_cast<unsigned long long>(report.nearest->key));
	out += buf;
	if (report.match == Match::Bindings || report.match == Match::Twin) {
		for (size_t i = 0; i < identities.size() && i < report.nearest->identities.size(); i++) {
			const auto& a = identities[i];
			const auto& b = report.nearest->identities[i];
			if (a == b) continue;
			std::snprintf(buf, sizeof(buf), "; stage %zu %s %016llx/%016llx row %016llx/%016llx", i,
			              a.first != b.first ? "identity" : "bindings",
			              static_cast<unsigned long long>(a.first),
			              static_cast<unsigned long long>(a.second),
			              static_cast<unsigned long long>(b.first),
			              static_cast<unsigned long long>(b.second));
			out += buf;
		}
	}
	std::snprintf(buf, sizeof(buf), "; %zu field(s) differ", report.differences.size());
	out += buf;
	for (size_t i = 0; i < report.differences.size() && i < max_fields; i++) {
		const auto& d = report.differences[i];
		if (d.live_only) {
			std::snprintf(buf, sizeof(buf), "%s %s=%u (row: none)", i == 0 ? ":" : ",",
			              d.name.c_str(), d.live);
		} else if (d.row_only) {
			std::snprintf(buf, sizeof(buf), "%s %s=none (row: %u)", i == 0 ? ":" : ",",
			              d.name.c_str(), d.row);
		} else {
			std::snprintf(buf, sizeof(buf), "%s %s=%u (row: %u)", i == 0 ? ":" : ",",
			              d.name.c_str(), d.live, d.row);
		}
		out += buf;
	}
	if (report.differences.size() > max_fields) out += ", ...";
	return out;
}

} // namespace Libs::Graphics::LiveKeyDiag
