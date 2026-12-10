// psm cache tool (work/psmetal/cache_tool.sh builds it): journals and lists of psm_cache.h, no game, no GPU.
//   convert <out.psm.list> <in.kyplst>...    the Vulkan renderer's lists -> records of this renderer
//   merge <out> <in>...                      union of journals/lists, ordered by earliest use
//   show <in> [all]                          what it holds
//   programs <in>                            the guest programs and program pairs, by digest
//   coverage <live journal> <list>           how much of what a session used the list names
#include "graphics/psm/psm_cache.h"
#include "graphics/psm/psm_cache_list.h"
#include "graphics/psm/psm_cache_state.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;
using namespace Libs::Graphics::Psm::Cache;

// FormatIsInteger lives in psm_pipeline.mm (Metal); the tool needs this one function.
namespace Libs::Graphics::Psm {
bool FormatIsInteger(uint32_t f) {
	static const std::set<uint32_t> integers {13, 14, 23, 24, 33, 34, 53, 54, 63, 64, 73, 74, 91, 103, 104, 113, 114, 123, 124};
	return integers.contains(f);
}
} // namespace Libs::Graphics::Psm

static bool Load(const char* path, Records& out) {
	if (!ReadRecords(path, out)) {
		std::fprintf(stderr, "cannot read %s\n", path);
		return false;
	}
	return true;
}

static void Show(const Records& r) {
	std::map<uint32_t, int> stages;
	for (const auto& s: r.shaders) stages[s.stage]++;
	std::printf("shaders %zu (vs %d, ps %d, cs %d, ms %d), pipelines %zu, damaged bytes %" PRIu64 "\n", r.shaders.size(), stages[1],
	            stages[2], stages[4], stages[5], r.pipelines.size(), r.damaged_bytes);
}

static double Percent(size_t part, size_t of) {
	return of == 0 ? 100.0 : 100.0 * static_cast<double>(part) / static_cast<double>(of);
}

static int Coverage(const Records& live, const Records& list) {
	std::set<std::pair<uint32_t, uint64_t>> programs, guests;
	for (const auto& s: list.shaders) {
		programs.insert({s.stage, s.program});
		guests.insert({s.stage, s.guest});
	}
	std::map<uint32_t, std::array<size_t, 3>> by_stage; // live, program known, exact guest shader known
	std::map<uint64_t, const ShaderRecord*>   live_shader, list_shader;
	for (const auto& s: live.shaders) {
		auto& n = by_stage[s.stage];
		n[0]++;
		n[1] += programs.contains({s.stage, s.program}) ? 1 : 0;
		n[2] += guests.contains({s.stage, s.guest}) ? 1 : 0;
		live_shader[s.Key()] = &s;
	}
	for (const auto& s: list.shaders) list_shader[s.Key()] = &s;
	const char* names[] {"?", "vs", "ps", "?", "cs", "ms"};
	for (const auto& [stage, n]: by_stage) {
		std::printf("%s: %zu used; program in the list %zu (%.1f %%), exact guest shader %zu (%.1f %%)\n", stage < 6 ? names[stage] : "?",
		            n[0], n[1], Percent(n[1], n[0]), n[2], Percent(n[2], n[0]));
	}
	// Pipelines by guest shaders (a record of a list does not know the missing pixel inputs).
	using Pair = std::pair<uint64_t, uint64_t>;
	const auto pair_of = [](const PipelineRecord& p, const std::map<uint64_t, const ShaderRecord*>& shaders) -> Pair {
		const auto v = shaders.find(p.vertex), f = shaders.find(p.fragment);
		return {v != shaders.end() ? v->second->guest : 0, f != shaders.end() ? f->second->guest : 0};
	};
	std::map<Pair, std::vector<const PipelineRecord*>> known;
	for (const auto& p: list.pipelines) known[pair_of(p, list_shader)].push_back(&p);
	size_t                     exact = 0, pairs = 0;
	std::map<std::string, int> differences;
	for (const auto& p: live.pipelines) {
		const auto it = known.find(pair_of(p, live_shader));
		if (it == known.end()) continue;
		pairs++;
		size_t                   best = SIZE_MAX;
		std::vector<std::string> best_names;
		for (const auto* k: it->second) {
			std::map<std::string, uint32_t> a, b;
			for (const auto& f: DescribeState(p.state)) a[f.name] = f.value;
			for (const auto& f: DescribeState(k->state)) b[f.name] = f.value;
			std::vector<std::string> diff;
			for (const auto& [n, v]: a)
				if (!b.contains(n) || b[n] != v) diff.push_back(n + (b.contains(n) ? " " + std::to_string(v) + " list " + std::to_string(b[n]) : " +"));
			for (const auto& [n, v]: b)
				if (!a.contains(n)) diff.push_back(n + " -");
			if (diff.size() < best) {
				best       = diff.size();
				best_names = diff;
			}
		}
		if (best == 0) exact++;
		for (const auto& n: best_names) differences[n]++;
	}
	std::printf("pipelines: %zu used; shader pair in the list %zu (%.1f %%), exact state too %zu (%.1f %%)\n", live.pipelines.size(), pairs,
	            Percent(pairs, live.pipelines.size()), exact, Percent(exact, live.pipelines.size()));
	std::vector<std::pair<int, std::string>> top;
	for (const auto& [n, c]: differences) top.push_back({c, n});
	std::sort(top.rbegin(), top.rend());
	for (size_t i = 0; i < top.size() && i < 15; i++) std::printf("  differs: %-40s %d\n", top[i].second.c_str(), top[i].first);
	return 0;
}

int main(int argc, char** argv) {
	const std::string command = argc > 1 ? argv[1] : "";
	if (command == "convert" && argc > 3) {
		Records out;
		for (int i = 3; i < argc; i++) {
			std::ifstream        in(argv[i], std::ios::binary);
			std::vector<uint8_t> bytes {std::istreambuf_iterator<char>(in), {}};
			PipelineList::File   file;
			std::string          error;
			if (!PipelineList::Decode(bytes, file, &error)) {
				std::fprintf(stderr, "%s: %s\n", argv[i], error.c_str());
				return 1;
			}
			ListStats stats;
			FromPipelineList(file, out, stats);
			std::printf("%s %s: %" PRIu64 " permutations -> %" PRIu64 " shaders; %" PRIu64 " pipelines -> %" PRIu64 " (%" PRIu64
			            " equal once converted, %" PRIu64 " rect lists); not converted: %" PRIu64 " unresolved, %" PRIu64
			            " bad state, %" PRIu64 " unknown format\n",
			            file.info.title_id.c_str(), file.info.app_version.c_str(), stats.permutations, stats.shaders, stats.pipelines,
			            stats.converted, stats.merged, stats.rect_lists, stats.unresolved, stats.bad_state, stats.unknown_format);
		}
		Show(out);
		return WriteRecords(argv[2], out) ? 0 : 1;
	}
	if (command == "merge" && argc > 3) {
		std::vector<Records> in(static_cast<size_t>(argc - 3));
		for (int i = 3; i < argc; i++)
			if (!Load(argv[i], in[static_cast<size_t>(i - 3)])) return 1;
		const auto out = MergeRecords(in);
		Show(out);
		return WriteRecords(argv[2], out) ? 0 : 1;
	}
	if (command == "show" && argc > 2) {
		Records r;
		if (!Load(argv[2], r)) return 1;
		Show(r);
		for (size_t i = 0; argc > 3 && i < r.order.size(); i++) {
			const auto& item = r.order[i];
			const auto  key  = item.pipeline ? r.pipelines[item.index].Key() : r.shaders[item.index].Key();
			const auto  u    = r.usage.find(key);
			std::printf("%5zu %s %016" PRIx64 " uses %" PRIu64 "\n", i, item.pipeline ? "pipeline" : "shader  ", key,
			            u != r.usage.end() ? u->second.uses : 0);
		}
		return 0;
	}
	if (command == "programs" && argc > 2) {
		Records r;
		if (!Load(argv[2], r)) return 1;
		const auto program = [&](uint64_t key) {
			const auto it = r.shader_index.find(key);
			return it != r.shader_index.end() ? r.shaders[it->second].program : 0;
		};
		std::set<std::string> lines;
		char                  text[80];
		for (const auto& s: r.shaders) {
			std::snprintf(text, sizeof(text), "stage %u %016" PRIx64, s.stage, s.program);
			lines.insert(text);
		}
		for (const auto& p: r.pipelines) {
			std::snprintf(text, sizeof(text), "pair %016" PRIx64 " %016" PRIx64, program(p.vertex), program(p.fragment));
			lines.insert(text);
		}
		for (const auto& l: lines) std::printf("%s\n", l.c_str());
		return 0;
	}
	if (command == "coverage" && argc > 3) {
		Records live, list;
		if (!Load(argv[2], live) || !Load(argv[3], list)) return 1;
		return Coverage(live, list);
	}
	std::fprintf(stderr, "cache_tool convert <out> <kyplst>... | merge <out> <in>... | show <in> [all] | coverage <live> <list>\n");
	return 2;
}
