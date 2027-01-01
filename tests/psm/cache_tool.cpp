// psm cache tool (work/psmetal/cache_tool.sh builds it): journals and lists of psm_cache.h, no game, no GPU.
//   convert <out.psm.list> <in.kyplst>...    the Vulkan renderer's lists -> records of this renderer
//   merge <out> <in>...                      union of journals/lists, ordered by earliest use
//   show <in> [all]                          what it holds
//   programs <in>                            the guest programs and program pairs, by digest
//   coverage <live journal> <list>           how much of what a session used the list names
//   expand <out list.psm> <out mine.psm> <psm_list_corpus dir> <list.kyplst> <0|1|2: CountingStages>
//   newest <journal> <n> <list>              its pipelines from the n-th on, and what the list has of each
#include "graphics/psm/psm_cache.h"
#include "graphics/psm/psm_cache_list.h"
#include "graphics/psm/psm_cache_state.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>

namespace Common { // (shaderStaticKey.cpp's checks)
void DbgExitIfHandler(const char* expr, const char*, int line) {
	std::fprintf(stderr, "exit if %s (%d)\n", expr, line);
	std::abort();
}
} // namespace Common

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
	// The same guest shader in another form (clip space fixed up, a ray limit...): another module.
	std::set<std::tuple<uint32_t, uint64_t, uint32_t>> forms;
	for (const auto& s: list.shaders) forms.insert({s.stage, s.guest, s.variant});
	std::map<std::pair<uint32_t, uint32_t>, size_t> other_forms;
	for (const auto& s: live.shaders) {
		if (guests.contains({s.stage, s.guest}) && !forms.contains({s.stage, s.guest, s.variant})) other_forms[{s.stage, s.variant}]++;
	}
	// Pixel programs that count their mip levels (psm_program.cpp): the list's plain twin is there.
	size_t counting = 0, unknown = 0;
	for (const auto& s: live.shaders) {
		if (s.stage != 2 || guests.contains({s.stage, s.guest})) continue;
		guests.contains({s.stage, s.guest ^ CountingTwin}) ? counting++ : unknown++;
	}
	if (counting + unknown != 0) std::printf("  ps not in the list: %zu count mip levels of one that is, %zu others\n", counting, unknown);
	for (const auto& [form, n]: other_forms) std::printf("  %s in the list, but not in form %u: %zu\n", form.first < 6 ? names[form.first] : "?", form.second, n);
	// Pipelines by guest shaders (a record of a list does not know the missing pixel inputs).
	using Pair = std::pair<uint64_t, uint64_t>;
	const auto pair_of = [](const PipelineRecord& p, const std::map<uint64_t, const ShaderRecord*>& shaders) -> Pair {
		const auto v = shaders.find(p.vertex), f = shaders.find(p.fragment);
		return {v != shaders.end() ? v->second->guest : 0, f != shaders.end() ? f->second->guest : 0};
	};
	std::map<Pair, std::vector<const PipelineRecord*>> known;
	for (const auto& p: list.pipelines) known[pair_of(p, list_shader)].push_back(&p);
	size_t                     exact = 0, pairs = 0;
	std::map<std::string, int> differences, kinds; // kinds: why a pipeline is not in the list, one reason each
	const auto kind_of = [](const std::vector<std::string>& diff) {
		const auto any = [&](const char* what) { return std::ranges::any_of(diff, [&](const auto& d) { return d.starts_with(what); }); };
		return any("colors") ? "other colour targets" : any("depth") || any("stencil") ? "other depth or stencil"
		     : any("attribute") || any("buffer") ? "other vertex input" : any("color[") ? "other blending or write mask" : "other state";
	};
	for (const auto& p: live.pipelines) {
		const auto pair = pair_of(p, live_shader);
		const auto it   = known.find(pair);
		if (it == known.end()) {
			const auto v = live_shader.find(p.vertex), f = live_shader.find(p.fragment);
			const bool vs = v != live_shader.end() && guests.contains({v->second->stage, v->second->guest});
			const bool ps = p.fragment == 0 || (f != live_shader.end() && guests.contains({f->second->stage, f->second->guest}));
			kinds[!vs && v != live_shader.end() && v->second->stage == 5 ? "a mesh stage the list has in another form"
			      : !vs ? "a vertex stage the list has in another form" : !ps ? "a pixel stage the list has in another form"
			            : p.fragment == 0 ? "a vertex stage without its pixel stage" : "two stages the list has, not together"]++;
			continue;
		}
		pairs++;
		size_t                   best = SIZE_MAX;
		std::vector<std::string> best_names;
		for (const auto* k: it->second) {
			std::map<std::string, uint32_t> a, b;
			// (A journal from before psm_vbuf's rule has three components of 8 or 16 bits; now it is four.)
			const auto wide = [](const Field& f) {
				const bool three = f.value == 2 || f.value == 5 || f.value == 8 || f.value == 11 || f.value == 14 || f.value == 17 ||
				                   f.value == 20 || f.value == 23 || f.value == 26;
				return f.name.starts_with("attribute[") && f.name.ends_with(".format") && three ? f.value + 1 : f.value;
			};
			for (const auto& f: DescribeState(p.state)) a[f.name] = wide(f);
			for (const auto& f: DescribeState(k->state)) b[f.name] = wide(f);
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
		else kinds[kind_of(best_names)]++;
		for (const auto& n: best_names) differences[n]++;
	}
	std::printf("pipelines: %zu used; shader pair in the list %zu (%.1f %%), exact state too %zu (%.1f %%)\n", live.pipelines.size(), pairs,
	            Percent(pairs, live.pipelines.size()), exact, Percent(exact, live.pipelines.size()));
	for (const auto& [n, c]: kinds) std::printf("  not in the list: %4d %s\n", c, n.c_str());
	std::vector<std::pair<int, std::string>> top;
	for (const auto& [n, c]: differences) top.push_back({c, n});
	std::sort(top.rbegin(), top.rend());
	for (size_t i = 0; i < top.size() && i < 15; i++) std::printf("  differs: %-40s %d\n", top[i].second.c_str(), top[i].first);
	return 0;
}

// A journal's pipelines from the first-th on (what the runs after the first ones built), one line each: whether
// the list has its stages, and the pipeline. (Coverage has the totals.)
static int Newest(const Records& live, size_t first, const Records& list) {
	std::map<uint64_t, const ShaderRecord*> live_shader, list_shader;
	for (const auto& s: live.shaders) live_shader[s.Key()] = &s;
	for (const auto& s: list.shaders) list_shader[s.Key()] = &s;
	std::set<std::pair<uint32_t, uint64_t>>                     guests;
	std::map<std::pair<uint64_t, uint64_t>, std::set<StateWords>> states;
	const auto guest = [](const auto& shaders, uint64_t key) { const auto i = shaders.find(key); return i != shaders.end() ? i->second->guest : 0ull; };
	for (const auto& s: list.shaders) guests.insert({s.stage, s.guest});
	for (const auto& p: list.pipelines) states[{guest(list_shader, p.vertex), guest(list_shader, p.fragment)}].insert(p.state);
	for (size_t i = first; i < live.pipelines.size(); i++) {
		const auto& p = live.pipelines[i];
		const auto  v = live_shader.find(p.vertex), f = live_shader.find(p.fragment);
		const auto  stage = [&](const auto& it) -> std::string {
            if (it == live_shader.end()) return "-";
			const auto& s = *it->second;
			char        text[80];
			std::snprintf(text, sizeof(text), "%016" PRIx64 " %s", s.program,
			              guests.contains({s.stage, s.guest}) ? "in" : s.stage == 2 && guests.contains({s.stage, s.guest ^ CountingTwin}) ? "TWIN" : "OTHER FORM");
			return text;
		};
		const auto vg = guest(live_shader, p.vertex), fg = guest(live_shader, p.fragment);
		const auto has = [&](uint64_t fragment) {
			const auto it = states.find({vg, fragment});
			return it == states.end() ? "no pair" : it->second.contains(p.state) ? "IN" : "other state";
		};
		std::printf("%4zu vs %s | ps %s | pipeline %s, its plain twin's %s\n", i, stage(v).c_str(), stage(f).c_str(), has(fg), has(fg ^ CountingTwin));
	}
	return 0;
}

// A draw is kept in a pass with more targets than it has (psm_pass.h): how many of a session's pipelines
// are one of the list's with more targets, and how many of those targets another of its pipelines has.
static int Passes(const Records& live, const Records& list) {
	using Targets = std::array<uint32_t, 11>;
	const auto targets_of = [](const PipelineKey& k) {
		Targets t {};
		for (size_t i = 0; i < 8; i++) t[i] = k.color_format[i];
		t[8]  = k.depth_format;
		t[9]  = k.stencil_format;
		t[10] = k.samples;
		return t;
	};
	const auto more = [](const Targets& a, const Targets& b) { // b has all of a's, and others
		for (size_t i = 0; i < 10; i++)
			if (a[i] != 0 && a[i] != b[i]) return false;
		return a[10] == b[10] && a != b;
	};
	std::map<uint64_t, uint64_t> guest;
	for (const auto* r: {&live, &list})
		for (const auto& s: r->shaders) guest[s.Key()] = s.guest;
	std::map<Targets, size_t>                                                 sets;
	std::map<std::pair<uint64_t, uint64_t>, std::vector<PipelineKey>>         known;
	for (const auto& p: list.pipelines) {
		PipelineKey k;
		if (!DecodeState(p.state, k)) continue;
		k.fragment_key = p.fragment;
		sets[targets_of(k)]++;
		known[{guest[p.vertex], guest[p.fragment]}].push_back(k);
	}
	size_t added = 0, merged = 0, named = 0, writes = 0;
	std::map<std::pair<Targets, Targets>, size_t> seen;
	for (const auto& [a, n]: sets)
		for (const auto& [b, unused]: sets) added += more(a, b) ? n : 0;
	for (const auto& p: live.pipelines) {
		PipelineKey k;
		const auto  it = known.find({guest[p.vertex], guest[p.fragment]});
		if (it == known.end() || !DecodeState(p.state, k)) continue;
		k.fragment_key   = p.fragment;
		const auto t     = targets_of(k);
		const auto state = EncodeState(k);
		bool       has = false, sub = false, other = false;
		std::set<Targets> from;
		for (const auto& l: it->second) {
			has |= EncodeState(l) == state;
			const auto lt = targets_of(l);
			if (!more(lt, t)) continue;
			auto less = k;
			for (size_t i = 0; i < 8; i++) {
				if (lt[i] != 0) continue;
				other |= less.blend[i].write_mask != 0;
				less.color_format[i] = 0;
				less.blend[i]        = {};
			}
			less.depth_format   = l.depth_format;
			less.stencil_format = l.stencil_format;
			if (EncodeState(less) == EncodeState(l)) {
				sub = true;
				from.insert(lt);
			}
		}
		if (has || !sub) continue;
		merged++;
		named += sets.contains(t) ? 1 : 0;
		writes += other ? 1 : 0;
		for (const auto& f: from) seen[{f, t}]++;
	}
	size_t by_pairs = 0, again = 0;
	for (const auto& [pair, n]: seen) {
		by_pairs += sets[pair.first];
		again += n > 1 ? n : 0;
		const auto text = [](const Targets& t) {
			std::string out;
			for (size_t i = 0; i < 10; i++) out += (i == 0 ? "" : " ") + std::to_string(t[i]);
			return out;
		};
		std::printf("  %3zu pipelines: [%s] in a pass of [%s]; the list has %zu of the first\n", n, text(pair.first).c_str(), text(pair.second).c_str(), sets[pair.first]);
	}
	std::printf("%zu pairs of sets, %zu pipelines in those seen more than once; every pipeline with its set's pairs: %zu more\n", seen.size(), again, by_pairs);
	std::printf("%zu sets of targets in the list; %zu pipelines of the session are one of the list's with more targets (%zu write them), "
	            "%zu of them with a set the list has; every pipeline with every larger set: %zu more than %zu\n",
	            sets.size(), merged, writes, named, added, list.pipelines.size());
	return 0;
}

// What sessions' journals have and a list does not, into the list (psm_cache_list.h AddLearned): pipelines of
// its stages. dir: the list through psm_list_corpus (its records, and what its stages are called in a session).
static int Harvest(const char* out_path, const char* in_path, const std::string& dir, std::span<char*> journals) {
	std::ifstream        in(in_path, std::ios::binary);
	std::vector<uint8_t> bytes {std::istreambuf_iterator<char>(in), {}};
	PipelineList::File   file;
	std::string          error;
	Records              list, learned;
	if (!PipelineList::Decode(bytes, file, &error) || !Load((dir + "/own.psm").c_str(), list)) {
		std::fprintf(stderr, "%s: %s\n", in_path, error.c_str());
		return 1;
	}
	constexpr auto section = static_cast<uint32_t>(PipelineList::SectionId::MetalPipelines);
	for (const auto& [id, raw]: file.others) {
		if (id == section) DecodeRecords(raw, learned);
	}
	const auto before = learned.pipelines.size();
	std::erase_if(file.others, [](const auto& s) { return s.first == section; });
	std::map<uint64_t, uint64_t> name; // a session's name of a guest shader -> the list's
	std::ifstream                index(dir + "/index.tsv");
	for (std::string line; std::getline(index, line);) {
		std::vector<std::string> f;
		for (size_t at = 0, end = 0; end != std::string::npos; at = end + 1) f.push_back(line.substr(at, (end = line.find('\t', at)) - at));
		if (f.size() < 6 || f[4] == "-") continue;
		const auto theirs = std::stoull(f[0], nullptr, 16), mine = std::stoull(f[4], nullptr, 16);
		if (theirs == mine) name[mine] = theirs;
		else name.emplace(mine, theirs);
	}
	// The list's vertex formats: by vertex stage, attribute and what it is with a fourth component.
	const auto wide = [](uint32_t f) { return f >= 2 && f <= 26 && f % 3 == 2 ? f + 1 : f; };
	std::map<std::tuple<uint64_t, size_t, uint32_t>, uint8_t> formats;
	for (const auto& p: list.pipelines) {
		const auto  s = list.shader_index.find(p.vertex);
		PipelineKey key;
		if (s == list.shader_index.end() || !DecodeState(p.state, key)) continue;
		for (size_t i = 0; i < PipelineKey::MaxAttributes; i++) {
			if (const auto f = key.attributes[i].format; f != 0) formats[{list.shaders[s->second].guest, i, wide(f)}] = f;
		}
	}
	const char*                     names[] {"?", "vs", "ps", "?", "cs", "ms"};
	std::map<std::string, size_t>   left;
	size_t                          seen = 0, known = 0, pushes = 0, forms = 0;
	// A stage the list has for draws with other push data (a pixel stage for mesh draws only, say): once more.
	const auto by_push = [&](const ShaderRecord& r) {
		const auto count = file.permutations.size();
		for (size_t i = 0; i < count; i++) {
			const auto& s = file.shaders[file.permutations[i].shader];
			if (s.hash != r.program || s.stage != r.stage) continue;
			for (uint32_t push = 0; push <= 40; push++) {
				if (GuestShader(s.stage, s.hash, s.user_data_count, s.code_size, s.wave_size, s.user_data_base, push, s.static_state,
				                file.permutations[i].specialization) != r.guest) continue;
				auto more             = file.permutations[i];
				more.push_data_cursor = push;
				file.permutations.push_back(std::move(more));
				name[r.guest] = r.guest;
				pushes++;
				return true;
			}
		}
		return false;
	};
	// A pixel stage the list has for other targets only (the session's pipeline is in no list: psm_cache_list.h AddPixelForm).
	const auto by_targets = [&](const ShaderRecord& r) {
		if (r.stage != 2) return false;
		const auto count = static_cast<uint32_t>(file.permutations.size());
		for (uint32_t i = 0; i < count; i++) {
			if (file.permutations[i].shader >= file.shaders.size() || file.shaders[file.permutations[i].shader].hash != r.program) continue;
			if (AddPixelForm(file, i, r.guest) == UINT32_MAX) continue;
			name[r.guest] = r.guest;
			forms++;
			return true;
		}
		return false;
	};
	for (const char* path: journals) {
		Records live;
		if (!Load(path, live)) return 1;
		for (const auto& p: live.pipelines) {
			seen++;
			ShaderRecord stages[2];
			std::string  why;
			for (int i = 0; i < 2; i++) {
				const auto key = i == 0 ? p.vertex : p.fragment;
				if (key == 0) continue;
				const auto s = live.shader_index.find(key);
				if (s == live.shader_index.end()) {
					why = "a stage the journal has not";
					continue;
				}
				stages[i] = live.shaders[s->second];
				// (With the mip statistics: the list has the plain program.)
				uint64_t twin = 0;
				auto     n    = name.find(stages[i].guest);
				if (n == name.end() && by_push(stages[i])) n = name.find(stages[i].guest);
				if (n == name.end() && by_targets(stages[i])) n = name.find(stages[i].guest);
				if (n == name.end() && stages[i].stage == 2) {
					twin  = CountingTwin;
					auto plain = stages[i];
					plain.guest ^= twin;
					n = name.find(plain.guest);
					if (n == name.end() && by_push(plain)) n = name.find(plain.guest);
				}
				if (n == name.end()) {
					char text[64];
					std::snprintf(text, sizeof(text), "%s %016" PRIx64 " in a form the list has not", names[std::min(stages[i].stage, 5u)], stages[i].program);
					why = text;
					continue;
				}
				stages[i].guest   = n->second ^ twin;
				stages[i].missing = 0; // (found out when it is built)
			}
			PipelineKey key;
			if (!DecodeState(p.state, key)) why = "a state that cannot be read";
			key.fragment_key = p.fragment; // (without one nothing is blended)
			for (size_t i = 0; why.empty() && i < PipelineKey::MaxAttributes; i++) {
				// (A journal from before psm_vbuf's rule may have three components where it is four now: as in the
				// list's other pipelines of the same vertex stage.)
				auto& a = key.attributes[i];
				if (const auto f = formats.find({stages[0].guest, i, wide(a.format)}); f != formats.end()) a.format = f->second;
			}
			if (!why.empty()) {
				left[why]++;
				continue;
			}
			PipelineRecord record;
			record.vertex   = stages[0].Key();
			record.fragment = p.fragment != 0 ? stages[1].Key() : 0;
			record.state    = EncodeState(key);
			if (list.pipeline_index.contains(record.Key())) {
				known++;
				continue;
			}
			(void)learned.Add(stages[0]);
			if (p.fragment != 0) (void)learned.Add(stages[1]);
			(void)learned.Add(record);
			if (const auto u = live.usage.find(p.Key()); u != live.usage.end()) {
				auto& levels = learned.usage[record.Key()].levels;
				for (const auto& level: u->second.levels) {
					if (std::ranges::find(levels, level) == levels.end()) levels.push_back(level);
				}
			}
		}
	}
	if (!learned.pipelines.empty()) file.others.emplace_back(section, EncodeRecords(learned));
	const auto    result = PipelineList::Encode(file);
	std::ofstream to(out_path, std::ios::binary | std::ios::trunc);
	to.write(reinterpret_cast<const char*>(result.data()), static_cast<std::streamsize>(result.size()));
	std::printf("%zu pipelines in the journals: %zu the list has, %zu new (%zu learned in all), %zu stages with other push data, %zu pixel stages for "
	            "other targets; %zu bytes -> %zu\n",
	            seen, known, learned.pipelines.size() - before, learned.pipelines.size(), pushes, forms, bytes.size(), result.size());
	for (const auto& [why, n]: left) std::printf("  left: %4zu %s\n", n, why.c_str());
	return to.good() ? 0 : 1;
}

// All that a list is built from (psm_cache_translate.cpp), as records, without the converter: by the list's names
// for its stages (what cache_prepare --list builds), and by a session's (coverage).
static int Expand(const char* list_path, const char* mine_path, const std::string& dir, const char* in_path, CountingStages counting) {
	std::ifstream        in(in_path, std::ios::binary);
	std::vector<uint8_t> bytes {std::istreambuf_iterator<char>(in), {}};
	PipelineList::File   file;
	Records              records;
	if (!PipelineList::Decode(bytes, file) || !Load((dir + "/own.psm").c_str(), records)) return 1;
	const auto own = records.pipelines.size(), stages = records.shaders.size();
	const auto learned = AddLearned(file, records), merged = AddMergedPasses(records, own), counts = AddCounting(records, stages, counting);
	std::printf("%zu of the list, %zu learned, %zu for passes as theirs, %zu that count texture levels: %zu pipelines, %zu shaders\n", own, learned,
	            merged, counts, records.pipelines.size(), records.shaders.size());
	std::map<uint64_t, std::pair<uint64_t, uint32_t>> name; // the list's name of a guest shader -> a session's, and its variant
	std::ifstream                                     index(dir + "/index.tsv");
	for (std::string line; std::getline(index, line);) {
		std::vector<std::string> f;
		for (size_t at = 0, end = 0; end != std::string::npos; at = end + 1) f.push_back(line.substr(at, (end = line.find('\t', at)) - at));
		if (f.size() < 6 || f[4] == "-") continue;
		const auto space = f[4].find(' ');
		name[std::stoull(f[0], nullptr, 16)] = {std::stoull(f[4], nullptr, 16), space != std::string::npos ? static_cast<uint32_t>(std::stoul(f[4].substr(space))) : 0u};
	}
	Records                      mine;
	std::map<uint64_t, uint64_t> renamed; // record keys
	for (const auto& item: records.order) {
		if (!item.pipeline) {
			auto       s      = records.shaders[item.index];
			const auto before = s.Key();
			if (const auto it = name.find(s.guest); it != name.end()) {
				s.guest = it->second.first;
				s.variant |= it->second.second;
			} else if (const auto plain = name.find(s.guest ^ CountingTwin); plain != name.end()) {
				s.guest = plain->second.first ^ CountingTwin;
			}
			renamed[before] = s.Key();
			(void)mine.Add(s);
			continue;
		}
		auto p     = records.pipelines[item.index];
		p.vertex   = renamed[p.vertex];
		p.fragment = p.fragment != 0 ? renamed[p.fragment] : 0;
		(void)mine.Add(p);
	}
	return WriteRecords(list_path, records) && WriteRecords(mine_path, mine) ? 0 : 1;
}

// For each guest shader a session used that the list has in another form: which one of its inputs, set
// to another value, makes the session's key. (Keys are hashes: it is found by trying.)
static int Why(const Records& live, const PipelineList::File& list) {
	std::set<uint64_t> known;
	for (const auto& p: list.permutations) {
		const auto& s = list.shaders[p.shader];
		known.insert(GuestShader(s.stage, s.hash, s.user_data_count, s.code_size, s.wave_size, s.user_data_base, p.push_data_cursor, s.static_state, p.specialization));
	}
	// The values each word of a stage's state takes anywhere in the list, and small ones.
	std::map<std::pair<uint32_t, size_t>, std::set<uint32_t>> values;
	std::set<uint32_t>                                        pushes;
	for (const auto& s: list.shaders)
		for (size_t i = 0; i < s.static_state.size(); i++) values[{s.stage, i}].insert(s.static_state[i]);
	for (uint32_t i = 0; i <= 40; i++) pushes.insert(i);
	for (const auto& p: list.permutations) pushes.insert(p.push_data_cursor);
	std::map<std::string, size_t> found;
	const char*                   names[] {"?", "vs", "ps", "?", "cs", "ms"};
	for (const auto& l: live.shaders) {
		if (known.contains(l.guest)) continue;
		std::string why;
		for (const auto& p: list.permutations) {
			const auto& s = list.shaders[p.shader];
			if (s.hash != l.program || s.stage != l.stage || !why.empty()) continue;
			const auto is = [&](const PipelineList::Shader& x, uint32_t push) {
				return GuestShader(x.stage, x.hash, x.user_data_count, x.code_size, x.wave_size, x.user_data_base, push, x.static_state, p.specialization) == l.guest;
			};
			for (const auto push: pushes) {
				if (is(s, push)) why = "push cursor " + std::to_string(push) + " list " + std::to_string(p.push_data_cursor);
			}
			for (size_t i = 0; i < s.static_state.size() && why.empty(); i++) {
				auto other = s;
				auto tries = values[{s.stage, i}];
				for (uint32_t v = 0; v <= 32; v++) tries.insert(v);
				for (uint32_t b = 0; s.stage == 2 && b < 1024; b++) { // (a colour target's channel order)
					const auto shift = b / 256u * 8u;
					tries.insert((s.static_state[i] & ~(0xffu << shift)) | (b & 0xffu) << shift);
				}
				for (const auto v: tries) {
					other.static_state[i] = v;
					if (!is(other, p.push_data_cursor)) continue;
					char text[96];
					std::snprintf(text, sizeof(text), "state word %zu of %zu: %x list %x", i, s.static_state.size(), v, s.static_state[i]);
					why = text;
					break;
				}
			}
			for (size_t i = 0; i <= s.static_state.size() && why.empty(); i++) { // a word more, a word less
				for (const uint32_t first: {0x48460000u, 0x494e0000u, 0u, 0x0b1d0000u}) {
					for (uint32_t low = 0; low < 256 && why.empty(); low++) {
						auto other = s;
						other.static_state.insert(other.static_state.begin() + static_cast<long>(i), first | low);
						char text[96];
						std::snprintf(text, sizeof(text), "a state word more, at %zu: %x", i, first | low);
						if (is(other, p.push_data_cursor)) why = text;
					}
				}
				if (i < s.static_state.size() && why.empty()) {
					auto other = s;
					other.static_state.erase(other.static_state.begin() + static_cast<long>(i));
					char text[96];
					std::snprintf(text, sizeof(text), "a state word less, at %zu: %x", i, s.static_state[i]);
					if (is(other, p.push_data_cursor)) why = text;
				}
			}
			// Two words at once (a small push cursor may come on top).
			const auto tries_of = [&](size_t i) {
				std::set<uint32_t> tries = values[{s.stage, i}];
				for (uint32_t v = 0; v <= 12; v++) tries.insert(v);
				tries.insert({0x100u, 0x200u, 0xffffffffu});
				if (s.static_state[i] == 0xe4e4e4e4u) {
					for (uint32_t b = 0; b < 256; b++) tries.insert({0xe4e4e400u | b, 0xe4e400e4u | b << 8u, b * 0x01010101u});
				}
				while (tries.size() > 800) tries.erase(std::prev(tries.end()));
				return std::vector<uint32_t>(tries.begin(), tries.end());
			};
			for (size_t i = 0; std::getenv("CACHE_TOOL_PAIRS") != nullptr && s.stage == 2 && i < s.static_state.size() && why.empty(); i++) {
				const auto a = tries_of(i);
				for (size_t k = i + 1; k < s.static_state.size() && why.empty(); k++) {
					const auto b = tries_of(k);
					auto       other = s;
					for (const auto x: a) {
						other.static_state[i] = x;
						for (const auto y: b) {
							other.static_state[k] = y;
							if (!is(other, p.push_data_cursor)) continue;
							char text[120];
							std::snprintf(text, sizeof(text), "state words %zu: %x list %x, %zu: %x list %x", i, x, s.static_state[i], k, y, s.static_state[k]);
							why = text;
						}
					}
				}
			}
			// Another permutation's specialization with this one's state.
			for (const auto& q: list.permutations) {
				if (!why.empty() || list.shaders[q.shader].hash != l.program) continue;
				for (const auto push: pushes) {
					if (GuestShader(s.stage, s.hash, s.user_data_count, s.code_size, s.wave_size, s.user_data_base, push, s.static_state, q.specialization) == l.guest)
						why = "another permutation's specialization";
				}
			}
		}
		if (why.empty() && std::getenv("CACHE_TOOL_SHOW") != nullptr) { // what the list has of it
			std::printf("%s %016" PRIx64 " wanted %016" PRIx64 "\n", l.stage < 6 ? names[l.stage] : "?", l.program, l.guest);
			for (const auto& p: list.permutations) {
				const auto& s = list.shaders[p.shader];
				if (s.hash != l.program) continue;
				std::printf("   ud %u code %u wave %u base %u push %u plain %d spec %zu bytes state", s.user_data_count, s.code_size, s.wave_size,
				            s.user_data_base, p.push_data_cursor, s.plain_mip_stats_variant ? 1 : 0, p.specialization.size());
				for (const auto w: s.static_state) std::printf(" %x", w);
				std::printf("\n");
			}
		}
		found[std::string(l.stage < 6 ? names[l.stage] : "?") + " " + (why.empty() ? "unknown" : why)]++;
	}
	std::vector<std::pair<size_t, std::string>> top;
	for (const auto& [n, c]: found) top.push_back({c, n});
	std::sort(top.rbegin(), top.rend());
	for (const auto& [c, n]: top) std::printf("%5zu %s\n", c, n.c_str());
	return 0;
}

int main(int argc, char** argv) {
	const std::string command = argc > 1 ? argv[1] : "";
	if (command == "why" && argc > 3) {
		Records              live;
		std::ifstream        in(argv[3], std::ios::binary);
		std::vector<uint8_t> bytes {std::istreambuf_iterator<char>(in), {}};
		PipelineList::File   file;
		PipelineList::Resolved none;
		if (!Load(argv[2], live) || !PipelineList::Decode(bytes, file)) {
			return 1;
		}
		MatchDraws(file, none);
		return Why(live, file);
	}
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
			ListStats              stats;
			PipelineList::Resolved none;
			MatchDraws(file, none);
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
	if (command == "newest" && argc > 4) {
		Records live, list;
		if (!Load(argv[2], live) || !Load(argv[4], list)) return 1;
		return Newest(live, std::strtoull(argv[3], nullptr, 10), list);
	}
	if (command == "counting" && argc > 3) { // <journal> <mine.psm>: what sets of targets pixel stages with mip statistics were drawn to
		Records live, list;
		if (!Load(argv[2], live) || !Load(argv[3], list)) return 1;
		std::set<uint64_t> plain, twins;
		for (const auto& s: list.shaders) if (s.stage == 2) plain.insert(s.guest);
		std::map<std::vector<uint32_t>, std::array<std::set<uint64_t>, 4>> sets; // pipelines / pixel stages of the session that count, of it that do not, of the list
		const auto add = [&](const Records& r, bool session) {
			for (const auto& p: r.pipelines) {
				PipelineKey k;
				const auto  it = r.shader_index.find(p.fragment);
				if (it == r.shader_index.end() || !DecodeState(p.state, k)) continue;
				std::vector<uint32_t> t(std::begin(k.color_format), std::end(k.color_format));
				t.push_back(k.depth_format);
				const auto guest = r.shaders[it->second].guest;
				const bool twin  = session && !plain.contains(guest) && plain.contains(guest ^ CountingTwin);
				auto&      n     = sets[t];
				n[!session ? 2 : twin ? 0 : 1].insert(p.Key());
				if (!session) n[3].insert(guest);
			}
		};
		add(live, true);
		add(list, false);
		for (const auto& [t, n]: sets) {
			if (n[0].empty() && n[1].empty()) continue;
			for (const auto f: t) std::printf("%u ", f);
			std::printf(": session counting %zu, not %zu; list %zu pipelines, %zu pixel stages\n", n[0].size(), n[1].size(), n[2].size(), n[3].size());
		}
		return 0;
	}
	if (command == "passes" && argc > 3) {
		Records live, list;
		if (!Load(argv[2], live) || !Load(argv[3], list)) return 1;
		return Passes(live, list);
	}
	if (command == "expand" && argc > 6) {
		return Expand(argv[2], argv[3], argv[4], argv[5], static_cast<CountingStages>(std::atoi(argv[6])));
	}
	if (command == "harvest" && argc > 5) {
		return Harvest(argv[2], argv[3], argv[4], {argv + 5, static_cast<size_t>(argc - 5)});
	}
	std::fprintf(stderr, "cache_tool convert <out> <kyplst>... | merge <out> <in>... | show <in> [all] | coverage <live> <list> | "
	                     "harvest <out.kyplst> <in.kyplst> <psm_list_corpus dir> <journal>...\n");
	return 2;
}
