// psm_guest_tool: the guest-code journal (psm_guest_code.h) on real data, headless, without a GPU.
//   psm_guest_tool import --programs F.programs.bin --out FILE.guest
//       a Kyty program cache's compute programs and permutations as a guest-code journal (graphics programs need their stage inputs,
//       which a program cache does not hold: they are counted and left out; a session with KYTY_JOURNAL_GUEST_CODE=1 records them)
//   psm_guest_tool translate FILE.guest [--jobs N] [--stage N]
//       every permutation of it translated again (guest code -> SPIR-V) with this process's KYTY_* codegen words, as a prepare run does
//       before MSL and Metal: modules built / refused, time, SPIR-V size
//   psm_guest_tool translate FILE.guest --hash H[,H...] [--dump DIR]
//       only the permutations whose shader hash (CompiledShaderInfo::shader_hash, an expansion's too) is one of H: the F64
//       census of each (spirv_f64.h: Metal has no double) and, with --dump, DIR/<hash>_<n>.spv and .metal (SPIRV-Cross text)
//   psm_guest_tool disasm FILE.guest --hash H[,H...]
//       the guest (GCN) text of those programs through the recompiler's decoder (ProgramToString): one block per distinct code
// Game-derived: local only. Links the direct-Metal library's objects (corpus.sh guest).
#include "common/emulatorConfig.h"
#include "graphics/psm/psm_guest_code.h"
#include "graphics/psm/psm_program.h"
#include "graphics/psm/psm_spirv.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderDecoder.h"
#include "spirv_f64.h"
#include "programsSource.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <map>
#include <mutex>
#include <set>
#include <thread>

namespace Libs::Graphics::Psm {
void SetupCodegen();
}
using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;

int main(int argc, char** argv) {
	if (argc < 3) {
		std::fprintf(stderr, "import --programs F --out FILE | translate FILE [--jobs N] [--stage N] [--hash H,..] [--only-hash 1] [--dump DIR]\n");
		return 2;
	}
	const std::string mode = argv[1];
	if (mode == "import") {
		std::string programs, out;
		for (int i = 2; i + 1 < argc; i += 2) {
			if (!std::strcmp(argv[i], "--programs")) programs = argv[i + 1];
			if (!std::strcmp(argv[i], "--out")) out = argv[i + 1];
		}
		std::ifstream        in(programs, std::ios::binary);
		std::vector<uint8_t> image {std::istreambuf_iterator<char>(in), {}};
		std::vector<ShaderJournal::Source> sources;
		std::vector<ShaderJournal::Entry>  entries;
		std::string                        error;
		const auto stats = PipelineListTool::LoadPrograms(image, {}, sources, entries, &error);
		std::filesystem::remove(out);
		ShaderJournal::Settings settings;
		settings.path              = out;
		settings.identity          = GuestCode::Identity();
		settings.compress          = true;
		settings.background_writer = false;
		settings.max_file_bytes    = 4ull << 30u;
		{
			ShaderJournal journal(settings);
			for (const auto& e: entries) journal.Record(sources[e.source], e.push_data_cursor, e.specialization);
			(void)journal.Flush();
		}
		GuestCode::Programs back(out);
		std::printf("programs.bin %.1f MB: %llu programs, %llu permutations; left out: %llu without stage inputs (graphics), %llu variant, %llu unreadable\n",
		            static_cast<double>(image.size()) / 1048576.0, static_cast<unsigned long long>(stats.sources),
		            static_cast<unsigned long long>(stats.permutations), static_cast<unsigned long long>(stats.sources_no_info),
		            static_cast<unsigned long long>(stats.sources_with_variant), static_cast<unsigned long long>(stats.permutations_unreadable));
		std::printf("%s\n", back.Describe(out).c_str());
		return 0;
	}
	if (mode == "translate") {
		unsigned jobs = 4;
		long     stage = -1;
		std::set<uint64_t> hashes;
		std::string        dump;
		bool               only = false;
		size_t             top  = 0; // --top N: only the N programs (of --stage) with the most guest code, all dumped
		for (int i = 3; i + 1 < argc; i += 2) {
			if (!std::strcmp(argv[i], "--jobs")) jobs = static_cast<unsigned>(std::max(1, std::atoi(argv[i + 1])));
			if (!std::strcmp(argv[i], "--stage")) stage = std::atol(argv[i + 1]);
			if (!std::strcmp(argv[i], "--dump")) dump = argv[i + 1];
			if (!std::strcmp(argv[i], "--only-hash")) only = std::atoi(argv[i + 1]) != 0;
			if (!std::strcmp(argv[i], "--top")) top = static_cast<size_t>(std::max(0, std::atoi(argv[i + 1])));
			if (!std::strcmp(argv[i], "--hash")) {
				for (const char* p = argv[i + 1]; *p != 0;) {
					char* end = nullptr;
					hashes.insert(std::strtoull(p, &end, 16));
					p = *end == ',' ? end + 1 : end;
					if (end == p && *p != 0) break;
				}
			}
		}
		if (!dump.empty()) std::filesystem::create_directories(dump);
		std::atomic<uint32_t> dumped {0};
		Config::Initialize();
		SetupCodegen();
		GuestCode::Programs programs(argv[2]);
		std::printf("%s\n", programs.Describe(argv[2]).c_str());
		const auto sizes = programs.GetSizes();
		std::set<const void*> biggest;
		if (top != 0) {
			std::vector<std::pair<size_t, const void*>> by_size;
			std::set<const void*>                       seen;
			for (size_t i = 0; i < sizes.permutations; i++) {
				const auto f = programs.At(i);
				if (f.source == nullptr || (stage >= 0 && f.source->stage != static_cast<uint32_t>(stage)) || !seen.insert(f.source).second) continue;
				by_size.emplace_back(f.source->code.size(), f.source);
			}
			std::sort(by_size.begin(), by_size.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
			for (size_t k = 0; k < std::min(top, by_size.size()); k++) {
				biggest.insert(by_size[k].second);
				std::printf("top %zu: %zu code words\n", k, by_size[k].first);
			}
		}
		// (the journal's entries are reached by record: one record per entry, as a prepare run asks)
		std::atomic<size_t>   next {0}, ok {0}, bad {0}, counting {0};
		std::atomic<uint64_t> words {0}, ns {0};
		std::map<std::string, size_t> why;
		std::mutex                    why_mutex;
		const auto begin = std::chrono::steady_clock::now();
		std::vector<std::thread> pool;
		for (unsigned t = 0; t < jobs; t++) {
			pool.emplace_back([&] {
				for (size_t i; (i = next.fetch_add(1)) < sizes.permutations;) {
					const auto found = programs.At(i);
					if (stage >= 0 && found.source->stage != static_cast<uint32_t>(stage)) continue;
					// --only-hash: the listed guest programs alone are translated (the rest are not even tried: one that the
					// recompiler refuses with a fatal error cannot end the run)
					if (only && !hashes.contains(found.source->hash)) continue;
					if (top != 0 && !biggest.contains(found.source)) continue;
					const auto t0 = std::chrono::steady_clock::now();
					std::string reason;
					auto        program = PrepareProgram(*found.source, *found.entry, reason, false);
					ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
					if (program != nullptr && (!hashes.empty() || top != 0)) {
						if (top == 0 && !hashes.contains(program->info.shader_hash)) continue;
						const auto c = SpirvF64::Count(program->spirv);
						std::string line;
						for (const auto& [what, map]: {std::pair {"makes", &c.results}, std::pair {"reads", &c.operands}}) {
							for (const auto& [op, n]: *map) {
								char one[64];
								const char* name = SpirvF64::Name(op);
								std::snprintf(one, sizeof(one), " %s:%s%s=%u", what, name != nullptr ? name : "op", name != nullptr ? "" : std::to_string(op).c_str(), n);
								line += one;
							}
						}
						const uint32_t n = dumped++;
						std::string    msl_note;
						if (!dump.empty()) {
							char base[64];
							std::snprintf(base, sizeof(base), "/%016llx_%u", static_cast<unsigned long long>(program->info.shader_hash), n);
							std::ofstream(dump + base + ".spv", std::ios::binary).write(reinterpret_cast<const char*>(program->spirv.data()), static_cast<std::streamsize>(program->spirv.size() * 4));
							const auto r = SpirvToMsl(program->spirv, program->stage, 0);
							if (r.ok) std::ofstream(dump + base + ".metal") << r.msl;
							msl_note = r.ok ? " msl written" : " msl: " + r.error;
						}
						std::printf("permutation %zu hash %016llx: SPIR-V %zu words, f64 type %s, %u f64 instructions:%s%s\n", i,
						            static_cast<unsigned long long>(program->info.shader_hash), program->spirv.size(), c.has_type ? "yes" : "no",
						            c.Total(), line.c_str(), msl_note.c_str());
					}
					if (program != nullptr) {
						ok++;
						words += program->spirv.size();
					} else {
						bad++;
						std::scoped_lock lock(why_mutex);
						why[reason]++;
					}
				}
			});
		}
		for (auto& t: pool) t.join();
		const auto wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
		std::printf("translated again: %zu modules built, %zu refused, %.1f s wall (%.1f s added up, %u jobs), SPIR-V %.1f MB\n", ok.load(), bad.load(), wall,
		            static_cast<double>(ns.load()) / 1e9, jobs, static_cast<double>(words.load()) * 4.0 / 1048576.0);
		for (const auto& [k, n]: why) std::printf("  %5zu  %s\n", n, k.c_str());
		return 0;
	}
	if (mode == "disasm") {
		std::set<uint64_t> hashes;
		for (int i = 3; i + 1 < argc; i += 2) {
			if (std::strcmp(argv[i], "--hash") != 0) continue;
			for (const char* p = argv[i + 1]; *p != 0;) {
				char* end = nullptr;
				hashes.insert(std::strtoull(p, &end, 16));
				if (end == p) break;
				p = *end == ',' ? end + 1 : end;
			}
		}
		if (hashes.empty()) {
			std::fprintf(stderr, "disasm FILE.guest --hash H[,H...]\n");
			return 2;
		}
		GuestCode::Programs programs(argv[2]);
		const auto          sizes = programs.GetSizes();
		std::set<const void*> done;
		size_t                shown = 0;
		for (size_t i = 0; i < sizes.permutations; i++) {
			const auto f = programs.At(i);
			if (f.source == nullptr || !hashes.contains(f.source->hash) || !done.insert(f.source).second) continue;
			ShaderRecompiler::Decoder::Program program;
			ShaderRecompiler::Decoder::DecodeProgram(f.source->code, program, true);
			std::printf("; shader %016llx stage %u, %zu code words, %zu instructions (permutation %zu)\n", static_cast<unsigned long long>(f.source->hash),
			            f.source->stage, f.source->code.size(), program.instructions.size(), i);
			std::printf("%s\n", ShaderRecompiler::Decoder::ProgramToString(program).c_str());
			shown++;
		}
		std::printf("; %zu programs shown\n", shown);
		return shown != 0 ? 0 : 1;
	}
	if (mode == "specs" && argc >= 3) {
		// How alike the recorded permutations' inputs are, per stage: distinct specializations, input infos and static states,
		// and the share of permutations the 5 commonest specializations cover (can unseen programs be keyed offline?).
		GuestCode::Programs programs(argv[2]);
		const auto          sizes = programs.GetSizes();
		struct Count {
			std::map<std::string, size_t> spec, info, state;
			size_t                        perms = 0, empty = 0;
		};
		std::map<uint32_t, Count> by_stage;
		for (size_t i = 0; i < sizes.permutations; i++) {
			const auto f = programs.At(i);
			auto&      c = by_stage[f.source->stage];
			c.perms++;
			c.empty += f.entry->specialization.empty() ? 1 : 0;
			c.spec[std::string(f.entry->specialization.begin(), f.entry->specialization.end())]++;
			c.info[std::string(f.source->input_info.begin(), f.source->input_info.end())]++;
			c.state[std::string(reinterpret_cast<const char*>(f.source->static_state.data()), f.source->static_state.size() * 4)]++;
		}
		for (const auto& [stage, c]: by_stage) {
			std::vector<size_t> top;
			for (const auto& [k, n]: c.spec) top.push_back(n);
			std::sort(top.rbegin(), top.rend());
			size_t top5 = 0;
			for (size_t i = 0; i < top.size() && i < 5; i++) top5 += top[i];
			std::printf("stage %u: %zu permutations, %zu empty spec, %zu distinct specs (top5 cover %zu = %.0f %%), %zu distinct input infos, %zu distinct static states\n",
			            stage, c.perms, c.empty, c.spec.size(), top5, c.perms ? 100.0 * static_cast<double>(top5) / static_cast<double>(c.perms) : 0.0,
			            c.info.size(), c.state.size());
		}
		return 0;
	}
	return 2;
}
