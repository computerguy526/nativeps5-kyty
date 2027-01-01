// psmetal: the shaders of a KYPLST1 pipeline list, translated from the game's own files before a
// draw asks for them (psm_cache_prepare.h). NPS5_PSM_LIST=<list>|1 (psm_settings.h ListPath): off without it.

#include "graphics/host_gpu/renderer/pipeline/pipelineCodeStore.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineList.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineListGameFile.h"
#include "graphics/psm/psm_cache_code.h"
#include "graphics/psm/psm_cache_list.h"
#include "graphics/psm/psm_cache_prepare.h"
#include "graphics/psm/psm_cache_run.h"
#include "graphics/psm/psm_foliage.h"
#include "graphics/psm/psm_lodstats.h"
#include "graphics/psm/psm_program.h"
#include "graphics/psm/psm_settings.h"
#include "graphics/psm/psm_spirv.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <string_view>
#include <unistd.h>
#include <unordered_map>

namespace Libs::Graphics::Psm::Cache {

namespace {

// The game's files a list reads code from (the executable, and data files next to it), open once.
class GameFiles {
public:
	GameFiles(const PipelineList::File& list, std::filesystem::path executable)
	    : m_list(list), m_executable(std::move(executable)) {}

	bool Read(PipelineList::CodeFile which, uint64_t offset, std::span<uint8_t> out) {
		const auto index = static_cast<uint32_t>(which);
		auto&      file  = m_files[index];
		if (file == nullptr && index <= m_list.files.size()) {
			const auto path = index == 0 ? m_executable : m_executable.parent_path() / m_list.files[index - 1];
			file            = std::make_unique<PipelineListGameFile>(path);
			// (a data file of a package-form or segmented dump has no host file: the runtime reads it, as the guest's)
			if (file->ThroughHost() || !file->Ok()) {
				std::fprintf(stderr, "[psm] cache: list file %s: %s\n", path.c_str(),
				             file->ThroughHost() ? "read through the runtime (package or segmented file)" : "not found");
			}
		}
		return file != nullptr && file->Ok() && file->Read(offset, out);
	}

private:
	const PipelineList::File&                                 m_list;
	std::filesystem::path                                     m_executable;
	std::map<uint32_t, std::unique_ptr<PipelineListGameFile>> m_files;
};

struct Listed {
	PipelineList::Resolved                             resolved;
	std::unordered_map<uint64_t, uint32_t>             entries; // guest shader -> index into resolved.entries
	std::mutex                                         mutex;
	std::unordered_map<uint64_t, std::string>          refused; // guest shader -> why
};

ListInput Load(const std::string& path) {
	struct Decided {
		~Decided() { ListCodeDecided(); }
	} decided; // (whatever happens here: the game's start waits for it)
	ListInput            out;
	std::ifstream        in(path, std::ios::binary);
	std::vector<uint8_t> bytes {std::istreambuf_iterator<char>(in), {}};
	PipelineList::File   list;
	std::string          error;
	if (!in || !PipelineList::Decode(bytes, list, &error)) {
		std::fprintf(stderr, "[psm] cache: list %s cannot be read: %s\n", path.c_str(), error.c_str());
		return out;
	}
	if (!PipelineList::StateFormatReplayable(list.info.state_format)) {
		list.pipelines.clear(); // another renderer's state
	}
	const char*                 hosted = std::getenv("KYTY_PIPELINE_LIST_EXE"); // (the host process has the loader)
	GameFiles                   files(list, hosted != nullptr && *hosted != 0 ? std::filesystem::path(hosted) : PipelineListExecutable());
	PipelineList::ResolveStats  resolve;
	auto                        listed = std::make_shared<Listed>();
	const std::array<uint32_t, 3> sizes {static_cast<uint32_t>(ShaderStoredInputInfoSize<ShaderVertexInputInfo>()),
	                                     static_cast<uint32_t>(ShaderStoredInputInfoSize<ShaderPixelInputInfo>()),
	                                     static_cast<uint32_t>(ShaderStoredInputInfoSize<ShaderComputeInputInfo>())};
	// The code of shaders that are in none of the game's files as such (packed libraries): what was taken out of
	// them into this player's store, the first time now (before the game starts).
	(void)FetchListCode(
	    list, sizes, [&](PipelineList::CodeFile which, uint64_t offset, std::span<uint8_t> code) { return files.Read(which, offset, code); },
	    PrepareStopped);
	PipelineCodeStore        store;
	PipelineList::ReadHashFn stored;
	if (const char* at = std::getenv("KYTY_PIPELINE_LIST_CODE_STORE"); at != nullptr && *at != 0 && store.OpenReadOnly(at)) {
		stored = store.ReadFn();
		std::fprintf(stderr, "[psm] cache: code store %s: %zu codes\n", at, store.Count());
	}
	listed->resolved = PipelineList::Resolve(
	    list, sizes, [&](PipelineList::CodeFile which, uint64_t offset, std::span<uint8_t> code) { return files.Read(which, offset, code); },
	    [](PipelineList::CodeFile) { return std::vector<uint8_t> {}; }, resolve, stored);
	const auto foliage = ExpandFoliageList<ShaderJournal::Source>(
	    list, listed->resolved, [](const ShaderJournal::Source& s) { return s.kind == ShaderJournal::Kind::Vertex; },
	    [](const ShaderJournal::Source& s) { return s.kind == ShaderJournal::Kind::Pixel; });
	if (foliage.pipelines_seen != 0) {
		std::fprintf(stderr, "[psm] cache: foliage: %u wind pipelines -> %u more (%u programs)\n", foliage.pipelines_seen,
		             foliage.pipelines_added, foliage.sources_added);
	}
	const auto matched = MatchDraws(list, listed->resolved);
	ListStats  stats;
	if (PipelineList::MostlyMatches(resolve)) {
		FromPipelineList(list, out.records, stats);
		out.own             = out.records.pipelines.size();
		const auto stages   = out.records.shaders.size();
		const auto learned  = AddLearned(list, out.records);
		const auto merged   = AddMergedPasses(out.records, out.own);
		// (NPS5_PSM_LIST_COUNTING=all: also those that no session had. Draws do without them until they are built.)
		const char* word    = std::getenv("NPS5_PSM_LIST_COUNTING");
		const bool  all     = word != nullptr ? std::string_view(word) == "all" : LodStats::Waits();
		const auto counting = AddCounting(out.records, stages,
		                                  !LodStats::Enabled() ? CountingStages::None : all ? CountingStages::All : CountingStages::Seen);
		if (learned != 0) {
			std::fprintf(stderr, "[psm] cache: list: %zu pipelines this renderer's sessions had more, %zu for passes as theirs, %zu that count texture levels\n",
			             learned, merged, counting);
		}
	}
	const auto& entries = listed->resolved.entries;
	for (uint32_t i = 0; i < entries.size(); i++) {
		const auto& s = listed->resolved.sources[entries[i].source];
		listed->entries.emplace(GuestShader(s.stage, s.hash, s.user_data_count, s.code_size, s.wave_size, s.user_data_base,
		                                    entries[i].push_data_cursor, s.static_state, entries[i].specialization),
		                        i);
	}
	for (const auto& s: out.records.shaders) {
		if (!LodStats::Waits() && s.stage == static_cast<uint32_t>(ShaderType::Pixel) && !listed->entries.contains(s.guest) && listed->entries.contains(s.guest ^ CountingTwin)) {
			out.spare.insert(s.Key());
		}
	}
	// Those whose code was not found.
	for (uint32_t i = 0; i < list.permutations.size() && i < listed->resolved.permutation_entry.size(); i++) {
		const auto& p = list.permutations[i];
		if (p.shader >= list.shaders.size() || listed->resolved.permutation_entry[i] != UINT32_MAX) {
			continue;
		}
		const auto& s     = list.shaders[p.shader];
		const auto  wanted = sizes[std::min<size_t>(static_cast<size_t>(s.kind), sizes.size() - 1)];
		listed->refused.emplace(GuestShader(s.stage, s.hash, s.user_data_count, s.code_size, s.wave_size, s.user_data_base,
		                                    p.push_data_cursor, s.static_state, p.specialization),
		                        s.input_info.size() != wanted ? "stage inputs of another build"
		                        : listed->resolved.pending[p.shader]
		                            ? "its code is in a packed library, and not in the code store"
		                            : "its code is not in the game's files");
	}
	out.left_out = stats.left_out;
	out.pending  = resolve.runtime_pending;
	std::fprintf(stderr,
	             "[psm] cache: list %s %s: %llu of %llu shaders are there (%llu from the code store, %llu wait for it), %llu pipelines of %llu (%llu of "
	             "them equal here; %u with %u stages in another form here)\n",
	             list.info.title_id.c_str(), list.info.app_version.c_str(), static_cast<unsigned long long>(resolve.resolved),
	             static_cast<unsigned long long>(resolve.shaders), static_cast<unsigned long long>(resolve.runtime_resolved),
	             static_cast<unsigned long long>(resolve.runtime_pending), static_cast<unsigned long long>(stats.converted),
	             static_cast<unsigned long long>(stats.pipelines), static_cast<unsigned long long>(stats.merged), matched.pipelines,
	             matched.permutations);
	out.program = [listed](const ShaderRecord& record) -> std::optional<ListedProgram> {
		auto       found    = listed->entries.find(record.guest);
		const bool counting = found == listed->entries.end() && record.stage == static_cast<uint32_t>(ShaderType::Pixel);
		if (counting) {
			found = listed->entries.find(record.guest ^ CountingTwin);
		}
		if (found == listed->entries.end()) {
			return std::nullopt;
		}
		{
			std::scoped_lock lock(listed->mutex);
			if (listed->refused.contains(record.guest)) {
				return std::nullopt;
			}
		}
		const auto& entry = listed->resolved.entries[found->second];
		std::string why;
		auto        program = PrepareProgram(listed->resolved.sources[entry.source], entry, why, counting);
		if (program == nullptr) {
			std::scoped_lock lock(listed->mutex);
			listed->refused.emplace(record.guest, std::move(why));
			return std::nullopt;
		}
		if (counting && program->info.bindings.mip_stats_count == 0) { // nothing to count: the plain program is drawn with
			std::scoped_lock lock(listed->mutex);
			listed->refused.emplace(record.guest, NotNeeded);
			return std::nullopt;
		}
		// (As psm_compute asks for a kernel with ray queries.)
		const uint32_t variant = program->info.info.uses_bvh && program->stage == ShaderType::Compute && RayNodeLimit() != 0
		                             ? static_cast<uint32_t>(VariantRayLimit)
		                             : 0u;
		return ListedProgram {program->spirv, program->id, program->guest_key, program, variant};
	};
	out.why = [listed](const ShaderRecord& record) -> std::string {
		std::scoped_lock lock(listed->mutex);
		const auto       it = listed->refused.find(record.guest);
		return it != listed->refused.end() ? it->second : "not in the list";
	};
	return out;
}

} // namespace

ListLoader PipelineListLoader() {
	const auto text = [](const char* name) {
		const char* v = std::getenv(name);
		return std::string(v != nullptr ? v : "");
	};
	std::string library; // the folder this library is in
	if (Dl_info info {}; ::dladdr(reinterpret_cast<const void*>(&Load), &info) != 0 && info.dli_fname != nullptr) {
		library = std::filesystem::path(info.dli_fname).parent_path().string();
	}
	std::string why;
	const auto  path = Settings::ListPath([](const char* name) { return std::getenv(name); },
	                                      [](const std::string& file) { return ::access(file.c_str(), R_OK) == 0; }, library, why);
	if (path.empty()) {
		if (!why.empty()) {
			std::fprintf(stderr, "[psm] cache: NO SHADER LIST, so shaders are built while the game runs: %s\n", why.c_str());
		}
		return {};
	}
	if (IsOpen() && text("NPS5_PSM_PREPARE") != "0") { // (StartPrepare will load it)
		ExpectListCode();
	}
	return [file = std::move(path)] { return Load(file); };
}

} // namespace Libs::Graphics::Psm::Cache
