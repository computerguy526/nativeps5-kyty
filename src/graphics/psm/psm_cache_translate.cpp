// psmetal: the shaders of a KYPLST1 pipeline list, translated from the game's own files before a
// draw asks for them (psm_cache_prepare.h). NPS5_PSM_LIST=<list>: off without it.

#include "graphics/host_gpu/renderer/pipeline/pipelineList.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineListGameFile.h"
#include "graphics/psm/psm_cache_list.h"
#include "graphics/psm/psm_cache_prepare.h"
#include "graphics/psm/psm_foliage.h"
#include "graphics/psm/psm_program.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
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
			file = std::make_unique<PipelineListGameFile>(
			    index == 0 ? m_executable : m_executable.parent_path() / m_list.files[index - 1]);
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
	std::unordered_map<uint64_t, const Psm::Program*>  programs;
};

ListInput Load(const std::string& path) {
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
	listed->resolved = PipelineList::Resolve(
	    list, sizes, [&](PipelineList::CodeFile which, uint64_t offset, std::span<uint8_t> code) { return files.Read(which, offset, code); },
	    [](PipelineList::CodeFile) { return std::vector<uint8_t> {}; }, resolve);
	const auto foliage = ExpandFoliageList<ShaderJournal::Source>(
	    list, listed->resolved, [](const ShaderJournal::Source& s) { return s.kind == ShaderJournal::Kind::Vertex; },
	    [](const ShaderJournal::Source& s) { return s.kind == ShaderJournal::Kind::Pixel; });
	if (foliage.pipelines_seen != 0) {
		std::fprintf(stderr, "[psm] cache: foliage: %u wind pipelines -> %u more (%u programs)\n", foliage.pipelines_seen,
		             foliage.pipelines_added, foliage.sources_added);
	}
	ListStats stats;
	if (PipelineList::MostlyMatches(resolve)) {
		FromPipelineList(list, out.records, stats);
	}
	const auto& entries = listed->resolved.entries;
	for (uint32_t i = 0; i < entries.size(); i++) {
		const auto& s = listed->resolved.sources[entries[i].source];
		listed->entries.emplace(GuestShader(s.stage, s.hash, s.user_data_count, s.code_size, s.wave_size, s.user_data_base,
		                                    entries[i].push_data_cursor, s.static_state, entries[i].specialization),
		                        i);
	}
	std::fprintf(stderr,
	             "[psm] cache: list %s %s: %llu of %llu shaders are in the game's files, %llu pipelines of %llu (%llu of them equal here)\n",
	             list.info.title_id.c_str(), list.info.app_version.c_str(), static_cast<unsigned long long>(resolve.resolved),
	             static_cast<unsigned long long>(resolve.shaders), static_cast<unsigned long long>(stats.converted),
	             static_cast<unsigned long long>(stats.pipelines), static_cast<unsigned long long>(stats.merged));
	out.program = [listed](const ShaderRecord& record) -> std::optional<ListedProgram> {
		const auto found = listed->entries.find(record.guest);
		if (found == listed->entries.end()) {
			return std::nullopt;
		}
		const Psm::Program* program = nullptr;
		{
			std::scoped_lock lock(listed->mutex);
			if (const auto it = listed->programs.find(record.guest); it != listed->programs.end()) {
				program = it->second;
				if (program == nullptr) {
					return std::nullopt;
				}
			}
		}
		if (program == nullptr) {
			const auto& entry = listed->resolved.entries[found->second];
			program           = PrepareProgram(listed->resolved.sources[entry.source], entry);
			std::scoped_lock lock(listed->mutex);
			listed->programs[record.guest] = program;
			if (program == nullptr) {
				return std::nullopt;
			}
		}
		return ListedProgram {program->spirv, program->id, program->guest_key};
	};
	return out;
}

} // namespace

ListLoader PipelineListLoader() {
	const char* path = std::getenv("NPS5_PSM_LIST");
	if (path == nullptr || *path == 0) {
		return {};
	}
	return [file = std::string(path)] { return Load(file); };
}

} // namespace Libs::Graphics::Psm::Cache
