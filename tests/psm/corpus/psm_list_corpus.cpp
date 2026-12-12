// psm_list_corpus: a pipeline list (KYPLST1) through the direct-Metal library's own loader and
// recompiler, headless and without a GPU: every entry becomes SPIR-V, or a line that says why not.
//   psm_list_corpus --out DIR [--jobs N] [--timeout SEC]
// NPS5_PSM_LIST=<list>, KYTY_PIPELINE_LIST_EXE=<the game's executable>, KYTY_PIPELINE_LIST_CODE_STORE
// and the title's KYTY_* words come from the environment, as in the game.
//   DIR/<guest key>.spv   a shader permutation's SPIR-V
//   DIR/index.tsv         guest key, program, stage, exit code, guest key of the result and its variant, why not
//   DIR/left_out.tsv      entries of the list that make no record
//   DIR/times.tsv         guest key, stage, SPIR-V words, wall ms and CPU ms of its translation (child process)
//   DIR/list.psm          the records (psm_cache.h), what `cache_prepare --list DIR` builds
//   DIR/own.psm           those of the list alone, without what sessions learned (cache_tool harvest)
//   DIR/mine.psm         the same by the names this renderer has for them (cache_tool coverage)
// Each permutation runs in its own child (the recompiler ends the process on an encoding it refuses).
// Game-derived output: local only. Links the direct-Metal library's objects (lists.sh build).
#include "common/emulatorConfig.h"
#include "graphics/psm/psm_cache.h"
#include "graphics/psm/psm_cache_prepare.h"
#include "graphics/psm/psm_settings.h"
#include "graphics/psm/psm_spirv.h"
#include "graphics/shader/recompiler/CodegenOptions.h"

#include <chrono>
#include <cinttypes>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <poll.h>
#include <set>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;

namespace Libs::Graphics::Psm {
void SetupCodegen();
}

namespace {

struct Job {
	size_t                                record = 0;
	pid_t                                 pid    = 0;
	int                                   fd     = -1;
	std::string                           said;
	std::chrono::steady_clock::time_point started;
};

// The line of a child's output that says why it stopped.
std::string Reason(const std::string& text) {
	std::string best;
	for (size_t at = 0; at < text.size();) {
		auto end = text.find('\n', at);
		if (end == std::string::npos) end = text.size();
		auto line = text.substr(at, end - at);
		at        = end + 1;
		if (line.starts_with("WHY ")) return line.substr(4);
		const bool strong = line.find("rror") != std::string::npos || line.find("upport") != std::string::npos || line.find("annot") != std::string::npos;
		if (!line.empty() && (strong || best.empty())) best = line;
	}
	for (auto& c: best) {
		if (c == '\t') c = ' ';
	}
	return best.substr(0, 240);
}

// In the child: 0 and the files, or a line "WHY ...".
int Translate(const Cache::ListInput& list, const Cache::ShaderRecord& record, const std::string& out) {
	const auto program = list.program(record);
	if (!program.has_value()) {
		std::printf("WHY %s\n", list.why(record).c_str());
		return 3;
	}
	const auto save = [&](const Cache::ListedProgram& result) {
		char name[32];
		std::snprintf(name, sizeof(name), "/%016" PRIx64, record.guest);
		std::FILE* file = std::fopen((out + name + ".spv").c_str(), "wb");
		const bool ok   = file != nullptr && std::fwrite(result.spirv.data(), 4, result.spirv.size(), file) == result.spirv.size();
		if (file != nullptr) std::fclose(file);
		return ok;
	};
	if (!save(*program)) return 4;
	std::printf("KEY %016" PRIx64 " %u\n", program->guest_key, program->variant);
	return 0;
}

} // namespace

int main(int argc, char** argv) {
	std::string out;
	unsigned    jobs = 4, timeout = 120;
	for (int i = 1; i < argc; i++) {
		const std::string_view a    = argv[i];
		const auto             next = [&] { return i + 1 < argc ? argv[++i] : ""; };
		if (a == "--out") out = next();
		else if (a == "--jobs") jobs = static_cast<unsigned>(std::max(1, std::atoi(next())));
		else if (a == "--timeout") timeout = static_cast<unsigned>(std::max(1, std::atoi(next())));
		else out.clear();
	}
	if (out.empty()) {
		std::fprintf(stderr, "psm_list_corpus --out DIR [--jobs N] [--timeout SEC], NPS5_PSM_LIST=<list>\n");
		return 2;
	}
	std::filesystem::create_directories(out);
	Config::Initialize();
	setenv("NPS5_PSM_ATOMIC64", "0", 1); // (asks no GPU; as on Apple9:)
	SetupCodegen();
	ShaderRecompiler::SetHostBufferInt64Atomics(true);
	SetRayNodeLimit(Settings::RayNodes(std::getenv("NPS5_PSM_RAY_NODES"))); // (InitShaders)
	const auto load = Cache::PipelineListLoader();
	if (!load) {
		std::fprintf(stderr, "no NPS5_PSM_LIST\n");
		return 2;
	}
	const auto list = load();
	if (!Cache::WriteRecords(out + "/list.psm", list.records)) return 2;
	Cache::Records     alone;
	std::set<uint64_t> drawn; // the stages of the list's own pipelines
	for (size_t i = 0; i < list.own; i++) drawn.insert({list.records.pipelines[i].vertex, list.records.pipelines[i].fragment});
	for (const auto& item: list.records.order) {
		if (!item.pipeline && (list.records.shaders[item.index].stage == 4 || drawn.contains(list.records.shaders[item.index].Key()))) (void)alone.Add(list.records.shaders[item.index]);
		else if (!item.pipeline) continue;
		else if (item.index < list.own) (void)alone.Add(list.records.pipelines[item.index]);
	}
	if (!Cache::WriteRecords(out + "/own.psm", alone)) return 2;
	if (std::FILE* file = std::fopen((out + "/left_out.tsv").c_str(), "w"); file != nullptr) {
		for (const auto& line: list.left_out) std::fprintf(file, "%s\n", line.c_str());
		std::fclose(file);
	}
	std::vector<const Cache::ShaderRecord*> records; // one for each guest shader
	std::set<uint64_t>                      seen;
	for (const auto& record: list.records.shaders) {
		if (seen.insert(record.guest).second) records.push_back(&record);
	}
	std::FILE* index = std::fopen((out + "/index.tsv").c_str(), "w");
	if (index == nullptr) return 2;
	std::FILE* times = std::fopen((out + "/times.tsv").c_str(), "w");
	std::vector<Job>                                        live;
	size_t                                                  next = 0;
	std::map<uint32_t, std::pair<size_t, size_t>>           stages; // ok, not
	std::map<std::pair<uint32_t, std::string>, size_t>      why;
	std::map<uint64_t, uint64_t>                            own; // a record's guest shader -> what it is called here
	std::map<uint64_t, uint32_t>                            variant; // ... and the form it is asked for in
	const auto finish = [&](Job& j, bool late) {
		char buffer[4096];
		for (ssize_t n; (n = ::read(j.fd, buffer, sizeof(buffer))) > 0;) {
			if (j.said.size() < 65536) j.said.append(buffer, static_cast<size_t>(n));
		}
		::close(j.fd);
		int           status = 0;
		struct rusage usage {};
		wait4(j.pid, &status, 0, &usage);
		const auto& r      = *records[j.record];
		const int   rc     = late ? 124 : WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
		const auto  reason = rc == 0 ? std::string() : late ? "timeout" : Reason(j.said);
		const auto  key    = j.said.find("KEY ");
		if (rc == 0 && key != std::string::npos) own[r.guest] = std::strtoull(j.said.c_str() + key + 4, nullptr, 16);
		(rc == 0 ? stages[r.stage].first : stages[r.stage].second)++;
		if (rc != 0) why[{r.stage, reason}]++;
		std::fprintf(index, "%016" PRIx64 "\t%016" PRIx64 "\t%u\t%d\t%s\t%s\n", r.guest, r.program, r.stage, rc,
		             key != std::string::npos ? j.said.substr(key + 4, j.said.find('\n', key) - key - 4).c_str() : "-", reason.c_str());
		if (times != nullptr) {
			const auto cpu_us = (usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) * 1000000ll + usage.ru_utime.tv_usec + usage.ru_stime.tv_usec;
			const auto wall   = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - j.started).count();
			std::error_code error;
			char            name[32];
			std::snprintf(name, sizeof(name), "/%016" PRIx64 ".spv", r.guest);
			const auto bytes = rc == 0 ? std::filesystem::file_size(out + name, error) : 0;
			std::fprintf(times, "%016" PRIx64 "\t%u\t%llu\t%.1f\t%.1f\n", r.guest, r.stage, static_cast<unsigned long long>(error ? 0 : bytes / 4), wall,
			             static_cast<double>(cpu_us) / 1000.0);
		}
		if (rc == 0 && key != std::string::npos) variant[r.guest] = static_cast<uint32_t>(std::atoi(j.said.c_str() + key + 4 + 17));
	};
	while (next < records.size() || !live.empty()) {
		while (live.size() < jobs && next < records.size()) {
			int p[2];
			if (pipe(p) != 0) return 3;
			Job j;
			j.record  = next++;
			j.started = std::chrono::steady_clock::now();
			std::fflush(nullptr);
			j.pid = fork();
			if (j.pid == 0) {
				::close(p[0]);
				dup2(p[1], 1);
				dup2(p[1], 2);
				const int rc = Translate(list, *records[j.record], out);
				std::fflush(nullptr);
				_exit(rc);
			}
			::close(p[1]);
			j.fd = p[0];
			live.push_back(std::move(j));
		}
		std::vector<pollfd> fds;
		for (const auto& j: live) fds.push_back({j.fd, POLLIN | POLLHUP, 0});
		::poll(fds.data(), static_cast<nfds_t>(fds.size()), 500);
		for (size_t i = live.size(); i-- > 0;) {
			auto& j    = live[i];
			bool  done = false;
			if (fds[i].revents != 0) {
				char          buffer[16384];
				const ssize_t n = ::read(j.fd, buffer, sizeof(buffer));
				if (n <= 0) done = true;
				else if (j.said.size() < 65536) j.said.append(buffer, static_cast<size_t>(n));
			}
			const bool late = std::chrono::steady_clock::now() - j.started > std::chrono::seconds(timeout);
			if (done || late) {
				if (late && !done) ::kill(j.pid, SIGKILL); // (this tool's own child)
				finish(j, late && !done);
				live.erase(live.begin() + static_cast<long>(i));
			}
		}
	}
	std::fclose(index);
	if (times != nullptr) std::fclose(times);
	// The same records by the names a draw or dispatch has for them.
	Cache::Records                       mine;
	std::map<uint64_t, uint64_t>         renamed; // record keys
	for (const auto& item: list.records.order) {
		if (!item.pipeline) {
			auto       record = list.records.shaders[item.index];
			const auto before = record.Key();
			if (const auto it = own.find(record.guest); it != own.end()) {
				record.variant |= variant[record.guest];
				record.guest = it->second;
			}
			renamed[before] = record.Key();
			(void)mine.Add(record);
			continue;
		}
		auto record     = list.records.pipelines[item.index];
		record.vertex   = renamed[record.vertex];
		record.fragment = record.fragment != 0 ? renamed[record.fragment] : 0;
		(void)mine.Add(record);
	}
	(void)Cache::WriteRecords(out + "/mine.psm", mine);
	const char* names[] {"?", "vs", "ps", "?", "cs", "ms"};
	for (const auto& [stage, n]: stages) std::printf("%s: %zu translated, %zu not\n", stage < 6 ? names[stage] : "?", n.first, n.second);
	for (const auto& [what, n]: why) std::printf("%6zu  %s: %s\n", n, what.first < 6 ? names[what.first] : "?", what.second.c_str());
	std::printf("pipelines: %zu records, %zu entries left out\n", list.records.pipelines.size(), list.left_out.size());
	std::fflush(stdout);
	_exit(0); // (the library's own threads and objects stay as they are)
}
