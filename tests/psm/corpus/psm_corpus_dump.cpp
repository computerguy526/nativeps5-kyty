// psm_corpus_dump: a title's shader corpus, headless: every permutation of a Kyty program cache
// (<title>.programs.bin) translated to SPIR-V with the direct-Metal library's recompiler host state
// (SetupCodegen) and this process's KYTY_* codegen words, so the modules are what the game would
// hand to psm's converter (psm_spirv_tool takes the directory).
//   psm_corpus_dump --programs F --out DIR [--jobs N] [--stage N] [--max N] [--hash HEX] [--timeout SEC] [--bindless] [--int64] [--verbose]
// DIR/<stage>_<guest hash>_<permutation>.spv; DIR/../<name>.index.tsv: permutation, hash, stage, exit
// code, guest words, what the recompiler said last. Each permutation runs in its own child (the
// recompiler ends the process on an encoding it refuses). Game-derived output: local only.
// Links the direct-Metal library's objects (corpus.sh build).
#define main kyty_spv_dump_main
#include "../../../tools/spirv-dump/kytySpvDump.cpp"
#undef main

#include "common/emulatorConfig.h"
#include "graphics/shader/recompiler/CodegenOptions.h"
#include "graphics/shader/recompiler/ir/BindlessBindings.h"

#include <chrono>
#include <csignal>
#include <filesystem>
#include <poll.h>

namespace Libs::Graphics::Psm {
void SetupCodegen();
}

namespace {

struct Job {
	size_t perm = 0;
	pid_t  pid  = 0;
	int    fd   = -1;
	std::string said;
	std::chrono::steady_clock::time_point started;
};

// The line of the child's output that says why it stopped.
std::string Reason(const std::string& text) {
	std::string best;
	size_t      at = 0;
	while (at < text.size()) {
		size_t end = text.find('\n', at);
		if (end == std::string::npos) end = text.size();
		auto line = text.substr(at, end - at);
		at        = end + 1;
		if (line.empty() || line.starts_with("// complete") || line.starts_with("[psm] recompiler")) continue;
		const bool strong = line.find("rror") != std::string::npos || line.find("upport") != std::string::npos ||
		                    line.find("skip") != std::string::npos || line.find("annot") != std::string::npos;
		if (strong || best.empty()) best = line;
	}
	for (auto& c: best) {
		if (c == '\t') c = ' ';
	}
	return best.substr(0, 240);
}

} // namespace

int main(int argc, char** argv) {
	const char* programs = nullptr;
	std::string out;
	unsigned    jobs = 6, timeout = 60;
	long        stage = -1;
	size_t      max   = 0;
	uint64_t    hash  = 0;
	bool        bindless = false, verbose = false, int64 = false;
	for (int i = 1; i < argc; i++) {
		const std::string_view a = argv[i];
		const auto next = [&] { return i + 1 < argc ? argv[++i] : ""; };
		if (a == "--programs") programs = next();
		else if (a == "--out") out = next();
		else if (a == "--jobs") jobs = std::max(1, std::atoi(next()));
		else if (a == "--stage") stage = std::atol(next());
		else if (a == "--max") max = std::strtoull(next(), nullptr, 0);
		else if (a == "--hash") hash = std::strtoull(next(), nullptr, 16);
		else if (a == "--bindless") bindless = true; // what would translate if the renderer had bindless images
		else if (a == "--int64") int64 = true; // 64-bit buffer atomics reach the module
		else if (a == "--verbose") verbose = true;   // the recompiler's whole output of each refused program
		else if (a == "--timeout") timeout = std::max(1, std::atoi(next()));
		else { std::fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
	}
	if (programs == nullptr || out.empty()) { std::fprintf(stderr, "--programs F --out DIR\n"); return 2; }
	std::filesystem::create_directories(out);
	Config::Initialize();
	Psm::SetupCodegen();
	if (int64) SR::SetHostBufferInt64Atomics(true);
	if (bindless) SR::IR::SetBindlessImagesEnabled(true);
	std::vector<Perm> perms;
	const auto        srcs = LoadPrograms(programs, &perms);
	std::map<std::string, size_t> by_digest;
	for (size_t i = 0; i < srcs.size(); i++) by_digest.emplace(srcs[i].digest, i);
	struct Unit { size_t src, perm; };
	std::vector<Unit> units;
	std::set<std::pair<std::string, std::vector<uint8_t>>> seen;
	for (size_t i = 0; i < perms.size(); i++) {
		const auto f = by_digest.find(perms[i].digest);
		if (f == by_digest.end()) continue;
		const auto& s = srcs[f->second];
		if ((stage >= 0 && s.stage != uint32_t(stage)) || (hash != 0 && s.hash != hash)) continue;
		if (!seen.insert({perms[i].digest, perms[i].spec}).second) continue;
		units.push_back({f->second, i});
		if (max != 0 && units.size() >= max) break;
	}
	std::fprintf(stderr, "%zu programs, %zu permutations, %zu to translate\n", srcs.size(), perms.size(), units.size());
	std::FILE* index = std::fopen((out + ".index.tsv").c_str(), "w");
	if (index == nullptr) return 2;
	std::vector<Job> live;
	size_t           next = 0, ok = 0, bad = 0;
	std::map<std::string, size_t> why;
	const auto finish = [&](Job& j, const char* forced) {
		char buf[4096];
		for (ssize_t n; (n = ::read(j.fd, buf, sizeof(buf))) > 0;) {
			if (j.said.size() < 65536) j.said.append(buf, size_t(n));
		}
		::close(j.fd);
		int st = 0;
		waitpid(j.pid, &st, 0);
		const auto& u  = units[j.perm];
		const auto& s  = srcs[u.src];
		const int   rc = forced != nullptr ? 124 : WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
		const auto  reason = rc == 0 ? std::string() : forced != nullptr ? forced : Reason(j.said);
		rc == 0 ? ok++ : bad++;
		if (rc != 0 && verbose) std::printf("== %016" PRIx64 "\n%s\n", s.hash, j.said.c_str());
		if (rc != 0) {
			auto key = "rc " + std::to_string(rc) + " stage " + std::to_string(s.stage) + ": " + reason;
			for (auto& c: key) {
				if (c >= '0' && c <= '9') c = '#';
			}
			why[key]++;
		}
		std::fprintf(index, "%d\t%016" PRIx64 "\t%u\t%d\t%zu\t%s\n", perms[u.perm].perm, s.hash, s.stage, rc, s.code.size(),
		             reason.c_str());
	};
	while (next < units.size() || !live.empty()) {
		while (live.size() < jobs && next < units.size()) {
			int p[2];
			if (pipe(p) != 0) return 3;
			Job j;
			j.perm    = next++;
			j.started = std::chrono::steady_clock::now();
			std::fflush(nullptr);
			j.pid = fork();
			if (j.pid == 0) {
				::close(p[0]);
				dup2(p[1], 1);
				dup2(p[1], 2);
				const auto& u = units[j.perm];
				const auto& s = srcs[u.src];
				char        path[1024];
				std::snprintf(path, sizeof(path), "%s/%u_%016" PRIx64 "_%d.spv", out.c_str(), s.stage, s.hash, perms[u.perm].perm);
				const int rc = Translate(s, path, false, 0, nullptr, &perms[u.perm], nullptr);
				std::fflush(nullptr);
				_exit(rc);
			}
			::close(p[1]);
			j.fd = p[0];
			live.push_back(std::move(j));
		}
		std::vector<pollfd> fds;
		for (const auto& j: live) fds.push_back({j.fd, POLLIN | POLLHUP, 0});
		::poll(fds.data(), nfds_t(fds.size()), 500);
		for (size_t i = live.size(); i-- > 0;) {
			auto& j    = live[i];
			bool  done = false;
			if (fds[i].revents != 0) {
				char          buf[16384];
				const ssize_t n = ::read(j.fd, buf, sizeof(buf));
				if (n <= 0) done = true;
				else if (j.said.size() < 65536) j.said.append(buf, size_t(n));
			}
			const bool late = std::chrono::steady_clock::now() - j.started > std::chrono::seconds(timeout);
			if (done || late) {
				if (late && !done) ::kill(j.pid, SIGKILL); // (this tool's own child)
				finish(j, late && !done ? "timeout" : nullptr);
				live.erase(live.begin() + long(i));
			}
		}
	}
	std::fclose(index);
	std::vector<std::pair<size_t, std::string>> sorted;
	for (const auto& [k, n]: why) sorted.emplace_back(n, k);
	std::sort(sorted.rbegin(), sorted.rend());
	for (const auto& [n, k]: sorted) std::printf("%5zu  %s\n", n, k.c_str());
	std::printf("%zu modules, %zu refused by the recompiler\n", ok, bad);
	return 0;
}
