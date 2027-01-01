// psm-src: tests/psm/conf/conf_host.mm
// A command buffer that comes back with an error: the process leaves through the guard, with its report and its deny entry,
// whichever completion handler hears of it first. The case starts itself again as a process that draws and in which one
// buffer is said to have failed (NPS5_PSM_GUARD_INJECT): nothing hangs.
#include "conf/conf_case.h"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <spawn.h>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>
using namespace Conf;

extern char** environ;

namespace {

std::string Text(const std::string& path) {
	std::string out;
	if (FILE* in = std::fopen(path.c_str(), "r"); in != nullptr) {
		char   buffer[4096];
		size_t n = 0;
		while ((n = std::fread(buffer, 1, sizeof buffer, in)) > 0) out.append(buffer, n);
		std::fclose(in);
	}
	return out;
}

// The process: draws thirty times, or until it is ended.
void Draws() {
	const auto t = NewTarget(64, 32);
	for (int i = 0; i < 30; i++) {
		Cmd c = Begin(t);
		c.Vs(CONF_VS(vs_full), W({0.0f}));
		c.Ps(CONF_PS(ps_color), W({0, 1, 0, 1}));
		c.DrawAuto(3);
		if (!SubmitAndWait(c.w)) return;
	}
	std::this_thread::sleep_for(std::chrono::seconds(1)); // (the guard waits a little for the buffer at fault)
}

// Its exit code, -1: none. More words than what is needed for that: `more`.
int RunAgain(const char* inject, const std::string& dir, std::initializer_list<const char*> more) {
	char     path[4096];
	uint32_t size = sizeof path;
	if (_NSGetExecutablePath(path, &size) != 0) return -1;
	std::vector<std::string> words {"CONF_GUARD_DRAWS=1", "NPS5_PSM_GUARD_DIR=" + dir, std::string("NPS5_PSM_GUARD_INJECT=") + inject};
	words.insert(words.end(), more.begin(), more.end());
	for (char** e = environ; *e != nullptr; e++) {
		if (std::strncmp(*e, "NPS5_PSM_GUARD", 14) != 0 && std::strncmp(*e, "NPS5_PSM_PLAY=", 14) != 0 && std::strncmp(*e, "NPS5_PSM_TESTS=", 15) != 0 &&
		    std::strncmp(*e, "NPS5_EXIT_REASON=", 17) != 0) {
			words.emplace_back(*e);
		}
	}
	std::vector<char*> env;
	for (auto& word: words) env.push_back(word.data());
	env.push_back(nullptr);
	char* const                args[] = {path, const_cast<char*>("guard_error_leaves_a_report"), nullptr};
	posix_spawn_file_actions_t files;
	posix_spawn_file_actions_init(&files);
	posix_spawn_file_actions_addopen(&files, 1, (dir + "/out").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
	posix_spawn_file_actions_adddup2(&files, 1, 2);
	pid_t      pid    = 0;
	const bool starts = posix_spawn(&pid, path, &files, nullptr, args, env.data()) == 0;
	posix_spawn_file_actions_destroy(&files);
	if (!starts) return -1;
	const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(12);
	for (int status = 0; std::chrono::steady_clock::now() < end; std::this_thread::sleep_for(std::chrono::milliseconds(10))) {
		if (const auto done = waitpid(pid, &status, WNOHANG); done == pid) return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
	}
	return -1;
}

} // namespace

PSM_TEST(guard_error_leaves_a_report) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	if (std::getenv("CONF_GUARD_DRAWS") != nullptr) {
		Draws();
		return;
	}
	const char* tmp = std::getenv("TMPDIR");
	for (const bool victim: {false, true}) {
		const std::string dir    = std::string(tmp != nullptr ? tmp : "/tmp") + "/conf_guard_" + std::to_string(getpid()) + (victim ? "v" : "f");
		const auto        remove = [&dir] {
			for (const char* file: {"/out", "/psm_guard.report", "/psm_deny.learned", "/psm_exit.reason"}) std::remove((dir + file).c_str());
		};
		mkdir(dir.c_str(), 0755);
		remove();
		PSM_EQ(RunAgain(victim ? "victim:12" : "fault:12", dir, {"NPS5_PSM_GUARD_ON=1", "NPS5_PSM_GUARD=1"}), 89);
		PSM_CHECK(Text(dir + "/psm_exit.reason").rfind("v1 gpu-error 89 ", 0) == 0); // what the launcher reads
		const auto report = Text(dir + "/psm_guard.report"), denied = Text(dir + "/psm_deny.learned");
		PSM_CHECK(report.find(victim ? "victim: frame" : "AT FAULT: frame") != std::string::npos);
		PSM_CHECK(report.find("shader ") != std::string::npos);
		if (victim) { // it was only in the way
			PSM_CHECK(report.find("suspect unknown") != std::string::npos);
			PSM_CHECK(denied.empty());
		} else {
			PSM_CHECK(report.find("denied from the next start") != std::string::npos);
			PSM_CHECK(denied.size() >= 17); // a line
		}
		remove();
		rmdir(dir.c_str());
	}
}

// In a game (NPS5_PSM_TESTS=0): without a word, and with words that would turn it off.
PSM_TEST(guard_is_on_by_itself) {
	CONF_START();
	if (!IsPsm()) { PsmTest::Skipped() = true; return; }
	const char*       tmp = std::getenv("TMPDIR");
	const std::string dir = std::string(tmp != nullptr ? tmp : "/tmp") + "/conf_guard_" + std::to_string(getpid()) + "o";
	mkdir(dir.c_str(), 0755);
	const auto remove = [&dir] {
		for (const char* file: {"/out", "/psm_guard.report", "/psm_deny.learned", "/psm_exit.reason"}) std::remove((dir + file).c_str());
	};
	const auto logged = [&dir](const char* what) { return Text(dir + "/out").find(what) != std::string::npos; };
	remove();
	PSM_EQ(RunAgain("fault:12", dir, {"NPS5_PSM_TESTS=0"}), 89);
	PSM_CHECK(logged("guard: on, stop") && !logged("the guard stays on") && !Text(dir + "/psm_guard.report").empty());
	remove();
	PSM_EQ(RunAgain("fault:12", dir, {"NPS5_PSM_TESTS=0", "NPS5_PSM_GUARD_ON=0", "NPS5_PSM_GUARD=0", "NPS5_PSM_GUARD_THREAD=0"}), 89);
	PSM_CHECK(logged("guard: on, stop") && logged("the guard stays on") && !Text(dir + "/psm_guard.report").empty());
	remove();
	// A test can, and it is told.
	(void)RunAgain("fault:12", dir, {"NPS5_PSM_TESTS=1", "NPS5_PSM_GUARD_ON=0"});
	PSM_CHECK(!logged("guard: on, stop") && logged("THE GPU GUARD IS OFF") && Text(dir + "/psm_guard.report").empty());
	remove();
	rmdir(dir.c_str());
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) { return Conf::RunMain(argc, argv, Body); }
