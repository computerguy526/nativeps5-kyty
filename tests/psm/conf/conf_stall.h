// psmetal conformance: the stall supervisor cases' shared part (conf_stall_test.mm, conf_stall2_test.mm).
#pragma once
#include "conf/conf_case.h"

#include <chrono>
#include <csignal>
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

namespace StallCase {

constexpr int LimitS = 2; // KEEL_STALL_WATCH_S in the children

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

uint64_t Number(const std::string& text, const char* after) {
	const auto at = text.find(after);
	return at == std::string::npos ? UINT64_MAX : std::strtoull(text.c_str() + at + std::strlen(after), nullptr, 10);
}

struct Child {
	std::string dir, out, report;
	int         rc       = -2;     // exit code; -1: killed by us; -2: never started
	double      message_s = -1;    // wall seconds from the start of the child to its message line (-1: none)
	bool        watching = false;  // the library has the supervisor (a Keel build)
};

// Runs this binary again as `which` with `words` and the supervisor on. Waits for `until` in its output (or its exit), at most
// cap_s, then ends it.
Child RunAgain(const char* which, std::initializer_list<const char*> words, const char* until, int cap_s = 11) {
	Child       c;
	const char* tmp = std::getenv("TMPDIR");
	c.dir           = std::string(tmp != nullptr ? tmp : "/tmp") + "/conf_stall_" + std::to_string(getpid()) + "_" + which;
	mkdir(c.dir.c_str(), 0755);
	c.out    = c.dir + "/out";
	c.report = c.dir + "/stall.txt";
	std::remove(c.out.c_str());
	std::remove(c.report.c_str());
	char     path[4096];
	uint32_t size = sizeof path;
	if (_NSGetExecutablePath(path, &size) != 0) return c;
	std::vector<std::string> env {std::string("CONF_STALL_CHILD=") + which, "KEEL_STALL_WATCH=1", "KEEL_STALL_WATCH_S=" + std::to_string(LimitS),
	                              "KEEL_STALL_WORK_S=2", "KEEL_STALL_REPORT=" + c.report, "NPS5_STALL_INJECT_OK=1"};
	env.insert(env.end(), words.begin(), words.end());
	for (char** e = environ; *e != nullptr; e++) {
		if (std::strncmp(*e, "KEEL_STALL", 10) != 0 && std::strncmp(*e, "NPS5_STALL", 10) != 0 && std::strncmp(*e, "CONF_STALL", 10) != 0) env.emplace_back(*e);
	}
	std::vector<char*> envp;
	for (auto& w: env) envp.push_back(w.data());
	envp.push_back(nullptr);
	char* const                args[] = {path, const_cast<char*>(which), nullptr};
	posix_spawn_file_actions_t files;
	posix_spawn_file_actions_init(&files);
	posix_spawn_file_actions_addopen(&files, 1, c.out.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
	posix_spawn_file_actions_adddup2(&files, 1, 2);
	pid_t      pid    = 0;
	const auto start  = std::chrono::steady_clock::now();
	const bool starts = posix_spawn(&pid, path, &files, nullptr, args, envp.data()) == 0;
	posix_spawn_file_actions_destroy(&files);
	if (!starts) return c;
	const auto end = start + std::chrono::seconds(cap_s);
	for (;;) {
		int status = 0;
		if (waitpid(pid, &status, WNOHANG) == pid) {
			c.rc = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
			break;
		}
		const auto text = Text(c.out);
		if (c.message_s < 0 && text.find("[keel-stall] message: ") != std::string::npos) {
			c.message_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		}
		if ((until != nullptr && text.find(until) != std::string::npos && Text(c.report).find("waits (") != std::string::npos) ||
		    std::chrono::steady_clock::now() > end) {
			kill(pid, SIGKILL);
			(void)waitpid(pid, &status, 0);
			c.rc = -1;
			break;
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(50));
	}
	c.watching = Text(c.out).find("[keel-stall] watch 1") != std::string::npos;
	return c;
}

void Cleanup(const Child& c) {
	std::remove(c.out.c_str());
	std::remove(c.report.c_str());
	rmdir(c.dir.c_str());
}

// Checks of a case that must end in a message: verdict, site, the time, the report.
void ExpectMessage(const Child& c, const char* verdict, const char* site) {
	const auto out = Text(c.out), report = Text(c.report);
	PSM_CHECK(c.message_s >= 0);
	PSM_CHECK(out.find(std::string("verdict ") + verdict + ",") != std::string::npos);
	PSM_CHECK(report.find(std::string("verdict ") + verdict) != std::string::npos);
	if (site != nullptr) {
		const bool in_report = report.find(std::string("wait ") + site + " ") != std::string::npos;
		const bool in_line   = out.find(std::string("site ") + site + ",") != std::string::npos;
		PSM_CHECK(in_report && in_line);
		if (!in_report || !in_line) {
			for (const auto* t: {&report, &out}) {
				for (size_t at = 0; at < t->size();) {
					const auto end = t->find('\n', at);
					const auto ln  = t->substr(at, end == std::string::npos ? std::string::npos : end - at);
					if (t == &report || ln.find("stall") != std::string::npos || ln.find("STALL") != std::string::npos) std::printf("STALLDBG %s\n", ln.c_str());
					at = end == std::string::npos ? t->size() : end + 1;
				}
			}
		}
	}
	// within the limit + 2 s of the stall: the age of the wait (or of the stop of frames) when the message came
	const auto line  = out.substr(out.find("[keel-stall] message: "));
	const auto age   = Number(line, "wait age ");
	const auto still = Number(line, "no flip for ");
	const auto stall = site != nullptr ? age : still;
	PSM_CHECK(stall != UINT64_MAX && stall >= LimitS * 1000u && stall <= LimitS * 1000u + 2000u);
	std::printf("STALLCASE verdict=%s site=%s message_after_stall_ms=%llu wall_s=%.2f\n", verdict, site != nullptr ? site : "-",
	            static_cast<unsigned long long>(stall), c.message_s);
	if (c.message_s < 0 || stall > LimitS * 1000u + 2000u) std::fprintf(stderr, "     child output:\n%s\n", out.c_str());
}

// --- what the children do --------------------------------------------------------------------------------------------------------

void DrawOnce(uint32_t r) {
	const auto t = NewTarget(64, 32);
	Cmd        c = Begin(t);
	c.Vs(CONF_VS(vs_full), W({0.0f}));
	c.Ps(CONF_PS(ps_color), W({static_cast<float>(r) / 255.0f, 1, 0, 1}));
	c.DrawAuto(3);
	(void)SubmitAndWait(c.w, 60000);
}

// The c6 class: the graphics queue waits (WAIT_REG_MEM) for a word nobody writes.
void WaitForNobody() {
	const uint64_t word = Alloc(8, 8);
	Cmd            c;
	c.w.insert(c.w.end(), {0xc0053c00u, 0x13u, static_cast<uint32_t>(word), static_cast<uint32_t>(word >> 32u), 0x77u, 0xffffffffu, 10u});
	Submit(c.w);
	std::this_thread::sleep_for(std::chrono::seconds(30));
}

// Frames on a display buffer (conf_evenflips_test.mm's screen): a flip, n times, each waited for.
bool Flips(int n) {
	using Open     = int (*)(int, int, int, const void*);
	using SetAttr  = void (*)(uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint64_t, uint32_t, uint64_t);
	using Register = int (*)(int, int, int, uint64_t, int, uint64_t, int, uint64_t);
	const auto open = reinterpret_cast<Open>(Entry("VideoOutOpen"));
	const auto attr = reinterpret_cast<SetAttr>(Entry("VideoOutSetBufferAttribute2"));
	const auto reg  = reinterpret_cast<Register>(Entry("VideoOutRegisterBuffers2"));
	if (open == nullptr || attr == nullptr || reg == nullptr) return false;
	constexpr uint32_t Wide = 1280, High = 720;
	const uint64_t     attribute = Alloc(128, 16), list = Alloc(64, 16);
	for (int i = 0; i < 2; i++) HostAs<uint64_t>(list)[i * 4] = Alloc(1408ull * 768 * 4, 65536);
	CpuWrote(list, 64);
	const int handle = open(255, 0, 0, nullptr);
	if (handle <= 0) return false;
	attr(attribute, 0x8000000022000000ull, 0, Wide, High, 0, 0, 0);
	if (reg(handle, 0, 0, list, 2, attribute, 0, 0) != 0) return false;
	for (uint32_t k = 0; k < static_cast<uint32_t>(n); k++) {
		Cmd c;
		c.w.insert(c.w.end(), {0xc004105cu, static_cast<uint32_t>(handle), k & 1u, 1u, k, 0u});
		if (!SubmitAndWait(c.w, 60000)) return false;
	}
	return true;
}

// A draw, then an end-of-pipe label with an interrupt (RELEASE_MEM INT_SEL 2): its completion is an interrupt operation.
bool DrawWithInterrupt() {
	const auto t = NewTarget(64, 32);
	Cmd        c = Begin(t);
	c.Vs(CONF_VS(vs_full), W({0.0f}));
	c.Ps(CONF_PS(ps_color), W({0, 0, 1, 1}));
	c.DrawAuto(3);
	const uint64_t label = Alloc(8, 8);
	c.w.insert(c.w.end(), {0xc0064900u, 0x14u | (5u << 8u) | (0x3f0u << 12u), (1u << 29u) | (2u << 24u), static_cast<uint32_t>(label),
	                       static_cast<uint32_t>(label >> 32u), 0x5151u, 0, 0});
	Submit(c.w);
	return WaitValue(label, 0x5151u, 60000);
}

int RunChild(const char* which) {
	const std::string w = which;
	if (w == "c6") WaitForNobody();
	else if (w == "build") DrawOnce(1);
	else if (w == "drop") DrawOnce(2);
	else if (w == "eop") (void)DrawWithInterrupt();
	else if (w == "late") {
		DrawOnce(3); // the first label comes 400 ms late: well inside the limit
		DrawOnce(4);
		std::printf("CHILD late done\n");
		std::fflush(stdout);
		std::this_thread::sleep_for(std::chrono::seconds(LimitS + 2)); // no frames now, nothing waits: still no verdict
		std::printf("CHILD late quiet\n");
	} else if (w == "flip") (void)Flips(4);
	else if (w == "frames") {
		const bool ok = Flips(30);
		std::printf("CHILD frames %s\n", ok ? "ok" : "failed");
	}
	std::fflush(stdout);
	return 0;
}

bool Skip(const Child& c) {
	if (c.watching) return false;
	std::printf("     (no stall supervisor in %s: skipped)\n", LibName());
	PsmTest::Skipped() = true;
	return true;
}

} // namespace StallCase
using namespace StallCase;

#define STALL_CASE(name)                                                                                                         \
	CONF_START();                                                                                                                \
	if (!IsPsm()) {                                                                                                              \
		PsmTest::Skipped() = true;                                                                                               \
		return;                                                                                                                  \
	}


