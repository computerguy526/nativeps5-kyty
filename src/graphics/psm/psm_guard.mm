// psmetal guard (see psm_guard.h). Self-contained: Metal + libc/libc++ only.
#include "graphics/psm/psm_guard.h"
#include "graphics/psm/psm_flightrec.h"

#include "hybrid/exitReason.h"
#if defined(KEEL_GPU)
#include "keel/diag.h"
#include "keel/front_exit.h"
#endif

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace Libs::Graphics::Psm::Guard {
namespace {

namespace Why = Hybrid::ExitReason;

constexpr uint64_t Ms = 1000000ull;

#ifndef NPS5_PSM_GUARD_VERSION_TAG
#define NPS5_PSM_GUARD_VERSION_TAG "1"
#endif
constexpr uint32_t kStrikeThreshold   = 2;
constexpr size_t   kMaxStrikeSuspects = 64;
constexpr int64_t  kDefaultDenyTtlS   = 30 * 24 * 3600; // 30 days

enum class BlameMode { Off = 0, Oldest = 1, Strike = 2 };

BlameMode ParseBlameMode() {
	const char* v = std::getenv("NPS5_PSM_GUARD_BLAME");
	if (v == nullptr || *v == 0) return BlameMode::Off;
	if (std::strcmp(v, "oldest") == 0) return BlameMode::Oldest;
	if (std::strcmp(v, "strike") == 0) return BlameMode::Strike;
	return BlameMode::Off;
}

std::string SanitizeTag(const char* raw) {
	std::string out;
	if (raw == nullptr) return out;
	for (const char* p = raw; *p != 0 && out.size() < 64; ++p) {
		const unsigned char c = static_cast<unsigned char>(*p);
		if (c > 0x20 && c < 0x7f) out.push_back(static_cast<char>(c));
	}
	return out;
}

int64_t EnvI(const char* name, int64_t fallback) {
	const char* v = std::getenv(name);
	if (v == nullptr || *v == 0) return fallback;
	char*      end = nullptr;
	const auto n   = std::strtoll(v, &end, 0);
	return end == v ? fallback : n;
}

// Monotonic, does not advance while the machine sleeps (a sleep is not a stall).
uint64_t NowNs() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }

struct Flight {
	uint64_t              commit_ns = 0;
	std::vector<uint64_t> shaders;
	const void*           key     = nullptr; // the command buffer (OnError finds the buffer by it)
	const char*           label   = "frame"; // what the buffer is ("psm uploads" hold no guest shader)
	int                   verdict = 0;       // of its error, once one handler has brought it (ErrorVerdict + 1)
};

// One command buffer that came back with an error.
struct Fault {
	uint64_t                                 id = 0;
	bool                                     victim = false; // discarded for another buffer's fault
	bool                                     oom    = false; // out of memory, once too often
	int                                      code = 0;
	std::string                              text, label;
	std::vector<std::pair<std::string, int>> encoders; // label, MTLCommandEncoderErrorState
	std::vector<uint64_t>                    shaders;
};

struct State {
	std::mutex                 mutex;
	std::map<uint64_t, Flight> in_flight;   // id -> buffer (ids ascend with commit order)
	std::vector<uint64_t>      open_shaders; // of the buffer being recorded
	std::vector<uint64_t>      learned;
	std::map<uint64_t, uint32_t> strikes;    // shader hash -> timeout strike count (current version)
	BlameMode                  blame = BlameMode::Off;
	std::string                version_override;
	std::string                version_tag = NPS5_PSM_GUARD_VERSION_TAG;
	int64_t                    deny_ttl_s  = kDefaultDenyTtlS;
	uint64_t                   next_id          = 1;
	uint64_t                   last_progress_ns = 0;
	uint64_t                   last_step_ns     = 0;
	uint64_t                   oom_window_ns = 0;
	uint32_t                   oom_in_window = 0;
	std::string                dir;
	id<MTLDevice>              device = nil;
	uint64_t                   mem_limit = 0;
	uint64_t stop_ns = 1500 * Ms, exit_ns = 3000 * Ms; // StallLimitsOf(family)
	int      family  = 0;                              // the GPU's (AppleFamily), 0: not known
	uint64_t work_limit = 4000000000ull;
	bool     enabled = false, exiting = false; // inert until Init()/ResetForTest()
	bool     stalled = false;                  // g_stopped is because of a stall: it can end
	// Fatal errors seen. The report waits fault_wait_ns from the first for the buffer AT FAULT: the
	// first to fail is often a victim ("InnocentVictim"), and what it held is not to blame.
	std::vector<Fault> faults;
	uint64_t           fault_ns = 0, fault_wait_ns = 250 * Ms;
	Stats    stats;
};
State& S() {
	static auto* s = new State;
	return *s;
}
std::atomic<bool>     g_stopped {false};
std::atomic<bool>     g_on {false}; // State::enabled, without the lock
std::atomic<bool>     g_leaving {false};
std::atomic<uint64_t> g_work {0};
std::atomic<uint64_t> g_clamps {0}, g_splits {0};
std::atomic<uint64_t> g_longest {0}; // Stats::max_stall_ms, without the lock
std::atomic<ExitFn>   g_exit {nullptr};
std::atomic<int64_t>  g_wall_time_override {0};
Limits                g_limits;

int64_t WallTimeS() {
	const auto ov = g_wall_time_override.load(std::memory_order_relaxed);
	return ov != 0 ? ov : static_cast<int64_t>(::time(nullptr));
}

// Ends the process: what happened goes to the file that the launcher reads (hybrid/exitReason.h), as the code says it.
void Leave(const State& s, Why::Reason reason, const std::string& words) {
	const auto path = Why::Path([](const char* name) { return std::getenv(name); }, s.dir);
#if defined(KEEL_GPU)
	// KEEL_DIAG: 1 = Keel writes the reason file, 2 = Kyty's writer runs and Keel compares its own line (keel/front_exit.h).
	{
		const auto plan = Keel::Front::PlanExit(Keel::Diag::Runtime::Mode());
		const auto line = Why::Line(reason, static_cast<long>(::getpid()), static_cast<long long>(::time(nullptr)), words);
		bool       done = false;
		if (plan.keel_says) {
			done = Keel::Diag::Runtime::SayExit(static_cast<Keel::Diag::ExitReason::Reason>(static_cast<int>(reason)), words, path,
			                                    plan.pass_kyty_line ? line : std::string());
		}
		if (plan.kyty_says_first || (plan.kyty_says_if_keel_failed && !done)) {
			(void)Why::Write(path, line);
		}
	}
#else
	(void)Why::Say(reason, words, path);
#endif
	const int code = Why::Code(reason);
	Fr::Guard(Fr::GuardLeave, static_cast<uint64_t>(code));
	Fr::FatalDump("guard"); // the flight recorder's rings before the process leaves (_exit runs no atexit)
	if (const auto fn = g_exit.load()) {
		fn(code);
		return;
	}
	_exit(code);
}

std::string DenyPath(const State& s) { return s.dir + "/psm_deny.learned"; }

// Async-signal-style: open/write/close only, no stdio buffers (the process dies right after).
void WriteAll(int fd, const std::string& text) {
	size_t done = 0;
	while (done < text.size()) {
		const auto n = ::write(fd, text.data() + done, text.size() - done);
		if (n <= 0) break;
		done += static_cast<size_t>(n);
	}
}

void AppendInFlight(const State& s, std::string& text, uint64_t now);
void WriteReport(State& s, const std::string& text, const std::vector<uint64_t>& learn);

// Caller holds the mutex. Appends suspects to the learned list (according to blame mode) and
// writes the report. Returns what happened in one line (the reason file's).
std::string Report(State& s, const char* why, uint64_t stall_ms) {
	std::vector<uint64_t> hashes;
	if (s.blame == BlameMode::Oldest) {
		// Only the oldest in-flight command buffer (the one that timed out); never fall through to younger ones.
		if (!s.in_flight.empty()) hashes = s.in_flight.begin()->second.shaders;
	} else if (s.blame == BlameMode::Strike) {
		// Deduplicated suspects across in-flight buffers; each gets +1 strike, denied only at >= kStrikeThreshold.
		for (const auto& [id, flight]: s.in_flight) {
			for (const auto hash: flight.shaders) {
				if (std::ranges::find(hashes, hash) == hashes.end()) hashes.push_back(hash);
			}
		}
	} else {
		for (const auto& [id, flight]: s.in_flight) {
			// The oldest buffer is the one the GPU is on; the younger ones wait behind it.
			if (!hashes.empty()) break;
			hashes = flight.shaders;
		}
	}
	// A stall with ONE shader in flight names the culprit; more than 8 would deny half a frame.
	const size_t max_learn = s.blame == BlameMode::Strike ? kMaxStrikeSuspects : 8;
	const bool   learn     = !hashes.empty() && hashes.size() <= max_learn;
	const char*  action    = !learn ? "" : s.blame == BlameMode::Strike ? " (strike recorded)" : " (denied from the next start)";
	char         line[256];
	std::string  text;
	std::snprintf(line, sizeof(line), s.blame == BlameMode::Off ? "[psm] guard: %s; stall %llu ms; in flight %zu; shaders of the oldest %zu%s\n"
	                                                          : "[psm] guard: %s; stall %llu ms; in flight %zu; shaders %zu%s\n",
	              why, static_cast<unsigned long long>(stall_ms), s.in_flight.size(), hashes.size(), action);
	text += line;
	for (const auto hash: hashes) {
		std::snprintf(line, sizeof(line), "[psm] guard:   shader %016llx\n", static_cast<unsigned long long>(hash));
		text += line;
	}
	AppendInFlight(s, text, NowNs());
	WriteReport(s, text, learn ? hashes : std::vector<uint64_t> {});
	std::snprintf(line, sizeof(line), "%s; stall %llu ms; in flight %zu", why, static_cast<unsigned long long>(stall_ms),
	              s.in_flight.size());
	return line;
}

const char* EncoderState(int state) {
	switch (state) {
		case 1: return "completed";
		case 2: return "affected";
		case 3: return "pending";
		case 4: return "faulted";
		default: return "unknown";
	}
}

void AppendShaders(std::string& text, const std::vector<uint64_t>& shaders) {
	char line[64];
	for (const auto hash: shaders) {
		std::snprintf(line, sizeof(line), "[psm] guard:     shader %016llx\n", static_cast<unsigned long long>(hash));
		text += line;
	}
}

// Everything in flight, by label and age: what the GPU held when it failed.
void AppendInFlight(const State& s, std::string& text, uint64_t now) {
	char line[200];
	for (const auto& [id, flight]: s.in_flight) {
		std::snprintf(line, sizeof(line), "[psm] guard:   in flight: %s #%llu, %llu ms, %zu shaders\n", flight.label,
		              static_cast<unsigned long long>(id),
		              static_cast<unsigned long long>(now > flight.commit_ns ? (now - flight.commit_ns) / Ms : 0),
		              flight.shaders.size());
		text += line;
		AppendShaders(text, flight.shaders);
	}
}

// To stderr and <dir>/psm_guard.report; `learn` to the learned deny list.
void WriteReport(State& s, const std::string& text, const std::vector<uint64_t>& learn) {
	char line[192];
	WriteAll(2, text);
	if (s.dir.empty()) return;
	(void)Why::MakeDirs(s.dir); // (~/.nps5/psm: ~/.nps5 may not be there either)
	if (const int fd = ::open((s.dir + "/psm_guard.report").c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644); fd >= 0) {
		std::snprintf(line, sizeof(line), "--- pid %d uptime_ns %llu\n", getpid(), static_cast<unsigned long long>(NowNs()));
		WriteAll(fd, line + text);
		::close(fd);
	}
	if (learn.empty()) return;
	const int64_t exp = s.deny_ttl_s > 0 ? WallTimeS() + s.deny_ttl_s : 0;
	std::string   list;
	size_t        denied_now = 0;
	for (const auto hash: learn) {
		if (s.blame == BlameMode::Strike) {
			const uint32_t count = ++s.strikes[hash];
			std::snprintf(line, sizeof(line), "%016llx s=%u v=%s exp=%lld\n", static_cast<unsigned long long>(hash), count,
			              s.version_tag.c_str(), static_cast<long long>(exp));
			if (count >= kStrikeThreshold) {
				if (std::ranges::find(s.learned, hash) == s.learned.end()) s.learned.push_back(hash);
				denied_now++;
			}
		} else {
			if (s.blame == BlameMode::Off) {
				std::snprintf(line, sizeof(line), "%016llx\n", static_cast<unsigned long long>(hash)); // off = today's bare line
			} else {
				std::snprintf(line, sizeof(line), "%016llx v=%s exp=%lld\n", static_cast<unsigned long long>(hash),
				              s.version_tag.c_str(), static_cast<long long>(exp));
			}
			if (std::ranges::find(s.learned, hash) == s.learned.end()) s.learned.push_back(hash);
			denied_now++;
		}
		list += line;
	}
	if (const int fd = ::open(DenyPath(s).c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644); fd >= 0) {
		WriteAll(fd, list);
		::close(fd);
	}
	s.stats.learned += denied_now;
}

// The lock is held and released. Reports every error seen and everything in flight, learns the shaders of the
// buffers AT FAULT (never a victim's: it was only in the way), and leaves: a GPU error, or out of memory when that is
// all that the buffers at fault say.
void FinishFaults(State& s, std::unique_lock<std::mutex>& lock, uint64_t now) {
	s.exiting = true;
	std::string           text;
	char                  line[400];
	std::vector<uint64_t> suspects;
	size_t                at_fault = 0;
	std::snprintf(line, sizeof(line), "[psm] guard: GPU error, stopping (no retry); %zu buffer(s) failed; in flight %zu\n",
	              s.faults.size(), s.in_flight.size());
	text += line;
	const Fault* oldest_fault = nullptr;
	for (const auto& fault: s.faults) {
		std::snprintf(line, sizeof(line), "[psm] guard:   %s: %s #%llu: %s (code %d)\n", fault.victim ? "victim" : "AT FAULT",
		              fault.label.c_str(), static_cast<unsigned long long>(fault.id), fault.text.c_str(), fault.code);
		text += line;
		for (const auto& [label, state]: fault.encoders) {
			if (state == 1) continue;
			std::snprintf(line, sizeof(line), "[psm] guard:     encoder '%s' %s\n", label.c_str(), EncoderState(state));
			text += line;
		}
		AppendShaders(text, fault.shaders);
		if (!fault.victim) {
			at_fault++;
			if (oldest_fault == nullptr || fault.id < oldest_fault->id) oldest_fault = &fault;
			if (s.blame != BlameMode::Oldest) {
				for (const auto hash: fault.shaders) {
					if (std::ranges::find(suspects, hash) == suspects.end()) suspects.push_back(hash);
				}
			}
		}
	}
	if (s.blame == BlameMode::Oldest && oldest_fault != nullptr) {
		for (const auto hash: oldest_fault->shaders) {
			if (std::ranges::find(suspects, hash) == suspects.end()) suspects.push_back(hash);
		}
	}
	AppendInFlight(s, text, now);
	// More than 8 would deny half a frame; none: the buffer at fault held no guest shader (uploads) or never reported.
	const size_t max_learn = s.blame == BlameMode::Strike ? kMaxStrikeSuspects : 8;
	const bool   learn     = !suspects.empty() && suspects.size() <= max_learn;
	if (at_fault == 0) {
		text += "[psm] guard: suspect unknown: only victims reported; nothing is denied (see what was in flight)\n";
	} else {
		const char* suffix = !learn ? (suspects.empty() ? " (it held none of the game's)" : " (too many to deny)")
		                            : (s.blame == BlameMode::Strike ? " (strike recorded)" : " (denied from the next start)");
		std::snprintf(line, sizeof(line), "[psm] guard: suspected: %zu shader(s) of the buffer(s) at fault%s\n", suspects.size(),
		              suffix);
		text += line;
	}
	WriteReport(s, text, learn ? suspects : std::vector<uint64_t> {});
	const auto is_fault = [](const Fault& f) { return !f.victim; };
	const auto named    = std::ranges::find_if(s.faults, is_fault);
	const bool memory   = at_fault != 0 && std::ranges::all_of(s.faults, [](const Fault& f) { return f.victim || f.oom; });
	std::string words   = "unknown";
	if (named != s.faults.end() || !s.faults.empty()) {
		const auto& f = named != s.faults.end() ? *named : s.faults.front();
		words         = f.text + " (code " + std::to_string(f.code) + "), " + (f.victim ? "a victim of other work, " : "") + f.label;
		for (const auto& [label, state]: f.encoders) {
			if (state == 4) {
				words += ", encoder '" + label + "'";
			}
		}
	}
	lock.unlock();
	Leave(s, memory ? Why::Reason::GpuMemory : Why::Reason::GpuError, words);
}

// A command buffer came back with an error (any handler, once per buffer; the lock is held, and released when the
// guard leaves). Returns the ErrorVerdict + 1 of that buffer.
int Fail(State& s, std::unique_lock<std::mutex>& lock, uint64_t id, uint64_t now, int code, bool oom, bool victim,
         const std::string& text, std::vector<std::pair<std::string, int>> encoders, const char* who) {
	const auto it = s.in_flight.find(id);
	if (it != s.in_flight.end() && it->second.verdict != 0) return it->second.verdict; // another handler brought it
	if (!s.enabled) return 1;
	s.stats.errors++;
	Fr::Guard(Fr::GuardError, static_cast<uint64_t>(static_cast<int64_t>(code)), id, oom ? 1u : 0u);
	int verdict = 3;
	if (oom) {
		// Momentary (wired memory short): the buffer's work is lost. 32 a minute as kk-safe.
		s.stats.oom++;
		if (now - s.oom_window_ns > 60000 * Ms) {
			s.oom_window_ns = now;
			s.oom_in_window = 0;
		}
		verdict = ++s.oom_in_window > 32 ? 3 : 2;
	}
	if (it != s.in_flight.end()) it->second.verdict = verdict;
	if (verdict == 2 || s.exiting) return verdict;
	g_leaving.store(true);
	g_stopped.store(true);
	s.stalled       = false; // for good: AwaitRecovery says no
	s.stats.stopped = true;
	Fault fault;
	fault.id       = id;
	fault.victim   = victim;
	fault.oom      = oom;
	fault.code     = code;
	fault.text     = text;
	fault.encoders = std::move(encoders);
	fault.label    = it != s.in_flight.end() ? it->second.label : who;
	if (it != s.in_flight.end()) fault.shaders = it->second.shaders;
	s.faults.push_back(std::move(fault));
	if (s.fault_ns == 0) s.fault_ns = now;
	// The buffer at fault is known, or nobody would end the wait for it (no watchdog thread).
	if (!victim || s.fault_wait_ns == 0) FinishFaults(s, lock, now);
	return verdict;
}

void Step(uint64_t now) {
	auto&            s = S();
	std::unique_lock lock(s.mutex);
	if (!s.enabled || s.exiting) return;
	if (s.fault_ns != 0) { // only victims so far: the buffer at fault had its time to report
		if (now - s.fault_ns >= s.fault_wait_ns) FinishFaults(s, lock, now);
		return;
	}
	// The watchdog itself was not scheduled (debugger, SIGSTOP, starved machine): no verdict from a
	// gap; the stall window starts again.
	const bool gap = s.last_step_ns != 0 && now - s.last_step_ns > 1000 * Ms;
	s.last_step_ns = now;
	if (s.in_flight.empty()) return;
	if (gap) {
		s.last_progress_ns = now;
		return;
	}
	const auto since = std::max(s.last_progress_ns, s.in_flight.begin()->second.commit_ns);
	const auto stall = now > since ? now - since : 0;
	s.stats.max_stall_ms = std::max(s.stats.max_stall_ms, stall / Ms);
	g_longest.store(s.stats.max_stall_ms, std::memory_order_relaxed);
	if (stall >= s.stop_ns && !g_stopped.exchange(true)) {
		s.stalled       = true;
		s.stats.stopped = true;
		char line[160];
		std::snprintf(line, sizeof(line), "[psm] guard: no command buffer completed for %llu ms: submitting stopped\n",
		              static_cast<unsigned long long>(stall / Ms));
		WriteAll(2, line);
		Fr::Guard(Fr::GuardStall, stall / Ms, s.in_flight.begin()->first);
	}
	if (stall >= s.exit_ns) {
		s.exiting = true;
		g_leaving.store(true);
		const auto words = Report(s, "GPU stall, leaving before the system's GPU timeout", stall / Ms);
		lock.unlock();
		Leave(s, Why::Reason::GpuStall, words);
	}
}

void Complete(uint64_t id, uint64_t now) {
	auto&            s = S();
	std::unique_lock lock(s.mutex);
	s.stats.completed++;
	s.in_flight.erase(id);
	s.last_progress_ns = now;
	if (s.stalled && !s.exiting) { // slow, not hung: it goes on (AwaitRecovery)
		s.stalled       = false;
		s.stats.stopped = false;
		s.stats.recovered++;
		g_stopped.store(false);
		Fr::Guard(Fr::GuardRecovered, 0, id);
		WriteAll(2, "[psm] guard: the GPU goes on: submitting again\n");
	}
}

// An error of buffer `id` (0: one the guard does not know). Returns ErrorVerdict + 1.
int Failed(uint64_t id, uint64_t now, int code, bool oom, bool victim, const std::string& text,
           std::vector<std::pair<std::string, int>> encoders, const char* who) {
	auto&            s = S();
	std::unique_lock lock(s.mutex);
	return Fail(s, lock, id, now, code, oom, victim, text, std::move(encoders), who);
}

// Discarded for another buffer's fault, or never run since an earlier one was at fault ("Ignored (for causing
// prior/excessive GPU errors) (...SubmissionsIgnored)").
bool IsVictim(const std::string& text) {
	for (const char* sign: {"InnocentVictim", "victim of GPU", "SubmissionsIgnored", "Ignored (for causing"}) {
		if (text.find(sign) != std::string::npos) return true;
	}
	return false;
}

uint64_t Commit(uint64_t now, bool side = false, const void* key = nullptr, const char* label = nullptr) {
	auto&           s = S();
	std::lock_guard lock(s.mutex);
	const auto      id = s.next_id++;
	auto&           flight = s.in_flight[id];
	flight.commit_ns       = now;
	flight.key             = key;
	flight.label           = label != nullptr ? label : side ? "side buffer (uploads, dumps: no guest shader)" : "frame";
	if (!side) { // a side buffer holds none of the draws noted: they stay for the recorded one
		flight.shaders = std::move(s.open_shaders);
		s.open_shaders.clear();
	}
	s.stats.watched++;
	return id;
}

void Setup(const char* dir_override) {
	auto& s   = S();
	s.enabled = EnvI("NPS5_PSM_GUARD", 1) != 0;
	g_on.store(s.enabled, std::memory_order_relaxed);
	const auto limits = StallLimitsOf(s.family);
	s.stop_ns = static_cast<uint64_t>(std::clamp<int64_t>(EnvI("NPS5_PSM_GUARD_STOP_MS", limits.stop_ms), 200, 4000)) * Ms;
	// Never later than 5 s: the system's own timeout must not come first.
	s.exit_ns = static_cast<uint64_t>(std::clamp<int64_t>(EnvI("NPS5_PSM_GUARD_EXIT_MS", limits.exit_ms), 400, 5000)) * Ms;
	s.exit_ns = std::max(s.exit_ns, s.stop_ns);
	s.work_limit = static_cast<uint64_t>(std::max<int64_t>(EnvI("NPS5_PSM_GUARD_WORK", 4000000000ll), 1000000));
	if (dir_override != nullptr) {
		s.dir = dir_override;
	} else {
		s.dir = Why::GuardDir([](const char* name) { return std::getenv(name); });
	}
	s.blame = ParseBlameMode();
	if (!s.version_override.empty()) {
		s.version_tag = s.version_override;
	} else if (const auto env_ver = SanitizeTag(std::getenv("NPS5_PSM_GUARD_VERSION")); !env_ver.empty()) {
		s.version_tag = env_ver;
	} else {
		s.version_tag = NPS5_PSM_GUARD_VERSION_TAG;
	}
	s.deny_ttl_s = std::max<int64_t>(EnvI("NPS5_PSM_GUARD_DENY_TTL_S", kDefaultDenyTtlS), 0);
	s.learned.clear();
	s.strikes.clear();
	if (!s.dir.empty()) {
		const int64_t now_s = WallTimeS();
		if (FILE* in = std::fopen(DenyPath(s).c_str(), "r"); in != nullptr) {
			char line[256];
			while (std::fgets(line, sizeof(line), in) != nullptr) {
				char*      end  = nullptr;
				const auto hash = std::strtoull(line, &end, 16);
				if (end == line || hash == 0) continue;
				bool        has_ver = false, has_exp = false, has_strikes = false;
				std::string ver;
				int64_t     exp     = 0;
				uint32_t    strikes = 0;
				for (const char* p = end; *p != 0;) {
					while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
					if (*p == 0) break;
					const char* tok = p;
					while (*p != 0 && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') ++p;
					const size_t len = static_cast<size_t>(p - tok);
					if (len > 2 && tok[0] == 'v' && tok[1] == '=') {
						has_ver = true;
						ver.assign(tok + 2, len - 2);
					} else if (len > 4 && std::strncmp(tok, "exp=", 4) == 0) {
						char* eend = nullptr;
						exp        = std::strtoll(tok + 4, &eend, 10);
						if (eend != tok + 4) has_exp = true;
					} else if (len > 2 && tok[0] == 's' && tok[1] == '=') {
						char* send = nullptr;
						strikes    = static_cast<uint32_t>(std::strtoul(tok + 2, &send, 10));
						if (send != tok + 2) has_strikes = true;
					}
				}
				if (has_ver) {
					if (ver != s.version_tag) continue;
				} else if (s.blame != BlameMode::Off) {
					continue;
				}
				if (has_exp && exp > 0 && now_s >= exp) continue;
				if (has_strikes) {
					auto& cur = s.strikes[hash];
					cur       = std::max(cur, strikes);
					if (cur >= kStrikeThreshold && std::ranges::find(s.learned, hash) == s.learned.end()) {
						s.learned.push_back(hash);
					}
				} else if (std::ranges::find(s.learned, hash) == s.learned.end()) {
					s.learned.push_back(hash);
				}
			}
			std::fclose(in);
		}
	}
}

uint32_t LogClamp(const char* what, uint64_t value, uint32_t limit) {
	if (g_clamps.fetch_add(1) < 16) {
		std::fprintf(stderr, "[psm] guard: clamp %s %llu -> %u\n", what, static_cast<unsigned long long>(value), limit);
	}
	return limit;
}

} // namespace

StallLimits StallLimitsOf(int family) noexcept {
	const FamilyLimits* row = nullptr;
	for (const auto& f: StallTable) {
		if (f.family == family) row = &f;
	}
	if (row != nullptr) return row->limits;
	StallLimits least = StallTable[0].limits; // a GPU that nobody tried: the least of all of them
	for (const auto& f: StallTable) {
		least.stop_ms = std::min(least.stop_ms, f.limits.stop_ms);
		least.exit_ms = std::min(least.exit_ms, f.limits.exit_ms);
	}
	return least;
}

int AppleFamily(id<MTLDevice> device) noexcept {
	// Newer than the newest row: not known (it would otherwise pass for the row below it).
	if (device == nil || [device supportsFamily:static_cast<MTLGPUFamily>(1000 + NewestFamily + 1)]) return 0;
	for (int family = NewestFamily; family >= 7; family--) {
		if ([device supportsFamily:static_cast<MTLGPUFamily>(1000 + family)]) return family; // MTLGPUFamilyApple<n>
	}
	return 0;
}

uint64_t LongestStallMs() noexcept { return g_longest.load(std::memory_order_relaxed); }

const Limits& GetLimits() noexcept { return g_limits; }

uint32_t ClampCount(const char* what, uint64_t value, uint32_t limit) noexcept {
	return value > limit ? LogClamp(what, value, limit) : static_cast<uint32_t>(value);
}

bool ClampDraw(uint32_t& vertices, uint32_t& instances) noexcept {
	if (vertices == 0 || instances == 0) return false;
	vertices  = ClampCount("draw vertices", vertices, g_limits.max_vertices);
	instances = ClampCount("draw instances", instances, g_limits.max_instances);
	// The product too: 2^28 vertex invocations a draw.
	const uint64_t total = uint64_t {vertices} * instances;
	if (total > (1ull << 28)) {
		instances = std::max<uint32_t>(static_cast<uint32_t>((1ull << 28) / vertices), 1u);
		LogClamp("draw vertices x instances", total, instances);
	}
	return true;
}

bool ClampDispatch(uint32_t& x, uint32_t& y, uint32_t& z) noexcept {
	if (x == 0 || y == 0 || z == 0) return false;
	x = ClampCount("dispatch x", x, g_limits.max_dispatch_axis);
	y = ClampCount("dispatch y", y, g_limits.max_dispatch_axis);
	z = ClampCount("dispatch z", z, g_limits.max_dispatch_axis);
	while (uint64_t {x} * y * z > g_limits.max_dispatch_total) {
		uint32_t& largest = z >= y && z >= x ? z : (y >= x ? y : x);
		LogClamp("dispatch total", uint64_t {x} * y * z, largest / 2);
		largest = std::max(largest / 2, 1u);
	}
	return true;
}

bool IndexRangeOk(uint64_t first, uint64_t count, uint64_t index_size, uint64_t buffer_bytes) noexcept {
	if (index_size == 0 || count == 0) return false;
	if (first > buffer_bytes / index_size || count > buffer_bytes / index_size - first) {
		LogClamp("index range (draw dropped)", first + count, static_cast<uint32_t>(std::min<uint64_t>(buffer_bytes / index_size, UINT32_MAX)));
		return false;
	}
	return true;
}

bool AddWork(uint64_t units) noexcept {
	const auto total = g_work.fetch_add(units, std::memory_order_relaxed) + units;
	if (total >= S().work_limit) {
		g_splits.fetch_add(1, std::memory_order_relaxed);
		return true;
	}
	return false;
}
void ResetWork() noexcept { g_work.store(0, std::memory_order_relaxed); }

bool MaySubmit() noexcept { return !g_stopped.load(std::memory_order_relaxed); }

bool AwaitRecovery() noexcept {
	auto&      s     = S();
	const auto start = NowNs();
	while (g_stopped.load(std::memory_order_acquire)) {
		{
			std::lock_guard lock(s.mutex);
			if (!s.stalled || s.exiting) return !g_stopped.load();
			// The watchdog ends the process before this; not when it has no thread (tests).
			if (NowNs() - start > s.exit_ns + 1000 * Ms) return false;
		}
		usleep(2000);
	}
	return true;
}

void NoteShader(uint64_t guest_hash) noexcept {
	// Twice a draw: no lock when there is no guard.
	if (guest_hash == 0 || !g_on.load(std::memory_order_relaxed)) return;
	auto&           s = S();
	std::lock_guard lock(s.mutex);
	if (std::ranges::find(s.open_shaders, guest_hash) == s.open_shaders.end()) s.open_shaders.push_back(guest_hash);
}

bool Denied(uint64_t guest_hash) noexcept {
	auto&           s = S();
	std::lock_guard lock(s.mutex);
	return guest_hash != 0 && std::ranges::find(s.learned, guest_hash) != s.learned.end();
}

void SetVersionTag(const char* tag) noexcept {
	auto&           s = S();
	std::lock_guard lock(s.mutex);
	s.version_override = SanitizeTag(tag);
}

bool MemoryOk() noexcept {
	auto& s = S();
	if (s.device == nil || s.mem_limit == 0) return true;
	return s.device.currentAllocatedSize <= s.mem_limit;
}

Stats GetStats() noexcept {
	auto&           s = S();
	std::lock_guard lock(s.mutex);
	Stats           out = s.stats;
	out.clamps          = g_clamps.load();
	out.splits          = g_splits.load();
	out.open_shaders    = s.open_shaders.size();
	out.stopped         = g_stopped.load();
	return out;
}

bool Fatal(const char* why) noexcept {
	auto&            s = S();
	std::unique_lock lock(s.mutex);
	if (!s.enabled || s.exiting) return s.exiting;
	if (s.fault_ns != 0) { // an error is being reported already
		FinishFaults(s, lock, NowNs());
		return true;
	}
	s.exiting = true;
	g_leaving.store(true);
	g_stopped.store(true);
	const auto now   = NowNs();
	const auto since = s.in_flight.empty() ? now : std::max(s.last_progress_ns, s.in_flight.begin()->second.commit_ns);
	const auto words = Report(s, why, now > since ? (now - since) / Ms : 0);
	lock.unlock();
	Leave(s, Why::Reason::GpuStall, words);
	return true;
}

bool Leaving() noexcept { return g_leaving.load(std::memory_order_relaxed); }

void SetExitForTest(ExitFn fn) noexcept { g_exit.store(fn); }
void StepForTest(uint64_t now_ns) noexcept { Step(now_ns); }
uint64_t NoteCommitForTest(uint64_t now_ns) noexcept { return Commit(now_ns); }
uint64_t NoteSideCommitForTest(uint64_t now_ns) noexcept { return Commit(now_ns, true); }
void NoteCompleteForTest(uint64_t id, uint64_t now_ns, int error_code) noexcept {
	if (error_code == 0) {
		Complete(id, now_ns);
		return;
	}
	const bool oom = error_code == static_cast<int>(MTLCommandBufferErrorOutOfMemory);
	if (Failed(id, now_ns, error_code, oom, false, "error", {}, "test") == 2) Complete(id, now_ns);
}
int NoteErrorForTest(uint64_t id, uint64_t now_ns, int code, const char* description, const char* encoder, int encoder_state) noexcept {
	const std::string text = description != nullptr ? description : "";
	std::vector<std::pair<std::string, int>> encoders;
	if (encoder != nullptr) encoders.emplace_back(encoder, encoder_state);
	const bool oom     = code == static_cast<int>(MTLCommandBufferErrorOutOfMemory);
	const int  verdict = Failed(id, now_ns, code, oom, IsVictim(text), text, std::move(encoders), "test");
	if (verdict == 2) Complete(id, now_ns);
	return verdict - 1;
}
void SetFamilyForTest(int family) noexcept { S().family = family; } // (before ResetForTest)
void SetWallTimeForTest(int64_t now_s) noexcept { g_wall_time_override.store(now_s, std::memory_order_relaxed); }
uint32_t StrikesForTest(uint64_t guest_hash) noexcept {
	auto&           s = S();
	std::lock_guard lock(s.mutex);
	const auto      it = s.strikes.find(guest_hash);
	return it != s.strikes.end() ? it->second : 0;
}
uint64_t NoteLabelledCommitForTest(uint64_t now_ns, const char* label) noexcept { return Commit(now_ns, true, nullptr, label); }
void ResetForTest(const char* dir) noexcept {
	auto& s = S();
	{
		std::lock_guard lock(s.mutex);
		s.in_flight.clear();
		s.faults.clear();
		s.fault_ns = 0;
		s.stalled = false;
		s.open_shaders.clear();
		s.next_id = 1;
		s.last_progress_ns = s.last_step_ns = s.oom_window_ns = 0;
		s.oom_in_window = 0;
		s.exiting = false;
		s.stalled = false;
		s.stats   = {};
		Setup(dir);
	}
	g_stopped.store(false);
	g_leaving.store(false);
	g_longest.store(0);
	g_work.store(0);
	g_clamps.store(0);
	g_splits.store(0);
}

void Init(id<MTLDevice> device) {
	auto& s = S();
	{
		std::lock_guard lock(s.mutex);
		s.family = AppleFamily(device);
		Setup(nullptr);
		s.device = device;
		Why::Forget(Why::Path([](const char* name) { return std::getenv(name); }, s.dir)); // an earlier process's
		if (EnvI("NPS5_PSM_GUARD_THREAD", 1) == 0) s.fault_wait_ns = 0; // it is the thread that ends the wait
		const auto pct = static_cast<uint64_t>(std::clamp<int64_t>(EnvI("NPS5_PSM_GUARD_MEM_PCT", 80), 10, 95));
		s.mem_limit    = device != nil ? device.recommendedMaxWorkingSetSize / 100 * pct : 0;
		std::fprintf(stderr,
		             "[psm] guard: %s, stop %llu ms, exit %llu ms (GPU family %d%s), device memory limit %llu MiB, learned deny %zu, dir %s\n",
		             s.enabled ? "on" : "OFF", static_cast<unsigned long long>(s.stop_ns / Ms),
		             static_cast<unsigned long long>(s.exit_ns / Ms), s.family,
		             StallLimitsProven(s.family) ? "" : ", NOT proven sooner than the system's own limit here", static_cast<unsigned long long>(s.mem_limit >> 20),
		             s.learned.size(), s.dir.c_str());
	}
	if (!s.enabled || EnvI("NPS5_PSM_GUARD_THREAD", 1) == 0) return;
	static std::once_flag once;
	std::call_once(once, [] {
		std::thread([] {
			pthread_setname_np("psm guard");
			// Above the recording threads: the watchdog must run when the machine is busy.
			pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
			for (;;) {
				usleep(100 * 1000);
				Step(NowNs());
			}
		}).detach();
	});
}

// NPS5_PSM_GUARD_INJECT=fault:<n> | victim:<n> (tests on a box, never in a game run): the n-th frame buffer comes back as if
// Metal had failed it - at fault, or as the victim of another buffer's fault (< 0) - through every handler, so that the
// report and the deny entry can be seen written by the real library without hanging a GPU.
static int Inject() {
	static const int inject = [] {
		const char* v = std::getenv("NPS5_PSM_GUARD_INJECT");
		if (v == nullptr) return 0;
		if (std::strncmp(v, "fault:", 6) == 0) return std::max(std::atoi(v + 6), 0);
		if (std::strncmp(v, "victim:", 7) == 0) return -std::max(std::atoi(v + 7), 0);
		return 0;
	}();
	return inject;
}
static std::atomic<const void*> g_injected {nullptr};

bool Injected(id<MTLCommandBuffer> done) noexcept {
	const auto* key = g_injected.load(std::memory_order_relaxed);
	return key != nullptr && key == (__bridge const void*)done;
}

ErrorVerdict OnError(id<MTLCommandBuffer> done, const char* who) {
	if (!g_on.load(std::memory_order_relaxed)) return ErrorVerdict::NotGuarded;
	NSError*    error = done.error;
	std::string text  = error != nil && error.localizedDescription != nil ? error.localizedDescription.UTF8String : "status error";
	const int   code  = error != nil ? static_cast<int>(error.code) : -1;
	std::vector<std::pair<std::string, int>> encoders;
	NSArray<id<MTLCommandBufferEncoderInfo>>* infos = error.userInfo[MTLCommandBufferEncoderInfoErrorKey];
	for (id<MTLCommandBufferEncoderInfo> info in infos) {
		encoders.emplace_back(info.label != nil ? info.label.UTF8String : "", static_cast<int>(info.errorState));
	}
	if (error == nil && Injected(done)) {
		text = Inject() < 0 ? "INJECTED: Discarded (victim of GPU error/recovery) (kIOGPUCommandBufferCallbackErrorInnocentVictim)"
		                    : "INJECTED: Caused GPU Timeout Error (kIOGPUCommandBufferCallbackErrorTimeout)";
		encoders.emplace_back("injected encoder", Inject() < 0 ? 2 : 4);
	}
	uint64_t id = 0;
	{
		auto&           s = S();
		std::lock_guard lock(s.mutex);
		for (const auto& [flight_id, flight]: s.in_flight) {
			if (flight.key == (__bridge const void*)done) id = flight_id;
		}
	}
	const int verdict = Failed(id, NowNs(), code, error != nil && error.code == MTLCommandBufferErrorOutOfMemory, IsVictim(text), text,
	                           std::move(encoders), who);
	return static_cast<ErrorVerdict>(verdict - 1);
}

bool Watch(id<MTLCommandBuffer> cb, bool side, const char* label) {
	if (!side) ResetWork();
	if (!MaySubmit()) return false;
	const auto flight = Commit(NowNs(), side, (__bridge const void*)cb, label);
	static std::atomic<int> frames {0};
	if (Inject() != 0 && !side && frames.fetch_add(1) + 1 == std::abs(Inject())) g_injected.store((__bridge const void*)cb);
	[cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
		const bool error = done.status == MTLCommandBufferStatusError || done.error != nil || Injected(done);
		// The handlers before this one (psm_sync, psm_device) bring an error through the same door: once a buffer.
		if (error && OnError(done, "guard") == ErrorVerdict::Fatal) return; // it stays in flight for the report
		Complete(flight, NowNs());
	}];
	return true;
}

} // namespace Libs::Graphics::Psm::Guard
