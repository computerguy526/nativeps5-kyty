// psmetal guard (see psm_guard.h). Self-contained: Metal + libc/libc++ only.
#include "graphics/psm/psm_guard.h"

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

constexpr uint64_t Ms = 1000000ull;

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
};

struct State {
	std::mutex                 mutex;
	std::map<uint64_t, Flight> in_flight;   // id -> buffer (ids ascend with commit order)
	std::vector<uint64_t>      open_shaders; // of the buffer being recorded
	std::vector<uint64_t>      learned;
	uint64_t                   next_id          = 1;
	uint64_t                   last_progress_ns = 0;
	uint64_t                   last_step_ns     = 0;
	uint64_t                   oom_window_ns = 0;
	uint32_t                   oom_in_window = 0;
	std::string                dir;
	id<MTLDevice>              device = nil;
	uint64_t                   mem_limit = 0;
	uint64_t stop_ns = 1500 * Ms, exit_ns = 3000 * Ms;
	uint64_t work_limit = 4000000000ull;
	bool     enabled = false, exiting = false; // inert until Init()/ResetForTest()
	bool     stalled = false;                  // g_stopped is because of a stall: it can end
	Stats    stats;
};
State& S() {
	static auto* s = new State;
	return *s;
}
std::atomic<bool>     g_stopped {false};
std::atomic<bool>     g_on {false}; // State::enabled, without the lock
std::atomic<uint64_t> g_work {0};
std::atomic<uint64_t> g_clamps {0}, g_splits {0};
std::atomic<ExitFn>   g_exit {nullptr};
Limits                g_limits;

void Leave(int code) {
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

// Caller holds the mutex. Appends the shaders of every in-flight buffer to the learned list and
// writes the report. Returns the number of shaders learned.
size_t Report(State& s, const char* why, uint64_t stall_ms) {
	std::vector<uint64_t> hashes;
	for (const auto& [id, flight]: s.in_flight) {
		// The oldest buffer is the one the GPU is on; the younger ones wait behind it.
		if (!hashes.empty()) break;
		hashes = flight.shaders;
	}
	// A stall with ONE shader in flight names the culprit; more than 8 would deny half a frame.
	const bool learn = !hashes.empty() && hashes.size() <= 8;
	char       line[256];
	std::string text;
	std::snprintf(line, sizeof(line), "[psm] guard: %s; stall %llu ms; in flight %zu; shaders of the oldest %zu%s\n",
	              why, static_cast<unsigned long long>(stall_ms), s.in_flight.size(), hashes.size(),
	              learn ? " (denied from the next start)" : "");
	text += line;
	for (const auto hash: hashes) {
		std::snprintf(line, sizeof(line), "[psm] guard:   shader %016llx\n", static_cast<unsigned long long>(hash));
		text += line;
	}
	WriteAll(2, text);
	if (!s.dir.empty()) {
		::mkdir(s.dir.c_str(), 0755);
		if (const int fd = ::open((s.dir + "/psm_guard.report").c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644); fd >= 0) {
			std::snprintf(line, sizeof(line), "--- pid %d uptime_ns %llu\n", getpid(),
			              static_cast<unsigned long long>(NowNs()));
			WriteAll(fd, line + text);
			::close(fd);
		}
		if (learn) {
			if (const int fd = ::open(DenyPath(s).c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644); fd >= 0) {
				std::string list;
				for (const auto hash: hashes) {
					std::snprintf(line, sizeof(line), "%016llx\n", static_cast<unsigned long long>(hash));
					list += line;
				}
				WriteAll(fd, list);
				::close(fd);
			}
			s.stats.learned += hashes.size();
			return hashes.size();
		}
	}
	return 0;
}

void Step(uint64_t now) {
	auto&            s = S();
	std::unique_lock lock(s.mutex);
	if (!s.enabled || s.exiting) return;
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
	if (stall >= s.stop_ns && !g_stopped.exchange(true)) {
		s.stalled       = true;
		s.stats.stopped = true;
		char line[160];
		std::snprintf(line, sizeof(line), "[psm] guard: no command buffer completed for %llu ms: submitting stopped\n",
		              static_cast<unsigned long long>(stall / Ms));
		WriteAll(2, line);
	}
	if (stall >= s.exit_ns) {
		s.exiting = true;
		Report(s, "GPU stall, leaving before the system's GPU timeout", stall / Ms);
		lock.unlock();
		Leave(88);
	}
}

void Complete(uint64_t id, uint64_t now, int error_code, bool oom) {
	auto&            s = S();
	std::unique_lock lock(s.mutex);
	s.stats.completed++;
	if (error_code != 0) {
		s.stats.errors++;
		bool fatal = true;
		if (oom) {
			// Momentary (wired memory short): the buffer's work is lost. 32 a minute as kk-safe.
			s.stats.oom++;
			if (now - s.oom_window_ns > 60000 * Ms) {
				s.oom_window_ns = now;
				s.oom_in_window = 0;
			}
			fatal = ++s.oom_in_window > 32;
		}
		if (fatal && s.enabled && !s.exiting) {
			s.exiting = true;
			g_stopped.store(true);
			s.stats.stopped = true;
			// The failed buffer is the culprit: report it as the oldest.
			const auto it = s.in_flight.find(id);
			if (it != s.in_flight.end() && it != s.in_flight.begin()) {
				Flight own = std::move(it->second);
				s.in_flight.erase(it);
				s.in_flight.erase(s.in_flight.begin(), s.in_flight.end());
				s.in_flight[id] = std::move(own);
			}
			char why[96];
			std::snprintf(why, sizeof(why), "command buffer error %d, stopping (no retry)", error_code);
			Report(s, why, 0);
			lock.unlock();
			Leave(86);
			return;
		}
	}
	s.in_flight.erase(id);
	s.last_progress_ns = now;
	if (s.stalled && !s.exiting) { // slow, not hung: it goes on (AwaitRecovery)
		s.stalled       = false;
		s.stats.stopped = false;
		s.stats.recovered++;
		g_stopped.store(false);
		WriteAll(2, "[psm] guard: the GPU goes on: submitting again\n");
	}
}

uint64_t Commit(uint64_t now, bool side = false) {
	auto&           s = S();
	std::lock_guard lock(s.mutex);
	const auto      id = s.next_id++;
	auto&           flight = s.in_flight[id];
	flight.commit_ns       = now;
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
	s.stop_ns = static_cast<uint64_t>(std::clamp<int64_t>(EnvI("NPS5_PSM_GUARD_STOP_MS", 1500), 200, 4000)) * Ms;
	// Never later than 5 s: the system's own timeout must not come first.
	s.exit_ns = static_cast<uint64_t>(std::clamp<int64_t>(EnvI("NPS5_PSM_GUARD_EXIT_MS", 3000), 400, 5000)) * Ms;
	s.exit_ns = std::max(s.exit_ns, s.stop_ns);
	s.work_limit = static_cast<uint64_t>(std::max<int64_t>(EnvI("NPS5_PSM_GUARD_WORK", 4000000000ll), 1000000));
	if (dir_override != nullptr) {
		s.dir = dir_override;
	} else if (const char* d = std::getenv("NPS5_PSM_GUARD_DIR"); d != nullptr && *d != 0) {
		s.dir = d;
	} else if (const char* c = std::getenv("NPS5_PSM_CACHE_DIR"); c != nullptr && *c != 0) {
		s.dir = c;
	} else if (const char* home = std::getenv("HOME"); home != nullptr) {
		s.dir = std::string(home) + "/.nps5/psm";
	}
	s.learned.clear();
	if (!s.dir.empty()) {
		if (FILE* in = std::fopen(DenyPath(s).c_str(), "r"); in != nullptr) {
			char line[64];
			while (std::fgets(line, sizeof(line), in) != nullptr) {
				char*      end  = nullptr;
				const auto hash = std::strtoull(line, &end, 16);
				if (end != line && hash != 0 && std::ranges::find(s.learned, hash) == s.learned.end()) {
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

void SetExitForTest(ExitFn fn) noexcept { g_exit.store(fn); }
void StepForTest(uint64_t now_ns) noexcept { Step(now_ns); }
uint64_t NoteCommitForTest(uint64_t now_ns) noexcept { return Commit(now_ns); }
uint64_t NoteSideCommitForTest(uint64_t now_ns) noexcept { return Commit(now_ns, true); }
void NoteCompleteForTest(uint64_t id, uint64_t now_ns, int error_code) noexcept {
	Complete(id, now_ns, error_code, error_code == static_cast<int>(MTLCommandBufferErrorOutOfMemory));
}
void ResetForTest(const char* dir) noexcept {
	auto& s = S();
	{
		std::lock_guard lock(s.mutex);
		s.in_flight.clear();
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
	g_work.store(0);
	g_clamps.store(0);
	g_splits.store(0);
}

void Init(id<MTLDevice> device) {
	auto& s = S();
	{
		std::lock_guard lock(s.mutex);
		Setup(nullptr);
		s.device = device;
		const auto pct = static_cast<uint64_t>(std::clamp<int64_t>(EnvI("NPS5_PSM_GUARD_MEM_PCT", 80), 10, 95));
		s.mem_limit    = device != nil ? device.recommendedMaxWorkingSetSize / 100 * pct : 0;
		std::fprintf(stderr,
		             "[psm] guard: %s, stop %llu ms, exit %llu ms, device memory limit %llu MiB, learned deny %zu, dir %s\n",
		             s.enabled ? "on" : "OFF", static_cast<unsigned long long>(s.stop_ns / Ms),
		             static_cast<unsigned long long>(s.exit_ns / Ms), static_cast<unsigned long long>(s.mem_limit >> 20),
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

bool Watch(id<MTLCommandBuffer> cb, bool side) {
	if (!side) ResetWork();
	if (!MaySubmit()) return false;
	const auto flight = Commit(NowNs(), side);
	[cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
		const bool error = done.status == MTLCommandBufferStatusError || done.error != nil;
		const int  code  = error ? (done.error != nil && done.error.code != 0 ? static_cast<int>(done.error.code) : -1) : 0;
		if (error) {
			std::fprintf(stderr, "[psm] guard: command buffer error: %s\n",
			             done.error != nil ? done.error.localizedDescription.UTF8String : "status error");
		}
		Complete(flight, NowNs(), code, error && done.error.code == MTLCommandBufferErrorOutOfMemory);
	}];
	return true;
}

} // namespace Libs::Graphics::Psm::Guard
