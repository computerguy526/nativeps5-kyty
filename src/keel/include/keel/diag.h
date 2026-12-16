// SPDX-License-Identifier: GPL-2.0-only
// Keel diagnostics (design 4.1 G): exit reasons, live switches, the hang watchdog's decision model and monitor, the flight
// recorder and the statistics lines, in one module with no Kyty includes (POSIX and the standard library).
//
// What is ported and what is not (the module is switched with KEEL_DIAG=0|1, default 0 = Kyty's code):
//   exit reasons   whole (codes 86/88/89 and the file format v1 are unchanged)
//   live switches  whole: the file format, staging, the application line and the unknown/error lines, text unchanged.
//                  Not bridged: Kyty's Live::Switch objects stay on Kyty's registry until the call sites move.
//   watchdog       the stall detector (same decision model), the monitor loop, the report file names; the report body is
//                  the counters plus whatever the caller's snapshot hook adds (thread scopes live with the renderer).
//   flight rec.    rings, record layout, file format KYFLREC1 v2, modes, dump names, the 1 Hz-free core; not ported: the
//                  signal handlers, the monitor thread and the image table (they need the process, not the module).
//   stats lines    the [mem] and [slowframe] lines with their text, and a registry the other lines plug into.
#ifndef KEEL_DIAG_H_
#define KEEL_DIAG_H_

#include "keel/cfg.h"
#include "keel/flightrec_events.h"
#include "keel/threads.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fcntl.h>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace Keel::Diag {

// ---------------------------------------------------------------------------------------------------------------------
// Hooks: the clock and the log the module uses. Defaults: steady clock, stderr.
struct Hooks {
	uint64_t (*now_ns)()                   = nullptr;
	void (*log)(const std::string& line)  = nullptr; // line ends with its own newline
};
void               SetHooks(const Hooks& hooks);
[[nodiscard]] uint64_t NowNs();
void               Log(const std::string& line);

// ---------------------------------------------------------------------------------------------------------------------
// Exit reasons: an exit code and one line in a file (hybrid/exitReason.h, same text).
//   v1 <reason> <code> <pid> <seconds since 1970> <what happened, in words>
namespace ExitReason {

enum class Reason { GpuStall, GpuError, GpuMemory, MemoryLimit };

[[nodiscard]] constexpr int Code(Reason reason) {
	switch (reason) {
		case Reason::GpuStall: return 88;
		case Reason::GpuError: return 89;
		case Reason::GpuMemory:
		case Reason::MemoryLimit: break;
	}
	return 86; // what the launcher and its documents have always called the memory limit
}

[[nodiscard]] constexpr const char* Name(Reason reason) {
	switch (reason) {
		case Reason::GpuStall: return "gpu-stall";
		case Reason::GpuError: return "gpu-error";
		case Reason::GpuMemory: return "gpu-memory";
		case Reason::MemoryLimit: break;
	}
	return "memory-limit";
}

[[nodiscard]] inline std::string Line(Reason reason, long pid, long long seconds, const std::string& words) {
	constexpr size_t Most = 300;
	char             head[96];
	std::snprintf(head, sizeof(head), "v1 %s %d %ld %lld ", Name(reason), Code(reason), pid, seconds);
	std::string line = head;
	for (const char c: words) {
		if (line.size() >= Most) {
			break;
		}
		const auto u = static_cast<unsigned char>(c);
		line += u < 0x20 || u == 0x7f ? ' ' : c;
	}
	return line + "\n";
}

template <typename Get>
[[nodiscard]] std::string GuardDir(Get&& get) {
	for (const char* name: {"NPS5_PSM_GUARD_DIR", "NPS5_PSM_CACHE_DIR"}) {
		if (const char* dir = get(name); dir != nullptr && *dir != 0) {
			return dir;
		}
	}
	const char* home = get("HOME");
	return home != nullptr && *home != 0 ? std::string(home) + "/.nps5/psm" : std::string();
}

// NPS5_EXIT_REASON=<path> ("0": none); not set: <dir>/psm_exit.reason (dir empty: no file).
template <typename Get>
[[nodiscard]] std::string Path(Get&& get, const std::string& dir) {
	if (const char* path = get("NPS5_EXIT_REASON"); path != nullptr && *path != 0) {
		return path[0] == '0' && path[1] == 0 ? std::string() : std::string(path);
	}
	return dir.empty() ? std::string() : dir + "/psm_exit.reason";
}

inline bool Write(const std::string& path, const std::string& line) {
	if (path.empty()) {
		return false;
	}
	if (const auto slash = path.rfind('/'); slash != std::string::npos && slash != 0) {
		(void)::mkdir(path.substr(0, slash).c_str(), 0755);
	}
	const std::string next = path + ".new";
	const int         fd   = ::open(next.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
	if (fd < 0) {
		return false;
	}
	size_t done = 0;
	while (done < line.size()) {
		const auto n = ::write(fd, line.data() + done, line.size() - done);
		if (n <= 0) {
			break;
		}
		done += static_cast<size_t>(n);
	}
	const bool whole = ::close(fd) == 0 && done == line.size();
	return whole && ::rename(next.c_str(), path.c_str()) == 0;
}

// Right before the process leaves with Code(reason).
inline bool Say(Reason reason, const std::string& words, const std::string& path) {
	return Write(path, Line(reason, static_cast<long>(::getpid()), static_cast<long long>(::time(nullptr)), words));
}

// At the start: what an earlier process said is not this one's.
inline void Forget(const std::string& path) {
	if (!path.empty()) {
		(void)::unlink(path.c_str());
	}
}

// What a reader of the file gets back (tests and tools). False: not a v1 line.
struct Parsed {
	std::string reason;
	int         code = 0;
	long        pid  = 0;
	long long   seconds = 0;
	std::string words;
};
[[nodiscard]] bool Parse(const std::string& text, Parsed& out);

} // namespace ExitReason

// ---------------------------------------------------------------------------------------------------------------------
// Live switches (common/liveSwitch.h): KYTY_* flags that change while the game runs; KYTY_LIVE_FILE=<path>.
// The file format, the staging and the log lines are Kyty's, word for word; see that header for the contract.
namespace Live {

using Parser   = int64_t (*)(const char* value); // nullptr: unset or empty
using OnChange = void (*)(int64_t previous, int64_t value);

class Switch {
public:
	Switch(const char* name, Parser parse, OnChange on_change = nullptr) noexcept;
	Switch(const Switch&)            = delete;
	Switch& operator=(const Switch&) = delete;

	[[nodiscard]] int64_t     Get() const noexcept { return m_value.load(std::memory_order_relaxed); }
	[[nodiscard]] bool        On() const noexcept { return Get() != 0; }
	[[nodiscard]] const char* Name() const noexcept { return m_name; }

private:
	friend struct Registry;
	friend bool ReloadFromEnvironment(const char* name);
	const char*          m_name;
	Parser               m_parse;
	OnChange             m_on_change;
	std::atomic<int64_t> m_value {0};
	Switch*              m_next = nullptr;
};

bool    ReloadFromEnvironment(const char* name);
int64_t ParseDefaultOn(const char* value);  // 0 only for "0"
int64_t ParseDefaultOff(const char* value); // 1 for anything but "0"; unset: 0

void Start();     // starts the poll thread when KYTY_LIVE_FILE is set (once)
void OnCpFlip();  // the command processor's safe point at every guest flip
void CpSliceBegin() noexcept;
void CpSliceEnd() noexcept;
[[nodiscard]] bool Enabled() noexcept;

struct GpuTotals {
	uint64_t busy_ns = 0, idle_ns = 0, starved_ns = 0, cmdbufs = 0;
};
struct CpIdleTotals {
	uint64_t tsc = 0, nowork = 0, empty = 0, blocked = 0, fence = 0, starved = 0;
};
void SetGpuTotalsProvider(GpuTotals (*provider)()) noexcept;
void SetCpIdleProvider(CpIdleTotals (*provider)()) noexcept;
void SetExtraLinesProvider(std::string (*provider)(uint64_t seq)) noexcept;
void SetLineSuffixProvider(std::string (*provider)()) noexcept;

enum class TestCounter : uint32_t { DrawIndexOps, SuspendPoints, AgcSubmits, Count };
void CountTest(TestCounter counter) noexcept;
void CountTestSingleWriter(TestCounter counter) noexcept;
void TestSpinNs(int64_t ns) noexcept;

namespace Testing {
void StageText(std::string_view text);
[[nodiscard]] bool     HasStaged() noexcept;
[[nodiscard]] uint64_t CpFlips() noexcept;
// Forgets the applied values and counters (tests that register their switches again). Switches stay registered.
void Reset();
} // namespace Testing

} // namespace Live

// ---------------------------------------------------------------------------------------------------------------------
// Hang watchdog (common/hangWatchdog.h). The decision model is the same; the monitor takes its counters from a provider.
namespace Watchdog {

struct StallDetector {
	uint64_t flips = 0, submissions = 0, idle_since_ms = 0;
	bool     armed = false, fired = false;
	bool     flips_only = false; // KYTY_HANG_WATCHDOG_TRIGGER=flips
	bool     rearm      = false; // KYTY_HANG_WATCHDOG_REPORTS > 1: fire again after progress
	bool     Poll(uint64_t now_ms, uint64_t new_flips, uint64_t new_submissions, uint64_t timeout_ms);
};

// KYTY_HANG_WATCHDOG: "0" off, "auto" only where the caller decides (a GPU family), anything else or unset on.
enum class Mode { Off, On, Auto };
[[nodiscard]] Mode ParseMode(const char* value);

enum class Trigger { Stopped, Flips, Periodic }; // KYTY_HANG_WATCHDOG_TRIGGER: (default) | flips | periodic
struct Config {
	uint64_t    timeout_ms = 5000; // KYTY_HANG_WATCHDOG_MS, 1000..600000
	uint32_t    max_reports = 1;   // KYTY_HANG_WATCHDOG_REPORTS, 1..16
	Trigger     trigger = Trigger::Stopped;
	std::string directory;         // KYTY_HANG_TRACE_DIR, else the caller's
};
[[nodiscard]] Config ConfigFromEnvironment(const std::string& default_directory, const char* (*get)(const char*) = nullptr);

struct Progress {
	uint64_t flips = 0, submissions = 0;
};
struct Report {
	uint32_t number = 1; // 1-based
	uint64_t flips = 0, submissions = 0, idle_ms = 0, timeout_ms = 0;
	std::string path;    // where it was written ("" when it could not be)
};

// The report file: watchdog.txt, then watchdog-2.txt ... (the first keeps its old name). Returns the path or "".
[[nodiscard]] std::string ReportPath(const std::string& directory, uint32_t number);
[[nodiscard]] std::string ReportText(const Report& report, const std::string& extra);
bool                      WriteReport(const Report& report, const std::string& extra);

// The default counters: guest flips and renderer submissions, bumped by the code that does them (relaxed).
void NoteFlip() noexcept;
void NoteSubmission() noexcept;
[[nodiscard]] Progress CurrentProgress() noexcept;

// The monitor. Step() is the whole decision for one poll (tests call it with a fake clock); Start() runs it once a second.
class Monitor {
public:
	Monitor(Config config, Progress (*progress)() = nullptr, std::string (*snapshot)() = nullptr,
	        void (*on_report)(const Report&) = nullptr);
	~Monitor();
	Monitor(const Monitor&)            = delete;
	Monitor& operator=(const Monitor&) = delete;

	// True: a report was written at this poll.
	bool Step(uint64_t now_ms);
	void Start();
	void Stop();
	[[nodiscard]] uint32_t Reports() const noexcept { return m_reports.load(std::memory_order_relaxed); }

private:
	Config                    m_config;
	Progress (*m_progress)();
	std::string (*m_snapshot)();
	void (*m_on_report)(const Report&);
	StallDetector             m_detector;
	uint64_t                  m_last_periodic_ms = 0;
	std::atomic<uint32_t>     m_reports {0};
	std::atomic<bool>         m_stop {false};
	void*                     m_thread = nullptr;
};

} // namespace Watchdog

// ---------------------------------------------------------------------------------------------------------------------
// Flight recorder (common/flightRec.h): compiled into every build, default OFF for users (KYTY_FLIGHTREC unset or 0),
// on in local runs by their environment. One Recorder per process in practice; tests make their own.
namespace FlightRec {


struct Record {
	uint64_t t;
	uint32_t flip;
	uint16_t ev;
	uint8_t  tid;
	uint8_t  flags;
	uint64_t a[4];
};
static_assert(sizeof(Record) == 48);

struct Options {
	int         level = 0;            // 0 off, 1 light, 2 verbose
	uint64_t    records = 1u << 14;   // per ring, power of two
	uint64_t    window_ns = 12'000'000'000ull; // a dump holds the last window (0 = everything)
	std::string dir = "./flightrec";
	std::string tag;                  // file stem; empty: flightrec_<pid>
	uint32_t    max_dumps = 12;
	uint32_t    max_rings = 16;
	bool        announce = true; // a one-line "[flightrec] wrote <path> (<why>, flip N)" on stderr, as Kyty's recorder prints
};
// KYTY_FLIGHTREC=0|1|2 and KYTY_FLIGHTREC_{N,DIR,TAG,WINDOW_S,MAXDUMPS}, with Kyty's defaults for each level.
[[nodiscard]] Options OptionsFromEnvironment(const char* (*get)(const char*) = nullptr);

constexpr uint64_t Bit(Ev e) noexcept { return 1ull << static_cast<unsigned>(e); }
// Events that fire per draw / per binding: counted only in light mode.
constexpr uint64_t kHighRateMask = Bit(EvDraw) | Bit(EvDispatch) | Bit(EvBind) | Bit(EvBindState) | Bit(EvTarget) |
                                   Bit(EvTexture) | Bit(EvUpload) | Bit(EvSyncSkip) | Bit(EvBindResult) |
                                   Bit(EvSnapRead) | Bit(EvTexUpload) | Bit(EvPsmEncoder) | Bit(EvPsmFill) | Bit(EvPsmTake);

class Recorder {
public:
	explicit Recorder(const Options& options);
	~Recorder();
	Recorder(const Recorder&)            = delete;
	Recorder& operator=(const Recorder&) = delete;

	[[nodiscard]] bool On() const noexcept { return m_level != 0; }
	[[nodiscard]] bool Verbose() const noexcept { return m_level >= 2; }
	// Records on the calling thread's ring (no-op when off; high-rate events are only counted in light mode).
	void Rec(uint16_t ev, uint64_t a0 = 0, uint64_t a1 = 0, uint64_t a2 = 0, uint64_t a3 = 0, uint8_t flags = 0) noexcept;
	// Any context, including a signal handler: the shared ring (atomic slot claim).
	void RecShared(uint16_t ev, uint64_t a0 = 0, uint64_t a1 = 0, uint64_t a2 = 0, uint64_t a3 = 0) noexcept;
	void NoteFlip(uint64_t video_out = 0, uint64_t buffer = 0, uint64_t arg = 0) noexcept;
	void NotePresent() noexcept;
	[[nodiscard]] uint32_t Flip() const noexcept { return m_flip.load(std::memory_order_relaxed); }
	[[nodiscard]] uint32_t Count(Ev ev) const noexcept { return m_count[static_cast<unsigned>(ev) & 63u].load(std::memory_order_relaxed); }
	// Writes <dir>/<tag>.<n>.<why>.flightrec; returns the path, "" when over max_dumps or unwritable. why: [a-z0-9_] tag.
	std::string Dump(const char* why, int sig = 0) noexcept;
	// The same without allocation or locks: safe in a signal handler. path (cap bytes) receives the file name; false: none written.
	bool DumpSafe(const char* why, int sig, char* path, size_t cap) noexcept;
	// Dump kinds Kyty has: the self memory limit exit (code 86) and a fatal fault nobody resolved. Both dump synchronously.
	void BeforeMemoryLimitExit() noexcept { char p[512]; (void)DumpSafe("memlimit", 0, p, sizeof(p)); }
	void OnUnresolvedFault(int sig) noexcept { char p[512]; (void)DumpSafe(sig == 10 ? "sigbus" : "sigsegv", sig, p, sizeof(p)); }

	// Image table (base + basename of every loaded image, so frame addresses can be named); not signal safe: call it from a
	// helper thread or at start-up. The dump carries the last table.
	void               RefreshImages() noexcept;
	[[nodiscard]] uint32_t ImageCount() const noexcept { return m_image_n.load(std::memory_order_acquire); }

	// Main-thread run-loop heartbeat (once per window-loop step) and the present path's wall-clock frame time; the Monitor reads them.
	void Heartbeat() noexcept;
	void NoteFrameTime(uint32_t frame_ms) noexcept;
	[[nodiscard]] const Options& Opts() const noexcept { return m_opt; }

private:
	friend class Monitor;
	struct Ring;
	struct Image {
		uint64_t base;
		char     name[56];
	};
	static constexpr uint32_t kMaxImages = 256;
	Ring* NewRing(bool shared) noexcept;
	Options                 m_opt;
	int                     m_level;
	std::atomic<uint32_t>   m_flip {0}, m_present {0}, m_dumps {0}, m_ring_count {0}, m_image_n {0}, m_busy {0};
	std::atomic<uint32_t>   m_count[64] {};
	std::atomic<uint64_t>   m_present_t {0}, m_hb_t {0};
	std::atomic<uint32_t>   m_main_port {0}, m_frame_ms_max {0};
	std::vector<Ring*>      m_rings;
	Ring*                   m_shared = nullptr;
	Image                   m_images[kMaxImages] {};
	uint64_t                m_id;
};

// Process-wide memory numbers (task_info, vm.swapusage, getrusage: the same numbers as KYTY_MEMLOG's [mem] line).
struct MemSample {
	uint64_t footprint = 0, resident = 0, compressed = 0, swap_used = 0; // bytes
	uint64_t majflt = 0, minflt = 0;
};
void ReadMem(MemSample& out) noexcept;
// A host-provided extra 1 Hz sample (direct memory etc., MB): called from the monitor.
struct MemExtra {
	uint64_t direct_alloc_mb = 0, direct_mapped_mb = 0, flexible_mb = 0, value = 0;
};
void SetMemExtraProvider(void (*fn)(MemExtra&)) noexcept;

// Signal handlers: SIGABRT, SIGTERM (dump, then the previous disposition), SIGUSR2 (the driver's GPU watchdog) and SIGINFO
// (`kill -INFO <pid>`; SIGUSR1 stays the guest-signal transport): each dumps through DumpSafe and chains to what was installed
// before. One recorder is active at a time. Returns false when the recorder is off.
bool InstallHandlers(Recorder& recorder);
void RemoveHandlers();

// The monitor (Kyty's flightRec monitor thread): 1 Hz EvMem / EvMemExtra / EvCounters samples, and dumps for a frame over 2 s,
// a present gap over 2 s and over 10 s, and a main-thread heartbeat gap over 2 s (with the thread's backtrace). Step() is one poll
// at a given time, for tests; Start() runs it every 100 ms on a utility thread.
class Monitor {
public:
	explicit Monitor(Recorder& recorder);
	~Monitor();
	Monitor(const Monitor&)            = delete;
	Monitor& operator=(const Monitor&) = delete;
	// now_ticks: the recorder's clock (mach ticks). Returns how many dumps this poll wrote.
	uint32_t Step(uint64_t now_ticks);
	void     Start();
	void     Stop();
	[[nodiscard]] static uint64_t NowTicks() noexcept;
	[[nodiscard]] static uint64_t NsToTicks(uint64_t ns) noexcept;

private:
	Recorder&     m_rec;
	uint64_t      m_last_sample = 0;
	uint64_t      m_prev_counts[64] {};
	bool          m_gap2 = false, m_gap10 = false, m_hang = false;
	void*         m_thread = nullptr;
	std::atomic<bool> m_stop {false};
};

// File layout (decode.py): FileHeader, per ring RingHeader + `count` records oldest first + u64 head after the copy.
struct FileHeader {
	char     magic[8]; // "KYFLREC1"
	uint32_t version, record_size, rings;
	int32_t  sig, pid;
	uint32_t flip, present, tb_numer, tb_denom, dump;
	uint64_t t_dump;
	char     why[32];
	uint64_t window_ns;
	uint32_t images, level;
};
struct RingHeader {
	uint32_t index, shared;
	uint64_t os_tid, capacity, head, count;
	char     name[32];
};

} // namespace FlightRec

// ---------------------------------------------------------------------------------------------------------------------
// Statistics lines: tools parse their text, so it is fixed here and tested byte for byte.
namespace Stats {

struct MemLine {
	double   footprint_mb = 0, resident_mb = 0, compressed_mb = 0, swap_used_mb = 0;
	double   direct_total_mb = 0, direct_alloc_mb = 0, direct_mapped_mb = 0, flex_used_mb = 0;
	long     majflt = 0, minflt = 0;
	uint32_t frame_ms = 0;
};
// "[mem] footprint 100 MB resident ... frame_ms 16\n"
[[nodiscard]] std::string FormatMem(const MemLine& m);
// "[slowframe] 612 ms majflt +0 minflt +123\n"
[[nodiscard]] std::string FormatSlowFrame(uint32_t ms, long major_delta, long minor_delta);

// A named provider: Emit() asks every provider for its text and logs the non-empty ones, in registration order.
using Provider = std::string (*)();
void AddProvider(const char* name, Provider provider);
size_t Emit(void (*log)(const std::string& line));
void ClearProviders();

} // namespace Stats

// ---------------------------------------------------------------------------------------------------------------------
// Shadow mode (design 3.2): KEEL_<X>=2 runs both implementations, uses Kyty's result and counts differences. Every workstream
// reports through this one formatter; keel_gate.py reads the line (the last one per subsystem wins):
//   [keel-shadow] <subsystem>: <N> compared, <M> mismatches
namespace Shadow {

// KEEL_<X> value: 0 = Kyty's code, 1 = Keel's, 2 = shadow. Anything unreadable or out of range is 0 (the safe side).
[[nodiscard]] int ParseMode(const char* text);
// KEEL_<NAME> from the environment (get: null = std::getenv); name is the word, for example "KEEL_AGC".
[[nodiscard]] int ModeOf(const char* word, const char* (*get)(const char*) = nullptr);

[[nodiscard]] std::string Line(std::string_view subsystem, uint64_t compared, uint64_t mismatches);
struct Parsed {
	std::string subsystem;
	uint64_t    compared = 0, mismatches = 0;
};
[[nodiscard]] bool Parse(std::string_view line, Parsed& out);

// A subsystem's counter. Thread safe. The first `kShown` mismatches are logged with their detail, the rest only counted.
class Tally {
public:
	static constexpr uint32_t kShown = 8;
	explicit Tally(std::string subsystem): m_subsystem(std::move(subsystem)) {}
	void Match() noexcept { m_matches.fetch_add(1, std::memory_order_relaxed); }
	// detail: one line of words, for example "word 12 differs: 0x1 vs 0x2".
	void Mismatch(const std::string& detail);
	// Both counted: equal -> Match, else Mismatch(detail()).
	template <typename Detail>
	void Compare(bool equal, Detail&& detail) {
		if (equal) Match(); else Mismatch(detail());
	}
	[[nodiscard]] uint64_t Matches() const noexcept { return m_matches.load(std::memory_order_relaxed); }
	[[nodiscard]] uint64_t Mismatches() const noexcept { return m_mismatches.load(std::memory_order_relaxed); }
	[[nodiscard]] std::string Line() const { return Shadow::Line(m_subsystem, Matches() + Mismatches(), Mismatches()); }
	void Emit() const { Log(Line()); }

private:
	std::string           m_subsystem;
	std::atomic<uint64_t> m_matches {0}, m_mismatches {0};
};

} // namespace Shadow

// ---------------------------------------------------------------------------------------------------------------------
// The switch: KEEL_DIAG=0|1|2 (0 Kyty's diagnostics, 1 Keel's, 2 shadow). The library's start-up calls Init(mode) once and
// Shutdown() at exit; Kyty's call sites stay in place until the mode is 1 on every title.
//   0  nothing runs here.
//   1  Keel's recorder (when KYTY_FLIGHTREC says so), signal handlers, monitor, watchdog monitor and live-switch poll run; the
//      exit reason is written by SayExit().
//   2  shadow: nothing of ours acts; SayExit() builds the line the way Keel would and compares it with the line Kyty wrote
//      (CompareExit), and the tally "diag" is reported at Shutdown().
namespace Runtime {

struct InitOptions {
	int         mode = 0;
	std::string watchdog_dir; // default directory of the watchdog report
	const char* (*get)(const char*) = nullptr;
};
// Returns the mode that is in effect (an unreadable KEEL_DIAG is 0). Idempotent: a second call changes nothing.
int  Init(const InitOptions& options);
int  Mode();
void Shutdown(); // stops threads, removes handlers, emits the shadow line in mode 2
[[nodiscard]] FlightRec::Recorder* Recorder();           // null unless mode 1 and the recorder is on
[[nodiscard]] Watchdog::Monitor*   WatchdogMonitor();    // null unless mode 1 and KYTY_HANG_WATCHDOG is not 0/auto
// Mode 1: writes the exit-reason file (path from NPS5_EXIT_REASON / the guard dir) and returns true when written.
// Mode 2: compares Keel's line for the reason with kyty_line (the line Kyty wrote, "" = none) and counts the result; false.
bool SayExit(ExitReason::Reason reason, const std::string& words, const std::string& path, const std::string& kyty_line = {});
// The shadow tally of mode 2 (null in the other modes).
[[nodiscard]] Shadow::Tally* DiagTally();
// Compares a line Keel built with the one Kyty built, ignoring the pid and time fields of the exit line (fields 3 and 4).
[[nodiscard]] bool SameExitLine(const std::string& a, const std::string& b);

} // namespace Runtime

} // namespace Keel::Diag

#endif // KEEL_DIAG_H_
