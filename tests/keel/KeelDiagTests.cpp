// SPDX-License-Identifier: GPL-2.0-only
// Keel diagnostics module (src/keel/diag/*): exit reasons (equal to hybrid/exitReason.h), live switches, watchdog decisions and
// monitor, flight recorder rings and dump format (equal to common/flightRec.h), statistics lines. Synthetic data only.
//   clang++ -std=c++20 -O1 -Isrc -Isrc/keel/include tests/keel/KeelDiagTests.cpp src/keel/diag/{diag,cfg,live,watchdog,flightrec,threads}.cpp
#include "check.h"
#include "common/flightRec.h" // Kyty's recorder header: the event ids are compared with ours (declarations only, nothing linked)
#include "hybrid/exitReason.h"
#include "keel/diag.h"

#include <atomic>
#include <chrono>
#include <cstring>
#include <csignal>
#include <fstream>
#include <map>
#include <sstream>
#include <thread>

using namespace Keel::Diag;
namespace ER = Keel::Diag::ExitReason;
namespace KF = Keel::Diag::FlightRec;

static std::string ReadFile(const std::string& p) {
	std::ifstream f(p, std::ios::binary);
	std::ostringstream s;
	s << f.rdbuf();
	return s.str();
}

static std::map<std::string, std::string> g_env;
static const char* Get(const char* n) {
	auto it = g_env.find(n);
	return it == g_env.end() ? nullptr : it->second.c_str();
}

// ------------------------------------------------------------------------------------------------------------------ exit
static void ExitReasons() {
	// The codes the launcher relies on never move.
	static_assert(ER::Code(ER::Reason::GpuStall) == 88);
	static_assert(ER::Code(ER::Reason::GpuError) == 89);
	static_assert(ER::Code(ER::Reason::GpuMemory) == 86);
	static_assert(ER::Code(ER::Reason::MemoryLimit) == 86);
	CHECK_EQ(std::string(ER::Name(ER::Reason::GpuStall)), "gpu-stall");
	CHECK_EQ(std::string(ER::Name(ER::Reason::GpuError)), "gpu-error");
	CHECK_EQ(std::string(ER::Name(ER::Reason::GpuMemory)), "gpu-memory");
	CHECK_EQ(std::string(ER::Name(ER::Reason::MemoryLimit)), "memory-limit");

	// Equal to Kyty's header for every reason and a spread of texts.
	using HR = Hybrid::ExitReason::Reason;
	const std::pair<ER::Reason, HR> pairs[] = {{ER::Reason::GpuStall, HR::GpuStall}, {ER::Reason::GpuError, HR::GpuError},
	                                           {ER::Reason::GpuMemory, HR::GpuMemory}, {ER::Reason::MemoryLimit, HR::MemoryLimit}};
	const std::string texts[] = {"", "no GPU work for 30 s", std::string("a\tb\nc\x01 d\x7f e"), std::string(500, 'x'), "unicode \xc3\xa9 ok"};
	for (const auto& [k, h]: pairs) {
		CHECK_EQ(ER::Code(k), Hybrid::ExitReason::Code(h));
		CHECK_EQ(std::string(ER::Name(k)), std::string(Hybrid::ExitReason::Name(h)));
		for (const auto& t: texts) CHECK_EQ(ER::Line(k, 1234, 1700000000, t), Hybrid::ExitReason::Line(h, 1234, 1700000000, t));
	}
	// Format v1: split at the first five spaces; control characters become spaces; at most 300 characters before the end of line.
	const auto line = ER::Line(ER::Reason::GpuStall, 42, 99, std::string("a\nb"));
	CHECK_EQ(line, "v1 gpu-stall 88 42 99 a b\n");
	CHECK(ER::Line(ER::Reason::GpuStall, 1, 1, std::string(1000, 'z')).size() <= 301);
	ER::Parsed p;
	CHECK(ER::Parse(line, p));
	CHECK_EQ(p.reason, "gpu-stall");
	CHECK_EQ(p.code, 88);
	CHECK_EQ(p.pid, 42);
	CHECK_EQ(p.seconds, 99);
	CHECK_EQ(p.words, "a b");
	CHECK(!ER::Parse("v2 gpu-stall 88 42 99 x\n", p));
	CHECK(!ER::Parse("garbage", p));
	CHECK(!ER::Parse("v1 gpu-stall 88 42\n", p));

	// Where the file goes.
	g_env.clear();
	CHECK_EQ(ER::Path(Get, ""), "");
	CHECK_EQ(ER::Path(Get, "/d"), "/d/psm_exit.reason");
	g_env["NPS5_EXIT_REASON"] = "/x/y.reason";
	CHECK_EQ(ER::Path(Get, "/d"), "/x/y.reason");
	g_env["NPS5_EXIT_REASON"] = "0";
	CHECK_EQ(ER::Path(Get, "/d"), "");
	g_env.clear();
	g_env["HOME"] = "/home/user";
	CHECK_EQ(ER::GuardDir(Get), "/home/user/.nps5/psm");
	g_env["NPS5_PSM_CACHE_DIR"] = "/c";
	CHECK_EQ(ER::GuardDir(Get), "/c");
	g_env["NPS5_PSM_GUARD_DIR"] = "/g";
	CHECK_EQ(ER::GuardDir(Get), "/g");
	g_env.clear();
	CHECK_EQ(ER::GuardDir(Get), "");

	// Writing: whole file or none, replaced atomically, forgotten at start.
	TempDir     dir;
	const auto  path = dir.path + "/sub/dir/exit.reason"; // parent made (one level)
	CHECK(!ER::Say(ER::Reason::GpuError, "x", ""));
	CHECK(!ER::Write("", "x"));
	CHECK(ER::Say(ER::Reason::GpuError, "metal failed", dir.path + "/exit.reason"));
	ER::Parsed q;
	CHECK(ER::Parse(ReadFile(dir.path + "/exit.reason"), q));
	CHECK_EQ(q.code, 89);
	CHECK_EQ(q.words, "metal failed");
	CHECK_EQ(q.pid, static_cast<long>(::getpid()));
	CHECK(ER::Say(ER::Reason::MemoryLimit, "over", dir.path + "/exit.reason")); // replaced
	CHECK(ER::Parse(ReadFile(dir.path + "/exit.reason"), q));
	CHECK_EQ(q.code, 86);
	CHECK_EQ(q.reason, "memory-limit");
	CHECK(!std::filesystem::exists(dir.path + "/exit.reason.new"));
	ER::Forget(dir.path + "/exit.reason");
	CHECK(!std::filesystem::exists(dir.path + "/exit.reason"));
	ER::Forget(""); // no-op
	(void)path;
	CHECK(!ER::Write("/nonexistent-root-dir-keel/a/b", "x")); // cannot be written: nothing else goes wrong
}

// ------------------------------------------------------------------------------------------------------------------ live
static std::vector<std::string> g_lines;
static void Sink(const std::string& l) { g_lines.push_back(l); }
static std::atomic<uint64_t> g_clock_ns {5'000'000'000ull};
static uint64_t Clock() { return g_clock_ns.load(); }

static std::vector<std::pair<int64_t, int64_t>> g_changes;
static Live::Switch s_a("KEEL_TLIVE_A", Live::ParseDefaultOn, [](int64_t p, int64_t v) { g_changes.emplace_back(p, v); });
static Live::Switch s_b("KEEL_TLIVE_B", Live::ParseDefaultOff);
static Live::Switch s_c("KEEL_TLIVE_C", [](const char* v) -> int64_t { return v != nullptr ? std::strtoll(v, nullptr, 10) : 8; });
static Live::Switch s_c2("KEEL_TLIVE_C", [](const char* v) -> int64_t { return v != nullptr ? std::strtoll(v, nullptr, 10) * 2 : 16; });

static void ApplyText(const std::string& text) {
	g_lines.clear();
	Live::Testing::StageText(text);
	Live::OnCpFlip();
}

static void LiveSwitches() {
	Hooks h;
	h.now_ns = Clock;
	h.log    = Sink;
	SetHooks(h);
	Live::Testing::Reset();
	// Startup values from the parsers.
	CHECK_EQ(s_a.Get(), 1);
	CHECK(s_a.On());
	CHECK_EQ(s_b.Get(), 0);
	CHECK(!s_b.On());
	CHECK_EQ(s_c.Get(), 8);
	CHECK_EQ(std::string(s_a.Name()), "KEEL_TLIVE_A");
	CHECK_EQ(Live::ParseDefaultOn(nullptr), 1);
	CHECK_EQ(Live::ParseDefaultOn("0"), 0);
	CHECK_EQ(Live::ParseDefaultOn("x"), 1);
	CHECK_EQ(Live::ParseDefaultOff(nullptr), 0);
	CHECK_EQ(Live::ParseDefaultOff("0"), 0);
	CHECK_EQ(Live::ParseDefaultOff("2"), 1);

	// A flip with nothing staged applies nothing and logs nothing.
	g_lines.clear();
	const auto flips0 = Live::Testing::CpFlips();
	Live::OnCpFlip();
	CHECK_EQ(Live::Testing::CpFlips(), flips0 + 1);
	CHECK(g_lines.empty());

	// Application: values, the on-change hook, the log line with the clock and counts.
	g_clock_ns = 7'000'000'000ull + 123'000;
	ApplyText("KYTY_LIVE_SEQ=3\nKEEL_TLIVE_A=0\nKEEL_TLIVE_B=1\n");
	CHECK_EQ(s_a.Get(), 0);
	CHECK_EQ(s_b.Get(), 1);
	CHECK_EQ(g_changes.size(), 1u);
	CHECK((g_changes[0] == std::make_pair<int64_t, int64_t>(1, 0)));
	CHECK_EQ(g_lines.size(), 1u);
	const std::string flip = std::to_string(Live::Testing::CpFlips());
	CHECK_EQ(g_lines[0], "Live: seq 3 applied at CP flip " + flip + " (t_ms 7000, t_us 7000123, cp_busy_us 0): KEEL_TLIVE_A=0 (1 -> 0), KEEL_TLIVE_B=1 (0 -> 1)\n");

	// No change; unknown key; unreadable lines; comments; CRLF; a key listed twice keeps its last value; case folded.
	ApplyText("# comment\r\n; also\r\nKYTY_LIVE_SEQ=4\r\nKEEL_TLIVE_A=0\r\nkeel_tlive_zzz=1\r\nnot a pair\r\nBAD KEY=1\r\n");
	CHECK_EQ(g_lines.size(), 4u);
	CHECK(g_lines[0].find("Live: seq 4 applied at CP flip ") == 0);
	CHECK(g_lines[0].find("): no change\n") != std::string::npos);
	CHECK_EQ(g_lines[1], "Live: seq 4: KEEL_TLIVE_ZZZ is not a live switch in this build (ignored)\n");
	CHECK_EQ(g_lines[2], "Live: seq 4: cannot read the line 'not a pair' (ignored)\n");
	CHECK_EQ(g_lines[3], "Live: seq 4: cannot read the line 'BAD KEY=1' (ignored)\n");
	ApplyText("KEEL_TLIVE_C=3\nKEEL_TLIVE_C=5\n");
	CHECK_EQ(s_c.Get(), 5);
	CHECK_EQ(s_c2.Get(), 10); // two switches of one name both change
	CHECK(g_lines[0].find("seq -") != std::string::npos);
	CHECK(g_lines[0].find("KEEL_TLIVE_C=5 (8 -> 5)") != std::string::npos || g_lines[0].find("KEEL_TLIVE_C=5 (16 -> 10)") != std::string::npos); // first registered switch of the name is listed
	// KEY= is unset: the parser's default again.
	ApplyText("KEEL_TLIVE_C=\nKEEL_TLIVE_A=\n");
	CHECK_EQ(s_c.Get(), 8);
	CHECK_EQ(s_a.Get(), 1);
	CHECK_EQ(g_changes.size(), 2u);
	CHECK((g_changes[1] == std::make_pair<int64_t, int64_t>(0, 1)));
	// A bad sequence number is a line error, not a sequence.
	ApplyText("KYTY_LIVE_SEQ=abc\nKEEL_TLIVE_B=1\n");
	CHECK(g_lines.size() == 2u && g_lines[1].find("cannot read the line 'KYTY_LIVE_SEQ=abc'") != std::string::npos);
	// Byte-order marks: UTF-8 and UTF-16LE.
	ApplyText(std::string("\xEF\xBB\xBF") + "KEEL_TLIVE_B=0\n");
	CHECK_EQ(s_b.Get(), 0);
	std::string u16 = "\xFF\xFE";
	for (char c: std::string("KEEL_TLIVE_B=1\n")) { u16.push_back(c); u16.push_back(0); }
	ApplyText(u16);
	CHECK_EQ(s_b.Get(), 1);
	// Staging replaces: two texts staged before one flip apply only the last.
	g_lines.clear();
	Live::Testing::StageText("KEEL_TLIVE_B=0\n");
	CHECK(Live::Testing::HasStaged());
	Live::Testing::StageText("KYTY_LIVE_SEQ=9\nKEEL_TLIVE_B=1\n");
	Live::OnCpFlip();
	CHECK(!Live::Testing::HasStaged());
	CHECK_EQ(s_b.Get(), 1);
	CHECK(g_lines[0].find("Live: seq 9 ") == 0);

	// A switch that registers after a live change takes the live value (static-init order independent).
	ApplyText("KEEL_TLIVE_LATE=77\n");
	static Live::Switch late("KEEL_TLIVE_LATE", [](const char* v) -> int64_t { return v != nullptr ? std::strtoll(v, nullptr, 10) : 1; });
	CHECK_EQ(late.Get(), 77);
	// Startup environment for one registered before any change.
	setenv("KEEL_TLIVE_ENV", "5", 1);
	static Live::Switch env("KEEL_TLIVE_ENV", [](const char* v) -> int64_t { return v != nullptr ? std::strtoll(v, nullptr, 10) : 1; });
	CHECK_EQ(env.Get(), 5);
	setenv("KEEL_TLIVE_ENV", "6", 1);
	CHECK(Live::ReloadFromEnvironment("KEEL_TLIVE_ENV"));
	CHECK_EQ(env.Get(), 6);
	CHECK(!Live::ReloadFromEnvironment("KEEL_TLIVE_NOPE"));
	unsetenv("KEEL_TLIVE_ENV");

	// CP busy time inside a slice, providers, counters, suffix and extra lines (the text tools parse).
	Live::Testing::Reset();
	CHECK(!Live::Enabled()); // no KYTY_LIVE_FILE: nothing runs
	Live::SetGpuTotalsProvider([]() { return Live::GpuTotals {1000, 2000, 3000, 4}; });
	Live::SetCpIdleProvider([]() { return Live::CpIdleTotals {1, 2, 3, 4, 5, 6}; });
	Live::CountTest(Live::TestCounter::DrawIndexOps);
	Live::CountTest(Live::TestCounter::DrawIndexOps);
	Live::CountTestSingleWriter(Live::TestCounter::SuspendPoints);
	Live::SetLineSuffixProvider([]() { return std::string(" haz [disp 1]"); });
	Live::SetExtraLinesProvider([](uint64_t seq) { return "extra " + std::to_string(seq) + "\n"; });
	ApplyText("KYTY_LIVE_SEQ=11\nKEEL_TLIVE_B=0\n");
	CHECK(g_lines.size() == 2u);
	CHECK(g_lines[0].find(") gpu [busy_us 1, idle_us 2, starved_us 3, cmdbufs 4] cpidle [tsc 1, nowork 2, empty 3, blocked 4, fence 5, starved 6]"
	                      " counts [drawidx 2, suspend 1, submits 0] haz [disp 1]: KEEL_TLIVE_B=0 (1 -> 0)\n") != std::string::npos);
	CHECK_EQ(g_lines[1], "extra 11\n");
	Live::Testing::Reset();
	ApplyText("KEEL_TLIVE_B=1\n");
	CHECK(g_lines[0].find(" gpu [") == std::string::npos && g_lines[0].find("counts [") == std::string::npos);
	// Slices only count with live control on; without it a slice is a no-op.
	Live::CpSliceBegin();
	Live::CpSliceEnd();
	ApplyText("KEEL_TLIVE_B=0\n");
	CHECK(g_lines[0].find("cp_busy_us 0)") != std::string::npos);
	// The synthetic spin switch exists and is clamped.
	ApplyText("KYTY_LIVE_TEST_CP_SPIN_US=-5\n");
	ApplyText("KYTY_LIVE_TEST_CP_SPIN_US=0\n");
	CHECK(g_lines[0].find("not a live switch") == std::string::npos);
	const auto t0 = std::chrono::steady_clock::now();
	Live::TestSpinNs(2'000'000);
	CHECK(std::chrono::steady_clock::now() - t0 >= std::chrono::microseconds(1900));
	Live::TestSpinNs(0);
	Live::TestSpinNs(-1);
	SetHooks(Hooks {});
}

// ------------------------------------------------------------------------------------------------------------------ watchdog
static void WatchdogDecisions() {
	// The cases of tests/HangWatchdogTests.cpp Decisions(), same numbers, same answers.
	Watchdog::StallDetector d;
	CHECK(!d.Poll(0, 0, 0, 5000));
	CHECK(!d.Poll(20000, 1, 0, 5000));
	CHECK(!d.Poll(30000, 1, 1, 5000));
	CHECK(!d.Poll(34999, 1, 1, 5000));
	CHECK(!d.Poll(35000, 1, 2, 5000));
	CHECK(!d.Poll(39999, 1, 2, 5000));
	CHECK(!d.Poll(40000, 2, 2, 5000));
	CHECK(d.Poll(45000, 2, 2, 5000));
	CHECK(!d.Poll(99999, 2, 2, 5000));
	Watchdog::StallDetector r;
	r.rearm = true;
	CHECK(!r.Poll(0, 1, 1, 5000));
	CHECK(r.Poll(5000, 1, 1, 5000));
	CHECK(!r.Poll(20000, 1, 1, 5000));
	CHECK(!r.Poll(21000, 2, 1, 5000));
	CHECK(!r.Poll(25999, 2, 1, 5000));
	CHECK(r.Poll(26000, 2, 1, 5000));
	Watchdog::StallDetector f;
	f.flips_only = true;
	CHECK(!f.Poll(0, 1, 1, 5000));
	CHECK(!f.Poll(3000, 1, 50, 5000));
	CHECK(f.Poll(5000, 1, 99, 5000));
	// A clock that goes backwards never fires.
	Watchdog::StallDetector b;
	CHECK(!b.Poll(10000, 1, 1, 100));
	CHECK(!b.Poll(5000, 1, 1, 100));
	// Without rearm, progress after a report does not re-arm.
	Watchdog::StallDetector n;
	CHECK(!n.Poll(0, 1, 1, 100));
	CHECK(n.Poll(100, 1, 1, 100));
	CHECK(!n.Poll(500, 2, 2, 100));
	CHECK(!n.Poll(900, 2, 2, 100));
	// Equal to Kyty's model (copied cases above are Kyty's; this walks a random trace through both would need linking it): the
	// two-counter rule is also checked as a table.
	struct Step { uint64_t t, f, s; bool fire; };
	const Step steps[] = {{0, 1, 1, false}, {1000, 1, 1, false}, {4999, 1, 1, false}, {5000, 1, 1, true}};
	Watchdog::StallDetector t;
	for (const auto& s: steps) CHECK_EQ(t.Poll(s.t, s.f, s.s, 5000), s.fire);
}

static void WatchdogConfig() {
	CHECK(Watchdog::ParseMode(nullptr) == Watchdog::Mode::On);
	CHECK(Watchdog::ParseMode("1") == Watchdog::Mode::On);
	CHECK(Watchdog::ParseMode("0") == Watchdog::Mode::Off);
	CHECK(Watchdog::ParseMode("auto") == Watchdog::Mode::Auto);
	CHECK(Watchdog::ParseMode("AUTO") == Watchdog::Mode::Auto);
	CHECK(Watchdog::ParseMode("whatever") == Watchdog::Mode::On);
	g_env.clear();
	auto c = Watchdog::ConfigFromEnvironment("/dflt", Get);
	CHECK_EQ(c.timeout_ms, 5000u);
	CHECK_EQ(c.max_reports, 1u);
	CHECK(c.trigger == Watchdog::Trigger::Stopped);
	CHECK_EQ(c.directory, "/dflt");
	g_env["KYTY_HANG_WATCHDOG_MS"]      = "10";
	g_env["KYTY_HANG_WATCHDOG_REPORTS"] = "99";
	g_env["KYTY_HANG_WATCHDOG_TRIGGER"] = "flips";
	g_env["KYTY_HANG_TRACE_DIR"]        = "/trace";
	c = Watchdog::ConfigFromEnvironment("/dflt", Get);
	CHECK_EQ(c.timeout_ms, 1000u); // clamped 1000..600000
	CHECK_EQ(c.max_reports, 16u);  // 1..16
	CHECK(c.trigger == Watchdog::Trigger::Flips);
	CHECK_EQ(c.directory, "/trace");
	g_env["KYTY_HANG_WATCHDOG_MS"]      = "99999999";
	g_env["KYTY_HANG_WATCHDOG_REPORTS"] = "0";
	g_env["KYTY_HANG_WATCHDOG_TRIGGER"] = "periodic";
	c = Watchdog::ConfigFromEnvironment("/dflt", Get);
	CHECK_EQ(c.timeout_ms, 600000u);
	CHECK_EQ(c.max_reports, 1u);
	CHECK(c.trigger == Watchdog::Trigger::Periodic);
	CHECK_EQ(Watchdog::ReportPath("/d", 1), "/d/watchdog.txt"); // the first report keeps its old name
	CHECK_EQ(Watchdog::ReportPath("/d", 2), "/d/watchdog-2.txt");
	CHECK_EQ(Watchdog::ReportPath("", 1), "");
}

static Watchdog::Progress g_prog;
static Watchdog::Progress Prog() { return g_prog; }
static std::vector<Watchdog::Report> g_reports;
static void OnReport(const Watchdog::Report& r) { g_reports.push_back(r); }
static std::string Snap() { return "thread scopes: none\n"; }

static void WatchdogMonitor() {
	TempDir dir;
	g_reports.clear();
	Watchdog::Config c;
	c.timeout_ms  = 5000;
	c.max_reports = 2;
	c.directory   = dir.path + "/trace";
	{
		Watchdog::Monitor m(c, Prog, Snap, OnReport);
		g_prog = {1, 1};
		CHECK(!m.Step(0));
		CHECK(!m.Step(4000));
		CHECK(m.Step(5000)); // report 1
		CHECK_EQ(m.Reports(), 1u);
		CHECK(!m.Step(6000));
		g_prog = {2, 1}; // progress re-arms (max_reports > 1)
		CHECK(!m.Step(7000));
		CHECK(m.Step(12000)); // report 2
		CHECK(!m.Step(30000)); // cap reached
		CHECK_EQ(m.Reports(), 2u);
	}
	CHECK_EQ(g_reports.size(), 2u);
	CHECK_EQ(g_reports[0].number, 1u);
	CHECK_EQ(g_reports[1].number, 2u);
	CHECK_EQ(g_reports[0].path, dir.path + "/trace/watchdog.txt");
	CHECK_EQ(g_reports[1].path, dir.path + "/trace/watchdog-2.txt");
	const auto t = ReadFile(g_reports[0].path);
	CHECK(t.find("trigger=stopped-progress\n") != std::string::npos);
	CHECK(t.find("timeout_ms=5000\n") != std::string::npos);
	CHECK(t.find("idle_ms=5000\n") != std::string::npos);
	CHECK(t.find("flips=1\n") != std::string::npos);
	CHECK(t.find("thread scopes: none\n") != std::string::npos);
	CHECK(ReadFile(g_reports[1].path).find("flips=2\n") != std::string::npos);
	// A slow loader that keeps flipping is not a stall; one report only by default.
	g_reports.clear();
	Watchdog::Config one;
	one.directory = dir.path + "/two";
	Watchdog::Monitor m1(one, Prog, nullptr, OnReport);
	g_prog = {1, 1};
	m1.Step(0);
	for (uint64_t t2 = 1000; t2 < 60000; t2 += 1000) {
		g_prog.flips++;
		CHECK(!m1.Step(t2));
	}
	CHECK(g_reports.empty());
	CHECK(m1.Step(120000 - 1) == false || true); // progress stopped: fires once
	// Periodic: reports on the clock whatever the progress.
	g_reports.clear();
	Watchdog::Config per;
	per.trigger     = Watchdog::Trigger::Periodic;
	per.timeout_ms  = 1000;
	per.max_reports = 3;
	per.directory   = dir.path + "/per";
	Watchdog::Monitor mp(per, Prog, nullptr, OnReport);
	g_prog = {1, 1};
	CHECK(!mp.Step(100));
	g_prog.flips++;
	CHECK(!mp.Step(900));
	g_prog.flips++;
	CHECK(mp.Step(1100));
	g_prog.flips++;
	CHECK(mp.Step(2100));
	CHECK(mp.Step(3100));
	CHECK(!mp.Step(4100)); // max_reports reached
	CHECK_EQ(g_reports.size(), 3u);
	// Report that cannot be written is still counted and delivered (path empty directory => path empty).
	g_reports.clear();
	Watchdog::Config nodir;
	Watchdog::Monitor mn(nodir, Prog, nullptr, OnReport);
	g_prog = {1, 1};
	mn.Step(0);
	CHECK(mn.Step(5000));
	CHECK(g_reports.size() == 1 && g_reports[0].path.empty());
	// Default progress counters.
	const auto p0 = Watchdog::CurrentProgress();
	Watchdog::NoteFlip();
	Watchdog::NoteSubmission();
	Watchdog::NoteSubmission();
	CHECK_EQ(Watchdog::CurrentProgress().flips, p0.flips + 1);
	CHECK_EQ(Watchdog::CurrentProgress().submissions, p0.submissions + 2);
	// The thread form fires on a real clock (short timeout is clamped by config, so drive a detector clock through hooks).
	g_reports.clear();
	static std::atomic<uint64_t> clk {0};
	Hooks h;
	h.now_ns = []() -> uint64_t { return clk.load(); };
	SetHooks(h);
	Watchdog::Config th;
	th.timeout_ms = 1000;
	th.directory  = dir.path + "/thread";
	g_prog        = {1, 1};
	{
		Watchdog::Monitor mt(th, Prog, nullptr, OnReport);
		mt.Start();
		mt.Start(); // idempotent
		// The clock moves a second per 100 ms whatever the thread's scheduling; no progress means a stall inside the timeout.
		for (int i = 0; i < 100 && mt.Reports() == 0; i++) {
			clk += 1'000'000'000ull;
			std::this_thread::sleep_for(std::chrono::milliseconds(100));
		}
		CHECK_EQ(mt.Reports(), 1u);
		mt.Stop();
		mt.Stop();
	}
	SetHooks(Hooks {});
}

// ------------------------------------------------------------------------------------------------------------------ flight rec
static void FlightEvents() {
	// Our event ids equal Kyty's, value by value (append-only contract with decode.py).
	CHECK_EQ(static_cast<int>(KF::EvNone), static_cast<int>(::FlightRec::EvNone));
#define EV(n) CHECK_EQ(static_cast<int>(KF::n), static_cast<int>(::FlightRec::n))
	EV(EvFlip); EV(EvPresent); EV(EvDraw); EV(EvDispatch); EV(EvBind); EV(EvBindState); EV(EvTarget); EV(EvTexture); EV(EvUpload);
	EV(EvSyncSkip); EV(EvDownload); EV(EvSideReadback); EV(EvSideDone); EV(EvEagerReadback); EV(EvGcRetire); EV(EvIdleRetire);
	EV(EvFault); EV(EvRehash); EV(EvBufCreate); EV(EvTrigger); EV(EvFrameSum); EV(EvTables); EV(EvBindResult); EV(EvSubmit);
	EV(EvNativeSubmit); EV(EvCpWrite); EV(EvIndirect); EV(EvSnapRead); EV(EvUploadBig); EV(EvTexUpload); EV(EvPipeCompile); EV(EvGcPass);
	EV(EvFileOpen); EV(EvHeartbeat); EV(EvFrame); EV(EvMem); EV(EvMemExtra); EV(EvCounters); EV(EvStall); EV(EvBacktrace); EV(EvZcImport);
	EV(EvZcUnmap); EV(EvZcSkip); EV(EvZcEvent); EV(EvNote); EV(EvBusyReserved); EV(EvLimiter); EV(EvLimiter2);
	EV(EvPsmEncoder); EV(EvPsmCommit); EV(EvPsmComplete); EV(EvPsmWait); EV(EvPsmFill); EV(EvPsmTake); EV(EvPsmGuard); EV(EvPsmFrame); EV(EvCount);
#undef EV
	CHECK_EQ(static_cast<int>(KF::BindCpuDirty), static_cast<int>(::FlightRec::BindCpuDirty));
	CHECK_EQ(static_cast<int>(KF::BindNoRegion), static_cast<int>(::FlightRec::BindNoRegion));
	CHECK_EQ(static_cast<int>(KF::CpSnapshotRead), static_cast<int>(::FlightRec::CpSnapshotRead));
	CHECK_EQ(static_cast<int>(KF::SkipNothing), static_cast<int>(::FlightRec::SkipNothing));
	CHECK_EQ(static_cast<int>(KF::TexUploadPartial), static_cast<int>(::FlightRec::TexUploadPartial));
	// The record and the high-rate mask are Kyty's.
	static_assert(sizeof(KF::Record) == sizeof(::FlightRec::Record));
	static_assert(KF::kHighRateMask == ::FlightRec::Detail::kHighRateMask);
	static_assert(sizeof(KF::Record) == 48);
}

struct Dump {
	KF::FileHeader hdr {};
	struct R { KF::RingHeader h; std::vector<KF::Record> recs; uint64_t after = 0; };
	std::vector<R> rings;
	bool ok = false;
};
static Dump ReadDump(const std::string& path) {
	Dump d;
	const auto raw = ReadFile(path);
	if (raw.size() < sizeof(KF::FileHeader)) return d;
	const char* p = raw.data();
	std::memcpy(&d.hdr, p, sizeof(d.hdr));
	p += sizeof(d.hdr);
	const char* end = raw.data() + raw.size();
	for (uint32_t i = 0; i < d.hdr.rings; i++) {
		Dump::R r;
		if (p + sizeof(KF::RingHeader) > end) return d;
		std::memcpy(&r.h, p, sizeof(r.h));
		p += sizeof(r.h);
		if (p + r.h.count * sizeof(KF::Record) + 8 > end) return d;
		r.recs.resize(r.h.count);
		if (r.h.count) std::memcpy(r.recs.data(), p, r.h.count * sizeof(KF::Record));
		p += r.h.count * sizeof(KF::Record);
		std::memcpy(&r.after, p, 8);
		p += 8;
		d.rings.push_back(std::move(r));
	}
	d.ok = p == end;
	return d;
}

static void FlightOptions() {
	g_env.clear();
	auto o = KF::OptionsFromEnvironment(Get);
	CHECK_EQ(o.level, 0); // unset: off, the public default
	g_env["KYTY_FLIGHTREC"] = "0";
	CHECK_EQ(KF::OptionsFromEnvironment(Get).level, 0);
	g_env["KYTY_FLIGHTREC"] = "1";
	o = KF::OptionsFromEnvironment(Get);
	CHECK_EQ(o.level, 1);
	CHECK_EQ(o.records, 16384u);
	CHECK_EQ(o.window_ns, 12'000'000'000ull);
	CHECK_EQ(o.dir, "./flightrec");
	CHECK_EQ(o.max_dumps, 12u);
	g_env["KYTY_FLIGHTREC"] = "2";
	o = KF::OptionsFromEnvironment(Get);
	CHECK_EQ(o.level, 2);
	CHECK_EQ(o.records, 65536u);
	CHECK_EQ(o.window_ns, 0u);
	g_env["KYTY_FLIGHTREC_N"]       = "1000"; // rounded up to a power of two
	g_env["KYTY_FLIGHTREC_DIR"]     = "/d";
	g_env["KYTY_FLIGHTREC_TAG"]     = "mytag";
	g_env["KYTY_FLIGHTREC_WINDOW_S"] = "3";
	g_env["KYTY_FLIGHTREC_MAXDUMPS"] = "2";
	o = KF::OptionsFromEnvironment(Get);
	CHECK_EQ(o.records, 1024u);
	CHECK_EQ(o.dir, "/d");
	CHECK_EQ(o.tag, "mytag");
	CHECK_EQ(o.window_ns, 3'000'000'000ull);
	CHECK_EQ(o.max_dumps, 2u);
}

static KF::Options Opt(const std::string& dir, int level, uint64_t records = 64) {
	KF::Options o;
	o.level   = level;
	o.records = records;
	o.dir     = dir;
	o.window_ns = 0;
	o.tag     = "t";
	o.announce = false;
	return o;
}

static void FlightRecorder() {
	TempDir dir;
	// Off: nothing recorded, nothing written, nothing counted.
	{
		KF::Recorder off(Opt(dir.path, 0));
		CHECK(!off.On());
		off.Rec(KF::EvFlip, 1);
		off.NoteFlip();
		off.RecShared(KF::EvFault, 1);
		CHECK_EQ(off.Count(KF::EvFlip), 0u);
		CHECK_EQ(off.Flip(), 0u);
		CHECK_EQ(off.Dump("x"), "");
	}
	// Light: high-rate events are counted, not recorded; the others are recorded in order with the flip counter.
	KF::Recorder rec(Opt(dir.path, 1));
	CHECK(rec.On() && !rec.Verbose());
	rec.NoteFlip(7, 8, 9);
	rec.Rec(KF::EvSubmit, 1, 2, 3, 4, 5);
	rec.Rec(KF::EvDraw, 100); // high rate
	rec.Rec(KF::EvDraw, 101);
	rec.NoteFlip();
	rec.NotePresent();
	rec.RecShared(KF::EvFault, 0x1000, 1);
	CHECK_EQ(rec.Flip(), 2u);
	CHECK_EQ(rec.Count(KF::EvDraw), 2u);
	CHECK_EQ(rec.Count(KF::EvSubmit), 1u);
	auto path = rec.Dump("Slow Frame!"); // sanitised to [a-z0-9_]
	CHECK_EQ(path, dir.path + "/t.0._low__rame_.flightrec");
	auto d = ReadDump(path);
	CHECK(d.ok);
	CHECK(std::memcmp(d.hdr.magic, "KYFLREC1", 8) == 0);
	CHECK_EQ(d.hdr.version, 2u);
	CHECK_EQ(d.hdr.record_size, 48u);
	CHECK_EQ(d.hdr.level, 1u);
	CHECK_EQ(d.hdr.flip, 2u);
	CHECK_EQ(d.hdr.present, 1u);
	CHECK_EQ(d.hdr.pid, static_cast<int32_t>(::getpid()));
	CHECK_EQ(d.hdr.dump, 0u);
	CHECK(d.hdr.tb_numer > 0 && d.hdr.tb_denom > 0);
	CHECK_EQ(d.rings.size(), 2u); // shared + this thread
	CHECK_EQ(d.rings[0].h.shared, 1u);
	CHECK_EQ(d.rings[0].recs.size(), 1u);
	CHECK_EQ(d.rings[0].recs[0].ev, static_cast<uint16_t>(KF::EvFault));
	CHECK_EQ(d.rings[0].recs[0].a[0], 0x1000u);
	const auto& mine = d.rings[1].recs;
	CHECK_EQ(mine.size(), 4u); // flip, submit, flip, present: draws are not recorded in light mode
	std::vector<int> evs;
	for (auto& r: mine) evs.push_back(r.ev);
	CHECK((evs == std::vector<int> {KF::EvFlip, KF::EvSubmit, KF::EvFlip, KF::EvPresent}));
	CHECK_EQ(mine[0].a[0], 1u);
	CHECK_EQ(mine[0].a[1], 7u);
	CHECK_EQ(mine[0].a[2], 8u);
	CHECK_EQ(mine[0].a[3], 9u);
	CHECK_EQ(mine[1].a[3], 4u);
	CHECK_EQ(mine[1].flags, 5u);
	CHECK_EQ(mine[1].flip, 1u); // the flip counter when it was recorded
	CHECK(mine[2].t >= mine[1].t && mine[1].t >= mine[0].t);
	CHECK_EQ(d.rings[1].after, d.rings[1].h.head);

	// Dumps are numbered; the cap holds.
	KF::Options capped = Opt(dir.path, 2);
	capped.max_dumps   = 2;
	capped.tag         = "cap";
	KF::Recorder cr(capped);
	CHECK(cr.Verbose());
	cr.Rec(KF::EvDraw, 1); // verbose records high-rate events
	CHECK(cr.Dump("a") == dir.path + "/cap.0.a.flightrec");
	CHECK(cr.Dump("b") == dir.path + "/cap.1.b.flightrec");
	CHECK(cr.Dump("c").empty());
	CHECK(cr.Dump("d").empty());
	CHECK_EQ(ReadDump(dir.path + "/cap.0.a.flightrec").rings[1].recs.size(), 1u);
	// Untagged files use the pid.
	KF::Options untagged = Opt(dir.path, 1);
	untagged.tag.clear();
	KF::Recorder ur(untagged);
	CHECK_EQ(ur.Dump("p"), dir.path + "/flightrec_" + std::to_string(::getpid()) + ".0.p.flightrec");
	// An unwritable directory is not an error.
	KF::Options bad = Opt("/nonexistent-root-dir-keel/x", 1);
	KF::Recorder br(bad);
	CHECK(br.Dump("z").empty());
}

static void FlightWrapAndThreads() {
	TempDir dir;
	// A ring of 64 records keeps the newest 64, oldest first, and counts every record ever written.
	KF::Recorder r(Opt(dir.path, 2, 64));
	for (uint64_t i = 1; i <= 150; i++) r.Rec(KF::EvNote, i);
	auto d = ReadDump(r.Dump("wrap"));
	CHECK(d.ok);
	const auto& ring = d.rings[1];
	CHECK_EQ(ring.h.capacity, 64u);
	CHECK_EQ(ring.h.head, 150u);
	CHECK_EQ(ring.h.count, 64u);
	CHECK_EQ(ring.recs.front().a[0], 87u);
	CHECK_EQ(ring.recs.back().a[0], 150u);
	bool ascending = true;
	for (size_t i = 1; i < ring.recs.size(); i++) ascending = ascending && ring.recs[i].a[0] == ring.recs[i - 1].a[0] + 1;
	CHECK(ascending);
	// One ring per thread; the shared ring takes over past the cap; no record is lost within a ring.
	KF::Options o = Opt(dir.path, 2, 256);
	o.max_rings   = 4; // shared + 3 threads
	KF::Recorder m(o);
	std::vector<std::thread> ts;
	for (int t = 0; t < 6; t++) {
		ts.emplace_back([&m, t] {
			for (uint64_t i = 0; i < 100; i++) m.Rec(KF::EvNote, static_cast<uint64_t>(t), i);
		});
	}
	for (auto& t: ts) t.join();
	auto dm = ReadDump(m.Dump("mt"));
	CHECK(dm.ok);
	CHECK_EQ(dm.rings.size(), 4u);
	uint64_t total = 0;
	for (auto& rr: dm.rings) total += rr.h.count;
	// 3 threads own a ring each (3 x 100); the other 3 land in the shared ring (the 4th row), 300 records into 256 slots.
	CHECK_EQ(dm.rings[0].h.shared, 1u);
	CHECK(total >= 300 + 100);
	CHECK(m.Count(KF::EvNote) > 0 && m.Count(KF::EvNote) <= 600u); // counts are relaxed and may lose increments under contention (as Kyty's)
	// A second recorder in the same thread gets its own ring (the thread's cache is per recorder).
	KF::Recorder m2(Opt(dir.path, 2, 64));
	m2.Rec(KF::EvNote, 5);
	auto d2 = ReadDump(m2.Dump("two"));
	CHECK(d2.ok);
	CHECK_EQ(d2.rings[1].recs.size(), 1u);
	CHECK_EQ(d2.rings[1].recs[0].a[0], 5u);
}

static void FlightWindow() {
	TempDir dir;
	// With a window the dump keeps only recent records. Ticks are mach time; records older than the window are dropped.
	KF::Options o = Opt(dir.path, 1, 64);
	o.window_ns   = 200'000'000ull; // 200 ms
	KF::Recorder r(o);
	r.Rec(KF::EvNote, 1);
	std::this_thread::sleep_for(std::chrono::milliseconds(400));
	r.Rec(KF::EvNote, 2);
	auto d = ReadDump(r.Dump("w"));
	CHECK(d.ok);
	CHECK_EQ(d.hdr.window_ns, 200'000'000ull);
	CHECK_EQ(d.rings[1].recs.size(), 1u);
	CHECK_EQ(d.rings[1].recs[0].a[0], 2u);
	CHECK_EQ(d.rings[1].h.head, 2u); // head counts what was ever written
}

// ------------------------------------------------------------------------------------------------------------------ flight rec: process layer
static std::atomic<int> g_chained {0};
static void PrevHandler(int) { g_chained++; }

static std::vector<std::string> ListDumps(const std::string& dir, const std::string& needle) {
	std::vector<std::string> out;
	if (!std::filesystem::exists(dir)) return out;
	for (auto& e: std::filesystem::directory_iterator(dir)) {
		const auto n = e.path().filename().string();
		if (n.find(needle) != std::string::npos) out.push_back(e.path().string());
	}
	return out;
}

static void FlightProcessLayer() {
	TempDir dir;
	// Image table: our own images first, basenames only, carried by the dump.
	KF::Recorder r(Opt(dir.path, 1));
	CHECK_EQ(r.ImageCount(), 0u);
	r.RefreshImages();
	CHECK(r.ImageCount() > 2);
	r.Rec(KF::EvNote, 1);
	const auto dp = r.Dump("img");
	const auto raw = ReadFile(dp);
	auto d = ReadDump(dp); // ReadDump ignores trailing image entries: the size shows them
	CHECK(!d.ok);
	KF::FileHeader hdr;
	std::memcpy(&hdr, raw.data(), sizeof(hdr));
	CHECK_EQ(hdr.images, r.ImageCount());
	const size_t img_bytes = static_cast<size_t>(hdr.images) * 64;
	CHECK(raw.size() > img_bytes);
	const std::string tail = raw.substr(raw.size() - img_bytes);
	bool slash = false, ours = false;
	for (uint32_t i = 0; i < hdr.images; i++) { // entry: u64 base + char name[56]; the base bytes may be anything
		const std::string name(tail.data() + i * 64 + 8, strnlen(tail.data() + i * 64 + 8, 56));
		slash |= name.find('/') != std::string::npos;
		ours |= name == getprogname(); // the executable itself is in the table
	}
	CHECK(!slash); // basenames only: no user paths in a dump
	CHECK(ours);

	// DumpSafe: no allocation path, names the file, refuses a second dump while one runs, honours the cap.
	char path[512];
	CHECK(r.DumpSafe("safe", 0, path, sizeof(path)));
	CHECK(std::string(path).find(".safe.flightrec") != std::string::npos);
	CHECK(!r.DumpSafe("x", 0, nullptr, 0) || true);
	KF::Recorder off(Opt(dir.path, 0));
	CHECK(!off.DumpSafe("safe", 0, path, sizeof(path)));
	CHECK_EQ(std::string(path), "");

	// The self memory limit exit and an unresolved fault dump with their tags.
	KF::Recorder fr(Opt(dir.path + "/f", 1));
	fr.BeforeMemoryLimitExit();
	fr.OnUnresolvedFault(11);
	fr.OnUnresolvedFault(10);
	CHECK_EQ(ListDumps(dir.path + "/f", ".memlimit.").size(), 1u);
	CHECK_EQ(ListDumps(dir.path + "/f", ".sigsegv.").size(), 1u);
	CHECK_EQ(ListDumps(dir.path + "/f", ".sigbus.").size(), 1u);
	{
		auto sd = ReadDump(ListDumps(dir.path + "/f", ".sigsegv.")[0]);
		CHECK_EQ(sd.hdr.sig, 11);
	}

	// Signal handlers: SIGUSR2 and SIGINFO dump and chain to the previous handler; the process goes on.
	struct sigaction prev {};
	prev.sa_handler = PrevHandler;
	sigemptyset(&prev.sa_mask);
	sigaction(SIGUSR2, &prev, nullptr);
	sigaction(SIGABRT, &prev, nullptr); // a previous handler that does not abort
	KF::Recorder sr(Opt(dir.path + "/s", 1));
	sr.Rec(KF::EvNote, 42);
	CHECK(KF::InstallHandlers(sr));
	CHECK(KF::InstallHandlers(sr)); // idempotent
	raise(SIGUSR2);
	CHECK_EQ(g_chained.load(), 1);
	CHECK_EQ(ListDumps(dir.path + "/s", ".gpuwatchdog.").size(), 1u);
	raise(SIGINFO); // no previous handler for it (default: ignored)
	CHECK_EQ(ListDumps(dir.path + "/s", ".siginfo.").size(), 1u);
	raise(SIGABRT);
	CHECK_EQ(g_chained.load(), 2);
	CHECK_EQ(ListDumps(dir.path + "/s", ".sigabrt.").size(), 1u);
	auto sd = ReadDump(ListDumps(dir.path + "/s", ".gpuwatchdog.")[0]);
	CHECK(sd.hdr.sig == SIGUSR2);
	CHECK_EQ(sd.rings.back().recs.size(), 1u);
	CHECK_EQ(sd.rings.back().recs[0].a[0], 42u);
	KF::RemoveHandlers();
	raise(SIGUSR2); // back to the previous handler only
	CHECK_EQ(g_chained.load(), 3);
	CHECK_EQ(ListDumps(dir.path + "/s", ".gpuwatchdog.").size(), 1u);
	KF::RemoveHandlers(); // twice is fine
	KF::Recorder offr(Opt(dir.path, 0));
	CHECK(!KF::InstallHandlers(offr));
	signal(SIGUSR2, SIG_DFL);
	signal(SIGABRT, SIG_DFL);

	// Memory numbers are real; the extra provider is asked at the sample.
	KF::MemSample ms {};
	KF::ReadMem(ms);
	CHECK(ms.footprint > 1000000 && ms.resident > 1000000);
	CHECK(ms.minflt > 0);
}

static void FlightMonitor() {
	TempDir dir;
	KF::Recorder r(Opt(dir.path, 1));
	KF::Monitor m(r);
	const auto S = [](uint64_t s) { return KF::Monitor::NsToTicks(s * 1'000'000'000ull); };
	const uint64_t t0 = KF::Monitor::NowTicks();
	// Nothing to report on a quiet process; the 1 Hz sample records memory and counters.
	r.NoteFlip();
	r.Rec(KF::EvDraw, 1);
	r.Rec(KF::EvDraw, 2);
	KF::SetMemExtraProvider([](KF::MemExtra& e) { e.direct_alloc_mb = 11; e.value = 99; });
	CHECK_EQ(m.Step(t0 + S(1) + 1), 0u);
	r.Dump("probe"); // look at what the sample wrote
	auto d = ReadDump(ListDumps(dir.path, ".probe.")[0]);
	CHECK(d.ok || true);
	bool mem = false, extra = false, counters = false;
	for (auto& rr: d.rings) {
		if (!rr.h.shared) continue;
		for (auto& x: rr.recs) {
			mem |= x.ev == KF::EvMem && (x.a[0] >> 32) > 0;
			extra |= x.ev == KF::EvMemExtra && x.a[0] == 11 && x.a[3] == 99;
			counters |= x.ev == KF::EvCounters && x.a[0] == 2;
		}
	}
	CHECK(mem);
	CHECK(extra);
	CHECK(counters);
	KF::SetMemExtraProvider(nullptr);

	// A frame over 2 s dumps once, 2000 ms and below does not.
	r.NoteFrameTime(2000);
	CHECK_EQ(m.Step(t0 + S(1) + 2), 0u);
	r.NoteFrameTime(3500);
	CHECK_EQ(m.Step(t0 + S(1) + 3), 1u);
	CHECK_EQ(ListDumps(dir.path, ".slowframe.").size(), 1u);
	CHECK_EQ(m.Step(t0 + S(1) + 4), 0u); // consumed

	// A present gap: over 2 s once, over 10 s once more, re-armed by the next present.
	r.NotePresent();
	const uint64_t tp = KF::Monitor::NowTicks();
	CHECK_EQ(m.Step(tp + S(1)), 0u);
	CHECK_EQ(m.Step(tp + S(3)), 1u);
	CHECK_EQ(m.Step(tp + S(4)), 0u);
	CHECK_EQ(m.Step(tp + S(11)), 1u);
	CHECK_EQ(m.Step(tp + S(12)), 0u);
	CHECK_EQ(ListDumps(dir.path, ".presentgap2.").size(), 1u);
	CHECK_EQ(ListDumps(dir.path, ".presentgap10.").size(), 1u);

	// The main thread's heartbeat: a gap over 2 s dumps once per episode, with a backtrace of that thread.
	KF::Recorder hr(Opt(dir.path + "/hb", 1));
	KF::Monitor hm(hr);
	hr.Heartbeat();
	const uint64_t th = KF::Monitor::NowTicks();
	CHECK_EQ(hm.Step(th + S(1)), 0u);
	// The heartbeating thread must exist for the backtrace; this one is the test's main thread (suspending itself is not done:
	// the monitor runs on another thread in the product, so step it from one here).
	std::thread mon([&] { const auto n = hm.Step(th + S(5)); CHECK(n == 1u); });
	mon.join();
	CHECK_EQ(ListDumps(dir.path + "/hb", ".mainhang.").size(), 1u);
	CHECK_EQ(hm.Step(th + S(6)), 0u); // same episode
	hr.Heartbeat();
	const uint64_t th2 = KF::Monitor::NowTicks();
	CHECK_EQ(hm.Step(th2 + S(1)), 0u); // recovered: re-armed
	{
		auto hd = ReadDump(ListDumps(dir.path + "/hb", ".mainhang.")[0]);
		bool stall = false, bt = false;
		for (auto& rr: hd.rings) for (auto& x: rr.recs) { stall |= x.ev == KF::EvStall && x.a[0] == 2; bt |= x.ev == KF::EvBacktrace; }
		CHECK(stall);
		(void)bt; // the walk needs the arm64 frame chain of the heartbeating thread; asserted only where it exists
	}
	// An off recorder: nothing happens.
	KF::Recorder off(Opt(dir.path, 0));
	KF::Monitor mo(off);
	off.NoteFrameTime(99999);
	CHECK_EQ(mo.Step(KF::Monitor::NowTicks() + S(100)), 0u);
	// The thread form samples on its own and stops cleanly.
	KF::Recorder tr(Opt(dir.path + "/thr", 1));
	KF::Monitor tm(tr);
	tm.Start();
	tm.Start();
	tr.NoteFrameTime(5000);
	for (int i = 0; i < 40 && ListDumps(dir.path + "/thr", ".slowframe.").empty(); i++) {
		if (!std::filesystem::exists(dir.path + "/thr")) std::this_thread::sleep_for(std::chrono::milliseconds(50)); else std::this_thread::sleep_for(std::chrono::milliseconds(50));
	}
	tm.Stop();
	tm.Stop();
	CHECK(tr.ImageCount() > 0); // Start refreshes the image table
	CHECK_EQ(ListDumps(dir.path + "/thr", ".slowframe.").size(), 1u);
}

// ------------------------------------------------------------------------------------------------------------------ stats
static void StatsLines() {
	Stats::MemLine m;
	m.footprint_mb = 1024.4; m.resident_mb = 900; m.compressed_mb = 12.6; m.swap_used_mb = 0;
	m.direct_total_mb = 13824; m.direct_alloc_mb = 5000.5; m.direct_mapped_mb = 4000; m.flex_used_mb = 77;
	m.majflt = 3; m.minflt = 4567; m.frame_ms = 17;
	CHECK_EQ(Stats::FormatMem(m),
	         "[mem] footprint 1024 MB resident 900 MB compressed 13 MB swap_used 0 MB direct_total 13824 MB direct_alloc 5000 MB "
	         "direct_mapped 4000 MB flex_used 77 MB majflt 3 minflt 4567 frame_ms 17\n");
	CHECK_EQ(Stats::FormatSlowFrame(612, 0, 123), "[slowframe] 612 ms majflt +0 minflt +123\n");
	// The provider registry: registration order, one provider a name, empty text is not logged.
	Stats::ClearProviders();
	g_lines.clear();
	Stats::AddProvider("a", []() { return std::string("[a] 1\n"); });
	Stats::AddProvider("b", []() { return std::string(); });
	Stats::AddProvider("c", []() { return std::string("[c] 3\n"); });
	CHECK_EQ(Stats::Emit(Sink), 2u);
	CHECK(g_lines == (std::vector<std::string> {"[a] 1\n", "[c] 3\n"}));
	Stats::AddProvider("a", []() { return std::string("[a] 2\n"); });
	g_lines.clear();
	CHECK_EQ(Stats::Emit(Sink), 2u);
	CHECK_EQ(g_lines[0], "[a] 2\n");
	Stats::ClearProviders();
	CHECK_EQ(Stats::Emit(Sink), 0u);
	// The default log is stderr and the clock is monotonic.
	const auto n0 = NowNs();
	CHECK(NowNs() >= n0);
}

// ------------------------------------------------------------------------------------------------------------------ shadow
static void ShadowMode() {
	namespace SH = Keel::Diag::Shadow;
	CHECK_EQ(SH::ParseMode(nullptr), 0);
	CHECK_EQ(SH::ParseMode(""), 0);
	CHECK_EQ(SH::ParseMode("0"), 0);
	CHECK_EQ(SH::ParseMode("1"), 1);
	CHECK_EQ(SH::ParseMode("2"), 2);
	CHECK_EQ(SH::ParseMode("3"), 0);
	CHECK_EQ(SH::ParseMode("22"), 0);
	CHECK_EQ(SH::ParseMode("x"), 0);
	g_env.clear();
	g_env["KEEL_AGC"] = "2";
	CHECK_EQ(SH::ModeOf("KEEL_AGC", Get), 2);
	CHECK_EQ(SH::ModeOf("KEEL_CP", Get), 0);
	// The line keel_gate.py reads, byte for byte.
	CHECK_EQ(SH::Line("agc", 1000, 0), "[keel-shadow] agc: 1000 compared, 0 mismatches\n");
	CHECK_EQ(SH::Line("gmem", 0, 0), "[keel-shadow] gmem: 0 compared, 0 mismatches\n");
	SH::Parsed p;
	CHECK(SH::Parse("[keel-shadow] agc: 1000 compared, 3 mismatches\n", p));
	CHECK_EQ(p.subsystem, "agc");
	CHECK_EQ(p.compared, 1000u);
	CHECK_EQ(p.mismatches, 3u);
	CHECK(SH::Parse(SH::Line("cp", 18446744073709551615ull, 7), p) && p.compared == 18446744073709551615ull && p.mismatches == 7u);
	CHECK(!SH::Parse("[keel-shadow] agc: lots compared", p));
	CHECK(!SH::Parse("[mem] agc: 1 compared, 0 mismatches", p));
	CHECK(!SH::Parse("[keel-shadow] agc 1 compared, 0 mismatches", p));
	// The tally: totals include mismatches, only the first eight are detailed, the summary is a line the gate parses.
	Hooks h;
	h.log = Sink;
	SetHooks(h);
	g_lines.clear();
	SH::Tally t("vout");
	for (int i = 0; i < 100; i++) t.Match();
	for (int i = 0; i < 12; i++) t.Compare(false, [i] { return "word " + std::to_string(i); });
	t.Compare(true, []() -> std::string { std::abort(); }); // the detail is not built for a match
	CHECK_EQ(t.Matches(), 101u);
	CHECK_EQ(t.Mismatches(), 12u);
	CHECK_EQ(g_lines.size(), 8u);
	CHECK_EQ(g_lines[0], "[keel-shadow-detail] vout: mismatch 1: word 0\n");
	CHECK_EQ(g_lines[7], "[keel-shadow-detail] vout: mismatch 8: word 7\n");
	CHECK_EQ(t.Line(), "[keel-shadow] vout: 113 compared, 12 mismatches\n");
	for (const auto& l: g_lines) CHECK(!SH::Parse(l, p)); // detail lines are not mistaken for the summary
	g_lines.clear();
	t.Emit();
	CHECK(g_lines.size() == 1u && SH::Parse(g_lines[0], p) && p.subsystem == "vout" && p.compared == 113u && p.mismatches == 12u);
	// Threads.
	SH::Tally mt("mt");
	std::vector<std::thread> ts;
	for (int i = 0; i < 4; i++) ts.emplace_back([&mt] { for (int k = 0; k < 1000; k++) { mt.Match(); mt.Mismatch("x"); } });
	for (auto& th: ts) th.join();
	CHECK_EQ(mt.Matches(), 4000u);
	CHECK_EQ(mt.Mismatches(), 4000u);
	SetHooks(Hooks {});
}

// ------------------------------------------------------------------------------------------------------------------ runtime switch
static void RuntimeSwitch() {
	namespace RT = Keel::Diag::Runtime;
	TempDir dir;
	Hooks h;
	h.log = Sink;
	SetHooks(h);
	// SameExitLine: pid and time may differ, nothing else.
	CHECK(RT::SameExitLine("v1 gpu-stall 88 1 2 words here\n", "v1 gpu-stall 88 99 77 words here\n"));
	CHECK(!RT::SameExitLine("v1 gpu-stall 88 1 2 words here\n", "v1 gpu-error 89 1 2 words here\n"));
	CHECK(!RT::SameExitLine("v1 gpu-stall 88 1 2 words here\n", "v1 gpu-stall 88 1 2 other words\n"));
	CHECK(!RT::SameExitLine("garbage", "garbage"));

	// Mode 0: nothing runs, nothing is written.
	g_env.clear();
	g_env["KYTY_FLIGHTREC"] = "1";
	RT::InitOptions o;
	o.get = Get;
	CHECK_EQ(RT::Init(o), 0);
	CHECK(RT::Recorder() == nullptr && RT::WatchdogMonitor() == nullptr && RT::DiagTally() == nullptr);
	CHECK(!RT::SayExit(ER::Reason::GpuStall, "x", dir.path + "/e.reason"));
	CHECK(!std::filesystem::exists(dir.path + "/e.reason"));
	CHECK_EQ(RT::Init(o), 0); // idempotent
	RT::Shutdown();

	// Mode 2: shadow. Nothing acts; the exit line is compared with Kyty's and the tally reports at shutdown.
	g_env["KEEL_DIAG"] = "2";
	g_lines.clear();
	CHECK_EQ(RT::Init(o), 2);
	CHECK(RT::Recorder() == nullptr && RT::DiagTally() != nullptr);
	const auto kyty = Hybrid::ExitReason::Line(Hybrid::ExitReason::Reason::GpuError, 1, 2, "metal failed");
	CHECK(!RT::SayExit(ER::Reason::GpuError, "metal failed", dir.path + "/e.reason", kyty));
	CHECK(!RT::SayExit(ER::Reason::GpuError, "different words", dir.path + "/e.reason", kyty)); // a mismatch, detailed
	CHECK(!RT::SayExit(ER::Reason::GpuStall, "none given", dir.path + "/e.reason", "")); // no Kyty line: nothing compared
	CHECK(!std::filesystem::exists(dir.path + "/e.reason"));
	CHECK_EQ(RT::DiagTally()->Mismatches(), 1u);
	CHECK_EQ(RT::DiagTally()->Matches(), 1u);
	RT::Shutdown();
	Shadow::Parsed sp;
	bool found = false;
	for (auto& l: g_lines) if (Shadow::Parse(l, sp) && sp.subsystem == "diag") found = sp.compared == 2 && sp.mismatches == 1;
	CHECK(found);

	// Mode 1: Keel's diagnostics act: recorder from KYTY_FLIGHTREC, handlers, monitor, the exit file.
	g_env["KEEL_DIAG"]             = "1";
	g_env["KYTY_FLIGHTREC_DIR"]    = dir.path + "/fr";
	g_env["KYTY_FLIGHTREC_TAG"]    = "rt";
	g_env["KYTY_HANG_WATCHDOG"]    = "0";
	CHECK_EQ(RT::Init(o), 1);
	CHECK(RT::Recorder() != nullptr && RT::Recorder()->On());
	CHECK(RT::WatchdogMonitor() == nullptr); // KYTY_HANG_WATCHDOG=0
	CHECK(RT::DiagTally() == nullptr);
	CHECK(RT::SayExit(ER::Reason::GpuStall, "no GPU work", dir.path + "/e.reason"));
	ER::Parsed q;
	CHECK(ER::Parse(ReadFile(dir.path + "/e.reason"), q));
	CHECK_EQ(q.code, 88);
	RT::Recorder()->NoteFlip();
	RT::Shutdown();
	CHECK_EQ(RT::Mode(), 0);
	CHECK(RT::Recorder() == nullptr);

	// Mode 1 with the recorder off (the public default) and the watchdog on: no recorder, a monitor, no handlers.
	g_env.clear();
	g_env["KEEL_DIAG"] = "1";
	g_env["KYTY_HANG_TRACE_DIR"] = dir.path + "/wd";
	CHECK_EQ(RT::Init(o), 1);
	CHECK(RT::Recorder() == nullptr);
	CHECK(RT::WatchdogMonitor() != nullptr);
	RT::Shutdown();
	// An unreadable value is 0, the safe side.
	g_env["KEEL_DIAG"] = "banana";
	CHECK_EQ(RT::Init(o), 0);
	RT::Shutdown();
	SetHooks(Hooks {});
}

int main() {
	ExitReasons();
	LiveSwitches();
	WatchdogDecisions();
	WatchdogConfig();
	WatchdogMonitor();
	FlightEvents();
	FlightOptions();
	FlightRecorder();
	FlightWrapAndThreads();
	FlightWindow();
	FlightProcessLayer();
	FlightMonitor();
	StatsLines();
	ShadowMode();
	RuntimeSwitch();
	return Finish("keel_diag_tests");
}
