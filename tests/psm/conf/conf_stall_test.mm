// psm-src: tests/psm/conf/conf_host.mm
// The stall supervisor (KEEL_STALL_WATCH, keel/stall.h) on the real library, part 1: label waits and builds. Each case starts itself
// again as a process with the supervisor on (KEEL_STALL_WATCH=1, a 2 s limit) and a hang injected (NPS5_STALL_INJECT, keelstall design
// H7), and checks that the named message comes within the limit + 2 s of the stall and that stall.txt names the verdict and the site.
// Value 1 must change nothing else: the negative cases end well and leave no report. Keel builds only (keel_gpu.dylib): elsewhere the
// child says no "[keel-stall] watch" line and the case is skipped. Permanent cases (crash-becomes-regression): the c6 label wait that
// nobody answers (DRR), the dropped end-of-pipe label. conf/conf_stall.h has the shared part; part 2 is conf_stall2_test.mm.
#include "conf/conf_stall.h"

// c6 (DRR label wait hang, permanent): a WAIT_REG_MEM nobody answers. Keel CP: orphan-label at the label site; Kyty CP: label-kyty.
PSM_TEST(stall_label_wait_nobody_writes) {
	STALL_CASE();
	const auto c = RunAgain("c6", {}, "[keel-stall] message: ");
	if (Skip(c)) return Cleanup(c);
	const bool keel = Text(c.out).find("site label,") != std::string::npos;
	ExpectMessage(c, "orphan-label", keel ? "label" : "label-kyty");
	Cleanup(c);
}

// A dropped end-of-pipe label (permanent): the game's CPU polls a word that never comes; nobody waits in the CP. lost-label.
PSM_TEST(stall_label_dropped) {
	STALL_CASE();
	const auto c = RunAgain("drop", {"NPS5_STALL_INJECT=label:0"}, "[keel-stall] message: ");
	if (Skip(c)) return Cleanup(c);
	PSM_CHECK(Text(c.out).find("NPS5_STALL_INJECT label") != std::string::npos);
	ExpectMessage(c, "lost-label", nullptr);
	Cleanup(c);
}

// A label 400 ms late (well inside the 2 s limit and its 1 s lost-label half), then no frames and nothing waiting: no verdict, no report, the draws end well.
PSM_TEST(stall_label_late_says_nothing) {
	STALL_CASE();
	const auto c = RunAgain("late", {"NPS5_STALL_INJECT=labellate:0:400"}, nullptr, 12);
	if (Skip(c)) return Cleanup(c);
	const auto out = Text(c.out);
	PSM_CHECK(out.find("CHILD late quiet") != std::string::npos);
	PSM_CHECK(out.find("[keel-stall] message") == std::string::npos);
	PSM_CHECK(Text(c.report).empty());
	Cleanup(c);
}

// A pipeline compile that never comes back: prepare-stuck. The draw is held first by the start prepare, whose list holds that
// compile (the prepare site is the oldest wait; seen on b2 12-15: "wait prepare age 3316 ms", no work progress).
PSM_TEST(stall_build_never_returns) {
	STALL_CASE();
	const auto c = RunAgain("build", {"NPS5_STALL_INJECT=build:0", "NPS5_PSM_PIPE_WAIT_MS=-1"}, "[keel-stall] message: ");
	if (Skip(c)) return Cleanup(c);
	PSM_CHECK(Text(c.out).find("NPS5_STALL_INJECT build") != std::string::npos);
	ExpectMessage(c, "prepare-stuck", "prepare");
	Cleanup(c);
}

static int Body(int argc, char** argv) { return PsmTest::Main(argc, argv); }
int main(int argc, char** argv) {
	if (const char* which = std::getenv("CONF_STALL_CHILD"); which != nullptr) {
		return Conf::RunMain(argc, argv, [](int, char**) -> int {
			if (!Start()) return 3;
			return RunChild(std::getenv("CONF_STALL_CHILD"));
		});
	}
	return Conf::RunMain(argc, argv, Body);
}
