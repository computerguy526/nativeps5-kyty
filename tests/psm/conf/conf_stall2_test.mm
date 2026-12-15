// psm-src: tests/psm/conf/conf_host.mm
// The stall supervisor on the real library, part 2 (conf/conf_stall.h, part 1 is conf_stall_test.mm): the completion runner blocked
// by an end-of-pipe interrupt operation, a flip whose slot never comes, and frames with the supervisor on and nothing injected.
#include "conf/conf_stall.h"

// The completion runner blocked in an interrupt operation: every later label waits behind it. blocked, at the priority site.
PSM_TEST(stall_eop_blocks_the_runner) {
	STALL_CASE();
	const auto c = RunAgain("eop", {"NPS5_STALL_INJECT=eop:0"}, "[keel-stall] message: ");
	if (Skip(c)) return Cleanup(c);
	if (Text(c.out).find("NPS5_STALL_INJECT eop") == std::string::npos) { // no interrupt operation in this library's path
		std::printf("     (no end-of-pipe interrupt operation reached the runner: skipped)\n");
		PsmTest::Skipped() = true;
		return Cleanup(c);
	}
	ExpectMessage(c, "blocked", "priority");
	Cleanup(c);
}

// The flip queue stays full and the slot wait never returns: present, at the flip-slot site.
PSM_TEST(stall_flip_slot_never_comes) {
	STALL_CASE();
	const auto c = RunAgain("flip", {"NPS5_STALL_INJECT=flipslot:0"}, "[keel-stall] message: ");
	if (Skip(c)) return Cleanup(c);
	PSM_CHECK(Text(c.out).find("NPS5_STALL_INJECT flipslot") != std::string::npos);
	ExpectMessage(c, "present", "flip-slot");
	Cleanup(c);
}

// Value 1 with nothing injected: 30 frames with flips end well, no verdict, no message, no report.
PSM_TEST(stall_watch_on_frames_say_nothing) {
	STALL_CASE();
	const auto c = RunAgain("frames", {}, nullptr, 12);
	if (Skip(c)) return Cleanup(c);
	const auto out = Text(c.out);
	PSM_CHECK(out.find("CHILD frames ok") != std::string::npos);
	PSM_CHECK(out.find("[keel-stall] verdict") == std::string::npos);
	PSM_CHECK(Text(c.report).empty());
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
