// psm-src: src/graphics/psm/psm_guard.mm
// psm-src: src/common/flightRec.cpp
// psmetal guard unit tests: no GPU, synthetic clock. guard_unit_test <scratch dir>
// Build: clang++ -std=c++20 -fobjc-arc -I src src/graphics/psm/psm_guard.mm tests/psm/guard_unit_test.mm
//        -framework Metal -framework Foundation -o guard_unit_test
#include "graphics/psm/psm_guard.h"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace G = Libs::Graphics::Psm::Guard;

static int g_exit_code = 0, g_failed = 0;
static void FakeExit(int code) { g_exit_code = code; }
#define CHECK(x)                                                                                   \
	do {                                                                                           \
		if (!(x)) {                                                                                \
			std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #x);                                \
			g_failed++;                                                                            \
		}                                                                                          \
	} while (0)

constexpr uint64_t Ms = 1000000ull;

// The line that the launcher reads, of the last exit.
static std::string Reason(const std::string& dir) {
	std::string text;
	if (FILE* in = std::fopen((dir + "/psm_exit.reason").c_str(), "r"); in != nullptr) {
		char buffer[512];
		while (std::fgets(buffer, sizeof(buffer), in) != nullptr) text += buffer;
		std::fclose(in);
	}
	return text;
}

int main(int argc, char** argv) {
	const std::string dir = argc > 1 ? argv[1] : "/tmp/psm_guard_unit";
	std::remove((dir + "/psm_deny.learned").c_str());
	setenv("NPS5_PSM_GUARD_THREAD", "0", 1);
	unsetenv("NPS5_EXIT_REASON");
	unsetenv("NPS5_PSM_GUARD_STOP_MS");
	unsetenv("NPS5_PSM_GUARD_EXIT_MS");
	G::SetExitForTest(FakeExit);
	G::SetFamilyForTest(10); // (1.5 s and 3 s; what other GPUs get: 17)

	// 1. Steady completions: never a stop, however long the run.
	G::ResetForTest(dir.c_str());
	uint64_t now = 1000 * Ms;
	for (int i = 0; i < 200; i++) {
		const auto id = G::NoteCommitForTest(now);
		now += 100 * Ms;
		G::StepForTest(now);
		G::NoteCompleteForTest(id, now, 0);
	}
	CHECK(G::MaySubmit() && g_exit_code == 0);
	// Idle (nothing in flight) for a minute: no verdict.
	for (int i = 0; i < 600; i++) G::StepForTest(now += 100 * Ms);
	CHECK(G::MaySubmit() && g_exit_code == 0);

	// 2. Stall: stop at 1.5 s, exit 88 at 3 s, the one shader in flight is learned.
	G::NoteShader(0xabcdef0011223344ull);
	(void)G::NoteCommitForTest(now);
	for (int i = 0; i < 14; i++) G::StepForTest(now += 100 * Ms);
	CHECK(G::MaySubmit());
	G::StepForTest(now += 100 * Ms);
	CHECK(!G::MaySubmit() && g_exit_code == 0);
	for (int i = 0; i < 14; i++) G::StepForTest(now += 100 * Ms);
	CHECK(g_exit_code == 0);
	G::StepForTest(now += 100 * Ms);
	CHECK(g_exit_code == 88);
	g_exit_code = 0;
	G::ResetForTest(dir.c_str());
	CHECK(G::Denied(0xabcdef0011223344ull) && !G::Denied(0x1ull) && !G::Denied(0));

	// 3. A queue behind a slow buffer that still completes within the limit: no stop.
	now += 10000 * Ms;
	const auto a = G::NoteCommitForTest(now);
	const auto b = G::NoteCommitForTest(now);
	for (int i = 0; i < 12; i++) G::StepForTest(now += 100 * Ms);
	G::NoteCompleteForTest(a, now, 0);
	for (int i = 0; i < 12; i++) G::StepForTest(now += 100 * Ms);
	G::NoteCompleteForTest(b, now, 0);
	CHECK(G::MaySubmit() && g_exit_code == 0);

	// 4. The watchdog was not scheduled for 5 s (debugger, starved): the window starts again.
	const auto c = G::NoteCommitForTest(now);
	G::StepForTest(now += 100 * Ms);
	G::StepForTest(now += 5000 * Ms);
	CHECK(G::MaySubmit() && g_exit_code == 0);
	G::NoteCompleteForTest(c, now, 0);

	// 5. Out of memory: 32 a minute tolerated, the 33rd leaves with 86 (memory). Any other error: at once, with 89.
	for (int i = 0; i < 32; i++) {
		const auto id = G::NoteCommitForTest(now);
		G::NoteCompleteForTest(id, now += Ms, 8);
	}
	CHECK(G::MaySubmit() && g_exit_code == 0);
	{
		const auto id = G::NoteCommitForTest(now);
		G::NoteCompleteForTest(id, now += Ms, 8);
	}
	CHECK(!G::MaySubmit() && g_exit_code == 86 && Reason(dir).rfind("v1 gpu-memory 86 ", 0) == 0);
	g_exit_code = 0;
	G::ResetForTest(dir.c_str());
	G::NoteShader(0x5555ull);
	{
		const auto id = G::NoteCommitForTest(now);
		G::NoteCompleteForTest(id, now += Ms, 2);
	}
	CHECK(!G::MaySubmit() && g_exit_code == 89);
	g_exit_code = 0;
	G::ResetForTest(dir.c_str());
	CHECK(G::Denied(0x5555ull));

	// 6. More than 8 shaders in the stalled buffer: nothing learned (would deny half a frame).
	for (uint64_t h = 0x9000; h < 0x9010; h++) G::NoteShader(h);
	(void)G::NoteCommitForTest(now);
	for (int i = 0; i < 31; i++) G::StepForTest(now += 100 * Ms);
	CHECK(g_exit_code == 88);
	g_exit_code = 0;
	G::ResetForTest(dir.c_str());
	CHECK(!G::Denied(0x9000));

	// 7. Clamps.
	uint32_t v = 3, n = 0xfffffff0u;
	CHECK(G::ClampDraw(v, n) && v == 3 && n == 65536);
	v = 1u << 30, n = 1u << 16;
	CHECK(G::ClampDraw(v, n) && v == (1u << 24) && uint64_t {v} * n <= (1ull << 28));
	v = 0, n = 5;
	CHECK(!G::ClampDraw(v, n));
	uint32_t x = 0xffffffffu, y = 0xffffffffu, z = 0xffffffffu;
	CHECK(G::ClampDispatch(x, y, z) && uint64_t {x} * y * z <= (1u << 22) && x >= 1 && y >= 1 && z >= 1);
	x = 240, y = 135, z = 1;
	CHECK(G::ClampDispatch(x, y, z) && x == 240 && y == 135 && z == 1);
	x = 0;
	CHECK(!G::ClampDispatch(x, y, z));
	CHECK(G::IndexRangeOk(0, 6, 2, 12) && !G::IndexRangeOk(1, 6, 2, 12) && !G::IndexRangeOk(~0ull, 6, 4, 1024) &&
	      !G::IndexRangeOk(0, ~0ull, 4, 1024));
	CHECK(G::GetStats().clamps > 0);

	// 8. Work budget: split once the open buffer holds 4e9 units.
	G::ResetWork();
	CHECK(!G::AddWork(3000000000ull) && G::AddWork(1000000000ull));
	G::ResetWork();
	CHECK(!G::AddWork(1));

	// 9. A side buffer (a texture upload) committed between a draw and its own buffer's commit: the
	// draw's shader stays with the recorded buffer and is the one learned when that buffer stalls.
	g_exit_code = 0;
	G::ResetForTest(dir.c_str());
	now += 10000 * Ms;
	G::StepForTest(now);
	G::NoteShader(0x7777ull);
	const auto side = G::NoteSideCommitForTest(now);
	G::StepForTest(now += 100 * Ms);
	G::NoteCompleteForTest(side, now, 0);
	(void)G::NoteCommitForTest(now);
	for (int i = 0; i < 31; i++) G::StepForTest(now += 100 * Ms);
	CHECK(g_exit_code == 88);
	g_exit_code = 0;
	G::ResetForTest(dir.c_str());
	CHECK(G::Denied(0x7777ull));
	// The work counted for the recorded buffer is not forgotten at a side commit either (Watch(cb, true)
	// leaves it; here the counter alone).
	G::ResetWork();
	CHECK(!G::AddWork(3000000000ull));
	(void)G::NoteSideCommitForTest(now);
	CHECK(G::AddWork(1500000000ull));

	// 10. A stall past the stop that ends by itself: submitting goes on, and the next stall is found
	// again. A command buffer error stays.
	G::ResetForTest(dir.c_str());
	now += 10000 * Ms;
	G::StepForTest(now);
	const auto slow = G::NoteCommitForTest(now);
	for (int i = 0; i < 20; i++) G::StepForTest(now += 100 * Ms);
	CHECK(!G::MaySubmit() && g_exit_code == 0 && G::GetStats().stopped);
	G::NoteCompleteForTest(slow, now, 0);
	CHECK(G::MaySubmit() && G::AwaitRecovery() && !G::GetStats().stopped && G::GetStats().recovered == 1);
	for (int i = 0; i < 100; i++) G::StepForTest(now += 100 * Ms); // idle
	CHECK(G::MaySubmit() && g_exit_code == 0);
	const auto hung = G::NoteCommitForTest(now);
	for (int i = 0; i < 15; i++) G::StepForTest(now += 100 * Ms);
	CHECK(!G::MaySubmit() && g_exit_code == 0);
	for (int i = 0; i < 15; i++) G::StepForTest(now += 100 * Ms);
	CHECK(g_exit_code == 88 && !G::AwaitRecovery());
	G::NoteCompleteForTest(hung, now, 0); // it is leaving: no way back
	CHECK(!G::MaySubmit());
	g_exit_code = 0;
	G::ResetForTest(dir.c_str());
	G::NoteCompleteForTest(G::NoteCommitForTest(now), now + Ms, 2);
	CHECK(!G::MaySubmit() && !G::AwaitRecovery() && g_exit_code == 89);
	G::NoteCompleteForTest(G::NoteCommitForTest(now + Ms), now + 2 * Ms, 0);
	CHECK(!G::MaySubmit());
	g_exit_code = 0;

	// 11. Without a guard nothing is noted (two calls a draw).
	setenv("NPS5_PSM_GUARD", "0", 1);
	G::ResetForTest(dir.c_str());
	G::NoteShader(0x8888ull);
	CHECK(G::GetStats().open_shaders == 0);
	setenv("NPS5_PSM_GUARD", "1", 1);
	G::ResetForTest(dir.c_str());
	G::NoteShader(0x8888ull);
	G::NoteShader(0x8888ull);
	CHECK(G::GetStats().open_shaders == 1);

	// 12. The laptop's GPU recovery (2026-12-11): the first buffer to fail is an "InnocentVictim" and its error comes
	// through the renderer's own handler before the guard's. No exit at once, nothing of the victim denied; the buffer
	// at fault reports 100 ms later: its shader is the one denied, both are in the report, exit 89.
	setenv("NPS5_PSM_GUARD", "1", 1);
	std::remove((dir + "/psm_deny.learned").c_str());
	std::remove((dir + "/psm_guard.report").c_str());
	G::ResetForTest(dir.c_str());
	g_exit_code = 0;
	now += 10000 * Ms;
	G::NoteShader(0xbad0000000000001ull); // the kernel that hangs
	const auto guilty = G::NoteCommitForTest(now);
	G::NoteShader(0x600d000000000002ull); // an innocent frame behind it
	const auto victim = G::NoteCommitForTest(now += 5 * Ms);
	const auto uploads = G::NoteLabelledCommitForTest(now, "psm uploads");
	(void)uploads;
	const char* victim_text = "Discarded (victim of GPU error/recovery) (00000005:kIOGPUCommandBufferCallbackErrorInnocentVictim)";
	CHECK(G::NoteErrorForTest(victim, now += 900 * Ms, 1, victim_text, "compute 130436 p2287", 2) == 2); // Fatal
	CHECK(g_exit_code == 0 && !G::MaySubmit() && !G::AwaitRecovery());
	CHECK(G::NoteErrorForTest(victim, now, 1, victim_text) == 2); // the second handler of the same buffer: once
	CHECK(G::GetStats().errors == 1);
	G::StepForTest(now += 100 * Ms);
	CHECK(g_exit_code == 0); // still waiting for the buffer at fault
	CHECK(G::NoteErrorForTest(guilty, now, 2, "Caused GPU Timeout Error (00000002:kIOGPUCommandBufferCallbackErrorTimeout)",
	                          "compute 130431 p2287", 4) == 2);
	CHECK(g_exit_code == 89);
	g_exit_code = 0;
	{
		std::string report;
		if (FILE* in = std::fopen((dir + "/psm_guard.report").c_str(), "r"); in != nullptr) {
			char buffer[512];
			while (std::fgets(buffer, sizeof(buffer), in) != nullptr) report += buffer;
			std::fclose(in);
		}
		CHECK(report.find("AT FAULT: frame") != std::string::npos && report.find("victim: frame") != std::string::npos);
		CHECK(report.find("encoder 'compute 130431 p2287' faulted") != std::string::npos);
		CHECK(report.find("encoder 'compute 130436 p2287' affected") != std::string::npos);
		CHECK(report.find("in flight: psm uploads") != std::string::npos);
		CHECK(report.find("bad0000000000001") != std::string::npos && report.find("600d000000000002") != std::string::npos);
	}
	G::ResetForTest(dir.c_str());
	CHECK(G::Denied(0xbad0000000000001ull) && !G::Denied(0x600d000000000002ull));

	// 13. Only a victim reports (the buffer at fault never comes back): after 250 ms the guard leaves with 89, with the
	// report of everything in flight, and denies NOTHING.
	std::remove((dir + "/psm_deny.learned").c_str());
	std::remove((dir + "/psm_guard.report").c_str());
	G::ResetForTest(dir.c_str());
	G::NoteShader(0x1111000000000003ull);
	const auto first = G::NoteCommitForTest(now += 1000 * Ms);
	G::NoteShader(0x2222000000000004ull);
	const auto second = G::NoteCommitForTest(now);
	(void)first;
	CHECK(G::NoteErrorForTest(second, now += 500 * Ms, 1, victim_text) == 2);
	G::StepForTest(now += 200 * Ms);
	CHECK(g_exit_code == 0);
	G::StepForTest(now += 100 * Ms);
	CHECK(g_exit_code == 89);
	g_exit_code = 0;
	{
		std::string report;
		if (FILE* in = std::fopen((dir + "/psm_guard.report").c_str(), "r"); in != nullptr) {
			char buffer[512];
			while (std::fgets(buffer, sizeof(buffer), in) != nullptr) report += buffer;
			std::fclose(in);
		}
		CHECK(report.find("suspect unknown") != std::string::npos && report.find("1111000000000003") != std::string::npos);
	}
	G::ResetForTest(dir.c_str());
	CHECK(!G::Denied(0x1111000000000003ull) && !G::Denied(0x2222000000000004ull));

	// 14. The renderer's own timeout (no error from Metal): the guard's report and deny entry, exit 88.
	G::NoteShader(0x3333000000000005ull);
	(void)G::NoteCommitForTest(now += 1000 * Ms);
	CHECK(G::Fatal("GPU command buffer timeout") && g_exit_code == 88);
	g_exit_code = 0;
	G::ResetForTest(dir.c_str());
	CHECK(G::Denied(0x3333000000000005ull));

	// 15. Out of memory through the door: tolerated (the buffer is done), counted once a buffer though two handlers
	// bring it; and without a guard the door says so and the caller keeps its own handling.
	std::remove((dir + "/psm_deny.learned").c_str());
	G::ResetForTest(dir.c_str());
	{
		const auto id = G::NoteCommitForTest(now += Ms);
		CHECK(G::NoteErrorForTest(id, now, 8, "out of memory") == 1 && G::MaySubmit() && g_exit_code == 0);
		CHECK(G::GetStats().oom == 1);
	}
	setenv("NPS5_PSM_GUARD", "0", 1);
	G::ResetForTest(dir.c_str());
	CHECK(G::NoteErrorForTest(0, now, 1, victim_text) == 0 && g_exit_code == 0 && !G::Fatal("x"));
	setenv("NPS5_PSM_GUARD", "1", 1);
	G::ResetForTest(dir.c_str());

	// 16. Once it is decided that the process ends, side buffers are not committed any more either; while a stall holds
	// frames back they are. A buffer that Metal ignored since an earlier one was at fault is a victim too.
	std::remove((dir + "/psm_deny.learned").c_str());
	G::ResetForTest(dir.c_str());
	g_exit_code = 0;
	G::NoteShader(0x4444000000000006ull);
	const auto ignored = G::NoteCommitForTest(now += 1000 * Ms);
	G::StepForTest(now += 900 * Ms); // (twice: a longer gap starts the window again)
	G::StepForTest(now += 900 * Ms);
	CHECK(!G::MaySubmit() && !G::Leaving());
	G::NoteShader(0x5555000000000007ull);
	CHECK(G::NoteErrorForTest(ignored, now, 4, "Ignored (for causing prior/excessive GPU errors) (00000004:kIOGPUCommandBufferCallbackErrorSubmissionsIgnored)") == 2);
	CHECK(G::Leaving() && !G::AwaitRecovery() && g_exit_code == 0);
	G::StepForTest(now += 300 * Ms);
	CHECK(g_exit_code == 89);
	g_exit_code = 0;
	G::ResetForTest(dir.c_str());
	CHECK(!G::Denied(0x4444000000000006ull) && !G::Leaving() && G::MaySubmit());

	// 17. How long a GPU may take, by its family: no row is looser than 1.5 s and 3 s, and a GPU that nobody tried gets the
	// least of all of them.
	for (const auto& row: G::StallTable) {
		CHECK(row.limits.stop_ms >= 200 && row.limits.stop_ms <= 1500 && row.limits.exit_ms <= 3000 && row.limits.stop_ms < row.limits.exit_ms);
		CHECK(G::StallLimitsOf(0).stop_ms <= row.limits.stop_ms && G::StallLimitsOf(0).exit_ms <= row.limits.exit_ms);
		CHECK(G::StallLimitsOf(row.family).stop_ms == row.limits.stop_ms && G::StallLimitsOf(row.family).exit_ms == row.limits.exit_ms);
		CHECK(row.family <= G::NewestFamily);
	}
	for (const int unknown: {0, 6, G::NewestFamily + 1, -1}) {
		CHECK(G::StallLimitsOf(unknown).stop_ms == G::StallLimitsOf(0).stop_ms && G::StallLimitsOf(unknown).exit_ms == G::StallLimitsOf(0).exit_ms);
	}
	// (NOT proven on the M4 that this is sooner than the system; only that it is what the table says.)
	for (const int family: {9, 0}) { // the GPU of the laptop's hang, and one that nobody tried
		CHECK(!G::StallLimitsProven(family));
		const auto limits = G::StallLimitsOf(family);
		CHECK(limits.stop_ms == 750 && limits.exit_ms == 1500);
		G::SetFamilyForTest(family);
		std::remove((dir + "/psm_deny.learned").c_str());
		G::ResetForTest(dir.c_str());
		g_exit_code = 0;
		G::StepForTest(now += 10000 * Ms);
		(void)G::NoteCommitForTest(now);
		for (int i = 0; i < 7; i++) G::StepForTest(now += 100 * Ms);
		CHECK(G::MaySubmit() && g_exit_code == 0);
		G::StepForTest(now += 50 * Ms);
		CHECK(!G::MaySubmit() && g_exit_code == 0);
		for (int i = 0; i < 7; i++) G::StepForTest(now += 100 * Ms);
		CHECK(g_exit_code == 0 && G::LongestStallMs() == 1450);
		G::StepForTest(now += 50 * Ms);
		CHECK(g_exit_code == 88);
		// The launcher's line.
		CHECK(Reason(dir).rfind("v1 gpu-stall 88 ", 0) == 0 && Reason(dir).find("stall 1500 ms") != std::string::npos);
	}
	// A person's own words still stand over the table.
	setenv("NPS5_PSM_GUARD_STOP_MS", "300", 1);
	setenv("NPS5_PSM_GUARD_EXIT_MS", "600", 1);
	G::ResetForTest(dir.c_str());
	g_exit_code = 0;
	G::StepForTest(now += 10000 * Ms);
	(void)G::NoteCommitForTest(now);
	for (int i = 0; i < 6; i++) G::StepForTest(now += 100 * Ms);
	CHECK(g_exit_code == 88);
	unsetenv("NPS5_PSM_GUARD_STOP_MS");
	unsetenv("NPS5_PSM_GUARD_EXIT_MS");

	// 18. The launcher's line for a GPU error names the buffer at fault and its encoder, or says that only a victim is known.
	G::SetFamilyForTest(10);
	G::ResetForTest(dir.c_str());
	g_exit_code = 0;
	{
		const auto id = G::NoteCommitForTest(now += 1000 * Ms);
		CHECK(G::NoteErrorForTest(id, now, 2, "Caused GPU Timeout Error (00000002:kIOGPUCommandBufferCallbackErrorTimeout)", "compute 7", 4) == 2);
		const auto line = Reason(dir);
		CHECK(g_exit_code == 89 && line.rfind("v1 gpu-error 89 ", 0) == 0 && line.find("Caused GPU Timeout Error") != std::string::npos &&
		      line.find("encoder 'compute 7'") != std::string::npos && line.find('\n') == line.size() - 1);
	}
	G::ResetForTest(dir.c_str());
	g_exit_code = 0;
	{
		const auto id = G::NoteCommitForTest(now += 1000 * Ms); // only a victim ever reports
		CHECK(G::NoteErrorForTest(id, now, 1, victim_text) == 2);
		G::StepForTest(now += 300 * Ms);
		CHECK(g_exit_code == 89 && Reason(dir).rfind("v1 gpu-error 89 ", 0) == 0 && Reason(dir).find("a victim of other work") != std::string::npos);
	}
	// The launcher's own place for it.
	setenv("NPS5_EXIT_REASON", (dir + "/of_this_run").c_str(), 1);
	std::remove((dir + "/psm_exit.reason").c_str());
	G::ResetForTest(dir.c_str());
	(void)G::NoteCommitForTest(now += 1000 * Ms);
	CHECK(G::Fatal("GPU command buffer timeout") && Reason(dir).empty());
	{
		FILE* in = std::fopen((dir + "/of_this_run").c_str(), "r");
		char  buffer[512] {};
		CHECK(in != nullptr && std::fgets(buffer, sizeof(buffer), in) != nullptr && std::string(buffer).rfind("v1 gpu-stall 88 ", 0) == 0);
		if (in != nullptr) std::fclose(in);
	}
	unsetenv("NPS5_EXIT_REASON");

	std::printf(g_failed == 0 ? "guard_unit_test: PASS\n" : "guard_unit_test: %d FAILED\n", g_failed);
	return g_failed == 0 ? 0 : 1;
}
