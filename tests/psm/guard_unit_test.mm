// psm-src: src/graphics/psm/psm_guard.mm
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

int main(int argc, char** argv) {
	const std::string dir = argc > 1 ? argv[1] : "/tmp/psm_guard_unit";
	std::remove((dir + "/psm_deny.learned").c_str());
	setenv("NPS5_PSM_GUARD_THREAD", "0", 1);
	G::SetExitForTest(FakeExit);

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

	// 5. Out of memory: 32 a minute tolerated, the 33rd leaves with 86. Any other error: at once.
	for (int i = 0; i < 32; i++) {
		const auto id = G::NoteCommitForTest(now);
		G::NoteCompleteForTest(id, now += Ms, 8);
	}
	CHECK(G::MaySubmit() && g_exit_code == 0);
	{
		const auto id = G::NoteCommitForTest(now);
		G::NoteCompleteForTest(id, now += Ms, 8);
	}
	CHECK(!G::MaySubmit() && g_exit_code == 86);
	g_exit_code = 0;
	G::ResetForTest(dir.c_str());
	G::NoteShader(0x5555ull);
	{
		const auto id = G::NoteCommitForTest(now);
		G::NoteCompleteForTest(id, now += Ms, 2);
	}
	CHECK(!G::MaySubmit() && g_exit_code == 86);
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
	CHECK(!G::MaySubmit() && !G::AwaitRecovery() && g_exit_code == 86);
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

	std::printf(g_failed == 0 ? "guard_unit_test: PASS\n" : "guard_unit_test: %d FAILED\n", g_failed);
	return g_failed == 0 ? 0 : 1;
}
