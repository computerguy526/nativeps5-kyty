// psm-src: src/graphics/psm/psm_guard.mm
// psm-src: src/common/flightRec.cpp
// Unit tests for NPS5_PSM_GUARD_BLAME=oldest|strike, default-off negative control,
// and learned deny entry version-tag / expiry handling.
#include "graphics/psm/psm_guard.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>

namespace Guard = Libs::Graphics::Psm::Guard;

namespace {

constexpr uint64_t Ms = 1000000ull;

int g_last_exit_code = 0;
int g_exit_calls     = 0;

void FakeExit(int code) {
	g_last_exit_code = code;
	g_exit_calls++;
}

std::string MakeTempDir(const char* name) {
	const auto dir = std::filesystem::temp_directory_path() /
	                 (std::string("psm_guard_blame_") + name + "_" + std::to_string(::getpid()));
	std::filesystem::remove_all(dir);
	std::filesystem::create_directories(dir);
	return dir.string();
}

void TriggerStallTimeout(uint64_t t0_ns) {
	// Step at t0, then advance past exit_ms (default 1500ms/3000ms) in <=500ms steps so gap detector doesn't reset.
	Guard::StepForTest(t0_ns);
	for (uint64_t dt = 500; dt <= 4000; dt += 500) {
		Guard::StepForTest(t0_ns + dt * Ms);
		if (g_exit_calls > 0) break;
	}
}

void SetEnv(const char* k, const char* v) {
	if (v == nullptr) {
		::unsetenv(k);
	} else {
		::setenv(k, v, 1);
	}
}

void TestNegativeControlOff() {
	const auto dir = MakeTempDir("off");
	SetEnv("NPS5_PSM_GUARD_BLAME", nullptr);
	SetEnv("NPS5_PSM_GUARD_VERSION", nullptr);
	SetEnv("NPS5_PSM_GUARD_DENY_TTL_S", nullptr);
	Guard::SetVersionTag(nullptr);
	Guard::SetWallTimeForTest(1000);
	Guard::SetExitForTest(FakeExit);

	// 1) Real-world case: 7 shaders in flight -> 1 timeout denies all 7 in default-off mode.
	g_exit_calls = g_last_exit_code = 0;
	Guard::ResetForTest(dir.c_str());
	for (uint64_t h = 0x101; h <= 0x107; ++h) Guard::NoteShader(h);
	(void)Guard::NoteCommitForTest(100 * Ms);
	TriggerStallTimeout(100 * Ms);
	assert(g_exit_calls == 1 && g_last_exit_code == 88);

	Guard::ResetForTest(dir.c_str());
	for (uint64_t h = 0x101; h <= 0x107; ++h) assert(Guard::Denied(h));
	{ // off = byte-identical learned file: bare "<16 hex>\n" lines, no v=/exp=/s= tags
		std::ifstream f(dir + "/psm_deny.learned");
		std::string   line;
		int           n = 0;
		while (std::getline(f, line)) { assert(line.size() == 16 && line.find(' ') == std::string::npos); ++n; }
		assert(n == 7);
	}

	// 2) Oldest buffer empty (side buffer) + younger frame buffer -> off mode falls through and denies younger.
	const auto dir2 = MakeTempDir("off_fallthrough");
	g_exit_calls = g_last_exit_code = 0;
	Guard::ResetForTest(dir2.c_str());
	(void)Guard::NoteSideCommitForTest(100 * Ms);
	Guard::NoteShader(0x201);
	Guard::NoteShader(0x202);
	(void)Guard::NoteCommitForTest(110 * Ms);
	TriggerStallTimeout(110 * Ms);
	assert(g_exit_calls == 1);

	Guard::ResetForTest(dir2.c_str());
	assert(Guard::Denied(0x201));
	assert(Guard::Denied(0x202));

	// 3) Legacy untagged psm_deny.learned entry still works in off mode.
	const auto dir3 = MakeTempDir("off_legacy");
	{
		std::ofstream f(dir3 + "/psm_deny.learned");
		f << "000000000000cafe\n";
	}
	Guard::ResetForTest(dir3.c_str());
	assert(Guard::Denied(0xcafe));

	std::filesystem::remove_all(dir);
	std::filesystem::remove_all(dir2);
	std::filesystem::remove_all(dir3);
}

void TestBlameOldest() {
	SetEnv("NPS5_PSM_GUARD_BLAME", "oldest");
	SetEnv("NPS5_PSM_GUARD_VERSION", "v1");
	SetEnv("NPS5_PSM_GUARD_DENY_TTL_S", "3600");
	Guard::SetVersionTag(nullptr);
	Guard::SetWallTimeForTest(1000);
	Guard::SetExitForTest(FakeExit);

	// 1) Two frame buffers in flight: only oldest (#1) shaders denied, younger (#2) untouched.
	const auto dir1 = MakeTempDir("oldest_two_frames");
	g_exit_calls = g_last_exit_code = 0;
	Guard::ResetForTest(dir1.c_str());
	Guard::NoteShader(0x301);
	Guard::NoteShader(0x302);
	(void)Guard::NoteCommitForTest(100 * Ms);
	Guard::NoteShader(0x303);
	Guard::NoteShader(0x304);
	(void)Guard::NoteCommitForTest(120 * Ms);
	TriggerStallTimeout(120 * Ms);
	assert(g_exit_calls == 1 && g_last_exit_code == 88);

	Guard::ResetForTest(dir1.c_str());
	assert(Guard::Denied(0x301));
	assert(Guard::Denied(0x302));
	assert(!Guard::Denied(0x303));
	assert(!Guard::Denied(0x304));

	// 2) Oldest buffer is a side buffer (0 shaders), younger buffer has shaders -> NOTHING denied.
	const auto dir2 = MakeTempDir("oldest_side_first");
	g_exit_calls = g_last_exit_code = 0;
	Guard::ResetForTest(dir2.c_str());
	(void)Guard::NoteSideCommitForTest(100 * Ms);
	Guard::NoteShader(0x401);
	Guard::NoteShader(0x402);
	(void)Guard::NoteCommitForTest(110 * Ms);
	TriggerStallTimeout(110 * Ms);
	assert(g_exit_calls == 1 && g_last_exit_code == 88);

	Guard::ResetForTest(dir2.c_str());
	assert(!Guard::Denied(0x401));
	assert(!Guard::Denied(0x402));

	std::filesystem::remove_all(dir1);
	std::filesystem::remove_all(dir2);
}

void TestBlameStrike() {
	SetEnv("NPS5_PSM_GUARD_BLAME", "strike");
	SetEnv("NPS5_PSM_GUARD_VERSION", "v1");
	SetEnv("NPS5_PSM_GUARD_DENY_TTL_S", "3600");
	Guard::SetVersionTag(nullptr);
	Guard::SetWallTimeForTest(1000);
	Guard::SetExitForTest(FakeExit);

	const auto dir = MakeTempDir("strike");

	// Timeout #1: 7 shaders in flight (real-world scenario) -> 1 strike each, NONE denied.
	g_exit_calls = g_last_exit_code = 0;
	Guard::ResetForTest(dir.c_str());
	for (uint64_t h = 0x501; h <= 0x507; ++h) Guard::NoteShader(h);
	(void)Guard::NoteCommitForTest(100 * Ms);
	// Same shader 0x501 also in a second in-flight buffer during the SAME timeout -> still only +1 strike.
	Guard::NoteShader(0x501);
	(void)Guard::NoteCommitForTest(110 * Ms);
	TriggerStallTimeout(110 * Ms);
	assert(g_exit_calls == 1 && g_last_exit_code == 88);

	Guard::ResetForTest(dir.c_str());
	for (uint64_t h = 0x501; h <= 0x507; ++h) {
		assert(!Guard::Denied(h));
		assert(Guard::StrikesForTest(h) == 1);
	}

	// Timeout #2: 0x503 recurs alongside new shaders 0x601, 0x602 -> ONLY 0x503 reaches 2 strikes and is denied.
	g_exit_calls = g_last_exit_code = 0;
	Guard::NoteShader(0x503);
	Guard::NoteShader(0x601);
	Guard::NoteShader(0x602);
	(void)Guard::NoteCommitForTest(200 * Ms);
	TriggerStallTimeout(200 * Ms);
	assert(g_exit_calls == 1 && g_last_exit_code == 88);

	Guard::ResetForTest(dir.c_str());
	assert(Guard::Denied(0x503));
	assert(Guard::StrikesForTest(0x503) == 2);
	for (uint64_t h : {0x501ull, 0x502ull, 0x504ull, 0x505ull, 0x506ull, 0x507ull, 0x601ull, 0x602ull}) {
		assert(!Guard::Denied(h));
		assert(Guard::StrikesForTest(h) == 1);
	}

	// GPU error timeout path (NoteErrorForTest) in strike mode: 1st error = strike 1, 2nd error = denied.
	const auto dir_err = MakeTempDir("strike_err");
	g_exit_calls = g_last_exit_code = 0;
	Guard::ResetForTest(dir_err.c_str());
	Guard::NoteShader(0x701);
	const auto id1 = Guard::NoteCommitForTest(100 * Ms);
	(void)Guard::NoteErrorForTest(id1, 150 * Ms, 2, "Caused GPU Timeout Error");
	assert(g_exit_calls == 1 && g_last_exit_code == 89);

	Guard::ResetForTest(dir_err.c_str());
	assert(!Guard::Denied(0x701));
	assert(Guard::StrikesForTest(0x701) == 1);

	g_exit_calls = g_last_exit_code = 0;
	Guard::NoteShader(0x701);
	const auto id2 = Guard::NoteCommitForTest(200 * Ms);
	(void)Guard::NoteErrorForTest(id2, 250 * Ms, 2, "Caused GPU Timeout Error");
	assert(g_exit_calls == 1 && g_last_exit_code == 89);

	Guard::ResetForTest(dir_err.c_str());
	assert(Guard::Denied(0x701));
	assert(Guard::StrikesForTest(0x701) == 2);

	std::filesystem::remove_all(dir);
	std::filesystem::remove_all(dir_err);
}

void TestVersionTagAndExpiry() {
	const auto dir = MakeTempDir("ver_exp");
	SetEnv("NPS5_PSM_GUARD_BLAME", "oldest");
	SetEnv("NPS5_PSM_GUARD_VERSION", nullptr);
	SetEnv("NPS5_PSM_GUARD_DENY_TTL_S", "60");
	Guard::SetVersionTag("translator-1.0");
	Guard::SetWallTimeForTest(1000);
	Guard::SetExitForTest(FakeExit);

	// Learn under translator-1.0 at t=1000 (expires at t=1060).
	g_exit_calls = g_last_exit_code = 0;
	Guard::ResetForTest(dir.c_str());
	Guard::NoteShader(0x801);
	(void)Guard::NoteCommitForTest(100 * Ms);
	TriggerStallTimeout(100 * Ms);
	assert(g_exit_calls == 1);

	// Same version, before expiry (t=1030) -> denied.
	Guard::SetWallTimeForTest(1030);
	Guard::ResetForTest(dir.c_str());
	assert(Guard::Denied(0x801));

	// Upgraded version (translator-2.0), before expiry -> ignored (NOT denied).
	Guard::SetVersionTag("translator-2.0");
	Guard::ResetForTest(dir.c_str());
	assert(!Guard::Denied(0x801));

	// Back to translator-1.0, at expiry (t=1060) -> expired (NOT denied).
	Guard::SetVersionTag("translator-1.0");
	Guard::SetWallTimeForTest(1060);
	Guard::ResetForTest(dir.c_str());
	assert(!Guard::Denied(0x801));

	// Strike mode across version upgrade: 1 strike on v1 + 1 strike on v2 must NOT deny.
	const auto dir2 = MakeTempDir("strike_upgrade");
	SetEnv("NPS5_PSM_GUARD_BLAME", "strike");
	Guard::SetWallTimeForTest(2000);
	Guard::SetVersionTag("lib-1");
	g_exit_calls = 0;
	Guard::ResetForTest(dir2.c_str());
	Guard::NoteShader(0x901);
	(void)Guard::NoteCommitForTest(100 * Ms);
	TriggerStallTimeout(100 * Ms);
	assert(g_exit_calls == 1);

	Guard::SetVersionTag("lib-2");
	g_exit_calls = 0;
	Guard::ResetForTest(dir2.c_str());
	assert(Guard::StrikesForTest(0x901) == 0);
	Guard::NoteShader(0x901);
	(void)Guard::NoteCommitForTest(100 * Ms);
	TriggerStallTimeout(100 * Ms);
	assert(g_exit_calls == 1);

	Guard::ResetForTest(dir2.c_str());
	assert(Guard::StrikesForTest(0x901) == 1);
	assert(!Guard::Denied(0x901));

	// Legacy untagged entry ignored when versioned blame mode is active.
	const auto dir3 = MakeTempDir("legacy_ignored_in_blame");
	{
		std::ofstream f(dir3 + "/psm_deny.learned");
		f << "000000000000babe\n";
	}
	Guard::ResetForTest(dir3.c_str());
	assert(!Guard::Denied(0xbabe));

	std::filesystem::remove_all(dir);
	std::filesystem::remove_all(dir2);
	std::filesystem::remove_all(dir3);
}

} // namespace

int main() {
	TestNegativeControlOff();
	TestBlameOldest();
	TestBlameStrike();
	TestVersionTagAndExpiry();
	std::printf("psm_guard_blame_test: ALL PASSED\n");
	return 0;
}
