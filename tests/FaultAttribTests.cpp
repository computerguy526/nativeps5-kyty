// fault_attrib_tests: KYTY_FAULT_ATTRIB's reader attribution (graphics/host_gpu/renderer/cache/faultAttrib.h): pointer
// candidates from user data / flattened SRT pairs / recorded SRT bases, nearest-first matching of a fault page within the
// reach, the scan-window filter, one candidate per program, the table bound, the description text. CPU only, synthetic data.
#include "graphics/host_gpu/renderer/cache/faultAttrib.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace Libs::Graphics::FaultAttrib;

namespace {

int g_failed = 0;
int g_checks = 0;

void Check(bool ok, const std::string& what) {
	g_checks++;
	if (!ok) {
		g_failed++;
		std::printf("FAIL: %s\n", what.c_str());
	}
}

constexpr uint64_t Page = 16384;
constexpr uint64_t Reach = 2048ull << 10u;

void TestLooksLikePointer() {
	Check(LooksLikePointer(0x00058000u, 0x50u), "pointer: 0x5000058000");
	Check(LooksLikePointer(0x0u, 0x1u), "pointer: 4 GiB exactly");
	Check(!LooksLikePointer(0x00058002u, 0x50u), "pointer: not dword aligned");
	Check(!LooksLikePointer(0x3f800000u, 0x0u), "pointer: below 4 GiB (a float and a zero)");
	Check(!LooksLikePointer(0x3f800000u, 0x3f800000u), "pointer: two floats");
	Check(!LooksLikePointer(0x0u, 0x100u), "pointer: past 40 bits");
	// (a page-aligned pointer has low dword 0: 0x5000000000 is a candidate, as is any (0, small) pair)
	Check(LooksLikePointer(0x0u, 0x50u), "pointer: 4 GiB aligned");
	std::vector<uint32_t> words = {0x3f800001u, 0x00058000u, 0x50u, 0x3f800000u, 0x1000u};
	std::vector<std::pair<uint32_t, uint64_t>> seen;
	ScanPairs(words, [&](uint32_t i, uint64_t p) { seen.emplace_back(i, p); });
	Check(seen.size() == 1 && seen[0].first == 1 && seen[0].second == 0x5000058000ull, "scan: one pair at dword 1");
}

// A vertex program gets a per-object table pointer in its SRT (slots 6/7, a recorded base); a compute program elsewhere.
void TestNearestReader() {
	Table                                      t;
	const std::vector<uint32_t>                user  = {0x89410000u, 0x40u, 0x0u, 0x0u};
	const std::vector<uint32_t>                flat  = {0x3f800000u, 0x0u, 0x4u, 0x0u, 0x0u, 0x0u, 0x00058a40u, 0x50u, 0x1u, 0x2u};
	const std::vector<std::array<uint32_t, 2>> bases = {{6, 7}};
	NoteStage(t, 0xa1ull, 1, 0xb2ull, 5, 4, user, flat, bases);
	NoteStage(t, 0xc3ull, 4, 0, 5, 4, std::vector<uint32_t> {0x84000000u, 0x40u}, {}, {});
	// fault on the page after the base's page: the VS's base, 0x5000058a40 -> page 0x500005c000 = +0x35c0
	auto f = t.Find(0x500005c000ull, Page, Reach, 5, 2, 4);
	Check(f.size() == 1, "nearest: exactly one candidate (the compute pointer is far away)");
	Check(f.size() == 1 && f[0].hash == 0xa1ull && f[0].stage == 1 && f[0].partner == 0xb2ull,
	      "nearest: the vertex program with its pixel partner");
	Check(f.size() == 1 && f[0].source == Source::SrtBase && f[0].index == 6, "nearest: named as srt-base[6:7] (base wins over pair)");
	// a fault on the base's own page: distance 0
	f = t.Find(0x5000058000ull, Page, Reach, 5, 2, 4);
	Check(f.size() == 1 && f[0].pointer == 0x5000058a40ull, "own page: pointer inside the page matches");
	Check(f.size() == 1 && Describe(f[0], 0x5000058000ull).find("+0x0") != std::string::npos, "own page: offset 0");
	// a fault BELOW the pointer: a reader does not go below its base
	f = t.Find(0x5000054000ull, Page, Reach, 5, 2, 4);
	Check(f.empty(), "below: no candidate for a page below every pointer");
	// the user-data pointer of the vertex stage, register base 4 -> s[4:5]
	f = t.Find(0x4089414000ull, Page, Reach, 5, 2, 4);
	Check(f.size() == 1 && f[0].source == Source::UserData && f[0].index == 4, "user data: s[4:5] with the register base");
	// the compute pointer: a table read 1 MiB deep
	f = t.Find(0x4084100000ull, Page, Reach, 5, 2, 4);
	Check(f.size() == 1 && f[0].hash == 0xc3ull && f[0].stage == 4 && f[0].partner == 0, "deep table: the compute reader");
	// past the reach
	f = t.Find(0x4084000000ull + Reach + Page, Page, Reach, 5, 2, 4);
	Check(f.empty(), "reach: nothing past 2 MiB");
}

void TestWindowsAndDistinct() {
	Table t;
	auto  note = [&](uint64_t p, uint64_t hash, uint32_t window) {
        Candidate c;
        c.pointer = p;
        c.hash    = hash;
        c.stage   = 1;
        c.window  = window;
        t.Note(c);
	};
	note(0x5000058000ull, 0xa, 1);  // old window
	note(0x5000050000ull, 0xb, 10); // current, farther
	note(0x5000056000ull, 0xc, 10); // current, nearer
	note(0x5000057000ull, 0xc, 10); // same program, even nearer: one line per program
	auto f = t.Find(0x5000058000ull, Page, Reach, 10, 2, 4);
	Check(f.size() == 2, "windows: the old window's pointer is filtered, two programs remain");
	Check(f.size() == 2 && f[0].hash == 0xc && f[0].pointer == 0x5000057000ull && f[1].hash == 0xb,
	      "windows: nearest first, the nearer pointer of program c");
	f = t.Find(0x5000058000ull, Page, Reach, 2, 2, 4);
	Check(f.size() == 1 && f[0].hash == 0xa, "windows: a scan of window 2 sees window 1 only");
	f = t.Find(0x5000058000ull, Page, Reach, 10, 2, 1);
	Check(f.size() == 1 && f[0].hash == 0xc, "max: one candidate");
	// the latest note of a key wins (the window moves)
	note(0x5000058000ull, 0xa, 10);
	f = t.Find(0x5000058000ull, Page, Reach, 10, 2, 4);
	Check(f.size() == 3 && f[0].hash == 0xa, "latest note wins: window updated");
	Check(t.Find(UINT64_MAX - 10, Page, Reach, 10, 2, 4).empty(), "overflow: page at the top of the space");
}

void TestBound() {
	Table t(8, 2);
	for (uint32_t i = 0; i < 8; i++) {
		Candidate c;
		c.pointer = 0x4000000000ull + i * Page;
		c.hash    = i;
		c.window  = 0;
		t.Note(c);
	}
	Check(t.Size() == 8, "bound: 8 entries kept");
	Candidate c;
	c.pointer = 0x4100000000ull;
	c.hash    = 99;
	c.window  = 5;
	t.Note(c);
	Check(t.Size() == 1, "bound: entries older than keep windows dropped when over the bound");
	for (uint32_t i = 0; i < 9; i++) {
		Candidate d;
		d.pointer = 0x4200000000ull + i * Page;
		d.hash    = i;
		d.window  = 5;
		t.Note(d);
	}
	Check(t.Size() <= 8, "bound: never above the bound (all current: cleared)");
}

void TestDescribe() {
	Candidate c;
	c.pointer = 0x5000058a40ull;
	c.hash    = 0x1111222233334444ull;
	c.partner = 0x5555666677778888ull;
	c.stage   = 1;
	c.index   = 6;
	c.source  = Source::SrtBase;
	const auto s = Describe(c, 0x500005c000ull);
	Check(s.find("VS 0x1111222233334444") == 0, "describe: stage and hash first");
	Check(s.find("with 0x5555666677778888") != std::string::npos, "describe: partner");
	Check(s.find("srt-base[6:7] 0x5000058a40 +0x35c0") != std::string::npos, "describe: source, pointer, offset");
	c.partner = 0;
	c.stage   = 4;
	c.source  = Source::UserData;
	c.index   = 4;
	Check(Describe(c, 0x5000058a40ull).find("CS 0x1111222233334444 ud s[4:5]") == 0, "describe: compute, user data");
	Check(std::string(StageName(2)) == "PS" && std::string(StageName(99)) == "??", "stage names");
}

} // namespace

int main() {
	TestLooksLikePointer();
	TestNearestReader();
	TestWindowsAndDistinct();
	TestBound();
	TestDescribe();
	std::printf("fault_attrib_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
