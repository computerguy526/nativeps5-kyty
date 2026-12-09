// nps5 ryvel (LOCAL diagnostic): unit tests of renderer/vsbDeref.h. SYNTHETIC data only.
//   clang++ -std=c++20 -O1 -Isrc tests/VsbDerefTests.cpp -o /tmp/vsb_deref_tests && /tmp/vsb_deref_tests
#include "graphics/host_gpu/renderer/vsbDeref.h"

#include <cstdio>
#include <cstring>
#include <vector>

using namespace Libs::Graphics::VsbDeref;
static int g_checks = 0, g_failed = 0;
#define CHECK(c) do { g_checks++; if (!(c)) { g_failed++; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

static void Put(std::vector<uint8_t>& v, uint32_t k, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
	const uint32_t w[4] = {w0, w1, w2, w3};
	if (v.size() < (k + 1) * 16u) v.resize((k + 1) * 16u, 0);
	std::memcpy(v.data() + k * 16u, w, 16);
}

int main() {
	// ---- request parsing
	CHECK(!ParseRequest(nullptr).enabled);
	CHECK(!ParseRequest("").enabled);
	CHECK(!ParseRequest("7").enabled);          // no window size
	CHECK(!ParseRequest("x:4096").enabled);
	CHECK(!ParseRequest("7:0").enabled);
	CHECK(!ParseRequest("40:4096").enabled);    // pool index out of range
	CHECK(!ParseRequest("7:4096:8:some").enabled);
	CHECK(!ParseRequest("7:4096junk").enabled);
	auto r = ParseRequest("7:4096");
	CHECK(r.enabled && r.pool_index == 7 && r.window_bytes == 4096 && r.max_records == 64 && !r.all);
	r = ParseRequest("7:0x1000:200");
	CHECK(r.enabled && r.window_bytes == 4096 && r.max_records == 200 && !r.all);
	r = ParseRequest("3:100:9999:all");
	CHECK(r.enabled && r.pool_index == 3 && r.window_bytes == 96 && r.max_records == kMaxRecords && r.all);
	r = ParseRequest("3:999999");
	CHECK(r.enabled && r.window_bytes == kMaxWindowBytes);
	r = ParseRequest("3:5");
	CHECK(r.enabled && r.window_bytes == 16);
	r = ParseRequest("3:64:0");
	CHECK(r.enabled && r.max_records == 1);

	// pool by base address
	r = ParseRequest("@415cfb0000:16384:32:all");
	CHECK(r.enabled && r.pool_address == 0x415cfb0000ull && r.window_bytes == 16384 && r.max_records == 32 && r.all);
	CHECK(!ParseRequest("@:4096").enabled);
	CHECK(!ParseRequest("@0:4096").enabled);
	CHECK(!ParseRequest("@zz:4096").enabled);
	CHECK(ParseRequest("7:4096").pool_address == 0);

	// ---- hash list
	auto hl = ParseHashList("47d3c1c8d69ced3c,3877822167a50915");
	CHECK(hl.size() == 2 && hl[0] == 0x47d3c1c8d69ced3cull && hl[1] == 0x3877822167a50915ull);
	CHECK(ParseHashList(nullptr).empty() && ParseHashList("").empty());
	hl = ParseHashList("zz,12ab,,0,99x,ff");   // malformed, empty and zero items skipped
	CHECK(hl.size() == 2 && hl[0] == 0x12ab && hl[1] == 0xff);

	// ---- byte ring
	Ring ring {100, 0};
	CHECK(ring.Take(40) == 0 && ring.Take(40) == 40);
	CHECK(ring.Take(40) == 0);                  // tail of 20 too short: wraps
	CHECK(ring.Take(60) == 40);                 // exactly fills the rest
	CHECK(ring.Take(101) == UINT64_MAX && ring.Take(0) == UINT64_MAX);
	CHECK(ring.Take(100) == 0);

	// ---- window selection: cur row = w0 + lo16(w3), prev row = w1, 16-byte rows
	std::vector<uint8_t> rec;
	Put(rec, 0, 0x100, 0x200, 0, 0x00020004);  // distinct: cur 0x104 rows, prev 0x200 rows
	Put(rec, 1, 0x300, 0x304, 0, 0xff000004);  // prev == cur ("no previous pose")
	Put(rec, 2, 0x400, 0x500, 0, 0x3);         // distinct
	Put(rec, 3, 0xfff00, 0x10, 0, 0);          // cur window past the pool end
	Put(rec, 4, 0x10, 0xfff00, 0, 0);          // prev window past the pool end
	const uint64_t pool = 0x100000;            // 1 MiB
	auto           sel  = SelectWindows(rec.data(), rec.size(), pool, ParseRequest("7:4096"));
	CHECK(sel.size() == 2);
	CHECK(sel.size() >= 1 && sel[0].record == 0 && sel[0].cur_offset == 0x1040 && sel[0].prev_offset == 0x2000);
	CHECK(sel.size() >= 2 && sel[1].record == 2 && sel[1].cur_offset == 0x4030 && sel[1].prev_offset == 0x5000);
	CHECK(sel.size() >= 1 && sel[0].words[3] == 0x00020004 && sel[0].words[1] == 0x200);
	sel = SelectWindows(rec.data(), rec.size(), pool, ParseRequest("7:4096:8:all"));
	CHECK(sel.size() == 3 && sel[1].record == 1 && sel[1].cur_offset == sel[1].prev_offset);
	sel = SelectWindows(rec.data(), rec.size(), pool, ParseRequest("7:4096:1"));
	CHECK(sel.size() == 1 && sel[0].record == 0);
	CHECK(SelectWindows(rec.data(), rec.size(), pool, Request {}).empty());
	// only the draw's own instances: limit 2 = records 0..1 -> record 0 only (1 is prev == cur)
	sel = SelectWindows(rec.data(), rec.size(), pool, ParseRequest("7:4096"), 2);
	CHECK(sel.size() == 1 && sel[0].record == 0);
	sel = SelectWindows(rec.data(), rec.size(), pool, ParseRequest("7:4096:8:all"), 2);
	CHECK(sel.size() == 2 && sel[1].record == 1);
	CHECK(SelectWindows(rec.data(), rec.size(), pool, ParseRequest("7:4096"), 0).empty());
	CHECK(SelectWindows(nullptr, 64, pool, ParseRequest("7:16")).empty());
	CHECK(SelectWindows(rec.data(), 15, pool, ParseRequest("7:16")).empty()); // no whole record
	// a window ending exactly at the pool end is inside
	std::vector<uint8_t> edge;
	Put(edge, 0, 0xff00, 0xff00 - 1, 0, 0);    // cur 0xff000 + 4096 = 1 MiB exactly
	CHECK(SelectWindows(edge.data(), edge.size(), pool, ParseRequest("7:4096")).size() == 1);
	CHECK(SelectWindows(edge.data(), edge.size(), pool, ParseRequest("7:4112")).empty());

	// ---- row comparison
	std::vector<uint8_t> a(64, 1), b(64, 1);
	CHECK(EqualRows(a.data(), b.data(), 64) == 4);
	b[17] = 2;                                 // row 1 differs
	CHECK(EqualRows(a.data(), b.data(), 64) == 3);
	b[63] = 9;                                 // row 3 differs
	CHECK(EqualRows(a.data(), b.data(), 64) == 2);
	CHECK(EqualRows(a.data(), b.data(), 40) == 1); // rows 0..1 only (partial row ignored)

	// ---- trigger parsing and arming
	CHECK(ParseTrigger(nullptr).file.empty());
	auto t = ParseTrigger("/x/vsb.go");
	CHECK(t.file == "/x/vsb.go" && t.frames == 3);
	t = ParseTrigger("/x/vsb.go:5");
	CHECK(t.file == "/x/vsb.go" && t.frames == 5);
	t = ParseTrigger("/x/vsb.go:500");
	CHECK(t.frames == 64);
	t = ParseTrigger("/x/a:b/vsb.go");       // a colon that is not a frame count stays in the path
	CHECK(t.file == "/x/a:b/vsb.go" && t.frames == 3);
	ArmState s;
	int      takes   = 0;
	bool     present = false;
	auto     take    = [&] { takes++; const bool p = present; present = false; return p; };
	CHECK(!Armed(s, 10, 3, take));             // no file: silent
	present = true;
	CHECK(Armed(s, 11, 3, take));              // consumed, armed 11..13
	CHECK(!present);
	const int after = takes;
	CHECK(Armed(s, 12, 3, take) && Armed(s, 13, 3, take));
	CHECK(takes == after);                     // no file look-up while armed
	CHECK(!Armed(s, 14, 3, take));             // window over, no new file
	present = true;
	CHECK(Armed(s, 20, 3, take) && s.first == 20 && s.last == 22);

	std::printf("vsb_deref_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
