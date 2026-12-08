// KYTY_DEVLOST_RING (renderer/devlostRing.h, pure): the ring of the last draws / dispatches printed on a device
// loss. Standalone:
//   clang++ -std=c++20 -O2 -pthread -Isrc tests/DevlostRingTests.cpp -o /tmp/dlr && /tmp/dlr
// CMake target: devlost_ring_tests. SYNTHETIC values only.
#include "graphics/host_gpu/renderer/devlostRing.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace Libs::Graphics::DevlostRing;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                   \
	do {                                                                                           \
		g_checks++;                                                                                \
		if (!(c)) {                                                                                \
			g_failed++;                                                                            \
			std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                              \
		}                                                                                          \
	} while (0)

static bool Contains(const std::vector<std::string>& lines, const char* text) {
	for (const auto& l: lines) {
		if (l.find(text) != std::string::npos) return true;
	}
	return false;
}

int main() {
	// empty ring: nothing to report, the header still says so
	{
		Ring<8> r;
		CHECK(r.Count() == 0 && r.Snapshot().empty());
		const auto lines = FormatReport(r.Snapshot(), r.Count(), 16, 4);
		CHECK(lines.size() == 1 && Contains(lines, "0 draws/dispatches noted, 0 in the ring"));
	}
	// below capacity: every entry, oldest first, fields kept
	{
		Ring<8> r;
		r.Note('X', 0x1111, 0, 10);
		r.Note('D', 0x2222, 0x3333, 10);
		r.Note('X', 0x4444, 0, 11);
		const auto s = r.Snapshot();
		CHECK(s.size() == 3 && s[0].seq == 1 && s[2].seq == 3);
		CHECK(s[0].kind == 'X' && s[0].h0 == 0x1111 && s[0].h1 == 0 && s[0].tick == 10);
		CHECK(s[1].kind == 'D' && s[1].h0 == 0x2222 && s[1].h1 == 0x3333 && s[1].tick == 10);
		CHECK(s[2].tick == 11);
	}
	// wrap-around: only the newest N, still in order, sequence numbers continuous
	{
		Ring<4> r;
		for (uint64_t i = 1; i <= 11; i++) r.Note('X', i, 0, 100 + i / 3);
		const auto s = r.Snapshot();
		CHECK(r.Count() == 11 && s.size() == 4);
		CHECK(s.front().seq == 8 && s.back().seq == 11 && s.front().h0 == 8 && s.back().h0 == 11);
		for (size_t i = 1; i < s.size(); i++) CHECK(s[i].seq == s[i - 1].seq + 1);
	}
	// summary: newest ticks first, groups by (kind, hashes) in order of first appearance, counts and totals
	{
		std::vector<Entry> e;
		uint64_t           seq = 0;
		auto add = [&](char k, uint64_t a, uint64_t b, uint64_t t) { e.push_back(Entry {++seq, a, b, t, k}); };
		add('X', 0xa, 0, 5);
		add('X', 0xb, 0, 6);
		add('D', 0xc, 0xd, 6);
		add('X', 0xb, 0, 6);
		add('X', 0xe, 0, 7);
		add('D', 0xc, 0xd, 6); // a draw of an older tick recorded late still lands in its own tick
		const auto sum = Summarize(e, 2);
		CHECK(sum.size() == 2 && sum[0].tick == 7 && sum[1].tick == 6);
		CHECK(sum[0].work == 1 && sum[0].groups.size() == 1 && sum[0].groups[0].h0 == 0xe);
		CHECK(sum[1].work == 4 && sum[1].groups.size() == 2);
		CHECK(sum[1].groups[0].kind == 'X' && sum[1].groups[0].h0 == 0xb && sum[1].groups[0].count == 2);
		CHECK(sum[1].groups[1].kind == 'D' && sum[1].groups[1].h1 == 0xd && sum[1].groups[1].count == 2);
		// same VS with another PS is another group; a dispatch never matches a draw with equal h0
		e.push_back(Entry {++seq, 0xc, 0xf, 7, 'D'});
		e.push_back(Entry {++seq, 0xc, 0, 7, 'X'});
		const auto sum2 = Summarize(e, 1);
		CHECK(sum2.size() == 1 && sum2[0].work == 3 && sum2[0].groups.size() == 3);
		CHECK(Summarize(e, 10).size() == 3);
		// the report: tail lines in order, then per tick
		const auto lines = FormatReport(e, 42, 3, 2);
		CHECK(Contains(lines, "42 draws/dispatches noted, 8 in the ring; newest 3"));
		CHECK(Contains(lines, "#6 tick 6 draw vs 000000000000000c ps 000000000000000d"));
		CHECK(Contains(lines, "#8 tick 7 dispatch cs 000000000000000c"));
		CHECK(!Contains(lines, "#5 tick"));
		CHECK(Contains(lines, "tick 7: 3 draws/dispatches, 3 distinct") && Contains(lines, "tick 6: 4 draws/dispatches, 2 distinct"));
		CHECK(Contains(lines, "cs 000000000000000b x2") && Contains(lines, "vs 000000000000000c ps 000000000000000f x1"));
		CHECK(!Contains(lines, "tick 5:"));
	}
	// concurrent writers while a reader snapshots: no torn entry (h1 == ~h0 and tick == h0 >> 8 by construction)
	{
		static Ring<256> r;
		std::atomic<bool> stop {false};
		std::vector<std::thread> writers;
		for (uint64_t w = 0; w < 4; w++) {
			writers.emplace_back([w, &stop] {
				uint64_t i = 0;
				while (!stop.load(std::memory_order_relaxed)) {
					const uint64_t h = ((w << 40) | ++i) << 8;
					r.Note('X', h, ~h, h >> 8);
				}
			});
		}
		uint64_t torn = 0, seen = 0;
		for (int round = 0; round < 2000; round++) {
			for (const auto& e: r.Snapshot()) {
				seen++;
				if (e.h1 != ~e.h0 || e.tick != (e.h0 >> 8) || e.kind != 'X') torn++;
			}
		}
		stop = true;
		for (auto& t: writers) t.join();
		CHECK(seen > 0 && torn == 0);
		const auto s = r.Snapshot();
		CHECK(s.size() == 256);
		for (size_t i = 1; i < s.size(); i++) CHECK(s[i].seq > s[i - 1].seq);
	}
	// ryrtfault2: the GPU-watchdog form (no allocation): newest `tail` entries oldest first, whole lines only.
	{
		Ring<16> r;
		char     buf[4096];
		CHECK(FormatTail(r, buf, 0, 8) == 0);
		size_t n = FormatTail(r, buf, sizeof(buf), 8);
		CHECK(n == std::strlen(buf) && std::strstr(buf, "GPU watchdog: 0 draws/dispatches noted") != nullptr);
		for (uint64_t i = 1; i <= 20; i++) r.Note(i % 2 ? 'X' : 'D', 0x100 + i, i % 2 ? 0 : 0x200 + i, 1000 + i / 4);
		n = FormatTail(r, buf, sizeof(buf), 3);
		const std::string s(buf, n);
		CHECK(s.find("20 draws/dispatches noted; newest 3") != std::string::npos);
		CHECK(s.find("#18 tick 1004 draw vs 0000000000000112 ps 0000000000000212") != std::string::npos);
		CHECK(s.find("#19 tick 1004 dispatch cs 0000000000000113") != std::string::npos);
		CHECK(s.find("#20 tick 1005 draw vs 0000000000000114") != std::string::npos);
		CHECK(s.find("#17 ") == std::string::npos);                   // only the newest 3
		CHECK(s.find("#18") < s.find("#19") && s.find("#19") < s.find("#20")); // oldest first
		// tail past the capacity: at most the ring (16 kept of 20).
		n = FormatTail(r, buf, sizeof(buf), 100);
		const std::string all(buf, n);
		CHECK(all.find("#5 ") != std::string::npos && all.find("#4 ") == std::string::npos);
		// a small buffer keeps whole lines and stays terminated.
		char small[120];
		n = FormatTail(r, small, sizeof(small), 16);
		CHECK(n < sizeof(small) && small[n] == '\0' && n == std::strlen(small));
		CHECK(n == 0 || small[n - 1] == '\n');
	}
	std::printf("DevlostRingTests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
