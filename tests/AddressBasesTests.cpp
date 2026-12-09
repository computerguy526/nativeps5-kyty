// address_bases_tests: KYTY_BACK_ADDRESS_BASES's address choice (graphics/host_gpu/renderer/cache/addressBases.h): the pages
// after each flattened-SRT base pointer (the LUT-builder case: a table pointer in SRT slots 0/1 of a constant ring), slots out of
// range, unset and repeated bases, the 40-bit guest limit, the page count. CPU only, synthetic data.
#include "graphics/host_gpu/renderer/cache/addressBases.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace Libs::Graphics::AddressBases;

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

void TestRingTable() {
	// SRT: [0..1] table pointer 0x4089006f00, [2..3] a second pointer, then a descriptor and floats.
	const std::vector<uint32_t>                flat  = {0x89006f00u, 0x40u, 0x89008500u, 0x40u, 0x40200028u, 0x03800000u,
	                                                    0x3f800000u, 0x3f800000u};
	const std::vector<std::array<uint32_t, 2>> bases = {{0, 1}};
	const auto                                 a     = Addresses(flat, bases, Page);
	Check(a.size() == 3, "ring table: three page addresses");
	Check(a.size() == 3 && a[0] == 0x4089006f00ull && a[1] == 0x4089006f00ull + Page && a[2] == 0x4089006f00ull + 2 * Page,
	      "ring table: base, base + page, base + 2 pages");
	// the table reads of the builder (base + 32/96 + 384..404) are inside the first page's buffer range
	Check(((0x4089006f00ull + 96 + 404) >> 14) == (a[0] >> 14) || ((0x4089006f00ull + 96 + 404) >> 14) == (a[1] >> 14),
	      "ring table: the read offsets fall in a backed page");
}

void TestSlots() {
	const std::vector<uint32_t> flat = {0x1000u, 0x40u, 0u, 0u, 0x2000u, 0x41u};
	Check(Addresses(flat, std::vector<std::array<uint32_t, 2>> {{0, 7}}, Page).empty(), "slot past the SRT skipped");
	Check(Addresses(flat, std::vector<std::array<uint32_t, 2>> {{9, 1}}, Page).empty(), "low slot past the SRT skipped");
	Check(Addresses(flat, std::vector<std::array<uint32_t, 2>> {{2, 3}}, Page).empty(), "unset (zero) base skipped");
	const auto two = Addresses(flat, std::vector<std::array<uint32_t, 2>> {{0, 1}, {4, 5}, {0, 1}}, Page);
	Check(two.size() == 6 && two[0] == 0x4000001000ull && two[3] == 0x4100002000ull, "two bases, the repeat skipped");
	// swapped halves (high slot listed first in the SRT) still combine as listed
	const std::vector<uint32_t> swapped = {0x40u, 0x1000u};
	const auto                  s       = Addresses(swapped, std::vector<std::array<uint32_t, 2>> {{1, 0}}, Page);
	Check(s.size() == 3 && s[0] == 0x4000001000ull, "slots in any order");
}

void TestLimits() {
	const std::vector<uint32_t> flat = {0xffffc000u, 0xffu, 0x0u, 0x100u};
	const auto                  top  = Addresses(flat, std::vector<std::array<uint32_t, 2>> {{0, 1}}, Page);
	Check(top.size() == 1 && top[0] == 0xffffffc000ull, "pages past the 40-bit guest space dropped");
	Check(Addresses(flat, std::vector<std::array<uint32_t, 2>> {{2, 3}}, Page).empty(), "a base past 40 bits skipped");
	const std::vector<uint32_t> one = {0x8000u, 0x40u};
	Check(Addresses(one, std::vector<std::array<uint32_t, 2>> {{0, 1}}, Page, 1).size() == 1, "page count honoured");
	Check(Addresses(one, std::vector<std::array<uint32_t, 2>> {}, Page).empty(), "no bases, nothing backed");
	// mutant guard: a helper that ignored the high half would back 0x8000 (not the guest table)
	Check(Addresses(one, std::vector<std::array<uint32_t, 2>> {{0, 1}}, Page)[0] == 0x4000008000ull, "high half used");
}

// KYTY_BACK_ADDRESS_BASES_GFX (graphics stages): distinct bases, the span after each, the switch value.
void TestGraphicsBases() {
	// a vertex stage's SRT: a per-object table pointer at [6:7], the same pointer again at [8:9], an unset base [2:3]
	const std::vector<uint32_t> flat = {0x3f800000u, 0x0u, 0x0u, 0x0u, 0x7u, 0x0u, 0x00058a40u, 0x50u, 0x00058a40u, 0x50u,
	                                    0x00104000u, 0x50u};
	const auto b = Bases(flat, std::vector<std::array<uint32_t, 2>> {{6, 7}, {2, 3}, {8, 9}, {10, 11}, {12, 13}});
	Check(b.size() == 2 && b[0] == 0x5000058a40ull && b[1] == 0x5000104000ull,
	      "gfx bases: distinct, unset and out-of-range slots skipped, SRT order kept");
	Check(Bases(flat, std::vector<std::array<uint32_t, 2>> {}).empty(), "gfx bases: none recorded");
	const std::vector<uint32_t> high = {0x0u, 0x100u};
	Check(Bases(high, std::vector<std::array<uint32_t, 2>> {{0, 1}}).empty(), "gfx bases: past 40 bits skipped");
	// the span: cut at the guest limit
	Check(SpanAfter(0x5000058a40ull, 65536) == 65536, "span: full below the limit");
	Check(SpanAfter(0xffffff0000ull, 1 << 20) == 0x10000, "span: cut at the 40-bit limit");
	Check(SpanAfter(0x5000058a40ull, 0) == 0, "span: off");
	Check(SpanAfter(uint64_t {1} << 40u, 65536) == 0, "span: base at the limit");
	// the pages a 64 KiB span backs from an unaligned base: the base's page and every page up to base + 64 KiB
	const uint64_t base = 0x5000058a40ull, span = SpanAfter(base, 65536);
	Check(((base + span - 1) >> 14) - (base >> 14) + 1 == 5, "span: an unaligned 64 KiB span touches 5 pages");
	// the switch value
	Check(ParseGfxBytes(nullptr, Page) == 0 && ParseGfxBytes("", Page) == 0 && ParseGfxBytes("0", Page) == 0,
	      "parse: unset / empty / 0 = off");
	Check(ParseGfxBytes("abc", Page) == 0 && ParseGfxBytes("64k", Page) == 0, "parse: not a number = off");
	Check(ParseGfxBytes("1", Page) == 3 * Page, "parse: 1 = the compute rule's 3 pages");
	Check(ParseGfxBytes("64", Page) == 65536, "parse: KiB");
	Check(ParseGfxBytes("999999999", Page) == (uint64_t {64} << 20u), "parse: capped at 64 MiB");
}

} // namespace

int main() {
	TestRingTable();
	TestSlots();
	TestLimits();
	TestGraphicsBases();
	std::printf("address_bases_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
