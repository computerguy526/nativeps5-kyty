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

} // namespace

int main() {
	TestRingTable();
	TestSlots();
	TestLimits();
	std::printf("address_bases_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
