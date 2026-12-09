// nps5 texov: KYTY_TEXCACHE_OVERLAP_RESOLVE decisions (graphics/host_gpu/renderer/cache/overlapResolve.h): the
// equal-address image overlap the texture cache ended the emulator over (same host description, larger guest range)
// becomes two separate guest layouts. Header only, synthetic descriptions.
//   clang++ -std=c++20 -O2 -Isrc tests/OverlapResolveTests.cpp -o <out> && <out>
//
// The two pairs below have the sizes the guest tiler gives (TileGetTextureTotalSize) for a texture whose T# declares
// more levels than its extent holds (KYTY_CLAMP_MIP_TO_EXTENT keeps the host at the extent's level count, the guest
// range follows the declared count):
//   16x16 8-bit SW_256B: 5 levels = 0x500 bytes; 11 declared (5 host levels) = 0xb00 (no mip tail: one 256-byte block
//                        per level, smallest level first, so level 0 moves from +0x400 to +0xa00)
//   32x64 8-bit SW_4KB:  7 levels = 0x1000 (all in the mip tail block); 11 declared (7 host levels) = 0x4000
#include "graphics/host_gpu/renderer/cache/overlapResolve.h"

#include <cstdio>
#include <cstring>
#include <utility>

using namespace Libs::Graphics::OverlapResolve;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                   \
	do {                                                                                           \
		g_checks++;                                                                                \
		if (!(c)) {                                                                                \
			g_failed++;                                                                            \
			std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                              \
		}                                                                                          \
	} while (0)

// Synthetic values: R8_UNORM (vk 9), guest 8 UNorm (1), 2D (9), SW_256B (1) / SW_4KB (5).
static Desc Tex(uint64_t address, uint32_t width, uint32_t height, uint32_t tile, uint32_t levels,
                uint32_t guest_levels, uint64_t size, uint64_t mip0_offset, uint64_t mip0_size) {
	Desc d;
	d.address         = address;
	d.size            = size;
	d.width           = width;
	d.height          = height;
	d.pitch           = width;
	d.levels          = levels;
	d.guest_levels    = guest_levels;
	d.pixel_format    = 9;
	d.guest_format    = 1;
	d.type            = 9;
	d.tile            = tile;
	d.bytes_per_block = 1;
	d.mip0_offset     = mip0_offset;
	d.mip0_size       = mip0_size;
	return d;
}

static constexpr uint64_t A = 0x0000001000264600ull; // synthetic, 256-byte aligned
static constexpr uint64_t B = 0x0000001000303000ull; // synthetic, 4 KiB aligned

// Case 1: SW_256B 16x16, 5 host levels; the cached T# declared 5, the request 11. The host-level mip layout (computed
// from the clamped count) is equal, as in ResolveOverlap.
static Desc Small256() { return Tex(A, 16, 16, 1, 5, 5, 0x500, 0x400, 0x100); }
static Desc Big256() { return Tex(A, 16, 16, 1, 5, 11, 0xb00, 0x400, 0x100); }
// Case 2: SW_4KB 32x64, 7 host levels; cached declared 7, request 11.
static Desc Small4K() { return Tex(B, 32, 64, 5, 7, 7, 0x1000, 0, 0x1000); }
static Desc Big4K() { return Tex(B, 32, 64, 5, 7, 11, 0x4000, 0, 0x1000); }

int main() {
	// switch parsing: only "1..." turns it on
	CHECK(ParseSwitch("1"));
	CHECK(!ParseSwitch(nullptr));
	CHECK(!ParseSwitch(""));
	CHECK(!ParseSwitch("0"));
	CHECK(!ParseSwitch("on"));

	// the two logged cases: unresolvable (the old abort), separate layouts with the switch, cause = declared levels
	for (const auto& [req, cached]: {std::pair {Big256(), Small256()}, std::pair {Big4K(), Small4K()}}) {
		CHECK(Unresolvable(req, cached));
		const auto on  = Decide(true, req, cached);
		const auto off = Decide(false, req, cached);
		CHECK(on.action == Action::Separate);
		CHECK(off.action == Action::Abort); // switch off: unchanged (the emulator ends)
		CHECK(on.cause == Cause::DeclaredLevels);
		CHECK(off.cause == Cause::DeclaredLevels);
		CHECK(CauseOf(req, cached) == Cause::DeclaredLevels);
		CHECK(!ReverseDeclared(req, cached));
		// the reverse order is not this case (the existing rule takes the cached image); counted by the census only
		CHECK(Decide(true, cached, req).action == Action::NotThisCase);
		CHECK(Decide(false, cached, req).action == Action::NotThisCase);
		CHECK(ReverseDeclared(cached, req));
		CHECK(!Unresolvable(cached, req));
	}

	// the same description twice: not this case (SameBacking finds it), no census
	CHECK(Decide(true, Small256(), Small256()).action == Action::NotThisCase);
	CHECK(Decide(true, Big4K(), Big4K()).action == Action::NotThisCase);
	CHECK(!ReverseDeclared(Small256(), Small256()));
	CHECK(!Unresolvable(Big256(), Big256())); // equal size is not "larger"

	// each differing field the earlier rules own takes the pair out of this case
	{
		auto r = Big256();
		r.address += 0x100;
		CHECK(Decide(true, r, Small256()).action == Action::NotThisCase);
		CHECK(!ReverseDeclared(Small256(), r));
	}
	{
		auto r         = Big256();
		r.pixel_format = 37; // another format: the "formats compatible" rule decides
		CHECK(Decide(true, r, Small256()).action == Action::NotThisCase);
		CHECK(Decide(false, r, Small256()).action == Action::NotThisCase);
		CHECK(!ReverseDeclared(Small256(), r));
	}
	{
		auto r = Big256();
		r.type = 13; // another type: the request gets no image from this pair
		CHECK(Decide(true, r, Small256()).action == Action::NotThisCase);
		CHECK(!ReverseDeclared(Small256(), r));
	}

	// a larger guest range with the SAME declared count (another reason): still separate with the switch, cause other
	{
		auto r = Small256();
		r.size = 0x600;
		CHECK(Decide(true, r, Small256()).action == Action::Separate);
		CHECK(Decide(false, r, Small256()).action == Action::Abort);
		CHECK(Decide(true, r, Small256()).cause == Cause::Other);
		CHECK(!ReverseDeclared(Small256(), r)); // same declared count: not counted
	}
	// a different declared count that does not change the range (extra levels inside the mip tail): the same guest
	// layout, neither this case nor counted
	{
		auto r         = Small4K();
		r.guest_levels = 9;
		CHECK(Decide(true, r, Small4K()).action == Action::NotThisCase);
		CHECK(!ReverseDeclared(r, Small4K()));
		CHECK(!ReverseDeclared(Small4K(), r));
	}
	// different host levels too: not attributed to the declared count
	{
		auto r         = Big4K();
		r.levels       = 6;
		r.guest_levels = 9;
		CHECK(CauseOf(r, Small4K()) == Cause::Other);
		CHECK(!ReverseDeclared(Small4K(), r));
	}
	// both declare more than the host holds, but different counts: declared levels
	{
		auto c         = Big256();
		c.guest_levels = 8;
		c.size         = 0x800;
		CHECK(Decide(true, Big256(), c).action == Action::Separate);
		CHECK(Decide(true, Big256(), c).cause == Cause::DeclaredLevels);
		CHECK(ReverseDeclared(c, Big256()));
	}

	// log throttle: first 16, then powers of two
	CHECK(!LogThis(0));
	CHECK(LogThis(1) && LogThis(16));
	CHECK(!LogThis(17) && !LogThis(31) && !LogThis(1000));
	CHECK(LogThis(32) && LogThis(1024) && LogThis(uint64_t {1} << 40));

	CHECK(std::strcmp(CauseName(Cause::DeclaredLevels), "declared-levels") == 0);
	CHECK(std::strcmp(CauseName(Cause::Other), "other") == 0);

	// the diag line names both levels counts, the size and the host layout of level 0
	{
		char       text[320];
		const auto n = FormatDesc(text, sizeof(text), Big256());
		CHECK(n > 0 && static_cast<size_t>(n) < sizeof(text));
		CHECK(std::strstr(text, "addr=0x0000001000264600") != nullptr);
		CHECK(std::strstr(text, "size=0xb00") != nullptr);
		CHECK(std::strstr(text, "16x16x1") != nullptr);
		CHECK(std::strstr(text, "levels=5 guest=11") != nullptr);
		CHECK(std::strstr(text, "tile=1") != nullptr);
		CHECK(std::strstr(text, "mip0=0x400+0x100") != nullptr);
		char       cut[16];
		const auto m = FormatDesc(cut, sizeof(cut), Big256());
		CHECK(m == n);                          // the full length is reported
		CHECK(std::strlen(cut) == sizeof(cut) - 1); // the text is cut and terminated
	}

	std::printf("overlap_resolve_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
