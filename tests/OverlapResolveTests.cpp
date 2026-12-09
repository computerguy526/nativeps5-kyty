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
#include <vector>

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

        // nps5 rystrobe KYTY_TEXCACHE_FORMAT_SEPARATE: numeric groups from
        // vk::to_string names (synthetic format numbers: the decision only
        // compares them for equality)
        {
          CHECK(GroupOfName("B10G11R11UfloatPack32") == NumericGroup::Float);
          CHECK(GroupOfName("R16G16B16A16Sfloat") == NumericGroup::Float);
          CHECK(GroupOfName("E5B9G9R9UfloatPack32") == NumericGroup::Float);
          CHECK(GroupOfName("R32Uint") == NumericGroup::Int);
          CHECK(GroupOfName("R16G16Sint") == NumericGroup::Int);
          CHECK(GroupOfName("R8G8B8A8Unorm") == NumericGroup::Norm);
          CHECK(GroupOfName("R8G8B8A8Srgb") == NumericGroup::Norm);
          CHECK(GroupOfName("A2B10G10R10UnormPack32") == NumericGroup::Norm);
          CHECK(GroupOfName("R16Snorm") == NumericGroup::Norm);
          // block-compressed: Unknown (a uint storage view writing BC blocks
          // must reach the compressed image; sJ1 level 1: R32G32Uint written
          // over a Bc4UnormBlock image)
          CHECK(GroupOfName("Bc4UnormBlock") == NumericGroup::Unknown);
          CHECK(GroupOfName("Bc7SrgbBlock") == NumericGroup::Unknown);
          CHECK(GroupOfName("Astc4x4UnormBlock") == NumericGroup::Unknown);
          CHECK(GroupOfName("Bc6HUfloatBlock") == NumericGroup::Unknown);
          CHECK(!FormatSeparate(true, true, 104, 139, NumericGroup::Int,
                                GroupOfName("Bc4UnormBlock")));
          // depth / stencil / unknown: never separated
          CHECK(GroupOfName("D32SfloatS8Uint") == NumericGroup::Unknown);
          CHECK(GroupOfName("D16Unorm") == NumericGroup::Unknown);
          CHECK(GroupOfName("S8Uint") == NumericGroup::Unknown);
          CHECK(GroupOfName("Undefined") == NumericGroup::Unknown);
          CHECK(GroupOfName(nullptr) == NumericGroup::Unknown);

          constexpr uint32_t kB10 = 122, kR32U = 98, kRgba8 = 37,
                             kRgba8Srgb = 43, kRgb10a2 = 64, kR32F = 100;
          const auto F = NumericGroup::Float, N = NumericGroup::Norm,
                     I = NumericGroup::Int, U = NumericGroup::Unknown;
          // LVD3: a B10G11R11 colour target / storage write over a cached
          // R32Uint image -> its own image
          CHECK(FormatSeparate(true, true, kB10, kR32U, F, I));
          // uint written over a cached float image: separated too (the other
          // order)
          CHECK(FormatSeparate(true, true, kR32U, kB10, I, F));
          // unorm vs float (RGBA8 target over a cached R32F / B10G11R11 image)
          // and float over unorm
          CHECK(FormatSeparate(true, true, kRgba8, kR32F, N, F));
          CHECK(FormatSeparate(true, true, kB10, kRgb10a2, F, N));
          // same group (UNORM vs sRGB view of one image): unchanged = view
          CHECK(!FormatSeparate(true, true, kRgba8, kRgba8Srgb, N, N));
          CHECK(!FormatSeparate(true, true, kB10, kR32F, F, F));
          // same format: unchanged
          CHECK(!FormatSeparate(true, true, kR32U, kR32U, I, I));
          // sampled-only reads: unchanged
          CHECK(!FormatSeparate(true, false, kB10, kR32U, F, I));
          // switch off == today
          CHECK(!FormatSeparate(false, true, kB10, kR32U, F, I));
          CHECK(!FormatSeparate(false, false, kRgba8, kR32F, N, F));
          // an unknown group (depth / stencil) on either side: unchanged
          CHECK(!FormatSeparate(true, true, kB10, 130, F, U));
          CHECK(!FormatSeparate(true, true, 126, kR32U, U, I));
          // Fable round 3: switch on without alias bytes == off; never
          // separated from a video-out image or one with a depth / stencil
          // association
          CHECK(!FormatSeparate(true, true, kB10, kR32U, F, I,
                                /*alias_bytes*/ false));
          CHECK(FormatSeparate(true, true, kB10, kR32U, F, I,
                               /*alias_bytes*/ true));
          CHECK(!FormatSeparate(true, true, kB10, kR32U, F, I, true,
                                /*video_out*/ true));
          CHECK(!FormatSeparate(true, true, kB10, kR32U, F, I, true, false,
                                /*depth_assoc*/ true));
          // log-only census: a writing request of another format, same group
          // (B10G11R11 over R16G16 float, RGBA8 over A2B10G10R10); not for
          // reads, not for the same format, not across groups, not for unknown
          // groups
          constexpr uint32_t kRg16F = 83;
          CHECK(SameGroupOtherLayout(true, kB10, kRg16F, F, F));
          CHECK(SameGroupOtherLayout(true, kRgba8, kRgb10a2, N, N));
          CHECK(!SameGroupOtherLayout(false, kB10, kRg16F, F, F));
          CHECK(!SameGroupOtherLayout(true, kB10, kB10, F, F));
          CHECK(!SameGroupOtherLayout(true, kB10, kR32U, F, I));
          CHECK(!SameGroupOtherLayout(true, 126, 130, U, U));
          // the same-backing preference: exact format, then the request's
          // numeric group, then the last match; off = last
          CHECK(PickSameBacking(true, true, true, true) == Pick::Exact);
          CHECK(PickSameBacking(true, true, true, false) == Pick::Exact);
          CHECK(PickSameBacking(true, true, false, true) == Pick::SameGroup);
          CHECK(PickSameBacking(true, true, false, false) == Pick::Last);
          CHECK(PickSameBacking(false, true, true, true) == Pick::Last);
          CHECK(PickSameBacking(true, false, false, false) == Pick::Last);
          // A model of the lookups at one address with the switch: images
          // present = a list of formats in creation order (the same-backing
          // pass returns the pick of PickSameBacking over them, else the last);
          // a writing lookup of another group than the picked image creates an
          // image of its own format.
          struct Model {
            std::vector<uint32_t> images;
            int created = 0;
            static NumericGroup Group(uint32_t f) {
              return f == kR32U                     ? NumericGroup::Int
                     : f == kRgba8 || f == kRgb10a2 ? NumericGroup::Norm
                                                    : NumericGroup::Float;
            }
            uint32_t Lookup(uint32_t want, bool writes) {
              bool exact = false, group = false;
              for (auto f : images) {
                exact |= f == want;
                group |= f != want && Group(f) == Group(want);
              }
              uint32_t found = images.back();
              switch (PickSameBacking(true, !images.empty(), exact, group)) {
              case Pick::Exact:
                found = want;
                break;
              case Pick::SameGroup:
                for (auto f : images)
                  if (f != want && Group(f) == Group(want))
                    found = f;
                break;
              case Pick::Last:
                break;
              }
              if (found != want && FormatSeparate(true, writes, want, found,
                                                  Group(want), Group(found))) {
                images.push_back(want);
                created++;
                return want;
              }
              return found;
            }
          };
          // LVD3 set A: R32Uint cached first; the B10G11R11 writer separates
          // ONCE, a reader and the next write get it
          {
            Model m;
            m.images = {kR32U};
            CHECK(m.Lookup(kB10, true) == kB10 && m.created == 1);
            CHECK(m.Lookup(kB10, false) == kB10 && m.created == 1);
            CHECK(m.Lookup(kB10, true) == kB10 && m.created == 1);
            // the R32Uint user still gets its own image
            CHECK(m.Lookup(kR32U, true) == kR32U && m.created == 1);
          }
          // a third format after the separation: same group as an existing
          // image -> that image as a view (no new one); exact -> itself;
          // another group -> its own image once
          {
            Model m;
            m.images = {kR32U, kB10}; // after the LVD3 separation
            CHECK(m.Lookup(kR32F, true) == kB10 &&
                  m.created ==
                      0); // R32F (float): the B10G11R11 image, kept view
            CHECK(m.Lookup(kB10, true) == kB10 && m.created == 0); // exact
            CHECK(m.Lookup(kRgba8, true) == kRgba8 &&
                  m.created == 1); // RGBA8 (norm): own image, once
            CHECK(m.Lookup(kRgba8, false) == kRgba8 &&
                  m.created == 1); // its readers find it
            CHECK(m.Lookup(kRgba8, true) == kRgba8 &&
                  m.created == 1); // no second separation
          }
        }

        std::printf("overlap_resolve_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
