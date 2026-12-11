// mfxlayer: the FSR 3.1 constant block detector (metalfxUe.h). Vectors: SAROS run t2_d (box 3). Standalone:
//   clang++ -std=c++20 -O2 -Isrc tests/MetalFxUeTests.cpp -o /tmp/mfxue && /tmp/mfxue
// CMake target: metalfx_ue_tests.
#include "graphics/host_gpu/renderer/metalfxUe.h"

#include <cstdio>

using Libs::Graphics::MetalFx::ContentFits;
using Libs::Graphics::MetalFx::FindFsr30Block;
using Libs::Graphics::MetalFx::FindFsr30Pointer;
using Libs::Graphics::MetalFx::Fsr3Frame;
using Libs::Graphics::MetalFx::Fsr3ResetTracker;
using Libs::Graphics::MetalFx::MaskCandidate;
using Libs::Graphics::MetalFx::MaskFormat;
using Libs::Graphics::MetalFx::MotionBiasFromCancel;
using Libs::Graphics::MetalFx::ParseFsr30Constants;
using Libs::Graphics::MetalFx::ParseFsr3Constants;
using Libs::Graphics::MetalFx::ParseUeRoles;
using Libs::Graphics::MetalFx::PickReactiveMask;
using Libs::Graphics::MetalFx::ReactiveChannel;
using Libs::Graphics::MetalFx::ReactiveValue;
using Libs::Graphics::MetalFx::UeRoles;
using Libs::Graphics::MetalFx::UpscaleColourFormatOk;
using Libs::Graphics::MetalFx::SecondOutput;
using Libs::Graphics::MetalFx::SecondOutputOf;

namespace {
// 862d9f3ce00c9c80, gameplay (words 0-23; the rest of the 144 bytes is zero here)
constexpr uint32_t kBlock[36] = {0x8d3, 0x4f7, 0x8d3, 0x4f7, 0xf00, 0x870, 0xf00, 0x870, 0x8d3, 0x4f7, 0xf00, 0x870,
                                 0xb4000000, 0x41200000, 0x3f4f40f2, 0x3ee937c0, 0x3ed00000, 0x3eb425ee, 0xbdc00000,
                                 0x3c97b440, 0x3f800000, 0x3f800000, 0x3f16999a, 0x3f16a315};
// the 64-byte block of the downsample pass 3074088f69a155d0
constexpr uint32_t kOther[16] = {0x403e44a0, 0x11, 0x2, 0, 0xc2efbe60, 0x1e, 0xc2efa860, 0x1e,
                                 0x800ccf60, 0x10, 0x320, 0x1c8, 0xf00, 0x870, 0xf00, 0x870};
// rygpu: a synthetic FidelityFX SDK 1.0 "FSR 3.0" block (FSR 2.2 layout) of a
// dynamic-resolution frame: render 1280x720 inside 1440x810 maximum render
// targets, display 1440x810, luma mip 80x45 at level 4, frame index 100, jitter
// (0.25, -0.375) px, motion scale 1/1280, 1/720 (pixels -> UV), downscale
// 1280/1440, no jitter cancellation, pre-exposure 1.5 (words 0-25 of 128
// bytes).
uint32_t F(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  return u;
}
void MakeBlock30(uint32_t *b) {
  const uint32_t w[26] = {1280,
                          720,
                          1440,
                          810,
                          1440,
                          810,
                          1440,
                          810,
                          80,
                          45,
                          4,
                          100,
                          F(-1e-7f),
                          F(0.1f),
                          F(0.8f),
                          F(0.45f),
                          F(0.25f),
                          F(-0.375f),
                          F(1.0f / 1280.0f),
                          F(1.0f / 720.0f),
                          F(1280.0f / 1440.0f),
                          F(720.0f / 810.0f),
                          0,
                          0,
                          F(1.5f),
                          F(1.5f)};
  std::memset(b, 0, 128);
  std::memcpy(b, w, sizeof(w));
}
} // namespace

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                   \
	do {                                                                                           \
		g_checks++;                                                                                \
		if (!(c)) {                                                                                \
			g_failed++;                                                                            \
			std::printf("FAILED line %d: %s\n", __LINE__, #c);                                     \
		}                                                                                          \
	} while (0)

int main() {
	Fsr3Frame f;
	CHECK(ParseFsr3Constants(kBlock, 144, f));
	CHECK(f.in_w == 2259u && f.in_h == 1271u && f.out_w == 3840u && f.out_h == 2160u);
	CHECK(f.max_w == 2259u && f.max_h == 1271u);
	CHECK(f.jitter[0] == 0.40625f && f.jitter[1] > 0.3518f && f.jitter[1] < 0.3519f);
	CHECK(f.mv_scale[0] == 1.0f && f.mv_scale[1] == 1.0f);
	CHECK(!ParseFsr3Constants(kOther, 64, f));
	uint32_t zero[36] {};
	CHECK(!ParseFsr3Constants(zero, 144, f));
	uint32_t bad[36];
	std::memcpy(bad, kBlock, sizeof(bad));
	bad[10] = 2560; // upscale size != max upscale size
	CHECK(!ParseFsr3Constants(bad, 144, f));
	std::memcpy(bad, kBlock, sizeof(bad));
	bad[16] = 0x40400000; // jitter 3 px
	CHECK(!ParseFsr3Constants(bad, 144, f));
	CHECK(!ParseFsr3Constants(kBlock, 64, f));
	CHECK(!ParseFsr3Constants(nullptr, 144, f));
	// mfxreact: previous jitter and the (unverified) frame index word are parsed from the block
	{
		Fsr3Frame g;
		uint32_t  b[36];
		std::memcpy(b, kBlock, sizeof(b));
		b[31] = 77;
		CHECK(ParseFsr3Constants(b, 144, g));
		CHECK(g.prev_jitter[0] == -0.09375f && g.word31 == 77u);
		CHECK(ParseFsr3Constants(b, 96, g) && g.word31 == 0u); // a short block carries no word 31
	}
	// the mask picker: the render-size 8-bit image the dispatch only reads (Accumulate: RGBA8 render size,
	// the 4K R8 lock images and written images are no candidates)
	{
		const MaskCandidate c[] = {{0, 1152, 648, MaskFormat::Other, false}, {2, 1280, 720, MaskFormat::RGBA8, false},
		                           {6, 3840, 2160, MaskFormat::R8, false},   {11, 3840, 2160, MaskFormat::R8, true},
		                           {5, 1280, 720, MaskFormat::R8, true},     {7, 1280, 720, MaskFormat::R8, false}};
		CHECK(PickReactiveMask(c, 6, 1280, 720, -1) == 1); // RGBA8 beats R8
		CHECK(PickReactiveMask(c, 6, 1280, 720, 7) == 5);  // override picks binding 7
		CHECK(PickReactiveMask(c, 6, 1280, 720, 5) == -1); // an override that is written / not a candidate: none
		CHECK(PickReactiveMask(c, 6, 1920, 1080, -1) == -1);
		CHECK(PickReactiveMask(c, 0, 1280, 720, -1) == -1);
		CHECK(PickReactiveMask(nullptr, 0, 1280, 720, -1) == -1);
	}
	// channel choice and the single-channel conversion (the model of KK's fx_react kernel)
	CHECK(ReactiveChannel(nullptr, MaskFormat::RGBA8) == 4u && ReactiveChannel("max", MaskFormat::RG8) == 4u);
	CHECK(ReactiveChannel("r", MaskFormat::RGBA8) == 0u && ReactiveChannel("g", MaskFormat::RGBA8) == 1u);
	CHECK(ReactiveChannel("b", MaskFormat::RGBA8) == 2u && ReactiveChannel("a", MaskFormat::RGBA8) == 3u);
	CHECK(ReactiveChannel("g", MaskFormat::R8) == 0u && ReactiveChannel("a", MaskFormat::RG8) == 4u); // R8 has one channel
	{
		const float px[4] = {0.25f, 0.75f, 0.1f, 0.9f};
		CHECK(ReactiveValue(px, 0, 1.0f) == 0.25f && ReactiveValue(px, 1, 1.0f) == 0.75f);
		CHECK(ReactiveValue(px, 4, 1.0f) == 0.75f);           // max(r, g)
		CHECK(ReactiveValue(px, 3, 2.0f) == 1.0f);            // saturates
		CHECK(ReactiveValue(px, 0, 0.5f) == 0.125f);
		const float neg[4] = {-0.5f, 0, 0, 0};
		CHECK(ReactiveValue(neg, 0, 1.0f) == 0.0f);
	}
	// history restart from the block
	{
		Fsr3ResetTracker t;
		Fsr3Frame        fr;
		fr.jitter[0] = 0.1f; fr.jitter[1] = 0.2f; fr.prev_jitter[0] = 0.0f; fr.prev_jitter[1] = 0.0f; fr.word31 = 5;
		CHECK(!t.Observe(fr, false)); // first frame: nothing to compare
		// consecutive frames with a matching previous jitter and a counting index: no reset; the index is
		// only trusted after 8 steps
		for (uint32_t i = 0; i < 9; i++) {
			Fsr3Frame nx;
			nx.prev_jitter[0] = fr.jitter[0]; nx.prev_jitter[1] = fr.jitter[1];
			nx.jitter[0] = 0.01f * static_cast<float>(i); nx.jitter[1] = -0.02f * static_cast<float>(i);
			nx.word31 = fr.word31 + 1;
			CHECK(!t.Observe(nx, true));
			fr = nx;
		}
		CHECK(t.index_run == 9u);
		Fsr3Frame cut;  // camera cut: the plugin restarts its frame counter
		cut.prev_jitter[0] = fr.jitter[0]; cut.prev_jitter[1] = fr.jitter[1]; cut.word31 = 0;
		CHECK(t.Observe(cut, true));
		CHECK(t.index_breaks == 1u && t.index_run == 0u);
		Fsr3Frame jb;   // previous jitter not the one we saw: a frame was missing
		jb.prev_jitter[0] = 0.5f; jb.prev_jitter[1] = 0.5f; jb.word31 = cut.word31 + 1;
		CHECK(t.Observe(jb, true) && t.jitter_breaks == 1u);
		Fsr3Frame gap;  // not the next flip: the caller resets (p.cut); the tracker just re-bases
		gap.prev_jitter[0] = 9.0f; gap.word31 = 1000;
		CHECK(!t.Observe(gap, false));
	}
	{
		// a word 31 that never counts is never trusted: constant garbage must not reset every frame
		Fsr3ResetTracker t;
		Fsr3Frame        fr;
		fr.word31 = 0x3f800000;
		bool any = false;
		for (int i = 0; i < 50; i++) {
			any = any || t.Observe(fr, true);
		}
		CHECK(!any && t.index_breaks == 0u);
		// a word that counts up but wraps once trusted does reset once
		Fsr3ResetTracker u;
		Fsr3Frame        g;
		for (uint32_t i = 0; i < 12; i++) {
			g.word31 = 100 + i;
			CHECK(!u.Observe(g, true));
		}
		g.word31 = 3;
		CHECK(u.Observe(g, true));
	}
        // rygpu: the FSR 3.0 block
        {
          uint32_t b[32];
          MakeBlock30(b);
          Fsr3Frame g;
          CHECK(ParseFsr30Constants(b, 128, g));
          CHECK(g.in_w == 1280u && g.in_h == 720u && g.max_w == 1440u &&
                g.max_h == 810u && g.out_w == 1440u && g.out_h == 810u);
          CHECK(g.jitter[0] == 0.25f && g.jitter[1] == -0.375f &&
                !g.has_prev_jitter && g.word31 == 100u);
          CHECK(g.mv_scale[0] == 1.0f / 1280.0f &&
                g.mv_scale[1] == 1.0f / 720.0f);
          CHECK(g.mv_cancel[0] == 0.0f && g.mv_cancel[1] == 0.0f &&
                g.pre_exposure == 1.5f);
          CHECK(g.depth_inverted); // word 12 = -1e-7: inverted infinite depth
          {
            uint32_t c[32];
            MakeBlock30(c);
            c[12] =
                F(1.0001f); // standard depth range: -c of the projection ~ 1
            Fsr3Frame h;
            CHECK(ParseFsr30Constants(c, 128, h) && !h.depth_inverted);
            c[12] = F(-0.0004f); // inverted finite range: near / (far - near),
                                 // negated
            CHECK(ParseFsr30Constants(c, 128, h) && h.depth_inverted);
          }
          CHECK(ParseFsr30Constants(b, 96, g) &&
                g.pre_exposure == 1.0f); // 24 words: no pre-exposure word
          // the layouts never cross: a 3.1 block is no 3.0 block and a 3.0
          // block no 3.1 block
          CHECK(!ParseFsr30Constants(kBlock, 144, g));
          CHECK(!ParseFsr3Constants(b, 128, g));
          CHECK(!ParseFsr30Constants(kOther, 64, g));
          uint32_t zero[32]{};
          CHECK(!ParseFsr30Constants(zero, 128, g));
          CHECK(!ParseFsr30Constants(nullptr, 128, g));
          CHECK(!ParseFsr30Constants(b, 92, g) &&
                !ParseFsr30Constants(b, 260, g));
          // one wrong field at a time
          const auto bad = [&](int word, uint32_t value) {
            uint32_t c[32];
            MakeBlock30(c);
            c[word] = value;
            Fsr3Frame h;
            return !ParseFsr30Constants(c, 128, h);
          };
          CHECK(bad(0, 1500)); // render wider than the max render size
          CHECK(bad(
              6, 1200)); // input colour resource narrower than the render size
          CHECK(bad(2, 1200));     // max render narrower than the render size
          CHECK(bad(4, 1200));     // display narrower than the render size
          CHECK(bad(1, 0));        // zero size
          CHECK(bad(5, 9000));     // absurd size
          CHECK(bad(10, 3840));    // a FSR 3.1 word 10 (max upscale width)
          CHECK(bad(8, 2000));     // luma mip larger than the max render size
          CHECK(bad(16, F(3.0f))); // jitter of 3 px
          CHECK(bad(18, 0));       // no motion scale
          CHECK(bad(20, F(1.0f))); // downscale factor not render / display
          CHECK(bad(17, 0x7fc00000u)); // NaN jitter
          CHECK(bad(22, F(5.0f)));     // jitter cancellation outside one UV
          CHECK(!bad(11, 0)); // frame index 0 (after a reset) is a valid block
          CHECK(
              !bad(24, 0)); // a zero pre-exposure word is ignored (taken as 1)
          {
            uint32_t c[32];
            MakeBlock30(c);
            c[24] = 0;
            Fsr3Frame h;
            CHECK(ParseFsr30Constants(c, 128, h) && h.pre_exposure == 1.0f);
          }
          // no dynamic resolution (render == max == display) parses too
          {
            uint32_t c[32];
            MakeBlock30(c);
            c[0] = 1440;
            c[1] = 810;
            c[20] = F(1.0f);
            c[21] = F(1.0f);
            Fsr3Frame h;
            CHECK(ParseFsr30Constants(c, 128, h) && h.in_w == 1440u &&
                  h.out_w == 1440u);
          }
        }
        // rygpu: the 3.0 block carries no previous jitter: the tracker follows
        // the frame index only
        {
          Fsr3ResetTracker t;
          Fsr3Frame g;
          g.has_prev_jitter = false;
          for (uint32_t i = 0; i < 12; i++) {
            g.jitter[0] =
                0.1f * static_cast<float>(
                           i % 3); // jitter changes every frame: never a break
            g.word31 = 7 + i;
            CHECK(!t.Observe(g, true));
          }
          CHECK(t.jitter_breaks == 0u);
          g.word31 = 0; // FSR reset its frame counter
          CHECK(t.Observe(g, true) && t.index_breaks == 1u);
        }
        // rygpu: role list
        {
          UeRoles r;
          CHECK(ParseUeRoles("color=a1b2c3d4e5f60718:2,depth=a1b2c3d4e5f60718:"
                             "1,motion=a1b2c3d4e5f60718:0,"
                             "output=0f1e2d3c4b5a6978:9,keep=a1b2c3d4e5f60718,"
                             "keep=1234567890abcdef",
                             r));
          CHECK(r.color.hash == 0xa1b2c3d4e5f60718ull && r.color.binding == 2 &&
                r.depth.binding == 1 && r.motion.binding == 0 &&
                r.output.hash == 0x0f1e2d3c4b5a6978ull &&
                r.output.binding == 9);
          CHECK(r.keep_count == 2u && r.Keeps(0xa1b2c3d4e5f60718ull) &&
                r.Keeps(0x1234567890abcdefull) &&
                !r.Keeps(0x0f1e2d3c4b5a6978ull));
          CHECK(!r.reactive.Set());
          CHECK(ParseUeRoles("color=1:0,motion=2:3,output=3:4", r) &&
                !r.depth.Set());                           // depth optional
          CHECK(!ParseUeRoles("color=1:0,motion=2:3", r)); // no output
          CHECK(!ParseUeRoles("color=1:0,motion=2:3,output=3:4,colour=1:2",
                              r)); // unknown role
          CHECK(!ParseUeRoles("color=1:0,motion=2:3,output=3:4,color=1:2",
                              r)); // role twice
          CHECK(!ParseUeRoles("color=1:x,motion=2:3,output=3:4",
                              r)); // bad binding
          CHECK(!ParseUeRoles("color=1:64,motion=2:3,output=3:4",
                              r)); // binding out of range
          CHECK(
              !ParseUeRoles("color=1,motion=2:3,output=3:4", r)); // no binding
          CHECK(
              !ParseUeRoles("color=0:1,motion=2:3,output=3:4", r)); // zero hash
          CHECK(!ParseUeRoles("color=1:0,motion=2:3,output=3:4,keep=5:1",
                              r)); // keep takes no binding
          CHECK(
              !ParseUeRoles("color=1:0;motion=2:3,output=3:4", r)); // separator
          CHECK(!ParseUeRoles("", r) && !ParseUeRoles(nullptr, r));
          CHECK(!ParseUeRoles("color=1:0,motion=2:3,output=3:4,keep=1,keep=2,"
                              "keep=3,keep=4,keep=5,keep=6,keep=7,"
                              "keep=8,keep=9",
                              r)); // more than 8 keeps
        }
        // rygpu: motion role with ":uv" (FSR's dilated vectors), only for
        // motion
        {
          UeRoles r;
          CHECK(ParseUeRoles(
              "color=1:6,depth=1:1,motion=1:3:uv,output=2:13,keep=1", r));
          CHECK(r.motion.uv && r.motion.binding == 3 && !r.color.uv &&
                r.Keeps(1));
          CHECK(ParseUeRoles("color=1:6,motion=1:3,output=2:13", r) &&
                !r.motion.uv);
          CHECK(!ParseUeRoles("color=1:6:uv,motion=1:3,output=2:13",
                              r)); // uv only for motion
          CHECK(!ParseUeRoles("color=1:6,motion=1:3:uvx,output=2:13", r));
          CHECK(!ParseUeRoles("color=1:6,motion=1::uv,output=2:13", r));
        }
        // rygpu: the block inline in a resource table at any word offset
        {
          uint32_t table[64];
          for (uint32_t i = 0; i < 64; i++) {
            table[i] =
                0x40000000u + i * 0x1000u; // address-like words around it
          }
          uint32_t b[32];
          MakeBlock30(b);
          std::memcpy(table + 17, b, 26 * 4);
          Fsr3Frame g;
          CHECK(FindFsr30Block(table, 64, g) == 17 && g.in_w == 1280u &&
                g.out_w == 1440u);
          CHECK(FindFsr30Block(table, 17 + 24, g) ==
                17); // exactly 24 words left: still a block
          CHECK(FindFsr30Block(table, 17 + 23, g) == -1); // 23 words: too short
          CHECK(FindFsr30Block(table, 17, g) == -1); // cut before the block
          CHECK(FindFsr30Block(nullptr, 64, g) == -1);
          uint32_t none[64];
          for (uint32_t i = 0; i < 64; i++) {
            none[i] = i * 37u;
          }
          CHECK(FindFsr30Block(none, 64, g) == -1);
          std::memcpy(table, b, 26 * 4); // two blocks: the first one wins
          CHECK(FindFsr30Block(table, 64, g) == 0);
        }
        // rygpu: the block behind a 64-bit guest address in the table
        // (Snowdrop: table words 0-1 and 2-3 are addresses 0x40_88c4_9400 /
        // 0x40_88c4_9300); the reader maps only the block's 128 bytes
        {
          uint32_t blk[32];
          MakeBlock30(blk);
          uint32_t other[32]{};
          const uint64_t a_blk = 0x4088c49300ull, a_other = 0x4088c49400ull;
          int reads_unmapped = 0;
          const auto read = [&](uint64_t addr,
                                size_t bytes) -> const uint32_t * {
            if (bytes != 128)
              return nullptr;
            if (addr == a_blk)
              return blk;
            if (addr == a_other)
              return other;
            reads_unmapped++;
            return nullptr; // not mapped: must never be dereferenced
          };
          const uint32_t table[8] = {0x88c49400u, 0x40u,  0x88c49300u, 0x40u,
                                     0x2d3u,      0x2ddu, 0x5a0u,      0x32au};
          Fsr3Frame g;
          CHECK(FindFsr30Pointer(table, 8, read, g) == 2 && g.in_w == 1280u &&
                g.jitter[0] == 0.25f);
          CHECK(FindFsr30Pointer(table, 8, read, g, 2) ==
                2); // the hint is tried first
          CHECK(FindFsr30Pointer(table, 8, read, g, 6) ==
                2); // a stale hint falls back to the scan
          CHECK(FindFsr30Pointer(table, 2, read, g) ==
                -1); // only the address of another buffer
          CHECK(FindFsr30Pointer(nullptr, 8, read, g) == -1);
          const uint32_t unaligned[2] = {0x88c49302u, 0x40u};
          CHECK(FindFsr30Pointer(unaligned, 2, read, g) ==
                -1); // not 4-byte aligned: not tried
          const uint32_t high[2] = {0x88c49300u, 0x1000u};
          CHECK(FindFsr30Pointer(high, 2, read, g) ==
                -1); // above 2^40: not tried
          MakeBlock30(blk);
          blk[0] = 5000; // the pointed-to bytes are no block: none
          CHECK(FindFsr30Pointer(table, 8, read, g) == -1);
          MakeBlock30(blk);
          const uint32_t with_unmapped[4] = {0x10000000u, 0x41u, 0x88c49300u,
                                             0x40u};
          CHECK(FindFsr30Pointer(with_unmapped, 4, read, g) == 2);
          CHECK(
              reads_unmapped ==
              1); // the unmapped candidate was asked about, never dereferenced
        }
        // rygpu: colour formats MetalFX may take (float / unorm colour),
        // integer views refused
        CHECK(UpscaleColourFormatOk(122) && UpscaleColourFormatOk(97) &&
              UpscaleColourFormatOk(37));
        CHECK(UpscaleColourFormatOk(58) && UpscaleColourFormatOk(64) &&
              UpscaleColourFormatOk(44));
        CHECK(!UpscaleColourFormatOk(98) /* R32_UINT */ &&
              !UpscaleColourFormatOk(0) &&
              !UpscaleColourFormatOk(95) /* R16G16B16A16_UINT */);
        // rygpu: content inside a larger texture, one texture size for all
        // inputs
        CHECK(ContentFits(1440, 810, 1280, 720, 1440, 810));
        CHECK(ContentFits(1440, 810, 1440, 810, 1440, 810));
        CHECK(!ContentFits(1440, 810, 1500, 720, 1440,
                           810)); // content wider than the texture
        CHECK(!ContentFits(1280, 720, 1280, 720, 1440,
                           810)); // not the colour texture's size
        CHECK(!ContentFits(1440, 810, 0, 720, 1440, 810));
        // rygpu: jitter cancellation -> the KK motion fix bias (texture units)
        CHECK(MotionBiasFromCancel(0.0f, 0.5f) == 0.0f);
        CHECK(MotionBiasFromCancel(0.25f, 0.5f) == 0.5f);
        CHECK(MotionBiasFromCancel(0.25f, 0.0f) == 0.0f);
        CHECK(MotionBiasFromCancel(1.0f, 1e-38f) == 0.0f ||
              std::isfinite(MotionBiasFromCancel(1.0f, 1e-38f)));
        // The FSR 3.0 pass's second output: a copy of the first; a stand-in
        // of a few texels where the title asks for none; of another kind:
        // the title's own pass. (Vulkan formats: 122 the output's, 97 the
        // history's, 37 the stand-in's.)
        {
          using enum SecondOutput;
          CHECK(SecondOutputOf(true, 1440, 810, 122, 1440, 810, 122) == Copy);
          CHECK(SecondOutputOf(true, 4, 4, 37, 1440, 810, 122) == None);
          CHECK(SecondOutputOf(true, 16, 16, 122, 1440, 810, 122) == None);
          CHECK(SecondOutputOf(false, 1440, 810, 122, 1440, 810, 122) == None);
          CHECK(SecondOutputOf(true, 0, 0, 0, 1440, 810, 122) == None);
          CHECK(SecondOutputOf(true, 1440, 810, 97, 1440, 810, 122) == Own);
          CHECK(SecondOutputOf(true, 1920, 1080, 122, 1440, 810, 122) == Own);
          CHECK(SecondOutputOf(true, 720, 405, 122, 1440, 810, 122) == Own);
          CHECK(SecondOutputOf(true, 1440, 16, 122, 1440, 810, 122) == Own);
          CHECK(SecondOutputOf(true, 17, 4, 37, 1440, 810, 122) == Own);
          // As large as a stand-in itself: still the same picture.
          CHECK(SecondOutputOf(true, 16, 16, 122, 16, 16, 122) == Copy);
          // The title asks for it in one frame and not in the next: each
          // frame by itself.
          for (int frame = 0; frame < 6; frame++) {
            const bool asks = frame % 2 != 0;
            CHECK(SecondOutputOf(true, asks ? 1440 : 4, asks ? 810 : 4,
                                 asks ? 122 : 37, 1440, 810,
                                 122) == (asks ? Copy : None));
          }
        }
        std::printf("metalfx_ue_tests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
