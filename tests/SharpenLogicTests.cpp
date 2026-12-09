// v149sharp (sharpenLogic.h): KYTY_SHARPEN parsing, which pass outputs are
// taken, and the CPU reference of the contrast-adaptive sharpen kernel
// (gpu_cas_sharpen.comp) on synthetic images. No GPU. Standalone:
//   clang++ -std=c++20 -O2 -Isrc tests/SharpenLogicTests.cpp -o
//   /tmp/sharpenlogic && /tmp/sharpenlogic
// CMake target: sharpen_logic_tests.
#include "graphics/host_gpu/renderer/sharpenLogic.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string_view>
#include <vector>

using namespace Libs::Graphics::Sharpen;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                               \
  do {                                                                         \
    g_checks++;                                                                \
    if (!(c)) {                                                                \
      g_failed++;                                                              \
      std::printf("FAILED line %d: %s\n", __LINE__, #c);                       \
    }                                                                          \
  } while (0)

static bool Near(float a, float b, float tolerance) {
  return std::fabs(a - b) <= tolerance;
}

// Deterministic pseudo-random numbers in [0, 1) (no <random>: identical on
// every platform).
static uint32_t g_seed = 12345u;
static float Rand01() {
  g_seed = g_seed * 1664525u + 1013904223u;
  return static_cast<float>(g_seed >> 8) / 16777216.0f;
}

using Image = std::vector<float>;

static Image Flat(uint32_t w, uint32_t h, float r, float g, float b,
                  float a = 1.0f) {
  Image img(static_cast<size_t>(w) * h * 4);
  for (size_t i = 0; i < img.size(); i += 4) {
    img[i] = r;
    img[i + 1] = g;
    img[i + 2] = b;
    img[i + 3] = a;
  }
  return img;
}

static float &At(Image &img, uint32_t w, uint32_t x, uint32_t y, uint32_t ch) {
  return img[(static_cast<size_t>(y) * w + x) * 4 + ch];
}
static float Val(const Image &img, uint32_t w, uint32_t x, uint32_t y,
                 uint32_t ch) {
  return img[(static_cast<size_t>(y) * w + x) * 4 + ch];
}

// A soft vertical edge: dark on the left, bright on the right, a 6-texel
// smoothstep in between (the look of an upscaled, slightly blurred edge).
static Image SoftEdge(uint32_t w, uint32_t h, float dark, float bright) {
  Image img = Flat(w, h, dark, dark, dark);
  for (uint32_t y = 0; y < h; y++) {
    for (uint32_t x = 0; x < w; x++) {
      const float u =
          std::clamp((static_cast<float>(x) - 5.0f) / 6.0f, 0.0f, 1.0f);
      const float t = u * u * (3.0f - 2.0f * u);
      for (uint32_t ch = 0; ch < 3; ch++) {
        At(img, w, x, y, ch) = dark + (bright - dark) * t;
      }
    }
  }
  return img;
}

// The steepest step between neighbouring texels of row y, channel 0.
static float MaxStep(const Image &img, uint32_t w, uint32_t y) {
  float best = 0.0f;
  for (uint32_t x = 0; x + 1 < w; x++) {
    const float a = img[(static_cast<size_t>(y) * w + x) * 4];
    const float b = img[(static_cast<size_t>(y) * w + x + 1) * 4];
    best = std::max(best, std::fabs(b - a));
  }
  return best;
}

// Every output channel inside the min / max of its 5-texel input neighbourhood
// (border clamped).
static bool InsideNeighbourhood(const Image &in, const Image &out, uint32_t w,
                                uint32_t h) {
  const auto v = [&](int x, int y, int ch) {
    x = std::clamp(x, 0, static_cast<int>(w) - 1);
    y = std::clamp(y, 0, static_cast<int>(h) - 1);
    return in[(static_cast<size_t>(y) * w + static_cast<size_t>(x)) * 4 + ch];
  };
  for (int y = 0; y < static_cast<int>(h); y++) {
    for (int x = 0; x < static_cast<int>(w); x++) {
      for (int ch = 0; ch < 3; ch++) {
        const float lo =
            std::min({v(x, y, ch), v(x - 1, y, ch), v(x + 1, y, ch),
                      v(x, y - 1, ch), v(x, y + 1, ch)});
        const float hi =
            std::max({v(x, y, ch), v(x - 1, y, ch), v(x + 1, y, ch),
                      v(x, y - 1, ch), v(x, y + 1, ch)});
        const float o =
            out[(static_cast<size_t>(y) * w + static_cast<size_t>(x)) * 4 + ch];
        if (!(o >= lo && o <= hi)) {
          std::printf("  outside at %d,%d ch %d: %g not in [%g, %g]\n", x, y,
                      ch, o, lo, hi);
          return false;
        }
      }
    }
  }
  return true;
}

int main() {
  // ---- KYTY_SHARPEN parsing (gate on/off)
  {
    CHECK(!ParseConfig(nullptr).on); // unset = off
    CHECK(!ParseConfig("").on);
    CHECK(!ParseConfig("0").on);
    CHECK(!ParseConfig("off").on);
    CHECK(!ParseConfig("1").on);
    const auto def = ParseConfig("cas");
    CHECK(def.on && def.strength == kDefaultStrength);
    const auto mid = ParseConfig("cas:0.4");
    CHECK(mid.on && Near(mid.strength, 0.4f, 1e-6f));
    const auto top = ParseConfig("cas:1");
    CHECK(top.on && top.strength == 1.0f);
    const auto low = ParseConfig("cas:0.05");
    CHECK(low.on && Near(low.strength, 0.05f, 1e-6f));
    CHECK(!ParseConfig("cas:0").on); // strength 0 = off
    CHECK(!ParseConfig("cas:0.0").on);
    CHECK(!ParseConfig("cas:-0.2").on); // out of range
    CHECK(!ParseConfig("cas:1.5").on);
    CHECK(!ParseConfig("cas:1.0001").on);
    CHECK(!ParseConfig("cas:").on); // no number
    CHECK(!ParseConfig("cas:x").on);
    CHECK(!ParseConfig("cas:0.5x").on); // trailing text
    CHECK(!ParseConfig("cas:nan").on);
    CHECK(!ParseConfig("cas:inf").on);
    CHECK(!ParseConfig("casx").on);
    CHECK(!ParseConfig("cas 0.5").on);
    CHECK(!ParseConfig("rcas:0.5").on);
    CHECK(!ParseConfig("CAS:0.5").on);
  }

  // ---- which pass draws: only the known pass at a supported layout, only
  // while the game draws it
  {
    CHECK(AppliesToPass(true, true, true, false, false));
    CHECK(!AppliesToPass(false, true, true, false, false)); // KYTY_SHARPEN off
    CHECK(!AppliesToPass(true, false, true, false, false)); // another shader
    CHECK(!AppliesToPass(true, true, false, false,
                         false)); // another layout (input/blit/UE)
    CHECK(!AppliesToPass(true, true, true, true,
                         false)); // MetalFX upscales instead
    CHECK(!AppliesToPass(true, true, true, false, true)); // frame generation on
  }

  // ---- the start-up build: with the sharpen on, and in every cache prepare
  // run even with it off (a cache prepared under another upscaling setting
  // already holds the pipeline), never in a play run with it off
  {
    CHECK(PrepareRun("1"));
    CHECK(PrepareRun("2"));
    CHECK(!PrepareRun(nullptr));
    CHECK(!PrepareRun(""));
    CHECK(!PrepareRun("0"));
    CHECK(!PrepareRun("x"));
    CHECK(BuildAtStartup(true, false));
    CHECK(BuildAtStartup(false, true));
    CHECK(BuildAtStartup(true, true));
    CHECK(!BuildAtStartup(false, false));
  }

  // ---- the output image the kernel can write
  {
    CHECK(OutputEligible(true, true, true, 2432, 1368) == Skip::None);
    CHECK(OutputEligible(false, true, true, 2432, 1368) == Skip::Format);
    CHECK(OutputEligible(true, false, true, 2432, 1368) == Skip::Shape);
    CHECK(OutputEligible(true, true, true, 1, 1368) == Skip::Shape);
    CHECK(OutputEligible(true, true, true, 2432, 1) == Skip::Shape);
    CHECK(OutputEligible(true, true, false, 2432, 1368) == Skip::Usage);
    CHECK(std::string_view(SKIP_NAMES[static_cast<size_t>(Skip::Feedback)]) ==
          "feedback");
  }

  // ---- feedback guard: the pass must not read the image sharpened last
  {
    const uint64_t bound[3] = {0x100000005ull, 0x100000009ull, 0x20000000aull};
    CHECK(!ReadsSharpenedImage(bound, 3, 0)); // nothing sharpened yet
    CHECK(!ReadsSharpenedImage(bound, 3, 0x100000007ull)); // another image
    CHECK(ReadsSharpenedImage(bound, 3, 0x100000009ull));
    CHECK(!ReadsSharpenedImage(bound, 3,
                               0x10000000aull)); // same index, other generation
    CHECK(!ReadsSharpenedImage(nullptr, 0, 0x100000009ull));
  }

  // ---- kernel: a flat image stays flat, bit for bit (LDR, HDR, very dark,
  // coloured)
  {
    const float values[][3] = {{0.5f, 0.5f, 0.5f},
                               {37.5f, 12.0f, 3.25f},
                               {0.001f, 0.002f, 0.003f},
                               {1.0f, 0.0f, 0.25f},
                               {65504.0f, 1.0f, 0.0f}};
    for (const auto &v : values) {
      const Image in = Flat(9, 7, v[0], v[1], v[2], 0.75f);
      const Image out = CasReference(in.data(), 9, 7, 1.0f);
      CHECK(out == in);
    }
  }

  // ---- kernel: edge contrast increases, monotonically with the strength,
  // without overshoot
  {
    const uint32_t w = 20, h = 6;
    for (const float scale :
         {1.0f, 8.0f, 0.01f}) { // LDR, HDR, dark: the same picture
      const Image in = SoftEdge(w, h, 0.2f * scale, 0.8f * scale);
      const Image s025 = CasReference(in.data(), w, h, 0.25f);
      const Image s050 = CasReference(in.data(), w, h, 0.5f);
      const Image s100 = CasReference(in.data(), w, h, 1.0f);
      const float base = MaxStep(in, w, 3);
      CHECK(MaxStep(s025, w, 3) > base);
      CHECK(MaxStep(s050, w, 3) > MaxStep(s025, w, 3));
      CHECK(MaxStep(s100, w, 3) > MaxStep(s050, w, 3));
      // the dark foot of the ramp gets darker, the bright side brighter (the
      // contrast is measured in the local display space, so the turn sits
      // nearer the dark side)
      CHECK(Val(s050, w, 6, 3, 0) < Val(in, w, 6, 3, 0));
      CHECK(Val(s050, w, 9, 3, 0) > Val(in, w, 9, 3, 0));
      // far from the edge: unchanged
      CHECK(Val(s100, w, 1, 3, 0) == Val(in, w, 1, 3, 0));
      CHECK(Val(s100, w, 18, 3, 0) == Val(in, w, 18, 3, 0));
      CHECK(InsideNeighbourhood(in, s025, w, h));
      CHECK(InsideNeighbourhood(in, s050, w, h));
      CHECK(InsideNeighbourhood(in, s100, w, h));
    }
  }

  // ---- kernel: no overshoot beyond the 5-texel min / max, on noise at every
  // strength (clamps)
  {
    const uint32_t w = 33, h = 17;
    for (const float range : {1.0f, 40.0f, 0.004f}) {
      Image in(static_cast<size_t>(w) * h * 4);
      for (size_t i = 0; i < in.size(); i++) {
        in[i] = (i % 4 == 3) ? Rand01() : Rand01() * range;
      }
      for (const float strength : {0.1f, 0.5f, 1.0f}) {
        const Image out = CasReference(in.data(), w, h, strength);
        CHECK(InsideNeighbourhood(in, out, w, h));
        bool alpha_kept = true, finite = true;
        for (size_t i = 0; i < out.size(); i++) {
          alpha_kept = alpha_kept && (i % 4 != 3 || out[i] == in[i]);
          finite = finite && std::isfinite(out[i]);
        }
        CHECK(alpha_kept);
        CHECK(finite);
      }
    }
  }

  // ---- kernel: scale-invariant (an exposure change scales the result, nothing
  // else)
  {
    const uint32_t w = 16, h = 16;
    Image in(static_cast<size_t>(w) * h * 4);
    for (size_t i = 0; i < in.size(); i++) {
      in[i] = 0.05f + Rand01();
    }
    Image scaled = in;
    for (size_t i = 0; i < scaled.size(); i++) {
      scaled[i] = (i % 4 == 3) ? in[i] : in[i] * 16.0f;
    }
    const Image a = CasReference(in.data(), w, h, 0.5f);
    const Image b = CasReference(scaled.data(), w, h, 0.5f);
    bool ok = true;
    for (size_t i = 0; i < a.size(); i++) {
      if (i % 4 != 3) {
        ok = ok && Near(b[i], a[i] * 16.0f, 1e-4f * std::max(1.0f, b[i]));
      }
    }
    CHECK(ok);
  }

  // ---- kernel: contrast-adaptive: a neighbourhood that spans the full local
  // range is left alone
  {
    const Rgb c{0.5f, 0.5f, 0.5f}, dark{0.0f, 0.0f, 0.0f},
        bright{1.0f, 1.0f, 1.0f};
    const Rgb v = CasTexel(c, dark, bright, c, c, 1.0f); // T range 1 -> gain 0
    CHECK(v.r == c.r && v.g == c.g && v.b == c.b);
    // a local maximum is already at the neighbourhood max: the clamp keeps it
    // (no halo)
    const Rgb lo{0.45f, 0.45f, 0.45f}, hi{0.55f, 0.55f, 0.55f},
        side{0.48f, 0.48f, 0.48f};
    const Rgb dot = CasTexel(hi, lo, lo, lo, lo, 0.5f);
    CHECK(dot.r == hi.r);
    // a texel on a faint ramp moves away from its neighbours' mean, inside
    // their range
    const Rgb ramp = CasTexel(Rgb{0.5f, 0.5f, 0.5f}, lo, hi, side, side, 0.5f);
    CHECK(ramp.r > 0.5f && ramp.r <= 0.55f);
    // the same texel next to a much brighter light: the larger local range
    // lowers the gain
    const Rgb near_light = CasTexel(Rgb{0.5f, 0.5f, 0.5f}, lo, hi, side,
                                    Rgb{4.0f, 4.0f, 4.0f}, 0.5f);
    CHECK(near_light.r - 0.5f < ramp.r - 0.5f);
  }

  // ---- kernel: black, negative and non-finite neighbourhoods are copied
  // unchanged
  {
    const Rgb c{0.3f, 0.6f, 0.9f}, n{0.1f, 0.2f, 0.3f};
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const Rgb zero{0.0f, 0.0f, 0.0f};
    const Rgb v0 = CasTexel(zero, zero, zero, zero, zero, 1.0f);
    CHECK(v0.r == 0.0f && v0.g == 0.0f && v0.b == 0.0f);
    const Rgb v1 = CasTexel(c, n, Rgb{inf, 0.0f, 0.0f}, n, n, 1.0f);
    CHECK(v1.r == c.r && v1.g == c.g && v1.b == c.b);
    const Rgb v2 = CasTexel(c, n, Rgb{nan, 0.0f, 0.0f}, n, n, 1.0f);
    CHECK(v2.r == c.r && v2.g == c.g && v2.b == c.b);
    const Rgb v3 = CasTexel(c, n, Rgb{-0.5f, 0.0f, 0.0f}, n, n, 1.0f);
    CHECK(v3.r == c.r && v3.g == c.g && v3.b == c.b);
    const Rgb v4 =
        CasTexel(c, n, Rgb{70000.0f, 0.0f, 0.0f}, n, n, 1.0f); // above fp16
    CHECK(v4.r == c.r && v4.g == c.g && v4.b == c.b);
    const Rgb v5 = CasTexel(Rgb{nan, 0.5f, 0.5f}, n, n, n, n, 1.0f);
    CHECK(std::isnan(v5.r) && v5.g == 0.5f && v5.b == 0.5f);
  }

  // ---- kernel: borders clamp (a 2x2 image), output never above fp16's largest
  // value
  {
    Image in = Flat(2, 2, 0.1f, 0.1f, 0.1f);
    At(in, 2, 1, 1, 0) = 65504.0f;
    const Image out = CasReference(in.data(), 2, 2, 1.0f);
    CHECK(InsideNeighbourhood(in, out, 2, 2));
    bool ok = true;
    for (const float v : out) {
      ok = ok && v <= 65504.0f && v >= 0.0f;
    }
    CHECK(ok);
  }

  // ---- rymfxcas: the sharpen follows OUR MetalFX temporal scaler (UE/FSR 3.0
  // adapter)
  {
    // truth table: only (on, Ue layout, MetalFX really produced the frame)
    // applies
    for (int m = 0; m < 8; m++) {
      const bool on = m & 1, ue = m & 2, exec = m & 4;
      CHECK(AppliesToMetalFxOutput(on, ue, exec) == (on && ue && exec));
    }
    // the 01.019 rule is untouched: under MetalFX it still does not apply
    CHECK(!AppliesToPass(true, true, true, true, false));
    CHECK(AppliesToPass(true, true, true, false, false));
    // output formats: RGBA16F (97) and B10G11R11 (122); an integer / 8-bit /
    // 32F target is not
    CHECK(FormatOf(97) == Format::Rgba16f);
    CHECK(FormatOf(122) == Format::R11G11B10);
    CHECK(FormatOf(0) == Format::None);
    CHECK(FormatOf(37) == Format::None);  // R8G8B8A8_UNORM
    CHECK(FormatOf(109) == Format::None); // R32G32B32A32_SFLOAT is not handled
    CHECK(std::string_view(
              FORMAT_NAMES[static_cast<size_t>(Format::R11G11B10)]) ==
          "B10G11R11");
    // an eligible B10G11R11 output passes the same shape / usage rules
    const bool b10 = FormatOf(122) != Format::None;
    CHECK(OutputEligible(b10, true, true, 1440, 810) == Skip::None);
    CHECK(OutputEligible(FormatOf(37) != Format::None, true, true, 1440, 810) ==
          Skip::Format);
    CHECK(OutputEligible(b10, true, false, 1440, 810) == Skip::Usage);
  }

  // ---- rymfxcas: B10G11R11 write-back (unsigned 11/11/10-bit floats, 6/6/5
  // mantissa bits). The kernel's result stays inside its neighbourhood's linear
  // min / max, so after the target's re-quantisation it is within one
  // quantisation step of it, never negative, and a soft edge still gets
  // steeper.
  {
    const auto quant = [](float v, int mant) {
      if (!(v > 0.0f)) {
        return 0.0f;
      }
      int e = 0;
      const float f = std::frexp(v, &e); // v = f * 2^e, f in [0.5, 1)
      const float step = std::ldexp(1.0f, -(mant + 1));
      return std::ldexp(std::round(f / step) * step, e);
    };
    const uint32_t w = 32, h = 8;
    Image in(static_cast<size_t>(w) * h * 4);
    for (uint32_t y = 0; y < h; y++) {
      for (uint32_t x = 0; x < w; x++) {
        const float t =
            std::clamp((static_cast<float>(x) - 14.0f) / 4.0f, 0.0f, 1.0f);
        const float v =
            0.2f + 3.0f * t * t * (3.0f - 2.0f * t); // a soft HDR edge
        At(in, w, x, y, 0) = quant(v, 6);
        At(in, w, x, y, 1) = quant(v * 0.8f, 6);
        At(in, w, x, y, 2) = quant(v * 0.6f, 5);
        At(in, w, x, y, 3) = 1.0f;
      }
    }
    const Image out = CasReference(in.data(), w, h, 0.8f);
    bool ok = true;
    for (uint32_t y = 0; y < h; y++) {
      for (uint32_t x = 0; x < w; x++) {
        for (uint32_t ch = 0; ch < 3; ch++) {
          const int mant = ch == 2 ? 5 : 6;
          const float q = quant(Val(out, w, x, y, ch), mant);
          float lo = 1e30f, hi = -1.0f;
          for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
              if ((dx != 0) && (dy != 0)) {
                continue;
              }
              const uint32_t xx = static_cast<uint32_t>(std::clamp<int>(
                  static_cast<int>(x) + dx, 0, static_cast<int>(w) - 1));
              const uint32_t yy = static_cast<uint32_t>(std::clamp<int>(
                  static_cast<int>(y) + dy, 0, static_cast<int>(h) - 1));
              lo = std::min(lo, Val(in, w, xx, yy, ch));
              hi = std::max(hi, Val(in, w, xx, yy, ch));
            }
          }
          const float slack = hi * std::ldexp(1.0f, -mant);
          ok = ok && q >= 0.0f && q >= lo - slack && q <= hi + slack;
        }
      }
    }
    CHECK(ok);
    // steeper: the largest step between neighbours grows
    float g_in = 0.0f, g_out = 0.0f;
    for (uint32_t x = 1; x < w; x++) {
      g_in = std::max(g_in,
                      std::fabs(Val(in, w, x, 4, 0) - Val(in, w, x - 1, 4, 0)));
      g_out = std::max(
          g_out, std::fabs(Val(out, w, x, 4, 0) - Val(out, w, x - 1, 4, 0)));
    }
    CHECK(g_out > g_in);
    // flat and fully black regions are untouched
    const Image flat =
        CasReference(Flat(8, 8, 0.5f, 0.4f, 0.3f).data(), 8, 8, 0.8f);
    CHECK(flat == Flat(8, 8, 0.5f, 0.4f, 0.3f));
    const Image black = CasReference(Flat(8, 8, 0, 0, 0).data(), 8, 8, 0.8f);
    CHECK(black == Flat(8, 8, 0, 0, 0));
  }

  std::printf("SharpenLogicTests: %d checks, %d failed\n", g_checks, g_failed);
  return g_failed == 0 ? 0 : 1;
}
