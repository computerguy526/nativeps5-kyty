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

  std::printf("SharpenLogicTests: %d checks, %d failed\n", g_checks, g_failed);
  return g_failed == 0 ? 0 : 1;
}
