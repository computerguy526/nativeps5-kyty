// MetalFX frame generation (metalfxLogic.h): the environment parsing, the clamp parameters, the pacing
// interval and the projection detection of the game's camera constants. No GPU. Standalone:
//   clang++ -std=c++20 -O2 -Isrc tests/MetalFxLogicTests.cpp -o /tmp/mfxlogic && /tmp/mfxlogic
// CMake target: metalfx_logic_tests.
#include "graphics/host_gpu/renderer/metalfxLogic.h"

#include <cmath>
#include <cstdio>

using namespace Libs::Graphics::MetalFx;

static int g_checks = 0, g_failed = 0;
#define CHECK(c)                                                                                   \
	do {                                                                                           \
		g_checks++;                                                                                \
		if (!(c)) {                                                                                \
			g_failed++;                                                                            \
			std::printf("FAILED line %d: %s\n", __LINE__, #c);                                     \
		}                                                                                          \
	} while (0)

static bool Near(float a, float b, float tolerance) {
	return std::fabs(a - b) <= tolerance;
}

// A perspective in the form DetectProjection reads: m10 = -f / (f - n), m14 = n * f / (f - n), m11 = 1.
static void Perspective(float* m, float fov_deg, float aspect, float near_plane, float far_plane) {
	for (int i = 0; i < 16; i++) {
		m[i] = 0.0f;
	}
	const float f = 1.0f / std::tan(fov_deg * 3.14159265f / 360.0f);
	m[5]          = f;
	m[0]          = f / aspect;
	m[10]         = -far_plane / (far_plane - near_plane);
	m[11]         = 1.0f;
	m[14]         = near_plane * far_plane / (far_plane - near_plane);
}

int main() {
	// KYTY_METALFX: no environment variable = off
	CHECK(ParseUpscaleMode(nullptr) == Mode::Off);
	CHECK(ParseUpscaleMode("") == Mode::Off);
	CHECK(ParseUpscaleMode("0") == Mode::Off);
	CHECK(ParseUpscaleMode("1") == Mode::Temporal);
	CHECK(ParseUpscaleMode("temporal") == Mode::Temporal);
	CHECK(ParseUpscaleMode("spatial") == Mode::Spatial);
	CHECK(ParseUpscaleMode("Spatial") == Mode::Off); // case matters, as before

	// KYTY_METALFX_FG
	CHECK(!ParseFrameGen(nullptr));
	CHECK(!ParseFrameGen(""));
	CHECK(!ParseFrameGen("0"));
	CHECK(!ParseFrameGen("off"));
	CHECK(ParseFrameGen("1"));
	CHECK(ParseFrameGen("on"));
	CHECK(ParseFrameGen("true"));
	CHECK(ParseFrameGen("2x"));

	// Requested() with no environment variable set is false: nothing of MetalFX runs
	CHECK(!RequestedFlag(ParseUpscaleMode(nullptr), ParseFrameGen(nullptr), false, false, false));
	CHECK(RequestedFlag(Mode::Spatial, false, false, false, false));
	CHECK(RequestedFlag(Mode::Temporal, false, false, false, false));
	CHECK(RequestedFlag(Mode::Off, true, false, false, false));
	CHECK(RequestedFlag(Mode::Off, false, true, false, false));
	CHECK(RequestedFlag(Mode::Off, false, false, true, false));
	CHECK(RequestedFlag(Mode::Off, false, false, false, true));
        // v149sharp: the sharpen of the pass output alone takes the pass hooks
        // too
        CHECK(RequestedFlag(Mode::Off, false, false, false, false, true));
        CHECK(!RequestedFlag(Mode::Off, false, false, false, false, false));

        // FgClampEnv: unset, junk and out-of-range values give the fallback; in-range values pass
	CHECK(ClampEnvValue(nullptr, 0.06f, 0.001f, 1.0f) == 0.06f);
	CHECK(ClampEnvValue("", 0.06f, 0.001f, 1.0f) == 0.06f);
	CHECK(ClampEnvValue("abc", 0.06f, 0.001f, 1.0f) == 0.06f);
	CHECK(ClampEnvValue("0", 0.06f, 0.001f, 1.0f) == 0.06f);     // below the low bound
	CHECK(ClampEnvValue("-1", 0.06f, 0.001f, 1.0f) == 0.06f);
	CHECK(ClampEnvValue("1.5", 0.06f, 0.001f, 1.0f) == 0.06f);   // above the high bound
	CHECK(ClampEnvValue("0.2", 0.06f, 0.001f, 1.0f) == 0.2f);
	CHECK(ClampEnvValue("0.001", 0.06f, 0.001f, 1.0f) == 0.001f); // the bounds are inclusive
	CHECK(ClampEnvValue("1", 0.06f, 0.001f, 1.0f) == 1.0f);
	CHECK(ClampEnvValue("3", 3.0f, 1.0f, 16.0f) == 3.0f);
	CHECK(ClampEnvValue("16", 3.0f, 1.0f, 16.0f) == 16.0f);
	CHECK(ClampEnvValue("17", 3.0f, 1.0f, 16.0f) == 3.0f);
	CHECK(ClampEnvValue("5.5", 3.0f, 1.0f, 16.0f) == 5.5f);

	// pacing: just under half of the frame interval, at most 22 ms
	CHECK(PaceHalfIntervalNs(1.0f / 60.0f) > 7'900'000 && PaceHalfIntervalNs(1.0f / 60.0f) < 8'100'000); // 8.0 ms
	CHECK(PaceHalfIntervalNs(1.0f / 30.0f) > 15'900'000 && PaceHalfIntervalNs(1.0f / 30.0f) < 16'100'000);
	CHECK(PaceHalfIntervalNs(0.1f) == 22'000'000LL);   // a slow frame is capped
	CHECK(PaceHalfIntervalNs(1.0f) == 22'000'000LL);
	CHECK(PaceHalfIntervalNs(0.0f) == 0);
	CHECK(PaceHalfIntervalNs(1.0f / 60.0f) < static_cast<int64_t>(0.5f * (1.0f / 60.0f) * 1e9f)); // under half

	// NoteCamera: a synthetic projection of the game
	float       m[16];
	Projection  p;
	Perspective(m, 60.0f, 16.0f / 9.0f, 0.1f, 1000.0f);
	CHECK(DetectProjection(m, p));
	CHECK(Near(p.fov_deg, 60.0f, 0.01f));
	CHECK(Near(p.aspect, 16.0f / 9.0f, 0.001f));
	CHECK(Near(p.near_plane, 0.1f, 0.01f));
	CHECK(Near(p.far_plane, 1000.0f, 1.0f));

	Perspective(m, 90.0f, 16.0f / 9.0f, 0.5f, 500.0f);
	CHECK(DetectProjection(m, p));
	CHECK(Near(p.fov_deg, 90.0f, 0.01f));
	CHECK(Near(p.near_plane, 0.5f, 0.05f));
	CHECK(Near(p.far_plane, 500.0f, 0.5f));

	// not a projection of this game: each rejection on its own
	Perspective(m, 60.0f, 16.0f / 9.0f, 0.1f, 1000.0f);
	m[0] = 0.1f; // x scale below 0.2
	CHECK(!DetectProjection(m, p));
	Perspective(m, 60.0f, 4.0f / 3.0f, 0.1f, 1000.0f); // aspect 1.33 is outside 1.6 .. 1.9
	CHECK(!DetectProjection(m, p));
	Perspective(m, 60.0f, 21.0f / 9.0f, 0.1f, 1000.0f); // aspect 2.33
	CHECK(!DetectProjection(m, p));
	Perspective(m, 60.0f, 16.0f / 9.0f, 0.1f, 1000.0f);
	m[1] = 0.5f; // skew
	CHECK(!DetectProjection(m, p));
	Perspective(m, 60.0f, 16.0f / 9.0f, 0.1f, 1000.0f);
	m[4] = 0.5f;
	CHECK(!DetectProjection(m, p));
	Perspective(m, 60.0f, 16.0f / 9.0f, 0.1f, 1000.0f);
	m[15] = 1.0f; // an orthographic-style bottom-right
	CHECK(!DetectProjection(m, p));
	Perspective(m, 60.0f, 16.0f / 9.0f, 0.1f, 1000.0f);
	m[11] = 2.0f;
	CHECK(!DetectProjection(m, p));
	Perspective(m, 60.0f, 16.0f / 9.0f, 0.1f, 1000.0f);
	m[11] = -1.0f; // |m11| = 1 also passes
	CHECK(DetectProjection(m, p));
	for (int i = 0; i < 16; i++) { // an identity-sized zero block
		m[i] = 0.0f;
	}
	CHECK(!DetectProjection(m, p));
	Perspective(m, 60.0f, 16.0f / 9.0f, 0.1f, 1000.0f);
	Projection untouched;
	untouched.fov_deg = 33.0f;
	m[11]             = 3.0f;
	CHECK(!DetectProjection(m, untouched) && untouched.fov_deg == 33.0f); // a rejected matrix writes nothing

	// UpscaleSizesOk: a real upscale only, from an input no wider than max_in_w; allow_same (KYTY_METALFX_AA=1,
	// Playroom layout) adds the 1:1 case and nothing else (no larger input, max_in_w still holds).
	CHECK(UpscaleSizesOk(1920, 1080, 3840, 2160, 1920, false));
	CHECK(!UpscaleSizesOk(1921, 1080, 3840, 2160, 1920, false));   // wider than max_in_w
	CHECK(!UpscaleSizesOk(3840, 2160, 3840, 2160, 4096, false));   // 1:1 is not an upscale
	CHECK(!UpscaleSizesOk(1920, 2160, 3840, 2160, 4096, false));   // one direction only
	CHECK(UpscaleSizesOk(3840, 2160, 3840, 2160, 4096, true));     // 1:1 with allow_same
	CHECK(UpscaleSizesOk(2560, 1440, 3840, 2160, 4096, true));     // and the upscale
	CHECK(!UpscaleSizesOk(3840, 2160, 3840, 2160, 1920, true));    // max_in_w holds for 1:1 too
	CHECK(!UpscaleSizesOk(3840, 2160, 2560, 1440, 4096, true));    // never a downscale
	CHECK(!UpscaleSizesOk(2560, 2160, 2560, 1440, 4096, true));    // nor a larger input in one direction
	// Without allow_same it is the check the V1007/V1019/UE layouts always had.
	for (uint32_t in = 1000; in <= 4000; in += 500) {
		for (uint32_t out = 1000; out <= 4000; out += 500) {
			CHECK(UpscaleSizesOk(in, in / 2, out, out / 2, 2560, false) == !(in >= out || in / 2 >= out / 2 || in > 2560));
		}
	}

	// prmfx: KYTY_METALFX_PASS=<hash>:input[:<index>]
	int idx = 7;
	CHECK(ParseInputSuffix(":input", idx) && idx == -1);
	CHECK(ParseInputSuffix(":input:0", idx) && idx == 0);
	CHECK(ParseInputSuffix(":input:12", idx) && idx == 12);
	CHECK(!ParseInputSuffix(":input:", idx) && idx == -1);
	CHECK(!ParseInputSuffix(":input:-1", idx));
	CHECK(!ParseInputSuffix(":input:a", idx));
	CHECK(!ParseInputSuffix(":input:1x", idx));
	CHECK(!ParseInputSuffix(":input:64", idx));
	CHECK(!ParseInputSuffix(":inputx", idx));
	CHECK(!ParseInputSuffix(":blit", idx));
	CHECK(!ParseInputSuffix(":playroom", idx));
	CHECK(!ParseInputSuffix("", idx));
	CHECK(!ParseInputSuffix(nullptr, idx));

	// prmfx: the scene image of a final pass (1920x1080 scene + a 1x1 exposure image into 3840x2160)
	{
		const ImageExtent fin[2] = {{1920, 1080, true}, {1, 1, true}};
		CHECK(PickInputImage(fin, 2, 3840, 2160, -1) == 0);
		CHECK(PickInputImage(fin, 2, 3840, 2160, 0) == 0);
		CHECK(PickInputImage(fin, 2, 3840, 2160, 1) == -1);   // the named image does not fit
		CHECK(PickInputImage(fin, 2, 1920, 1080, -1) == -1);  // same size: nothing to scale
		const ImageExtent wide[3] = {{1280, 720, true}, {2560, 1440, true}, {960, 540, true}};
		CHECK(PickInputImage(wide, 3, 3840, 2160, -1) == 1);  // the widest
		const ImageExtent odd[3] = {{1920, 1200, true}, {1024, 1024, true}, {2560, 1440, false}};
		CHECK(PickInputImage(odd, 3, 3840, 2160, -1) == -1);  // other aspect / not resident
		const ImageExtent near[1] = {{1919, 1080, true}};
		CHECK(PickInputImage(near, 1, 3840, 2160, -1) == 0);  // within one texel of the aspect
		const ImageExtent small[1] = {{800, 450, true}};
		CHECK(PickInputImage(small, 1, 3840, 2160, -1) == -1); // below 960 wide
		CHECK(PickInputImage(nullptr, 0, 3840, 2160, -1) == -1);
	}

	std::printf("MetalFxLogicTests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
