#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHARPENLOGIC_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHARPENLOGIC_H_

// nps5 v149sharp: KYTY_SHARPEN=cas[:<strength>] (default off). One contrast-adaptive sharpen pass
// per frame on the output of a title's own temporal upscale pass (the pass metalfx.cpp knows:
// KNOWN_PASSES or KYTY_METALFX_PASS, layouts 1019 and 1007), recorded right after that pass's
// draw and only while the game draws it itself (KYTY_METALFX off). The pass output is the
// upscaled HDR scene BEFORE the game's post-processing, UI and composite, so menus, HUD and text
// are never sharpened, and it is not the pass's history (a separate target), so nothing is
// sharpened twice. A pass that reads the image sharpened on its previous draw (its output used as
// history) is left alone.
//
// The kernel (gpu_cas_sharpen.comp; CasTexel below is its CPU reference) is the contrast-adaptive
// 4-neighbour sharpen of AMD FidelityFX CAS/RCAS (MIT), written here, as the Wii U recompiler's
// MetalFX sharpen: per channel, gain = strength * 2 * (1 - (max - min)) of the cross
// neighbourhood, result = centre + gain * (centre - mean of the 4 neighbours), clamped to the
// neighbourhood's min and max, so it cannot ring, halo or leave the range of its neighbours. The
// pass output is linear HDR at an unknown exposure, so the contrast is measured in a local display
// space: T(x) = 2x / (x + peak), with peak = the brightest channel of the 5 texels (T maps
// [0, peak] onto [0, 1], monotonically, and is scale-invariant), and the result is mapped back
// (x = peak * T / (2 - T)). Alpha is copied. A texel whose neighbourhood is black, negative or not
// finite is copied unchanged, and so is a channel the kernel does not change.
//
// This header: the environment parsing, the eligibility rules and the CPU reference, tested by
// tests/SharpenLogicTests.cpp without a GPU.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace Libs::Graphics::Sharpen {

inline constexpr float kDefaultStrength = 0.5f;

struct Config {
	bool  on       = false;
	float strength = 0.0f;
};

// KYTY_SHARPEN: "cas" = on at kDefaultStrength; "cas:<strength>" with 0 < strength <= 1 = on at
// that strength. Anything else (unset, "", "0", "off", "cas:", "cas:0", "cas:1.5", "cas:x",
// "cas:0.5x", "rcas:0.5") = off.
[[nodiscard]] inline Config ParseConfig(const char* value) {
	Config off;
	if (value == nullptr || std::strncmp(value, "cas", 3) != 0) {
		return off;
	}
	const char* rest = value + 3;
	if (*rest == '\0') {
		return {true, kDefaultStrength};
	}
	if (*rest != ':' || rest[1] == '\0') {
		return off;
	}
	char*       end      = nullptr;
	const float strength = std::strtof(rest + 1, &end);
	if (end == nullptr || end == rest + 1 || *end != '\0' || !(strength > 0.0f) ||
	    !(strength <= 1.0f)) {
		return off;
	}
	return {true, strength};
}

// Whether the start-up builds the pipeline: whenever the sharpen is on, and in every cache prepare
// run (KYTY_PIPELINE_LIST_PREPARE, a number, non-zero = prepare) even with the sharpen off, so a
// cache prepared under any upscaling setting already holds its library and pipeline and turning the
// sharpen on later compiles nothing in play.
[[nodiscard]] inline bool PrepareRun(const char* list_prepare) {
	return list_prepare != nullptr && std::strtoull(list_prepare, nullptr, 10) != 0;
}
[[nodiscard]] inline bool BuildAtStartup(bool sharpen_on, bool prepare_run) {
	return sharpen_on || prepare_run;
}

// Which pass outputs the sharpen takes: the output of the known temporal upscale pass, while the
// game draws that pass itself (no MetalFX upscale or frame generation in effect).
[[nodiscard]] inline bool AppliesToPass(bool sharpen_on, bool known_pass, bool layout_supported,
                                        bool metalfx_upscale_on, bool frame_gen_on) {
	return sharpen_on && known_pass && layout_supported && !metalfx_upscale_on && !frame_gen_on;
}

// rymfxcas: the sharpen also follows OUR MetalFX temporal scaler on the UE/FSR 3.0 adapter path
// (KYTY_METALFX_UE=fsr30|ue, layout Ue; metalfx.cpp Execute). MetalFX has no sharpen of its own
// (the FSR 3.0 pass it replaces ends in RCAS), so without this the upscale looks softer. Same
// kernel, same KYTY_SHARPEN setting (default off, opt in per profile), applied right after the
// scaler wrote the output and only on a frame where MetalFX really produced it: a frame where the
// game's own FSR ran (cycle window g, a refusal, a cool-down) is left alone, and so is every
// other MetalFX layout (the ASTRO passes keep today's behaviour: no sharpen under MetalFX).
[[nodiscard]] inline bool AppliesToMetalFxOutput(bool sharpen_on, bool ue_layout,
                                                 bool metalfx_executed) {
	return sharpen_on && ue_layout && metalfx_executed;
}

// The output formats the kernel has a pipeline for (Vulkan format numbers, so this header needs no
// Vulkan): RGBA16F (the 01.019 pass output) and B10G11R11 (the FSR 3.0 upscaled output, written
// back unsigned, so the kernel's min/max clamp keeps it in range).
enum class Format : uint8_t { None = 0, Rgba16f, R11G11B10, Count };
inline constexpr uint32_t    kVkFormatRgba16f   = 97;  // VK_FORMAT_R16G16B16A16_SFLOAT
inline constexpr uint32_t    kVkFormatB10G11R11 = 122; // VK_FORMAT_B10G11R11_UFLOAT_PACK32
inline constexpr const char* FORMAT_NAMES[]     = {"none", "RGBA16F", "B10G11R11"};
static_assert(sizeof(FORMAT_NAMES) / sizeof(FORMAT_NAMES[0]) == static_cast<size_t>(Format::Count));
[[nodiscard]] inline Format FormatOf(uint32_t vk_format) {
	return vk_format == kVkFormatRgba16f     ? Format::Rgba16f
	       : vk_format == kVkFormatB10G11R11 ? Format::R11G11B10
	                                         : Format::None;
}

// Why an output is not sharpened (counted in the "Sharpen 10s:" line). Pipeline: the start-up
// build failed (or the device refused the scratch image).
enum class Skip : uint8_t { None = 0, Format, Shape, Usage, Feedback, Pipeline, Count };
inline constexpr const char* SKIP_NAMES[] = {"none",  "format",   "shape",
                                             "usage", "feedback", "pipeline"};
static_assert(sizeof(SKIP_NAMES) / sizeof(SKIP_NAMES[0]) == static_cast<size_t>(Skip::Count));

// The pass output the kernel can write: a Format above (the format the shader stores), a
// single-sample 2D image with one layer, storage usage (for the shader's write) and a size of at
// least 2x2.
[[nodiscard]] inline Skip OutputEligible(bool format_ok, bool single_sample_2d, bool storage_usage,
                                         uint32_t width, uint32_t height) {
	if (!format_ok) {
		return Skip::Format;
	}
	if (!single_sample_2d || width < 2 || height < 2) {
		return Skip::Shape;
	}
	return storage_usage ? Skip::None : Skip::Usage;
}

// The pass reads the image sharpened on its previous draw (its output is also its history): that
// image is never sharpened again (a sharpen would feed back into the temporal accumulation).
// `last` = the image id sharpened last (0 = none); `bound` = the image ids the pass draw samples.
[[nodiscard]] inline bool ReadsSharpenedImage(const uint64_t* bound, size_t count, uint64_t last) {
	if (last == 0) {
		return false;
	}
	for (size_t i = 0; i < count; i++) {
		if (bound[i] == last) {
			return true;
		}
	}
	return false;
}

struct Rgb {
	float r = 0.0f, g = 0.0f, b = 0.0f;
};

namespace Detail {
[[nodiscard]] inline float ToT(float x, float peak) {
	return 2.0f * x / (x + peak);
}
[[nodiscard]] inline float FromT(float t, float peak) {
	return peak * t / (2.0f - t);
}
// One channel; the arguments are the linear values of the 5 texels.
[[nodiscard]] inline float Channel(float c, float n, float s, float e, float w, float peak,
                                   float strength) {
	const float tc = ToT(c, peak), tn = ToT(n, peak), ts = ToT(s, peak), te = ToT(e, peak),
	            tw   = ToT(w, peak);
	const float mn   = std::min({tc, tn, ts, te, tw});
	const float mx   = std::max({tc, tn, ts, te, tw});
	const float mean = (tn + ts + te + tw) * 0.25f;
	const float gain = strength * 2.0f * (1.0f - (mx - mn));
	const float tv   = std::clamp(tc + gain * (tc - mean), mn, mx);
	if (tv == tc) {
		return c;
	}
	const float lo = std::min({c, n, s, e, w});
	const float hi = std::max({c, n, s, e, w});
	return std::clamp(FromT(tv, peak), lo, hi);
}
} // namespace Detail

// The kernel for one texel: centre c, neighbours north, south, east, west (linear HDR values).
// Exactly what gpu_cas_sharpen.comp computes, up to float rounding.
[[nodiscard]] inline Rgb CasTexel(const Rgb& c, const Rgb& n, const Rgb& s, const Rgb& e,
                                  const Rgb& w, float strength) {
	const float peak =
	    std::max({c.r, c.g, c.b, n.r, n.g, n.b, s.r, s.g, s.b, e.r, e.g, e.b, w.r, w.g, w.b});
	const float low =
	    std::min({c.r, c.g, c.b, n.r, n.g, n.b, s.r, s.g, s.b, e.r, e.g, e.b, w.r, w.g, w.b});
	const float sum =
	    c.r + c.g + c.b + n.r + n.g + n.b + s.r + s.g + s.b + e.r + e.g + e.b + w.r + w.g + w.b;
	// fp16's largest finite value: an infinity (or a NaN, which fails every comparison) is copied.
	constexpr float kMaxFinite = 65504.0f;
	if (!(peak > 0.0f && peak <= kMaxFinite && low >= 0.0f && std::isfinite(sum))) {
		return c;
	}
	return {Detail::Channel(c.r, n.r, s.r, e.r, w.r, peak, strength),
	        Detail::Channel(c.g, n.g, s.g, e.g, w.g, peak, strength),
	        Detail::Channel(c.b, n.b, s.b, e.b, w.b, peak, strength)};
}

// CPU reference of the pass over an RGBA float image (row-major, 4 floats per texel): the texels
// outside the image are the nearest border texel (the shader clamps its coordinates); alpha copied.
[[nodiscard]] inline std::vector<float> CasReference(const float* rgba, uint32_t width,
                                                     uint32_t height, float strength) {
	std::vector<float> out(static_cast<size_t>(width) * height * 4);
	const auto         at = [&](int x, int y) {
		x              = std::clamp(x, 0, static_cast<int>(width) - 1);
		y              = std::clamp(y, 0, static_cast<int>(height) - 1);
		const float* p = &rgba[(static_cast<size_t>(y) * width + static_cast<size_t>(x)) * 4];
		return Rgb {p[0], p[1], p[2]};
	};
	for (int y = 0; y < static_cast<int>(height); y++) {
		for (int x = 0; x < static_cast<int>(width); x++) {
			const Rgb v = CasTexel(at(x, y), at(x, y - 1), at(x, y + 1), at(x + 1, y), at(x - 1, y),
			                       strength);
			const size_t i = (static_cast<size_t>(y) * width + static_cast<size_t>(x)) * 4;
			out[i + 0]     = v.r;
			out[i + 1]     = v.g;
			out[i + 2]     = v.b;
			out[i + 3]     = rgba[i + 3];
		}
	}
	return out;
}

} // namespace Libs::Graphics::Sharpen

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHARPENLOGIC_H_
