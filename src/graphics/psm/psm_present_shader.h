#ifndef KYTY_GRAPHICS_PSM_PSM_PRESENT_SHADER_H_
#define KYTY_GRAPHICS_PSM_PSM_PRESENT_SHADER_H_

// psm: the Metal shaders that show a display buffer in the window. psm_present_fs: as it is.
// psm_present_pq_fs: an HDR10 buffer (PQ, BT.2020) converted for an SDR window; the arithmetic is that of
// host_gpu/shaders/gpu_video_out_downscale.frag (KYTY_HDR_TO_SDR).

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace Libs::Graphics::Psm {

// buffer(0) of psm_present_pq_fs.
struct PqToSdr {
	float white_nits = 203.0f;  // shown as SDR white
	float peak_nits  = 1000.0f; // highlights roll off up to here
};

inline constexpr const char* PresentShaderSource = R"(#include <metal_stdlib>
using namespace metal;
struct V { float4 pos [[position]]; float2 uv; };
vertex V psm_present_vs(uint vid [[vertex_id]]) {
  V o; float2 p = float2(float((vid << 1) & 2), float(vid & 2));
  o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0); o.uv = float2(p.x, 1.0 - p.y); return o; }
fragment float4 psm_present_fs(V in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]]) {
  return float4(t.sample(s, in.uv).rgb, 1.0); }
struct PqToSdr { float white_nits; float peak_nits; };
fragment float4 psm_present_pq_fs(V in [[stage_in]], texture2d<float> t [[texture(0)]], sampler s [[sampler(0)]],
                                  constant PqToSdr& k [[buffer(0)]]) {
  const float m1 = 2610.0 / 16384.0, m2 = 2523.0 / 32.0;
  const float c1 = 3424.0 / 4096.0, c2 = 2413.0 / 128.0, c3 = 2392.0 / 128.0;
  float3 e    = pow(clamp(t.sample(s, in.uv).rgb, 0.0, 1.0), float3(1.0 / m2));
  float3 nits = 10000.0 * pow(max(e - c1, 0.0) / (c2 - c3 * e), float3(1.0 / m1));
  const float3x3 to_rec709 = float3x3(float3(1.660491, -0.124550, -0.018151),
                                      float3(-0.587641, 1.132900, -0.100579),
                                      float3(-0.072850, -0.008349, 1.118730));
  float3 rgb = max(to_rec709 * (nits / k.white_nits), 0.0);
  float l    = dot(rgb, float3(0.2126, 0.7152, 0.0722));
  float w    = max(k.peak_nits / k.white_nits, 1.0);
  float mapped = l * (1.0 + l / (w * w)) / (1.0 + l);
  rgb = l > 0.0 ? rgb * (mapped / l) : rgb;
  rgb = clamp(rgb, 0.0, 1.0);
  return float4(select(rgb * 12.92, 1.055 * pow(rgb, float3(1.0 / 2.4)) - 0.055, rgb > 0.0031308), 1.0); }
)";

// KYTY_HDR_TO_SDR (default on), KYTY_HDR_TO_SDR_WHITE_NITS, KYTY_HDR_TO_SDR_PEAK_NITS, as the Vulkan renderer.
inline bool PqToSdrEnabled() {
	const char* value = std::getenv("KYTY_HDR_TO_SDR");
	return value == nullptr || std::strcmp(value, "0") != 0;
}
inline PqToSdr PqToSdrFromEnv() {
	const auto nits = [](const char* name, float fallback) {
		const char* value = std::getenv(name);
		const float parsed = value != nullptr ? std::strtof(value, nullptr) : 0.0f;
		return parsed >= 1.0f && parsed <= 10000.0f ? parsed : fallback;
	};
	return {nits("KYTY_HDR_TO_SDR_WHITE_NITS", 203.0f), nits("KYTY_HDR_TO_SDR_PEAK_NITS", 1000.0f)};
}

// Where a picture goes in a window of another shape, in the window's pixels: as large as it fits, in the middle.
struct PresentRect {
	uint32_t x = 0, y = 0, width = 0, height = 0;
};
[[nodiscard]] inline PresentRect FitPicture(uint64_t width, uint64_t height, uint32_t window_width, uint32_t window_height) {
	uint64_t w = window_width, h = window_height;
	if (width != 0 && height != 0 && width * h > height * w) {
		h = height * w / width;
	} else if (width != 0 && height != 0) {
		w = width * h / height;
	}
	// (A pixel or two of border would be a rounding, not a shape.)
	w = window_width - w <= 2u || w == 0 ? window_width : w;
	h = window_height - h <= 2u || h == 0 ? window_height : h;
	return {static_cast<uint32_t>((window_width - w) / 2u), static_cast<uint32_t>((window_height - h) / 2u), static_cast<uint32_t>(w),
	        static_cast<uint32_t>(h)};
}

} // namespace Libs::Graphics::Psm

#endif // KYTY_GRAPHICS_PSM_PSM_PRESENT_SHADER_H_
