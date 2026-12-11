#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_METALFXUE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_METALFXUE_H_

// nps5 mfxlayer: the constant block every FidelityFX FSR 3.1 upscaler dispatch binds (UE's FSR3
// plugin = the engine's third-party temporal upscaler slot; SAROS PPSA07631, runs t2_d / mp2).
// 32-bit words: 0-1 render size, 2-3 previous render size, 4-5 upscale size, 6-7 previous upscale
// size, 8-9 max render size, 10-11 max upscale size, 12-15 device-to-view depth, 16-17 jitter in
// render pixels, 18-19 previous jitter, 20-21 motion vector scale (1 = the motion texture is in
// UV units), 22-23 downscale factor (render / upscale). Pure: unit-testable without a GPU.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>

namespace Libs::Graphics::MetalFx {

struct Fsr3Frame {
	uint32_t in_w = 0, in_h = 0, out_w = 0, out_h = 0, max_w = 0, max_h = 0;
	float    jitter[2] {};
	float    prev_jitter[2] {};
	float    mv_scale[2] {};
	uint32_t word31 =
	    0; // FSR 3.1 frameIndex (unverified: Fsr3ResetTracker only trusts it once it counts up)
	// rygpu (FSR 3.0 block, ParseFsr30Constants): the block has no previous jitter (the reset
	// tracker then only follows the frame index, which is carried in word31), and its motion
	// vector jitter cancellation in UV (subtracted after the scale) and the pre-exposure.
	bool  has_prev_jitter = true;
	float mv_cancel[2] {};
	float pre_exposure = 1.0f;
	// FSR 2.x/3.0 deviceToViewDepth[0] is -c of the projection: about 1 for a standard depth range,
	// about 0 (or a tiny negative number) for an inverted one (FFX_FSR*_ENABLE_DEPTH_INVERTED).
	bool depth_inverted = false;
};

[[nodiscard]] inline bool ParseFsr3Constants(const uint32_t* w, size_t bytes, Fsr3Frame& out) {
	if (w == nullptr || bytes < 96 || bytes > 256) {
		return false;
	}
	for (const int i: {0, 1, 4, 5, 8, 9, 10, 11}) {
		if (w[i] == 0 || w[i] > 8192) {
			return false;
		}
	}
	if (w[0] > w[8] || w[1] > w[9] || w[4] != w[10] || w[5] != w[11] || w[0] > w[4] ||
	    w[1] > w[5]) {
		return false;
	}
	float f[24];
	std::memcpy(f, w, sizeof(f));
	if (!std::isfinite(f[16]) || !std::isfinite(f[17]) || std::fabs(f[16]) > 1.0f ||
	    std::fabs(f[17]) > 1.0f || !std::isfinite(f[20]) || !std::isfinite(f[21]) ||
	    f[20] == 0.0f || f[21] == 0.0f) {
		return false;
	}
	if (std::fabs(f[22] - static_cast<float>(w[0]) / static_cast<float>(w[4])) > 0.01f ||
	    std::fabs(f[23] - static_cast<float>(w[1]) / static_cast<float>(w[5])) > 0.01f) {
		return false;
	}
	out.in_w           = w[0];
	out.in_h           = w[1];
	out.out_w          = w[4];
	out.out_h          = w[5];
	out.max_w          = w[8];
	out.max_h          = w[9];
	out.jitter[0]   = f[16];
	out.jitter[1]   = f[17];
	out.prev_jitter[0] = f[18];
	out.prev_jitter[1] = f[19];
	out.word31         = bytes >= 128 ? w[31] : 0;
	out.mv_scale[0] = f[20];
	out.mv_scale[1] = f[21];
	return true;
}

// rygpu (KYTY_METALFX_UE=fsr30; Rayman Legends Retold PPSA34056, Snowdrop): the FidelityFX SDK 1.0
// "FSR 3.0" upscaler block (the FSR 2.2 layout; passes luminance pyramid, reconstruct previous
// depth, depth clip, lock, accumulate [, rcas]). 32-bit words: 0-1 render size, 2-3 max render
// size, 4-5 display (= upscale) size, 6-7 input colour resource size, 8-9 luma mip size, 10 luma
// mip level, 11 frame index, 12-15 device-to-view depth, 16-17 jitter in render pixels, 18-19
// motion vector scale (texture value -> UV of the render size), 20-21 downscale factor (render /
// display), 22-23 motion vector jitter cancellation (UV), 24 pre-exposure, 25 previous
// pre-exposure. A FSR 3.1 block never parses here (its words 2-3 are the previous render size, so
// 6-7 / 20-21 do not hold) and a FSR 3.0 block never parses as 3.1 (word 10 is the luma mip level,
// not the max upscale width).
[[nodiscard]] inline bool ParseFsr30Constants(const uint32_t* w, size_t bytes, Fsr3Frame& out) {
	if (w == nullptr || bytes < 96 || bytes > 256) {
		return false;
	}
	for (const int i: {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}) {
		if (w[i] == 0 || w[i] > 8192) {
			return false;
		}
	}
	// render <= max render <= input colour resource; render <= display; luma mips inside max render
	if (w[0] > w[2] || w[1] > w[3] || w[0] > w[4] || w[1] > w[5] || w[0] > w[6] || w[1] > w[7] ||
	    w[8] > w[2] || w[9] > w[3] || w[10] > 16) {
		return false;
	}
	float        f[26] {};
	const size_t words = bytes / 4 < 26 ? bytes / 4 : 26;
	std::memcpy(f, w, words * sizeof(float));
	for (const int i: {16, 17, 18, 19, 20, 21, 22, 23}) {
		if (!std::isfinite(f[i])) {
			return false;
		}
	}
	if (std::fabs(f[16]) > 1.0f || std::fabs(f[17]) > 1.0f || f[18] == 0.0f || f[19] == 0.0f ||
	    std::fabs(f[22]) > 1.0f || std::fabs(f[23]) > 1.0f) {
		return false;
	}
	if (std::fabs(f[20] - static_cast<float>(w[0]) / static_cast<float>(w[4])) > 0.01f ||
	    std::fabs(f[21] - static_cast<float>(w[1]) / static_cast<float>(w[5])) > 0.01f) {
		return false;
	}
	out.in_w            = w[0];
	out.in_h            = w[1];
	out.max_w           = w[2];
	out.max_h           = w[3];
	out.out_w           = w[4];
	out.out_h           = w[5];
	out.jitter[0]       = f[16];
	out.jitter[1]       = f[17];
	out.prev_jitter[0]  = 0.0f;
	out.prev_jitter[1]  = 0.0f;
	out.has_prev_jitter = false;
	out.mv_scale[0]     = f[18];
	out.mv_scale[1]     = f[19];
	out.mv_cancel[0]    = f[22];
	out.mv_cancel[1]    = f[23];
	out.word31          = w[11]; // the frame index (Fsr3ResetTracker trusts it once it counts up)
	float d2v           = 0.0f;
	std::memcpy(&d2v, &w[12], 4);
	out.depth_inverted = std::isfinite(d2v) && d2v < 0.5f;
	out.pre_exposure =
	    words > 24 && std::isfinite(f[24]) && f[24] > 0.0f && f[24] < 1.0e6f ? f[24] : 1.0f;
	return true;
}

// rygpu: which image of which upscaler dispatch is the MetalFX colour / depth / motion input and
// the output when the size alone cannot tell (under dynamic resolution Snowdrop allocates the
// render-size inputs at the maximum render size, which equals the display size of the FSR pass:
// every image is 1440x810). KYTY_METALFX_UE_ROLES=color=<hex
// hash>:<binding>,depth=..,motion=..,output=..
// [,reactive=..][,keep=<hex hash>]...: binding = index in the dispatch's image bindings (the order
// the "MetalFX find3:" lines print). output names the dispatch MetalFX replaces (the last one);
// keep = upscaler dispatches that still run when the others are skipped (one that writes an input
// above).
struct UeRole {
	uint64_t hash    = 0;
	int      binding = -1;
	// motion only (<hash>:<binding>:uv): the image already holds UV motion (FSR's own dilated
	// motion vectors, jitter cancelled): MetalFX scales it by the render size alone, no block scale
	// or bias.
	bool               uv = false;
	[[nodiscard]] bool Set() const noexcept { return hash != 0 && binding >= 0; }
};
struct UeRoles {
	UeRole             color, depth, motion, output, reactive;
	uint64_t           keep[8] {};
	uint32_t           keep_count = 0;
	[[nodiscard]] bool Valid() const noexcept {
		return color.Set() && motion.Set() && output.Set();
	}
	[[nodiscard]] bool Keeps(uint64_t hash) const noexcept {
		for (uint32_t i = 0; i < keep_count; i++) {
			if (keep[i] == hash) {
				return true;
			}
		}
		return false;
	}
};

// Parses KYTY_METALFX_UE_ROLES (see UeRoles). Any malformed item = false (the caller then turns the
// adapter off and says so): a half-read role list must never pick a wrong image.
[[nodiscard]] inline bool ParseUeRoles(const char* text, UeRoles& out) {
	out = {};
	if (text == nullptr || *text == '\0') {
		return false;
	}
	const char* at = text;
	while (*at != '\0') {
		const char* eq = std::strchr(at, '=');
		if (eq == nullptr) {
			return false;
		}
		const std::string name(at, static_cast<size_t>(eq - at));
		char*             end  = nullptr;
		const uint64_t    hash = std::strtoull(eq + 1, &end, 16);
		if (end == eq + 1 || hash == 0) {
			return false;
		}
		if (name == "keep") {
			if (out.keep_count >= 8 || (*end != ',' && *end != '\0')) {
				return false;
			}
			out.keep[out.keep_count++] = hash;
		} else {
			if (*end != ':') {
				return false;
			}
			const char* num = end + 1;
			const long  b   = std::strtol(num, &end, 10);
			bool        uv  = false;
			if (end != num && std::strncmp(end, ":uv", 3) == 0) {
				uv = true;
				end += 3;
			}
			if (end == num || b < 0 || b > 63 || (*end != ',' && *end != '\0') ||
			    (uv && name != "motion")) {
				return false;
			}
			UeRole* r = name == "color"      ? &out.color
			            : name == "depth"    ? &out.depth
			            : name == "motion"   ? &out.motion
			            : name == "output"   ? &out.output
			            : name == "reactive" ? &out.reactive
			                                 : nullptr;
			if (r == nullptr || r->Set()) {
				return false;
			}
			r->hash    = hash;
			r->binding = static_cast<int>(b);
			r->uv      = uv;
		}
		at = *end == ',' ? end + 1 : end;
	}
	return out.Valid();
}

// rygpu: where a FSR 3.0 block sits. Snowdrop's converted FSR shaders bind no constant buffer:
// the block is inline in the flattened shader resource table (or the user data). Scans every word
// offset; the strict parser makes a false match practically impossible. Returns the offset or -1.
[[nodiscard]] inline int FindFsr30Block(const uint32_t* words, size_t count, Fsr3Frame& out) {
	if (words == nullptr) {
		return -1;
	}
	for (size_t o = 0; o + 24 <= count; o++) {
		const size_t bytes = (count - o) * 4 < 128 ? (count - o) * 4 : 128;
		if (ParseFsr30Constants(words + o, bytes, out)) {
			return static_cast<int>(o);
		}
	}
	return -1;
}

// rygpu: Snowdrop's FSR passes keep the block in guest memory and put its 64-bit address in the
// shader resource table (two words, low first). Tries every aligned word pair whose high word makes
// an address below 2^40 and that `read(address, 128)` maps (nullptr = not mapped: never
// dereferenced); returns the word offset of the pointer or -1. `hint` (>= 0) is tried first (the
// offset a shader had last time).
template <typename Read>
[[nodiscard]] inline int FindFsr30Pointer(const uint32_t* words, size_t count, Read&& read,
                                          Fsr3Frame& out, int hint = -1) {
	if (words == nullptr || count < 2) {
		return -1;
	}
	const auto try_at = [&](size_t i) {
		const uint64_t lo = words[i], hi = words[i + 1];
		if (hi == 0 || hi > 0xffu || (lo & 3u) != 0) {
			return false;
		}
		const uint32_t* block = read((hi << 32u) | lo, size_t {128});
		return block != nullptr && ParseFsr30Constants(block, 128, out);
	};
	if (hint >= 0 && static_cast<size_t>(hint) + 1 < count && try_at(static_cast<size_t>(hint))) {
		return hint;
	}
	for (size_t i = 0; i + 1 < count; i++) {
		if (static_cast<int>(i) != hint && try_at(i)) {
			return static_cast<int>(i);
		}
	}
	return -1;
}

// rygpu: the colour role must be a float or normalized colour format MetalFX can filter. The same
// guest memory can be cached under an integer view (mf1b: the input colour came as R32Uint in a
// boot phase); such a frame keeps the game's own upscale. VkFormat values: B10G11R11_UFLOAT_PACK32
// 122, R16G16B16A16_SFLOAT 97, R32G32B32A32_SFLOAT 109, R8G8B8A8_UNORM 37, B8G8R8A8_UNORM 44,
// A2B10G10R10_UNORM_PACK32 64, A2R10G10B10_UNORM_PACK32 58.
[[nodiscard]] constexpr bool UpscaleColourFormatOk(uint32_t vk_format) {
	return vk_format == 122 || vk_format == 97 || vk_format == 109 || vk_format == 37 ||
	       vk_format == 44 || vk_format == 64 || vk_format == 58;
}

// rygpu: an input image of a dynamic-resolution upscale holds its content in the top-left
// content_w x content_h of a larger texture. MetalFX takes that (inputContentWidth/Height, the KK
// driver makes the scaler for the texture size); the colour, depth and motion textures must have
// one size, at least the content.
[[nodiscard]] inline bool ContentFits(uint32_t tex_w, uint32_t tex_h, uint32_t content_w,
                                      uint32_t content_h, uint32_t color_w, uint32_t color_h) {
	return content_w != 0 && content_h != 0 && tex_w == color_w && tex_h == color_h &&
	       content_w <= tex_w && content_h <= tex_h;
}

// FSR's motion vector jitter cancellation is subtracted after the scale (uv = value * scale -
// cancel); KK's motion fix pass subtracts a bias from the texture value before MetalFX scales it:
// bias = cancel / scale (0 when there is nothing to cancel or no scale).
[[nodiscard]] inline float MotionBiasFromCancel(float cancel, float scale) {
	return cancel == 0.0f || scale == 0.0f || !std::isfinite(cancel / scale) ? 0.0f
	                                                                         : cancel / scale;
}

// ---- the second output of the FSR 3.0 pass (pure, unit-tested) ----

// Snowdrop's accumulate pass writes its picture into the image of the output= role and, when the
// title asks for it, the same picture into the image bound behind it, which the frame then goes on
// with (it draws over that one and keeps the other as it is). What replaces the pass has to fill
// both: with the first alone, such a scene is black. Where the title does not ask, the second is a
// stand-in of a few texels.
enum class SecondOutput : uint8_t {
	None, // not asked for
	Copy, // gets a copy of the first
	Own,  // of another size or format: the title's own pass has to write it
};
inline constexpr uint32_t         SecondOutputStandIn = 16; // a stand-in's most texels a side
[[nodiscard]] inline SecondOutput SecondOutputOf(bool written, uint32_t w, uint32_t h,
                                                 uint64_t format, uint32_t out_w, uint32_t out_h,
                                                 uint64_t out_format) {
	if (!written || w == 0 || h == 0) {
		return SecondOutput::None;
	}
	if (w == out_w && h == out_h && format == out_format) {
		return SecondOutput::Copy;
	}
	return w <= SecondOutputStandIn && h <= SecondOutputStandIn ? SecondOutput::None
	                                                            : SecondOutput::Own;
}

// ---- mfxreact: reactive mask + history reset (pure, unit-tested; metalfx.cpp wires them) ----

// What an FSR3 dispatch image binding looks like to the mask picker.
enum class MaskFormat : uint8_t { Other, R8, RG8, RGBA8 };
struct MaskCandidate {
	uint32_t   binding = 0; // index in the dispatch's image bindings
	uint32_t   width = 0, height = 0;
	MaskFormat format  = MaskFormat::Other;
	bool       written = false;
};

// The 8-bit unorm image of the render size the dispatch only reads: FSR3's dilated reactive masks
// (RGBA8 or RG8 in the Accumulate pass; its other 8-bit images are 4K lock status).
// `override_binding`
// >= 0 forces that binding index (KYTY_METALFX_REACTIVE_IMG). Returns the candidate index or -1;
// with several the best format wins (RGBA8 > RG8 > R8), the first of equals.
[[nodiscard]] inline int PickReactiveMask(const MaskCandidate* c, size_t n, uint32_t in_w,
                                          uint32_t in_h, int override_binding) {
	int best = -1;
	for (size_t i = 0; i < n; i++) {
		if (c[i].format == MaskFormat::Other || c[i].written || c[i].width != in_w ||
		    c[i].height != in_h) {
			continue;
		}
		if (override_binding >= 0) {
			if (static_cast<int>(c[i].binding) == override_binding) {
				return static_cast<int>(i);
			}
			continue;
		}
		if (best < 0 ||
		    static_cast<int>(c[i].format) > static_cast<int>(c[static_cast<size_t>(best)].format)) {
			best = static_cast<int>(i);
		}
	}
	return best;
}

// Channel the single-channel MetalFX mask takes: 0..3 = r g b a, 4 = max(r, g) (reactive and
// transparency&composition both mean "do not trust history"). R8 sources always use channel 0.
[[nodiscard]] inline uint32_t ReactiveChannel(const char* name, MaskFormat format) {
	if (format == MaskFormat::R8) {
		return 0;
	}
	if (name == nullptr || name[0] == '\0' || std::strcmp(name, "max") == 0) {
		return 4;
	}
	switch (name[0]) {
		case 'r': return 0;
		case 'g': return format == MaskFormat::RG8 || format == MaskFormat::RGBA8 ? 1u : 0u;
		case 'b': return format == MaskFormat::RGBA8 ? 2u : 4u;
		case 'a': return format == MaskFormat::RGBA8 ? 3u : 4u;
		default: return 4;
	}
}

// CPU model of the prep pass in KK (mtl_fx.m fx_react): saturate(channel * gain).
[[nodiscard]] inline float ReactiveValue(const float rgba[4], uint32_t channel, float gain) {
	const float v = channel < 4 ? rgba[channel] : (rgba[0] > rgba[1] ? rgba[0] : rgba[1]);
	const float m = v * gain;
	return m < 0.0f ? 0.0f : m > 1.0f ? 1.0f : m;
}

// History restart from the FSR3 block: the plugin's "previous jitter" (words 18-19) must be the
// jitter we saw on the previous frame, and frameIndex (word 31) must count up by one once it has
// been seen doing so 8 times in a row (an unverified word is never trusted: a wrong guess would
// reset every frame).
struct Fsr3ResetTracker {
	bool     have_last = false;
	float    last_jitter[2] {};
	uint32_t last_index   = 0;
	uint32_t index_run    = 0; // consecutive +1 steps seen
	uint64_t index_breaks = 0, jitter_breaks = 0;

	[[nodiscard]] bool Observe(const Fsr3Frame& f, bool consecutive_frame) {
		bool reset = false;
		if (have_last) {
			if (consecutive_frame) {
				if (f.has_prev_jitter && (std::fabs(f.prev_jitter[0] - last_jitter[0]) > 1e-3f ||
				                          std::fabs(f.prev_jitter[1] - last_jitter[1]) > 1e-3f)) {
					reset = true;
					jitter_breaks++;
				}
				if (f.word31 == last_index + 1) {
					index_run++;
				} else {
					if (index_run >= 8) {
						reset = true;
						index_breaks++;
					}
					index_run = 0;
				}
			} else {
				index_run = 0;
			}
		}
		have_last      = true;
		last_jitter[0] = f.jitter[0];
		last_jitter[1] = f.jitter[1];
		last_index     = f.word31;
		return reset;
	}
};

} // namespace Libs::Graphics::MetalFx

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_METALFXUE_H_
