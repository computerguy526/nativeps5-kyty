#ifndef KYTY_GRAPHICS_PSM_UPSCALE_LOGIC_H_
#define KYTY_GRAPHICS_PSM_UPSCALE_LOGIC_H_

// psm: what a title's own FSR3 passes say about a frame, and when MetalFX takes its place: the rules
// of host_gpu/renderer/metalfx.cpp UeDispatch (KYTY_METALFX_UE=fsr3|fsr30) without a GPU, so that
// tests/psm/psm_upscale_test.mm can run them. The words' syntax is in metalfx.h / metalfxUe.h.

#include "graphics/host_gpu/renderer/metalfxLogic.h"
#include "graphics/host_gpu/renderer/metalfxUe.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <unordered_set>

namespace Libs::Graphics::Psm::Upscale {

struct UeSettings {
	bool              log = false, adapter = false, fsr30 = false, skip = true;
	MetalFx::UeRoles  roles;
	MetalFx::Mode     mode     = MetalFx::Mode::Off;
	uint32_t          max_in_w = 1920;
	float             mv_sign = 1.0f, jitter_sign = 1.0f, jitter_sign_y = 1.0f;
	bool              depth_reversed = false, depth_reversed_set = false;
	// As metalfx.cpp: MetalFX measures the exposure itself unless KYTY_METALFX_AUTO_EXPOSURE=0. (With an exposure of 1 a title's
	// pre-exposed HDR scene blew out to lavender and white in Rayman's level 1 and menus.)
	bool              auto_exposure = true;
};

// From the KYTY_METALFX* words; `get` = std::getenv. (Defaults as metalfx.cpp.)
template <typename Get>
[[nodiscard]] inline UeSettings ParseUeSettings(Get&& get) {
	UeSettings s;
	const auto sign = [&](const char* name) {
		const char* v = get(name);
		return v != nullptr && std::strtof(v, nullptr) < 0 ? -1.0f : 1.0f;
	};
	s.mode          = MetalFx::ParseUpscaleMode(get("KYTY_METALFX"));
	s.mv_sign       = sign("KYTY_METALFX_MV_SIGN");
	s.jitter_sign   = sign("KYTY_METALFX_JITTER_SIGN");
	s.jitter_sign_y = sign("KYTY_METALFX_JITTER_SIGN_Y");
	if (const char* v = get("KYTY_METALFX_MAX_IN_W"); v != nullptr) {
		s.max_in_w = static_cast<uint32_t>(std::atoi(v));
	}
	if (const char* v = get("KYTY_METALFX_DEPTH_REVERSED"); v != nullptr) {
		s.depth_reversed     = std::strcmp(v, "0") != 0;
		s.depth_reversed_set = true;
	}
	if (const char* v = get("KYTY_METALFX_AUTO_EXPOSURE"); v != nullptr) {
		s.auto_exposure = std::strcmp(v, "0") != 0;
	}
	if (const char* v = get("KYTY_METALFX_UE"); v != nullptr) {
		s.adapter = std::strcmp(v, "fsr3") == 0;
		s.log     = s.adapter || std::strcmp(v, "log") == 0;
		if (std::strcmp(v, "log30") == 0 || std::strcmp(v, "fsr30") == 0) {
			s.log = s.fsr30 = true;
		}
		if (std::strcmp(v, "fsr30") == 0) {
			s.adapter = MetalFx::ParseUeRoles(get("KYTY_METALFX_UE_ROLES"), s.roles);
		}
	}
	if (const char* v = get("KYTY_METALFX_UE_SKIP"); v != nullptr) {
		s.skip = std::strcmp(v, "0") != 0;
	}
	return s;
}

// What a dispatch's image is, as far as the adapter asks.
enum class ImageClass : uint8_t { Other, HdrColor, Color, Depth, R32F, RG16F };
struct UeImage {
	uint64_t   id = 0; // any name the caller gives it; 0: not bound
	uint32_t   w = 0, h = 0;
	ImageClass cls = ImageClass::Other;
	uint32_t   format  = 0; // any number, the same for the same format
	bool       written = false;
};

// What the caller does with the dispatch.
enum class UeAction : uint8_t { Run, Skip, Scale };

struct UeJob {
	uint64_t           color = 0, depth = 0, motion = 0, output = 0; // UeImage ids
	uint64_t           second = 0; // it gets the output's picture as well (MetalFx::SecondOutput); 0: none
	MetalFx::Fsr3Frame frame;
	bool               content        = false; // the inputs may be larger than the content
	bool               reset          = false;
	bool               depth_reversed = false;
	float              jitter[2] {}, mv_scale[2] {}; // for the scaler
};

class UeAdapter {
public:
	explicit UeAdapter(const UeSettings& settings): m(settings) {}

	[[nodiscard]] const UeSettings& Settings() const { return m; }
	// Another mode, between two frames. (The title's passes run until some frames were scaled again.)
	void SetMode(MetalFx::Mode mode) {
		m.mode    = mode;
		m_healthy = 0;
	}

	// fsr30: whether a dispatch of this program may belong to the upscaler without a block of its
	// own (the passes share one block a frame).
	[[nodiscard]] bool Shares(uint64_t hash, uint64_t flip) const {
		return m.fsr30 && m_block_flip == flip &&
		       (hash == m.roles.output.hash || hash == m.roles.color.hash ||
		        hash == m.roles.depth.hash || hash == m.roles.motion.hash || m.roles.Keeps(hash) ||
		        m_seen.count(hash) != 0);
	}

	// A dispatch with an FSR block (`block`; null: Shares()). `images`: its image bindings in order.
	// Scale: encode `job`, then call Done(); when that failed, record the dispatch after all.
	UeAction OnDispatch(uint64_t hash, uint64_t flip, const MetalFx::Fsr3Frame* block,
	                    std::span<const UeImage> images, UeJob& job) {
		if (m.fsr30) {
			if (block != nullptr) {
				m_block      = *block;
				m_block_flip = flip;
				m_seen.insert(hash);
			} else if (!Shares(hash, flip)) {
				return UeAction::Run;
			}
		} else if (block == nullptr) {
			return UeAction::Run;
		}
		const MetalFx::Fsr3Frame f = block != nullptr ? *block : m_block;
		if (m_flip != flip) {
			m_flip  = flip;
			m_index = 0;
			m_depth = m_depth_r32 = m_motion = m_color = 0;
		}
		const uint32_t index  = m_index++;
		uint64_t       color = 0, output = 0, second = 0;
		auto           twice = MetalFx::SecondOutput::None;
		bool           last = false;
		if (m.fsr30) {
			const auto pick = [&](const MetalFx::UeRole& role, uint64_t& to) {
				if (role.Set() && role.hash == hash && static_cast<size_t>(role.binding) < images.size() &&
				    images[static_cast<size_t>(role.binding)].id != 0) {
					to = images[static_cast<size_t>(role.binding)].id;
					if (&to == &m_color) {
						m_color_class = images[static_cast<size_t>(role.binding)].cls;
					}
				}
			};
			pick(m.roles.color, m_color);
			pick(m.roles.depth, m_depth);
			pick(m.roles.motion, m_motion);
			if (m.roles.output.Set() && m.roles.output.hash == hash) {
				pick(m.roles.output, output);
				last = true;
				const auto at = static_cast<size_t>(m.roles.output.binding);
				if (output != 0 && at + 1 < images.size() && images[at + 1].id != 0 && images[at + 1].id != output) {
					const auto &a = images[at], &b = images[at + 1];
					twice  = MetalFx::SecondOutputOf(b.written, b.w, b.h, b.format, a.w, a.h, a.format);
					second = twice == MetalFx::SecondOutput::Copy ? b.id : 0;
				}
			}
			color = m_color;
		} else {
			uint32_t out_colors = 0;
			for (const auto& image: images) {
				if (image.id == 0) {
					continue;
				}
				const bool render   = image.w == f.in_w && image.h == f.in_h;
				const bool upscaled = image.w == f.out_w && image.h == f.out_h;
				if (render && image.cls == ImageClass::Depth && m_depth == 0) {
					m_depth = image.id;
				} else if (render && image.cls == ImageClass::R32F && m_depth_r32 == 0) {
					m_depth_r32 = image.id;
				} else if (render && image.cls == ImageClass::RG16F) {
					m_motion = image.id;
				} else if (render && image.cls == ImageClass::HdrColor && !upscaled) {
					color = image.id;
				} else if (upscaled && image.cls == ImageClass::HdrColor) {
					output = image.id;
					out_colors++;
				}
			}
			last = color != 0 && out_colors >= 2;
		}
		if (!m.adapter || m.mode != MetalFx::Mode::Temporal) {
			return UeAction::Run;
		}
		if (!last) {
			// fsr3: the first dispatch of a frame writes the motion vectors MetalFX reads.
			const bool skippable = m.fsr30 ? !m.roles.Keeps(hash) : index != 0;
			if (skippable && m.skip && m_healthy >= 8 && flip >= m_cool_until) {
				skipped++;
				return UeAction::Skip;
			}
			kept++;
			return UeAction::Run;
		}
		const bool block_reset = m_tracker.Observe(f, m_last_seen + 1 == flip);
		m_last_seen            = flip;
		const auto depth       = m_depth != 0 ? m_depth : m_depth_r32;
		if (color == 0 || output == 0 || m_motion == 0 || depth == 0 ||
		    (m.fsr30 && m_color_class != ImageClass::HdrColor && m_color_class != ImageClass::Color)) {
			return Fail(flip, "an input is missing");
		}
		// A picture as large as its output is MetalFX's too: that is the game's dynamic resolution at its top, where a light
		// scene (a menu) comes and goes every few frames. Each time the title's own filter would take over, unsharpened and with
		// the history of when it ran last, and MetalFX would start again behind it: the whole picture flickers.
		if (f.in_w > f.out_w || f.in_h > f.out_h || f.in_w > m.max_in_w || f.out_w > 3 * f.in_w ||
		    f.out_h > 3 * f.in_h) {
			return Fail(flip, "no upscale");
		}
		if (twice == MetalFx::SecondOutput::Own) {
			return Fail(flip, "a second output of another kind");
		}
		const bool uv = m.fsr30 && m.roles.motion.uv;
		if (m.fsr30 && !uv && (f.mv_cancel[0] != 0.0f || f.mv_cancel[1] != 0.0f)) {
			return Fail(flip, "the motion vectors need a bias"); // none of the profiles has it
		}
		job         = {};
		job.color   = color;
		job.depth   = depth;
		job.motion  = m_motion;
		job.output  = output;
		job.second  = second;
		job.frame   = f;
		job.content = m.fsr30;
		job.reset   = block_reset || m_last_eval + 1 != flip;
		job.depth_reversed = m.fsr30 && !m.depth_reversed_set ? f.depth_inverted : m.depth_reversed;
		// Jitter in input pixels; motion (texture value x the block's scale = UV, current to
		// previous: previous = uv - mv): MetalFX wants pixels towards the previous position.
		job.jitter[0]   = m.jitter_sign * f.jitter[0];
		job.jitter[1]   = m.jitter_sign * m.jitter_sign_y * f.jitter[1];
		job.mv_scale[0] = -m.mv_sign * static_cast<float>(f.in_w) * (uv ? 1.0f : f.mv_scale[0]);
		job.mv_scale[1] = -m.mv_sign * static_cast<float>(f.in_h) * (uv ? 1.0f : f.mv_scale[1]);
		return UeAction::Scale;
	}

	// The Scale of this flip was encoded (or could not be: the game's own passes run for 300 flips).
	void Done(uint64_t flip, bool ok) {
		if (!ok) {
			(void)Fail(flip, "MetalFX refused");
			return;
		}
		m_healthy++;
		m_last_eval = flip;
		skipped++;
		scaled++;
	}

	uint64_t    skipped = 0, kept = 0, scaled = 0, failed = 0;
	const char* last_failure = "";

private:
	UeAction Fail(uint64_t flip, const char* why) {
		m_healthy    = 0;
		m_cool_until = flip + 300;
		kept++;
		failed++;
		last_failure = why;
		return UeAction::Run;
	}

	UeSettings                   m;
	MetalFx::Fsr3Frame           m_block;
	uint64_t                     m_block_flip = ~0ull, m_flip = ~0ull;
	uint32_t                     m_index = 0;
	uint64_t                     m_depth = 0, m_depth_r32 = 0, m_motion = 0, m_color = 0;
	ImageClass                   m_color_class = ImageClass::Other;
	std::unordered_set<uint64_t> m_seen;
	uint32_t                     m_healthy    = 0;
	uint64_t                     m_cool_until = 0, m_last_eval = ~0ull, m_last_seen = ~0ull;
	MetalFx::Fsr3ResetTracker    m_tracker;
};

// KYTY_METALFX_PASS=<hash>:input[:<image>] (metalfx.h): the draw whose scene image is scaled to its
// target first. False: unset or another form (those are not in this renderer).
[[nodiscard]] inline bool ParseInputPass(const char* value, uint64_t& hash, int& index) {
	if (value == nullptr || *value == '\0') {
		return false;
	}
	char* end = nullptr;
	hash      = std::strtoull(value, &end, 16);
	return hash != 0 && end != value && MetalFx::ParseInputSuffix(end, index);
}

// --- a title's own temporal upscale pass (metalfx.cpp KNOWN_PASSES) --------------------------------
// A draw from the scene size to the output size, before the post-processing and the HUD. KYTY_SHARPEN
// sharpens what it drew; KYTY_METALFX=spatial|temporal draws it with MetalFX instead (layout 1019).

enum class TitleLayout : uint8_t { None, V1019, V1007 };

struct TitlePass {
	uint64_t    hash   = 0; // 0: the passes known by name
	TitleLayout layout = TitleLayout::None;

	// What a draw with this pixel program is.
	[[nodiscard]] TitleLayout Of(uint64_t program) const {
		if (hash != 0) {
			return program == hash ? layout : TitleLayout::None;
		}
		return Known(program);
	}
	[[nodiscard]] static TitleLayout Known(uint64_t program) {
		return program == 0x2936e5eca99d75e7ull   ? TitleLayout::V1019
		       : program == 0x5a34b303576ee324ull ? TitleLayout::V1007
		                                          : TitleLayout::None;
	}
};

// KYTY_METALFX_PASS=<hash>[:1019|:1007]; another form names no pass of this kind.
[[nodiscard]] inline TitlePass ParseTitlePass(const char* value) {
	TitlePass pass;
	if (value == nullptr || *value == '\0') {
		return pass;
	}
	char* end   = nullptr;
	pass.hash   = std::strtoull(value, &end, 16);
	if (pass.hash == 0 || end == value) {
		pass.hash = ~0ull; // ("auto": no draw)
		return pass;
	}
	if (*end == '\0') {
		pass.layout = TitlePass::Known(pass.hash);
		pass.layout = pass.layout != TitleLayout::None ? pass.layout : TitleLayout::V1007;
	} else if (std::strcmp(end, ":1019") == 0) {
		pass.layout = TitleLayout::V1019;
	} else if (std::strcmp(end, ":1007") == 0) {
		pass.layout = TitleLayout::V1007;
	}
	return pass;
}

// The pass's constants, layout 1019.
struct TitleFrame {
	uint32_t in_w = 0, in_h = 0, out_w = 0, out_h = 0, frame = 0;
	float    jitter[4] {}; // UV: this frame's, the last one's
	bool     motion = false;
	bool     cut    = false; // the camera has jumped: the title's own pass shows this frame alone
};
inline constexpr size_t TitleConstantBytes = 56;

[[nodiscard]] inline TitleFrame ParseTitleFrame(const uint32_t (&words)[TitleConstantBytes / 4]) {
	TitleFrame f;
	std::memcpy(f.jitter, words, sizeof(f.jitter));
	f.out_w  = words[4];
	f.out_h  = words[5];
	f.in_w   = words[6];
	f.in_h   = words[7];
	f.cut    = words[10] == 1;
	f.frame  = words[11];
	f.motion = words[13] != 0;
	return f;
}

// Whether MetalFX starts again from this frame: the camera has jumped, its frames are not one after the other, or a size
// changed.
class TitleHistory {
public:
	[[nodiscard]] bool Observe(const TitleFrame& f) {
		const bool reset = !m_any || f.cut || f.frame != m_last.frame + 1u || f.in_w != m_last.in_w ||
		                   f.in_h != m_last.in_h || f.out_w != m_last.out_w || f.out_h != m_last.out_h;
		m_last = f;
		m_any  = true;
		return reset;
	}
	void Reset() { m_any = false; }

private:
	TitleFrame m_last;
	bool       m_any = false;
};

// NPS5_PSM_METALFX_4K (off): a title's own upscale pass draws a picture smaller than the screen; its effects work on that,
// and the draw that brings it to the screen's colours also stretches it. MetalFX does that better:
//   1: temporal MetalFX goes from the scene to the screen's size at once. The title's effects get it made smaller, and
//      what they changed is put on the large one before that last draw.
//   2: temporal MetalFX as without the word, and the spatial one from the effects' result to the screen's size.
// What is drawn on the screen's size before or after (the HUD) stays as it is.
enum class FullMode : uint8_t { Off, Temporal, Spatial };

struct PictureImage {
	uint32_t w = 0, h = 0;
	bool     hdr = false; // colours from before the last draw's curve
};

// Which draw that is, and the screen's size: from the picture's own size, frame after frame.
class FullSize {
public:
	static constexpr uint32_t MostMissed = 30; // frames

	// The upscale pass drew w x h.
	void Drawn(uint32_t w, uint32_t h) {
		if (m_waiting && ++m_missed > MostMissed) {
			m_full_w = m_full_h = 0;
		}
		if (w != m_w || h != m_h) {
			m_full_w = m_full_h = 0;
		}
		m_w       = w;
		m_h       = h;
		m_waiting = true;
	}
	[[nodiscard]] bool Waiting() const { return m_waiting; }
	// Whether tw x th is the picture's shape, larger.
	[[nodiscard]] bool Larger(uint32_t tw, uint32_t th) const {
		const auto skew = static_cast<int64_t>(m_w) * th - static_cast<int64_t>(m_h) * tw;
		return tw > m_w && th > m_h && skew <= int64_t {tw} + th && -skew <= int64_t {tw} + th;
	}
	// A draw into tw x th: which of its images is the picture (the scene's colours at its size, on a larger target of its
	// shape); -1: none.
	[[nodiscard]] int Pick(std::span<const PictureImage> images, uint32_t tw, uint32_t th) const {
		if (!m_waiting || !Larger(tw, th)) {
			return -1;
		}
		for (size_t i = 0; i < images.size(); i++) {
			if (images[i].hdr && images[i].w == m_w && images[i].h == m_h) {
				return static_cast<int>(i);
			}
		}
		return -1;
	}
	void Found(uint32_t tw, uint32_t th) {
		m_waiting = false;
		m_missed  = 0;
		m_full_w  = tw;
		m_full_h  = th;
	}
	// The size to scale in_w x in_h to for a picture of out_w x out_h. False: it isn't known yet, or it is more than three
	// times the input, which MetalFX doesn't do.
	[[nodiscard]] bool Full(uint32_t in_w, uint32_t in_h, uint32_t out_w, uint32_t out_h, uint32_t& w, uint32_t& h) const {
		if (out_w != m_w || out_h != m_h || m_full_w == 0 || m_full_w > 3u * in_w || m_full_h > 3u * in_h) {
			return false;
		}
		w = m_full_w;
		h = m_full_h;
		return true;
	}

private:
	uint32_t m_w = 0, m_h = 0, m_full_w = 0, m_full_h = 0, m_missed = 0;
	bool     m_waiting = false;
};

// NPS5_PSM_METALFX_JITTER=1 (off): the scene's draws are moved by a part of a pixel, another one each frame, and temporal
// MetalFX is told. It makes a picture's detail of what several frames sampled in other places; a title's own jitter may be
// far smaller than that (made for an upscaler of its own), and then there is no more in many frames than in one.
class SceneJitter {
public:
	// The upscale pass made its picture: the next frame's offset, for a scene of in_w x in_h that becomes out_w wide.
	void Next(uint32_t in_w, uint32_t in_h, uint32_t out_w) {
		const auto phases = std::clamp(8u * out_w * out_w / std::max(in_w * in_w, 1u), 8u, 128u); // (Apple's: 8 x the pixels)
		m_index           = m_index % phases + 1u;
		m_x               = Halton(m_index, 2) - 0.5f;
		m_y               = Halton(m_index, 3) - 0.5f;
		m_w               = in_w;
		m_h               = in_h;
	}
	// Not in the next frame: its picture may be made another way.
	void Stop() { m_w = m_h = 0; }
	// What a w x h scene's draws of this frame are moved by, in pixels, to the right and down.
	[[nodiscard]] bool Of(uint32_t w, uint32_t h, float (&move)[2]) const {
		if (m_w == 0 || w != m_w || h != m_h) {
			return false;
		}
		move[0] = m_x;
		move[1] = m_y;
		return true;
	}
	[[nodiscard]] static float Halton(uint32_t index, uint32_t base) {
		float f = 1.0f, r = 0.0f;
		for (; index > 0; index /= base) {
			f /= static_cast<float>(base);
			r += f * static_cast<float>(index % base);
		}
		return r;
	}

private:
	uint32_t m_index = 0, m_w = 0, m_h = 0;
	float    m_x = 0.0f, m_y = 0.0f;
};

// What the log says of a title's upscale pass: when its sizes or its state change (a title that draws some frames at
// another size, or whose camera jumps, shows in no other way), at most Most times.
class TitleChanges {
public:
	static constexpr uint32_t Most = 200;

	// Whether this frame's differs from the last one's; frames: how many there were of those.
	[[nodiscard]] bool Observe(const TitleFrame& f, bool scaled, uint32_t& frames) {
		const bool same = m_any && f.in_w == m_last.in_w && f.in_h == m_last.in_h && f.out_w == m_last.out_w &&
		                  f.out_h == m_last.out_h && f.motion == m_last.motion && f.cut == m_last.cut && scaled == m_scaled;
		frames   = m_frames;
		m_frames = same ? m_frames + 1u : 1u;
		m_last   = f;
		m_scaled = scaled;
		m_any    = true;
		return !same && m_told < Most && ++m_told != 0;
	}

private:
	TitleFrame m_last;
	bool       m_scaled = false, m_any = false;
	uint32_t   m_frames = 0, m_told = 0;
};

enum class TitleAction : uint8_t { Draw, Sharpen, Scale };

// images: how many the draw binds. constants: they could be read. `why` is set for a Draw that
// KYTY_METALFX wanted otherwise.
[[nodiscard]] inline TitleAction DecideTitle(TitleLayout layout, MetalFx::Mode mode, bool sharpen,
                                             const TitleFrame& f, bool constants, size_t images,
                                             uint32_t max_in_w, const char*& why) {
	why = nullptr;
	if (layout == TitleLayout::None) {
		return TitleAction::Draw;
	}
	if (mode == MetalFx::Mode::Off) {
		return sharpen ? TitleAction::Sharpen : TitleAction::Draw;
	}
	if (layout != TitleLayout::V1019) {
		why = "this pass's layout is not in this renderer";
	} else if (!constants || images < 2) {
		why = "a binding is missing";
	} else if (!MetalFx::UpscaleSizesOk(f.in_w, f.in_h, f.out_w, f.out_h, max_in_w, false)) {
		why = "no upscale";
	} else if (mode == MetalFx::Mode::Temporal && !f.motion) {
		why = "no motion vectors this frame";
	} else {
		return TitleAction::Scale;
	}
	return TitleAction::Draw;
}

} // namespace Libs::Graphics::Psm::Upscale

#endif // KYTY_GRAPHICS_PSM_UPSCALE_LOGIC_H_
