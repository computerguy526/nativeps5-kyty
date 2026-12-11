// nps5: MetalFX in place of Astro Bot's temporal upscale pass (metalfx.h).
#include "graphics/host_gpu/renderer/metalfx.h"

#include "common/assert.h"
#include "common/guestAddress.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/astroTileGrid.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/metalfxUe.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/sharpen.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/ResourceSnapshot.h"

#if defined(__APPLE__)
#include <cerrno>
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {

namespace MetalFx {

namespace {

// The driver command's argument (the patched KosmicKrisp driver,
// src/kosmickrisp/vulkan/kk_cmd_fx.c).
struct KkMetalFxInfo {
	uint32_t size;
	uint32_t mode; // 1 temporal, 2 spatial
	VkImage  color, depth, motion, output;
	uint32_t in_w, in_h;
	float    jitter[2];
	float    mv_scale[2];
	float    mv_bias[2];
	uint32_t reset;
	uint32_t depth_reversed;
	uint32_t auto_exposure;
	uint32_t
	      depth_mode; // 0: the depth image; 1: colour.w is linear view depth (near / w, reversed)
	float depth_near;
	uint32_t reserved;
	// nps5 mfxreact: only read by a driver that accepts size == sizeof (an older one takes the
	// 96-byte head).
	VkImage  reactive;
	uint32_t react_channel; // 0..3 = r g b a, 4 = max(r, g)
	float    react_gain;
	float    pre_exposure;
	uint32_t reserved2;
};
constexpr uint32_t KK_INFO_V1_SIZE = 96; // offsetof(KkMetalFxInfo, reactive)
static_assert(offsetof(KkMetalFxInfo, reactive) == KK_INFO_V1_SIZE);
using KkCmdMetalFx = int (*)(VkCommandBuffer, const KkMetalFxInfo*);

struct KkMetalFxPrepInfo {
	uint32_t size;
	VkImage  motion, depth, color, dst_motion, dst_depth;
	float    mv_bias[2];
	float    depth_near;
	uint32_t depth_mode;
};
using KkCmdMetalFxPrep = int (*)(VkCommandBuffer, const KkMetalFxPrepInfo*);

struct KkMetalFxFgInfo {
	uint32_t size;
	VkImage  color, prev_color, depth, motion, ui, output;
	uint32_t in_w, in_h;
	float    jitter[2];
	float    mv_scale[2];
	float    delta_time;
	float    near_plane;
	float    far_plane;
	float    fov_deg;
	float    aspect;
	uint32_t reset;
	uint32_t depth_reversed;
	uint32_t ui_composited;
	uint32_t has_matrices;
	float    world_to_view[16];
	float    view_to_clip[16];
};
using KkCmdMetalFxFg = int (*)(VkCommandBuffer, const KkMetalFxFgInfo*);

std::atomic<Mode>     g_upscale_mode {Mode::Off};
std::atomic<bool>     g_fg_enabled {false};
std::atomic<bool>     g_fg_pace {true};
std::atomic<bool>     g_requested_fast {false};
std::atomic<uint64_t> g_history_reset_gen {0};
std::atomic<double>   g_fg_shown_ratio {1.0};

void UpdateRequestedFlag(bool find, bool find_wide, bool ue) {
	const bool active = RequestedFlag(g_upscale_mode.load(std::memory_order_relaxed),
	                                  g_fg_enabled.load(std::memory_order_relaxed), find, find_wide,
	                                  ue, Sharpen::Enabled());
	g_requested_fast.store(active, std::memory_order_release);
}

enum class Fallback : uint8_t {
	NoDriver,
	Bindings,
	Sizes,
	NoDepth,
	NoMotionVectors,
	Refused,
	NoUpscale,
	Count
};
constexpr std::array<const char*, static_cast<size_t>(Fallback::Count)> FALLBACK_NAMES {
    "no-driver-command", "bindings",      "sizes", "no-depth", "no-mv",
    "metalfx-refused",   "not-an-upscale"};

struct DepthPair {
	ImageId color;
	ImageId depth;
};

// 2936e5eca99d75e7: the pass in 01.019 (ASTROHYBRID_DLSS).
// Pass profiles: pixel shader hash + constant layout (the shape is checked against the draw).
//   V1019 (2936e5eca99d75e7, ASTROHYBRID_DLSS): jitter UV dwords 0-3, out 4-5, in 6-7, frame 11,
//     motion used 13; images motion, colour; depth = the attachment drawn with the motion target.
//   V1007 (5a34b303576ee324): out 0-1, in 2-3, in-1 4-5, 6 == 1 "copy, no history" (camera cut),
//     frame 7, motion valid 9; images motion (.xy UV, previous = uv - mv), colour (.w = linear view
//     depth), history. No projection jitter. Its history target is read by other passes, so the
//     game's pass draws and MetalFX then overwrites target 0 ("after").
// KYTY_METALFX_PASS=<hash>[:1019|:1007] names another pass (the title profile's value).
// Playroom: the TaaLite resolve of Astro's Playroom (PPSA01325). Words 0-1 the output size, 2-3
// that size minus 1, 4 the camera-cut flag, 5 the frame counter, 7 the motion-valid flag. Its input
// is the output size (no scaling).
// Input (prmfx, KYTY_METALFX_PASS=<hash>:input[:<index>]): a draw that samples a scene-size image
// into a larger colour target (a final tone-map / colour-blend pass drawing the scene into the
// display buffer). MetalFX scales that image up to the target size into an image of its own, and
// the game's draw then runs with that image bound in place of the scene image: the pass's own
// work (tone map, colour grading) stays, and passes drawn after it (menus, HUD) stay sharp.
enum class Layout : uint8_t { V1019, V1007, Blit, Ue, Playroom, Input };
struct PassProfile {
	uint64_t hash;
	Layout   layout;
};
constexpr std::array<PassProfile, 2> KNOWN_PASSES {
    {{0x2936e5eca99d75e7ull, Layout::V1019}, {0x5a34b303576ee324ull, Layout::V1007}}};

struct Pending {
	bool     valid       = false;
	bool     after       = false;
	bool     temporal    = false;
	bool     upscale_off = false;
	Layout   layout      = Layout::V1019;
	ImageId  color, motion, depth, output;
	uint32_t in_w = 0, in_h = 0, out_w = 0, out_h = 0, frame = 0;
	bool     cut = false;
	float    jitter_uv[4] {};
	float    mv_mul[2] {1.0f, 1.0f}; // Ue: the upscaler's own motion vector scale
	ImageId  reactive; // Ue, KYTY_METALFX_REACTIVE: 8-bit mask image of the render size
	uint32_t react_channel = 4;
	bool     force_reset   = false; // Ue: the FSR3 block says the history is broken
	// rygpu (KYTY_METALFX_UE=fsr30): the inputs hold in_w x in_h in the top-left of larger textures
	// (dynamic resolution); the motion bias from the block's jitter cancellation (texture units).
	bool   content = false;
	float  mv_bias_extra[2] {};
	int8_t depth_reversed =
	    -1; // rygpu fsr30: from the block unless KYTY_METALFX_DEPTH_REVERSED is set
};

std::atomic<uint64_t> g_flips {0};

struct CameraState {
	std::mutex            mutex;
	bool                  valid        = false;
	bool                  has_matrices = false;
	float                 near_plane   = 0.1f;
	float                 far_plane    = 1000.0f;
	float                 fov_deg      = 60.0f;
	float                 aspect       = 16.0f / 9.0f;
	std::array<float, 16> world_to_view {};
	std::array<float, 16> view_to_clip {};
};

struct SnapshotSlot {
	std::atomic<uint32_t> refs {0};
	VulkanImage           motion;
	VulkanImage           depth;
	uint32_t              width  = 0;
	uint32_t              height = 0;
};

struct SnapshotPool {
	static constexpr uint32_t        kSlots = 6;
	std::mutex                       mutex;
	std::array<SnapshotSlot, kSlots> slots {};
	uint32_t                         next = 0;
	FgSnapshot                       pending;
	uint64_t                         last_reset_gen = 0;
	uint64_t                         fg_evals       = 0;
	uint64_t                         fg_flips       = 0;
	uint64_t                         fg_busy_drops  = 0;
	int64_t                          fg_print_ns    = 0;
};

struct State {
	Mode                   mode            = Mode::Off;
	Mode                   last_cycle_mode = Mode::Off;
	uint64_t               last_reset_gen  = 0;
	bool                   find            = false;
	bool                   find_all        = false;
	bool                   pass_auto       = false;
	uint64_t               pass_hash   = 0; // 0: KNOWN_PASSES
	Layout                 pass_layout = Layout::V1007;
	bool     depth_attachment = false; // V1007: the depth attachment instead of colour.w
	float                  depth_near = 0.1f;
	float                  mv_sign    = 1.0f;
	uint32_t               max_in_w   = 1920;
	Pending  pending;
	std::array<ImageId, 8> recent_depths {};
	uint32_t               recent_depth_next = 0;
	uint64_t               pass_draws        = 0;
	bool                   jitter            = false;
	float                  jitter_sign_y     = 1.0f;
	uint64_t               cycle_every       = 0;
	uint64_t               cycle_from        = 1;
	std::string            cycle_list;
	int                    cycle_index = -1;
	// A compute pass that scales the scene colour to the output size (TryMetalFxCompute); 0 = none.
	uint64_t    compute_hash = 0x4bf3b92602fbe696ull; // ASTRO BOT 01.007 levels
	uint32_t    compute_in      = 0,
	            compute_out     = 1;     // image indices of that pass (mfxlayer: <hash>:<in>:<out>)
	bool        compute_replace = false; // KYTY_METALFX_COMPUTE_REPLACE
	int         blit_index      = -1;    // KYTY_METALFX_PASS=<hash>:blit:<index>, -1 = auto
	bool        blit_auto       = false; // KYTY_METALFX_PASS=auto:blit (no hash: by shape)
	int         input_index     = -1;    // KYTY_METALFX_PASS=<hash>:input:<index>, -1 = by shape
	// The scaled copies of the Input layout, one per (size, format), kept until exit (a draw in
	// flight may still read one; a title has one or two final-pass sizes).
	struct InputImage {
		VulkanImage   image;
		vk::ImageView view = nullptr;
	};
	std::vector<std::unique_ptr<InputImage>> input_images;
	uint64_t                                 input_evals = 0, input_skips = 0;
	uint64_t    win_draws = 0, win_scene = 0; // pass draws of the current cycle window; those with a scene-size input
	uint32_t    win_in_w = 0, win_in_h = 0;
	uint32_t jitter_index   = 0;
	float    jitter_px[2] {}; // the viewport offset of the frame being drawn
	float    jitter_sign    = 1.0f;
	float    mv_jitter      = 1.0f;
	bool     depth_reversed = false;
	bool        depth_reversed_set =
	    false; // KYTY_METALFX_DEPTH_REVERSED given (rygpu: wins over the block)
	// mfxreact (default off): KYTY_METALFX_REACTIVE=1, _REACTIVE_IMG=<binding>,
	// _REACTIVE_CH=r|g|b|a|max, _REACTIVE_GAIN=<f>, KYTY_METALFX_PRE_EXPOSURE=<f>,
	// KYTY_METALFX_AUTO_EXPOSURE=0|1.
	bool     reactive     = false;
	int      reactive_img = -1;
	char     reactive_ch[8] {};
	float    reactive_gain = 1.0f;
	float    pre_exposure  = 1.0f;
	bool     auto_exposure = true;
	bool     react_refused = false; // the driver took no 120-byte info: no mask from now on
	uint64_t react_evals   = 0;
	std::array<DepthPair, 16> depth_pairs {};
	uint32_t                  depth_next   = 0;
	bool                                                       lookup_tried = false;
	KkCmdMetalFx                                               command      = nullptr;
	KkCmdMetalFxPrep                                           prep_command = nullptr;
	KkCmdMetalFxFg                                             fg_command   = nullptr;
	CameraState                                                camera;
	SnapshotPool                                               fg_pool;
	uint32_t                  last_frame   = 0;
	uint32_t                  in_w = 0, in_h = 0, out_w = 0, out_h = 0;
	uint32_t content_tex_w = 0, content_tex_h = 0; // rygpu: content-mode texture size
	float                     last_jitter[2] {};
	uint64_t                  evaluations = 0;
	uint64_t                  resets      = 0;
	std::array<uint64_t, static_cast<size_t>(Fallback::Count)> fallbacks {};
	int64_t                                                    print_ns = 0;
	std::array<uint64_t, 64>                                   logged_hashes {};
	uint32_t                                                   logged_count   = 0;
	uint32_t                                                   find_cb_logged = 0;
	// v149sharp (KYTY_SHARPEN, sharpen.h): the pass draw whose output FinishMetalFx sharpens next
	// (none = invalid id), the image sharpened last (SharpenKey, 0 = none) and the latch set when
	// the pass reads that image (its output is its history: never sharpened from then on).
	ImageId  sharpen_output;
	uint64_t sharpen_hash     = 0;
	uint64_t sharpen_last     = 0;
	bool     sharpen_feedback = false;
};

State& Get() {
	static State      s;
	static const bool initialized = [] {
		if (const char* value = std::getenv("KYTY_METALFX"); value != nullptr) {
			s.mode = ParseUpscaleMode(value);
		}
		s.last_cycle_mode = s.mode;
		g_upscale_mode.store(s.mode, std::memory_order_relaxed);
		if (const char* value = std::getenv("KYTY_METALFX_FG"); value != nullptr) {
			g_fg_enabled.store(ParseFrameGen(value), std::memory_order_relaxed);
		}
		if (const char* value = std::getenv("KYTY_METALFX_FG_PACE"); value != nullptr) {
			g_fg_pace.store(std::strcmp(value, "0") != 0, std::memory_order_relaxed);
		}
		if (const char* value = std::getenv("KYTY_METALFX_FIND"); value != nullptr) {
			s.find     = std::strcmp(value, "1") == 0 || std::strcmp(value, "2") == 0;
			s.find_all = std::strcmp(value, "2") == 0;
		}
		if (const char* value = std::getenv("KYTY_METALFX_PASS"); value != nullptr) {
			if (std::strcmp(value, "auto") == 0) {
				s.pass_auto = true;
			} else if (std::strcmp(value, "auto:blit") == 0) {
				s.blit_auto = true;
			} else {
				char* end   = nullptr;
				s.pass_hash = std::strtoull(value, &end, 16);
				s.pass_layout = (end != nullptr && std::strcmp(end, ":1019") == 0) ? Layout::V1019
				                : (end != nullptr && std::strcmp(end, ":playroom") == 0)
				                    ? Layout::Playroom
				                    : Layout::V1007;
				if (int input_index = -1; ParseInputSuffix(end, input_index)) {
					s.pass_layout = Layout::Input;
					s.input_index = input_index;
				}
				if (end != nullptr && std::strncmp(end, ":blit", 5) == 0) {
					s.pass_layout = Layout::Blit;
					s.blit_index  = end[5] == ':' ? std::atoi(end + 6) : -1;
				}
				for (const auto& known: KNOWN_PASSES) {
					if (known.hash == s.pass_hash && (end == nullptr || *end == '\0')) {
						s.pass_layout = known.layout;
					}
				}
			}
		}
		if (const char* value = std::getenv("KYTY_METALFX_JITTER_SIGN"); value != nullptr) {
			s.jitter_sign = std::strtof(value, nullptr) < 0 ? -1.0f : 1.0f;
		}
		if (const char* value = std::getenv("KYTY_METALFX_MV_JITTER"); value != nullptr) {
			const float v = std::strtof(value, nullptr);
			s.mv_jitter   = v < 0 ? -1.0f : v > 0 ? 1.0f : 0.0f;
		}
		if (const char* value = std::getenv("KYTY_METALFX_JITTER"); value != nullptr) {
			s.jitter = std::strcmp(value, "0") != 0 && s.mode == Mode::Temporal;
		}
		if (const char* value = std::getenv("KYTY_METALFX_JITTER_SIGN_Y"); value != nullptr) {
			s.jitter_sign_y = std::strtof(value, nullptr) < 0 ? -1.0f : 1.0f;
		}
		if (const char* value = std::getenv("KYTY_METALFX_CYCLE");
		    value != nullptr && s.mode != Mode::Off) {
			char* end     = nullptr;
			s.cycle_every = std::strtoull(value, &end, 10);
			s.cycle_list  = end != nullptr && *end == ',' ? end + 1 : "gst";
			for (const char c: s.cycle_list) {
				if (std::strchr("gstabcd", c) == nullptr) {
					s.cycle_every = 0;
				}
				s.jitter = s.jitter || (c >= 'a' && c <= 'd');
			}
		}
		if (const char* value = std::getenv("KYTY_METALFX_COMPUTE_PASS"); value != nullptr) {
			char* end      = nullptr;
			s.compute_hash = std::strtoull(value, &end, 16);
			if (end != nullptr && *end == ':') {
				s.compute_in = static_cast<uint32_t>(std::strtoul(end + 1, &end, 10));
				if (end != nullptr && *end == ':') {
					s.compute_out = static_cast<uint32_t>(std::strtoul(end + 1, nullptr, 10));
				}
			}
		}
		if (const char* value = std::getenv("KYTY_METALFX_COMPUTE_REPLACE"); value != nullptr) {
			s.compute_replace = std::strcmp(value, "1") == 0;
		}
		if (const char* value = std::getenv("KYTY_METALFX_CYCLE_FROM"); value != nullptr) {
			s.cycle_from = std::strtoull(value, nullptr, 10);
		}
		if (const char* value = std::getenv("KYTY_METALFX_DEPTH"); value != nullptr) {
			s.depth_attachment = std::strcmp(value, "attachment") == 0;
		}
		if (const char* value = std::getenv("KYTY_METALFX_DEPTH_NEAR"); value != nullptr) {
			s.depth_near = std::strtof(value, nullptr);
		}
		if (const char* value = std::getenv("KYTY_METALFX_MAX_IN_W"); value != nullptr) {
			s.max_in_w = static_cast<uint32_t>(std::atoi(value));
		}
		if (const char* value = std::getenv("KYTY_METALFX_MV_SIGN"); value != nullptr) {
			s.mv_sign = std::strtof(value, nullptr) < 0 ? -1.0f : 1.0f;
		}
		if (const char* value = std::getenv("KYTY_METALFX_DEPTH_REVERSED"); value != nullptr) {
			s.depth_reversed     = std::strcmp(value, "0") != 0;
			s.depth_reversed_set = true;
		}
		if (const char* value = std::getenv("KYTY_METALFX_REACTIVE"); value != nullptr) {
			s.reactive = std::strcmp(value, "1") == 0;
		}
		if (const char* value = std::getenv("KYTY_METALFX_REACTIVE_IMG"); value != nullptr) {
			s.reactive_img = std::atoi(value);
		}
		if (const char* value = std::getenv("KYTY_METALFX_REACTIVE_CH"); value != nullptr) {
			std::snprintf(s.reactive_ch, sizeof(s.reactive_ch), "%s", value);
		}
		if (const char* value = std::getenv("KYTY_METALFX_REACTIVE_GAIN"); value != nullptr) {
			const float g   = std::strtof(value, nullptr);
			s.reactive_gain = g > 0.0f && g <= 16.0f ? g : 1.0f;
		}
		if (const char* value = std::getenv("KYTY_METALFX_PRE_EXPOSURE"); value != nullptr) {
			const float e  = std::strtof(value, nullptr);
			s.pre_exposure = e > 0.0f && e < 1.0e6f ? e : 1.0f;
		}
		if (const char* value = std::getenv("KYTY_METALFX_AUTO_EXPOSURE"); value != nullptr) {
			s.auto_exposure = std::strcmp(value, "0") != 0;
		}
		UpdateRequestedFlag(s.find, FindWide(), UeEnabled());
		return true;
	}();
	(void)initialized;
	return s;
}

int64_t NowNs() {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
	           std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}

void Summary(State& s) {
	const auto now = NowNs();
	if (s.print_ns == 0) {
		s.print_ns = now;
	}
	if (now - s.print_ns < 10'000'000'000LL) {
		return;
	}
	s.print_ns = now;
	std::string text;
	for (size_t i = 0; i < s.fallbacks.size(); i++) {
		if (s.fallbacks[i] != 0) {
			text += " " + std::string(FALLBACK_NAMES[i]) + "=" + std::to_string(s.fallbacks[i]);
		}
	}
	std::printf("MetalFX 10s: %s evaluations %llu of %llu pass draws, resets %llu (%ux%u -> %ux%u, "
	            "jitter %.3f %.3f px) | game picture kept:%s\n",
	            s.cycle_every != 0                   ? "cycle"
	            : GetUpscaleMode() == Mode::Spatial  ? "spatial"
	            : GetUpscaleMode() == Mode::Temporal ? "temporal"
	                                                 : "off",
	            static_cast<unsigned long long>(s.evaluations),
	            static_cast<unsigned long long>(s.pass_draws),
	            static_cast<unsigned long long>(s.resets), s.in_w, s.in_h, s.out_w, s.out_h,
	            static_cast<double>(s.last_jitter[0]), static_cast<double>(s.last_jitter[1]),
	            text.empty() ? " none" : text.c_str());
	std::fflush(stdout);
	s.evaluations = 0;
	s.pass_draws  = 0;
	s.resets      = 0;
	s.fallbacks   = {};
}

bool Fail(State& s, Fallback reason) {
	s.fallbacks[static_cast<size_t>(reason)]++;
	Summary(s);
	return false;
}

// The command is an exported symbol of the loaded KosmicKrisp driver, not a Vulkan entry point.
void* LookupDriverSymbol(const char* sym) {
#if defined(__APPLE__)
	const uint32_t count = _dyld_image_count();
	for (uint32_t i = 0; i < count; i++) {
		const char* name = _dyld_get_image_name(i);
		if (name == nullptr || std::strstr(name, "libvulkan_kosmickrisp") == nullptr) {
			continue;
		}
		if (void* handle = dlopen(name, RTLD_NOLOAD | RTLD_LAZY); handle != nullptr) {
			auto* symbol = dlsym(handle, sym);
			std::printf("MetalFX: driver %s %s %s\n", name, symbol != nullptr ? "has" : "has NO",
			            sym);
			std::fflush(stdout);
			return symbol;
		}
	}
	std::printf("MetalFX: no KosmicKrisp driver loaded; the game's own upscale pass stays\n");
	std::fflush(stdout);
#else
	(void)sym;
#endif
	return nullptr;
}

void EnsureDriverCommands(State& s) {
	if (s.lookup_tried) {
		return;
	}
	s.lookup_tried = true;
	s.command      = reinterpret_cast<KkCmdMetalFx>(LookupDriverSymbol("nps5_kk_cmd_metalfx"));
	s.prep_command =
	    reinterpret_cast<KkCmdMetalFxPrep>(LookupDriverSymbol("nps5_kk_cmd_metalfx_prep"));
	s.fg_command = reinterpret_cast<KkCmdMetalFxFg>(LookupDriverSymbol("nps5_kk_cmd_metalfx_fg"));
}

void TransitVulkanImage(vk::CommandBuffer cmd, VulkanImage& img, vk::ImageLayout layout,
                        vk::PipelineStageFlags2 stage, vk::AccessFlags2 access) {
	constexpr auto writes = vk::AccessFlagBits2::eTransferWrite |
	                        vk::AccessFlagBits2::eShaderWrite | vk::AccessFlagBits2::eMemoryWrite |
	                        vk::AccessFlagBits2::eColorAttachmentWrite;
	if (img.state.layout == layout && img.state.access_mask == access &&
	    !static_cast<bool>(img.state.access_mask & writes)) {
		return;
	}
	vk::ImageMemoryBarrier2 barrier {};
	barrier.srcStageMask                    = img.state.pl_stage;
	barrier.srcAccessMask                   = img.state.access_mask;
	barrier.dstStageMask                    = stage;
	barrier.dstAccessMask                   = access;
	barrier.oldLayout                       = img.state.layout;
	barrier.newLayout                       = layout;
	barrier.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
	barrier.image                           = img.image;
	barrier.subresourceRange.aspectMask     = vk::ImageAspectFlagBits::eColor;
	barrier.subresourceRange.baseMipLevel   = 0;
	barrier.subresourceRange.levelCount     = VK_REMAINING_MIP_LEVELS;
	barrier.subresourceRange.baseArrayLayer = 0;
	barrier.subresourceRange.layerCount     = VK_REMAINING_ARRAY_LAYERS;
	vk::DependencyInfo dependency {};
	dependency.imageMemoryBarrierCount = 1;
	dependency.pImageMemoryBarriers    = &barrier;
	cmd.pipelineBarrier2(dependency);
	img.state = {stage, access, layout};
}

bool EnsureSnapshotSlotImages(GraphicContext& graphics, SnapshotSlot& slot, uint32_t w,
                              uint32_t h) {
	if (slot.width == w && slot.height == h && slot.motion.image != nullptr &&
	    slot.depth.image != nullptr) {
		return true;
	}
	if (slot.motion.image != nullptr) {
		graphics.DeleteImage(slot.motion);
	}
	if (slot.depth.image != nullptr) {
		graphics.DeleteImage(slot.depth);
	}
	slot.width          = 0;
	slot.height         = 0;
	const auto make_tex = [&](vk::Format fmt, VulkanImage& out) {
		vk::ImageCreateInfo create {};
		create.sType         = vk::StructureType::eImageCreateInfo;
		create.imageType     = vk::ImageType::e2D;
		create.extent        = {w, h, 1};
		create.mipLevels     = 1;
		create.arrayLayers   = 1;
		create.format        = fmt;
		create.tiling        = vk::ImageTiling::eOptimal;
		create.initialLayout = vk::ImageLayout::eUndefined;
		create.usage = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage |
		               vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eTransferSrc;
		create.sharingMode = vk::SharingMode::eExclusive;
		create.samples     = vk::SampleCountFlagBits::e1;
		return graphics.CreateImage(create, out);
	};
	if (!make_tex(vk::Format::eR16G16Sfloat, slot.motion) ||
	    !make_tex(vk::Format::eR32Sfloat, slot.depth)) {
		if (slot.motion.image != nullptr) {
			graphics.DeleteImage(slot.motion);
		}
		if (slot.depth.image != nullptr) {
			graphics.DeleteImage(slot.depth);
		}
		return false;
	}
	slot.width  = w;
	slot.height = h;
	return true;
}

bool SameSize(const Image& image, uint32_t w, uint32_t h) {
	return image.info.extent.width == w && image.info.extent.height == h &&
	       image.backing.image != nullptr && image.info.samples == 1;
}

void CaptureFgSnapshot(State& s, TextureCache& cache, CommandBuffer& buffer, const Pending& p) {
	if (!FrameGenEnabled()) {
		return;
	}
	EnsureDriverCommands(s);
	if (s.prep_command == nullptr) {
		return;
	}
	const auto alive = [&cache](ImageId id) { return id && cache.TryGetImage(id) != nullptr; };
	if (!alive(p.motion) || (!p.depth && !alive(p.color)) || (p.depth && !alive(p.depth))) {
		return;
	}
	auto&  mv    = cache.GetImage(p.motion);
	Image* depth = p.depth ? &cache.GetImage(p.depth) : nullptr;
	Image* color = p.color ? &cache.GetImage(p.color) : nullptr;
	if (!SameSize(mv, p.in_w, p.in_h) ||
	    (depth != nullptr ? !SameSize(*depth, p.in_w, p.in_h)
	                      : (color == nullptr || !SameSize(*color, p.in_w, p.in_h)))) {
		return;
	}

	auto&    pool   = s.fg_pool;
	uint32_t picked = ~0u;
	{
		std::lock_guard lock(pool.mutex);
		for (uint32_t i = 0; i < SnapshotPool::kSlots; i++) {
			const uint32_t idx = (pool.next + i) % SnapshotPool::kSlots;
			if (pool.slots[idx].refs.load(std::memory_order_acquire) == 0) {
				picked    = idx;
				pool.next = (idx + 1) % SnapshotPool::kSlots;
				pool.slots[idx].refs.store(1, std::memory_order_release);
				break;
			}
		}
		if (picked == ~0u) {
			pool.fg_busy_drops++;
			return;
		}
		if (!EnsureSnapshotSlotImages(buffer.GetContext().GetGraphics(), pool.slots[picked], p.in_w,
		                              p.in_h)) {
			pool.slots[picked].refs.store(0, std::memory_order_release);
			return;
		}
	}

	auto& slot = pool.slots[picked];
	buffer.EndRendering();
	const auto cmd = buffer.Handle();
	mv.Transit(vk::ImageLayout::eShaderReadOnlyOptimal, vk::AccessFlagBits2::eShaderSampledRead, {},
	           cmd);
	if (depth != nullptr) {
		depth->Transit(vk::ImageLayout::eShaderReadOnlyOptimal,
		               vk::AccessFlagBits2::eShaderSampledRead, {}, cmd);
	} else {
		color->Transit(vk::ImageLayout::eShaderReadOnlyOptimal,
		               vk::AccessFlagBits2::eShaderSampledRead, {}, cmd);
	}
	TransitVulkanImage(cmd, slot.motion, vk::ImageLayout::eGeneral,
	                   vk::PipelineStageFlagBits2::eComputeShader,
	                   vk::AccessFlagBits2::eShaderStorageWrite);
	TransitVulkanImage(cmd, slot.depth, vk::ImageLayout::eGeneral,
	                   vk::PipelineStageFlagBits2::eComputeShader,
	                   vk::AccessFlagBits2::eShaderStorageWrite);

	KkMetalFxPrepInfo prep {};
	prep.size   = sizeof(prep);
	prep.motion = static_cast<VkImage>(mv.backing.image);
	prep.depth  = depth != nullptr ? static_cast<VkImage>(depth->backing.image) : VK_NULL_HANDLE;
	prep.color  = color != nullptr ? static_cast<VkImage>(color->backing.image) : VK_NULL_HANDLE;
	prep.dst_motion = static_cast<VkImage>(slot.motion.image);
	prep.dst_depth  = static_cast<VkImage>(slot.depth.image);
	prep.mv_bias[0] = s.mv_jitter * (p.jitter_uv[0] - p.jitter_uv[2]);
	prep.mv_bias[1] = s.mv_jitter * (p.jitter_uv[1] - p.jitter_uv[3]);
	prep.depth_near = s.depth_near;
	prep.depth_mode = depth == nullptr ? 1u : 0u;
	const int ok    = s.prep_command(static_cast<VkCommandBuffer>(cmd), &prep);
	buffer.ForgetBoundState();
	if (ok != 1) {
		slot.refs.fetch_sub(1, std::memory_order_acq_rel);
		return;
	}

	FgSnapshot snap;
	snap.slot           = picked;
	snap.in_w           = p.in_w;
	snap.in_h           = p.in_h;
	snap.mv_scale[0]    = -s.mv_sign * static_cast<float>(p.in_w) * p.mv_mul[0];
	snap.mv_scale[1]    = -s.mv_sign * static_cast<float>(p.in_h) * p.mv_mul[1];
	snap.jitter[0]      = s.jitter_sign * p.jitter_uv[0] * static_cast<float>(p.in_w);
	snap.jitter[1]      = s.jitter_sign * p.jitter_uv[1] * static_cast<float>(p.in_h);
	snap.depth_reversed = depth == nullptr ? true : s.depth_reversed;
	const auto rgen     = g_history_reset_gen.load(std::memory_order_acquire);
	snap.cut            = p.cut || p.force_reset || pool.last_reset_gen != rgen;
	pool.last_reset_gen = rgen;
	snap.motion         = &slot.motion;
	snap.depth          = &slot.depth;
	{
		std::lock_guard lock(s.camera.mutex);
		if (s.camera.valid) {
			snap.near_plane    = s.camera.near_plane;
			snap.far_plane     = s.camera.far_plane;
			snap.fov_deg       = s.camera.fov_deg;
			snap.aspect        = s.camera.aspect;
			snap.has_matrices  = s.camera.has_matrices;
			snap.world_to_view = s.camera.world_to_view;
			snap.view_to_clip  = s.camera.view_to_clip;
		}
	}

	FgSnapshot old_pending;
	{
		std::lock_guard lock(pool.mutex);
		old_pending  = pool.pending;
		pool.pending = snap;
	}
	ReleaseFgSnapshot(old_pending);
}

bool LogOnce(State& s, uint64_t hash) {
	for (uint32_t i = 0; i < s.logged_count; i++) {
		if (s.logged_hashes[i] == hash) {
			return false;
		}
	}
	if (s.logged_count == s.logged_hashes.size()) {
		return false;
	}
	s.logged_hashes[s.logged_count++] = hash;
	return true;
}

} // namespace

bool Requested() {
	(void)Get();
	return g_requested_fast.load(std::memory_order_relaxed);
}

Mode GetUpscaleMode() {
	(void)Get();
	return g_upscale_mode.load(std::memory_order_acquire);
}

void SetUpscaleMode(Mode mode) {
	auto& s = Get();
	g_upscale_mode.store(mode, std::memory_order_release);
	g_history_reset_gen.fetch_add(1, std::memory_order_acq_rel);
	UpdateRequestedFlag(s.find, FindWide(), UeEnabled());
	const char* label = mode == Mode::Temporal  ? "temporal"
	                    : mode == Mode::Spatial ? "spatial"
	                                            : "off";
	std::printf("MetalFX: upscaling mode -> %s\n", label);
	std::fflush(stdout);
}

bool FrameGenEnabled() {
	(void)Get();
	return g_fg_enabled.load(std::memory_order_acquire);
}

void SetFrameGenEnabled(bool enabled) {
	auto& s = Get();
	g_fg_enabled.store(enabled, std::memory_order_release);
	g_history_reset_gen.fetch_add(1, std::memory_order_acq_rel);
	if (!enabled) {
		g_fg_shown_ratio.store(1.0, std::memory_order_relaxed);
	}
	UpdateRequestedFlag(s.find, FindWide(), UeEnabled());
	std::printf("MetalFX: frame generation -> %s\n", enabled ? "on (2x)" : "off");
	std::fflush(stdout);
}

bool FrameGenPacingEnabled() {
	(void)Get();
	return g_fg_pace.load(std::memory_order_acquire);
}

void ResetHistory() {
	g_history_reset_gen.fetch_add(1, std::memory_order_acq_rel);
	std::printf("MetalFX: history reset requested\n");
	std::fflush(stdout);
}

double FrameGenShownRatio() {
	return FrameGenEnabled() ? g_fg_shown_ratio.load(std::memory_order_relaxed) : 1.0;
}

void RecordFrameGenShown(bool interpolated) {
	auto&        s      = Get();
	auto&        pool   = s.fg_pool;
	const double target = interpolated ? 2.0 : 1.0;
	const double old    = g_fg_shown_ratio.load(std::memory_order_relaxed);
	g_fg_shown_ratio.store(old + (target - old) * 0.15, std::memory_order_relaxed);
	pool.fg_flips++;
	if (interpolated) {
		pool.fg_evals++;
	}
	const auto now = NowNs();
	if (pool.fg_print_ns == 0) {
		pool.fg_print_ns = now;
		return;
	}
	if (now - pool.fg_print_ns >= 10'000'000'000LL) {
		pool.fg_print_ns = now;
		std::printf("MetalFX FG 10s: interpolated %llu of %llu flips (busy drops %llu)\n",
		            static_cast<unsigned long long>(pool.fg_evals),
		            static_cast<unsigned long long>(pool.fg_flips),
		            static_cast<unsigned long long>(pool.fg_busy_drops));
		std::fflush(stdout);
		pool.fg_evals      = 0;
		pool.fg_flips      = 0;
		pool.fg_busy_drops = 0;
	}
}

void NoteCamera(const PreparedBindings& stage) {
	if (!FrameGenEnabled()) {
		return;
	}
	static const bool use_matrices = [] {
		const char* v = std::getenv("KYTY_METALFX_FG_MATRICES");
		return v != nullptr && std::strcmp(v, "1") == 0;
	}();
	for (const auto& source: stage.buffer_sources) {
		if (source.address == 0 || source.size != 576) {
			continue;
		}
		const auto* m = Guest::Ptr<const float>(source.address + 128);
		Projection  projection;
		if (!DetectProjection(m, projection)) {
			continue;
		}
		auto&           cam = Get().camera;
		std::lock_guard lock(cam.mutex);
		cam.near_plane   = projection.near_plane;
		cam.far_plane    = projection.far_plane;
		cam.fov_deg      = projection.fov_deg;
		cam.aspect       = projection.aspect;
		cam.has_matrices = use_matrices;
		if (use_matrices) {
			std::memcpy(cam.view_to_clip.data(), m, sizeof(cam.view_to_clip));
			cam.view_to_clip[8] = 0.0f;
			cam.view_to_clip[9] = 0.0f;
			std::memcpy(cam.world_to_view.data(), m + 16, sizeof(cam.world_to_view));
		}
		cam.valid = true;
		return;
	}
}

FgSnapshot TakeFlipSnapshot() {
	auto&           pool = Get().fg_pool;
	std::lock_guard lock(pool.mutex);
	FgSnapshot      out = pool.pending;
	pool.pending        = FgSnapshot {};
	return out;
}

void ReleaseFgSnapshot(FgSnapshot& snap) {
	if (snap.slot < SnapshotPool::kSlots) {
		auto& pool = Get().fg_pool;
		pool.slots[snap.slot].refs.fetch_sub(1, std::memory_order_acq_rel);
	}
	snap = FgSnapshot {};
}

bool EncodeFrameInterpolation(CommandBuffer& buffer, VulkanImage& prev_color,
                              VulkanImage& cur_color, VulkanImage& dst_color,
                              const FgSnapshot& snap, float delta_s, bool force_reset) {
	auto& s = Get();
	if (!FrameGenEnabled() || !snap.Valid()) {
		return false;
	}
	EnsureDriverCommands(s);
	if (s.fg_command == nullptr) {
		return false;
	}
	buffer.EndRendering();
	const auto cmd = buffer.Handle();
	TransitVulkanImage(cmd, prev_color, vk::ImageLayout::eShaderReadOnlyOptimal,
	                   vk::PipelineStageFlagBits2::eAllCommands,
	                   vk::AccessFlagBits2::eShaderSampledRead);
	TransitVulkanImage(cmd, cur_color, vk::ImageLayout::eShaderReadOnlyOptimal,
	                   vk::PipelineStageFlagBits2::eAllCommands,
	                   vk::AccessFlagBits2::eShaderSampledRead);
	TransitVulkanImage(cmd, *snap.motion, vk::ImageLayout::eShaderReadOnlyOptimal,
	                   vk::PipelineStageFlagBits2::eAllCommands,
	                   vk::AccessFlagBits2::eShaderSampledRead);
	TransitVulkanImage(cmd, *snap.depth, vk::ImageLayout::eShaderReadOnlyOptimal,
	                   vk::PipelineStageFlagBits2::eAllCommands,
	                   vk::AccessFlagBits2::eShaderSampledRead);
	TransitVulkanImage(cmd, dst_color, vk::ImageLayout::eColorAttachmentOptimal,
	                   vk::PipelineStageFlagBits2::eAllCommands,
	                   vk::AccessFlagBits2::eColorAttachmentWrite);

	KkMetalFxFgInfo info {};
	info.size           = sizeof(info);
	info.color          = static_cast<VkImage>(cur_color.image);
	info.prev_color     = static_cast<VkImage>(prev_color.image);
	info.depth          = static_cast<VkImage>(snap.depth->image);
	info.motion         = static_cast<VkImage>(snap.motion->image);
	info.ui             = VK_NULL_HANDLE;
	info.output         = static_cast<VkImage>(dst_color.image);
	info.in_w           = snap.in_w;
	info.in_h           = snap.in_h;
	info.jitter[0]      = snap.jitter[0];
	info.jitter[1]      = snap.jitter[1];
	info.mv_scale[0]    = snap.mv_scale[0];
	info.mv_scale[1]    = snap.mv_scale[1];
	info.delta_time     = delta_s;
	info.near_plane     = snap.near_plane;
	info.far_plane      = snap.far_plane;
	info.fov_deg        = snap.fov_deg;
	info.aspect         = snap.aspect;
	info.reset          = (snap.cut || force_reset) ? 1u : 0u;
	info.depth_reversed = snap.depth_reversed ? 1u : 0u;
	info.ui_composited  = 0u;
	info.has_matrices   = snap.has_matrices ? 1u : 0u;
	if (snap.has_matrices) {
		std::memcpy(info.world_to_view, snap.world_to_view.data(), sizeof(info.world_to_view));
		std::memcpy(info.view_to_clip, snap.view_to_clip.data(), sizeof(info.view_to_clip));
	}
	const int ok = s.fg_command(static_cast<VkCommandBuffer>(cmd), &info);
	buffer.ForgetBoundState();
	return ok == 1;
}

void ShutdownSnapshots(GraphicContext& graphics) {
	auto&           pool = Get().fg_pool;
	std::lock_guard lock(pool.mutex);
	pool.pending = FgSnapshot {};
	for (auto& slot: pool.slots) {
		if (slot.motion.image != nullptr) {
			graphics.DeleteImage(slot.motion);
		}
		if (slot.depth.image != nullptr) {
			graphics.DeleteImage(slot.depth);
		}
		slot.width  = 0;
		slot.height = 0;
		slot.refs.store(0, std::memory_order_relaxed);
	}
}

bool JitterRequested() {
	static const bool requested = Get().jitter;
	return requested;
}

bool ViewportJitter(uint32_t width, uint32_t height, bool has_depth, uint32_t vertices, float& x,
                    float& y) {
	const auto& s = Get();
	// (an indirect draw has no vertex count here: scene geometry)
	if (!has_depth || (vertices != 0 && vertices <= 4) || width != s.in_w || height != s.in_h ||
	    s.in_w == 0 || (s.jitter_px[0] == 0.0f && s.jitter_px[1] == 0.0f)) {
		return false;
	}
	x = s.jitter_px[0];
	y = s.jitter_px[1];
	return true;
}

// KYTY_ASTRO_TILE_GRID=<tiles x>x<tiles y>|auto (default off; ASTRO BOT 01.007 at a forced internal
// resolution below its DRS level 0): the game takes the 16-px light-tile grid of the scene
// constants (words 0x29b0 / 0x29b4 of the 17904-byte scene buffer: the row pitch forward-lit
// transparents and particles index the tile light lists with) from two per-DRS-level tables in its
// read-only data, tiles y {68, 86, 86, 117, 135} at guest 0x8be984c and tiles x {120, 152, 152,
// 208, 240} at 0x8be9860, while the light culling pass sizes its grid from the real target (80 x 45
// at 1280x720). The level-0 entries are set to the given grid (720p: 80x45, 900p: 100x57) at the
// first flips; anything but the expected tables leaves the game untouched.
void AstroTileGridPatch() {
	static int      state = 0; // 0 not tried, 1 done or refused
	static uint32_t tries = 0;
	if (state != 0) {
		return;
	}
	const char* value = std::getenv("KYTY_ASTRO_TILE_GRID");
	unsigned    tx    = 0;
	unsigned    ty    = 0;
	if (value == nullptr) {
		state = 1;
		return;
	}
	// "auto": ceil(MetalFX input size / 16) per axis (1280x720 -> 80x45, 1600x900 -> 100x57,
	// 1920x1080 -> 120x68 = the game's own level 0, nothing to change), known after the first
	// MetalFX evaluation; an invalid spec ends it.
	const uint32_t in_w = Get().in_w;
	const uint32_t in_h = Get().in_h;
	if (!AstroTileGrid::Resolve(value, in_w, in_h, tx, ty)) {
		// auto waits for the first MetalFX evaluation; an invalid spec or a grid beyond the game's
		// largest level (240x135, its 2160p entry) ends it.
		if (std::strcmp(value, "auto") != 0 || (in_w != 0 && in_h != 0)) {
			state = 1;
			std::printf("AstroTileGrid: KYTY_ASTRO_TILE_GRID=%s (input %ux%u) is not a grid of at "
			            "most %ux%u tiles, "
			            "nothing changed\n",
			            value, in_w, in_h, AstroTileGrid::MAX_TILES_X, AstroTileGrid::MAX_TILES_Y);
			std::fflush(stdout);
		}
		return;
	}
	if (tx == 120 && ty == 68) {
		state = 1;
		return;
	}
	static constexpr uint64_t kTable      = 0x8be984c;
	static constexpr uint32_t kExpect[10] = {68, 86, 86, 117, 135, 120, 152, 152, 208, 240};
	auto*                     words       = Guest::Ptr<uint32_t>(kTable);
	if (std::memcmp(words, kExpect, sizeof(kExpect)) != 0) {
		if (++tries >= 600) {
			state = 1;
			std::printf("AstroTileGrid: tables not found at 0x%llx, nothing changed\n",
			            static_cast<unsigned long long>(kTable));
			std::fflush(stdout);
		}
		return;
	}
	const auto page  = static_cast<uintptr_t>(getpagesize());
	const auto begin = reinterpret_cast<uintptr_t>(words) & ~(page - 1);
	const auto end =
	    (reinterpret_cast<uintptr_t>(words) + sizeof(kExpect) + page - 1) & ~(page - 1);
	if (mprotect(reinterpret_cast<void*>(begin), end - begin, PROT_READ | PROT_WRITE) != 0) {
		state = 1;
		std::printf("AstroTileGrid: mprotect failed (%d), nothing changed\n", errno);
		std::fflush(stdout);
		return;
	}
	words[0] = ty;
	words[5] = tx;
	mprotect(reinterpret_cast<void*>(begin), end - begin, PROT_READ);
	state = 1;
	std::printf("AstroTileGrid: level-0 light tile grid 120x68 -> %ux%u (KYTY_ASTRO_TILE_GRID)\n",
	            tx, ty);
	std::fflush(stdout);
}

void NoteFlip() {
	g_flips.fetch_add(1, std::memory_order_relaxed);
	AstroTileGridPatch();
}

bool ComputeReplace(uint64_t shader_hash) {
	const auto& s = Get();
	return s.compute_replace && GetUpscaleMode() != Mode::Off && s.compute_hash != 0 &&
	       s.compute_hash == shader_hash;
}

namespace {
struct KoConfig {
	std::vector<uint64_t> hashes;
	uint64_t              cycle   = 0;
	int64_t               from_ns = 90'000'000'000LL;
};
const KoConfig& Ko() {
	static const KoConfig config = [] {
		KoConfig c;
		if (const char* value = std::getenv("KYTY_CS_KO"); value != nullptr) {
			for (const char* at = value; *at != '\0';) {
				char*      end  = nullptr;
				const auto hash = std::strtoull(at, &end, 16);
				if (end == at) {
					break;
				}
				if (hash != 0) {
					c.hashes.push_back(hash);
				}
				at = *end == ',' ? end + 1 : end;
				if (*end != ',') {
					break;
				}
			}
		}
		if (const char* value = std::getenv("KYTY_CS_KO_CYCLE"); value != nullptr) {
			c.cycle = std::strtoull(value, nullptr, 10);
		}
		if (const char* value = std::getenv("KYTY_CS_KO_FROM_S"); value != nullptr) {
			c.from_ns = static_cast<int64_t>(std::atoi(value)) * 1'000'000'000LL;
		}
		return c;
	}();
	return config;
}
} // namespace

bool CsKnockoutEnabled() {
	static const bool enabled = !Ko().hashes.empty();
	return enabled;
}

// Called on the command-processor thread for every compute dispatch while enabled.
bool CsKnockout(uint64_t shader_hash) {
	const auto&     c         = Ko();
	static int64_t  first_ns  = 0;
	static uint64_t base_flip = 0;
	static int      state     = -1; // -1 before from_s, 0 off window, 1 on window
	static uint64_t skipped   = 0;
	const auto      now       = NowNs();
	if (first_ns == 0) {
		first_ns = now;
	}
	if (now - first_ns < c.from_ns) {
		return false;
	}
	const auto flips = g_flips.load(std::memory_order_relaxed);
	if (state < 0) {
		base_flip = flips;
	}
	// The first window is OFF (a control window after from_s), then on, off, ...
	const int want = c.cycle == 0 ? 1 : static_cast<int>(((flips - base_flip) / c.cycle) % 2);
	if (want != state) {
		std::printf("CsKo cycle: flip %llu t_us %lld %s skipped %llu\n",
		            static_cast<unsigned long long>(flips), static_cast<long long>(now / 1000),
		            want != 0 ? "on" : "off", static_cast<unsigned long long>(skipped));
		std::fflush(stdout);
		state   = want;
		skipped = 0;
	}
	if (want == 0 || std::find(c.hashes.begin(), c.hashes.end(), shader_hash) == c.hashes.end()) {
		return false;
	}
	skipped++;
	return true;
}

bool FindWide() {
	static const bool wide = [] {
		const char* value = std::getenv("KYTY_METALFX_FIND");
		return value != nullptr && std::strcmp(value, "3") == 0;
	}();
	return wide;
}

namespace {
// KYTY_METALFX_FIND_ANCHOR (metalfx.h): the passes around one dispatch (a UE upscaler pass).
struct AnchorRec {
	struct Img {
		uint32_t   w, h;
		vk::Format format;
		uint64_t   address;
	};
	struct Buf {
		uint64_t address;
		uint32_t size;
	};
	uint64_t            hash        = 0;
	char                kind        = '?';
	uint32_t            image_count = 0, buffer_count = 0;
	Img                 out {};
	std::array<Img, 16> images {};
	std::array<Buf, 8>  buffers {};
};

std::string AnchorText(const AnchorRec& r) {
	std::string text = fmt::format(
	    "{} shader {:016x} output {} images:", r.kind == 'd' ? "draw" : "dispatch", r.hash,
	    r.out.address != 0 ? fmt::format("{}x{}:{}@{:x}", r.out.w, r.out.h,
	                                     vk::to_string(r.out.format), r.out.address)
	                       : std::string("-"));
	for (uint32_t i = 0; i < r.image_count; i++) {
		const auto& m = r.images[i];
		text += m.address != 0
		            ? fmt::format(" {}x{}:{}@{:x}", m.w, m.h, vk::to_string(m.format), m.address)
		            : " -";
	}
	text += " buffers:";
	for (uint32_t i = 0; i < r.buffer_count; i++) {
		text += fmt::format(" {:x}+{}", r.buffers[i].address, r.buffers[i].size);
	}
	return text;
}

bool AnchorShares(const AnchorRec& a, const AnchorRec& b) {
	const auto has = [&b](uint64_t address) {
		if (address == 0) {
			return false;
		}
		if (b.out.address == address) {
			return true;
		}
		for (uint32_t i = 0; i < b.image_count; i++) {
			if (b.images[i].address == address) {
				return true;
			}
		}
		return false;
	};
	// 1x1 and other tiny images are shared dummies, not data flow
	if (a.out.w > 8 && has(a.out.address)) {
		return true;
	}
	for (uint32_t i = 0; i < a.image_count; i++) {
		if (a.images[i].w > 8 && has(a.images[i].address)) {
			return true;
		}
	}
	return false;
}

void AnchorWords(const AnchorRec& r) {
	for (uint32_t i = 0; i < r.buffer_count; i++) {
		const auto& b = r.buffers[i];
		if (b.address == 0 || b.size < 16 || b.size > 16384) {
			continue;
		}
		const auto* w = Guest::Ptr<const uint32_t>(b.address);
		for (uint32_t at = 0; at * 4 < b.size; at += 32) {
			std::string words;
			for (uint32_t k = at; k < at + 32 && (k + 1) * 4 <= b.size; k++) {
				words += fmt::format(" {:08x}", w[k]);
			}
			std::printf("MetalFX anchor:   words %016llx %llx+%u @%u:%s\n",
			            static_cast<unsigned long long>(r.hash),
			            static_cast<unsigned long long>(b.address), b.size, at, words.c_str());
		}
	}
}

void FindAnchor(const char* kind, const PreparedBindings& bindings, TextureCache& cache,
                const Image* out, uint64_t hash, bool started) {
	static const uint64_t anchor = [] {
		const char* value = std::getenv("KYTY_METALFX_FIND_ANCHOR");
		return value != nullptr ? std::strtoull(value, nullptr, 16) : 0ull;
	}();
	if (anchor == 0) {
		return;
	}
	static int frames_left = [] {
		const char* value = std::getenv("KYTY_METALFX_FIND_ANCHOR_FRAMES");
		return value != nullptr ? std::atoi(value) : 2;
	}();
	static std::array<AnchorRec, 64> ring;
	static uint32_t                  ring_next = 0, ring_count = 0;
	static AnchorRec                 anchor_rec;
	static uint64_t                  anchor_flip = ~0ull;
	static uint32_t                  after_count = 0;

	AnchorRec r;
	r.hash = hash;
	r.kind = kind[1] == 'r' ? 'd' : 'c'; // "draw" / "dispatch"
	if (out != nullptr) {
		r.out = {out->info.extent.width, out->info.extent.height, out->backing.format,
		         out->info.data.address};
	}
	for (const auto& binding: bindings.images) {
		if (r.image_count == r.images.size()) {
			break;
		}
		const Image* image = binding.image_id ? cache.TryGetImage(binding.image_id) : nullptr;
		r.images[r.image_count++] =
		    image != nullptr ? AnchorRec::Img {image->info.extent.width, image->info.extent.height,
		                                       image->backing.format, image->info.data.address}
		                     : AnchorRec::Img {};
	}
	for (const auto& source: bindings.buffer_sources) {
		if (r.buffer_count == r.buffers.size()) {
			break;
		}
		r.buffers[r.buffer_count++] = {source.address, static_cast<uint32_t>(source.size)};
	}
	const auto flips = g_flips.load(std::memory_order_relaxed);
	if (anchor_flip == flips && hash != anchor && after_count < 48 && AnchorShares(anchor_rec, r)) {
		std::printf("MetalFX anchor: +%u %s\n", ++after_count, AnchorText(r).c_str());
		std::fflush(stdout);
	}
	if (hash == anchor && started && frames_left > 0 && anchor_flip != flips) {
		frames_left--;
		anchor_flip = flips;
		anchor_rec  = r;
		after_count = 0;
		std::printf("MetalFX anchor: ==== flip %llu %s\n", static_cast<unsigned long long>(flips),
		            AnchorText(r).c_str());
		AnchorWords(r);
		std::array<uint8_t, 64> level {};
		for (uint32_t k = 0; k < ring_count; k++) {
			level[k] =
			    AnchorShares(r, ring[(ring_next + ring.size() - 1 - k) % ring.size()]) ? 1 : 0;
		}
		for (uint32_t k = 0; k < ring_count; k++) {
			const auto& rk = ring[(ring_next + ring.size() - 1 - k) % ring.size()];
			for (uint32_t j = 0; level[k] == 0 && j < ring_count; j++) {
				if (level[j] == 1 &&
				    AnchorShares(ring[(ring_next + ring.size() - 1 - j) % ring.size()], rk)) {
					level[k] = 2;
				}
			}
		}
		for (uint32_t k = 0; k < ring_count; k++) {
			const auto& rk = ring[(ring_next + ring.size() - 1 - k) % ring.size()];
			std::printf("MetalFX anchor: -%u L%u %s\n", k + 1, static_cast<unsigned>(level[k]),
			            AnchorText(rk).c_str());
			if (level[k] == 1 && rk.kind == 'c') {
				AnchorWords(rk);
			}
		}
		std::fflush(stdout);
	}
	ring[ring_next] = r;
	ring_next       = (ring_next + 1) % ring.size();
	ring_count      = std::min<uint32_t>(ring_count + 1, static_cast<uint32_t>(ring.size()));
}
} // namespace

void FindLog(const char* kind, const PreparedBindings& bindings, TextureCache& cache, ImageId output,
             uint32_t color_count) {
	static const uint32_t width = [] {
		const char* value = std::getenv("KYTY_METALFX_FIND_W");
		return value != nullptr ? static_cast<uint32_t>(std::atoi(value)) : 2432u;
	}();
	if (bindings.runtime == nullptr || !*bindings.runtime) {
		return;
	}
	const Image* out    = output ? cache.TryGetImage(output) : nullptr;
	bool         wanted = out != nullptr && out->info.extent.width == width;
	if (out == nullptr) {
		for (const auto& binding: bindings.images) {
			const Image* image = binding.image_id ? cache.TryGetImage(binding.image_id) : nullptr;
			wanted             = wanted || (image != nullptr && image->info.extent.width == width);
		}
	}
	auto&      s    = Get();
	const auto hash = bindings.runtime->program->shader_hash;
	// KYTY_METALFX_FIND_RESET_S=<s>: the once-per-shader list starts again that many seconds after
	// the first call (the steady scene instead of the loading screens), and from then the pass
	// KYTY_METALFX_PASS=<hash> has its images logged and every buffer of up to 64 KiB written to
	// KYTY_DUMP_DIR/mfxcb_<call>_<index>_<address>.bin for its next 6 calls (finding jitter words).
	static const int64_t reset_s = [] {
		const char* value = std::getenv("KYTY_METALFX_FIND_RESET_S");
		return value != nullptr ? static_cast<int64_t>(std::atoi(value)) : 0;
	}();
	static int64_t  first_ns   = 0;
	static bool     reset_done = false;
	static uint32_t pass_calls = 0;
	const auto      now        = NowNs();
	if (first_ns == 0) {
		first_ns = now;
	}
	if (reset_s > 0 && !reset_done && now - first_ns > reset_s * 1'000'000'000LL) {
		reset_done     = true;
		s.logged_count = 0;
		std::printf("MetalFX find3: ---- list restarted after %lld s ----\n",
		            static_cast<long long>(reset_s));
	}
	if (reset_done && s.pass_hash != 0 && hash == s.pass_hash && pass_calls < 6) {
		const uint32_t call = pass_calls++;
		std::string    text;
		for (const auto& binding: bindings.images) {
			if (const Image* image =
			        binding.image_id ? cache.TryGetImage(binding.image_id) : nullptr;
			    image != nullptr) {
				text += fmt::format(" {}x{}:{}@{:x}", image->info.extent.width,
				                    image->info.extent.height, vk::to_string(image->backing.format),
				                    image->info.data.address);
			} else {
				text += " -";
			}
		}
		std::printf("MetalFX find3: pass call %u output %llx images:%s\n", call,
		            static_cast<unsigned long long>(out != nullptr ? out->info.data.address : 0),
		            text.c_str());
		uint32_t index = 0;
		for (const auto& source: bindings.buffer_sources) {
			if (source.address != 0 && source.size >= 4 && source.size <= 65536) {
				const char* dir = std::getenv("KYTY_DUMP_DIR");
				const auto path = fmt::format("{}/mfxcb_{}_{}_{:x}.bin", dir != nullptr ? dir : ".",
				                              call, index, source.address);
				if (auto* file = std::fopen(path.c_str(), "wb"); file != nullptr) {
					std::fwrite(Guest::Ptr<const uint8_t>(source.address), 1, source.size, file);
					std::fclose(file);
				}
			}
			index++;
		}
		std::fflush(stdout);
	}
	FindAnchor(kind, bindings, cache, out, hash, reset_s == 0 || reset_done);
	if (!wanted || !LogOnce(s, hash ^ 0x3333333333333333ull)) {
		return;
	}
	std::string text;
	for (const auto& binding: bindings.images) {
		if (const Image* image = binding.image_id ? cache.TryGetImage(binding.image_id) : nullptr;
		    image != nullptr) {
			text +=
			    fmt::format(" {}x{}:{}@{:x}", image->info.extent.width, image->info.extent.height,
			                vk::to_string(image->backing.format), image->info.data.address);
		} else {
			text += " -";
		}
	}
	std::printf("MetalFX find3: %s shader %016llx targets %u output %s images:%s\n", kind,
	            static_cast<unsigned long long>(hash), color_count,
	            out != nullptr
	                ? fmt::format("{}x{}:{}@{:x}", out->info.extent.width, out->info.extent.height,
	                              vk::to_string(out->backing.format), out->info.data.address)
	                      .c_str()
	                : "-",
	            text.c_str());
	for (const auto& source: bindings.buffer_sources) {
		if (source.address == 0 || source.size < 16 || source.size > 512) {
			continue;
		}
		const auto* w = Guest::Ptr<const uint32_t>(source.address);
		const auto* f = reinterpret_cast<const float*>(w);
		std::string words;
		for (uint32_t i = 0; i < 24 && (i + 1) * 4 <= source.size; i++) {
			words += fmt::format(" {}:{:x}({:.5g})", i, w[i], static_cast<double>(f[i]));
		}
		std::printf("MetalFX find3:   buffer %llx+%u:%s\n",
		            static_cast<unsigned long long>(source.address),
		            static_cast<unsigned>(source.size), words.c_str());
	}
	std::fflush(stdout);
}

namespace {

struct ResAuditConfig {
	int      level      = 0;
	int64_t  from_ns    = 0;
	uint32_t max_lines  = 4000;
	uint32_t base_w     = 1920;
	uint32_t base_h     = 1080;
	uint32_t internal_w = 1280;
	uint32_t internal_h = 720;
};

const ResAuditConfig& ResAuditGet() {
	static const ResAuditConfig config = [] {
		ResAuditConfig c;
		const auto     size = [](const char* name, uint32_t& w, uint32_t& h) {
			if (const char* value = std::getenv(name); value != nullptr) {
				unsigned a = 0;
				unsigned b = 0;
				if (std::sscanf(value, "%ux%u", &a, &b) == 2 && a != 0 && b != 0) {
					w = a;
					h = b;
				}
			}
		};
		if (const char* value = std::getenv("KYTY_RES_AUDIT"); value != nullptr) {
			c.level = std::atoi(value);
		}
		if (const char* value = std::getenv("KYTY_RES_AUDIT_FROM_S"); value != nullptr) {
			c.from_ns = static_cast<int64_t>(std::atoi(value)) * 1'000'000'000LL;
		}
		if (const char* value = std::getenv("KYTY_RES_AUDIT_MAX"); value != nullptr) {
			c.max_lines = static_cast<uint32_t>(std::max(std::atoi(value), 1));
		}
		size("KYTY_RES_AUDIT_BASE", c.base_w, c.base_h);
		size("KYTY_RES_AUDIT_INTERNAL", c.internal_w, c.internal_h);
		if (c.level > 0) {
			std::printf(
			    "ResAudit: on (level %d, base %ux%u, internal %ux%u, from %lld s, max %u lines)\n",
			    c.level, c.base_w, c.base_h, c.internal_w, c.internal_h,
			    static_cast<long long>(c.from_ns / 1'000'000'000LL), c.max_lines);
			std::fflush(stdout);
		}
		return c;
	}();
	return config;
}

// k when (w, h) is (base_w, base_h) / 2^k with the division rounded either way (k = 0..6), else -1.
int DerivedLevel(uint32_t w, uint32_t h, uint32_t base_w, uint32_t base_h) {
	for (int k = 0; k <= 6; k++) {
		const uint32_t d  = 1u << static_cast<uint32_t>(k);
		const uint32_t wf = base_w / d;
		const uint32_t wc = (base_w + d - 1) / d;
		const uint32_t hf = base_h / d;
		const uint32_t hc = (base_h + d - 1) / d;
		if ((w == wf || w == wc) && (h == hf || h == hc)) {
			return k;
		}
	}
	return -1;
}

// k when a grid of `groups` x `threads` covers (base / 2^k) with less than one group to spare.
int GridLevel(const uint32_t* groups, const uint32_t* threads, uint32_t base_w, uint32_t base_h) {
	const uint32_t tx = std::max(threads[0], 1u);
	const uint32_t ty = std::max(threads[1], 1u);
	for (int k = 0; k <= 6; k++) {
		const uint32_t d = 1u << static_cast<uint32_t>(k);
		const uint32_t w = (base_w + d - 1) / d;
		const uint32_t h = (base_h + d - 1) / d;
		if (groups[0] == (w + tx - 1) / tx && groups[1] == (h + ty - 1) / ty &&
		    (groups[0] > 1 || groups[1] > 1)) {
			return k;
		}
	}
	return -1;
}

} // namespace

bool ResAuditEnabled() {
	static const bool enabled = ResAuditGet().level > 0;
	return enabled;
}

void ResAudit(const char* kind, const PreparedBindings& bindings, TextureCache& cache,
              ImageId output, uint32_t color_count, const uint32_t* groups, const uint32_t* threads,
              uint64_t code_address) {
	const auto& c = ResAuditGet();
	if (c.level <= 0 || bindings.runtime == nullptr || !*bindings.runtime) {
		return;
	}
	static std::mutex                   mutex;
	static std::unordered_set<uint64_t> seen;
	static uint32_t                     lines    = 0;
	static int64_t                      first_ns = 0;
	std::lock_guard                     lock(mutex);
	const auto                          now = NowNs();
	if (first_ns == 0) {
		first_ns = now;
	}
	if (now - first_ns < c.from_ns || lines >= c.max_lines) {
		return;
	}
	const uint64_t hash = bindings.runtime->program->shader_hash;
	// KYTY_RES_AUDIT_SHADERS=<hash>[,<hash>...] [KYTY_RES_AUDIT_DUMP_W=<output width>]
	// (diagnostic): for these shaders (draws: only into a first target of that width), the
	// program's code up to s_endpgm goes to KYTY_DUMP_DIR/resaudit_<hash>_code.bin once, and calls
	// 0, 1, 2000, 2001, 8000, 8001, 20000, 20001 log "ResAudit: buffers" (address:size of every
	// bound buffer) and write each buffer of up to 4 MiB to
	// resaudit_<hash>_<call>_<index>_<address>.bin.
	{
		static const std::vector<uint64_t> wanted = [] {
			std::vector<uint64_t> list;
			if (const char* value = std::getenv("KYTY_RES_AUDIT_SHADERS"); value != nullptr) {
				const char* at = value;
				while (*at != 0) {
					char*      end = nullptr;
					const auto h   = std::strtoull(at, &end, 16);
					if (end == at) {
						break;
					}
					list.push_back(h);
					at = *end == ',' ? end + 1 : end;
				}
			}
			return list;
		}();
		static const uint32_t dump_w = [] {
			const char* value = std::getenv("KYTY_RES_AUDIT_DUMP_W");
			return value != nullptr ? static_cast<uint32_t>(std::atoi(value)) : 0u;
		}();
		if (!wanted.empty() && std::find(wanted.begin(), wanted.end(), hash) != wanted.end()) {
			const Image* target = output ? cache.TryGetImage(output) : nullptr;
			if (dump_w == 0 || std::strcmp(kind, "draw") != 0 ||
			    (target != nullptr && target->info.extent.width == dump_w)) {
				static std::unordered_map<uint64_t, uint32_t> calls;
				const uint32_t                                call = calls[hash]++;
				const char*                                   dir  = std::getenv("KYTY_DUMP_DIR");
				if (dir == nullptr) {
					dir = ".";
				}
				if (call == 0 && code_address != 0) {
					const auto* words = Guest::Ptr<const uint32_t>(code_address);
					uint32_t    n     = 0;
					while (n < 0x20000 && words[n] != 0xbf810000u) {
						n++;
					}
					if (auto* file = std::fopen(
					        fmt::format("{}/resaudit_{:016x}_code.bin", dir, hash).c_str(), "wb");
					    file != nullptr) {
						std::fwrite(words, 4, n + 1, file);
						std::fclose(file);
					}
				}
				if (call < 2 || call == 2000 || call == 2001 || call == 8000 || call == 8001 ||
				    call == 20000 || call == 20001) {
					std::string list;
					uint32_t    index = 0;
					for (const auto& source: bindings.buffer_sources) {
						list += fmt::format(" {:x}:{}", source.address, source.size);
						if (source.address != 0 && source.size >= 4 && source.size <= (4u << 20u)) {
							if (auto* file =
							        std::fopen(fmt::format("{}/resaudit_{:016x}_{}_{}_{:x}.bin",
							                               dir, hash, call, index, source.address)
							                       .c_str(),
							                   "wb");
							    file != nullptr) {
								std::fwrite(Guest::Ptr<const uint8_t>(source.address), 1,
								            source.size, file);
								std::fclose(file);
							}
						}
						index++;
					}
					std::string imgs;
					for (const auto& binding: bindings.images) {
						const Image* image =
						    binding.image_id ? cache.TryGetImage(binding.image_id) : nullptr;
						imgs +=
						    image != nullptr
						        ? fmt::format(" {}x{}x{}@{:x}", image->info.extent.width,
						                      image->info.extent.height, image->info.extent.depth,
						                      image->info.data.address)
						        : std::string(" -");
					}
					std::printf("ResAudit: buffers %s shader %016llx code %llx call %u out %ux%u "
					            "buffers:%s images:%s\n",
					            kind, static_cast<unsigned long long>(hash),
					            static_cast<unsigned long long>(code_address), call,
					            target != nullptr ? target->info.extent.width : 0,
					            target != nullptr ? target->info.extent.height : 0, list.c_str(),
					            imgs.c_str());
					std::fflush(stdout);
				}
			}
		}
	}
	uint64_t    sig = hash * 0x9e3779b97f4a7c15ull ^ (std::strcmp(kind, "draw") == 0 ? 1u : 2u);
	const auto  mix = [&sig](uint64_t v) { sig = (sig ^ v) * 0x100000001b3ull; };
	std::string flags;
	std::string text;
	int         img_k   = -1;
	bool        has_720 = false;
	uint32_t    max_w   = 0;
	uint32_t    max_h   = 0;
	const auto  note    = [&](const Image* image, std::string& out) {
		const uint32_t w = image->info.extent.width;
		const uint32_t h = image->info.extent.height;
		mix((static_cast<uint64_t>(w) << 32u) | h);
		const int k = DerivedLevel(w, h, c.base_w, c.base_h);
		if (k >= 0 && (img_k < 0 || k < img_k)) {
			img_k = k;
		}
		has_720 = has_720 || DerivedLevel(w, h, c.internal_w, c.internal_h) >= 0;
		max_w   = std::max(max_w, w);
		max_h   = std::max(max_h, h);
		out += fmt::format(" {}x{}{}:{}@{:x}", w, h,
		                   k >= 0 ? fmt::format("[1080/{}]", 1u << static_cast<uint32_t>(k)) : "",
		                   vk::to_string(image->backing.format), image->info.data.address);
	};
	const Image* out      = output ? cache.TryGetImage(output) : nullptr;
	std::string  out_text = "-";
	if (out != nullptr) {
		out_text.clear();
		note(out, out_text);
	}
	for (const auto& binding: bindings.images) {
		if (const Image* image = binding.image_id ? cache.TryGetImage(binding.image_id) : nullptr;
		    image != nullptr) {
			note(image, text);
		} else {
			text += " -";
		}
	}
	int         grid_k    = -1;
	std::string grid_text = "-";
	if (groups != nullptr && threads != nullptr) {
		mix((static_cast<uint64_t>(groups[0]) << 40u) ^ (static_cast<uint64_t>(groups[1]) << 20u) ^
		    groups[2]);
		grid_k = GridLevel(groups, threads, c.base_w, c.base_h);
		grid_text =
		    fmt::format("{}x{}x{} groups of {}x{}x{} = {}x{}", groups[0], groups[1], groups[2],
		                threads[0], threads[1], threads[2], groups[0] * std::max(threads[0], 1u),
		                groups[1] * std::max(threads[1], 1u));
		const uint32_t cover_w = groups[0] * std::max(threads[0], 1u);
		const uint32_t cover_h = groups[1] * std::max(threads[1], 1u);
		if (max_w != 0 && (cover_w >= max_w + std::max(threads[0], 1u) ||
		                   cover_h >= max_h + std::max(threads[1], 1u))) {
			flags += " grid>img";
		}
	}
	if (img_k >= 0) {
		flags += fmt::format(" img1080/{}", 1u << static_cast<uint32_t>(img_k));
	}
	if (grid_k >= 0) {
		flags += fmt::format(" grid1080/{}", 1u << static_cast<uint32_t>(grid_k));
	}
	if ((img_k >= 0 || grid_k >= 0) && has_720) {
		flags += " mixed";
	}
	if (c.level < 2 && img_k < 0 && grid_k < 0) {
		return;
	}
	if (!seen.insert(sig).second) {
		return;
	}
	lines++;
	std::printf(
	    "ResAudit: %s shader %016llx code %llx targets %u grid %s flags%s output %s images:%s\n",
	    kind, static_cast<unsigned long long>(hash), static_cast<unsigned long long>(code_address),
	    color_count, grid_text.c_str(), flags.empty() ? " -" : flags.c_str(), out_text.c_str(),
	    text.c_str());
	std::fflush(stdout);
}

} // namespace MetalFx

void RenderExecutor::NoteMetalFxTargets(std::span<const RenderColorInfo> colors, ImageId depth) {
	auto& s = MetalFx::Get();
	// Called for every draw before TryMetalFxUpscale: an upscale planned for a draw that was then
	// not recorded (its pipeline not built yet) is dropped; so is a planned sharpen.
	s.pending.valid  = false;
	s.sharpen_output = {};
	if (!depth) {
		return;
	}
	bool recent = false;
	for (const auto id: s.recent_depths) {
		recent = recent || id == depth;
	}
	if (!recent) {
		s.recent_depths[s.recent_depth_next] = depth;
		s.recent_depth_next                  = (s.recent_depth_next + 1) % s.recent_depths.size();
	}
	for (const auto& color: colors) {
		if (!color.image_id) {
			continue;
		}
		bool found = false;
		for (auto& pair: s.depth_pairs) {
			if (pair.color == color.image_id) {
				pair.depth = depth;
				found      = true;
				break;
			}
		}
		if (!found) {
			s.depth_pairs[s.depth_next] = {color.image_id, depth};
			s.depth_next                = (s.depth_next + 1) % s.depth_pairs.size();
		}
	}
}

namespace MetalFx {
namespace {

// Records the upscale of a decoded pass (outside rendering). False: nothing was recorded.
bool Execute(State& s, TextureCache& cache, CommandBuffer& buffer, const Pending& p) {
	const auto alive = [&cache](ImageId id) { return id && cache.TryGetImage(id) != nullptr; };
	if (!alive(p.color) || !alive(p.output) || (p.temporal && !alive(p.motion)) ||
	    (p.depth && !alive(p.depth))) {
		return Fail(s, Fallback::Bindings);
	}
	auto&  color = cache.GetImage(p.color);
	auto&  out   = cache.GetImage(p.output);
	Image* mv    = p.temporal ? &cache.GetImage(p.motion) : nullptr;
	Image* depth = p.temporal && p.depth ? &cache.GetImage(p.depth) : nullptr;
	// mfxreact: the mask must be a live render-size image that is no other input; any doubt = no
	// mask.
	Image* react = nullptr;
	if (p.temporal && p.reactive && !s.react_refused && alive(p.reactive) &&
	    p.reactive != p.color && p.reactive != p.motion && p.reactive != p.depth &&
	    p.reactive != p.output) {
		react = &cache.GetImage(p.reactive);
	}
	// rygpu: content mode = the render-size content inside textures of one larger size
	const uint32_t cw = color.info.extent.width, ch = color.info.extent.height;
	const auto     fit = [&](const Image& image) {
		return p.content ? image.backing.image != nullptr && image.info.samples == 1 &&
		                       ContentFits(image.info.extent.width, image.info.extent.height,
		                                   p.in_w, p.in_h, cw, ch)
		                 : SameSize(image, p.in_w, p.in_h);
	};
	if (react != nullptr && !fit(*react)) {
		react = nullptr;
	}
	if (!fit(color) || !SameSize(out, p.out_w, p.out_h) || (mv != nullptr && !fit(*mv)) ||
	    (depth != nullptr &&
	     (!fit(*depth) ||
	      (!depth->info.IsDepth() &&
	       !(p.layout == Layout::Ue && depth->backing.format == vk::Format::eR32Sfloat))))) {
		return Fail(s, Fallback::Sizes);
	}

	// Native recording: outside rendering, the recorder drained (CommandBuffer::Handle).
	buffer.EndRendering();
	const auto cmd = buffer.Handle();
	color.Transit(vk::ImageLayout::eShaderReadOnlyOptimal, vk::AccessFlagBits2::eShaderSampledRead,
	              {}, cmd);
	if (mv != nullptr) {
		mv->Transit(vk::ImageLayout::eShaderReadOnlyOptimal,
		            vk::AccessFlagBits2::eShaderSampledRead, {}, cmd);
	}
	if (depth != nullptr) {
		depth->Transit(vk::ImageLayout::eShaderReadOnlyOptimal,
		               vk::AccessFlagBits2::eShaderSampledRead, {}, cmd);
	}
	if (react != nullptr) {
		react->Transit(vk::ImageLayout::eShaderReadOnlyOptimal,
		               vk::AccessFlagBits2::eShaderSampledRead, {}, cmd);
	}
	out.Transit(vk::ImageLayout::eGeneral,
	            vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite,
	            {}, cmd);

	KkMetalFxInfo info {};
	info.size = react != nullptr ? sizeof(info) : KK_INFO_V1_SIZE;
	if (react != nullptr) {
		info.reactive      = static_cast<VkImage>(react->backing.image);
		info.react_channel = p.react_channel;
		info.react_gain    = s.reactive_gain;
	}
	info.pre_exposure = s.pre_exposure;
	info.mode   = p.temporal ? 1 : 2;
	info.color  = static_cast<VkImage>(color.backing.image);
	info.depth  = depth != nullptr ? static_cast<VkImage>(depth->backing.image) : VK_NULL_HANDLE;
	info.motion = mv != nullptr ? static_cast<VkImage>(mv->backing.image) : VK_NULL_HANDLE;
	info.output = static_cast<VkImage>(out.backing.image);
	info.in_w   = p.in_w;
	info.in_h   = p.in_h;
	// Jitter in input pixels; motion vectors in UV from previous to current (previous = uv - mv):
	// MetalFX wants pixels pointing at the previous position, without the jitter.
	info.jitter[0]   = s.jitter_sign * p.jitter_uv[0] * static_cast<float>(p.in_w);
	info.jitter[1]   = s.jitter_sign * p.jitter_uv[1] * static_cast<float>(p.in_h);
	info.mv_scale[0] = -s.mv_sign * static_cast<float>(p.in_w) * p.mv_mul[0];
	info.mv_scale[1] = -s.mv_sign * static_cast<float>(p.in_h) * p.mv_mul[1];
	info.mv_bias[0]      = s.mv_jitter * (p.jitter_uv[0] - p.jitter_uv[2]) + p.mv_bias_extra[0];
	info.mv_bias[1]      = s.mv_jitter * (p.jitter_uv[1] - p.jitter_uv[3]) + p.mv_bias_extra[1];
	const auto rgen      = g_history_reset_gen.load(std::memory_order_acquire);
	// rygpu: in content mode a new content size (the game's dynamic resolution) keeps the history
	const bool size_reset = p.content ? (s.content_tex_w != cw || s.content_tex_h != ch)
	                                  : (p.in_w != s.in_w || p.in_h != s.in_h);
	const bool reset_now  = p.cut || p.force_reset || s.last_reset_gen != rgen ||
	                        (s.last_frame != 0 && p.frame != s.last_frame + 1) || size_reset ||
	                        p.out_w != s.out_w || p.out_h != s.out_h;
	s.last_reset_gen     = rgen;
	info.reset           = reset_now ? 1 : 0;
	info.depth_reversed   = (p.depth_reversed >= 0 && !s.depth_reversed_set)
	                            ? static_cast<uint32_t>(p.depth_reversed)
	                        : s.depth_reversed ? 1
	                                           : 0;
	info.auto_exposure  = s.auto_exposure ? 1 : 0;
	info.depth_mode     = p.temporal && depth == nullptr ? 1 : 0;
	info.depth_near     = s.depth_near;
	int result          = s.command(static_cast<VkCommandBuffer>(cmd), &info);
	if (result != 1 && react != nullptr) {
		// An older driver only knows the 96-byte info: draw without the mask from now on.
		s.react_refused = true;
		std::printf("MetalFX reactive: the driver refused the extended info (or the mask): no "
		            "reactive mask from now on\n");
		std::fflush(stdout);
		react         = nullptr;
		info.size     = KK_INFO_V1_SIZE;
		info.reactive = VK_NULL_HANDLE;
		result        = s.command(static_cast<VkCommandBuffer>(cmd), &info);
	}
	buffer.ForgetBoundState();
	if (react != nullptr) {
		s.react_evals++;
	}
	if (result != 1) {
		// Nothing was encoded: the game's picture stays.
		return Fail(s, Fallback::Refused);
	}
	s.last_frame     = p.frame;
	s.last_jitter[0] = info.jitter[0];
	s.last_jitter[1] = info.jitter[1];
	s.in_w           = p.in_w;
	s.in_h           = p.in_h;
	s.out_w          = p.out_w;
	s.out_h          = p.out_h;
	s.content_tex_w  = p.content ? cw : 0;
	s.content_tex_h  = p.content ? ch : 0;
	// The output now holds MetalFX's image: a GPU write of the target, as the draw's would be.
	// (the caller commits it: TextureCache::CommitGpuWrite)
	out.NoteContentWrite();
	s.resets += info.reset;
	s.evaluations++;
	Summary(s);
	return true;
}

// The configuration of this frame: g the game's picture, s spatial, t temporal, a-d temporal with
// the viewport jitter (KYTY_METALFX_CYCLE); changed: a new cycle window starts with this pass.
char CycleConfig(State& s, bool& changed) {
	const Mode live = g_upscale_mode.load(std::memory_order_acquire);
	char config     = live == Mode::Off ? 'g' : live == Mode::Spatial ? 's' : s.jitter ? 'a' : 't';
	changed         = live != s.last_cycle_mode;
	s.last_cycle_mode = live;
	if (s.cycle_every != 0) {
		const auto flips = g_flips.load(std::memory_order_relaxed);
		const int  index =
		    flips < s.cycle_from
		        ? 0
		        : static_cast<int>(((flips - s.cycle_from) / s.cycle_every) % s.cycle_list.size());
		config = s.cycle_list[static_cast<size_t>(index)];
		if (index != s.cycle_index) {
			// "prev": the window that just ended (pass draws, those upscaling from a scene size,
			// the last input size), so an analysis can tell level windows from loading screens.
			std::printf("MetalFX cycle: flip %llu t_us %lld config %c prev draws %llu scene %llu "
			            "in %ux%u\n",
			            static_cast<unsigned long long>(flips),
			            static_cast<long long>(NowNs() / 1000), config,
			            static_cast<unsigned long long>(s.win_draws),
			            static_cast<unsigned long long>(s.win_scene), s.win_in_w, s.win_in_h);
			s.win_draws = 0;
			s.win_scene = 0;
			std::fflush(stdout);
			s.cycle_index = index;
			changed       = true;
		}
	}
	return config;
}

struct UeState {
	bool     log = false, adapter = false, skip = true;
	// rygpu: KYTY_METALFX_UE=log30|fsr30 (the FSR 3.0 block) and its role list
	bool                              fsr30 = false;
	UeRoles                           roles;
	ImageId                           color30, reactive30;
	Fsr3Frame                         block30; // the last block seen, and its flip
	uint64_t                          block30_flip = ~0ull;
	std::unordered_set<uint64_t>      seen30;   // shaders that carried a block themselves
	std::unordered_map<uint64_t, int> ptr_hint; // table word of the block pointer, per shader
	uint64_t         flip  = ~0ull;
	uint32_t index = 0;
	ImageId                           depth, depth_r32, motion, replaced, replaced_second;
	uint32_t         healthy    = 0;
	uint64_t cool_until = 0, last_eval_flip = 0;
	uint64_t skipped = 0, kept = 0;
	int64_t  print_ns = 0;
	Fsr3ResetTracker tracker;
	uint64_t         last_seen_flip = ~0ull;
	uint64_t         block_resets   = 0;
	uint32_t         react_logged   = 0;
	// rygpu: the 10 s render-size line (log30 / fsr30)
	int64_t  win_ns = 0;
	uint32_t win_n = 0, win_min_h = 0, win_max_h = 0;
	float    win_jx = 0.0f;
};
UeState& Ue() {
	static UeState state = [] {
		UeState u;
		if (const char* value = std::getenv("KYTY_METALFX_UE"); value != nullptr) {
			u.log     = std::strcmp(value, "log") == 0 || std::strcmp(value, "fsr3") == 0;
			u.adapter = std::strcmp(value, "fsr3") == 0;
			if (std::strcmp(value, "log30") == 0 || std::strcmp(value, "fsr30") == 0) {
				u.log   = true;
				u.fsr30 = true;
			}
			if (std::strcmp(value, "fsr30") == 0) {
				const char* roles = std::getenv("KYTY_METALFX_UE_ROLES");
				u.adapter         = ParseUeRoles(roles, u.roles);
				std::printf(
				    "MetalFX ue: fsr30 roles %s: %s\n", roles != nullptr ? roles : "(unset)",
				    u.adapter ? "ok"
				              : "missing or malformed (color/motion/output = <hex>:<binding>): "
				                "log only");
				std::fflush(stdout);
			}
		}
		if (const char* value = std::getenv("KYTY_METALFX_UE_SKIP"); value != nullptr) {
			u.skip = std::strcmp(value, "0") != 0;
		}
		return u;
	}();
	return state;
}

// The picture MetalFX made (and sharpened) into the pass's second output as well (SecondOutput):
// two images of one size and format. Outside rendering, after Execute; the caller of UeDispatch
// commits the GPU write. False: nothing was recorded.
bool CopyToSecondOutput(CommandBuffer& buffer, TextureCache& cache, ImageId output, ImageId second,
                        uint64_t hash) {
	Image* from = cache.TryGetImage(output);
	Image* to   = cache.TryGetImage(second);
	if (from == nullptr || to == nullptr) {
		return false;
	}
	const auto cmd = buffer.Handle();
	from->Transit(vk::ImageLayout::eTransferSrcOptimal, vk::AccessFlagBits2::eTransferRead, {},
	              cmd);
	to->Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, {}, cmd);
	vk::ImageCopy region {};
	region.srcSubresource = vk::ImageSubresourceLayers {vk::ImageAspectFlagBits::eColor, 0, 0, 1};
	region.dstSubresource = region.srcSubresource;
	region.extent         = vk::Extent3D {from->info.extent.width, from->info.extent.height, 1};
	cmd.copyImage(from->backing.image, vk::ImageLayout::eTransferSrcOptimal, to->backing.image,
	              vk::ImageLayout::eTransferDstOptimal, 1, &region);
	buffer.ForgetBoundState();
	to->NoteContentWrite();
	static bool logged = false;
	if (!logged) {
		logged = true;
		std::printf("MetalFX ue: shader %016llx writes its picture twice: so does MetalFX\n",
		            static_cast<unsigned long long>(hash));
		std::fflush(stdout);
	}
	return true;
}

} // namespace

bool UeEnabled() {
	static const bool enabled = Ue().log;
	return enabled;
}

ImageId UeOutput() {
	return Ue().replaced;
}

ImageId UeSecondOutput() {
	return Ue().replaced_second;
}

int UeDispatch(CommandBuffer& buffer, const PreparedBindings& bindings, TextureCache& cache,
               const RenderContext* context) {
	if (bindings.runtime == nullptr || !*bindings.runtime) {
		return 0;
	}
	auto&     u = Ue();
	Fsr3Frame f;
	bool      found   = false;
	u.replaced_second = {};
	for (const auto& source: bindings.buffer_sources) {
		if (source.address != 0 && source.size >= 96 && source.size <= 256 &&
		    (u.fsr30
		         ? ParseFsr30Constants(Guest::Ptr<const uint32_t>(source.address), source.size, f)
		         : ParseFsr3Constants(Guest::Ptr<const uint32_t>(source.address), source.size,
		                              f))) {
			found = true;
			break;
		}
	}
	// rygpu fsr30: Snowdrop's converted FSR shaders bind no constant buffer; the block is inline in
	// the flattened shader resource table (or the user data).
	char block_where = found ? 'b' : '-';
	int  block_at    = -1;
	if (!found && u.fsr30 && bindings.runtime->resources != nullptr) {
		const auto& res = *bindings.runtime->resources;
		if ((block_at = FindFsr30Block(res.flattened_srt.data(), res.flattened_srt.size(), f)) >=
		    0) {
			found       = true;
			block_where = 's';
		} else if ((block_at = FindFsr30Block(res.user_data.data(), res.user_data.size(), f)) >=
		           0) {
			found       = true;
			block_where = 'u';
		} else if (context != nullptr) {
			// rygpu: the block in guest memory behind a 64-bit address of the table (Snowdrop)
			const auto h    = bindings.runtime->program->shader_hash;
			const auto hint = u.ptr_hint.find(h);
			const auto read = [context](uint64_t address, size_t bytes) -> const uint32_t* {
				return context->IsMapped(address, bytes) ? Guest::Ptr<const uint32_t>(address)
				                                         : nullptr;
			};
			block_at = FindFsr30Pointer(res.flattened_srt.data(), res.flattened_srt.size(), read, f,
			                            hint != u.ptr_hint.end() ? hint->second : -1);
			if (block_at >= 0) {
				found         = true;
				block_where   = 'P';
				u.ptr_hint[h] = block_at;
			}
		}
	}
	if (u.fsr30) {
		// rygpu: a dispatch of the upscaler without a block of its own uses the block an earlier
		// dispatch of this flip had (the passes share one block)
		const auto now_flip = g_flips.load(std::memory_order_relaxed);
		if (found) {
			u.block30      = f;
			u.block30_flip = now_flip;
		} else if (u.block30_flip == now_flip) {
			const auto h = bindings.runtime->program->shader_hash;
			if (h == u.roles.output.hash || h == u.roles.color.hash || h == u.roles.depth.hash ||
			    h == u.roles.motion.hash || u.roles.Keeps(h) || u.seen30.count(h) != 0) {
				f           = u.block30;
				found       = true;
				block_where = 'p';
			}
		}
		if (found && block_where != 'p') {
			u.seen30.insert(bindings.runtime->program->shader_hash);
		}
	}
	if (!found) {
		// rygpu log30/fsr30: a role dispatch without a block says once what its tables hold
		if (u.fsr30 && bindings.runtime->resources != nullptr) {
			const auto h = bindings.runtime->program->shader_hash;
			if ((h == u.roles.output.hash || h == u.roles.color.hash || u.roles.Keeps(h)) &&
			    LogOnce(Get(), h ^ 0x5555555555555555ull)) {
				const auto& res = *bindings.runtime->resources;
				std::string words;
				for (size_t i = 0; i < res.flattened_srt.size() && i < 48; i++) {
					words += fmt::format(" {}:{:x}", i, res.flattened_srt[i]);
				}
				std::printf("MetalFX ue: fsr30 shader %016llx has no FSR 3.0 block (srt %zu words, "
				            "user data %zu, buffers %zu); srt:%s\n",
				            static_cast<unsigned long long>(h), res.flattened_srt.size(),
				            res.user_data.size(), bindings.buffer_sources.size(), words.c_str());
				std::fflush(stdout);
			}
		}
		return 0;
	}
	auto&      s     = Get();
	const auto flips = g_flips.load(std::memory_order_relaxed);
	if (u.flip != flips) {
		u.flip       = flips;
		u.index      = 0;
		u.depth      = {};
		u.depth_r32  = {};
		u.motion     = {};
		u.color30    = {};
		u.reactive30 = {};
	}
	const uint32_t index = u.index++;
	const auto     hash  = bindings.runtime->program->shader_hash;
	ImageId                       color {}, output {}, second {};
	SecondOutput                  twice      = SecondOutput::None;
	uint32_t       out_colors = 0;
	std::array<MaskCandidate, 16> masks {};
	std::array<ImageId, 16>       mask_ids {};
	size_t                        mask_count    = 0;
	uint32_t                      binding_index = 0;
	bool                          last30        = false;
	if (u.fsr30) {
		// rygpu: by role (every image has the maximum size under dynamic resolution)
		const auto pick = [&](const UeRole& r, ImageId& dst) {
			if (r.Set() && r.hash == hash &&
			    static_cast<size_t>(r.binding) < bindings.images.size()) {
				const ImageId id = bindings.images[static_cast<size_t>(r.binding)].image_id;
				if (id && cache.TryGetImage(id) != nullptr) {
					dst = id;
				}
			}
		};
		pick(u.roles.color, u.color30);
		pick(u.roles.depth, u.depth);
		pick(u.roles.motion, u.motion);
		pick(u.roles.reactive, u.reactive30);
		if (u.roles.output.Set() && u.roles.output.hash == hash) {
			pick(u.roles.output, output);
			last30 = true;
			// The image bound behind the output: the pass may write its picture there too.
			const auto  at    = static_cast<size_t>(u.roles.output.binding) + 1;
			const auto& infos = bindings.runtime->program->info.images;
			if (output && at < bindings.images.size() && at < infos.size()) {
				const ImageId id    = bindings.images[at].image_id;
				const Image*  first = cache.TryGetImage(output);
				const Image*  image = id && id != output ? cache.TryGetImage(id) : nullptr;
				if (image != nullptr) {
					twice = SecondOutputOf(
					    infos[at].written, image->info.extent.width, image->info.extent.height,
					    static_cast<uint64_t>(image->backing.format), first->info.extent.width,
					    first->info.extent.height, static_cast<uint64_t>(first->backing.format));
					second = twice == SecondOutput::Copy ? id : ImageId {};
				}
			}
		}
		color      = u.color30;
		out_colors = output ? 2 : 0;
	}
	for (const auto& binding: bindings.images) {
		if (u.fsr30) {
			break;
		}
		const uint32_t this_binding = binding_index++;
		const Image* image = binding.image_id ? cache.TryGetImage(binding.image_id) : nullptr;
		if (image == nullptr) {
			continue;
		}
		const uint32_t w = image->info.extent.width, h = image->info.extent.height;
		const auto     format     = image->backing.format;
		const bool     render     = w == f.in_w && h == f.in_h;
		const bool     upscaled   = w == f.out_w && h == f.out_h;
		const bool     color_like = format == vk::Format::eB10G11R11UfloatPack32 ||
		                            format == vk::Format::eR16G16B16A16Sfloat;
		if (s.reactive && mask_count < masks.size() && render) {
			const MaskFormat mf = format == vk::Format::eR8Unorm         ? MaskFormat::R8
			                      : format == vk::Format::eR8G8Unorm     ? MaskFormat::RG8
			                      : format == vk::Format::eR8G8B8A8Unorm ? MaskFormat::RGBA8
			                                                             : MaskFormat::Other;
			const auto&      info_images = bindings.runtime->program->info.images;
			masks[mask_count]            = {this_binding, w, h, mf,
			                                this_binding < info_images.size() &&
			                                    info_images[this_binding].written};
			mask_ids[mask_count]         = binding.image_id;
			mask_count++;
		}
		if (render && image->info.IsDepth() && !u.depth) {
			u.depth = binding.image_id;
		} else if (render && format == vk::Format::eR32Sfloat && !u.depth_r32) {
			u.depth_r32 = binding.image_id;
		} else if (render && format == vk::Format::eR16G16Sfloat) {
			u.motion = binding.image_id;
		} else if (render && color_like && !upscaled) {
			color = binding.image_id;
		} else if (upscaled && color_like) {
			output = binding.image_id;
			out_colors++;
		}
	}
	const bool last = u.fsr30 ? last30 : color && out_colors >= 2;
	if (u.fsr30 && LogOnce(s, hash ^ 0x7777777777777777ull)) {
		std::printf(
		    "MetalFX ue: fsr30 #%u shader %016llx role %s render %ux%u (max %ux%u) display "
		    "%ux%u jitter %.4f %.4f mv scale %.6g %.6g cancel %.6g %.6g frame %u pre-exposure "
		    "%.4g depth-inverted %d block %c+%d | picked colour %d depth %d motion %d%s output "
		    "%d keep %d\n",
		    index, static_cast<unsigned long long>(hash), last ? "last" : "other", f.in_w, f.in_h,
		    f.max_w, f.max_h, f.out_w, f.out_h, static_cast<double>(f.jitter[0]),
		    static_cast<double>(f.jitter[1]), static_cast<double>(f.mv_scale[0]),
		    static_cast<double>(f.mv_scale[1]), static_cast<double>(f.mv_cancel[0]),
		    static_cast<double>(f.mv_cancel[1]), f.word31, static_cast<double>(f.pre_exposure),
		    f.depth_inverted ? 1 : 0, block_where, block_at, u.color30 ? 1 : 0, u.depth ? 1 : 0,
		    u.motion ? 1 : 0, u.roles.motion.uv ? " (uv)" : "", output ? 1 : 0,
		    u.roles.Keeps(hash) ? 1 : 0);
		std::fflush(stdout);
	} else if (!u.fsr30 && LogOnce(s, hash ^ 0x7777777777777777ull)) {
		std::printf("MetalFX ue: fsr3 #%u shader %016llx role %s render %ux%u (max %ux%u) upscale "
		            "%ux%u jitter %.4f %.4f mv scale %.3f %.3f | depth %d r32 %d motion %d colour "
		            "%d outputs %u\n",
		            index, static_cast<unsigned long long>(hash),
		            last         ? "last"
		            : index == 0 ? "first"
		                         : "mid",
		            f.in_w, f.in_h, f.max_w, f.max_h, f.out_w, f.out_h,
		            static_cast<double>(f.jitter[0]), static_cast<double>(f.jitter[1]),
		            static_cast<double>(f.mv_scale[0]), static_cast<double>(f.mv_scale[1]),
		            u.depth ? 1 : 0, u.depth_r32 ? 1 : 0, u.motion ? 1 : 0, color ? 1 : 0,
		            out_colors);
		std::fflush(stdout);
		if (s.reactive || s.pre_exposure != 1.0f) {
			const uint32_t* raw = nullptr;
			for (const auto& source: bindings.buffer_sources) {
				Fsr3Frame probe;
				if (source.address != 0 && source.size >= 144 && source.size <= 256 &&
				    ParseFsr3Constants(Guest::Ptr<const uint32_t>(source.address), source.size,
				                       probe)) {
					raw = Guest::Ptr<const uint32_t>(source.address);
					break;
				}
			}
			if (raw != nullptr) {
				std::printf("MetalFX ue block words 24-35 (shader %016llx): %08x %08x %08x %08x "
				            "%08x %08x %08x %08x %08x %08x %08x %08x\n",
				            static_cast<unsigned long long>(hash), raw[24], raw[25], raw[26],
				            raw[27], raw[28], raw[29], raw[30], raw[31], raw[32], raw[33], raw[34],
				            raw[35]);
				std::fflush(stdout);
			}
		}
	}
	// rygpu log30/fsr30: the render size the block carries, once per 10 s (the game's dynamic
	// resolution: smallest / largest / last of the window, and the jitter range), in every mode.
	if (u.fsr30 && last) {
		u.win_min_h = u.win_n == 0 ? f.in_h : std::min(u.win_min_h, f.in_h);
		u.win_max_h = std::max(u.win_max_h, f.in_h);
		u.win_jx    = std::max(u.win_jx, std::fabs(f.jitter[0]));
		u.win_n++;
		if (const auto t = NowNs(); t - u.win_ns > 10'000'000'000LL) {
			if (u.win_ns != 0) {
				std::printf(
				    "MetalFX ue30 10s: blocks %u render %ux%u (height %u..%u) display %ux%u "
				    "max |jitter x| %.3f frame %u\n",
				    u.win_n, f.in_w, f.in_h, u.win_min_h, u.win_max_h, f.out_w, f.out_h,
				    static_cast<double>(u.win_jx), f.word31);
				std::fflush(stdout);
			}
			u.win_ns    = t;
			u.win_n     = 0;
			u.win_max_h = 0;
			u.win_jx    = 0.0f;
		}
	}
	const Mode live_mode = GetUpscaleMode();
	const bool fg_on     = FrameGenEnabled();
	if (!u.adapter || (live_mode != Mode::Temporal && !fg_on)) {
		return 0;
	}
	bool       changed = false;
	const char config  = CycleConfig(s, changed);
	if (config == 'g') {
		u.healthy = 0;
		return 0;
	}
	if (const auto now = NowNs(); now - u.print_ns > 10'000'000'000LL) {
		if (u.print_ns != 0) {
			std::printf("MetalFX ue 10s: fsr3 dispatches skipped %llu kept %llu healthy %u | block "
			            "resets %llu (jitter %llu index %llu) reactive evals %llu%s\n",
			            static_cast<unsigned long long>(u.skipped),
			            static_cast<unsigned long long>(u.kept), u.healthy,
			            static_cast<unsigned long long>(u.block_resets),
			            static_cast<unsigned long long>(u.tracker.jitter_breaks),
			            static_cast<unsigned long long>(u.tracker.index_breaks),
			            static_cast<unsigned long long>(s.react_evals),
			            s.react_refused ? " (refused)" : "");
			std::fflush(stdout);
		}
		u.print_ns = now;
		u.skipped  = 0;
		u.kept     = 0;
	}
	if (!last) {
		// The first dispatch (PrepareInputs) writes the dilated motion vectors MetalFX reads.
		// rygpu fsr30: the inputs are the game's images; only keep= dispatches must still run.
		const bool skippable = u.fsr30 ? !u.roles.Keeps(hash) : index != 0;
		if (skippable && u.skip && u.healthy >= 8 && flips >= u.cool_until) {
			u.skipped++;
			return 1;
		}
		u.kept++;
		return 0;
	}
	s.pass_draws++;
	if (s.cycle_every != 0) {
		s.win_draws++;
		s.win_scene++;
		s.win_in_w = f.in_w;
		s.win_in_h = f.in_h;
	}
	// mfxreact: continuity of the plugin's own block (previous jitter, frame index) -> history
	// restart. The tracker sees every frame's "last" dispatch (also while evaluations are cooling
	// down).
	const bool block_reset = u.tracker.Observe(f, u.last_seen_flip + 1 == flips);
	u.last_seen_flip       = flips;
	u.block_resets += block_reset ? 1 : 0;
	const auto fail = [&](Fallback reason) {
		u.healthy    = 0;
		u.cool_until = flips + 300;
		u.kept++;
		Fail(s, reason);
		return 0;
	};
	const ImageId depth = u.depth ? u.depth : u.depth_r32;
	if (u.fsr30 && (!color || !output)) {
		return fail(Fallback::Bindings);
	}
	// rygpu: an integer view of the colour (seen in a boot phase) keeps the game's upscale
	if (u.fsr30) {
		const Image* ci = cache.TryGetImage(color);
		if (ci == nullptr || !UpscaleColourFormatOk(static_cast<uint32_t>(
		                         static_cast<VkFormat>(ci->backing.format)))) {
			return fail(Fallback::Sizes);
		}
	}
	if (!u.motion) {
		return fail(Fallback::NoMotionVectors);
	}
	if (!depth) {
		return fail(Fallback::NoDepth);
	}
	if (f.in_w >= f.out_w || f.in_h >= f.out_h || f.in_w > s.max_in_w || f.out_w > 3 * f.in_w ||
	    f.out_h > 3 * f.in_h) {
		return fail(Fallback::NoUpscale);
	}
	if (twice == SecondOutput::Own) {
		return fail(Fallback::Sizes); // the title's own pass writes both
	}
	EnsureDriverCommands(s);
	if (live_mode == Mode::Temporal && s.command == nullptr) {
		return fail(Fallback::NoDriver);
	}
	Pending p;
	p.temporal    = true;
	p.layout      = Layout::Ue;
	p.color       = color;
	p.motion      = u.motion;
	p.depth       = depth;
	p.output      = output;
	p.in_w        = f.in_w;
	p.in_h        = f.in_h;
	p.out_w       = f.out_w;
	p.out_h       = f.out_h;
	p.frame       = s.last_frame + 1;
	p.cut         = changed || u.last_eval_flip + 1 != flips;
	p.force_reset = block_reset;
	if (u.fsr30) {
		p.content = true;
		if (!u.roles.motion.uv) {
			// the game's raw vectors: FSR's jitter cancellation becomes the KK motion bias
			p.mv_bias_extra[0] = MotionBiasFromCancel(f.mv_cancel[0], f.mv_scale[0]);
			p.mv_bias_extra[1] = MotionBiasFromCancel(f.mv_cancel[1], f.mv_scale[1]);
		}
		p.reactive       = s.reactive ? u.reactive30 : ImageId {};
		p.react_channel  = 4;
		p.depth_reversed = f.depth_inverted ? 1 : 0;
	}
	if (s.reactive && !s.react_refused && !u.fsr30) {
		const int pick = PickReactiveMask(masks.data(), mask_count, f.in_w, f.in_h, s.reactive_img);
		if (u.react_logged < 12 && (u.react_logged < 3 || u.react_logged % 4 == 0)) {
			for (size_t i = 0; i < mask_count; i++) {
				std::printf("MetalFX reactive: candidate binding %u format %d %ux%u %s%s\n",
				            masks[i].binding, static_cast<int>(masks[i].format), masks[i].width,
				            masks[i].height, masks[i].written ? "written " : "read ",
				            static_cast<int>(i) == pick ? "<- picked" : "");
			}
			if (mask_count == 0 || pick < 0) {
				std::printf("MetalFX reactive: no render-size 8-bit mask image in the Accumulate "
				            "dispatch (%zu candidates)\n",
				            mask_count);
			}
			std::fflush(stdout);
		}
		u.react_logged++;
		if (pick >= 0) {
			const auto& m   = masks[static_cast<size_t>(pick)];
			p.reactive      = mask_ids[static_cast<size_t>(pick)];
			p.react_channel = ReactiveChannel(s.reactive_ch, m.format);
		}
	}
	p.jitter_uv[0] = f.jitter[0] / static_cast<float>(f.in_w);
	p.jitter_uv[1] = s.jitter_sign_y * f.jitter[1] / static_cast<float>(f.in_h);
	p.jitter_uv[2] = p.jitter_uv[0];
	p.jitter_uv[3] = p.jitter_uv[1];
	// rygpu fsr30 with UV motion (FSR's dilated vectors): the block scale is for the raw texture
	p.mv_mul[0] = u.fsr30 && u.roles.motion.uv ? 1.0f : f.mv_scale[0];
	p.mv_mul[1] = u.fsr30 && u.roles.motion.uv ? 1.0f : f.mv_scale[1];
	// mfxlexec: cycle letters a/b/c flip the jitter sign, the motion sign, both
	// (KYTY_METALFX_CYCLE=80,tabc).
	bool executed = true;
	if (live_mode == Mode::Temporal) {
		const float saved_jitter_sign = s.jitter_sign, saved_mv_sign = s.mv_sign;
		if (config == 'a' || config == 'c') {
			s.jitter_sign = -s.jitter_sign;
		}
		if (config == 'b' || config == 'c') {
			s.mv_sign = -s.mv_sign;
		}
		executed      = Execute(s, cache, buffer, p);
		s.jitter_sign = saved_jitter_sign;
		s.mv_sign     = saved_mv_sign;
		if (!executed) {
			u.healthy    = 0;
			u.cool_until = flips + 300;
			u.kept++;
			return 0;
		}
		// rymfxcas (KYTY_SHARPEN, sharpen.h): MetalFX has no sharpen of its own (the FSR 3.0 pass
		// it replaces ends in RCAS): the CAS follows the scaler's output, same kernel and setting
		// as the 01.019 pass. Only on a frame MetalFX really produced; the output is not the
		// scaler's history (MetalFX keeps that itself), so it is sharpened every time. Recorded
		// outside rendering after the driver command (Execute already forgot the bound state).
		if (context != nullptr &&
		    Sharpen::AppliesToMetalFxOutput(Sharpen::Enabled(), p.layout == Layout::Ue, executed)) {
			Sharpen::NotePassDraw();
			Image* sharp_out = cache.TryGetImage(p.output);
			if (sharp_out == nullptr) {
				Sharpen::NoteSkip(Sharpen::Skip::Shape);
			} else {
				const auto sharp_cmd = buffer.Handle();
				const auto sharp =
				    Sharpen::Record(context->GetGraphics(), sharp_cmd, *sharp_out, hash);
				buffer.ForgetBoundState();
				(void)sharp; // Skip::None: the output was written (the caller commits the write)
			}
		}
		if (second && CopyToSecondOutput(buffer, cache, p.output, second, hash)) {
			u.replaced_second = second;
		}
	}
	if (fg_on) {
		CaptureFgSnapshot(s, cache, buffer, p);
	}
	if (live_mode != Mode::Temporal) {
		return 0;
	}
	u.replaced = p.output; // the caller commits the GPU write (UeOutput)
	u.healthy++;
	u.last_eval_flip = flips;
	u.skipped++;
	return 2;
}

namespace {

// v149sharp: the image id as one number for Sharpen::ReadsSharpenedImage (0 = none; a valid id
// has a generation >= 1, so its key is never 0).
uint64_t SharpenKey(ImageId id) {
	return id ? (static_cast<uint64_t>(id.generation) << 32) | id.index : 0;
}

// v149sharp (KYTY_SHARPEN): a draw while the game draws its own temporal upscale pass (MetalFX
// upscale and frame generation off). The known pass (KNOWN_PASSES / KYTY_METALFX_PASS, layouts
// 1019 and 1007) gets its first target sharpened after the draw (FinishMetalFx), unless it reads
// the image sharpened last (then never again: the output is its history).
void NoteSharpenPass(State& s, const PreparedBindings& pixel, ImageId output) {
	const auto hash   = pixel.runtime->program->shader_hash;
	bool       known  = false;
	Layout     layout = Layout::V1007;
	if (s.pass_hash != 0) {
		known  = hash == s.pass_hash;
		layout = s.pass_layout;
	} else {
		for (const auto& pass: KNOWN_PASSES) {
			if (hash == pass.hash) {
				known  = true;
				layout = pass.layout;
			}
		}
	}
	if (!output ||
	    !Sharpen::AppliesToPass(Sharpen::Enabled(), known,
	                            layout == Layout::V1019 || layout == Layout::V1007, false, false)) {
		return;
	}
	Sharpen::NotePassDraw();
	std::array<uint64_t, 32> bound {};
	size_t                   count = 0;
	for (const auto& binding: pixel.images) {
		if (count < bound.size()) {
			bound[count++] = SharpenKey(binding.image_id);
		}
	}
	if (!s.sharpen_feedback && Sharpen::ReadsSharpenedImage(bound.data(), count, s.sharpen_last)) {
		s.sharpen_feedback = true;
		std::printf("Sharpen: shader %016llx reads the image sharpened on its previous draw (its "
		            "output is its history): not sharpened from now on\n",
		            static_cast<unsigned long long>(hash));
		std::fflush(stdout);
	}
	if (s.sharpen_feedback) {
		Sharpen::NoteSkip(Sharpen::Skip::Feedback);
		return;
	}
	s.sharpen_output = output;
	s.sharpen_hash   = hash;
}

} // namespace

} // namespace MetalFx

// True: the pass was replaced (V1019), the draw is done. False: the draw runs; when the pass is one
// that keeps its own draw (V1007) FinishMetalFx records the upscale after it.
bool RenderExecutor::TryMetalFxUpscale(CommandBuffer& buffer, PreparedBindings& pixel,
                                       ImageId output, uint32_t color_count) {
	using namespace MetalFx;
	auto& s         = Get();
	s.pending.valid = false;
	const Mode live_mode = GetUpscaleMode();
	const bool fg_on     = FrameGenEnabled();
	if (pixel.runtime == nullptr || !*pixel.runtime) {
		return false;
	}
	if (live_mode == Mode::Off && !fg_on) {
		if (Sharpen::Enabled()) {
			NoteSharpenPass(s, pixel, output);
		}
		return false;
	}
	const auto hash   = pixel.runtime->program->shader_hash;
	bool       known  = false;
	Layout     layout = Layout::V1007;
	if (s.pass_hash != 0) {
		known  = hash == s.pass_hash;
		layout = s.pass_layout;
	} else {
		for (const auto& pass: KNOWN_PASSES) {
			if (hash == pass.hash) {
				known  = true;
				layout = pass.layout;
			}
		}
	}
	if (!known && s.blit_auto) {
		known  = true;
		layout = Layout::Blit;
	}
	if (!known) {
		return false;
	}
	s.pass_draws++;
	// nps5 diagnostic (KYTY_METALFX_DUMP=n): the first n draws of the matched pass, with its
	// constant words and the images and target it binds, so a layout for the pass can be written
	// from the real values. Off by default.
	if (const char* dump_env = std::getenv("KYTY_METALFX_DUMP");
	    dump_env != nullptr && s.pass_draws <= static_cast<uint64_t>(std::atoi(dump_env))) {
		auto& dcache = m_context.GetTextureCache();
		std::printf(
		    "MetalFX dump: draw %llu shader %016llx color_count %u buffers %zu images %zu\n",
		    static_cast<unsigned long long>(s.pass_draws), static_cast<unsigned long long>(hash),
		    color_count, pixel.buffer_sources.size(), pixel.images.size());
		for (size_t b = 0; b < pixel.buffer_sources.size() && b < 4; b++) {
			const auto& src = pixel.buffer_sources[b];
			std::printf("  buffer %zu: address 0x%llx size %u\n", b,
			            static_cast<unsigned long long>(src.address), src.size);
			if (src.address != 0 && b == 0) {
				const auto*    words = Guest::Ptr<const uint32_t>(src.address);
				const uint32_t n     = src.size / 4 < 64 ? src.size / 4 : 64;
				for (uint32_t i = 0; i + 3 < n; i += 4) {
					float f[4];
					std::memcpy(f, &words[i], sizeof(f));
					std::printf("    [%2u] %08x %08x %08x %08x  (f32 %g %g %g %g)\n", i, words[i],
					            words[i + 1], words[i + 2], words[i + 3], f[0], f[1], f[2], f[3]);
				}
			}
		}
		for (size_t i = 0; i < pixel.images.size(); i++) {
			const Image* im =
			    pixel.images[i].image_id ? dcache.TryGetImage(pixel.images[i].image_id) : nullptr;
			if (im == nullptr) {
				std::printf("  image %zu: not resident\n", i);
				continue;
			}
			std::printf("  image %zu: %ux%u %s depth=%d\n", i, im->info.extent.width,
			            im->info.extent.height, vk::to_string(im->backing.format).c_str(),
			            im->info.IsDepth() ? 1 : 0);
		}
		const Image* out_im = output ? dcache.TryGetImage(output) : nullptr;
		if (out_im != nullptr) {
			std::printf("  output: %ux%u %s\n", out_im->info.extent.width,
			            out_im->info.extent.height, vk::to_string(out_im->backing.format).c_str());
		}
		std::fflush(stdout);
	}
	if (layout == Layout::Input) {
		if (live_mode == Mode::Off) {
			s.pass_draws--;
			return false;
		}
		auto&        icache = m_context.GetTextureCache();
		const Image* target = output ? icache.TryGetImage(output) : nullptr;
		if (color_count != 1 || target == nullptr) {
			return Fail(s, Fallback::Bindings);
		}
		std::array<ImageExtent, 16> extents {};
		const size_t                count = std::min(pixel.images.size(), extents.size());
		for (size_t i = 0; i < count; i++) {
			const auto&  binding = pixel.images[i];
			const Image* image = binding.image_id ? icache.TryGetImage(binding.image_id) : nullptr;
			if (image != nullptr && image->backing.image != nullptr && image->info.samples == 1 &&
			    !image->info.IsDepth() && binding.image_view && binding.mip_views.empty()) {
				extents[i] = {image->info.extent.width, image->info.extent.height, true};
			}
		}
		const uint32_t out_w = target->info.extent.width, out_h = target->info.extent.height;
		const int      pick = PickInputImage(extents.data(), count, out_w, out_h, s.input_index);
		if (pick < 0 || extents[static_cast<size_t>(pick)].width > s.max_in_w) {
			s.input_skips++;
			return Fail(s, Fallback::NoUpscale);
		}
		bool       input_changed = false;
		const char input_config  = CycleConfig(s, input_changed);
		if (input_config == 'g') {
			Summary(s);
			return false;
		}
		EnsureDriverCommands(s);
		if (s.command == nullptr) {
			return Fail(s, Fallback::NoDriver);
		}
		auto&            scene  = icache.GetImage(pixel.images[static_cast<size_t>(pick)].image_id);
		const vk::Format format = scene.backing.format;
		const uint32_t   in_w = scene.info.extent.width, in_h = scene.info.extent.height;
		State::InputImage* copy = nullptr;
		for (auto& entry: s.input_images) {
			if (entry->image.extent.width == out_w && entry->image.extent.height == out_h &&
			    entry->image.format == format) {
				copy = entry.get();
			}
		}
		if (copy == nullptr) {
			auto&               graphics = m_context.GetGraphics();
			auto                entry    = std::make_unique<State::InputImage>();
			vk::ImageCreateInfo create {};
			create.sType         = vk::StructureType::eImageCreateInfo;
			create.imageType     = vk::ImageType::e2D;
			create.extent        = vk::Extent3D {out_w, out_h, 1};
			create.mipLevels     = 1;
			create.arrayLayers   = 1;
			create.format        = format;
			create.tiling        = vk::ImageTiling::eOptimal;
			create.initialLayout = vk::ImageLayout::eUndefined;
			create.usage = vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eStorage |
			               vk::ImageUsageFlagBits::eTransferDst |
			               vk::ImageUsageFlagBits::eTransferSrc;
			create.sharingMode = vk::SharingMode::eExclusive;
			create.samples     = vk::SampleCountFlagBits::e1;
			if (!graphics.CreateImage(create, entry->image)) {
				return Fail(s, Fallback::Refused);
			}
			vk::ImageViewCreateInfo view_info {};
			view_info.image    = entry->image.image;
			view_info.viewType = vk::ImageViewType::e2D;
			view_info.format   = format;
			view_info.subresourceRange =
			    vk::ImageSubresourceRange {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
			if (graphics.device.createImageView(&view_info, nullptr, &entry->view) !=
			    vk::Result::eSuccess) {
				graphics.DeleteImage(entry->image);
				return Fail(s, Fallback::Refused);
			}
			std::printf(
			    "MetalFX input: shader %016llx scales image %d %ux%u:%s to %ux%u before the "
			    "draw\n",
			    static_cast<unsigned long long>(hash), pick, in_w, in_h,
			    vk::to_string(format).c_str(), out_w, out_h);
			std::fflush(stdout);
			copy = entry.get();
			s.input_images.push_back(std::move(entry));
		}
		// Outside rendering (BeginRendering of the draw follows), the recorder drained.
		buffer.EndRendering();
		const auto cmd = buffer.Handle();
		scene.Transit(vk::ImageLayout::eShaderReadOnlyOptimal,
		              vk::AccessFlagBits2::eShaderSampledRead, {}, cmd);
		TransitVulkanImage(
		    cmd, copy->image, vk::ImageLayout::eGeneral, vk::PipelineStageFlagBits2::eAllCommands,
		    vk::AccessFlagBits2::eShaderStorageRead | vk::AccessFlagBits2::eShaderStorageWrite);
		KkMetalFxInfo info {};
		info.size        = KK_INFO_V1_SIZE;
		info.mode        = 2;
		info.color       = static_cast<VkImage>(scene.backing.image);
		info.output      = static_cast<VkImage>(copy->image.image);
		info.in_w        = in_w;
		info.in_h        = in_h;
		info.reset       = input_changed ? 1 : 0;
		const int result = s.command(static_cast<VkCommandBuffer>(cmd), &info);
		buffer.ForgetBoundState();
		if (result != 1) {
			return Fail(s, Fallback::Refused);
		}
		// MetalFX wrote the copy (shader write); the draw samples it.
		copy->image.state.access_mask = vk::AccessFlagBits2::eShaderStorageWrite;
		TransitVulkanImage(cmd, copy->image, vk::ImageLayout::eShaderReadOnlyOptimal,
		                   vk::PipelineStageFlagBits2::eAllCommands,
		                   vk::AccessFlagBits2::eShaderSampledRead);
		// The draw binds the copy's view in place of the scene image's. The image id stays the
		// scene's (its transitions and hazards are the draw's as before); the memo and the draw run
		// must not carry the substituted view to another draw, so both start over.
		auto& binding         = pixel.images[static_cast<size_t>(pick)];
		binding.image_view    = copy->view;
		binding.memo_tag      = 0;
		pixel.texture_program = nullptr;
		pixel.texture_words.clear();
		m_run.valid        = false;
		m_run_active       = false;
		m_run_targets_kept = false;
		for (auto& record: m_run_kept) {
			record.valid = false;
		}
		s.input_evals++;
		s.evaluations++;
		s.in_w  = in_w;
		s.in_h  = in_h;
		s.out_w = out_w;
		s.out_h = out_h;
		Summary(s);
		return false;
	}
	if (layout == Layout::Blit) {
		if (live_mode == Mode::Off) {
			s.pass_draws--;
			return false;
		}
		// mfxlayer: UE's secondary upscale draw (one bound image scaled to a larger single target).
		auto&        blit_cache = m_context.GetTextureCache();
		const Image* target     = output ? blit_cache.TryGetImage(output) : nullptr;
		if (s.blit_auto) {
			// By shape (experiments only): one colour target at least 2560 wide and exactly one
			// bound image larger than 8 texels, which is smaller than the target and has its
			// aspect.
			uint32_t big = 0, fit = 0;
			for (const auto& binding: pixel.images) {
				const Image* image =
				    binding.image_id ? blit_cache.TryGetImage(binding.image_id) : nullptr;
				if (image == nullptr || image->info.extent.width <= 8 || target == nullptr) {
					continue;
				}
				big++;
				const uint32_t w = image->info.extent.width, h = image->info.extent.height;
				const int64_t  skew = static_cast<int64_t>(w) * target->info.extent.height -
				                      static_cast<int64_t>(h) * target->info.extent.width;
				fit +=
				    (w < target->info.extent.width && h < target->info.extent.height && w >= 960 &&
				     std::llabs(skew) <= static_cast<int64_t>(target->info.extent.width +
				                                              target->info.extent.height))
				        ? 1
				        : 0;
			}
			if (color_count != 1 || target == nullptr || target->info.extent.width < 2560 ||
			    big != 1 || fit != 1) {
				s.pass_draws--;
				return false;
			}
			if (LogOnce(s, hash ^ 0x5555555555555555ull)) {
				std::printf("MetalFX blit: auto shader %016llx target %ux%u:%s\n",
				            static_cast<unsigned long long>(hash), target->info.extent.width,
				            target->info.extent.height,
				            vk::to_string(target->backing.format).c_str());
				std::fflush(stdout);
			}
		}
		bool       blit_changed = false;
		const char blit_config  = CycleConfig(s, blit_changed);
		if (color_count != 1 || target == nullptr) {
			return Fail(s, Fallback::Bindings);
		}
		Pending p;
		p.temporal = false;
		p.layout   = layout;
		p.output   = output;
		p.out_w    = target->info.extent.width;
		p.out_h    = target->info.extent.height;
		for (size_t i = 0; i < pixel.images.size(); i++) {
			const Image* image = pixel.images[i].image_id
			                         ? blit_cache.TryGetImage(pixel.images[i].image_id)
			                         : nullptr;
			if (image == nullptr || (s.blit_index >= 0 && static_cast<size_t>(s.blit_index) != i)) {
				continue;
			}
			const uint32_t w = image->info.extent.width, h = image->info.extent.height;
			// the target's aspect within one texel, smaller than the target, the widest such image
			const int64_t skew =
			    static_cast<int64_t>(w) * p.out_h - static_cast<int64_t>(h) * p.out_w;
			if (w < p.out_w && h < p.out_h && w > p.in_w &&
			    std::llabs(skew) <= static_cast<int64_t>(p.out_w + p.out_h)) {
				p.color = pixel.images[i].image_id;
				p.in_w  = w;
				p.in_h  = h;
			}
		}
		if (s.cycle_every != 0) {
			s.win_draws++;
			s.win_in_w = p.in_w;
			s.win_in_h = p.in_h;
			s.win_scene += p.color ? 1 : 0;
		}
		if (blit_config == 'g') {
			Summary(s);
			return false;
		}
		if (!p.color || p.in_w > s.max_in_w) {
			return Fail(s, Fallback::NoUpscale);
		}
		EnsureDriverCommands(s);
		if (s.command == nullptr) {
			return Fail(s, Fallback::NoDriver);
		}
		p.frame = s.last_frame + 1;
		p.cut   = blit_changed;
		if (!Execute(s, blit_cache, buffer, p)) {
			return false;
		}
		blit_cache.CommitGpuWrite(blit_cache.GetImage(p.output));
		return true;
	}
	const bool v1007 = layout == Layout::V1007 || layout == Layout::Playroom;
	// The configuration of this frame: g the game's picture, s spatial, t temporal, a-d temporal
	// with the viewport jitter and MetalFX jitter signs ++, --, +-, -+ (KYTY_METALFX_CYCLE).
	bool changed = false;
	char config  = CycleConfig(s, changed);
	if (s.cycle_every != 0) {
		s.win_draws++;
		if (v1007 && !pixel.buffer_sources.empty() && pixel.buffer_sources[0].address != 0 &&
		    pixel.buffer_sources[0].size >= 40u) {
			const auto* sizes = Guest::Ptr<const uint32_t>(pixel.buffer_sources[0].address);
			s.win_in_w        = sizes[2];
			s.win_in_h        = sizes[3];
			if (sizes[2] != 0 && sizes[2] < sizes[0] && sizes[3] < sizes[1] &&
			    sizes[2] <= s.max_in_w) {
				s.win_scene++;
			}
		}
	}
	const bool jittered = config >= 'a' && config <= 'd';
	if (config == 'g') {
		s.jitter_px[0] = 0.0f;
		s.jitter_px[1] = 0.0f;
		Summary(s);
		if (!fg_on) {
			return false;
		}
	}
	// The profile's shape: V1007 two colour targets (picture, history) and three images.
	if (!output || pixel.images.size() < (v1007 ? 3u : 2u) || (v1007 && color_count != 2) ||
	    pixel.buffer_sources.empty() || pixel.buffer_sources[0].address == 0 ||
	    pixel.buffer_sources[0].size < (v1007 ? 40u : 56u)) {
		return Fail(s, Fallback::Bindings);
	}
	EnsureDriverCommands(s);
	if ((config != 'g' && s.command == nullptr) || (fg_on && s.prep_command == nullptr)) {
		return Fail(s, Fallback::NoDriver);
	}
	// nps5: guest bytes are at guest + bias (dlss.cpp reads the guest address itself: Windows
	// identity map).
	const auto* cb = Guest::Ptr<const uint32_t>(pixel.buffer_sources[0].address);
	Pending     p;
	p.upscale_off = (config == 'g');
	p.temporal    = (config != 's' && config != 'g') || (p.upscale_off && fg_on);
	p.layout      = layout;
	p.output      = output;
	p.motion      = pixel.images[0].image_id;
	p.color       = pixel.images[1].image_id;
	p.after       = v1007 || p.upscale_off;
	bool mv_valid = false;
	if (layout == Layout::Playroom) {
		// The input is the colour image itself (the scene renders at its own size, 2560x1440 with
		// the 1440p render scale); the output is the constants' size.
		p.out_w = cb[0];
		p.out_h = cb[1];
		const Image* colour_im =
		    pixel.images.size() > 1 && pixel.images[1].image_id
		        ? m_context.GetTextureCache().TryGetImage(pixel.images[1].image_id)
		        : nullptr;
		if (colour_im == nullptr) {
			return Fail(s, Fallback::Bindings);
		}
		p.in_w   = colour_im->info.extent.width;
		p.in_h   = colour_im->info.extent.height;
		p.cut    = cb[4] != 0 || changed;
		p.frame  = cb[5];
		mv_valid = cb[7] != 0;
	} else if (v1007) {
		p.out_w = cb[0];
		p.out_h = cb[1];
		p.in_w  = cb[2];
		p.in_h  = cb[3];
		if (p.in_w == 0 || p.in_h == 0 || cb[4] != p.in_w - 1 || cb[5] != p.in_h - 1) {
			return Fail(s, Fallback::Sizes);
		}
		p.cut    = cb[6] == 1;
		p.frame  = cb[7];
		mv_valid = cb[9] != 0;
		p.cut    = p.cut || changed;
		if (s.jitter) {
			// The offset the frame's scene draws had (ViewportJitter), then the next frame's.
			static constexpr float SIGNS[4][2] {{1, 1}, {-1, -1}, {1, -1}, {-1, 1}};
			const auto*            sign    = SIGNS[jittered ? config - 'a' : 0];
			const bool             applied = jittered && p.in_w == s.in_w && p.in_h == s.in_h;
			p.jitter_uv[0] = applied ? sign[0] * s.jitter_px[0] / static_cast<float>(p.in_w) : 0.0f;
			p.jitter_uv[1] =
			    applied ? sign[1] * s.jitter_sign_y * s.jitter_px[1] / static_cast<float>(p.in_h)
			            : 0.0f;
			p.jitter_uv[2]    = p.jitter_uv[0];
			p.jitter_uv[3]    = p.jitter_uv[1];
			const auto halton = [](uint32_t index, uint32_t base) {
				float f = 1.0f, r = 0.0f;
				for (; index > 0; index /= base) {
					f /= static_cast<float>(base);
					r += f * static_cast<float>(index % base);
				}
				return r;
			};
			const float ratio = static_cast<float>(p.out_w) / static_cast<float>(p.in_w);
			const auto  phases =
			    std::max<uint32_t>(8, static_cast<uint32_t>(8.0f * ratio * ratio + 0.999f));
			s.jitter_index = (s.jitter_index + 1) % phases;
			s.jitter_px[0] = jittered ? halton(s.jitter_index + 1, 2) - 0.5f : 0.0f;
			s.jitter_px[1] = jittered ? halton(s.jitter_index + 1, 3) - 0.5f : 0.0f;
		}
	} else {
		std::memcpy(p.jitter_uv, cb, sizeof(p.jitter_uv));
		p.out_w  = cb[4];
		p.out_h  = cb[5];
		p.in_w   = cb[6];
		p.in_h   = cb[7];
		p.frame  = cb[11];
		mv_valid = cb[13] != 0;
	}
	// Only a real upscale from a scene size (not the 1:1 and near-4K passes of the loading screens'
	// dynamic-resolution levels, each of which would cost a scaler of its own).
	// KYTY_METALFX_AA=1 (opt-in, Playroom layout only): the resolve at its own size, MetalFX as
	// anti-aliasing and temporal filter without scaling. Needs KYTY_METALFX_MAX_IN_W >= the render
	// width.
	static const bool aa_1to1 = [] {
		const char* v = std::getenv("KYTY_METALFX_AA");
		return v != nullptr && std::strcmp(v, "1") == 0;
	}();
	if (!UpscaleSizesOk(p.in_w, p.in_h, p.out_w, p.out_h, s.max_in_w,
	                    aa_1to1 && layout == Layout::Playroom)) {
		return Fail(s, Fallback::NoUpscale);
	}
	if ((p.temporal || fg_on) && !mv_valid) {
		return p.upscale_off ? false : Fail(s, Fallback::NoMotionVectors);
	}
	auto& cache = m_context.GetTextureCache();
	if ((p.temporal || fg_on) && (!v1007 || s.depth_attachment)) {
		for (const auto& pair: s.depth_pairs) {
			if (pair.color == p.motion) {
				p.depth = pair.depth;
			}
		}
		// V1007: else the last depth attachment of the input size.
		for (uint32_t i = 0; v1007 && !p.depth && i < s.recent_depths.size(); i++) {
			const auto id = s.recent_depths[(s.recent_depth_next + s.recent_depths.size() - 1 - i) %
			                                s.recent_depths.size()];
			if (id && cache.m_slot_images.try_get(id) != nullptr) {
				const auto& image = cache.GetImage(id);
				if (image.info.extent.width == p.in_w && image.info.extent.height == p.in_h) {
					p.depth = id;
				}
			}
		}
		if (!p.depth && p.temporal) {
			return p.upscale_off ? false : Fail(s, Fallback::NoDepth);
		}
	}
	if (p.after) {
		s.pending       = p;
		s.pending.valid = true;
		return false;
	}
	if (fg_on) {
		CaptureFgSnapshot(s, cache, buffer, p);
	}
	if (!Execute(s, cache, buffer, p)) {
		return false;
	}
	cache.CommitGpuWrite(cache.GetImage(p.output));
	return true;
}

// After the draw of a pass that keeps its own draw: true when the upscale was recorded (rendering
// was ended; no draw-run record may be continued across it).
bool RenderExecutor::FinishMetalFx(CommandBuffer& buffer) {
	using namespace MetalFx;
	auto& s = Get();
	if (s.sharpen_output) {
		// v149sharp: the game's own pass drew its output; the sharpen follows (outside rendering,
		// native recording; the bound state is forgotten afterwards).
		const ImageId id = s.sharpen_output;
		s.sharpen_output = {};
		auto&  cache     = m_context.GetTextureCache();
		Image* out       = cache.TryGetImage(id);
		if (out == nullptr) {
			Sharpen::NoteSkip(Sharpen::Skip::Shape);
			return false;
		}
		buffer.EndRendering();
		const auto cmd    = buffer.Handle();
		const auto result = Sharpen::Record(m_context.GetGraphics(), cmd, *out, s.sharpen_hash);
		buffer.ForgetBoundState();
		if (result == Sharpen::Skip::None) {
			cache.CommitGpuWrite(*out);
			s.sharpen_last = SharpenKey(id);
		}
		return true;
	}
	if (!s.pending.valid) {
		return false;
	}
	s.pending.valid = false;
	auto& cache     = m_context.GetTextureCache();
	if (FrameGenEnabled()) {
		CaptureFgSnapshot(s, cache, buffer, s.pending);
	}
	if (s.pending.upscale_off) {
		return false;
	}
	if (!Execute(s, cache, buffer, s.pending)) {
		return false;
	}
	cache.CommitGpuWrite(cache.GetImage(s.pending.output));
	return true;
}

// After a compute dispatch: when it is the pass that scales the scene colour to the output size
// (State::compute_hash, KYTY_METALFX_COMPUTE_PASS=<hex hash>, 0 = off; ASTRO BOT 01.007 levels:
// images[0] the colour at the scene size, images[1] the output, both RGBA16F), MetalFX overwrites
// the output. Always the SPATIAL scaler: the pass has no motion vectors or depth of its own. The
// game's dispatch has run (its bookkeeping stays as it is); true when the upscale was recorded.
bool RenderExecutor::TryMetalFxCompute(CommandBuffer& buffer, const PreparedBindings& bindings) {
	using namespace MetalFx;
	auto& s = Get();
	if (GetUpscaleMode() == Mode::Off || s.compute_hash == 0 || bindings.runtime == nullptr ||
	    !*bindings.runtime || bindings.runtime->program->shader_hash != s.compute_hash) {
		return false;
	}
	s.pass_draws++;
	auto& cache = m_context.GetTextureCache();
	const uint32_t ci = s.compute_in, co = s.compute_out;
	if (bindings.images.size() <= std::max(ci, co) || ci == co || !bindings.images[ci].image_id ||
	    !bindings.images[co].image_id ||
	    cache.TryGetImage(bindings.images[ci].image_id) == nullptr ||
	    cache.TryGetImage(bindings.images[co].image_id) == nullptr) {
		return Fail(s, Fallback::Bindings);
	}
	Pending p;
	p.temporal = false;
	p.layout   = Layout::V1007;
	p.color    = bindings.images[ci].image_id;
	p.output   = bindings.images[co].image_id;
	{
		const auto& in  = cache.GetImage(p.color);
		const auto& out = cache.GetImage(p.output);
		p.in_w          = in.info.extent.width;
		p.in_h          = in.info.extent.height;
		p.out_w         = out.info.extent.width;
		p.out_h         = out.info.extent.height;
	}
	const bool upscale = p.in_w < p.out_w && p.in_h < p.out_h && p.in_w <= s.max_in_w;
	if (s.cycle_every != 0) {
		s.win_draws++;
		s.win_in_w = p.in_w;
		s.win_in_h = p.in_h;
		s.win_scene += upscale ? 1 : 0;
	}
	bool       changed = false;
	const char config  = CycleConfig(s, changed);
	if (config == 'g') {
		Summary(s);
		return false;
	}
	if (!upscale) {
		return Fail(s, Fallback::NoUpscale);
	}
	EnsureDriverCommands(s);
	if (s.command == nullptr) {
		return Fail(s, Fallback::NoDriver);
	}
	p.frame = s.last_frame + 1;
	if (!Execute(s, cache, buffer, p)) {
		return false;
	}
	cache.CommitGpuWrite(cache.GetImage(p.output));
	return true;
}

} // namespace Libs::Graphics
