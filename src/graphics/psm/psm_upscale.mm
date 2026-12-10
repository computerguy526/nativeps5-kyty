// psm: MetalFX in a title (psm_upscale.h): finds the title's own upscaler among its dispatches and
// draws, and encodes psm_scaler in its place.

#include "graphics/psm/psm_upscale.h"

#include "graphics/host_gpu/renderer/sharpenLogic.h"
#include "graphics/psm/psm.h"
#include "graphics/psm/psm_bind.h"
#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_scaler.h"
#include "graphics/psm/psm_sync.h"
#include "graphics/psm/psm_target.h"
#include "graphics/psm/psm_upscale_logic.h"
#include "graphics/shader/recompiler/ir/ResourceSnapshot.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/shaderBindings.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::Psm::Upscale {

namespace {

namespace IR = ShaderRecompiler::IR;

struct State {
	UeAdapter                    adapter;
	float                        sharpen = 0.0f;
	// fsr30: where a program's block was last (a word of its table), and how often none was found.
	std::unordered_map<uint64_t, int>      ptr_hint;
	std::unordered_map<uint64_t, uint32_t> misses;
	std::vector<id<MTLTexture>>            held; // this flip's images, whose addresses are the ids
	uint64_t                               held_flip = ~0ull;
	// KYTY_METALFX_PASS=<hash>:input
	bool           input       = false;
	uint64_t       input_hash  = 0;
	int            input_index = -1;
	uint64_t       input_draws = 0, input_skips = 0;
	TextureRef     input_ref; // what the next pixel stage reads at input_slot; .texture nil: nothing
	uint32_t       input_slot = 0;
	id<MTLTexture> view       = nil; // input_ref.texture: a view of the scaled image
	id<MTLTexture> view_of    = nil;
	MTLTextureSwizzleChannels view_swizzle {};
	// statistics
	uint64_t last_ns = 0, last_scaled = 0, last_skipped = 0, last_kept = 0, last_failed = 0, last_input = 0;
	uint32_t in_w = 0, in_h = 0, out_w = 0, out_h = 0;
	explicit State(const UeSettings& settings): adapter(settings) {}
};
State* g_state = nullptr; // set by Init, never freed
bool   g_draws = false;

uint64_t Flip() {
	return GetCounters().presents.load(std::memory_order_relaxed);
}

uint64_t NowNs() {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                 std::chrono::steady_clock::now().time_since_epoch())
	                                 .count());
}

ImageClass ClassOf(id<MTLTexture> t) {
	switch (t.pixelFormat) {
		case MTLPixelFormatRG11B10Float:
		case MTLPixelFormatRGBA16Float: return ImageClass::HdrColor;
		case MTLPixelFormatRGBA32Float:
		case MTLPixelFormatRGBA8Unorm:
		case MTLPixelFormatBGRA8Unorm:
		case MTLPixelFormatRGB10A2Unorm:
		case MTLPixelFormatBGR10A2Unorm: return ImageClass::Color;
		case MTLPixelFormatDepth16Unorm:
		case MTLPixelFormatDepth32Float: return ImageClass::Depth;
		case MTLPixelFormatR32Float: return ImageClass::R32F;
		case MTLPixelFormatRG16Float: return ImageClass::RG16F;
		default: return ImageClass::Other;
	}
}

// The FSR block of a dispatch. False: none.
bool FindBlock(State& s, const IR::CompiledShaderInfo& info, const IR::ResourceSnapshot& resources,
               MetalFx::Fsr3Frame& out) {
	const auto& settings = s.adapter.Settings();
	uint32_t    words[64];
	for (size_t i = 0; i < resources.buffers.size() && i < info.info.buffers.size(); i++) {
		ShaderBufferResource v {};
		std::copy_n(resources.buffers[i].dwords.begin(), 4, v.fields);
		const auto size = v.GetSize();
		if (info.info.buffers[i].written || v.Base48() == 0 || size < 96 || size > sizeof(words) ||
		    !Memory::Read(v.Base48(), words, size)) {
			continue;
		}
		if (settings.fsr30 ? MetalFx::ParseFsr30Constants(words, size, out)
		                   : MetalFx::ParseFsr3Constants(words, size, out)) {
			return true;
		}
	}
	if (!settings.fsr30) {
		return false;
	}
	// A block in the resource table, in the user data, or behind an address of the table. A program
	// without one is not asked again after a few tries.
	const auto& roles  = settings.roles;
	const auto  hash   = info.shader_hash;
	auto&       misses = s.misses[hash];
	if (misses >= 16 && hash != roles.output.hash && hash != roles.color.hash &&
	    hash != roles.depth.hash && hash != roles.motion.hash && !roles.Keeps(hash)) {
		return false;
	}
	const auto& srt = resources.flattened_srt;
	if (MetalFx::FindFsr30Block(srt.data(), srt.size(), out) >= 0 ||
	    MetalFx::FindFsr30Block(resources.user_data.data(), resources.user_data.size(), out) >= 0) {
		misses = 0;
		return true;
	}
	const auto read = [&words](uint64_t address, size_t bytes) -> const uint32_t* {
		return Memory::IsMapped(address, bytes) && Memory::Read(address, words, bytes) ? words : nullptr;
	};
	const auto hint = s.ptr_hint.find(hash);
	const int  at   = MetalFx::FindFsr30Pointer(srt.data(), srt.size(), read, out,
	                                            hint != s.ptr_hint.end() ? hint->second : -1);
	if (at < 0) {
		misses++;
		return false;
	}
	misses           = 0;
	s.ptr_hint[hash] = at;
	return true;
}

void Report(State& s) {
	const auto now = NowNs();
	if (s.last_ns == 0) {
		s.last_ns = now;
		return;
	}
	if (now - s.last_ns < 10'000'000'000ull) {
		return;
	}
	const auto& a     = s.adapter;
	const auto  stats = Scaler::GetStats();
	PSM_LOG("metalfx 10 s: scaled %llu (%ux%u -> %ux%u), title passes left out %llu, run %llu, failed %llu%s%s | "
	        "input draws %llu | sharpened %llu resets %llu | %u scalers %u textures %.1f MiB",
	        static_cast<unsigned long long>(a.scaled - s.last_scaled), s.in_w, s.in_h, s.out_w, s.out_h,
	        static_cast<unsigned long long>(a.skipped - s.last_skipped),
	        static_cast<unsigned long long>(a.kept - s.last_kept),
	        static_cast<unsigned long long>(a.failed - s.last_failed),
	        a.failed != s.last_failed ? ": " : "", a.failed != s.last_failed ? a.last_failure : "",
	        static_cast<unsigned long long>(s.input_draws - s.last_input),
	        static_cast<unsigned long long>(stats.sharpened),
	        static_cast<unsigned long long>(stats.resets), stats.scalers, stats.textures,
	        static_cast<double>(stats.bytes) / 1048576.0);
	s.last_ns      = now;
	s.last_scaled  = a.scaled;
	s.last_skipped = a.skipped;
	s.last_kept    = a.kept;
	s.last_failed  = a.failed;
	s.last_input   = s.input_draws;
}

// The dispatch hook (psm_compute): true = the dispatch is not recorded.
bool OnDispatch(const IR::CompiledShaderInfo& info, const IR::ResourceSnapshot& resources) {
	auto&              s    = *g_state;
	const auto         flip = Flip();
	MetalFx::Fsr3Frame block;
	const bool         own = FindBlock(s, info, resources, block);
	if (!own && !s.adapter.Shares(info.shader_hash, flip)) {
		return false;
	}
	if (s.held_flip != flip) {
		s.held_flip = flip;
		s.held.clear();
	}
	static std::vector<UeImage> images;
	images.clear();
	const auto count = std::min(info.info.images.size(), resources.images.size());
	for (size_t i = 0; i < count; i++) {
		const auto ref = GetTexture(info.info.images[i], resources.images[i].dwords.data());
		UeImage    image;
		if (!ref.null && ref.base != nil && ref.base.textureType == MTLTextureType2D &&
		    ref.base.sampleCount == 1) {
			image.id  = reinterpret_cast<uint64_t>((__bridge void*)ref.base);
			image.w   = static_cast<uint32_t>(ref.base.width);
			image.h   = static_cast<uint32_t>(ref.base.height);
			image.cls = ClassOf(ref.base);
			s.held.push_back(ref.base);
		}
		images.push_back(image);
	}
	const auto log = [&](const char* what, const MetalFx::Fsr3Frame& f) {
		static std::unordered_map<uint64_t, bool> logged;
		if (logged.size() < 64 && logged.try_emplace(info.shader_hash, true).second) {
			PSM_LOG("metalfx: upscaler shader %016llx (%s): render %ux%u max %ux%u output %ux%u jitter %.4f "
			        "%.4f mv scale %.4g %.4g, %zu images",
			        static_cast<unsigned long long>(info.shader_hash), what, f.in_w, f.in_h, f.max_w,
			        f.max_h, f.out_w, f.out_h, static_cast<double>(f.jitter[0]),
			        static_cast<double>(f.jitter[1]), static_cast<double>(f.mv_scale[0]),
			        static_cast<double>(f.mv_scale[1]), images.size());
		}
	};
	UeJob      job;
	const auto action =
	    s.adapter.OnDispatch(info.shader_hash, flip, own ? &block : nullptr, images, job);
	if (own) {
		log(action == UeAction::Scale ? "replaced" : action == UeAction::Skip ? "left out" : "runs", block);
	}
	if (action != UeAction::Scale) {
		Report(s);
		return action == UeAction::Skip;
	}
	const auto texture = [&](uint64_t name) -> id<MTLTexture> {
		for (id<MTLTexture> t: s.held) {
			if (reinterpret_cast<uint64_t>((__bridge void*)t) == name) {
				return t;
			}
		}
		return nil;
	};
	Scaler::TemporalJob scale;
	scale.color          = texture(job.color);
	scale.depth          = texture(job.depth);
	scale.motion         = texture(job.motion);
	scale.output         = texture(job.output);
	scale.in_w           = job.frame.in_w;
	scale.in_h           = job.frame.in_h;
	scale.depth_reversed = job.depth_reversed;
	scale.reset          = job.reset;
	scale.auto_exposure  = s.adapter.Settings().auto_exposure;
	scale.sharpen        = s.sharpen;
	std::copy_n(job.jitter, 2, scale.jitter);
	std::copy_n(job.mv_scale, 2, scale.mv_scale);
	// The sizes the shipped stack asks for: the inputs of one size, the content itself without
	// dynamic resolution; the output of the block's size.
	const auto fits = [&](id<MTLTexture> t) {
		return t != nil && (job.content ? MetalFx::ContentFits(static_cast<uint32_t>(t.width),
		                                                       static_cast<uint32_t>(t.height), scale.in_w,
		                                                       scale.in_h,
		                                                       static_cast<uint32_t>(scale.color.width),
		                                                       static_cast<uint32_t>(scale.color.height))
		                                : t.width == scale.in_w && t.height == scale.in_h);
	};
	bool ok = fits(scale.color) && fits(scale.depth) && fits(scale.motion) && scale.output != nil &&
	          scale.output.width == job.frame.out_w && scale.output.height == job.frame.out_h;
	if (ok) {
		for (id<MTLTexture> t: {scale.color, scale.depth, scale.motion, scale.output}) {
			NoteSampled(t); // a pending fast clear of it first
		}
		EndEncoders();
		ok = Scaler::Temporal(CommandBuffer(), scale);
	}
	s.adapter.Done(flip, ok);
	s.in_w  = job.frame.in_w;
	s.in_h  = job.frame.in_h;
	s.out_w = job.frame.out_w;
	s.out_h = job.frame.out_h;
	Report(s);
	return ok;
}

// The image hook (psm_bind): the scaled image in place of the scene image.
bool OnImage(const IR::CompiledShaderInfo& info, uint32_t index, TextureRef& ref) {
	auto& s = *g_state;
	if (s.input_ref.texture == nil || index != s.input_slot || info.shader_hash != s.input_hash ||
	    info.stage != ShaderType::Pixel) {
		return false;
	}
	ref = s.input_ref;
	return true;
}

void ResidentScratch(id<MTLTexture> texture) {
	static std::vector<__weak id<MTLTexture>> known;
	for (id<MTLTexture> t: known) {
		if (t == texture) {
			return;
		}
	}
	std::erase_if(known, [](id<MTLTexture> t) { return t == nil; });
	known.push_back(texture);
	Memory::AddResident(texture);
}

} // namespace

bool DrawActive() noexcept {
	return g_draws;
}

void BeforeDraw(const IR::CompiledShaderInfo& pixel, const IR::ResourceSnapshot& resources,
                const PassInfo& pass) {
	auto& s     = *g_state;
	s.input_ref = {};
	if (pixel.shader_hash != s.input_hash) {
		return;
	}
	// One colour target, larger than one of the images.
	if (pass.color_mask == 0 || (pass.color_mask & (pass.color_mask - 1)) != 0) {
		s.input_skips++;
		return;
	}
	const auto&          target = pass.color[static_cast<size_t>(__builtin_ctz(pass.color_mask))].surface;
	MetalFx::ImageExtent extents[16] {};
	TextureRef           refs[16] {};
	const auto           count = std::min<size_t>({pixel.info.images.size(), resources.images.size(), 16});
	for (size_t i = 0; i < count; i++) {
		const auto& image = pixel.info.images[i];
		if (image.written || image.mip_mode == IR::ImageMipMode::Dynamic) {
			continue;
		}
		refs[i]          = GetTexture(image, resources.images[i].dwords.data());
		id<MTLTexture> t = refs[i].base;
		if (refs[i].null || t == nil || t.textureType != MTLTextureType2D || t.sampleCount != 1 ||
		    ClassOf(t) == ImageClass::Depth) {
			continue;
		}
		extents[i] = {static_cast<uint32_t>(t.width), static_cast<uint32_t>(t.height), true};
	}
	const int pick = MetalFx::PickInputImage(extents, count, target.width, target.height, s.input_index);
	if (pick < 0 || extents[pick].width > s.adapter.Settings().max_in_w) {
		s.input_skips++;
		return;
	}
	const auto&    ref   = refs[pick];
	id<MTLTexture> scene = ref.base;
	// (RenderTarget: what the spatial scaler draws its output with, where it does.)
	id<MTLTexture> scaled = Scaler::Scratch(
	    scene.pixelFormat, target.width, target.height,
	    MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget, 2);
	if (scaled == nil) {
		return;
	}
	NoteSampled(scene);
	EndEncoders();
	Scaler::SpatialJob job;
	job.color  = scene;
	job.output = scaled;
	job.in_w   = extents[pick].width;
	job.in_h   = extents[pick].height;
	if (!Scaler::Spatial(CommandBuffer(), job)) {
		return;
	}
	ResidentScratch(scaled);
	// As the binding's own view: its component selects, and its sRGB or plain twin of the format.
	const auto like = ref.texture.swizzle;
	if (s.view == nil || s.view_of != scaled || s.view.pixelFormat != ref.texture.pixelFormat ||
	    s.view.textureType != ref.texture.textureType ||
	    std::memcmp(&s.view_swizzle, &like, sizeof(like)) != 0) {
		if (s.view != nil) {
			Sync::DeferOperation([old = s.view] { (void)old; }); // frames on the GPU read it
		}
		s.view_of      = scaled;
		s.view_swizzle = like;
		s.view         = [scaled newTextureViewWithPixelFormat:ref.texture.pixelFormat
		                                           textureType:ref.texture.textureType
		                                                levels:NSMakeRange(0, 1)
		                                                slices:NSMakeRange(0, 1)
		                                               swizzle:like];
		PSM_LOG("metalfx: shader %016llx: image %d scaled %ux%u -> %ux%u before the draw%s",
		        static_cast<unsigned long long>(pixel.shader_hash), pick, job.in_w, job.in_h,
		        target.width, target.height, s.view == nil ? " (no view: left out)" : "");
	}
	if (s.view == nil) {
		return;
	}
	s.input_ref.texture     = s.view;
	s.input_ref.resource_id = s.view.gpuResourceID._impl;
	s.input_ref.base        = scaled;
	s.input_ref.null        = false;
	s.input_ref.target      = false; // the scaler's own fences order it
	s.input_ref.stable      = false;
	s.input_slot            = static_cast<uint32_t>(pick);
	s.input_draws++;
	Report(s);
}

void Init() {
	if (g_state != nullptr) {
		return;
	}
	const auto get      = [](const char* name) { return std::getenv(name); };
	const auto settings = ParseUeSettings(get);
	uint64_t   hash     = 0;
	int        index    = -1;
	const bool pass     = settings.mode != MetalFx::Mode::Off && ParseInputPass(std::getenv("KYTY_METALFX_PASS"), hash, index);
	if (!settings.log && !pass) {
		if (settings.mode != MetalFx::Mode::Off) {
			PSM_LOG("metalfx: KYTY_METALFX is set without a pass this renderer knows (KYTY_METALFX_UE, "
			        "KYTY_METALFX_PASS=<hash>:input): off");
		}
		return;
	}
	const Scaler::Order order {.blit_begin    = Sync::OnBlitEncoderBegin,
	                           .blit_end      = Sync::OnBlitEncoderEnd,
	                           .compute_begin = Sync::OnComputeEncoderBegin,
	                           .compute_end   = Sync::OnComputeEncoderEnd};
	Scaler::Init(Device(), order);
	g_state          = new State(settings);
	const auto sharp = Sharpen::ParseConfig(std::getenv("KYTY_SHARPEN"));
	g_state->sharpen = sharp.on ? sharp.strength : 0.0f;
	if (settings.log) {
		Compute::SetDispatchHook(OnDispatch);
	}
	if (pass && Scaler::SupportsSpatial()) {
		g_state->input       = true;
		g_state->input_hash  = hash;
		g_state->input_index = index;
		g_draws              = true;
		SetImageHook(OnImage);
	}
	PSM_LOG("metalfx: mode %s, title upscaler %s%s, input pass %016llx, sharpen %.2f, widest input %u "
	        "(temporal %s, spatial %s on this GPU)",
	        settings.mode == MetalFx::Mode::Temporal  ? "temporal"
	        : settings.mode == MetalFx::Mode::Spatial ? "spatial"
	                                                  : "off",
	        settings.fsr30 ? "fsr30" : settings.log ? "fsr3" : "-",
	        settings.log && !settings.adapter ? " (log only: no roles, or asked for)" : "",
	        static_cast<unsigned long long>(g_state->input ? hash : 0),
	        static_cast<double>(g_state->sharpen), settings.max_in_w,
	        Scaler::SupportsTemporal() ? "yes" : "NO", Scaler::SupportsSpatial() ? "yes" : "NO");
}

int FormatStats(char* out, int size) {
	const auto stats = Scaler::GetStats();
	if (g_state == nullptr || stats.temporal + stats.spatial == 0) {
		return 0;
	}
	return std::snprintf(out, static_cast<size_t>(size),
	                     "temporal %llu spatial %llu sharpened %llu refused %llu | %u scalers %u textures %.1f MiB",
	                     static_cast<unsigned long long>(stats.temporal),
	                     static_cast<unsigned long long>(stats.spatial),
	                     static_cast<unsigned long long>(stats.sharpened),
	                     static_cast<unsigned long long>(stats.refused), stats.scalers, stats.textures,
	                     static_cast<double>(stats.bytes) / 1048576.0);
}

} // namespace Libs::Graphics::Psm::Upscale
