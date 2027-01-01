// psm: MetalFX in a title (psm_upscale.h): finds the title's own upscaler among its dispatches and
// draws, and encodes psm_scaler in its place.

#include "graphics/psm/psm_upscale.h"

#include "graphics/dump_io.h"
#include "graphics/host_gpu/renderer/sharpenLogic.h"
#include "graphics/psm/psm.h"
#include "graphics/psm/psm_bind.h"
#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_present_scale.h"
#include "graphics/psm/psm_scaler.h"
#include "graphics/psm/psm_sync.h"
#include "graphics/psm/psm_target.h"
#include "graphics/psm/psm_upscale_logic.h"
#include "graphics/shader/recompiler/ir/ResourceSnapshot.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/shaderBindings.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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
	TextureRef     input_ref; // what the next pixel stage (of hook_hash) reads at input_slot; .texture nil: nothing
	uint64_t       hook_hash = 0;
	uint32_t       input_slot = 0;
	id<MTLTexture> view       = nil; // input_ref.texture: a view of the scaled image
	id<MTLTexture> view_of    = nil;
	MTLTextureSwizzleChannels view_swizzle {};
	// A title's own upscale pass.
	TitlePass    title;
	bool         titles = false; // a word asks for something at it
	TitleHistory history;
	TitleChanges changes;
	bool         pending = false;   // the draw being made is to be sharpened ...
	SurfaceDesc  pending_target;    // ... here
	__weak id<MTLTexture> sharpened = nil;
	bool         feedback = false;  // the pass reads what it drew last: never sharpened
	uint64_t     title_sharpened = 0, title_scaled = 0, title_failed = 0, last_title = 0;
	const char*  title_failure = "";
	// NPS5_PSM_METALFX_4K.
	FullMode       full_mode = FullMode::Off;
	FullSize       full;
	bool           full_refused = false, full_last = false; // full_last: the last picture was made at the screen's size
	id<MTLTexture> detail = nil, small = nil; // this frame's: the scene at the screen's size, and what its effects were given
	uint64_t       full_draws = 0, last_full = 0;
	// NPS5_PSM_METALFX_JITTER.
	bool           jitter = false;
	SceneJitter    scene;
	struct DepthOf { // the depth plane a colour target was drawn with
		uint64_t color = 0, depth = 0;
	};
	std::array<DepthOf, 16> depths {};
	uint32_t                next_depth = 0;
	uint64_t                seen_color = 0, seen_depth = 0;
	// statistics
	uint64_t last_ns = 0, last_scaled = 0, last_skipped = 0, last_kept = 0, last_failed = 0, last_input = 0;
	uint32_t in_w = 0, in_h = 0, out_w = 0, out_h = 0;
	// Render sizes of the evaluations since the last report (dynamic resolution: KYTY_EOP_TIMESTAMPS=cbtime): size -> count.
	std::array<std::pair<uint32_t, uint32_t>, 8> sizes {};
	void NoteSize(uint32_t w, uint32_t h) {
		const uint32_t key = (w << 16u) | (h & 0xffffu);
		for (auto& [k, n]: sizes) {
			if (n == 0 || k == key) {
				k = key;
				n++;
				return;
			}
		}
		sizes.back() = {0xffffffffu, sizes.back().second + 1}; // "other"
	}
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
	        "input draws %llu | own pass scaled %llu failed %llu%s%s, for the screen %llu | sharpened %llu resets %llu | %u scalers %u "
	        "textures %.1f MiB",
	        static_cast<unsigned long long>(a.scaled - s.last_scaled), s.in_w, s.in_h, s.out_w, s.out_h,
	        static_cast<unsigned long long>(a.skipped - s.last_skipped),
	        static_cast<unsigned long long>(a.kept - s.last_kept),
	        static_cast<unsigned long long>(a.failed - s.last_failed),
	        a.failed != s.last_failed ? ": " : "", a.failed != s.last_failed ? a.last_failure : "",
	        static_cast<unsigned long long>(s.input_draws - s.last_input),
	        static_cast<unsigned long long>(s.title_scaled - s.last_title),
	        static_cast<unsigned long long>(s.title_failed), s.title_failed != 0 ? ": " : "", s.title_failure,
	        static_cast<unsigned long long>(s.full_draws - s.last_full),
	        static_cast<unsigned long long>(stats.sharpened),
	        static_cast<unsigned long long>(stats.resets), stats.scalers, stats.textures,
	        static_cast<double>(stats.bytes) / 1048576.0);
	if (s.sizes[0].second != 0 && s.sizes[1].second != 0) { // more than one render size in the window
		char   text[256] = "";
		size_t at        = 0;
		for (const auto& [k, n]: s.sizes) {
			if (n != 0 && at < sizeof(text)) {
				at += static_cast<size_t>(k == 0xffffffffu ? std::snprintf(text + at, sizeof(text) - at, " other %u", n)
				                                           : std::snprintf(text + at, sizeof(text) - at, " %ux%u %u", k >> 16u, k & 0xffffu, n));
			}
		}
		PSM_LOG("metalfx 10 s render sizes:%s", text);
	} else if (s.sizes[0].second != 0) {
		PSM_LOG("metalfx 10 s render sizes: %ux%u %u", s.sizes[0].first >> 16u, s.sizes[0].first & 0xffffu, s.sizes[0].second);
	}
	s.sizes        = {};
	s.last_ns      = now;
	s.last_scaled  = a.scaled;
	s.last_skipped = a.skipped;
	s.last_kept    = a.kept;
	s.last_failed  = a.failed;
	s.last_input   = s.input_draws;
	s.last_title   = s.title_scaled;
	s.last_full    = s.full_draws;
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
			image.format  = static_cast<uint32_t>(ref.base.pixelFormat);
			image.written = info.info.images[i].written;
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
	scale.content        = job.content;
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
		id<MTLTexture> second = job.second != 0 ? texture(job.second) : nil;
		if (second != nil) {
			NoteSampled(second);
		}
		EndEncoders();
		ok = Scaler::Temporal(CommandBuffer(), scale);
		if (ok && second != nil) {
			[BlitEncoder() copyFromTexture:scale.output
			                   sourceSlice:0
			                   sourceLevel:0
			                  sourceOrigin:MTLOriginMake(0, 0, 0)
			                    sourceSize:MTLSizeMake(scale.output.width, scale.output.height, 1)
			                     toTexture:second
			              destinationSlice:0
			              destinationLevel:0
			             destinationOrigin:MTLOriginMake(0, 0, 0)];
			static bool logged = false;
			if (!logged) {
				logged = true;
				PSM_LOG("metalfx: upscaler shader %016llx writes its picture twice: so does the scaler",
				        static_cast<unsigned long long>(info.shader_hash));
			}
		}
	}
	s.adapter.Done(flip, ok);
	s.in_w  = job.frame.in_w;
	s.in_h  = job.frame.in_h;
	s.NoteSize(s.in_w, s.in_h);
	s.out_w = job.frame.out_w;
	s.out_h = job.frame.out_h;
	Report(s);
	return ok;
}

// The image hook (psm_bind): the scaled image in place of the scene image.
bool OnImage(const IR::CompiledShaderInfo& info, uint32_t index, TextureRef& ref) {
	auto& s = *g_state;
	if (s.input_ref.texture == nil || index != s.input_slot || info.shader_hash != s.hook_hash ||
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

static void InputDraw(const IR::CompiledShaderInfo& pixel, const IR::ResourceSnapshot& resources,
                      const PassInfo& pass);
static void FullDraw(const IR::CompiledShaderInfo& pixel, const IR::ResourceSnapshot& resources, const PassInfo& pass);

// The 2D texture behind image `i` of a draw; nil: none, or not one.
static id<MTLTexture> ImageOf(const IR::CompiledShaderInfo& pixel, const IR::ResourceSnapshot& resources,
                              size_t i) {
	if (i >= pixel.info.images.size() || i >= resources.images.size()) {
		return nil;
	}
	const auto ref = GetTexture(pixel.info.images[i], resources.images[i].dwords.data());
	return ref.null || ref.base == nil || ref.base.textureType != MTLTextureType2D || ref.base.sampleCount != 1
	           ? nil
	           : ref.base;
}

// NPS5_PSM_MFX_DIRECT=1 (off): the title's upscale target gets ShaderWrite for good (WidenTarget; its lossless
// compression goes), so that MetalFX writes it itself: no scratch output and no copy into the target (psm_scaler After).
// The same picture bit for bit (psmpass-2026-12-12: work/psmetal/psmpass/mfxval.mm on captured inputs).
static bool MfxDirect() {
	static const bool on = EnvBool("NPS5_PSM_MFX_DIRECT", false);
	return on;
}

// NPS5_PSM_MFX_CAPTURE=<dir>[,<frames>[,<skip>]] (off; diagnosis, local runs only, never a release): the inputs and
// settings of the temporal scaler for <frames> (16) evaluations after <skip> (600): <dir>/mfx<k>.{color,depth,motion}
// raw texels (whole textures, rows tight) and one line of mfx<k>.txt. Game data: the directory stays on the machine.
struct MfxCapture {
	std::string dir;
	uint32_t    frames = 0, skip = 0, seen = 0;
	bool        on     = false;
};
static MfxCapture& Capture() {
	static MfxCapture c = [] {
		MfxCapture   out;
		const char* word = std::getenv("NPS5_PSM_MFX_CAPTURE");
		if (word == nullptr || *word == '\0') {
			return out;
		}
		std::string w = word;
		const auto  a = w.find(',');
		out.dir       = w.substr(0, a);
		out.frames    = 16;
		out.skip      = 600;
		if (a != std::string::npos) {
			out.frames = static_cast<uint32_t>(std::strtoul(w.c_str() + a + 1, nullptr, 10));
			if (const auto b = w.find(',', a + 1); b != std::string::npos) {
				out.skip = static_cast<uint32_t>(std::strtoul(w.c_str() + b + 1, nullptr, 10));
			}
		}
		out.on = !out.dir.empty() && out.frames > 0;
		PSM_LOG("metalfx: capture of %u evaluations after %u into %s", out.frames, out.skip, out.dir.c_str());
		return out;
	}();
	return c;
}
static uint32_t TexelBytes(MTLPixelFormat f) {
	switch (f) {
		case MTLPixelFormatRGBA16Float:
		case MTLPixelFormatRG32Float: return 8;
		case MTLPixelFormatRGBA32Float: return 16;
		case MTLPixelFormatDepth16Unorm:
		case MTLPixelFormatR16Float: return 2;
		case MTLPixelFormatRG16Float:
		case MTLPixelFormatRG11B10Float:
		case MTLPixelFormatRGBA8Unorm:
		case MTLPixelFormatBGRA8Unorm:
		case MTLPixelFormatRGB10A2Unorm:
		case MTLPixelFormatR32Float:
		case MTLPixelFormatDepth32Float: return 4;
		default: return 0;
	}
}
// Before the scaler is encoded: copies of its inputs, written out when the GPU has made them.
static void CaptureInputs(const Scaler::TemporalJob& job, id<MTLTexture> output) {
	auto& c = Capture();
	if (!c.on || c.seen++ < c.skip || c.seen > c.skip + c.frames) {
		return;
	}
	const uint32_t k = c.seen - c.skip - 1;
	id<MTLTexture> textures[3] {job.color, job.depth, job.motion};
	id<MTLBuffer>  buffers[3] {};
	for (int i = 0; i < 3; i++) {
		const uint32_t bytes = TexelBytes(textures[i].pixelFormat);
		if (bytes == 0) {
			PSM_LOG("metalfx: capture: format %lu has no size here; nothing captured", (unsigned long)textures[i].pixelFormat);
			c.on = false;
			return;
		}
		buffers[i] = [Device() newBufferWithLength:uint64_t {bytes} * textures[i].width * textures[i].height
		                                   options:MTLResourceStorageModeShared];
		if (buffers[i] == nil) {
			return;
		}
		[BlitEncoder() copyFromTexture:textures[i]
		                   sourceSlice:0
		                   sourceLevel:0
		                  sourceOrigin:MTLOriginMake(0, 0, 0)
		                    sourceSize:MTLSizeMake(textures[i].width, textures[i].height, 1)
		                      toBuffer:buffers[i]
		             destinationOffset:0
		        destinationBytesPerRow:uint64_t {bytes} * textures[i].width
		      destinationBytesPerImage:uint64_t {bytes} * textures[i].width * textures[i].height];
	}
	EndEncoders();
	char line[640];
	std::snprintf(line, sizeof(line),
	              "k %u flip %llu color %lu %lux%lu depth %lu %lux%lu motion %lu %lux%lu output %lu %lux%lu usage 0x%lx in %ux%u "
	              "jitter %.9g %.9g mv_scale %.9g %.9g mv_bias %.9g %.9g reversed %d exposure %d reset %d\n",
	              k, static_cast<unsigned long long>(Flip()), (unsigned long)job.color.pixelFormat, (unsigned long)job.color.width,
	              (unsigned long)job.color.height, (unsigned long)job.depth.pixelFormat, (unsigned long)job.depth.width,
	              (unsigned long)job.depth.height, (unsigned long)job.motion.pixelFormat, (unsigned long)job.motion.width,
	              (unsigned long)job.motion.height, (unsigned long)output.pixelFormat, (unsigned long)output.width,
	              (unsigned long)output.height, (unsigned long)output.usage, job.in_w, job.in_h, static_cast<double>(job.jitter[0]),
	              static_cast<double>(job.jitter[1]), static_cast<double>(job.mv_scale[0]), static_cast<double>(job.mv_scale[1]),
	              static_cast<double>(job.mv_bias[0]), static_cast<double>(job.mv_bias[1]), job.depth_reversed ? 1 : 0,
	              job.auto_exposure ? 1 : 0, job.reset ? 1 : 0);
	const std::string base = c.dir + "/mfx" + std::to_string(k), text = line;
	id<MTLBuffer> b0 = buffers[0], b1 = buffers[1], b2 = buffers[2];
	[CommandBuffer() addCompletedHandler:^(id<MTLCommandBuffer>) {
		const char* names[3] {".color", ".depth", ".motion"};
		id<MTLBuffer> list[3] {b0, b1, b2};
		for (int i = 0; i < 3; i++) {
			DumpIo::WriteFile(base + names[i], list[i].contents, list[i].length);
		}
		DumpIo::WriteFile(base + ".txt", text.data(), text.size());
	}];
}

// A draw of the title's own upscale pass. True: MetalFX has made it.
static bool TitleDraw(TitleLayout layout, const IR::CompiledShaderInfo& pixel,
                      const IR::ResourceSnapshot& resources, const PassInfo& pass) {
	auto&       s    = *g_state;
	const auto& mode = s.adapter.Settings().mode;
	const SceneJitter drawn = s.scene; // what this frame's scene was drawn with
	s.scene.Stop();
	if (!pass.color[0].bound) {
		return false;
	}
	const auto& target = pass.color[0].surface;
	TitleFrame  frame;
	bool        constants = false;
	if (layout == TitleLayout::V1019 && mode != MetalFx::Mode::Off && !resources.buffers.empty()) {
		ShaderBufferResource v {};
		std::copy_n(resources.buffers[0].dwords.begin(), 4, v.fields);
		uint32_t words[TitleConstantBytes / 4] {};
		constants = v.Base48() != 0 && v.GetSize() >= sizeof(words) &&
		            Memory::Read(v.Base48(), words, sizeof(words));
		frame     = ParseTitleFrame(words);
	}
	const char* why    = nullptr;
	const auto  action = DecideTitle(layout, mode, s.sharpen > 0.0f, frame, constants,
	                                 std::min(pixel.info.images.size(), resources.images.size()),
	                                 s.adapter.Settings().max_in_w, why);
	const auto  fail   = [&](const char* reason) {
		s.title_failed++;
		s.title_failure = reason;
		s.history.Reset();
		Report(s);
		return false;
	};
	if (uint32_t frames = 0; constants && s.changes.Observe(frame, action == TitleAction::Scale, frames)) {
		PSM_LOG("metalfx: flip %llu: the title's upscale pass %ux%u -> %ux%u, %s%s%s (%u frames of the last way)",
		        static_cast<unsigned long long>(Flip()), frame.in_w, frame.in_h, frame.out_w, frame.out_h,
		        action == TitleAction::Scale ? "by MetalFX" : why != nullptr ? why : "its own", frame.cut ? ", camera cut" : "",
		        frame.motion ? "" : ", no motion", frames);
	}
	if (why != nullptr) {
		return fail(why);
	}
	if (action == TitleAction::Sharpen) {
		for (size_t i = 0; s.sharpened != nil && i < pixel.info.images.size(); i++) {
			if (ImageOf(pixel, resources, i) == s.sharpened && !s.feedback) {
				s.feedback = true;
				PSM_LOG("sharpen: shader %016llx reads what it drew last: not sharpened",
				        static_cast<unsigned long long>(pixel.shader_hash));
			}
		}
		s.pending        = !s.feedback;
		s.pending_target = target;
		return false;
	}
	if (action != TitleAction::Scale) {
		return false;
	}
	id<MTLTexture> motion = ImageOf(pixel, resources, 0), color = ImageOf(pixel, resources, 1), depth = nil;
	id<MTLTexture> output = AcquireTarget(target);
	if (color == nil || output == nil || color.width != frame.in_w || color.height != frame.in_h ||
	    output.width != frame.out_w || output.height != frame.out_h) {
		return fail("the sizes do not fit");
	}
	if (MfxDirect() && (output.usage & MTLTextureUsageShaderWrite) == 0) {
		id<MTLTexture> wide = WidenTarget(target, MTLTextureUsageShaderWrite);
		PSM_LOG("metalfx: the title's target %lux%lu takes MetalFX's output itself%s", (unsigned long)output.width,
		        (unsigned long)output.height, wide != nil && (wide.usage & MTLTextureUsageShaderWrite) != 0 ? "" : ": NOT made");
		if (wide != nil) {
			output = wide;
		}
	}
	const bool temporal = mode == MetalFx::Mode::Temporal;
	if (temporal) {
		ShaderTextureResource t {};
		std::copy_n(resources.images[0].dwords.begin(), 8, t.fields);
		for (const auto& pair: s.depths) {
			if (pair.color != 0 && pair.color == t.Base40()) {
				depth = FindSurface(pair.depth);
			}
		}
		if (depth == nil || motion == nil || depth.width != frame.in_w || depth.height != frame.in_h ||
		    motion.width != frame.in_w || motion.height != frame.in_h) {
			return fail("no depth or motion of the scene's size");
		}
	}
	for (id<MTLTexture> t: {color, motion, depth, output}) {
		NoteSampled(t); // a pending fast clear of it first (nil: nothing)
	}
	EndEncoders();
	bool           ok   = false;
	id<MTLTexture> full = nil; // the scene at the screen's size
	s.detail = s.small = nil;
	if (uint32_t w = 0, h = 0; temporal && s.full_mode == FullMode::Temporal && !s.full_refused &&
	                           s.full.Full(frame.in_w, frame.in_h, frame.out_w, frame.out_h, w, h)) {
		full = Scaler::Scratch(output.pixelFormat, w, h,
		                       MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget, 5);
	}
	if (temporal) {
		Scaler::TemporalJob job;
		job.color  = color;
		job.depth  = depth;
		job.motion = motion;
		job.output = full != nil ? full : output;
		job.in_w   = frame.in_w;
		job.in_h   = frame.in_h;
		const auto& settings = s.adapter.Settings();
		const auto  w = static_cast<float>(frame.in_w), h = static_cast<float>(frame.in_h);
		// Jitter in input pixels; motion in UV, previous = uv - motion, with both frames' jitter in it.
		job.jitter[0]   = settings.jitter_sign * frame.jitter[0] * w;
		job.jitter[1]   = settings.jitter_sign * frame.jitter[1] * h;
		if (float move[2] {}; drawn.Of(frame.in_w, frame.in_h, move)) { // (the motion vectors know nothing of it)
			job.jitter[0] += move[0];
			job.jitter[1] += move[1];
		}
		job.mv_scale[0] = -settings.mv_sign * w;
		job.mv_scale[1] = -settings.mv_sign * h;
		job.mv_bias[0]  = frame.jitter[0] - frame.jitter[2];
		job.mv_bias[1]  = frame.jitter[1] - frame.jitter[3];
		job.depth_reversed = settings.depth_reversed;
		job.auto_exposure  = settings.auto_exposure;
		job.reset          = s.history.Observe(frame) || s.full_last != (full != nil); // (another scaler than the last)
		s.full_last        = full != nil;
		job.sharpen        = full != nil ? s.sharpen : 0.0f;
		CaptureInputs(job, output);
		ok                 = Scaler::Temporal(CommandBuffer(), job) && (full == nil || Scaler::Shrink(CommandBuffer(), full, output));
	} else {
		Scaler::SpatialJob job;
		job.color  = color;
		job.output = output;
		job.in_w   = frame.in_w;
		job.in_h   = frame.in_h;
		ok         = Scaler::Spatial(CommandBuffer(), job);
	}
	if (!ok) {
		s.full_refused = s.full_refused || full != nil; // (the next frame without it)
		return fail("MetalFX refused");
	}
	if (s.full_mode != FullMode::Off) {
		s.full.Drawn(frame.out_w, frame.out_h);
		if (full != nil) {
			s.detail = full;
			s.small  = output;
		}
	}
	if (temporal && s.jitter) {
		s.scene = drawn;
		s.scene.Next(frame.in_w, frame.in_h, full != nil ? static_cast<uint32_t>(full.width) : frame.out_w);
	}
	MarkTargetWritten(target.address);
	if (s.title_scaled++ == 0) {
		PSM_LOG("metalfx: shader %016llx drawn by MetalFX (%s), %ux%u -> %ux%u",
		        static_cast<unsigned long long>(pixel.shader_hash), temporal ? "temporal" : "spatial",
		        frame.in_w, frame.in_h, frame.out_w, frame.out_h);
	}
	s.in_w = frame.in_w, s.in_h = frame.in_h, s.out_w = frame.out_w, s.out_h = frame.out_h;
	s.NoteSize(s.in_w, s.in_h);
	if (full != nil) {
		s.out_w = static_cast<uint32_t>(full.width), s.out_h = static_cast<uint32_t>(full.height);
	}
	Report(s);
	return true;
}

// The depth plane of a draw's colour targets, for the motion vectors' one (KYTY_METALFX=temporal).
static void NoteTargets(State& s, const PassInfo& pass) {
	if (!pass.depth.bound || pass.color_mask == 0) {
		return;
	}
	const auto first = pass.color[static_cast<size_t>(__builtin_ctz(pass.color_mask))].surface.address;
	const auto depth = pass.depth.surface.address;
	if (s.seen_depth == depth && s.seen_color == (first ^ pass.color_mask)) {
		return;
	}
	s.seen_depth = depth;
	s.seen_color = first ^ pass.color_mask;
	for (const auto& color: pass.color) {
		if (!color.bound) {
			continue;
		}
		auto* slot = std::find_if(s.depths.begin(), s.depths.end(),
		                          [&](const auto& d) { return d.color == color.surface.address; });
		if (slot == s.depths.end()) {
			slot = &s.depths[s.next_depth++ % s.depths.size()];
		}
		*slot = {color.surface.address, depth};
	}
}

bool BeforeDraw(const IR::CompiledShaderInfo& pixel, const IR::ResourceSnapshot& resources,
                const PassInfo& pass) {
	auto& s     = *g_state;
	s.input_ref = {};
	s.pending   = false;
	if (s.input && pixel.shader_hash == s.input_hash) {
		InputDraw(pixel, resources, pass);
		return false;
	}
	if (!s.titles) {
		return false;
	}
	if (const auto layout = s.title.Of(pixel.shader_hash); layout != TitleLayout::None) {
		return TitleDraw(layout, pixel, resources, pass);
	}
	if (s.full_mode != FullMode::Off && s.full.Waiting()) {
		FullDraw(pixel, resources, pass);
	}
	if (s.adapter.Settings().mode == MetalFx::Mode::Temporal) {
		NoteTargets(s, pass);
	}
	return false;
}

void AfterDraw() {
	if (g_state == nullptr || !g_state->pending) {
		return;
	}
	auto& s   = *g_state;
	s.pending = false;
	EndEncoders();
	id<MTLTexture> output = AcquireTarget(s.pending_target);
	if (output != nil && Scaler::Sharpen(CommandBuffer(), output, s.sharpen)) {
		MarkTargetWritten(s.pending_target.address);
		s.sharpened = output;
		if (s.title_sharpened++ == 0) {
			PSM_LOG("sharpen: the title's upscaled picture, %lux%lu, strength %.2f",
			        static_cast<unsigned long>(output.width), static_cast<unsigned long>(output.height),
			        static_cast<double>(s.sharpen));
		}
	}
	Report(s);
}

// The 2D colour images of a draw, at most 16, as they are bound; .base nil: another image.
static size_t FlatImages(const IR::CompiledShaderInfo& pixel, const IR::ResourceSnapshot& resources, TextureRef (&refs)[16]) {
	const auto count = std::min<size_t>({pixel.info.images.size(), resources.images.size(), 16});
	for (size_t i = 0; i < count; i++) {
		const auto& image = pixel.info.images[i];
		if (image.written || image.mip_mode == IR::ImageMipMode::Dynamic) {
			continue;
		}
		refs[i]          = GetTexture(image, resources.images[i].dwords.data());
		id<MTLTexture> t = refs[i].base;
		if (refs[i].null || t == nil || t.textureType != MTLTextureType2D || t.sampleCount != 1 ||
		    ClassOf(t) == ImageClass::Depth) {
			refs[i].base = nil;
		}
	}
	return count;
}

// The draw about to be made reads `scaled` in place of its image `slot`, which is bound as `ref`.
static bool HookImage(State& s, uint64_t hash, uint32_t slot, const TextureRef& ref, id<MTLTexture> scaled) {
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
		PSM_LOG("metalfx: shader %016llx: image %u scaled %lux%lu -> %lux%lu before the draw%s",
		        static_cast<unsigned long long>(hash), slot, static_cast<unsigned long>(ref.base.width),
		        static_cast<unsigned long>(ref.base.height), static_cast<unsigned long>(scaled.width),
		        static_cast<unsigned long>(scaled.height), s.view == nil ? " (no view: left out)" : "");
	}
	if (s.view == nil) {
		return false;
	}
	s.input_ref.texture     = s.view;
	s.input_ref.resource_id = s.view.gpuResourceID._impl;
	s.input_ref.base        = scaled;
	s.input_ref.null        = false;
	s.input_ref.target      = false; // the scaler's own fences order it
	s.input_ref.stable      = false;
	s.input_slot            = slot;
	s.hook_hash             = hash;
	return true;
}

// NPS5_PSM_METALFX_4K: the draw that brings the title's picture to the screen gets it at the screen's size.
static void FullDraw(const IR::CompiledShaderInfo& pixel, const IR::ResourceSnapshot& resources, const PassInfo& pass) {
	auto& s = *g_state;
	if (pass.color_mask == 0 || (pass.color_mask & (pass.color_mask - 1)) != 0) {
		return;
	}
	const auto& target = pass.color[static_cast<size_t>(__builtin_ctz(pass.color_mask))].surface;
	if (!s.full.Larger(target.width, target.height)) {
		return;
	}
	TextureRef   refs[16] {};
	PictureImage images[16] {};
	const auto   count = FlatImages(pixel, resources, refs);
	for (size_t i = 0; i < count; i++) {
		if (id<MTLTexture> t = refs[i].base; t != nil) {
			images[i] = {static_cast<uint32_t>(t.width), static_cast<uint32_t>(t.height), ClassOf(t) == ImageClass::HdrColor};
		}
	}
	const int pick = s.full.Pick({images, count}, target.width, target.height);
	if (pick < 0) {
		return;
	}
	s.full.Found(target.width, target.height);
	const auto&    ref    = refs[pick];
	id<MTLTexture> detail = s.detail, small = s.small;
	s.detail = s.small = nil;
	if (s.full_mode == FullMode::Temporal &&
	    (detail == nil || detail.width != target.width || detail.height != target.height)) {
		return; // (the next frame's is of this size)
	}
	id<MTLTexture> scaled = Scaler::Scratch(
	    ref.base.pixelFormat, target.width, target.height,
	    MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget, 6);
	if (scaled == nil) {
		return;
	}
	NoteSampled(ref.base);
	EndEncoders();
	bool ok = false;
	if (s.full_mode == FullMode::Temporal) {
		Scaler::DetailJob job;
		job.detail  = detail;
		job.small   = small;
		job.changed = ref.base;
		job.output  = scaled;
		ok          = Scaler::Detail(CommandBuffer(), job);
	} else {
		Scaler::SpatialJob job;
		job.color  = ref.base;
		job.output = scaled;
		job.in_w   = static_cast<uint32_t>(ref.base.width);
		job.in_h   = static_cast<uint32_t>(ref.base.height);
		ok         = Scaler::Spatial(CommandBuffer(), job);
	}
	if (ok && HookImage(s, pixel.shader_hash, static_cast<uint32_t>(pick), ref, scaled)) {
		s.full_draws++;
	}
}

static void InputDraw(const IR::CompiledShaderInfo& pixel, const IR::ResourceSnapshot& resources,
                      const PassInfo& pass) {
	auto& s = *g_state;
	// One colour target, larger than one of the images.
	if (pass.color_mask == 0 || (pass.color_mask & (pass.color_mask - 1)) != 0) {
		s.input_skips++;
		return;
	}
	const auto&          target = pass.color[static_cast<size_t>(__builtin_ctz(pass.color_mask))].surface;
	MetalFx::ImageExtent extents[16] {};
	TextureRef           refs[16] {};
	const auto           count = FlatImages(pixel, resources, refs);
	for (size_t i = 0; i < count; i++) {
		if (id<MTLTexture> t = refs[i].base; t != nil) {
			extents[i] = {static_cast<uint32_t>(t.width), static_cast<uint32_t>(t.height), true};
		}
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
	if (!HookImage(s, pixel.shader_hash, static_cast<uint32_t>(pick), ref, scaled)) {
		return;
	}
	s.input_draws++;
	Report(s);
}

// The mode: KYTY_METALFX's, then the menu's. (The menu asks for it before the device is there, too.)
static std::atomic<MetalFx::Mode>& ModeNow() {
	static std::atomic<MetalFx::Mode> mode {MetalFx::ParseUpscaleMode(std::getenv("KYTY_METALFX"))};
	return mode;
}
static std::atomic<bool> g_mode_changed {false}, g_forget {false}; // what FrameEnd has to do

// Everything the words and this mode ask for; the recording thread, between two frames.
static void InitScaler() {
	const Scaler::Order order {.blit_begin    = Sync::OnBlitEncoderBegin,
	                           .blit_end      = Sync::OnBlitEncoderEnd,
	                           .compute_begin = Sync::OnComputeEncoderBegin,
	                           .compute_end   = Sync::OnComputeEncoderEnd,
	                           .render_begin  = Sync::OnRenderEncoderBegin,
	                           .render_end    = Sync::OnRenderEncoderEnd};
	Scaler::Init(Device(), order);
}

id<MTLTexture> ForPresent(id<MTLTexture> picture, uint32_t w, uint32_t h) {
	static const auto mode = PresentScale::Parse(std::getenv("NPS5_PSM_PRESENT_MFX"));
	if (picture == nil || !PresentScale::Wanted(mode, static_cast<uint32_t>(picture.width), static_cast<uint32_t>(picture.height), w, h)) {
		return picture;
	}
	static bool ready = false;
	if (!ready) {
		InitScaler();
		ready = true;
	}
	if (!Scaler::SupportsSpatial()) {
		return picture;
	}
	// slot 3: the present's own (slot 2 is KYTY_METALFX_PASS input's)
	id<MTLTexture> scaled = Scaler::Scratch(picture.pixelFormat, w, h,
	                                        MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget, 3);
	if (scaled == nil) {
		return picture;
	}
	Scaler::SpatialJob job;
	job.color  = picture;
	job.output = scaled;
	job.in_w   = static_cast<uint32_t>(picture.width);
	job.in_h   = static_cast<uint32_t>(picture.height);
	if (!Scaler::Spatial(CommandBuffer(), job)) {
		return picture;
	}
	static uint64_t last = 0;
	const uint64_t  key  = static_cast<uint64_t>(picture.width) << 48u | static_cast<uint64_t>(picture.height) << 32u |
	                     static_cast<uint64_t>(w) << 16u | h;
	if (key != last) {
		last = key;
		PSM_LOG("metalfx: present spatial %lux%lu -> %ux%u", static_cast<unsigned long>(picture.width),
		        static_cast<unsigned long>(picture.height), w, h);
	}
	return scaled;
}

static void Start(MetalFx::Mode mode) {
	const auto get      = [](const char* name) { return std::getenv(name); };
	auto       settings = ParseUeSettings(get);
	settings.mode       = mode;
	uint64_t   hash     = 0;
	int        index    = -1;
	const bool pass     = settings.mode != MetalFx::Mode::Off && ParseInputPass(std::getenv("KYTY_METALFX_PASS"), hash, index);
	const auto sharp  = Sharpen::ParseConfig(std::getenv("KYTY_SHARPEN"));
	// A title's own upscale pass, unless another one is named.
	const bool titles = !pass && !settings.log && (settings.mode != MetalFx::Mode::Off || sharp.on);
	if (g_state == nullptr) {
		if (!settings.log && !pass && !titles) {
			return;
		}
		InitScaler();
		g_state          = new State(settings);
		g_state->sharpen = sharp.on ? sharp.strength : 0.0f;
		if (settings.log) {
			Compute::SetDispatchHook(OnDispatch);
		}
	}
	auto& s     = *g_state;
	s.adapter.SetMode(mode);
	s.history.Reset();
	s.input_ref = {};
	s.pending   = false;
	s.titles    = titles;
	s.detail = s.small = nil;
	s.full         = {};
	s.full_refused = false;
	s.full_mode    = FullMode::Off;
	s.scene        = {};
	s.jitter       = titles && mode == MetalFx::Mode::Temporal && EnvBool("NPS5_PSM_METALFX_JITTER", false);
	if (s.jitter) {
		PSM_LOG("metalfx: the scene is drawn a part of a pixel aside");
	}
	if (const char* word = std::getenv("NPS5_PSM_METALFX_4K"); titles && word != nullptr) {
		s.full_mode = std::strcmp(word, "1") == 0 && mode == MetalFx::Mode::Temporal ? FullMode::Temporal
		              : std::strcmp(word, "2") == 0 && mode != MetalFx::Mode::Off     ? FullMode::Spatial
		                                                                              : FullMode::Off;
	}
	if (s.full_mode != FullMode::Off) {
		SetImageHook(OnImage);
		PSM_LOG("metalfx: to the screen's size: %s", s.full_mode == FullMode::Temporal ? "temporal, at once" : "spatial, behind the title's effects");
	}
	if (titles) {
		s.title = ParseTitlePass(std::getenv("KYTY_METALFX_PASS"));
	}
	s.input = pass && Scaler::SupportsSpatial();
	if (s.input) {
		s.input_hash  = hash;
		s.input_index = index;
		SetImageHook(OnImage);
	}
	g_draws = s.titles || s.input;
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

void Init() {
	if (g_state == nullptr) {
		g_mode_changed.store(false);
		Start(ModeNow().load());
	}
}

void FrameEnd() {
	if (g_mode_changed.load(std::memory_order_relaxed) && g_mode_changed.exchange(false)) {
		Start(ModeNow().load());
	}
	if (g_forget.load(std::memory_order_relaxed) && g_forget.exchange(false) && g_state != nullptr) {
		g_state->history.Reset();
	}
}

bool SceneMove(uint32_t w, uint32_t h, float (&move)[2]) noexcept {
	return g_state != nullptr && g_state->jitter && g_state->scene.Of(w, h, move);
}

uint64_t CountFull() noexcept {
	return g_state != nullptr ? g_state->full_draws : 0u;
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

// The menu's calls (host_gpu/renderer/metalfx.h); any thread.
namespace Libs::Graphics::MetalFx {

Mode GetUpscaleMode() {
	return Psm::Upscale::ModeNow().load();
}
void SetUpscaleMode(Mode mode) {
	if (Psm::Upscale::ModeNow().exchange(mode) != mode) {
		Psm::Upscale::g_mode_changed.store(true);
	}
}
void ResetHistory() {
	Psm::Upscale::g_forget.store(true);
}
bool FrameGenEnabled() {
	return false;
}
void SetFrameGenEnabled(bool enabled) {
	if (enabled) {
		PSM_LOG("metalfx: frame generation is not in this renderer");
	}
}

} // namespace Libs::Graphics::MetalFx
