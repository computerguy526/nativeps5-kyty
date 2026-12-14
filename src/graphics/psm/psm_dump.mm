// psm (diagnosis): pictures of every render pass of chosen frames (psm_dump.h).

#include "graphics/psm/psm_dump.h"
#include "graphics/psm/psm_capture.h"

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_dump_times.h"
#include "graphics/psm/psm_sync.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#import <QuartzCore/QuartzCore.h>

namespace Libs::Graphics::Psm {

namespace {

constexpr uint32_t W = 480, H = 270;

std::set<uint64_t> List(const char* name) {
	std::set<uint64_t> list;
	const char*        p = std::getenv(name);
	while (p != nullptr && *p != 0) {
		char*      end = nullptr;
		const auto n   = std::strtoull(p, &end, 10);
		if (end == p) break;
		list.insert(n);
		p = *end == ',' ? end + 1 : end;
	}
	return list;
}

const std::set<uint64_t>& Frames() {
	static const auto frames = List("NPS5_PSM_DUMP_PASSES");
	return frames;
}

NSString* const g_source =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     // Nearest texel of each output pixel; raw values (the CPU maps them to a picture).
     "struct Out { device float4* p; };\n"
     "kernel void dump_f(texture2d<float> t [[texture(0)]], device float4* d [[buffer(0)]],\n"
     "                   uint2 i [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) {\n"
     "  uint2 s = uint2(t.get_width(), t.get_height());\n"
     "  d[i.y * n.x + i.x] = t.read(min(i * s / n, s - 1)); }\n"
     "kernel void dump_u(texture2d<uint> t [[texture(0)]], device float4* d [[buffer(0)]],\n"
     "                   uint2 i [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) {\n"
     "  uint2 s = uint2(t.get_width(), t.get_height());\n"
     "  d[i.y * n.x + i.x] = as_type<float4>(t.read(min(i * s / n, s - 1))); }\n"
     "kernel void dump_f3(texture3d<float> t [[texture(0)]], device float4* d [[buffer(0)]], constant uint& z [[buffer(1)]],\n"
     "                   uint2 i [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) {\n"
     "  uint2 s = uint2(t.get_width(), t.get_height());\n"
     "  d[i.y * n.x + i.x] = t.read(uint3(min(i * s / n, s - 1), z)); }\n"
     "kernel void dump_u3(texture3d<uint> t [[texture(0)]], device float4* d [[buffer(0)]], constant uint& z [[buffer(1)]],\n"
     "                   uint2 i [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) {\n"
     "  uint2 s = uint2(t.get_width(), t.get_height());\n"
     "  d[i.y * n.x + i.x] = as_type<float4>(t.read(uint3(min(i * s / n, s - 1), z))); }\n"
     // Compressed formats: sampled, nearest.
     "kernel void dump_s(texture2d<float> t [[texture(0)]], device float4* d [[buffer(0)]],\n"
     "                   uint2 i [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) {\n"
     "  constexpr sampler s(filter::nearest, address::clamp_to_edge);\n"
     "  d[i.y * n.x + i.x] = t.sample(s, (float2(i) + 0.5f) / float2(n)); }\n"
     // NPS5_PSM_DUMP_COUNT: every texel of a level: NaN, infinite, |v| >= 65000 (fp16's end), the largest |v| (as bits).
     "static void count4(float4 v, device atomic_uint* c) {\n"
     "  for (int k = 0; k < 4; k++) {\n"
     "    const uint b = as_type<uint>(v[k]);\n"
     "    if ((b & 0x7f800000u) == 0x7f800000u) { atomic_fetch_add_explicit(c + ((b & 0x7fffffu) != 0u ? 0 : 1), 1u, memory_order_relaxed); continue; }\n"
     "    const uint a = b & 0x7fffffffu;\n"
     "    if (as_type<float>(a) >= 65000.0f) atomic_fetch_add_explicit(c + 2, 1u, memory_order_relaxed);\n"
     "    atomic_fetch_max_explicit(c + 3, a, memory_order_relaxed); } }\n"
     "kernel void count_f(texture2d<float> t [[texture(0)]], device atomic_uint* c [[buffer(0)]], uint2 i [[thread_position_in_grid]]) {\n"
     "  if (i.x < t.get_width() && i.y < t.get_height()) count4(t.read(i), c); }\n"
     "kernel void count_z(depth2d<float> t [[texture(0)]], device atomic_uint* c [[buffer(0)]], uint2 i [[thread_position_in_grid]]) {\n"
     "  if (i.x < t.get_width() && i.y < t.get_height()) count4(float4(t.read(i), 0.0f, 0.0f, 0.0f), c); }\n"
     "kernel void dump_z(depth2d<float> t [[texture(0)]], device float4* d [[buffer(0)]],\n"
     "                   uint2 i [[thread_position_in_grid]], uint2 n [[threads_per_grid]]) {\n"
     "  uint2 s = uint2(t.get_width(), t.get_height());\n"
     "  d[i.y * n.x + i.x] = float4(t.read(min(i * s / n, s - 1))); }\n";

bool IsUint(MTLPixelFormat f) {
	switch (f) {
		case MTLPixelFormatR8Uint:
		case MTLPixelFormatRG8Uint:
		case MTLPixelFormatRGBA8Uint:
		case MTLPixelFormatR16Uint:
		case MTLPixelFormatRG16Uint:
		case MTLPixelFormatRGBA16Uint:
		case MTLPixelFormatR32Uint:
		case MTLPixelFormatRG32Uint:
		case MTLPixelFormatRGBA32Uint:
		case MTLPixelFormatRGB10A2Uint: return true;
		default: return false;
	}
}

struct Attachment {
	id<MTLTexture> texture = nil;
	uint32_t       level = 0, slice = 0;
	MTLLoadAction  load  = MTLLoadActionDontCare;
	MTLStoreAction store = MTLStoreActionDontCare;
	char           name[4] {};
};

struct Pass {
	bool                    active = false;
	uint64_t                present = 0;
	uint32_t                index   = 0;
	std::vector<Attachment> attachments;
};
Pass     g_pass;
uint64_t g_last_present = UINT64_MAX;
uint32_t g_index        = 0;
int64_t  g_images       = 0; // of this frame

void WriteBmp(const std::string& path, const std::vector<float>& values, bool depth, float lo,
              float hi) {
	std::vector<uint8_t> pixels(size_t {W} * H * 3);
	const auto           byte = [](float v) {
        return static_cast<uint8_t>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f);
	};
	for (size_t i = 0; i < size_t {W} * H; i++) {
		const float* v = &values[i * 4];
		float        rgb[3];
		if (depth) {
			const float g = hi > lo ? (v[0] - lo) / (hi - lo) : 0.0f;
			rgb[0] = rgb[1] = rgb[2] = std::sqrt(std::max(g, 0.0f));
		} else {
			// A range above 1 (HDR, uint) is scaled down by a Reinhard curve.
			for (int c = 0; c < 3; c++) {
				const float x = std::max(v[c], 0.0f);
				rgb[c]        = hi > 1.5f ? x / (1.0f + x) : x;
			}
		}
		pixels[i * 3 + 0] = byte(rgb[2]);
		pixels[i * 3 + 1] = byte(rgb[1]);
		pixels[i * 3 + 2] = byte(rgb[0]);
	}
	static_assert(W % 4 == 0); // rows without padding
	uint8_t        header[54] {'B', 'M'};
	const uint32_t size = 54 + W * H * 3, offset = 54, dib = 40, planes = 1u | (24u << 16u);
	const int32_t  width = W, height = -static_cast<int32_t>(H);
	std::memcpy(header + 2, &size, 4);
	std::memcpy(header + 10, &offset, 4);
	std::memcpy(header + 14, &dib, 4);
	std::memcpy(header + 18, &width, 4);
	std::memcpy(header + 22, &height, 4);
	std::memcpy(header + 26, &planes, 4);
	if (FILE* f = std::fopen(path.c_str(), "wb"); f != nullptr) {
		std::fwrite(header, 1, sizeof(header), f);
		std::fwrite(pixels.data(), 1, pixels.size(), f);
		std::fclose(f);
	}
}

} // namespace

id<MTLTexture> DumpView(id<MTLTexture> texture, uint32_t level, uint32_t slice) {
	if ((texture.usage & MTLTextureUsageShaderRead) == 0 || level >= texture.mipmapLevelCount) {
		return nil;
	}
	MTLTextureType type   = MTLTextureType2D;
	NSUInteger     slices = texture.arrayLength;
	switch (texture.textureType) {
		case MTLTextureType2D:
		case MTLTextureType2DArray: break;
		case MTLTextureTypeCube:
		case MTLTextureTypeCubeArray: slices *= 6; break;
		case MTLTextureType3D: // (a view of one is one too: `slice` is for the kernel)
			type   = MTLTextureType3D;
			slices = std::max<NSUInteger>(texture.depth >> level, 1);
			break;
		default: return nil;
	}
	if (slice >= slices) {
		return nil;
	}
	return [texture newTextureViewWithPixelFormat:texture.pixelFormat
	                                  textureType:type
	                                       levels:NSMakeRange(level, 1)
	                                       slices:NSMakeRange(type == MTLTextureType3D ? 0 : slice, 1)];
}

namespace {

// A picture of one level and slice, encoded at the command buffer's end (no encoder is open).
DumpCount g_last_count;

uint64_t g_armed = UINT64_MAX; // DumpArmFrame: the presents so far when it was asked for

bool Armed() {
	return g_armed != UINT64_MAX && GetCounters().presents.load(std::memory_order_relaxed) == g_armed;
}

bool CountMode() {
	return EnvBool("NPS5_PSM_DUMP_COUNT", false); // (read each time: a dumped frame only)
}

// NPS5_PSM_DUMP_COUNT=1: a "count" line instead of a picture: every texel of the level, all of its size.
void Count(id<MTLCommandBuffer> cb, id<MTLTexture> texture, uint32_t level, uint32_t slice, const char* name) {
	const auto     format = texture.pixelFormat;
	const bool     depth  = format == MTLPixelFormatDepth32Float || format == MTLPixelFormatDepth16Unorm ||
	                   format == MTLPixelFormatDepth32Float_Stencil8;
	id<MTLTexture> view   = DumpView(texture, level, slice);
	if (view == nil || IsUint(format) || view.textureType == MTLTextureType3D ||
	    (format >= MTLPixelFormatBC1_RGBA && format <= MTLPixelFormatASTC_12x12_HDR)) {
		return;
	}
	const char* function = depth ? "count_z" : "count_f";
	auto        pipeline = Compute::BuiltinPipeline(function, g_source, @(function));
	if (pipeline == nil) {
		return;
	}
	id<MTLBuffer> counts = [Device() newBufferWithLength:16 options:MTLResourceStorageModeShared];
	std::memset(counts.contents, 0, 16);
	id<MTLComputeCommandEncoder> encoder = [cb computeCommandEncoder];
	Sync::OnComputeEncoderBegin(encoder);
	[encoder setComputePipelineState:pipeline];
	[encoder setTexture:view atIndex:0];
	[encoder setBuffer:counts offset:0 atIndex:0];
	[encoder dispatchThreads:MTLSizeMake(view.width, view.height, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
	Sync::OnComputeEncoderEnd(encoder);
	[encoder endEncoding];
	const std::string line  = name;
	const auto        w     = view.width, h = view.height;
	[cb addCompletedHandler:^(id<MTLCommandBuffer>) {
		const auto* c   = static_cast<const uint32_t*>(counts.contents);
		float       big = 0.0f;
		std::memcpy(&big, &c[3], 4);
		g_last_count = {c[0], c[1], c[2], big};
		PSM_LOG("count %s: fmt %lu %lux%lu nan %u inf %u huge %u max %g", line.c_str(), static_cast<unsigned long>(format),
		        static_cast<unsigned long>(w), static_cast<unsigned long>(h), c[0], c[1], c[2], static_cast<double>(big));
	}];
}

void Picture(id<MTLCommandBuffer> cb, id<MTLTexture> texture, uint32_t level, uint32_t slice, const char* name) {
	if (CountMode()) {
		Count(cb, texture, level, slice, name);
		return;
	}
	if (Armed()) {
		Count(cb, texture, level, slice, name);
	}
	const auto format      = texture.pixelFormat;
	const bool depth       = format == MTLPixelFormatDepth32Float || format == MTLPixelFormatDepth16Unorm ||
	                   format == MTLPixelFormatDepth32Float_Stencil8;
	const bool uint_format = IsUint(format);
	// Multisampled, 1D and buffer textures: no picture.
	id<MTLTexture> view = DumpView(texture, level, slice);
	if (view == nil) {
		return;
	}
	const bool  volume   = view.textureType == MTLTextureType3D;
	const bool  packed   = format >= MTLPixelFormatBC1_RGBA && format <= MTLPixelFormatASTC_12x12_HDR; // compressed blocks
	const char* function = depth         ? "dump_z"
	                       : uint_format ? (volume ? "dump_u3" : "dump_u")
	                       : packed      ? (volume ? "" : "dump_s")
	                                     : (volume ? "dump_f3" : "dump_f");
	if (*function == 0) {
		return;
	}
	auto        pipeline = Compute::BuiltinPipeline(function, g_source, @(function));
	if (pipeline == nil) {
		return;
	}
	id<MTLBuffer> out = [Device() newBufferWithLength:W * H * 16 options:MTLResourceStorageModeShared];
	id<MTLComputeCommandEncoder> encoder = [cb computeCommandEncoder];
	Sync::OnComputeEncoderBegin(encoder);
	[encoder setComputePipelineState:pipeline];
	[encoder setTexture:view atIndex:0];
	[encoder setBuffer:out offset:0 atIndex:0];
	[encoder setBytes:&slice length:sizeof(slice) atIndex:1];
	[encoder dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
	Sync::OnComputeEncoderEnd(encoder);
	[encoder endEncoding];
	const char*       dir  = std::getenv("KYTY_DUMP_DIR");
	const std::string path = std::string(dir != nullptr ? dir : ".") + name;
	const bool        raw  = format == MTLPixelFormatRG32Uint;
	const bool        one  = format == MTLPixelFormatDepth32Float || format == MTLPixelFormatR32Float;
	[cb addCompletedHandler:^(id<MTLCommandBuffer>) {
		std::vector<float> values(size_t {W} * H * 4);
		if (uint_format) {
			const auto* words = static_cast<const uint32_t*>(out.contents);
			std::copy_n(words, values.size(), values.begin());
			if (raw) {
				std::vector<uint32_t> pairs(size_t {W} * H * 2);
				for (size_t i = 0; i < size_t {W} * H; i++) {
					pairs[i * 2 + 0] = words[i * 4 + 0];
					pairs[i * 2 + 1] = words[i * 4 + 1];
				}
				if (FILE* f = std::fopen((path + ".u32").c_str(), "wb"); f != nullptr) {
					std::fwrite(pairs.data(), 4, pairs.size(), f);
					std::fclose(f);
				}
			}
		} else {
			std::memcpy(values.data(), out.contents, values.size() * sizeof(float));
			if (one) {
				std::vector<float> first(size_t {W} * H);
				for (size_t i = 0; i < first.size(); i++) first[i] = values[i * 4];
				if (FILE* f = std::fopen((path + ".f32").c_str(), "wb"); f != nullptr) {
					std::fwrite(first.data(), 4, first.size(), f);
					std::fclose(f);
				}
			}
		}
		float  lo = 1e30f, hi = -1e30f;
		double sum = 0;
		for (size_t i = 0; i < values.size(); i++) {
			if (i % 4 == 3) continue; // alpha
			const float v = values[i];
			if (!(v == v)) continue;
			lo = std::min(lo, v);
			hi = std::max(hi, v);
			sum += v;
		}
		PSM_LOG("dumped %s: min %g max %g mean %g", path.c_str(), lo, hi,
		        sum / (static_cast<double>(W) * H * 3));
		WriteBmp(path + ".bmp", values, depth, lo, hi);
	}];
}

bool ImageBudget() {
	static const int64_t most = EnvInt("NPS5_PSM_DUMP_IMAGES", 0);
	return g_images < most;
}

} // namespace

bool DumpArmed() {
	return Armed();
}

void DumpReadImage(id<MTLTexture> view, uint64_t kernel, uint32_t slot) {
	static std::unordered_map<const void*, uint64_t> seen; // texture -> armed present + 1
	if (!Armed() || view == nil || view.sampleCount > 1) return;
	const void* key = (__bridge const void*)(view.parentTexture != nil ? view.parentTexture : view);
	if (seen.size() > 4096) seen.clear();
	if (auto& at = seen[key]; at == g_armed + 1) {
		return;
	} else {
		at = g_armed + 1;
	}
	EndEncoders();
	const auto levels = static_cast<uint32_t>(view.mipmapLevelCount);
	for (const uint32_t level: {0u, levels / 2u, levels - 1u}) {
		if (level != 0 && (level == levels / 2u ? levels < 3 : levels < 2)) continue;
		if (DumpView(view, level, 0) == nil) continue;
		char name[80];
		std::snprintf(name, sizeof(name), "/p%llu_r_%016llx_i%u_m%u", static_cast<unsigned long long>(g_armed),
		              static_cast<unsigned long long>(kernel), slot, level);
		PSM_LOG("dumpread %s: fmt %lu %lux%lu levels %u tex %p", name, static_cast<unsigned long>(view.pixelFormat),
		        static_cast<unsigned long>(view.width), static_cast<unsigned long>(view.height), levels, key);
		Picture(CommandBuffer(), view, level, 0, name);
	}
}

void DumpArmFrame() {
	g_armed  = GetCounters().presents.load(std::memory_order_relaxed);
	g_images = 0;
}

bool DumpBusy() {
	if (g_armed != UINT64_MAX) [[unlikely]] {
		if (Armed()) return true;
		g_armed = UINT64_MAX;
	}
	static const auto frames = List("NPS5_PSM_DUMP_BUSY"), at = List("NPS5_PSM_DUMP_FRAME");
	static const bool timed = std::getenv("NPS5_PSM_DUMP_FRAME_S") != nullptr;
	if (!at.empty() || timed) {
		static DumpTimes times = [] {
			DumpTimes list;
			list.Init(std::getenv("NPS5_PSM_DUMP_FRAME_S"), static_cast<int>(std::clamp<int64_t>(EnvInt("NPS5_PSM_DUMP_FRAME_BURST", 2), 1, 64)), 1);
			return list;
		}();
		static uint64_t last = UINT64_MAX;
		static bool     now  = false;
		if (const auto present = GetCounters().presents.load(std::memory_order_relaxed); present != last) {
			last = present;
			now  = at.contains(present) || (timed && times.Due(present, CACurrentMediaTime()));
			if (now) {
				PSM_LOG("dump: the frame after present %llu", static_cast<unsigned long long>(present));
				g_images = 0;
			}
		}
		if (now) {
			return true;
		}
	}
	if (frames.empty()) {
		return false;
	}
	static const bool always = frames.contains(0);
	if (always) {
		return true;
	}
	static uint64_t last = 0, passes = 0, busy = 0;
	static bool     active = false;
	const auto&     counters = GetCounters();
	if (const auto present = counters.presents.load(std::memory_order_relaxed); present != last) {
		const auto now = counters.render_passes.load(std::memory_order_relaxed);
		active         = now - passes >= 30 && frames.contains(++busy);
		if (active) {
			PSM_LOG("dump: busy frame %llu is present %llu", static_cast<unsigned long long>(busy),
			        static_cast<unsigned long long>(present));
		}
		g_images = 0;
		last     = present;
		passes   = now;
	}
	return active;
}

void DumpDrawImage(id<MTLTexture> texture) {
	if (!g_pass.active || texture == nil || (texture.width < 400 && !CountMode() && !Armed()) || !ImageBudget()) {
		return;
	}
	for (const auto& at: g_pass.attachments) {
		if (at.texture == texture) return;
	}
	g_images++;
	Attachment at {texture, 0, 0};
	std::snprintf(at.name, sizeof(at.name), "s%u", static_cast<unsigned>(g_pass.attachments.size() % 100u));
	g_pass.attachments.push_back(at);
}

void DumpKernelImage(id<MTLTexture> texture, uint64_t kernel) {
	if (texture == nil || (texture.width < 400 && !CountMode() && !Armed()) || !ImageBudget() || DumpView(texture, 0, 0) == nil) {
		return;
	}
	g_images++;
	EndEncoders();
	const auto present = GetCounters().presents.load(std::memory_order_relaxed);
	char       name[64];
	std::snprintf(name, sizeof(name), "/p%llu_k%03lld_%016llx", static_cast<unsigned long long>(present),
	              static_cast<long long>(g_images), static_cast<unsigned long long>(kernel));
	PSM_LOG("dumpkernel %s: fmt %lu %lux%lu tex %p", name, static_cast<unsigned long>(texture.pixelFormat),
	        static_cast<unsigned long>(texture.width), static_cast<unsigned long>(texture.height),
	        (__bridge void*)texture);
	Picture(CommandBuffer(), texture, 0, 0, name);
}

namespace {
std::vector<std::pair<id<MTLTexture>, std::string>> g_texture_queue;
} // namespace

void QueueTextureDump(id<MTLTexture> texture, const char* name) {
	static const int64_t most = EnvInt("NPS5_PSM_DUMP_TEXTURES", 0);
	if (texture == nil || static_cast<int64_t>(g_texture_queue.size()) >= most) {
		return;
	}
	for (const auto& [t, n]: g_texture_queue) {
		if (t == texture) {
			return;
		}
	}
	g_texture_queue.emplace_back(texture, name);
}

void DumpTextureQueue() {
	static int64_t frames = 0;
	if (g_texture_queue.empty()) {
		return;
	}
	if (frames++ == 0) { // the first dumped frame's textures only
		for (const auto& [t, n]: g_texture_queue) {
			PSM_LOG("dumptexture %s: %lux%lu pf %lu levels %lu", n.c_str(), static_cast<unsigned long>(t.width),
			        static_cast<unsigned long>(t.height), static_cast<unsigned long>(t.pixelFormat),
			        static_cast<unsigned long>(t.mipmapLevelCount));
			DumpTexture(t, n.c_str());
		}
	}
	g_texture_queue.clear();
}

DumpCount LastDumpCount() {
	return g_last_count;
}

void DumpTexture(id<MTLTexture> texture, const char* name) {
	if (texture == nil || DumpView(texture, 0, 0) == nil) {
		return;
	}
	EndEncoders();
	Picture(CommandBuffer(), texture, 0, 0, (std::string("/") + name).c_str());
}

void DumpPassBegin(MTLRenderPassDescriptor* descriptor) {
	g_pass.active      = false;
	const bool busy    = DumpBusy();
	const auto present = GetCounters().presents.load(std::memory_order_relaxed);
	static const bool no_pictures = EnvBool("NPS5_PSM_DUMP_NO_PASSES", false); // the lines (and textures) only
	if ((!busy && !Frames().contains(present)) || no_pictures) {
		return;
	}
	if (present != g_last_present) {
		g_last_present = present;
		g_index        = 0;
	}
	g_pass         = {};
	g_pass.active  = true;
	g_pass.present = present;
	g_pass.index   = g_index++;
	for (uint32_t i = 0; i < 8; i++) {
		MTLRenderPassColorAttachmentDescriptor* a = descriptor.colorAttachments[i];
		if (a.texture != nil) {
			const auto slice = a.texture.textureType == MTLTextureType3D ? a.depthPlane : a.slice;
			Attachment at {a.texture, static_cast<uint32_t>(a.level), static_cast<uint32_t>(slice),
			               a.loadAction, a.storeAction};
			std::snprintf(at.name, sizeof(at.name), "c%u", i);
			g_pass.attachments.push_back(at);
		}
	}
	if (descriptor.depthAttachment.texture != nil) {
		MTLRenderPassDepthAttachmentDescriptor* a = descriptor.depthAttachment;
		g_pass.attachments.push_back({a.texture, static_cast<uint32_t>(a.level),
		                              static_cast<uint32_t>(a.slice), a.loadAction, a.storeAction,
		                              "z"});
	}
}

void DumpPassEnd(id<MTLCommandBuffer> cb) {
	if (!g_pass.active) {
		return;
	}
	g_pass.active = false;
	@autoreleasepool {
		for (const auto& at: g_pass.attachments) {
			PSM_LOG("dumppass %llu/%u %s: fmt %lu %lux%lu samples %lu level %u slice %u load %lu store %lu "
			        "tex %p usage %lx",
			        static_cast<unsigned long long>(g_pass.present), g_pass.index, at.name,
			        static_cast<unsigned long>(at.texture.pixelFormat),
			        static_cast<unsigned long>(at.texture.width),
			        static_cast<unsigned long>(at.texture.height),
			        static_cast<unsigned long>(at.texture.sampleCount), at.level, at.slice,
			        static_cast<unsigned long>(at.load), static_cast<unsigned long>(at.store),
			        (__bridge void*)at.texture, static_cast<unsigned long>(at.texture.usage));
			// NPS5_PSM_DUMP_GAP=<n>: a texture again only n passes after its last picture, or when it is cleared.
			static const int64_t gap = EnvInt("NPS5_PSM_DUMP_GAP", 0);
			static std::unordered_map<const void*, uint64_t> last; // texture -> frame << 32 | pass
			if (gap > 0) {
				const uint64_t now  = (uint64_t {g_pass.present} << 32u) | g_pass.index;
				auto&          seen = last[(__bridge const void*)at.texture];
				if (seen != 0 && (seen >> 32u) == g_pass.present && now - seen < static_cast<uint64_t>(gap) &&
				    at.load != MTLLoadActionClear) {
					continue;
				}
				seen = now;
			}
			if (at.texture.sampleCount > 1 || ((at.texture.width < 200 || at.texture.height < 100) && !CountMode() && !Armed())) {
				continue;
			}
			char name[64];
			std::snprintf(name, sizeof(name), "/p%llu_%02u_%s", static_cast<unsigned long long>(g_pass.present),
			              g_pass.index, at.name);
			Picture(cb, at.texture, at.level, at.slice, name);
		}
	}
	g_pass.attachments.clear();
}

} // namespace Libs::Graphics::Psm
