// psm (diagnosis): pictures of every render pass of chosen frames (psm_dump.h).

#include "graphics/psm/psm_dump.h"

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_sync.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace Libs::Graphics::Psm {

namespace {

constexpr uint32_t W = 640, H = 360;

const std::set<uint64_t>& Frames() {
	static const std::set<uint64_t> frames = [] {
		std::set<uint64_t> list;
		const char*        p = std::getenv("NPS5_PSM_DUMP_PASSES");
		while (p != nullptr && *p != 0) {
			char* end = nullptr;
			const auto n = std::strtoull(p, &end, 10);
			if (end == p) break;
			list.insert(n);
			p = *end == ',' ? end + 1 : end;
		}
		return list;
	}();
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
     "  d[i.y * n.x + i.x] = float4(t.read(min(i * s / n, s - 1))); }\n"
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

void WriteBmp(const std::string& path, const std::vector<float>& values, bool depth, float lo,
              float hi) {
	std::vector<uint8_t> pixels(size_t {W} * H * 4);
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
		pixels[i * 4 + 0] = byte(rgb[2]);
		pixels[i * 4 + 1] = byte(rgb[1]);
		pixels[i * 4 + 2] = byte(rgb[0]);
		pixels[i * 4 + 3] = 255;
	}
	uint8_t        header[54] {'B', 'M'};
	const uint32_t size = 54 + W * H * 4, offset = 54, dib = 40, planes = 1u | (32u << 16u);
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

void DumpPassBegin(MTLRenderPassDescriptor* descriptor) {
	g_pass.active = false;
	if (Frames().empty()) {
		return;
	}
	const auto present = GetCounters().presents.load(std::memory_order_relaxed);
	if (!Frames().contains(present)) {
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
			Attachment at {a.texture, static_cast<uint32_t>(a.level), static_cast<uint32_t>(a.slice),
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
			const bool depth = at.name[0] == 'z';
			const bool uint_format = IsUint(at.texture.pixelFormat);
			PSM_LOG("dumppass %llu/%u %s: fmt %lu %lux%lu samples %lu level %u slice %u load %lu store %lu "
			        "tex %p usage %lx",
			        static_cast<unsigned long long>(g_pass.present), g_pass.index, at.name,
			        static_cast<unsigned long>(at.texture.pixelFormat),
			        static_cast<unsigned long>(at.texture.width),
			        static_cast<unsigned long>(at.texture.height),
			        static_cast<unsigned long>(at.texture.sampleCount), at.level, at.slice,
			        static_cast<unsigned long>(at.load), static_cast<unsigned long>(at.store),
			        (__bridge void*)at.texture, static_cast<unsigned long>(at.texture.usage));
			if (at.texture.sampleCount > 1 || (at.texture.usage & MTLTextureUsageShaderRead) == 0) {
				continue;
			}
			id<MTLTexture> view =
			    [at.texture newTextureViewWithPixelFormat:at.texture.pixelFormat
			                                  textureType:MTLTextureType2D
			                                       levels:NSMakeRange(at.level, 1)
			                                       slices:NSMakeRange(at.slice, 1)];
			const char* function = depth ? "dump_z" : uint_format ? "dump_u" : "dump_f";
			auto pipeline = Compute::BuiltinPipeline(function, g_source, @(function));
			if (view == nil || pipeline == nil) {
				continue;
			}
			id<MTLBuffer> out = [Device() newBufferWithLength:W * H * 16
			                                          options:MTLResourceStorageModeShared];
			id<MTLComputeCommandEncoder> encoder = [cb computeCommandEncoder];
			Sync::OnComputeEncoderBegin(encoder);
			[encoder setComputePipelineState:pipeline];
			[encoder setTexture:view atIndex:0];
			[encoder setBuffer:out offset:0 atIndex:0];
			[encoder dispatchThreads:MTLSizeMake(W, H, 1)
			    threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
			Sync::OnComputeEncoderEnd(encoder);
			[encoder endEncoding];
			const char*       dir = std::getenv("KYTY_DUMP_DIR");
			char              name[64];
			std::snprintf(name, sizeof(name), "/p%llu_%02u_%s.bmp",
			              static_cast<unsigned long long>(g_pass.present), g_pass.index, at.name);
			const std::string path = std::string(dir != nullptr ? dir : ".") + name;
			[cb addCompletedHandler:^(id<MTLCommandBuffer>) {
				std::vector<float> values(size_t {W} * H * 4);
				std::memcpy(values.data(), out.contents, values.size() * sizeof(float));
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
				WriteBmp(path, values, depth, lo, hi);
			}];
		}
	}
	g_pass.attachments.clear();
}

// --- GPU time by pass ---------------------------------------------------------------------------

namespace {

constexpr uint32_t ProfSamples = 1024;

struct ProfEntry {
	bool     render = false;
	uint32_t first  = 0; // sample index: render 4 (vertex begin/end, fragment begin/end), compute 2
	char     text[120] {};
};

struct Prof {
	id<MTLCounterSampleBuffer> samples = nil;
	std::vector<ProfEntry>     entries;
	uint32_t                   used   = 0;
	bool                       failed = false, reported = false;
};
Prof g_prof;

int64_t ProfFrame() {
	static const int64_t frame = EnvInt("NPS5_PSM_GPUPROF", -1);
	return frame;
}

bool ProfReady() {
	if (g_prof.failed) {
		return false;
	}
	if (g_prof.samples != nil) {
		return true;
	}
	id<MTLDevice> device = Device();
	id<MTLCounterSet> timestamps = nil;
	for (id<MTLCounterSet> set in device.counterSets) {
		if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) {
			timestamps = set;
		}
	}
	if (timestamps == nil || ![device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
		PSM_LOG("gpuprof: no stage-boundary timestamps on this device");
		g_prof.failed = true;
		return false;
	}
	auto* d       = [MTLCounterSampleBufferDescriptor new];
	d.counterSet  = timestamps;
	d.sampleCount = ProfSamples;
	d.storageMode = MTLStorageModeShared;
	NSError* error = nil;
	g_prof.samples = [device newCounterSampleBufferWithDescriptor:d error:&error];
	if (g_prof.samples == nil) {
		PSM_LOG("gpuprof: %s", error.localizedDescription.UTF8String);
		g_prof.failed = true;
	}
	return g_prof.samples != nil;
}

// The frame is over: its buffers are waited for and the samples printed, longest first.
void ProfReport() {
	g_prof.reported = true;
	Sync::WaitIdle(Sync::WaitReason::Tick);
	NSData* data = [g_prof.samples resolveCounterRange:NSMakeRange(0, g_prof.used)];
	if (data == nil) {
		PSM_LOG("gpuprof: no data");
		return;
	}
	const auto* t     = static_cast<const MTLCounterResultTimestamp*>(data.bytes);
	const auto  count = data.length / sizeof(MTLCounterResultTimestamp);
	const auto  ms    = [&](uint32_t a, uint32_t b) {
        if (b >= count || t[a].timestamp == MTLCounterErrorValue ||
            t[b].timestamp == MTLCounterErrorValue || t[a].timestamp == 0 ||
            t[b].timestamp <= t[a].timestamp) {
            return 0.0;
        }
        return static_cast<double>(t[b].timestamp - t[a].timestamp) / 1e6; // Apple GPUs: nanoseconds
	};
	double                                      total_v = 0, total_f = 0, total_c = 0;
	std::vector<std::pair<double, std::string>> lines;
	for (const auto& e: g_prof.entries) {
		char text[220];
		if (e.render) {
			const double v = ms(e.first, e.first + 1), f = ms(e.first + 2, e.first + 3);
			total_v += v;
			total_f += f;
			std::snprintf(text, sizeof(text), "gpuprof pass  v %.3f f %.3f ms  %s", v, f, e.text);
			lines.emplace_back(v + f, text);
		} else {
			const double c = ms(e.first, e.first + 1);
			total_c += c;
			std::snprintf(text, sizeof(text), "gpuprof comp  %.3f ms  %s", c, e.text);
			lines.emplace_back(c, text);
		}
	}
	PSM_LOG("gpuprof totals: vertex %.2f fragment %.2f compute %.2f ms, %zu encoders (stages overlap)",
	        total_v, total_f, total_c, g_prof.entries.size());
	std::stable_sort(lines.begin(), lines.end(),
	                 [](const auto& a, const auto& b) { return a.first > b.first; });
	for (size_t i = 0; i < lines.size() && i < 70; i++) {
		PSM_LOG("%s", lines[i].second.c_str());
	}
}

} // namespace

bool ProfActive() {
	if (ProfFrame() < 0) {
		return false;
	}
	const auto present = static_cast<int64_t>(GetCounters().presents.load(std::memory_order_relaxed));
	return present == ProfFrame() && !g_prof.reported && ProfReady();
}

void ProfRender(MTLRenderPassDescriptor* descriptor) {
	if (!ProfActive() || g_prof.used + 4 > ProfSamples) {
		return;
	}
	ProfEntry entry;
	entry.render = true;
	entry.first  = g_prof.used;
	g_prof.used += 4;
	auto* a                        = descriptor.sampleBufferAttachments[0];
	a.sampleBuffer                 = g_prof.samples;
	a.startOfVertexSampleIndex     = entry.first;
	a.endOfVertexSampleIndex       = entry.first + 1;
	a.startOfFragmentSampleIndex   = entry.first + 2;
	a.endOfFragmentSampleIndex     = entry.first + 3;
	int at = 0;
	for (uint32_t i = 0; i < 8; i++) {
		if (id<MTLTexture> texture = descriptor.colorAttachments[i].texture; texture != nil) {
			at += std::snprintf(entry.text + at, sizeof(entry.text) - static_cast<size_t>(at),
			                    "c%u:%lu:%lux%lu:%lu ", i,
			                    static_cast<unsigned long>(texture.pixelFormat),
			                    static_cast<unsigned long>(texture.width),
			                    static_cast<unsigned long>(texture.height),
			                    static_cast<unsigned long>(descriptor.colorAttachments[i].loadAction));
			at = std::min<int>(at, sizeof(entry.text) - 1);
		}
	}
	if (id<MTLTexture> texture = descriptor.depthAttachment.texture; texture != nil) {
		std::snprintf(entry.text + at, sizeof(entry.text) - static_cast<size_t>(at), "z:%lux%lu:%lu",
		              static_cast<unsigned long>(texture.width),
		              static_cast<unsigned long>(texture.height),
		              static_cast<unsigned long>(descriptor.depthAttachment.loadAction));
	}
	g_prof.entries.push_back(entry);
}

MTLComputePassDescriptor* ProfCompute() {
	auto* descriptor = [MTLComputePassDescriptor computePassDescriptor];
	if (g_prof.used + 2 <= ProfSamples) {
		ProfEntry entry;
		entry.first = g_prof.used;
		g_prof.used += 2;
		std::snprintf(entry.text, sizeof(entry.text), "(driver kernels)");
		auto* a                      = descriptor.sampleBufferAttachments[0];
		a.sampleBuffer               = g_prof.samples;
		a.startOfEncoderSampleIndex  = entry.first;
		a.endOfEncoderSampleIndex    = entry.first + 1;
		g_prof.entries.push_back(entry);
	}
	return descriptor;
}

void ProfDispatch(uint64_t hash, const uint32_t groups[3]) {
	if (ProfFrame() < 0 || g_prof.reported || g_prof.entries.empty()) {
		return;
	}
	if (!ProfActive()) {
		// The first dispatch after the frame: no render pass is being begun here.
		EndEncoders();
		ProfReport();
		return;
	}
	if (g_prof.entries.back().render) {
		return;
	}
	std::snprintf(g_prof.entries.back().text, sizeof(g_prof.entries.back().text),
	              "cs %016llx %ux%ux%u", static_cast<unsigned long long>(hash), groups[0], groups[1],
	              groups[2]);
	EndEncoders(); // the next one gets its own samples
}

} // namespace Libs::Graphics::Psm
