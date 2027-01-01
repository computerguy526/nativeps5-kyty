// NPS5_PSM_FEEDBACK_EARLY_VERIFY: the kill-form variant and the plain program drawn on the same real inputs, targets compared
// (psm_fe2verify.h).
#include "graphics/psm/psm_fe2verify.h"

#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_pass.h"
#include "graphics/psm/psm_target.h"

#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace Libs::Graphics::Psm::Fe2Verify {

namespace {

struct Slot {
	id<MTLTexture> texture = nil;
	uint32_t       slot = 0, mip = 0, layer = 0, width = 0, height = 0, bpp = 0;
	uint64_t       bytes = 0;
};

struct State {
	Frames                     frames;
	uint32_t                   per_frame = 48;
	uint64_t                   frame     = UINT64_MAX; // the frame `used` counts
	uint32_t                   used      = 0;
	Slot                       slots[MaxColorTargets];
	uint32_t                   count = 0;
	id<MTLBuffer>              before[MaxColorTargets] {}, early[MaxColorTargets] {}, after[MaxColorTargets] {};
	id<MTLBuffer>              results = nil; // shared: one word per compared target
	uint32_t                   next    = 0;
	id<MTLComputePipelineState> compare = nil;
	bool                       broken  = false;
	// Totals since the last report (the completion handlers add to them).
	std::atomic<uint64_t> draws {0}, targets {0}, differing {0}, words {0}, skipped {0};
	std::mutex            log_mutex;
	uint32_t              logged = 0;
};

constexpr uint32_t ResultWords = 8192;

State& S() {
	static auto* s = [] {
		auto* st      = new State;
		st->frames    = Frames::Parse(std::getenv("NPS5_PSM_FEEDBACK_EARLY_VERIFY"));
		const char* m = std::getenv("NPS5_PSM_FEEDBACK_EARLY_VERIFY_MAX");
		if (m != nullptr && *m != '\0') st->per_frame = static_cast<uint32_t>(std::strtoul(m, nullptr, 10));
		return st;
	}();
	return *s;
}

const char* const CompareSource = R"(
#include <metal_stdlib>
using namespace metal;
kernel void fe2cmp(device const uint* a [[buffer(0)]], device const uint* b [[buffer(1)]], device atomic_uint* out [[buffer(2)]],
                   constant uint& n [[buffer(3)]], uint i [[thread_position_in_grid]]) {
	if (i < n && a[i] != b[i]) atomic_fetch_add_explicit(out, 1u, memory_order_relaxed);
}
)";

bool Ready(State& s) {
	if (s.broken) return false;
	if (s.compare != nil) return true;
	id<MTLDevice> device = Device();
	NSError*      error  = nil;
	id<MTLLibrary> lib   = [device newLibraryWithSource:[NSString stringWithUTF8String:CompareSource] options:nil error:&error];
	id<MTLFunction> fn   = lib != nil ? [lib newFunctionWithName:@"fe2cmp"] : nil;
	s.compare            = fn != nil ? [device newComputePipelineStateWithFunction:fn error:&error] : nil;
	s.results = [device newBufferWithLength:ResultWords * 4u options:MTLResourceStorageModeShared];
	if (s.compare == nil || s.results == nil) {
		std::fprintf(stderr, "[psm] fe2 verify: no compare kernel (%s): verify off\n",
		             error != nil ? error.localizedDescription.UTF8String : "?");
		s.broken = true;
		return false;
	}
	return true;
}

// Bytes a texel of the colour formats a target has (0: not compared).
uint32_t TexelBytes(MTLPixelFormat f) {
	switch (f) {
		case MTLPixelFormatR8Unorm: case MTLPixelFormatR8Snorm: case MTLPixelFormatR8Uint: case MTLPixelFormatR8Sint: return 1;
		case MTLPixelFormatRG8Unorm: case MTLPixelFormatRG8Snorm: case MTLPixelFormatRG8Uint: case MTLPixelFormatRG8Sint:
		case MTLPixelFormatR16Unorm: case MTLPixelFormatR16Snorm: case MTLPixelFormatR16Uint: case MTLPixelFormatR16Sint:
		case MTLPixelFormatR16Float: case MTLPixelFormatB5G6R5Unorm: case MTLPixelFormatA1BGR5Unorm: case MTLPixelFormatABGR4Unorm:
		case MTLPixelFormatBGR5A1Unorm: return 2;
		case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatRGBA8Unorm_sRGB: case MTLPixelFormatRGBA8Snorm: case MTLPixelFormatRGBA8Uint:
		case MTLPixelFormatRGBA8Sint: case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatBGRA8Unorm_sRGB: case MTLPixelFormatRGB10A2Unorm:
		case MTLPixelFormatRGB10A2Uint: case MTLPixelFormatBGR10A2Unorm: case MTLPixelFormatRG11B10Float: case MTLPixelFormatRGB9E5Float:
		case MTLPixelFormatRG16Unorm: case MTLPixelFormatRG16Snorm: case MTLPixelFormatRG16Uint: case MTLPixelFormatRG16Sint:
		case MTLPixelFormatRG16Float: case MTLPixelFormatR32Uint: case MTLPixelFormatR32Sint: case MTLPixelFormatR32Float: return 4;
		case MTLPixelFormatRGBA16Unorm: case MTLPixelFormatRGBA16Snorm: case MTLPixelFormatRGBA16Uint: case MTLPixelFormatRGBA16Sint:
		case MTLPixelFormatRGBA16Float: case MTLPixelFormatRG32Uint: case MTLPixelFormatRG32Sint: case MTLPixelFormatRG32Float: return 8;
		case MTLPixelFormatRGBA32Uint: case MTLPixelFormatRGBA32Sint: case MTLPixelFormatRGBA32Float: return 16;
		default: return 0;
	}
}

id<MTLBuffer> Sized(id<MTLBuffer> have, uint64_t bytes) {
	if (have != nil && have.length >= bytes) return have;
	return [Device() newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
}

void ToBuffer(id<MTLBlitCommandEncoder> blit, const Slot& t, id<MTLBuffer> buffer) {
	[blit copyFromTexture:t.texture
	             sourceSlice:t.layer
	             sourceLevel:t.mip
	            sourceOrigin:MTLOriginMake(0, 0, 0)
	              sourceSize:MTLSizeMake(t.width, t.height, 1)
	                toBuffer:buffer
	       destinationOffset:0
	  destinationBytesPerRow:uint64_t {t.width} * t.bpp
	destinationBytesPerImage:t.bytes];
}

void FromBuffer(id<MTLBlitCommandEncoder> blit, id<MTLBuffer> buffer, const Slot& t) {
	[blit copyFromBuffer:buffer
	           sourceOffset:0
	      sourceBytesPerRow:uint64_t {t.width} * t.bpp
	    sourceBytesPerImage:t.bytes
	             sourceSize:MTLSizeMake(t.width, t.height, 1)
	              toTexture:t.texture
	       destinationSlice:t.layer
	       destinationLevel:t.mip
	      destinationOrigin:MTLOriginMake(0, 0, 0)];
}

} // namespace

bool Wanted(uint64_t frame) {
	auto& s = S();
	if (s.frames.ranges.empty() || s.broken || !s.frames.Has(frame)) return false;
	if (s.frame != frame) {
		s.frame = frame;
		s.used  = 0;
	}
	return s.used < s.per_frame;
}

bool Begin(const PassInfo& pass) {
	auto& s = S();
	if (!Ready(s) || pass.full_overwrite || pass.layers != 1 || pass.color_mask == 0) return false;
	EndPass(EndReason::Other);
	// Step 1: a pass of the draw's own targets with nothing drawn: what is pending for them (clears, fills) lands now.
	const auto& active = BeginApart(pass);
	if (active.encoder == nil) {
		EndPass(EndReason::Other);
		return false;
	}
	id<MTLTexture> textures[MaxColorTargets];
	uint32_t       mips[MaxColorTargets], layers[MaxColorTargets];
	OpenColorTargets(textures, mips, layers);
	s.count = 0;
	for (uint32_t slot = 0; slot < MaxColorTargets; slot++) {
		const auto& c = pass.color[slot];
		id<MTLTexture> t = textures[slot];
		if (!c.bound || t == nil || t.sampleCount != 1 || t.textureType == MTLTextureType3D || TexelBytes(t.pixelFormat) == 0 || mips[slot] >= t.mipmapLevelCount ||
		    layers[slot] >= (t.textureType == MTLTextureType2DArray ? t.arrayLength : 1u)) {
			continue;
		}
		Slot one;
		one.texture = t;
		one.slot    = slot;
		one.mip     = mips[slot];
		one.layer   = layers[slot];
		one.width   = std::max<uint32_t>(1u, static_cast<uint32_t>(t.width) >> one.mip);
		one.height  = std::max<uint32_t>(1u, static_cast<uint32_t>(t.height) >> one.mip);
		one.bpp     = TexelBytes(t.pixelFormat);
		one.bytes   = uint64_t {one.width} * one.height * one.bpp;
		s.slots[s.count++] = one;
	}
	EndPass(EndReason::Other);
	if (s.count == 0) return false;
	EndEncoders();
	id<MTLBlitCommandEncoder> blit = [CommandBuffer() blitCommandEncoder];
	blit.label                     = @"fe2verify before";
	for (uint32_t i = 0; i < s.count; i++) {
		s.before[i] = Sized(s.before[i], s.slots[i].bytes);
		s.early[i]  = Sized(s.early[i], s.slots[i].bytes);
		s.after[i]  = Sized(s.after[i], s.slots[i].bytes);
		ToBuffer(blit, s.slots[i], s.before[i]);
	}
	[blit endEncoding];
	s.used++;
	return true;
}

void Middle() {
	auto& s = S();
	EndPass(EndReason::Other);
	EndEncoders();
	id<MTLBlitCommandEncoder> blit = [CommandBuffer() blitCommandEncoder];
	blit.label                     = @"fe2verify early";
	for (uint32_t i = 0; i < s.count; i++) {
		ToBuffer(blit, s.slots[i], s.early[i]);
		FromBuffer(blit, s.before[i], s.slots[i]);
	}
	[blit endEncoding];
}

void End(bool early_drawn, bool plain_drawn, uint64_t ps_hash) {
	auto& s = S();
	EndPass(EndReason::Other);
	if (!early_drawn || !plain_drawn || s.count == 0) {
		s.skipped.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	EndEncoders();
	id<MTLCommandBuffer>      cb   = CommandBuffer();
	id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
	blit.label                     = @"fe2verify after";
	for (uint32_t i = 0; i < s.count; i++) {
		ToBuffer(blit, s.slots[i], s.after[i]);
	}
	[blit endEncoding];
	id<MTLComputeCommandEncoder> cmp = [cb computeCommandEncoder];
	cmp.label                        = @"fe2verify compare";
	[cmp setComputePipelineState:s.compare];
	struct Asked {
		uint32_t index, slot, words, format;
	};
	auto* asked = new std::vector<Asked>;
	for (uint32_t i = 0; i < s.count; i++) {
		const uint32_t index = s.next++ % ResultWords;
		static_cast<uint32_t*>(s.results.contents)[index] = 0;
		const uint32_t words = static_cast<uint32_t>(s.slots[i].bytes / 4u);
		[cmp setBuffer:s.early[i] offset:0 atIndex:0];
		[cmp setBuffer:s.after[i] offset:0 atIndex:1];
		[cmp setBuffer:s.results offset:uint64_t {index} * 4u atIndex:2];
		[cmp setBytes:&words length:4 atIndex:3];
		[cmp dispatchThreads:MTLSizeMake(words, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
		asked->push_back({index, s.slots[i].slot, words, static_cast<uint32_t>(s.slots[i].texture.pixelFormat)});
	}
	[cmp endEncoding];
	id<MTLBuffer> results = s.results;
	const uint64_t frame  = s.frame;
	[cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
		auto& st = S();
		if (done.status != MTLCommandBufferStatusCompleted) {
			st.skipped.fetch_add(1, std::memory_order_relaxed);
			delete asked;
			return;
		}
		st.draws.fetch_add(1, std::memory_order_relaxed);
		for (const auto& a: *asked) {
			const uint32_t differ = static_cast<const uint32_t*>(results.contents)[a.index];
			st.targets.fetch_add(1, std::memory_order_relaxed);
			if (differ != 0) {
				st.differing.fetch_add(1, std::memory_order_relaxed);
				st.words.fetch_add(differ, std::memory_order_relaxed);
				std::scoped_lock lock(st.log_mutex);
				if (st.logged++ < 64) {
					std::fprintf(stderr, "[psm] fe2 verify: DIFFER frame %llu ps %016llx slot %u fmt %u: %u of %u words\n",
					             static_cast<unsigned long long>(frame), static_cast<unsigned long long>(ps_hash), a.slot, a.format,
					             differ, a.words);
				}
			}
		}
		delete asked;
	}];
}

std::string TakeReport() {
	auto& s = S();
	if (s.frames.ranges.empty()) return {};
	char line[200];
	std::snprintf(line, sizeof(line), "draws %llu, targets %llu, differing targets %llu (words %llu), skipped %llu",
	              static_cast<unsigned long long>(s.draws.exchange(0)), static_cast<unsigned long long>(s.targets.exchange(0)),
	              static_cast<unsigned long long>(s.differing.exchange(0)), static_cast<unsigned long long>(s.words.exchange(0)),
	              static_cast<unsigned long long>(s.skipped.exchange(0)));
	return line;
}

} // namespace Libs::Graphics::Psm::Fe2Verify
