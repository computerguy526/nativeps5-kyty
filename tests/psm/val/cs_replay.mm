// SPDX-License-Identifier: GPL-2.0-only
// cs_replay: a captured compute dispatch (NPS5_PSM_DISPCAP, psm_dispcap.h) replayed headless on its exact PRE state, every
// output compared (wolverine-kernels-2026-12-19.md 4.3/4.4). Kernel-agnostic: buffers (guest memory, relocated, aliasing as in
// the game: one buffer per run of consecutive guest pages), the BDA page table, uploads, GDS, LDS scratch, images, samplers.
//
//   cs_replay --cap F.dispcap [--a DIR|FILE.spv] [--b DIR|FILE.spv] [--kernels h,h] [--seq n,n] [--rounds 200] [--time 15]
//             [--oracle split|none] [--records BYTES] [--math 0|1|2] [--tsv F] [--dump N] [--max-pages-mb 4096]
//   cs_replay --cap F.dispcap --chain [--kernels h]   may consecutive captured dispatches be merged (write sets, WAW, reads)
//   cs_replay --cap F.dispcap --merge [--kernels h] [--rounds N] [--time N] [--merge-repeat R]   KYTY_DISPATCH_MERGE: the run as one
//             merged dispatch vs dispatch by dispatch, bit-exact, and their GPU times
//   cs_replay --selftest
// Programs (psm's own SPIR-V -> MSL, ShaderFlagLoopCount dropped, the module's other flags kept):
//   A = the captured SPIR-V (or --a: refused unless its words equal the capture's: a capture of other words proves nothing)
//   A' = A again (noise),  B = --b (the optimised words, same guest code),  O = A split along x (--oracle split)
//   --b flags:<hex> = B is the captured SPIR-V with these ShaderFlags added (a text pass of the converter, same guest code)
//   G = the game's own POST state (from the file).
// Checks per dispatch, each a TSV line and pass/fail:
//   1 fidelity      A == G on every word stable in A vs A'
//   2 equivalence   B == A bit-exact on stable words (no tolerance: the transforms change ordering, not arithmetic)
//   3 order         words unstable in A vs A' are left out, their object compared as a multiset of words; with --records BYTES an
//                   object with any unstable word is compared whole, as a multiset of BYTES-sized records (order-dependent writers)
//   4 repetition    checks 2-3 in all --rounds runs of B (mismatching rounds reported, pass only at 0)
//   5 budget        B (A without --b) with the captured loop-budget record and with an unbounded one: equal
//   6 timing        min GPU ms (command buffer) over --time rounds, A / A' / B interleaved
//   O (split)       B == O exact; A vs O and G vs O column histograms of the written images (a budget-cut kernel)
// Exit 0 only when every requested dispatch passes 1-5 (1 is waived where O shows that A itself is the cut one).
// GPU safety as cs_ab: a command buffer not done in 3 s ends the process (exit 5); kernels keep their loop budget.
// Game data (captures, SPIR-V, MSL) stays local; the only data in this file is the selftest's synthetic kernels.
//   built by tests/psm/corpus/corpus.sh replay (or tests/psm/run.sh cs_replay: the selftest)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "graphics/psm/psm_dispcap_format.h"
#include "graphics/psm/psm_merge.h"
#include "graphics/psm/psm_spirv.h"
#include "graphics/shader/recompiler/ir/BindlessBindings.h"

#include <unistd.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace CsReplay {

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;
namespace DC = Libs::Graphics::Psm::DispCap;
using Kind   = ShaderRecompiler::IR::DescriptorBindingKind;

constexpr uint64_t Page = DC::PageBytes, TableEntries = 1ull << 26, Pad = 65536;
constexpr uint32_t CbTimeoutMs = 3000;

[[noreturn]] inline void Stop(int code, const std::string& why) {
	std::printf("STOP %d: %s\n", code, why.c_str());
	std::fflush(nullptr);
	_exit(code);
}

struct Gpu {
	id<MTLDevice>       dev   = nil;
	id<MTLCommandQueue> queue = nil;
	NSUInteger          math  = 1;
};

// ---- programs ----

struct Prog {
	std::string                 name, msl, error;
	ShaderReflection            refl;
	id<MTLComputePipelineState> pso = nil;
};

inline bool Build(Gpu& g, Prog& p) {
	MTLCompileOptions* o = [MTLCompileOptions new];
	o.languageVersion    = MTLLanguageVersion3_2;
	o.mathMode           = static_cast<MTLMathMode>(g.math);
	o.preserveInvariance = YES;
	NSError*       e     = nil;
	id<MTLLibrary> l     = [g.dev newLibraryWithSource:@(p.msl.c_str()) options:o error:&e];
	if (l == nil) return p.error = std::string("msl: ") + e.localizedDescription.UTF8String, false;
	id<MTLFunction> f = [l newFunctionWithName:@"main0"];
	if (f == nil) return p.error = "no main0", false;
	p.pso = [g.dev newComputePipelineStateWithFunction:f error:&e];
	if (p.pso == nil) return p.error = std::string("pso: ") + e.localizedDescription.UTF8String, false;
	return true;
}

inline Prog FromSpirv(Gpu& g, const std::string& name, const std::vector<uint32_t>& words, uint32_t flags) {
	Prog p;
	p.name     = name;
	const auto r = SpirvToMsl(words, ShaderType::Compute, flags & ~static_cast<uint32_t>(ShaderFlagLoopCount));
	if (!r.ok) {
		p.error = "convert: " + r.error;
		return p;
	}
	p.msl  = r.msl;
	p.refl = r.refl;
	Build(g, p);
	return p;
}

// The kernel never reads gl_WorkGroupID.x nor the group count: its dispatch may run as X dispatches of (1, Y, Z).
inline bool SplitAllowed(const std::string& msl, std::string& why) {
	if (msl.find("threadgroups_per_grid") != std::string::npos || msl.find("gl_NumWorkGroups") != std::string::npos) {
		return why = "reads the group count", false;
	}
	for (size_t at = msl.find("gl_WorkGroupID"); at != std::string::npos; at = msl.find("gl_WorkGroupID", at + 1)) {
		const std::string next = msl.substr(at + 14, 3);
		if (next == ".y" || next.starts_with(".y") || next.starts_with(".z") || next.starts_with(" [[")) continue;
		return why = "reads gl_WorkGroupID.x (or the whole vector)", false;
	}
	return true;
}

// ---- texture packing (as psm_dispcap.mm reads back: level, slice, rows packed) ----

inline uint32_t SlicesOf(id<MTLTexture> t) {
	const uint32_t faces = t.textureType == MTLTextureTypeCube || t.textureType == MTLTextureTypeCubeArray ? 6u : 1u;
	return static_cast<uint32_t>(std::max<NSUInteger>(t.arrayLength, 1)) * faces;
}

template <typename F>
void ForEachPiece(id<MTLTexture> t, F&& f) { // f(level, slice, w, h, d, row, image, offset)
	const auto fmt    = static_cast<uint32_t>(t.pixelFormat);
	uint64_t   at     = 0;
	const auto slices = SlicesOf(t);
	for (uint32_t m = 0; m < t.mipmapLevelCount; m++) {
		const uint32_t w = std::max<uint32_t>(static_cast<uint32_t>(t.width) >> m, 1), h = std::max<uint32_t>(static_cast<uint32_t>(t.height) >> m, 1),
		               d = std::max<uint32_t>(static_cast<uint32_t>(t.depth) >> m, 1);
		const uint64_t row = DC::RowBytes(fmt, w), image = row * DC::Rows(fmt, h);
		for (uint32_t s = 0; s < slices; s++) {
			f(m, s, w, h, d, row, image, at);
			at += image * d;
		}
	}
}

inline uint64_t PackedBytes(id<MTLTexture> t) {
	uint64_t n = 0;
	ForEachPiece(t, [&](uint32_t, uint32_t, uint32_t, uint32_t, uint32_t d, uint64_t, uint64_t image, uint64_t) { n += image * d; });
	return n;
}

inline void Wait(id<MTLCommandBuffer> cb, const char* what) {
	dispatch_semaphore_t done = dispatch_semaphore_create(0);
	[cb addCompletedHandler:^(id<MTLCommandBuffer>) { dispatch_semaphore_signal(done); }];
	[cb commit];
	if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, int64_t(CbTimeoutMs) * int64_t(NSEC_PER_MSEC))) != 0) {
		Stop(5, std::string(what) + ": command buffer timeout");
	}
	if (cb.status == MTLCommandBufferStatusError) Stop(4, std::string(what) + ": gpu error: " + cb.error.localizedDescription.UTF8String);
}

inline void Upload(Gpu& g, id<MTLTexture> t, const std::vector<uint8_t>& bytes) {
	if (bytes.size() < PackedBytes(t)) return;
	id<MTLBuffer>             st = [g.dev newBufferWithBytes:bytes.data() length:std::max<size_t>(bytes.size(), 16) options:MTLResourceStorageModeShared];
	id<MTLCommandBuffer>      cb = [g.queue commandBuffer];
	id<MTLBlitCommandEncoder> b  = [cb blitCommandEncoder];
	ForEachPiece(t, [&](uint32_t m, uint32_t s, uint32_t w, uint32_t h, uint32_t d, uint64_t row, uint64_t image, uint64_t at) {
		[b copyFromBuffer:st sourceOffset:at sourceBytesPerRow:row sourceBytesPerImage:image sourceSize:MTLSizeMake(w, h, d)
		        toTexture:t destinationSlice:s destinationLevel:m destinationOrigin:MTLOriginMake(0, 0, 0)];
	});
	[b endEncoding];
	Wait(cb, "upload");
}

inline std::vector<uint8_t> ReadBack(Gpu& g, id<MTLTexture> t) {
	const uint64_t            n  = PackedBytes(t);
	id<MTLBuffer>             st = [g.dev newBufferWithLength:std::max<uint64_t>(n, 16) options:MTLResourceStorageModeShared];
	id<MTLCommandBuffer>      cb = [g.queue commandBuffer];
	id<MTLBlitCommandEncoder> b  = [cb blitCommandEncoder];
	ForEachPiece(t, [&](uint32_t m, uint32_t s, uint32_t w, uint32_t h, uint32_t d, uint64_t row, uint64_t image, uint64_t at) {
		[b copyFromTexture:t sourceSlice:s sourceLevel:m sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, d)
		          toBuffer:st destinationOffset:at destinationBytesPerRow:row destinationBytesPerImage:image];
	});
	[b endEncoding];
	Wait(cb, "readback");
	const auto* p = static_cast<const uint8_t*>(st.contents);
	return {p, p + n};
}

// ---- the world of one dispatch: its PRE state on the GPU ----

struct RunBuf {
	uint64_t             lo = 0, pages = 0;
	id<MTLBuffer>        buf = nil;
	std::vector<uint8_t> pristine;
};

struct Res {
	DC::BindWhat         what = DC::BindWhat::Null;
	id<MTLBuffer>        buf  = nil;
	uint64_t             gpu = 0, bytes = 0;
	id<MTLTexture>       tex = nil, base = nil;
	id<MTLSamplerState>  smp = nil;
	std::vector<uint8_t> pristine; // a buffer's block / an image's bytes
	bool                 written = false;
	uint32_t             fmt = 0, w = 0, h = 0;
};

struct World {
	const DC::Capture*     cap  = nullptr;
	const DC::DispatchRec* d    = nullptr;
	const DC::BindRec*     bind = nullptr;
	std::vector<RunBuf>    runs;
	id<MTLBuffer>          table = nil, fault = nil, zero = nil;
	id<MTLBuffer>          bindless[9] = {}; // set 1 of a bindless module ("null bindless": NullBindless)
	bool                   bindless_made = false;
	std::vector<Res>       res;
	NSMutableArray*        resident = nil;
	std::vector<std::string> notes;
	bool                   ok = true;
	std::string            why;
	uint64_t               page_bytes = 0;

	uint64_t GpuOf(uint64_t guest) const {
		const uint64_t p = guest & ~(Page - 1);
		for (const auto& r: runs) {
			if (p >= r.lo && p < r.lo + r.pages * Page) return r.buf.gpuAddress + (guest - r.lo);
		}
		return 0;
	}
};

inline id<MTLBuffer> Shared(Gpu& g, uint64_t n) {
	id<MTLBuffer> b = [g.dev newBufferWithLength:std::max<uint64_t>(n, 16) options:MTLResourceStorageModeShared];
	if (b != nil) std::memset(b.contents, 0, b.length);
	return b;
}

inline MTLSamplerDescriptor* SamplerOf(const DC::SamplerFields& f) {
	MTLSamplerDescriptor* d   = [MTLSamplerDescriptor new];
	d.supportArgumentBuffers  = YES;
	d.minFilter               = static_cast<MTLSamplerMinMagFilter>(f.min);
	d.magFilter               = static_cast<MTLSamplerMinMagFilter>(f.mag);
	d.mipFilter               = static_cast<MTLSamplerMipFilter>(f.mip);
	d.sAddressMode            = static_cast<MTLSamplerAddressMode>(f.s);
	d.tAddressMode            = static_cast<MTLSamplerAddressMode>(f.t);
	d.rAddressMode            = static_cast<MTLSamplerAddressMode>(f.r);
	d.maxAnisotropy           = std::max<uint32_t>(f.aniso, 1);
	d.normalizedCoordinates   = f.normalized != 0;
	d.compareFunction         = static_cast<MTLCompareFunction>(f.compare);
	d.borderColor             = static_cast<MTLSamplerBorderColor>(f.border);
	d.lodMinClamp             = f.lod_min;
	d.lodMaxClamp             = f.lod_max;
	if (@available(macOS 26.0, *)) {
		d.lodBias       = f.lod_bias;
		d.reductionMode = static_cast<MTLSamplerReductionMode>(f.reduction);
	}
	return d;
}

inline bool BindAll(Gpu& g, const DC::Capture& c, const DC::DispatchRec& d, const DC::BindRec& bind, World& w, std::vector<Res>& out);

// `more`: later dispatches whose pages join the world where d's PRE state has none (--merge: one world for a run).
inline bool BuildWorld(Gpu& g, const DC::Capture& c, const DC::DispatchRec& d, World& w, uint64_t max_page_bytes,
                       const std::vector<const DC::DispatchRec*>* more = nullptr) {
	w.cap      = &c;
	w.d        = &d;
	w.bind     = c.Bind(d.seq);
	w.resident = [NSMutableArray array];
	if (w.bind == nullptr) return w.ok = false, w.why = "no BIND record", false;
	std::vector<std::pair<uint64_t, size_t>> pages;
	c.PageState(d.seq, false, pages);
	if (more != nullptr) {
		std::map<uint64_t, size_t> at(pages.begin(), pages.end());
		std::vector<std::pair<uint64_t, size_t>> later;
		for (const auto* m: *more) {
			c.PageState(m->seq, false, later);
			for (const auto& [guest, i]: later) at.emplace(guest, i); // (kept where d's state has the page)
		}
		pages.assign(at.begin(), at.end());
	}
	w.page_bytes = pages.size() * Page;
	if (w.page_bytes > max_page_bytes) return w.ok = false, w.why = "pages above --max-pages-mb", false;
	for (size_t i = 0; i < pages.size();) {
		size_t j = i + 1;
		while (j < pages.size() && pages[j].first == pages[i].first + (j - i) * Page) j++;
		RunBuf r;
		r.lo    = pages[i].first;
		r.pages = j - i;
		r.buf   = Shared(g, r.pages * Page + Pad);
		if (r.buf == nil) return w.ok = false, w.why = "run buffer", false;
		r.pristine.resize(r.pages * Page);
		for (size_t k = i; k < j; k++) {
			const auto& p = c.pages[pages[k].second];
			if (!p.zero) std::memcpy(r.pristine.data() + (k - i) * Page, p.data.data(), Page);
		}
		std::memcpy(r.buf.contents, r.pristine.data(), r.pristine.size());
		[w.resident addObject:r.buf];
		w.runs.push_back(std::move(r));
		i = j;
	}
	w.zero = Shared(g, Pad);
	[w.resident addObject:w.zero];
	if (const auto* t = c.Table(d.seq)) {
		w.table = Shared(g, TableEntries * 8 + Pad);
		w.fault = Shared(g, TableEntries / 8 + 4096);
		if (w.table == nil || w.fault == nil) return w.ok = false, w.why = "table buffers", false;
		auto*    e       = static_cast<uint64_t*>(w.table.contents);
		uint64_t missing = 0;
		for (const auto& [guest, low]: t->entries) {
			const uint64_t gpu = w.GpuOf(guest);
			if (gpu == 0) missing++;
			e[guest >> 14] = gpu == 0 ? 0 : gpu | low;
		}
		if (missing != 0) w.notes.push_back(std::to_string(missing) + " table pages not in the capture (read as missing)");
		[w.resident addObject:w.table];
		[w.resident addObject:w.fault];
	}
	if (more != nullptr && w.table != nil) { // the later dispatches' table entries too
		auto* e = static_cast<uint64_t*>(w.table.contents);
		for (const auto* m: *more) {
			if (const auto* t = c.Table(m->seq)) {
				for (const auto& [guest, low]: t->entries) {
					const uint64_t gpu = w.GpuOf(guest);
					if (e[guest >> 14] == 0 && gpu != 0) e[guest >> 14] = gpu | low;
				}
			}
		}
	}
	return BindAll(g, c, d, *w.bind, w, w.res);
}

// The resources of one dispatch's BIND record over the world's memory (uploads, GDS, images: that dispatch's own).
inline bool BindAll(Gpu& g, const DC::Capture& c, const DC::DispatchRec& d, const DC::BindRec& bind, World& w, std::vector<Res>& out) {
	for (uint32_t i = 0; i < bind.entries.size(); i++) {
		const auto& e = bind.entries[i];
		Res         r;
		r.what    = e.what;
		r.written = (e.flags & DC::BindWritten) != 0;
		r.bytes   = e.bytes;
		switch (e.what) {
			case DC::BindWhat::Buffer:
				r.gpu = w.GpuOf(e.guest);
				if (r.gpu == 0) {
					r.gpu = w.zero.gpuAddress, r.bytes = 16;
					w.notes.push_back("buffer bind " + std::to_string(i) + " has no pages");
				}
				break;
			case DC::BindWhat::Upload:
			case DC::BindWhat::Gds:
			case DC::BindWhat::Plain: {
				const auto* b = c.FindBlock(d.seq, i, DC::Phase::Pre);
				if (b != nullptr) r.pristine = b->data;
				r.buf = Shared(g, std::max<uint64_t>({r.pristine.size(), std::min<uint64_t>(e.bytes, 16u << 20), 16}) + Pad);
				if (!r.pristine.empty()) std::memcpy(r.buf.contents, r.pristine.data(), r.pristine.size());
				else if (e.what != DC::BindWhat::Upload) w.notes.push_back("bind " + std::to_string(i) + ": contents not captured (zeros)");
				r.gpu   = r.buf.gpuAddress;
				r.bytes = e.what == DC::BindWhat::Upload ? e.bytes : std::min<uint64_t>(e.bytes, r.buf.length);
				[w.resident addObject:r.buf];
				break;
			}
			case DC::BindWhat::Lds:
				r.buf = Shared(g, e.bytes + Pad);
				r.gpu = r.buf.gpuAddress;
				[w.resident addObject:r.buf];
				break;
			case DC::BindWhat::Table:
				if (w.table == nil) {
					w.table = Shared(g, TableEntries * 8 + Pad);
					w.fault = Shared(g, TableEntries / 8 + 4096);
					[w.resident addObject:w.table];
					[w.resident addObject:w.fault];
					w.notes.push_back("no TABLE record: an empty page table");
				}
				r.gpu = w.table.gpuAddress, r.bytes = w.table.length;
				break;
			case DC::BindWhat::Fault:
				if (w.fault == nil) {
					w.fault = Shared(g, TableEntries / 8 + 4096);
					[w.resident addObject:w.fault];
				}
				r.gpu = w.fault.gpuAddress, r.bytes = w.fault.length;
				break;
			case DC::BindWhat::Image: {
				const auto* im = c.FindImage(d.seq, i, DC::Phase::Pre);
				if (im == nullptr) {
					w.notes.push_back("image bind " + std::to_string(i) + " not captured: a 1x1 zero texture");
					MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:1 height:1 mipmapped:NO];
					td.usage                 = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
					r.tex                    = [g.dev newTextureWithDescriptor:td];
					[w.resident addObject:r.tex];
					break;
				}
				MTLTextureDescriptor* td = [MTLTextureDescriptor new];
				td.textureType           = static_cast<MTLTextureType>(im->type);
				td.pixelFormat           = static_cast<MTLPixelFormat>(im->format);
				td.width = im->w, td.height = im->h, td.depth = std::max(im->d, 1u), td.mipmapLevelCount = std::max(im->mips, 1u);
				const bool cube = im->type == MTLTextureTypeCube || im->type == MTLTextureTypeCubeArray;
				td.arrayLength  = std::max(cube ? im->slices / 6 : im->slices, 1u);
				td.storageMode  = MTLStorageModePrivate;
				td.usage        = static_cast<MTLTextureUsage>(im->usage) | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
				r.base          = [g.dev newTextureWithDescriptor:td];
				if (r.base == nil) return w.ok = false, w.why = "texture of bind " + std::to_string(i), false;
				r.pristine = im->data;
				// CS_REPLAY_POISON=1: a written image starts as 0xA5 bytes, not its PRE: checks then see only what the kernel
				// itself wrote (a dispatch whose POST equals its PRE, K4, would otherwise pass without writing anything)
				if ((e.flags & DC::BindWritten) != 0 && std::getenv("CS_REPLAY_POISON") != nullptr && std::getenv("CS_REPLAY_POISON")[0] == '1')
					std::fill(r.pristine.begin(), r.pristine.end(), uint8_t {0xa5});
				Upload(g, r.base, r.pristine);
				r.tex = r.base;
				const uint32_t sw = e.aux[15];
				if (sw != 0 && sw != (2u | 3u << 8 | 4u << 16 | 5u << 24)) {
					const MTLTextureSwizzleChannels ch = MTLTextureSwizzleChannelsMake(static_cast<MTLTextureSwizzle>(sw & 0xff), static_cast<MTLTextureSwizzle>(sw >> 8 & 0xff),
					                                                                   static_cast<MTLTextureSwizzle>(sw >> 16 & 0xff), static_cast<MTLTextureSwizzle>(sw >> 24));
					r.tex = [r.base newTextureViewWithPixelFormat:r.base.pixelFormat textureType:r.base.textureType levels:NSMakeRange(0, r.base.mipmapLevelCount)
					                                       slices:NSMakeRange(0, cube ? r.base.arrayLength * 6 : r.base.arrayLength) swizzle:ch];
				}
				r.fmt = im->format, r.w = im->w, r.h = im->h;
				[w.resident addObject:r.base];
				break;
			}
			case DC::BindWhat::Sampler: {
				DC::SamplerFields f;
				f.FromAux(e.aux);
				r.smp = [g.dev newSamplerStateWithDescriptor:SamplerOf(f)];
				break;
			}
			case DC::BindWhat::Null:
			default: r.gpu = w.zero.gpuAddress, r.bytes = 16; break;
		}
		out.push_back(std::move(r));
	}
	return true;
}

inline void ResetRes(Gpu& g, std::vector<Res>& res) {
	for (auto& r: res) {
		if (r.buf != nil) {
			std::memset(r.buf.contents, 0, r.buf.length);
			if (!r.pristine.empty() && r.what != DC::BindWhat::Image) std::memcpy(r.buf.contents, r.pristine.data(), r.pristine.size());
		}
		if (r.what == DC::BindWhat::Image && r.written && r.base != nil) Upload(g, r.base, r.pristine);
	}
}

// Back to the PRE state (only what a run can have changed).
inline void Reset(Gpu& g, World& w) {
	for (auto& r: w.runs) {
		auto* p = static_cast<uint8_t*>(r.buf.contents);
		for (uint64_t i = 0; i < r.pages; i++) {
			if (std::memcmp(p + i * Page, r.pristine.data() + i * Page, Page) != 0) std::memcpy(p + i * Page, r.pristine.data() + i * Page, Page);
		}
		std::memset(p + r.pages * Page, 0, Pad);
	}
	if (w.fault != nil) std::memset(w.fault.contents, 0, w.fault.length);
	std::memset(w.zero.contents, 0, w.zero.length);
	ResetRes(g, w.res);
}

// The argument block of `p` over the world: element i of binding kind k = the BIND entry (k, i); none: null.
inline id<MTLBuffer> ArgsForRes(Gpu& g, const World& w, const Prog& p, const DC::BindRec& bind, const std::vector<Res>& res,
                                std::vector<std::string>* missing) {
	id<MTLBuffer> args = Shared(g, std::max<uint32_t>(p.refl.ArgBytes(), 16));
	ArgWriter     aw(p.refl, args.contents, args.gpuAddress);
	for (const auto& b: p.refl.bindings) {
		for (uint32_t i = 0; i < b.count; i++) {
			const Res* r = nullptr;
			for (size_t k = 0; k < bind.entries.size(); k++) {
				if (bind.entries[k].kind == static_cast<uint32_t>(b.kind) && bind.entries[k].element == i) r = &res[k];
			}
			const uint32_t slot = b.slot + i;
			if (r == nullptr) {
				if (missing) missing->push_back("kind " + std::to_string(static_cast<uint32_t>(b.kind)) + "[" + std::to_string(i) + "]");
				if (b.cls == SlotClass::Buffer) aw.Buffer(slot, w.zero.gpuAddress, 16);
				continue;
			}
			if (r->tex != nil) aw.Resource(slot, r->tex.gpuResourceID);
			else if (r->smp != nil) aw.Resource(slot, r->smp.gpuResourceID);
			else aw.Buffer(slot, r->gpu, r->bytes);
		}
	}
	return args;
}
inline id<MTLBuffer> ArgsFor(Gpu& g, const World& w, const Prog& p, std::vector<std::string>* missing) {
	return ArgsForRes(g, w, p, *w.bind, w.res, missing);
}

struct Arm {
	bool     split = false;
	bool     unbounded = false;
};

// Set 1 of a module that samples bindless images (psm_bindless.h), which a capture does not hold: every key is
// "pending" (translation = BindlessPending everywhere, so a sample reads slot BindlessPendingSlot), every slot of the
// four image arrays a 1x1 zero texture of that type, the runtime table empty (every runtime image misses). Both
// arms of a replay see the same; the game's own output (G) may differ where a bindless sample mattered (reported).
inline void NullBindless(Gpu& g, World& w) {
	if (w.bindless_made) return;
	w.bindless_made = true;
	namespace IRB  = ShaderRecompiler::IR;
	constexpr uint32_t Slots = 4096;
	const MTLTextureType types[4] = {MTLTextureType2D, MTLTextureType2DArray, MTLTextureTypeCube, MTLTextureType3D};
	for (uint32_t t = 0; t < 4; t++) {
		MTLTextureDescriptor* td = [MTLTextureDescriptor new];
		td.textureType = types[t], td.pixelFormat = MTLPixelFormatRGBA8Unorm, td.width = 1, td.height = 1, td.depth = 1;
		td.arrayLength = 1, td.usage = MTLTextureUsageShaderRead, td.storageMode = MTLStorageModeShared;
		id<MTLTexture> x = [g.dev newTextureWithDescriptor:td];
		const uint8_t zero[4 * 6] = {};
		for (uint32_t f = 0; f < (types[t] == MTLTextureTypeCube ? 6u : 1u); f++) {
			[x replaceRegion:MTLRegionMake3D(0, 0, 0, 1, 1, 1) mipmapLevel:0 slice:f withBytes:zero bytesPerRow:4 bytesPerImage:4];
		}
		[w.resident addObject:x];
		id<MTLBuffer> ids = Shared(g, Slots * sizeof(MTLResourceID));
		auto*         e   = static_cast<MTLResourceID*>(ids.contents);
		for (uint32_t i = 0; i < Slots; i++) e[i] = x.gpuResourceID;
		[w.resident addObject:ids];
		w.bindless[IRB::BindlessImages2D + t] = ids;
	}
	id<MTLBuffer> tr = Shared(g, uint64_t {IRB::BindlessFeedbackMaxEntries} * 4 + 4096);
	std::memset(tr.contents, 0xff, tr.length);
	w.bindless[IRB::BindlessTranslation] = tr;
	w.bindless[IRB::BindlessFeedback]    = Shared(g, uint64_t {IRB::BindlessFeedbackMaxEntries} * 4 + 4096);
	w.bindless[IRB::BindlessSamplers]    = Shared(g, 4096);
	w.bindless[IRB::BindlessRuntimeTable] = Shared(g, uint64_t {IRB::RuntimeImageEntries} * IRB::RuntimeImageEntryWords * 4);
	w.bindless[IRB::BindlessRuntimeRequests] = Shared(g, uint64_t {IRB::RuntimeImageRequestBufferWords} * 4);
	for (uint32_t b = IRB::BindlessTranslation; b < 9; b++) [w.resident addObject:w.bindless[b]];
	w.notes.push_back("bindless: null set 1 (every key pending, zero textures, empty runtime table)");
}

// One run of `p` on `w` (Reset first). Returns GPU ms.
inline double Execute(Gpu& g, World& w, const Prog& p, const Arm& arm) {
	if (p.refl.uses_bindless) NullBindless(g, w);
	Reset(g, w);
	id<MTLBuffer>                args = ArgsFor(g, w, p, nullptr);
	id<MTLCommandBuffer>         cb   = [g.queue commandBuffer];
	id<MTLComputeCommandEncoder> e    = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
	[e setComputePipelineState:p.pso];
	[e setBuffer:args offset:0 atIndex:ArgsBufferIndex];
	[e useResource:args usage:MTLResourceUsageRead];
	for (id<MTLResource> x in w.resident) [e useResource:x usage:MTLResourceUsageRead | MTLResourceUsageWrite];
	for (const auto& r: w.res) {
		if (r.tex != nil) [e useResource:r.tex usage:MTLResourceUsageRead | MTLResourceUsageWrite];
	}
	if (p.refl.uses_bindless) {
		for (uint32_t b = 0; b < 9; b++) {
			if (w.bindless[b] != nil) [e setBuffer:w.bindless[b] offset:0 atIndex:BindlessBufferIndex + b];
		}
	}
	if (p.refl.uses_push) {
		std::vector<uint32_t> push = w.d->push;
		push.resize(std::max<size_t>(push.size(), 32), 0);
		[e setBytes:push.data() length:push.size() * 4 atIndex:PushBufferIndex];
	}
	if (p.refl.loop_words != 0) {
		uint32_t rec[4];
		std::copy_n(w.d->budget, 4, rec);
		if (arm.unbounded) rec[3] = 0xffffffffu;
		[e setBytes:rec length:16 atIndex:DispatchBudgetBufferIndex];
	}
	const MTLSize tpg = MTLSizeMake(p.refl.workgroup[0], p.refl.workgroup[1], p.refl.workgroup[2]);
	if (arm.split) {
		for (uint32_t x = 0; x < w.d->groups[0]; x++) {
			if (x != 0) [e memoryBarrierWithScope:MTLBarrierScopeBuffers | MTLBarrierScopeTextures];
			[e dispatchThreadgroups:MTLSizeMake(1, w.d->groups[1], w.d->groups[2]) threadsPerThreadgroup:tpg];
		}
	} else {
		[e dispatchThreadgroups:MTLSizeMake(w.d->groups[0], w.d->groups[1], w.d->groups[2]) threadsPerThreadgroup:tpg];
	}
	[e endEncoding];
	Wait(cb, p.name.c_str());
	return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
}

// ---- outputs ----

struct Obj {
	std::string           name;
	bool                  image = false, present = true;
	uint32_t              fmt = 0, w = 0, h = 0;
	std::vector<uint32_t> words;
};
using Out = std::vector<Obj>;

inline std::vector<uint32_t> Words(const void* p, size_t bytes) {
	std::vector<uint32_t> v((bytes + 3) / 4, 0);
	std::memcpy(v.data(), p, bytes);
	return v;
}

inline std::string Hex(uint64_t v) {
	char b[24];
	std::snprintf(b, sizeof b, "%llx", static_cast<unsigned long long>(v));
	return b;
}

inline Out Snapshot(Gpu& g, World& w) {
	Out o;
	for (auto& r: w.runs) o.push_back({"mem:" + Hex(r.lo), false, true, 0, 0, 0, Words(r.buf.contents, r.pages * Page)});
	for (size_t i = 0; i < w.res.size(); i++) {
		const auto& r = w.res[i];
		if (r.what == DC::BindWhat::Image && r.written && r.base != nil) {
			const auto b = ReadBack(g, r.base);
			o.push_back({"img:" + std::to_string(i), true, true, r.fmt, r.w, r.h, Words(b.data(), b.size())});
		}
		if (r.what == DC::BindWhat::Gds && r.buf != nil) o.push_back({"gds:" + std::to_string(i), false, true, 0, 0, 0, Words(r.buf.contents, r.pristine.size())});
	}
	return o;
}

// G: the game's POST state in the same shape.
// The game's POST state of every output object (`pre`: its PRE state instead, for the write-set line).
inline Out GameOut(const World& w, bool pre = false) {
	Out                                      o;
	std::vector<std::pair<uint64_t, size_t>> post;
	w.cap->PageState(w.d->seq, !pre, post);
	std::map<uint64_t, size_t> at(post.begin(), post.end());
	for (const auto& r: w.runs) {
		std::vector<uint8_t> bytes(r.pages * Page, 0);
		for (uint64_t i = 0; i < r.pages; i++) {
			const auto it = at.find(r.lo + i * Page);
			if (it != at.end() && !w.cap->pages[it->second].zero) std::memcpy(bytes.data() + i * Page, w.cap->pages[it->second].data.data(), Page);
		}
		o.push_back({"mem:" + Hex(r.lo), false, true, 0, 0, 0, Words(bytes.data(), bytes.size())});
	}
	for (size_t i = 0; i < w.res.size(); i++) {
		const auto& r = w.res[i];
		if (r.what == DC::BindWhat::Image && r.written && r.base != nil) {
			const auto* im = w.cap->FindImage(w.d->seq, static_cast<uint32_t>(i), pre ? DC::Phase::Pre : DC::Phase::Post);
			Obj         x {"img:" + std::to_string(i), true, im != nullptr, r.fmt, r.w, r.h, {}};
			if (im != nullptr) x.words = Words(im->data.data(), im->data.size());
			o.push_back(std::move(x));
		}
		if (r.what == DC::BindWhat::Gds && r.buf != nil) {
			const auto* b = w.cap->FindBlock(w.d->seq, static_cast<uint32_t>(i), pre ? DC::Phase::Pre : DC::Phase::Post);
			Obj         x {"gds:" + std::to_string(i), false, b != nullptr, 0, 0, 0, {}};
			if (b != nullptr) x.words = Words(b->data.data(), b->data.size());
			o.push_back(std::move(x));
		}
	}
	return o;
}

using Mask = std::vector<std::vector<uint8_t>>; // per object, 1 = unstable word

inline Mask Unstable(const Out& a, const Out& b, uint64_t& count) {
	Mask m(a.size());
	count = 0;
	for (size_t i = 0; i < a.size() && i < b.size(); i++) {
		m[i].assign(a[i].words.size(), 0);
		for (size_t k = 0; k < a[i].words.size() && k < b[i].words.size(); k++) {
			if (a[i].words[k] != b[i].words[k]) m[i][k] = 1, count++;
		}
	}
	return m;
}

struct Diff {
	uint64_t                   words = 0, skipped = 0, absent = 0;
	std::vector<std::string>   first;
	std::map<std::string, std::map<uint32_t, uint64_t>> cols; // image -> column (level 0, slice 0) -> differing words
	bool                       order_ok = true;               // the multiset rule held where unstable words were left out
};

// x vs y; words unstable in `m` are left out (and checked by the multiset rule with `record` bytes).
inline Diff Compare(const Out& x, const Out& y, const Mask* m, uint32_t record, size_t dump) {
	Diff d;
	for (size_t i = 0; i < x.size() && i < y.size(); i++) {
		const auto& a = x[i];
		const auto& b = y[i];
		if (!a.present || !b.present) {
			d.absent++;
			continue;
		}
		const size_t n          = std::min(a.words.size(), b.words.size());
		bool         unstable   = false;
		const uint32_t texel    = a.image ? DC::RowBytes(a.fmt, 1) : 0;
		const uint32_t row      = a.image ? DC::RowBytes(a.fmt, a.w) : 0;
		// With a record size, an object with any unstable word is compared as a whole by the multiset rule: two runs do not
		// find every word an order-dependent writer can move.
		const bool whole = record != 0 && m != nullptr && i < m->size() && std::find((*m)[i].begin(), (*m)[i].end(), 1) != (*m)[i].end();
		if (whole) unstable = true, d.skipped += n;
		for (size_t k = 0; k < n && !whole; k++) {
			if (m != nullptr && i < m->size() && k < (*m)[i].size() && (*m)[i][k] != 0) {
				unstable = true;
				d.skipped++;
				continue;
			}
			if (a.words[k] == b.words[k]) continue;
			d.words++;
			if (d.first.size() < dump) {
				char t[160];
				std::snprintf(t, sizeof t, "%s word %zu: %08x vs %08x", a.name.c_str(), k, a.words[k], b.words[k]);
				d.first.push_back(t);
			}
			if (a.image && texel != 0 && row != 0 && uint64_t {k} * 4 < uint64_t {row} * DC::Rows(a.fmt, a.h)) {
				const uint64_t byte = uint64_t {k} * 4;
				d.cols[a.name][static_cast<uint32_t>((byte % row) / texel * (DC::Rows(a.fmt, 4) == 1 ? 4 : 1))]++;
			}
		}
		if (unstable) { // multiset of records over the object
			const uint32_t rw = std::max<uint32_t>(record / 4, 1);
			auto           rec = [&](const std::vector<uint32_t>& v) {
				std::vector<std::vector<uint32_t>> r;
				for (size_t k = 0; k + rw <= v.size(); k += rw) r.emplace_back(v.begin() + k, v.begin() + k + rw);
				std::sort(r.begin(), r.end());
				return r;
			};
			if (rec(a.words) != rec(b.words)) d.order_ok = false;
		}
	}
	return d;
}

inline std::string Histogram(const std::map<uint32_t, uint64_t>& cols) { // runs of consecutive columns
	std::string s;
	for (auto it = cols.begin(); it != cols.end();) {
		auto     last = it;
		uint64_t sum  = it->second;
		for (auto j = std::next(it); j != cols.end() && j->first == last->first + 1; ++j) last = j, sum += j->second;
		s += (s.empty() ? "" : ", ") + std::string("cols ") + std::to_string(it->first) + "-" + std::to_string(last->first) + ": " + std::to_string(sum);
		it = std::next(last);
	}
	return s.empty() ? "none" : s;
}

inline std::string Describe(const Diff& d) {
	std::string s = std::to_string(d.words) + " words differ";
	if (d.skipped) s += " (" + std::to_string(d.skipped) + " unstable left out, multiset " + (d.order_ok ? "equal" : "DIFFERS") + ")";
	if (d.absent) s += " (" + std::to_string(d.absent) + " objects not in both)";
	for (const auto& [name, c]: d.cols) s += "; " + name + " " + Histogram(c);
	return s;
}

// ---- the checks ----

struct Options {
	std::string cap, a, b, tsv;
	std::set<uint64_t> kernels;
	std::set<uint32_t> seqs;
	uint32_t rounds = 200, time = 15, records = 0, dump = 4;
	bool     oracle = false, chain = false, merge = false;
	uint32_t merge_repeat = 1;
	uint32_t math   = 1;
	uint64_t max_page_bytes = 4096ull << 20;
};

struct Report {
	FILE* tsv   = nullptr;
	int   fails = 0, passes = 0, inconclusive = 0;
	void  Line(uint32_t seq, uint64_t hash, const char* check, const char* result, const std::string& detail) {
		 std::printf("  %-12s %-12s %s\n", check, result, detail.c_str());
		 if (tsv != nullptr) std::fprintf(tsv, "%u\t%016llx\t%s\t%s\t%s\n", seq, static_cast<unsigned long long>(hash), check, result, detail.c_str());
		 if (std::strcmp(result, "FAIL") == 0) fails++;
		 else if (std::strcmp(result, "PASS") == 0) passes++;
		 else if (std::strcmp(result, "INCONCLUSIVE") == 0) inconclusive++;
	}
};

struct Verdict {
	bool     fidelity = false, equivalence = true, order = true, repetition = true, budget = true, split_ran = false, b_equals_o = false;
	uint64_t a_vs_o = 0;
	double   ms_a = -1, ms_a2 = -1, ms_b = -1;
	std::map<std::string, std::map<uint32_t, uint64_t>> a_o_cols;
};

// Every check of one dispatch. B may be null. `waive_fidelity_by_oracle`: check 1 may fail when O shows A itself is wrong.
inline Verdict CheckDispatch(Gpu& g, World& w, const Prog& A, const Prog* B, const Options& o, Report& rep) {
	Verdict      v;
	const auto   seq = w.d->seq;
	const auto   h   = w.d->hash;
	Execute(g, w, A, {});
	const Out    a = Snapshot(g, w);
	Execute(g, w, A, {});
	const Out    a2 = Snapshot(g, w);
	uint64_t     unstable = 0;
	const Mask   m        = Unstable(a, a2, unstable);
	rep.Line(seq, h, "noise", "INFO", std::to_string(unstable) + " words differ between A and A'");
	// O first: it decides how check 1 reads
	Out  oo;
	Mask mo;
	bool have_o = false;
	if (o.oracle) {
		std::string why;
		if (!SplitAllowed(A.msl, why)) {
			rep.Line(seq, h, "oracle", "REFUSED", why);
		} else if (w.d->groups[0] < 2) {
			rep.Line(seq, h, "oracle", "INFO", "one group along x: O == A by construction, skipped");
		} else {
			Execute(g, w, A, {.split = true, .unbounded = true});
			oo        = Snapshot(g, w);
			Execute(g, w, A, {.split = true, .unbounded = true});
			uint64_t ou = 0;
			mo          = Unstable(oo, Snapshot(g, w), ou);
			if (ou != 0) rep.Line(seq, h, "oracle", "INFO", std::to_string(ou) + " words differ between two runs of O");
			have_o    = true;
			v.split_ran = true;
			const Diff ao = Compare(a, oo, nullptr, o.records, o.dump);
			v.a_vs_o      = ao.words;
			v.a_o_cols    = ao.cols;
			rep.Line(seq, h, "A-vs-O", ao.words == 0 ? "EQUAL" : "DIFFER", Describe(ao));
			for (const auto& s: ao.first) rep.Line(seq, h, "  first", "", s);
		}
	}
	const Out  gout = GameOut(w);
	{ // how much the game's dispatch wrote: a check that writes nothing proves little (K4: a 0.04 ms RT dispatch)
		const Diff ws = Compare(GameOut(w, true), gout, nullptr, 0, 0);
		rep.Line(seq, h, "write set", "INFO", std::to_string(ws.words) + " words differ between the game's PRE and POST" +
		                                          (ws.absent ? " (" + std::to_string(ws.absent) + " objects not in both)" : ""));
		std::string outs;
		uint32_t    blind = 0;
		for (size_t i = 0; i < w.res.size(); i++) {
			const auto& r = w.res[i];
			if (!r.written) continue;
			if (r.what == DC::BindWhat::Image) {
				const bool post = w.cap->FindImage(seq, static_cast<uint32_t>(i), DC::Phase::Post) != nullptr;
				outs += " img:" + std::to_string(i) + "(" + std::to_string(r.w) + "x" + std::to_string(r.h) + " fmt " + std::to_string(r.fmt) +
				        (post ? "" : ", NOT CAPTURED") + ")";
				blind += post ? 0 : 1;
			} else {
				outs += " bind:" + std::to_string(i);
			}
		}
		rep.Line(seq, h, "outputs", blind != 0 ? "BLIND" : "INFO",
		         (outs.empty() ? std::string(" none marked written (guest memory only)") : outs) +
		             (blind != 0 ? "; " + std::to_string(blind) + " written image(s) not captured: checks 1-4 cannot see them" : ""));
	}
	const Diff ag   = Compare(a, gout, &m, o.records, o.dump);
	v.fidelity      = ag.words == 0 && ag.order_ok;
	const bool waive = !v.fidelity && have_o && v.a_vs_o != 0;
	rep.Line(seq, h, "1 fidelity", v.fidelity ? "PASS" : waive ? "WAIVED" : "FAIL", Describe(ag) + (waive ? " (A is not the reference here: see A-vs-O)" : ""));
	for (const auto& s: ag.first) rep.Line(seq, h, "  first", "", s);
	if (have_o) {
		const Diff go = Compare(gout, oo, nullptr, o.records, o.dump);
		rep.Line(seq, h, "G-vs-O", go.words == 0 ? "EQUAL" : "DIFFER", Describe(go));
	}
	const Prog& T = B != nullptr ? *B : A; // the program checks 4-5 run
	// The reference of checks 2-4: A, or O where A itself is the cut one (O: the race-free run of the same text).
	const bool  o_ref = have_o && v.a_vs_o != 0;
	const Out&  ref   = o_ref ? oo : a;
	const Mask& rm    = o_ref ? mo : m;
	if (o_ref) rep.Line(seq, h, "reference", "INFO", "O (A differs from its race-free split run)");
	if (B != nullptr) {
		Execute(g, w, *B, {});
		const Out  b  = Snapshot(g, w);
		const Diff ba = Compare(b, ref, &rm, o.records, o.dump);
		v.equivalence = ba.words == 0;
		v.order       = ba.order_ok;
		rep.Line(seq, h, "2 equivalence", v.equivalence ? "PASS" : "FAIL", Describe(ba));
		for (const auto& s: ba.first) rep.Line(seq, h, "  first", "", s);
		rep.Line(seq, h, "3 order", unstable == 0 ? "PASS" : v.order ? "PASS" : "INCONCLUSIVE",
		         unstable == 0 ? "no unstable words" : std::to_string(unstable) + " unstable words, record multiset " + (v.order ? "equal" : "differs"));
		if (have_o) {
			const Diff bo = Compare(b, oo, nullptr, o.records, o.dump);
			v.b_equals_o  = bo.words == 0;
			rep.Line(seq, h, "B-vs-O", v.b_equals_o ? "PASS" : "FAIL", Describe(bo));
		}
	}
	// 4: repetition of T against A (stable words; multiset on the unstable ones)
	uint32_t bad = 0;
	for (uint32_t r = 0; r < o.rounds; r++) {
		Execute(g, w, T, {});
		const Diff d = Compare(Snapshot(g, w), ref, &rm, o.records, 0);
		bad += d.words != 0 || !d.order_ok;
	}
	v.repetition = bad == 0 || (B == nullptr && o_ref); // (A against O: the cut itself, reported by A-vs-O)
	rep.Line(seq, h, "4 repetition", v.repetition ? "PASS" : "FAIL",
	         std::to_string(bad) + " of " + std::to_string(o.rounds) + " runs of " + T.name + " differ from " + (o_ref ? "O" : "A") + (bad != 0 && B == nullptr && o_ref ? " (A is cut: waived)" : ""));
	// 5: budget record captured vs unbounded
	if (T.refl.loop_words != 0) {
		Execute(g, w, T, {});
		const Out  x = Snapshot(g, w);
		Execute(g, w, T, {.unbounded = true});
		const Diff d = Compare(Snapshot(g, w), x, &m, o.records, o.dump);
		v.budget     = d.words == 0 && d.order_ok;
		rep.Line(seq, h, "5 budget", v.budget ? "PASS" : "FAIL", Describe(d) + " (captured .w " + std::to_string(w.d->budget[3]) + " vs unbounded)");
	} else {
		rep.Line(seq, h, "5 budget", "PASS", "the kernel takes no dispatch budget");
	}
	// 6: timing
	double ta = 1e30, ta2 = 1e30, tb = 1e30;
	for (uint32_t r = 0; r < o.time; r++) {
		ta  = std::min(ta, Execute(g, w, A, {}));
		ta2 = std::min(ta2, Execute(g, w, A, {}));
		if (B != nullptr) tb = std::min(tb, Execute(g, w, *B, {}));
	}
	v.ms_a = ta, v.ms_a2 = ta2, v.ms_b = B != nullptr ? tb : -1;
	char t[160];
	std::snprintf(t, sizeof t, "A %.4f ms  A' %.4f ms%s", ta, ta2, B != nullptr ? ("  B " + std::to_string(tb) + " ms").c_str() : "");
	rep.Line(seq, h, "6 timing", "INFO", t);
	return v;
}

// ---- real captures ----

inline bool ReadSpirv(const std::string& path, std::vector<uint32_t>& out) {
	std::ifstream in(path, std::ios::binary);
	if (!in) return false;
	std::vector<char> b {std::istreambuf_iterator<char>(in), {}};
	out.assign(b.size() / 4, 0);
	std::memcpy(out.data(), b.data(), out.size() * 4);
	return !out.empty();
}

// FILE.spv, or the files of DIR whose name holds the kernel's 16 hex digits (`want`: words to match, else the only one).
inline std::string FindSpirv(const std::string& where, uint64_t hash, const std::vector<uint32_t>* want, std::vector<uint32_t>& out, std::string& why) {
	if (where.ends_with(".spv")) {
		if (!ReadSpirv(where, out)) return why = "cannot read " + where, "";
		return where;
	}
	char hex[20];
	std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(hash));
	std::vector<std::string> found;
	std::error_code          ec;
	for (const auto& e: std::filesystem::directory_iterator(where, ec)) {
		const auto n = e.path().filename().string();
		if (n.find(hex) != std::string::npos && n.ends_with(".spv")) found.push_back(e.path().string());
	}
	std::sort(found.begin(), found.end());
	if (found.empty()) return why = std::string("no ") + hex + " in " + where, "";
	if (want != nullptr) {
		for (const auto& f: found) {
			std::vector<uint32_t> w;
			if (ReadSpirv(f, w) && w == *want) return out = w, f;
		}
		return why = std::to_string(found.size()) + " candidates, none with the captured words", "";
	}
	if (found.size() != 1) return why = std::to_string(found.size()) + " candidates: name one FILE.spv", "";
	ReadSpirv(found[0], out);
	return found[0];
}

inline int Replay(const Options& o) {
	Gpu g;
	g.dev   = MTLCreateSystemDefaultDevice();
	if (g.dev == nil) Stop(3, "no Metal device");
	g.queue = [g.dev newCommandQueue];
	g.math  = o.math;
	DC::Capture c;
	std::string error;
	bool        partial = false;
	if (!DC::Read(o.cap, c, error, &partial)) Stop(2, error);
	std::printf("cs_replay %s: %zu modules, %zu dispatches, %zu pages, %zu images%s\n", o.cap.c_str(), c.modules.size(), c.dispatches.size(), c.pages.size(),
	            c.images.size(), partial ? " (TRUNCATED: tail lost)" : "");
	for (const auto& n: c.notes) std::printf("  note %u: %s\n", n.seq, n.text.c_str());
	Report rep;
	if (!o.tsv.empty()) rep.tsv = std::fopen(o.tsv.c_str(), "w");
	std::map<uint64_t, std::pair<Prog, Prog>> progs; // hash -> A, B
	int dispatches = 0, failed = 0;
	for (const auto& d: c.dispatches) {
		if (!o.kernels.empty() && !o.kernels.contains(d.hash)) continue;
		if (!o.seqs.empty() && !o.seqs.contains(d.seq)) continue;
		const auto* m = c.Module(d.hash);
		const auto* b = c.Bind(d.seq);
		if (m == nullptr || b == nullptr) continue;
		// A BINDLOG-only dispatch has DISPATCH + BIND but no state: no page, table, image or block record of its own.
		const auto own = [&](const auto& v) { return std::any_of(v.begin(), v.end(), [&](const auto& r) { return r.seq == d.seq; }); };
		if (!own(c.pages) && !own(c.tables) && !own(c.images) && !own(c.blocks)) continue;
		std::printf("dispatch %u: cs %016llx groups %ux%ux%u%s\n", d.seq, static_cast<unsigned long long>(d.hash), d.groups[0], d.groups[1], d.groups[2],
		            d.indirect ? " (indirect)" : "");
		dispatches++;
		if (!progs.contains(d.hash)) {
			std::vector<uint32_t> wa = m->spirv, wb;
			std::string           why;
			if (!o.a.empty()) {
				std::vector<uint32_t> fa;
				if (FindSpirv(o.a, d.hash, &m->spirv, fa, why).empty()) {
					rep.Line(d.seq, d.hash, "A", "FAIL", "--a refused: " + why + " (the capture ran other words: no proof)");
					failed++;
					continue;
				}
			}
			Prog pa = FromSpirv(g, "A", wa, m->flags), pb;
			if (o.b.starts_with("flags:")) { // the captured SPIR-V with more converter flags (a text pass, e.g. ShaderFlagVectorRows)
				pb = FromSpirv(g, "B", m->spirv, m->flags | static_cast<uint32_t>(std::strtoul(o.b.c_str() + 6, nullptr, 16)));
			} else if (!o.b.empty()) {
				const std::string f = FindSpirv(o.b, d.hash, nullptr, wb, why);
				if (f.empty()) rep.Line(d.seq, d.hash, "B", "FAIL", why);
				else pb = FromSpirv(g, "B", wb, m->flags);
			}
			progs[d.hash] = {pa, pb};
		}
		const auto& [A, B] = progs[d.hash];
		if (A.pso == nil) {
			rep.Line(d.seq, d.hash, "A", "FAIL", A.error);
			failed++;
			continue;
		}
		if (!o.b.empty() && B.pso == nil) {
			rep.Line(d.seq, d.hash, "B", "FAIL", B.error.empty() ? "no B" : B.error);
			failed++;
			continue;
		}
		World w;
		if (!BuildWorld(g, c, d, w, o.max_page_bytes)) {
			rep.Line(d.seq, d.hash, "world", "FAIL", w.why);
			failed++;
			continue;
		}
		std::vector<std::string> missing;
		(void)ArgsFor(g, w, A, &missing);
		for (const auto& n: w.notes) rep.Line(d.seq, d.hash, "world", "NOTE", n);
		for (const auto& n: missing) rep.Line(d.seq, d.hash, "world", "NOTE", "binding not captured: " + n);
		rep.Line(d.seq, d.hash, "world", "INFO", std::to_string(w.runs.size()) + " runs, " + std::to_string(w.page_bytes >> 10) + " KiB of pages, " +
		                                             std::to_string(w.res.size()) + " bindings" + (w.table != nil ? ", page table" : ""));
		const Verdict v = CheckDispatch(g, w, A, B.pso != nil ? &B : nullptr, o, rep);
		const bool    waived = !v.fidelity && v.split_ran && v.a_vs_o != 0;
		if (!(v.fidelity || waived) || !v.equivalence || !v.order || !v.repetition || !v.budget || (v.split_ran && B.pso != nil && !v.b_equals_o)) failed++;
	}
	if (rep.tsv != nullptr) std::fclose(rep.tsv);
	std::printf("cs_replay: %d dispatches, %d failed (%d checks passed, %d failed, %d inconclusive)\n", dispatches, failed, rep.passes, rep.fails, rep.inconclusive);
	return dispatches > 0 && failed == 0 ? 0 : 1;
}

// ---- --merge: a run of consecutive captured single-group dispatches as one merged dispatch (KYTY_DISPATCH_MERGE, psm_merge.h) ----
// One world for the run (the first dispatch's PRE state, the later dispatches' pages where it has none), each dispatch with its
// own argument block and push constants. S = the run dispatch by dispatch (one serial encoder, as the game encodes it),
// M = one dispatch of N groups of the ShaderFlagMergedGroups kernel with the table. Checks: S == S' (stable), M == S bit-exact
// in every round, S == G (the game's state after the run's last dispatch); timing S vs M (min GPU ms), and with
// --merge-repeat R the run repeated R times in both arms (timing only: a run as long as the frame's).

struct RunItem {
	id<MTLBuffer>         args = nil;
	uint32_t              groups[3] = {1, 1, 1};
	std::vector<uint32_t> push;
	const uint32_t*       budget = nullptr;
};

inline void UseAll(id<MTLComputeCommandEncoder> e, const World& w, const std::vector<RunItem>& items) {
	for (id<MTLResource> x in w.resident) [e useResource:x usage:MTLResourceUsageRead | MTLResourceUsageWrite];
	for (const auto& r: w.res) {
		if (r.tex != nil) [e useResource:r.tex usage:MTLResourceUsageRead | MTLResourceUsageWrite];
	}
	for (const auto& it: items) [e useResource:it.args usage:MTLResourceUsageRead];
}

inline double RunSerial(Gpu& g, const World& w, const Prog& A, const std::vector<RunItem>& items, uint32_t repeat) {
	id<MTLCommandBuffer>         cb = [g.queue commandBuffer];
	id<MTLComputeCommandEncoder> e  = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
	UseAll(e, w, items);
	[e setComputePipelineState:A.pso];
	const MTLSize tpg = MTLSizeMake(A.refl.workgroup[0], A.refl.workgroup[1], A.refl.workgroup[2]);
	for (uint32_t r = 0; r < repeat; r++) {
		for (const auto& it: items) {
			[e setBuffer:it.args offset:0 atIndex:ArgsBufferIndex];
			if (A.refl.uses_push) [e setBytes:it.push.data() length:it.push.size() * 4 atIndex:PushBufferIndex];
			if (A.refl.loop_words != 0 && it.budget != nullptr) [e setBytes:it.budget length:16 atIndex:DispatchBudgetBufferIndex];
			[e dispatchThreadgroups:MTLSizeMake(it.groups[0], it.groups[1], it.groups[2]) threadsPerThreadgroup:tpg];
		}
	}
	[e endEncoding];
	Wait(cb, "serial run");
	return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
}

// The merged groups of the run repeated `repeat` times (the sum of the dispatches' group counts).
inline uint32_t MergedGroups(const std::vector<RunItem>& items, uint32_t repeat) {
	uint64_t n = 0;
	for (const auto& it: items) n += Merge::GroupCount(it.groups);
	return static_cast<uint32_t>(n * repeat);
}

inline id<MTLBuffer> MergeTable(Gpu& g, const std::vector<RunItem>& items, uint32_t repeat) {
	const auto    dispatches = static_cast<uint32_t>(items.size() * repeat);
	const auto    cap        = std::max(dispatches, MergedGroups(items, repeat));
	id<MTLBuffer> t          = Shared(g, Merge::TableBytes(cap));
	uint32_t      entry      = 0;
	for (uint32_t i = 0; i < dispatches; i++) {
		const auto& it = items[i % items.size()];
		entry += Merge::PackDispatch(t.contents, t.gpuAddress, cap, i, entry, it.args.gpuAddress, it.push.data(), static_cast<uint32_t>(it.push.size()),
		                             it.groups);
	}
	return t;
}

inline double RunMerged(Gpu& g, const World& w, const Prog& M, const std::vector<RunItem>& items, id<MTLBuffer> table, uint32_t repeat) {
	id<MTLCommandBuffer>         cb = [g.queue commandBuffer];
	id<MTLComputeCommandEncoder> e  = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
	UseAll(e, w, items);
	[e useResource:table usage:MTLResourceUsageRead];
	[e setComputePipelineState:M.pso];
	[e setBuffer:table offset:0 atIndex:ArgsBufferIndex];
	[e dispatchThreadgroups:MTLSizeMake(MergedGroups(items, repeat), 1, 1) threadsPerThreadgroup:MTLSizeMake(M.refl.workgroup[0], M.refl.workgroup[1], M.refl.workgroup[2])];
	[e endEncoding];
	Wait(cb, "merged run");
	return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
}

inline int MergeReplay(const Options& o) {
	Gpu g;
	g.dev = MTLCreateSystemDefaultDevice();
	if (g.dev == nil) Stop(3, "no Metal device");
	g.queue = [g.dev newCommandQueue];
	g.math  = o.math;
	DC::Capture c;
	std::string error;
	bool        partial = false;
	if (!DC::Read(o.cap, c, error, &partial)) Stop(2, error);
	std::vector<const DC::DispatchRec*> ds;
	for (const auto& d: c.dispatches) {
		if (!o.kernels.empty() && !o.kernels.contains(d.hash)) continue;
		if (!o.seqs.empty() && !o.seqs.contains(d.seq)) continue;
		const auto own = [&](const auto& v) { return std::any_of(v.begin(), v.end(), [&](const auto& r) { return r.seq == d.seq; }); };
		if (c.Module(d.hash) == nullptr || c.Bind(d.seq) == nullptr || (!own(c.pages) && !own(c.tables) && !own(c.blocks))) continue;
		if (!ds.empty() && ds.front()->hash != d.hash) continue;
		if (d.indirect != 0 || Merge::GroupCount(d.groups) == 0 || Merge::GroupCount(d.groups) > Merge::MostGroups) {
			std::printf("merge: seq %u is not a direct dispatch of 1..%u groups: left out\n", d.seq, Merge::MostGroups);
			continue;
		}
		ds.push_back(&d);
	}
	if (ds.size() < 2) Stop(2, "--merge needs two captured direct dispatches of one kernel");
	bool consecutive = true;
	for (size_t k = 1; k < ds.size(); k++) consecutive &= ds[k]->index == ds[k - 1]->index + 1;
	const auto* m = c.Module(ds.front()->hash);
	Prog        A = FromSpirv(g, "A", m->spirv, m->flags);
	if (A.pso == nil) Stop(4, "A: " + A.error);
	Prog M = FromSpirv(g, "M", m->spirv, m->flags | ShaderFlagMergedGroups);
	if (M.pso == nil) Stop(4, "M (merged kernel): " + M.error);
	std::printf("merge: cs %016llx, %zu dispatches (frame dispatches %u..%u, %s), workgroup %ux%ux%u, push %d, loop budget %u\n",
	            static_cast<unsigned long long>(ds.front()->hash), ds.size(), ds.front()->index, ds.back()->index,
	            consecutive ? "consecutive" : "NOT consecutive", A.refl.workgroup[0], A.refl.workgroup[1], A.refl.workgroup[2], A.refl.uses_push ? 1 : 0,
	            A.refl.loop_words);
	World                                w;
	std::vector<const DC::DispatchRec*> rest(ds.begin() + 1, ds.end());
	if (!BuildWorld(g, c, *ds[0], w, o.max_page_bytes, &rest)) Stop(2, "world: " + w.why);
	for (const auto& n: w.notes) std::printf("  note: %s\n", n.c_str());
	std::vector<std::vector<Res>> extra(ds.size());
	std::vector<RunItem>          items(ds.size());
	for (size_t k = 0; k < ds.size(); k++) {
		const auto* bind = c.Bind(ds[k]->seq);
		if (k > 0 && !BindAll(g, c, *ds[k], *bind, w, extra[k])) Stop(2, "bindings of seq " + std::to_string(ds[k]->seq) + ": " + w.why);
		std::vector<std::string> missing;
		items[k].args = ArgsForRes(g, w, A, *bind, k == 0 ? w.res : extra[k], &missing);
		for (const auto& x: missing) std::printf("  seq %u: binding not captured: %s\n", ds[k]->seq, x.c_str());
		items[k].push = ds[k]->push;
		items[k].push.resize(std::max<size_t>(items[k].push.size(), 32), 0);
		items[k].budget = ds[k]->budget;
		std::copy_n(ds[k]->groups, 3, items[k].groups);
	}
	const auto reset = [&] {
		Reset(g, w);
		for (auto& x: extra) ResetRes(g, x);
	};
	std::printf("  world: %zu runs, %llu KiB of pages\n", w.runs.size(), static_cast<unsigned long long>(w.page_bytes >> 10));
	id<MTLBuffer> table = MergeTable(g, items, 1);
	reset();
	RunSerial(g, w, A, items, 1);
	const Out s = Snapshot(g, w);
	reset();
	RunSerial(g, w, A, items, 1);
	const Out s2 = Snapshot(g, w);
	uint64_t  unstable = 0;
	const Mask mask   = Unstable(s, s2, unstable);
	std::printf("  S vs S': %llu unstable words\n", static_cast<unsigned long long>(unstable));
	// G: the game's state after the run's last dispatch.
	World gw;
	gw.cap  = w.cap;
	gw.d    = ds.back();
	gw.runs = {};
	for (const auto& r: w.runs) gw.runs.push_back({r.lo, r.pages, nil, {}});
	const Out  game = GameOut(gw);
	const Diff fg   = Compare(s, game, &mask, o.records, o.dump);
	std::printf("  fidelity S == G: %s (%s)\n", fg.words == 0 ? "PASS" : "FAIL", Describe(fg).c_str());
	for (const auto& f: fg.first) std::printf("    %s\n", f.c_str());
	uint32_t bad_rounds = 0;
	Diff     first_bad;
	for (uint32_t round = 0; round < std::max(o.rounds, 1u); round++) {
		reset();
		RunMerged(g, w, M, items, table, 1);
		const Out  mo = Snapshot(g, w);
		const Diff d  = Compare(s, mo, nullptr, 0, o.dump); // bit-exact, no word left out
		if (d.words != 0) {
			if (bad_rounds == 0) first_bad = d;
			bad_rounds++;
		}
	}
	std::printf("  merged M == S bit-exact: %s (%u of %u rounds differ%s)\n", bad_rounds == 0 && unstable == 0 ? "PASS" : "FAIL", bad_rounds, std::max(o.rounds, 1u),
	            unstable != 0 ? "; S itself unstable" : "");
	if (bad_rounds != 0) {
		std::printf("    %s\n", Describe(first_bad).c_str());
		for (const auto& f: first_bad.first) std::printf("    %s\n", f.c_str());
	}
	for (const uint32_t repeat: {1u, o.merge_repeat}) {
		if (repeat == 0 || (repeat == o.merge_repeat && repeat == 1)) continue;
		id<MTLBuffer> t      = repeat == 1 ? table : MergeTable(g, items, repeat);
		double        best_s = 1e9, best_m = 1e9, sum_s = 0, sum_m = 0;
		const uint32_t n     = std::max(o.time, 1u);
		for (uint32_t i = 0; i < n; i++) {
			reset();
			const double a = RunSerial(g, w, A, items, repeat);
			reset();
			const double b = RunMerged(g, w, M, items, t, repeat);
			best_s = std::min(best_s, a), best_m = std::min(best_m, b), sum_s += a, sum_m += b;
		}
		std::printf("  timing x%u (%zu dispatches): serial min %.4f ms (mean %.4f), merged min %.4f ms (mean %.4f), %u rounds\n", repeat, items.size() * repeat, best_s,
		            sum_s / n, best_m, sum_m / n, n);
	}
	const bool pass = bad_rounds == 0 && unstable == 0 && fg.words == 0;
	std::printf("cs_replay --merge: %s\n", pass ? "PASS" : "FAIL");
	return pass ? 0 : 1;
}

// ---- selftest: synthetic captures and kernels (no game data) ----

namespace Self {

int g_checks = 0, g_failed = 0;
#define CSR_CHECK(c)                                                                         \
	do {                                                                                     \
		CsReplay::Self::g_checks++;                                                          \
		if (!(c)) {                                                                          \
			CsReplay::Self::g_failed++;                                                      \
			std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #c);                        \
		}                                                                                    \
	} while (0)

std::string TempFile(const char* n) {
	return (std::filesystem::temp_directory_path() / (std::string("csreplay_") + std::to_string(::getpid()) + "_" + n)).string();
}

constexpr uint32_t Images1 = 1; // a DescriptorBindingKind of images (FirstImageBinding)

Prog Handmade(Gpu& g, const std::string& name, const std::string& msl, std::vector<SlotBinding> bindings, uint32_t slots, uint32_t tg) {
	Prog p;
	p.name                = name;
	p.msl                 = msl;
	p.refl.stage          = ShaderType::Compute;
	p.refl.bindings       = std::move(bindings);
	p.refl.slot_count     = static_cast<uint16_t>(slots);
	p.refl.workgroup[0]   = tg;
	p.refl.loop_words     = 1; // takes the [[buffer(5)]] record
	Build(g, p);
	return p;
}

// (1) a chained scan along rows: each group takes a ticket for its line (record word 1), scans 64 texels, publishes its carry
// and flag, then (ticket > 0) waits for the previous segment's flag. Plain volatile polls with a loop budget (the way psm runs
// the guest's text) vs atomic polls. Input texture R32Float W x H, output R32Float storage texture.
const char* ScanCommon = R"(
#include <metal_stdlib>
using namespace metal;
struct Args { device uint* rec; texture2d<float> src; texture2d<float, access::write> dst; };
)";
const char* ScanPlain = R"(
kernel void main0(constant Args& a [[buffer(0)]], constant uint4& budget [[buffer(5)]], uint3 gid [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {
  threadgroup uint ticket; threadgroup float part[64];
  uint line = gid.y;
  volatile device uint* rec = (volatile device uint*)a.rec;
  if (l == 0) ticket = atomic_fetch_add_explicit((device atomic_uint*)&a.rec[line * 16 + 1], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint k = ticket; uint x = k * 64 + l;
  part[l] = a.src.read(uint2(x, line)).x;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (l == 0) { float s = 0; for (uint i = 0; i < 64; i++) { s += part[i]; part[i] = s; } }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float carry = 0;
  if (l == 0) {
    rec[line * 16 + 4 + k * 2 + 1] = as_type<uint>(part[63]);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    atomic_fetch_or_explicit((device atomic_uint*)&a.rec[line * 16 + 8 + k], 1u, memory_order_relaxed);
  }
  if (k > 0 && l == 0) {
    uint b = budget.w;
    bool cut = false;
    for (;;) { if (rec[line * 16 + 8 + k - 1] != 0u) break; if (b == 0u) { cut = true; break; } b--; }
    if (!cut) for (uint i = 0; i < k; i++) carry += as_type<float>(rec[line * 16 + 4 + i * 2 + 1]);
  }
  threadgroup float c; if (l == 0) c = carry;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  a.dst.write(float4(part[l] + c), uint2(x, line));
}
)";
const char* ScanAtomic = R"(
kernel void main0(constant Args& a [[buffer(0)]], constant uint4& budget [[buffer(5)]], uint3 gid [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {
  threadgroup uint ticket; threadgroup float part[64];
  uint line = gid.y;
  device atomic_uint* rec = (device atomic_uint*)a.rec;
  if (l == 0) ticket = atomic_fetch_add_explicit(&rec[line * 16 + 1], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint k = ticket; uint x = k * 64 + l;
  part[l] = a.src.read(uint2(x, line)).x;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (l == 0) { float s = 0; for (uint i = 0; i < 64; i++) { s += part[i]; part[i] = s; } }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float carry = 0;
  if (l == 0) {
    atomic_store_explicit(&rec[line * 16 + 4 + k * 2 + 1], as_type<uint>(part[63]), memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    atomic_fetch_or_explicit(&rec[line * 16 + 8 + k], 1u, memory_order_relaxed);
  }
  if (k > 0 && l == 0) {
    uint b = budget.w;
    bool cut = false;
    for (;;) { if (atomic_load_explicit(&rec[line * 16 + 8 + k - 1], memory_order_relaxed) != 0u) break; if (b == 0u) { cut = true; break; } b--; }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    if (!cut) for (uint i = 0; i < k; i++) carry += as_type<float>(atomic_load_explicit(&rec[line * 16 + 4 + i * 2 + 1], memory_order_relaxed));
  }
  threadgroup float c; if (l == 0) c = carry;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  a.dst.write(float4(part[l] + c), uint2(x, line));
}
)";

// (2) a min/max reduction into LDS (float bits as uint, values >= 0) by atomics, fenced three ways, then a plain LDS read; and
// a broken variant: no fence before the plain read and the read by another lane than the writer.
std::string Reduce(const char* fence, bool broken) {
	std::string s = R"(
#include <metal_stdlib>
using namespace metal;
struct Args { device const uint* in; device uint* out; };
kernel void main0(constant Args& a [[buffer(0)]], constant uint4& budget [[buffer(5)]], uint3 gid [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint lo, hi;
  if (l == 0) { atomic_store_explicit(&lo, 0xffffffffu, memory_order_relaxed); atomic_store_explicit(&hi, 0u, memory_order_relaxed); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint v = a.in[gid.x * 128 + l];
  atomic_fetch_min_explicit(&lo, v, memory_order_relaxed); FENCE
  atomic_fetch_max_explicit(&hi, v, memory_order_relaxed); FENCE
  )";
	s += broken ? "" : "threadgroup_barrier(mem_flags::mem_threadgroup);\n";
	s += R"(  if (l == )";
	s += broken ? "0" : "127";
	s += R"() { a.out[gid.x * 2] = atomic_load_explicit(&lo, memory_order_relaxed); a.out[gid.x * 2 + 1] = atomic_load_explicit(&hi, memory_order_relaxed); }
}
)";
	for (size_t at; (at = s.find("FENCE")) != std::string::npos;) s.replace(at, 5, fence);
	return s;
}

// (3) an order-dependent allocation: each thread takes a slot from a counter and writes {id, value} there; wrong = one
// value off by one.
std::string Alloc(bool wrong) {
	return std::string(R"(
#include <metal_stdlib>
using namespace metal;
struct Args { device atomic_uint* counter; device uint* recs; device const uint* in; };
kernel void main0(constant Args& a [[buffer(0)]], constant uint4& budget [[buffer(5)]], uint i [[thread_position_in_grid]]) {
  uint s = atomic_fetch_add_explicit(a.counter, 1u, memory_order_relaxed);
  a.recs[s * 2] = i; a.recs[s * 2 + 1] = a.in[i] )") + (wrong ? "+ (i == 77u ? 1u : 0u)" : "") + R"(;
}
)";
}

// (4) a guest pointer through the BDA page table: out[i] = *(table[(base + 4i) >> 14] + offset).
const char* Bda = R"(
#include <metal_stdlib>
using namespace metal;
struct Args { device const ulong* table; device atomic_uint* fault; device uint* out; device const uint* params; };
kernel void main0(constant Args& a [[buffer(0)]], constant uint4& budget [[buffer(5)]], uint i [[thread_position_in_grid]]) {
  ulong guest = (ulong(a.params[1]) << 32 | a.params[0]) + ulong(i) * 4ul;
  ulong e = a.table[guest >> 14];
  if (e == 0ul) { atomic_fetch_or_explicit(&a.fault[uint(guest >> 14) >> 5], 1u << (uint(guest >> 14) & 31u), memory_order_relaxed); a.out[i] = 0xdeadu; return; }
  a.out[i] = *(device const uint*)(e + (guest & 16383ul)) * 3u + 1u;
}
)";

// Writes a capture with one dispatch; pages, binds, images given.
struct Builder {
	DC::Writer w;
	uint32_t   seq = 0;
	explicit Builder(const std::string& path) { CSR_CHECK(w.Open(path)); }
	void Pages(uint64_t guest, const std::vector<uint8_t>& bytes, DC::Phase phase = DC::Phase::Pre) {
		for (uint64_t o = 0; o < bytes.size(); o += Page) {
			std::vector<uint8_t> p(Page, 0);
			std::memcpy(p.data(), bytes.data() + o, std::min<uint64_t>(Page, bytes.size() - o));
			w.Page(seq, phase, guest + o, p.data());
		}
	}
};

DC::BindEntry Buf(uint32_t element, uint64_t guest, uint64_t bytes, bool written) {
	DC::BindEntry e;
	e.kind = 0, e.element = element, e.what = DC::BindWhat::Buffer, e.guest = guest, e.bytes = bytes, e.flags = written ? DC::BindWritten : 0;
	return e;
}

DC::ModuleRec Mod(uint64_t hash, uint32_t tg) {
	DC::ModuleRec m;
	m.hash         = hash;
	m.workgroup[0] = tg;
	m.spirv        = {0x07230203u}; // (not converted: the selftest's programs are handmade)
	return m;
}

DC::DispatchRec Disp(uint32_t seq, uint64_t hash, uint32_t gx, uint32_t gy, uint32_t budget) {
	DC::DispatchRec d;
	d.seq = seq, d.hash = hash, d.groups[0] = gx, d.groups[1] = gy, d.groups[2] = 1, d.budget[3] = budget;
	return d;
}

Options Quiet(uint32_t rounds) {
	Options o;
	o.rounds = rounds;
	o.time   = 2;
	o.dump   = 2;
	return o;
}

void ScanCase(Gpu& g) {
	std::printf("selftest 1: chained scan (look-back) with plain vs atomic polls, oracle split\n");
	constexpr uint32_t W = 128, H = 64; // 2 segments of 64 a line
	const auto         path = TempFile("scan");
	{
		Builder b(path);
		b.seq = 1;
		b.w.Module(Mod(0x5ca1, 64));
		b.w.Dispatch(Disp(1, 0x5ca1, 2, H, 65536));
		DC::BindRec br;
		br.seq = 1;
		br.entries.push_back(Buf(0, 0x40000000, H * 64, true));
		DC::BindEntry s;
		s.kind = Images1, s.element = 0, s.what = DC::BindWhat::Image;
		br.entries.push_back(s);
		s.element = 1, s.flags = DC::BindWritten;
		br.entries.push_back(s);
		b.w.Bind(br);
		b.Pages(0x40000000, std::vector<uint8_t>(H * 64, 0));
		DC::ImageRec im;
		im.seq = 1, im.bind = 1, im.type = MTLTextureType2D, im.format = MTLPixelFormatR32Float, im.w = W, im.h = H, im.d = 1, im.mips = 1, im.slices = 1;
		im.usage = MTLTextureUsageShaderRead;
		std::vector<float> src(W * H);
		for (uint32_t i = 0; i < W * H; i++) src[i] = static_cast<float>((i * 7) % 13);
		im.data.resize(src.size() * 4);
		std::memcpy(im.data.data(), src.data(), im.data.size());
		b.w.Image(im);
		im.bind = 2, im.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
		std::fill(im.data.begin(), im.data.end(), 0);
		b.w.Image(im);
		// G: the exact scan (as a correct game would have stored it)
		std::vector<float> want(W * H);
		for (uint32_t y = 0; y < H; y++) {
			float s2 = 0;
			for (uint32_t x = 0; x < W; x++) want[y * W + x] = s2 += src[y * W + x];
		}
		im.phase = DC::Phase::Post;
		std::memcpy(im.data.data(), want.data(), im.data.size());
		b.w.Image(im);
		std::vector<uint8_t> recs(H * 64, 0);
		for (uint32_t y = 0; y < H; y++) {
			uint32_t* r = reinterpret_cast<uint32_t*>(recs.data() + y * 64);
			r[1]        = 2;
			float c0 = 0, c1 = 0;
			for (uint32_t x = 0; x < 64; x++) c0 += src[y * W + x], c1 += src[y * W + 64 + x];
			std::memcpy(&r[5], &c0, 4);
			std::memcpy(&r[7], &c1, 4);
			r[8] = r[9] = 1;
		}
		b.Pages(0x40000000, recs, DC::Phase::Post);
		b.w.Close();
	}
	DC::Capture c;
	std::string e;
	CSR_CHECK(DC::Read(path, c, e));
	// (both images are one binding kind: elements 0 and 1 of it)
	std::vector<SlotBinding> b2 = {{static_cast<Kind>(0), SlotClass::Buffer, 0, 1}, {static_cast<Kind>(Images1), SlotClass::Texture, 1, 2}};
	Prog A = Handmade(g, "A", std::string(ScanCommon) + ScanPlain, b2, 3, 64);
	Prog B = Handmade(g, "B", std::string(ScanCommon) + ScanAtomic, b2, 3, 64);
	CSR_CHECK(A.pso != nil);
	CSR_CHECK(B.pso != nil);
	if (A.pso == nil || B.pso == nil) {
		std::printf("  %s %s\n", A.error.c_str(), B.error.c_str());
		return;
	}
	World w;
	CSR_CHECK(BuildWorld(g, c, c.dispatches[0], w, 1ull << 30));
	Options o = Quiet(50);
	o.oracle  = true;
	Report  rep;
	const Verdict v = CheckDispatch(g, w, A, &B, o, rep);
	CSR_CHECK(v.split_ran);
	CSR_CHECK(v.b_equals_o);   // the atomic text computes the scan the guest code specifies
	CSR_CHECK(v.equivalence || v.a_vs_o != 0); // B == A unless A was cut
	if (v.a_vs_o != 0) {     // A was cut: every difference lies in segment 1 (columns 64-127)
		bool only_right = true;
		for (const auto& [name, cols]: v.a_o_cols) for (const auto& [x, n]: cols) only_right &= x >= 64;
		CSR_CHECK(only_right);
		std::printf("  A != O detected (%llu words), columns as expected\n", static_cast<unsigned long long>(v.a_vs_o));
	} else {
		std::printf("  race not reproduced on this GPU (A == O): reported, not failed\n");
	}
	// a cut forced deterministically: budget 0 = the waiter gives up at once unless the flag is already there; O (unbounded,
	// split) is exact. Here the detector must work: A with the captured budget 0 vs O.
	DC::Capture c0 = c;
	c0.dispatches[0].budget[3] = 0;
	World w0;
	CSR_CHECK(BuildWorld(g, c0, c0.dispatches[0], w0, 1ull << 30));
	Execute(g, w0, A, {.split = true, .unbounded = true});
	const Out oo = Snapshot(g, w0);
	uint32_t  cut_runs = 0;
	for (int r = 0; r < 20; r++) {
		Execute(g, w0, A, {});
		const Diff d = Compare(Snapshot(g, w0), oo, nullptr, 4, 0);
		if (d.words != 0) {
			cut_runs++;
			bool only_right = true;
			for (const auto& [name, cols]: d.cols) for (const auto& [x, n]: cols) only_right &= x >= 64;
			CSR_CHECK(only_right);
		}
	}
	std::printf("  budget 0: %u of 20 runs cut (differences in columns 64-127 only)\n", cut_runs);
	// the comparator itself: a synthetic difference lands in the right columns
	Out x = oo, y = oo;
	for (auto& ob: y) {
		if (!ob.image) continue;
		for (uint32_t row = 0; row < H; row++) ob.words[row * W + 100] ^= 1; // column 100
	}
	const Diff d = Compare(x, y, nullptr, 4, 0);
	CSR_CHECK(d.words == H);
	CSR_CHECK(!d.cols.empty() && d.cols.begin()->second.size() == 1 && d.cols.begin()->second.begin()->first == 100);
	CSR_CHECK(Histogram(d.cols.begin()->second) == "cols 100-100: " + std::to_string(H));
	std::filesystem::remove(path);
}

void ReduceCase(Gpu& g) {
	std::printf("selftest 2: LDS min/max reduction, fences workgroup / subgroup / none (coalesced), and a broken variant\n");
	constexpr uint32_t G = 64;
	const auto         path = TempFile("reduce");
	std::vector<uint8_t> in(G * 128 * 4), out(G * 8, 0);
	auto*                iv = reinterpret_cast<uint32_t*>(in.data());
	for (uint32_t i = 0; i < G * 128; i++) iv[i] = (i * 2654435761u) >> 8;
	{
		Builder b(path);
		b.seq = 1;
		b.w.Module(Mod(0x4ed, 128));
		b.w.Dispatch(Disp(1, 0x4ed, G, 1, 4096));
		DC::BindRec br;
		br.seq = 1;
		br.entries.push_back(Buf(0, 0x50000000, in.size(), false));
		br.entries.push_back(Buf(1, 0x50000000 + 2 * Page, out.size(), true));
		b.w.Bind(br);
		b.Pages(0x50000000, in);
		b.Pages(0x50000000 + 2 * Page, out);
		std::vector<uint8_t> post(G * 8, 0);
		auto*                pv = reinterpret_cast<uint32_t*>(post.data());
		for (uint32_t gx = 0; gx < G; gx++) {
			uint32_t lo = ~0u, hi = 0;
			for (uint32_t l = 0; l < 128; l++) lo = std::min(lo, iv[gx * 128 + l]), hi = std::max(hi, iv[gx * 128 + l]);
			pv[gx * 2] = lo, pv[gx * 2 + 1] = hi;
		}
		b.Pages(0x50000000 + 2 * Page, post, DC::Phase::Post);
		b.w.Close();
	}
	DC::Capture c;
	std::string e;
	CSR_CHECK(DC::Read(path, c, e));
	const std::vector<SlotBinding> binds = {{static_cast<Kind>(0), SlotClass::Buffer, 0, 2}};
	Prog A  = Handmade(g, "A", Reduce("threadgroup_barrier(mem_flags::mem_threadgroup);", false), binds, 2, 128);
	Prog B1 = Handmade(g, "B1", Reduce("simdgroup_barrier(mem_flags::mem_threadgroup);", false), binds, 2, 128);
	Prog B2 = Handmade(g, "B2", Reduce("", false), binds, 2, 128);
	Prog X  = Handmade(g, "X", Reduce("", true), binds, 2, 128);
	for (const Prog* p: {&A, &B1, &B2, &X}) {
		CSR_CHECK(p->pso != nil);
		if (p->pso == nil) {
			std::printf("  %s: %s\n", p->name.c_str(), p->error.c_str());
			return;
		}
	}
	World w;
	CSR_CHECK(BuildWorld(g, c, c.dispatches[0], w, 1ull << 30));
	Report rep;
	for (const Prog* p: {&B1, &B2}) {
		const Verdict v = CheckDispatch(g, w, A, p, Quiet(50), rep);
		CSR_CHECK(v.fidelity && v.equivalence && v.order && v.repetition && v.budget);
	}
	Execute(g, w, A, {});
	const Out a = Snapshot(g, w);
	uint32_t  bad = 0;
	for (int r = 0; r < 200; r++) {
		Execute(g, w, X, {});
		bad += Compare(Snapshot(g, w), a, nullptr, 4, 0).words != 0;
	}
	if (bad != 0) std::printf("  broken variant flagged in %u of 200 rounds\n", bad);
	else std::printf("  race not reproducible on this GPU (broken variant equal in 200 rounds): reported, not failed\n");
	std::filesystem::remove(path);
}

void AllocCase(Gpu& g) {
	std::printf("selftest 3: order-dependent allocation: unstable words, multiset rule, a wrong record\n");
	constexpr uint32_t N = 4096;
	const auto         path = TempFile("alloc");
	std::vector<uint8_t> in(N * 4), recs(N * 8, 0), counter(16, 0);
	for (uint32_t i = 0; i < N; i++) reinterpret_cast<uint32_t*>(in.data())[i] = i * 31 + 5;
	{
		Builder b(path);
		b.seq = 1;
		b.w.Module(Mod(0xa110c, 64));
		b.w.Dispatch(Disp(1, 0xa110c, N / 64, 1, 4096));
		DC::BindRec br;
		br.seq = 1;
		br.entries.push_back(Buf(0, 0x60000000, 16, true));
		br.entries.push_back(Buf(1, 0x60000000 + Page, recs.size(), true));
		br.entries.push_back(Buf(2, 0x60000000 + 4 * Page, in.size(), false));
		b.w.Bind(br);
		b.Pages(0x60000000, counter);
		b.Pages(0x60000000 + Page, recs);
		b.Pages(0x60000000 + 4 * Page, in);
		b.w.Close(); // (no POST: G = PRE; check 1 is not the point here)
	}
	DC::Capture c;
	std::string e;
	CSR_CHECK(DC::Read(path, c, e));
	const std::vector<SlotBinding> binds = {{static_cast<Kind>(0), SlotClass::Buffer, 0, 3}};
	Prog A = Handmade(g, "A", Alloc(false), binds, 3, 64);
	Prog R = Handmade(g, "R", Alloc(true), binds, 3, 64);
	CSR_CHECK(A.pso != nil && R.pso != nil);
	if (A.pso == nil || R.pso == nil) return;
	World w;
	CSR_CHECK(BuildWorld(g, c, c.dispatches[0], w, 1ull << 30));
	Execute(g, w, A, {});
	const Out a = Snapshot(g, w);
	Execute(g, w, A, {});
	const Out a2 = Snapshot(g, w);
	uint64_t   n = 0;
	const Mask m = Unstable(a, a2, n);
	std::printf("  %llu unstable words between A and A'\n", static_cast<unsigned long long>(n));
	Execute(g, w, A, {});
	const Diff same = Compare(Snapshot(g, w), a, &m, 8, 0);
	if (n != 0) {
		CSR_CHECK(same.words == 0 && same.order_ok);
	}
	Execute(g, w, R, {});
	const Diff wrong = Compare(Snapshot(g, w), a, &m, 8, 0);
	CSR_CHECK(wrong.words != 0 || !wrong.order_ok); // the off-by-one record is seen (as a word or by the multiset)
	std::filesystem::remove(path);
}

void BdaCase(Gpu& g) {
	std::printf("selftest 4: guest pointers through the page table (TABLE + pages relocated)\n");
	constexpr uint32_t N    = 8192; // 32 KiB: two pages, read through the table
	const uint64_t     base = 0x70000000;
	const auto         path = TempFile("bda");
	std::vector<uint8_t> data(N * 4), out(N * 4, 0), params(16, 0);
	for (uint32_t i = 0; i < N; i++) reinterpret_cast<uint32_t*>(data.data())[i] = i ^ 0x5a5a;
	reinterpret_cast<uint32_t*>(params.data())[0] = static_cast<uint32_t>(base);
	reinterpret_cast<uint32_t*>(params.data())[1] = static_cast<uint32_t>(base >> 32);
	{
		Builder b(path);
		b.seq = 1;
		b.w.Module(Mod(0xbda, 64));
		b.w.Dispatch(Disp(1, 0xbda, N / 64, 1, 4096));
		DC::BindRec br;
		br.seq = 1;
		DC::BindEntry t;
		t.kind = 51, t.what = DC::BindWhat::Table;
		br.entries.push_back(t);
		t.kind = 52, t.what = DC::BindWhat::Fault;
		br.entries.push_back(t);
		br.entries.push_back(Buf(0, 0x71000000, out.size(), true));
		br.entries.push_back(Buf(1, 0x72000000, 16, false));
		b.w.Bind(br);
		DC::TableRec tr;
		tr.seq     = 1;
		tr.entries = {{base, 0}, {base + Page, 0}, {0x71000000, 0}, {0x71000000 + Page, 0}, {0x72000000, 0}};
		b.w.Table(tr);
		b.Pages(base, data);
		b.Pages(0x71000000, out);
		b.Pages(0x72000000, params);
		std::vector<uint8_t> post(N * 4);
		for (uint32_t i = 0; i < N; i++) reinterpret_cast<uint32_t*>(post.data())[i] = (i ^ 0x5a5a) * 3 + 1;
		b.Pages(0x71000000, post, DC::Phase::Post);
		b.w.Close();
	}
	DC::Capture c;
	std::string e;
	CSR_CHECK(DC::Read(path, c, e));
	const std::vector<SlotBinding> binds = {{static_cast<Kind>(51), SlotClass::Buffer, 0, 1}, {static_cast<Kind>(52), SlotClass::Buffer, 1, 1},
	                                        {static_cast<Kind>(0), SlotClass::Buffer, 2, 2}};
	Prog A = Handmade(g, "A", Bda, binds, 4, 64);
	CSR_CHECK(A.pso != nil);
	if (A.pso == nil) {
		std::printf("  %s\n", A.error.c_str());
		return;
	}
	World w;
	CSR_CHECK(BuildWorld(g, c, c.dispatches[0], w, 1ull << 30));
	Report        rep;
	const Verdict v = CheckDispatch(g, w, A, nullptr, Quiet(10), rep);
	CSR_CHECK(v.fidelity); // A == G through the relocated table
	std::filesystem::remove(path);
}

// (5) KYTY_DISPATCH_MERGE: a kernel in SPIRV-Cross's form (argument buffer, push constants, group id) run as N single-group
// dispatches and as one merged dispatch of N groups (psm_merge.h MslMergeGroups + table). Each dispatch sums its own input
// times its push factor plus its group id (0 in a single-group dispatch: the merged one must not see its real group index)
// into its own output slot. Merged == serial == the CPU's sums.
const char* MergeKernel = R"(#include <metal_stdlib>
using namespace metal;
struct BufferResource { uint _m0[32]; };
struct spvDescriptorSetBuffer0 { device uint* buffers [[id(0)]][2]; };
kernel void main0(constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]], constant BufferResource& vsharp [[buffer(1)]], uint3 gl_WorkGroupID [[threadgroup_position_in_grid]], uint gl_LocalInvocationIndex [[thread_index_in_threadgroup]])
{
    threadgroup uint lds[64];
    lds[gl_LocalInvocationIndex] = spvDescriptorSet0.buffers[1][gl_LocalInvocationIndex] * vsharp._m0[0] + gl_WorkGroupID.x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gl_LocalInvocationIndex == 0u)
    {
        uint s = 0u;
        for (uint i = 0u; i < 64u; i++) s += lds[i];
        spvDescriptorSet0.buffers[0][vsharp._m0[1]] = s;
    }
}
)";

void MergeCase(Gpu& g) {
	constexpr uint32_t N = 37;
	Prog               A;
	A.name = "merge-A";
	A.msl  = MergeKernel;
	A.refl.workgroup[0] = 64;
	A.refl.uses_push    = true;
	CSR_CHECK(Build(g, A));
	Prog        M = A;
	std::string why;
	M.name = "merge-M";
	M.pso  = nil;
	CSR_CHECK(Merge::MslMergeGroups(M.msl, &why));
	CSR_CHECK(Build(g, M));
	if (A.pso == nil || M.pso == nil) {
		std::printf("merge case: %s %s\n", A.error.c_str(), M.error.c_str());
		return;
	}
	World w;
	w.resident    = [NSMutableArray array];
	id<MTLBuffer> out = Shared(g, N * 4);
	[w.resident addObject:out];
	std::vector<RunItem> items(N);
	std::vector<uint32_t> want(N, 0);
	for (uint32_t k = 0; k < N; k++) {
		id<MTLBuffer> in = Shared(g, 64 * 4);
		auto*         v  = static_cast<uint32_t*>(in.contents);
		for (uint32_t i = 0; i < 64; i++) v[i] = k * 1000 + i;
		[w.resident addObject:in];
		items[k].args = Shared(g, 16);
		const uint64_t ptrs[2] = {out.gpuAddress, in.gpuAddress};
		std::memcpy(items[k].args.contents, ptrs, 16);
		items[k].push.assign(32, 0);
		items[k].push[0] = k + 2;
		items[k].push[1] = (k * 7) % N; // its own slot, not in dispatch order
		for (uint32_t i = 0; i < 64; i++) want[(k * 7) % N] += v[i] * (k + 2);
	}
	std::memset(out.contents, 0, N * 4);
	RunSerial(g, w, A, items, 1);
	const std::vector<uint32_t> serial(static_cast<uint32_t*>(out.contents), static_cast<uint32_t*>(out.contents) + N);
	std::memset(out.contents, 0, N * 4);
	id<MTLBuffer> table = MergeTable(g, items, 1);
	RunMerged(g, w, M, items, table, 1);
	const std::vector<uint32_t> merged(static_cast<uint32_t*>(out.contents), static_cast<uint32_t*>(out.contents) + N);
	CSR_CHECK(serial == want);
	CSR_CHECK(merged == want);
	// The unrewritten kernel dispatched as N groups with one argument block reads its real group ids: the check sees it.
	std::memset(out.contents, 0, N * 4);
	RunSerial(g, w, A, {items[0]}, 1);
	id<MTLCommandBuffer>         cb = [g.queue commandBuffer];
	id<MTLComputeCommandEncoder> e  = [cb computeCommandEncoder];
	UseAll(e, w, {items[0]});
	[e setComputePipelineState:A.pso];
	[e setBuffer:items[0].args offset:0 atIndex:ArgsBufferIndex];
	[e setBytes:items[0].push.data() length:128 atIndex:PushBufferIndex];
	[e dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
	[e endEncoding];
	Wait(cb, "merge-wrong");
	CSR_CHECK(static_cast<uint32_t*>(out.contents)[0] != want[0]); // group 1 added 64 to the slot's sum
}

// (5b) wolvk5: dispatches of several groups (x, y and z) merged: each merged group reads its own dispatch's state AND the
// group id it had there (PackDispatch entries). Every group writes one slot = its dispatch's base + its id in the
// dispatch's grid; the value mixes the dispatch's input sum and the id, so a wrong entry or id shows. Merged == serial ==
// the CPU's values, and the count of merged groups is the sum of the dispatches' groups.
const char* MergeKernelGroups = R"(#include <metal_stdlib>
using namespace metal;
struct BufferResource { uint _m0[32]; };
struct spvDescriptorSetBuffer0 { device uint* buffers [[id(0)]][2]; };
kernel void main0(constant spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]], constant BufferResource& vsharp [[buffer(1)]], uint3 gl_WorkGroupID [[threadgroup_position_in_grid]], uint gl_LocalInvocationIndex [[thread_index_in_threadgroup]])
{
    threadgroup uint lds[64];
    lds[gl_LocalInvocationIndex] = spvDescriptorSet0.buffers[1][gl_LocalInvocationIndex] * vsharp._m0[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gl_LocalInvocationIndex == 0u)
    {
        uint s = 0u;
        for (uint i = 0u; i < 64u; i++) s += lds[i];
        uint slot = vsharp._m0[1] + gl_WorkGroupID.x + gl_WorkGroupID.y * vsharp._m0[2] + gl_WorkGroupID.z * vsharp._m0[2] * vsharp._m0[3];
        spvDescriptorSet0.buffers[0][slot] = s + (gl_WorkGroupID.x + 1u) * 1000000u + (gl_WorkGroupID.y + 1u) * 10000u + (gl_WorkGroupID.z + 1u) * 100u;
    }
}
)";

void MergeGroupsCase(Gpu& g) {
	constexpr uint32_t N = 23;
	const uint32_t     shapes[5][3] = {{1, 1, 1}, {3, 1, 1}, {2, 2, 1}, {16, 1, 1}, {2, 1, 3}};
	Prog               A;
	A.name = "mergeg-A";
	A.msl  = MergeKernelGroups;
	A.refl.workgroup[0] = 64;
	A.refl.uses_push    = true;
	CSR_CHECK(Build(g, A));
	Prog        M = A;
	std::string why;
	M.name = "mergeg-M";
	M.pso  = nil;
	CSR_CHECK(Merge::MslMergeGroups(M.msl, &why));
	CSR_CHECK(Build(g, M));
	if (A.pso == nil || M.pso == nil) {
		std::printf("merge groups case: %s %s\n", A.error.c_str(), M.error.c_str());
		return;
	}
	uint32_t total = 0;
	for (uint32_t k = 0; k < N; k++) total += shapes[k % 5][0] * shapes[k % 5][1] * shapes[k % 5][2];
	World w;
	w.resident        = [NSMutableArray array];
	id<MTLBuffer> out = Shared(g, total * 4);
	[w.resident addObject:out];
	std::vector<RunItem>  items(N);
	std::vector<uint32_t> want(total, 0);
	uint32_t              base = 0;
	for (uint32_t k = 0; k < N; k++) {
		const auto* sh = shapes[k % 5];
		id<MTLBuffer> in = Shared(g, 64 * 4);
		auto*         v  = static_cast<uint32_t*>(in.contents);
		uint32_t      sum = 0;
		for (uint32_t i = 0; i < 64; i++) v[i] = k * 1000 + i, sum += v[i] * (k + 2);
		[w.resident addObject:in];
		items[k].args = Shared(g, 16);
		const uint64_t ptrs[2] = {out.gpuAddress, in.gpuAddress};
		std::memcpy(items[k].args.contents, ptrs, 16);
		std::copy_n(sh, 3, items[k].groups);
		items[k].push.assign(32, 0);
		items[k].push[0] = k + 2;
		items[k].push[1] = base;
		items[k].push[2] = sh[0];
		items[k].push[3] = sh[1];
		for (uint32_t z = 0; z < sh[2]; z++)
			for (uint32_t y = 0; y < sh[1]; y++)
				for (uint32_t x = 0; x < sh[0]; x++) want[base + x + y * sh[0] + z * sh[0] * sh[1]] = sum + (x + 1) * 1000000u + (y + 1) * 10000u + (z + 1) * 100u;
		base += sh[0] * sh[1] * sh[2];
	}
	CSR_CHECK(MergedGroups(items, 1) == total);
	std::memset(out.contents, 0, total * 4);
	RunSerial(g, w, A, items, 1);
	const std::vector<uint32_t> serial(static_cast<uint32_t*>(out.contents), static_cast<uint32_t*>(out.contents) + total);
	std::memset(out.contents, 0, total * 4);
	id<MTLBuffer> table = MergeTable(g, items, 1);
	RunMerged(g, w, M, items, table, 1);
	const std::vector<uint32_t> merged(static_cast<uint32_t*>(out.contents), static_cast<uint32_t*>(out.contents) + total);
	CSR_CHECK(serial == want);
	CSR_CHECK(merged == want);
	// A table whose entries all say group (0,0,0) (K2's single-group form for multi-group dispatches) must fail the check.
	std::memset(out.contents, 0, total * 4);
	auto* t8 = static_cast<uint8_t*>(table.contents);
	for (uint32_t e = 0; e < total; e++) std::memset(t8 + uint64_t {e} * Merge::EntryBytes + 16, 0, 16);
	RunMerged(g, w, M, items, table, 1);
	const std::vector<uint32_t> zeroed(static_cast<uint32_t*>(out.contents), static_cast<uint32_t*>(out.contents) + total);
	CSR_CHECK(zeroed != want);
}

} // namespace Self

inline int Selftest() {
	Gpu g;
	g.dev = MTLCreateSystemDefaultDevice();
	if (g.dev == nil) {
		std::printf("selftest: no Metal device (skipped)\n");
		return 0;
	}
	g.queue = [g.dev newCommandQueue];
	Self::ScanCase(g);
	Self::ReduceCase(g);
	Self::AllocCase(g);
	Self::BdaCase(g);
	Self::MergeCase(g);
	Self::MergeGroupsCase(g);
	std::printf("cs_replay selftest: %d checks, %d failed\n", Self::g_checks, Self::g_failed);
	return Self::g_failed == 0 ? 0 : 1;
}

inline std::set<uint64_t> Hashes(const char* s) {
	std::set<uint64_t> out;
	for (const auto& [h, n]: DC::ParseKernels(s, 1)) out.insert(h);
	return out;
}


// ---- --chain: may consecutive captured dispatches of one kernel be merged? (K2 phase a, wolverine-kernels 2026-12-19) ----
// Per captured dispatch: its write set (words that differ between its PRE and POST page state; pages missing from PRE are
// counted, not compared). Per pair: write-after-write overlap. Per dispatch j after the first: j replayed with every word the
// earlier captured dispatches wrote put back to its value before the first one; j's own writes compared with the game's. Equal =
// j neither reads nor needs its predecessors' results on this data (merge-safe as far as this capture can tell); different =
// a chain (j reads what an earlier dispatch wrote).
inline int Chain(const Options& o) {
	Gpu g;
	g.dev = MTLCreateSystemDefaultDevice();
	if (g.dev == nil) Stop(3, "no Metal device");
	g.queue = [g.dev newCommandQueue];
	g.math  = o.math;
	DC::Capture c;
	std::string error;
	bool        partial = false;
	if (!DC::Read(o.cap, c, error, &partial)) Stop(2, error);
	std::vector<const DC::DispatchRec*> ds;
	for (const auto& d: c.dispatches) {
		if (!o.kernels.empty() && !o.kernels.contains(d.hash)) continue;
		if (!o.seqs.empty() && !o.seqs.contains(d.seq)) continue;
		const auto own = [&](const auto& v) { return std::any_of(v.begin(), v.end(), [&](const auto& r) { return r.seq == d.seq; }); };
		if (c.Module(d.hash) == nullptr || c.Bind(d.seq) == nullptr || (!own(c.pages) && !own(c.tables))) continue;
		if (!ds.empty() && ds.front()->hash != d.hash) continue;
		ds.push_back(&d);
	}
	if (ds.size() < 2) Stop(2, "--chain needs two captured dispatches of one kernel");
	const auto word = [&](const std::vector<std::pair<uint64_t, size_t>>& st, std::map<uint64_t, size_t>& at) {
		at.clear();
		for (const auto& [g2, i]: st) at[g2] = i;
	};
	const auto value = [&](const std::map<uint64_t, size_t>& at, uint64_t addr, bool& known) -> uint32_t {
		const auto it = at.find(addr & ~uint64_t {Page - 1});
		known         = it != at.end();
		if (!known || c.pages[it->second].zero) return 0;
		uint32_t v;
		std::memcpy(&v, c.pages[it->second].data.data() + (addr & (Page - 1)), 4);
		return v;
	};
	std::map<uint64_t, size_t>                 first_pre;
	std::vector<std::pair<uint64_t, size_t>>    st;
	c.PageState(ds.front()->seq, false, st);
	word(st, first_pre);
	std::vector<std::map<uint64_t, uint32_t>> writes(ds.size()); // addr -> post value
	for (size_t k = 0; k < ds.size(); k++) {
		std::map<uint64_t, size_t> pre, post;
		c.PageState(ds[k]->seq, false, st);
		word(st, pre);
		c.PageState(ds[k]->seq, true, st);
		word(st, post);
		uint64_t unknown = 0;
		for (const auto& [pg, i]: post) {
			const auto it = pre.find(pg);
			if (it != pre.end() && it->second == i) continue;
			if (it == pre.end()) {
				unknown++;
				continue;
			}
			const auto& a = c.pages[it->second];
			const auto& b = c.pages[i];
			for (uint32_t off = 0; off < Page; off += 4) {
				uint32_t va = 0, vb = 0;
				if (!a.zero) std::memcpy(&va, a.data.data() + off, 4);
				if (!b.zero) std::memcpy(&vb, b.data.data() + off, 4);
				if (va != vb) writes[k][pg + off] = vb;
			}
		}
		std::string ranges;
		int         shown = 0;
		for (auto it = writes[k].begin(); it != writes[k].end() && shown < 6;) {
			uint64_t lo = it->first, hi = lo + 4;
			auto     j  = std::next(it);
			while (j != writes[k].end() && j->first == hi) hi += 4, ++j;
			ranges += " " + Hex(lo) + "+" + std::to_string(hi - lo);
			shown++;
			it = j;
		}
		std::printf("chain seq %u (frame dispatch %u): %zu words written%s%s\n", ds[k]->seq, ds[k]->index, writes[k].size(), ranges.c_str(),
		            unknown != 0 ? (", " + std::to_string(unknown) + " post pages not in PRE (not compared)").c_str() : "");
	}
	for (size_t i = 0; i < ds.size(); i++) {
		for (size_t j = i + 1; j < ds.size(); j++) {
			size_t waw = 0;
			for (const auto& [a, v]: writes[j]) waw += writes[i].contains(a);
			if (waw != 0) std::printf("chain WAW seq %u -> %u: %zu words written by both\n", ds[i]->seq, ds[j]->seq, waw);
		}
	}
	const auto* m = c.Module(ds.front()->hash);
	Prog        A = FromSpirv(g, "A", m->spirv, m->flags);
	if (A.pso == nil) Stop(4, A.error);
	int dependent = 0, independent = 0;
	for (size_t j = 1; j < ds.size(); j++) {
		World w;
		if (!BuildWorld(g, c, *ds[j], w, o.max_page_bytes)) {
			std::printf("chain seq %u: world FAIL %s\n", ds[j]->seq, w.why.c_str());
			continue;
		}
		uint64_t reverted = 0, outside = 0;
		for (size_t i = 0; i < j; i++) {
			for (const auto& [addr, v]: writes[i]) {
				bool           known = false;
				const uint32_t before = value(first_pre, addr, known);
				bool           done   = false;
				for (auto& r: w.runs) {
					if (addr >= r.lo && addr + 4 <= r.lo + r.pages * Page) {
						std::memcpy(r.pristine.data() + (addr - r.lo), &before, 4);
						done = true;
						break;
					}
				}
				reverted += done;
				outside += !done;
			}
		}
		for (int round = 0; round < 2; round++) {
			Execute(g, w, A, {});
			uint64_t differ = 0, total = 0;
			for (const auto& [addr, want]: writes[j]) {
				for (const auto& r: w.runs) {
					if (addr >= r.lo && addr + 4 <= r.lo + r.pages * Page) {
						uint32_t got;
						std::memcpy(&got, static_cast<const uint8_t*>(r.buf.contents) + (addr - r.lo), 4);
						differ += got != want;
						total++;
						break;
					}
				}
			}
			if (round == 1) {
				std::printf("chain seq %u: %llu predecessor-written words put back (%llu outside the world); %llu of %llu own words differ from the game -> %s\n",
				            ds[j]->seq, static_cast<unsigned long long>(reverted), static_cast<unsigned long long>(outside), static_cast<unsigned long long>(differ),
				            static_cast<unsigned long long>(total), differ == 0 ? "INDEPENDENT" : "DEPENDS on an earlier dispatch");
				(differ == 0 ? independent : dependent)++;
			}
		}
	}
	std::printf("cs_replay --chain: %zu dispatches, %d independent, %d dependent of their predecessors\n", ds.size(), independent, dependent);
	return 0;
}

inline int Main(int argc, char** argv) {
	Options o;
	bool    self = false;
	for (int i = 1; i < argc; i++) {
		const std::string a    = argv[i];
		const char*       next = i + 1 < argc ? argv[i + 1] : "";
		if (a == "--selftest") self = true;
		else if (a == "--cap") o.cap = next, i++;
		else if (a == "--chain") o.chain = true;
		else if (a == "--merge") o.merge = true;
		else if (a == "--merge-repeat") o.merge_repeat = static_cast<uint32_t>(std::max(1, std::atoi(next))), i++;
		else if (a == "--a") o.a = next, i++;
		else if (a == "--b") o.b = next, i++;
		else if (a == "--kernels") o.kernels = Hashes(next), i++;
		else if (a == "--seq") {
			for (const auto s: DC::ParsePresents(next)) o.seqs.insert(static_cast<uint32_t>(s));
			i++;
		} else if (a == "--rounds") o.rounds = static_cast<uint32_t>(std::atoi(next)), i++;
		else if (a == "--time") o.time = static_cast<uint32_t>(std::atoi(next)), i++;
		else if (a == "--records") o.records = static_cast<uint32_t>(std::max(4, std::atoi(next))), i++;
		else if (a == "--dump") o.dump = static_cast<uint32_t>(std::atoi(next)), i++;
		else if (a == "--oracle") o.oracle = std::strcmp(next, "split") == 0, i++;
		else if (a == "--tsv") o.tsv = next, i++;
		else if (a == "--max-pages-mb") o.max_page_bytes = static_cast<uint64_t>(std::atoll(next)) << 20, i++;
		else if (a == "--math") o.math = static_cast<uint32_t>(std::clamp(std::atoi(next), 0, 2)), i++;
		else {
			std::printf("unknown option %s\n", a.c_str());
			return 2;
		}
	}
	if (self) return Selftest();
	if (o.cap.empty()) {
		std::printf("cs_replay --cap F.dispcap [--a DIR|F.spv] [--b DIR|F.spv] [--kernels h,h] [--seq n,n] [--rounds N] [--time N] [--oracle split] [--tsv F]\n"
		            "cs_replay --selftest\n");
		return 2;
	}
	return o.merge ? MergeReplay(o) : o.chain ? Chain(o) : Replay(o);
}

} // namespace CsReplay

#ifndef CS_REPLAY_NO_MAIN
int main(int argc, char** argv) {
	@autoreleasepool {
		return CsReplay::Main(argc, argv);
	}
}
#endif
