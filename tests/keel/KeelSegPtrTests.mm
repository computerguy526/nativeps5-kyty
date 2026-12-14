// SPDX-License-Identifier: GPL-2.0-only
// psm segment pointers (psm_segptr.cpp): the rewritten get_bda_pointer returns the page table's answer for every address
// (page ends, segment ends, unmapped, above 2^40) for K = 1, 2, 4; an empty block equals today's text; text without the
// function is left alone. Runs the kernels on the GPU against a CPU model. Synthetic data only.
#import <Metal/Metal.h>
#include "check.h"
#include "graphics/psm/psm_segptr.h"

#include <random>
#include <string>
#include <vector>

using namespace Libs::Graphics::Psm;

static const char* kHead =
    "#include <metal_stdlib>\nusing namespace metal;\n"
    "struct T\n{\n    ulong _m0[1];\n};\nstruct F\n{\n    uint _m0[1];\n};\n"
    "struct Set\n{\n    device T* bda_pagetable [[id(0)]];\n    device F* fault_buffer [[id(1)]];\n};\n"
    "static inline ulong get_bda_pointer(ulong a, device T& t, device F& f)\n{\n"
    "    const bool in_table = (a >> 14ul) < 67108864ul;\n"
    "    const ulong p = in_table ? t._m0[a >> 14ul] : 0ul;\n"
    "    if (p == 0ul && in_table) atomic_fetch_or_explicit((device atomic_uint*)&f._m0[a >> 19ul], 1u << (uint(a >> 14ul) & 31u), memory_order_relaxed);\n"
    "    return p == 0ul ? 0ul : p + (a & 16383ul);\n}\n"
    "kernel void main0(constant Set& spvDescriptorSet0 [[buffer(0)]], device const ulong* addrs [[buffer(1)]], device ulong* out [[buffer(2)]], uint id [[thread_position_in_grid]])\n{\n"
    "    out[id] = get_bda_pointer(addrs[id], (*spvDescriptorSet0.bda_pagetable), (*spvDescriptorSet0.fault_buffer));\n}\n";

struct Seg { uint64_t lo, span, gpu; };

int main() {
	@autoreleasepool {
		// text-only checks
		{
			std::string t = kHead;
			CHECK(MslSegmentPointers(t, 2));
			CHECK(t.find("psm_ptr_table(ulong a, device T& t, device F& f)") != std::string::npos);
			CHECK(t.find("static inline __attribute__((always_inline)) ulong get_bda_pointer(ulong a, device T& t, device F& f)") != std::string::npos);
			CHECK(t.find("psm_d1") != std::string::npos && t.find("psm_d2") == std::string::npos);
			CHECK(t.find("67108864ul + 3ul") != std::string::npos);
			std::string none = "kernel void main0() {}\n", copy = none;
			CHECK(!MslSegmentPointers(none, 2) && none == copy);
			std::string twice = kHead;
			MslSegmentPointers(twice, 1);
			std::string again = twice;
			CHECK(!MslSegmentPointers(again, 1) && again == twice); // already rewritten: refused, unchanged
			std::string k0 = kHead;
			CHECK(!MslSegmentPointers(k0, 0) && !MslSegmentPointers(k0, SegmentMax + 1));
			std::string norange = kHead; // a table version without the range test: refused
			norange.replace(norange.find("67108864ul"), 10, "1ul");
			CHECK(!MslSegmentPointers(norange, 1));
			std::string odd = kHead; // a signature that is not (ulong, table, fault)
			odd.replace(odd.find("ulong a, device T& t, device F& f"), 31, "ulong a, device T& t");
			CHECK(!MslSegmentPointers(odd, 1));
		}
		id<MTLDevice> d = MTLCreateSystemDefaultDevice();
		if (!d) { std::printf("no Metal device: GPU part skipped\n"); return Finish("KeelSegPtr"); }
		id<MTLCommandQueue> q = [d newCommandQueue];
		const uint64_t Pages = 4096;
		// Table: guest page i (i = 1..Pages-2, except holes) -> GPU address base + i * 16 KiB * 3 (not affine overall),
		// but segments cover runs where the difference is constant.
		std::vector<uint64_t> table(Pages + 8, 0);
		const uint64_t        gbase = 0x100000000ull;
		std::vector<Seg>      segs;
		auto gpu_of = [&](uint64_t page) { return gbase + (page < 1000 ? page * 16384 : page * 16384 + 0x40000000ull + (page / 500) * 0x10000000ull); };
		for (uint64_t i = 1; i + 1 < Pages; i++) if (i % 97 != 0) table[i] = gpu_of(i);
		// segments: [pages 2..500) and [pages 600..900) (one difference each, no hole inside: i % 97 holes avoided by shrinking)
		auto seg_pages = [&](uint64_t a, uint64_t b) { // [a, b) with no holes
			for (uint64_t i = a; i < b; i++) if (i % 97 == 0) return false;
			return true;
		};
		(void)seg_pages;
		segs.push_back({98ull * 16384, 96ull * 16384, gpu_of(98)});   // pages 98..193
		segs.push_back({195ull * 16384, 100ull * 16384, gpu_of(195)}); // pages 195..294
		segs.push_back({295ull * 16384, 200ull * 16384, gpu_of(295)}); // pages 295..494 (97*4=388 is a hole: page 388 -> 0)
		segs.pop_back();
		segs.push_back({389ull * 16384, 96ull * 16384, gpu_of(389)});  // pages 389..484
		segs.push_back({1200ull * 16384, 500ull * 16384, gpu_of(1200)}); // beyond the page-1000 knee: different offset formula
		// make the table agree with every segment (a segment is a promise about the table)
		for (const auto& s: segs) for (uint64_t pg = s.lo / 16384; pg < (s.lo + s.span) / 16384; pg++) table[pg] = s.gpu + (pg * 16384 - s.lo);
		std::mt19937_64 rng(5);
		std::vector<uint64_t> addrs;
		for (const auto& s: segs) {
			for (uint64_t o: {0ull, 4ull, 8ull, 16380ull, 16384ull, s.span - 8, s.span - 4, s.span - 1, s.span, s.span + 4}) addrs.push_back(s.lo + o);
			addrs.push_back(s.lo - 4);
			addrs.push_back(s.lo - 1);
		}
		for (int i = 0; i < 20000; i++) addrs.push_back((rng() % (Pages * 16384)) & ~3ull);
		addrs.push_back(1ull << 40);
		addrs.push_back((1ull << 40) + 4096);
		addrs.push_back(0);
		addrs.push_back(0xfffffffff0ull);
		const uint32_t N = static_cast<uint32_t>(addrs.size());

		const uint64_t TableBytes = (SegmentBlockIndex + SegmentMax * SegmentWords) * 8;
		id<MTLBuffer> tbuf = [d newBufferWithLength:TableBytes options:MTLResourceStorageModeShared];
		id<MTLBuffer> fbuf = [d newBufferWithLength:(1ull << 21) options:MTLResourceStorageModeShared];
		id<MTLBuffer> in   = [d newBufferWithBytes:addrs.data() length:N * 8 options:MTLResourceStorageModeShared];
		id<MTLBuffer> out  = [d newBufferWithLength:N * 8 options:MTLResourceStorageModeShared];
		auto* t = static_cast<uint64_t*>(tbuf.contents);
		for (uint64_t i = 0; i < table.size(); i++) t[i] = table[i];
		struct Args { uint64_t table, fault; } args {tbuf.gpuAddress, fbuf.gpuAddress};
		id<MTLBuffer> argbuf = [d newBufferWithBytes:&args length:sizeof args options:MTLResourceStorageModeShared];

		auto run = [&](const std::string& text, std::vector<uint64_t>& result) {
			NSError* err = nil;
			id<MTLLibrary> lib = [d newLibraryWithSource:@(text.c_str()) options:nil error:&err];
			CHECK(lib != nil);
			if (!lib) { if (err) std::printf("%s\n", err.localizedDescription.UTF8String); return false; }
			id<MTLComputePipelineState> pso = [d newComputePipelineStateWithFunction:[lib newFunctionWithName:@"main0"] error:&err];
			CHECK(pso != nil);
			if (!pso) return false;
			id<MTLCommandBuffer> cb = [q commandBuffer];
			id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
			[e setComputePipelineState:pso];
			[e setBuffer:argbuf offset:0 atIndex:0];
			[e setBuffer:in offset:0 atIndex:1];
			[e setBuffer:out offset:0 atIndex:2];
			[e useResource:tbuf usage:MTLResourceUsageRead];
			[e useResource:fbuf usage:MTLResourceUsageRead | MTLResourceUsageWrite];
			[e dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
			[e endEncoding];
			[cb commit];
			[cb waitUntilCompleted];
			CHECK(cb.error == nil);
			const auto* o = static_cast<const uint64_t*>(out.contents);
			result.assign(o, o + N);
			return true;
		};
		// the CPU model of today's text
		std::vector<uint64_t> model(N);
		for (uint32_t i = 0; i < N; i++) {
			const uint64_t a = addrs[i], pg = a >> 14;
			const uint64_t p = pg < table.size() ? table[pg] : 0; // (the GPU reads out of range as 0 in this buffer: zero)
			model[i] = p == 0 ? 0 : p + (a & 16383);
		}
		std::vector<uint64_t> base;
		CHECK(run(kHead, base));
		// addresses above the table's tested part read zeros in the buffer: same as the model
		CHECK(base == model);
		for (uint32_t K: {1u, 2u, 4u}) {
			// block: the first K segments in the table buffer, the rest unused
			for (uint32_t k = 0; k < SegmentMax; k++) {
				const bool use = k < K && k < segs.size();
				t[SegmentBlockIndex + k * SegmentWords + 0] = use ? segs[k].lo : 0;
				t[SegmentBlockIndex + k * SegmentWords + 1] = use ? segs[k].span : 0;
				t[SegmentBlockIndex + k * SegmentWords + 2] = use ? segs[k].gpu : 0;
			}
			std::string text = kHead;
			CHECK(MslSegmentPointers(text, K));
			std::vector<uint64_t> got;
			CHECK(run(text, got));
			if (got.size() != N) { std::fflush(stdout); continue; }
			uint32_t bad = 0;
			for (uint32_t i = 0; i < N; i++) bad += got[i] != model[i];
			if (bad) std::printf("K=%u: %u of %u differ\n", K, bad, N);
			CHECK_EQ(bad, 0u);
		}
		// an empty block is today's text's answer
		for (uint32_t k = 0; k < SegmentMax * SegmentWords; k++) t[SegmentBlockIndex + k] = 0;
		std::string text = kHead;
		CHECK(MslSegmentPointers(text, 4));
		std::vector<uint64_t> empty;
		CHECK(run(text, empty));
		CHECK(empty == model);
	}
	return Finish("KeelSegPtr");
}
