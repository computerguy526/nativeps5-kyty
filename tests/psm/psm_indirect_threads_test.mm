// NPS5_PSM_INDIRECT_THREADS (psm_indirect_threads.h): thread-count indirect dispatches converted on the GPU.
// 1. The CPU twin (ThreadsToGroups) against a 64-bit reference, edges and random counts.
// 2. The guard kernel's text (GuardThreadsSource) on this Mac's GPU: its record (groups, budget, thread copy) equals the CPU
//    twin + DispatchPlausible + DispatchLoopBudget for synthetic counts, including refused ones.
// 3. End to end: the record drives dispatchThreadgroupsWithIndirectBuffer, and a program that reads the thread counts
//    through the device address IndirectThreadsShaderData names (as the KYTY_INDIRECT_THREADS_GPU codegen does) runs
//    exactly threads.x * threads.y * threads.z bounded lanes. Negative control: a program bounded by groups x size (no
//    thread copy) runs more lanes than asked whenever a count is not a multiple of the size.
#include "graphics/psm/psm_compute.h"
#include "psm_test.h"

#import <Metal/Metal.h>

#include <algorithm>
#include <random>
#include <vector>

using namespace Libs::Graphics::Psm::Compute;

namespace {

void RefGroups(const uint32_t t[3], const uint32_t s[3], uint32_t g[3]) {
	for (int a = 0; a < 3; a++) {
		const uint64_t each = s[a] == 0 ? 1 : s[a];
		g[a]                = static_cast<uint32_t>((uint64_t {t[a]} + each - 1) / each);
	}
}

id<MTLDevice> Dev() {
	static id<MTLDevice> d = MTLCreateSystemDefaultDevice();
	return d;
}

id<MTLComputePipelineState> Build(const char* source, NSString* function) {
	NSError* error = nil;
	id<MTLLibrary> lib = [Dev() newLibraryWithSource:@(source) options:nil error:&error];
	if (lib == nil) {
		std::fprintf(stderr, "compile: %s\n", error.localizedDescription.UTF8String);
		return nil;
	}
	return [Dev() newComputePipelineStateWithFunction:[lib newFunctionWithName:function] error:&error];
}

struct Case {
	uint32_t threads[3];
	uint32_t size[3];
	uint32_t words;
};

} // namespace

PSM_TEST(cpu_twin) {
	std::mt19937 rng(7);
	uint64_t     checked = 0;
	const uint32_t edges[] = {0u, 1u, 2u, 63u, 64u, 65u, 1000u, 0x7fffffffu, 0xfffffffeu, 0xffffffffu};
	for (uint32_t t: edges) {
		for (uint32_t s: {0u, 1u, 2u, 3u, 8u, 64u, 256u, 1024u}) {
			const uint32_t th[3] = {t, t, t}, sz[3] = {s, s, s};
			uint32_t       g[3], r[3];
			ThreadsToGroups(th, sz, g);
			RefGroups(th, sz, r);
			for (int a = 0; a < 3; a++) {
				PSM_CHECK(g[a] == r[a]);
				checked++;
			}
		}
	}
	for (int i = 0; i < 100000; i++) {
		const uint32_t th[3] = {rng(), rng() % 5000, rng() % 3};
		const uint32_t sz[3] = {1u + rng() % 1024, rng() % 17, 1u + rng() % 4};
		uint32_t       g[3], r[3];
		ThreadsToGroups(th, sz, g);
		RefGroups(th, sz, r);
		for (int a = 0; a < 3; a++) {
			PSM_CHECK(g[a] == r[a]);
			checked++;
		}
	}
	uint32_t sd[3];
	IndirectThreadsShaderData(0x1234'5678'9abc'0000ull, sd);
	PSM_CHECK(sd[0] == 0x9abc0010u && sd[1] == 0x12345678u && sd[2] == 0u);
	std::printf("cpu twin: %llu axes checked\n", static_cast<unsigned long long>(checked));
}

PSM_TEST(guard_kernel_matches_twin) {
	if (Dev() == nil) {
		std::printf("no Metal device\n");
		return;
	}
	auto guard = Build(GuardThreadsSource, @"psm_guard_threads");
	PSM_CHECK(guard != nil);
	if (guard == nil) return;
	std::mt19937      rng(11);
	std::vector<Case> cases = {{{0, 1, 1}, {64, 1, 1}, 0},          {{1, 1, 1}, {64, 1, 1}, 0},
	                           {{1920, 1080, 1}, {8, 8, 1}, 40},    {{65, 3, 1}, {64, 2, 1}, 0},
	                           {{0xffffffffu, 1, 1}, {64, 1, 1}, 0}, // 2^26 groups: refused
	                           {{1u << 28, 1, 1}, {64, 1, 1}, 0},   // 2^22 groups of 64 = 2^28 threads: allowed
	                           {{(1u << 28) + 1, 1, 1}, {64, 1, 1}, 0}};
	for (int i = 0; i < 2000; i++) {
		Case c {{rng() % 100000, rng() % 300, 1u + rng() % 3}, {1u + rng() % 256, 1u + rng() % 8, 1}, (rng() % 2) ? 0u : 1u + rng() % 200};
		if (i % 50 == 0) c.threads[0] = rng(); // some refused ones
		cases.push_back(c);
	}
	const size_t n   = cases.size();
	id<MTLBuffer> src  = [Dev() newBufferWithLength:16 * n options:MTLResourceStorageModeShared];
	id<MTLBuffer> rec  = [Dev() newBufferWithLength:IndirectThreadsRecordBytes * n options:MTLResourceStorageModeShared];
	id<MTLBuffer> hits = [Dev() newBufferWithLength:8 options:MTLResourceStorageModeShared];
	std::memset(hits.contents, 0, 8);
	id<MTLCommandQueue>          q  = [Dev() newCommandQueue];
	id<MTLCommandBuffer>         cb = [q commandBuffer];
	id<MTLComputeCommandEncoder> e  = [cb computeCommandEncoder];
	std::vector<GuardThreadsLimits> lim(n);
	for (size_t i = 0; i < n; i++) {
		auto* s = static_cast<uint32_t*>(src.contents) + 4 * i;
		std::copy_n(cases[i].threads, 3, s);
		const uint64_t tpg = uint64_t {cases[i].size[0]} * cases[i].size[1] * cases[i].size[2];
		lim[i] = {DefaultMaxGroups, cases[i].words, std::min(DefaultMaxThreads / tpg, DefaultMaxTotalGroups), DefaultDispatchWork,
		          static_cast<uint32_t>(tpg), 0, {cases[i].size[0], cases[i].size[1], cases[i].size[2]}, 0};
		[e setComputePipelineState:guard];
		[e setBuffer:src offset:16 * i atIndex:0];
		[e setBuffer:rec offset:IndirectThreadsRecordBytes * i atIndex:1];
		[e setBytes:&lim[i] length:sizeof(GuardThreadsLimits) atIndex:2];
		[e setBuffer:hits offset:0 atIndex:3];
		[e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
	}
	[e endEncoding];
	[cb commit];
	[cb waitUntilCompleted];
	PSM_CHECK(cb.status == MTLCommandBufferStatusCompleted);
	uint32_t refused = 0, wrong = 0;
	for (size_t i = 0; i < n; i++) {
		const auto* d = static_cast<const uint32_t*>(rec.contents) + 8 * i;
		uint32_t    g[3];
		ThreadsToGroups(cases[i].threads, cases[i].size, g);
		const bool ok = DispatchPlausible(g, lim[i].tpg, DefaultMaxGroups, lim[i].total, UINT64_MAX);
		if (!ok) {
			g[0] = g[1] = g[2] = 0;
			refused++;
		}
		const uint32_t budget = cases[i].words == 0 ? UnboundedLoops
		                                            : DispatchLoopBudget(uint64_t {g[0]} * g[1] * g[2], lim[i].tpg, cases[i].words, DefaultDispatchWork);
		const bool same = d[0] == g[0] && d[1] == g[1] && d[2] == g[2] && d[3] == budget && d[4] == cases[i].threads[0] &&
		                  d[5] == cases[i].threads[1] && d[6] == cases[i].threads[2];
		if (!same && wrong++ < 5) {
			std::fprintf(stderr, "case %zu: gpu %u %u %u b%u t %u %u %u, cpu %u %u %u b%u\n", i, d[0], d[1], d[2], d[3], d[4], d[5], d[6], g[0],
			             g[1], g[2], budget);
		}
	}
	PSM_CHECK(wrong == 0);
	PSM_CHECK(refused >= 2);
	PSM_CHECK(static_cast<const uint32_t*>(hits.contents)[0] == refused);
	std::printf("guard kernel: %zu cases, %u refused, %u wrong\n", n, refused, wrong);
}

// The program side: lanes bounded by the thread counts it reads through the record's device address (shader data dwords),
// or (negative control) by nothing but the groups.
static const char* kUse =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void use_threads(constant uint* sd [[buffer(0)]], device atomic_uint* ran [[buffer(1)]],\n"
    "                        uint3 id [[thread_position_in_grid]]) {\n"
    "  ulong a = ulong(sd[0]) | (ulong(sd[1]) << 32);\n"
    "  const device uint* t = reinterpret_cast<const device uint*>(a);\n"
    "  if (id.x >= t[0] || id.y >= t[1] || id.z >= t[2]) return;\n"
    "  atomic_fetch_add_explicit(ran, 1u, memory_order_relaxed);\n"
    "}\n"
    "kernel void use_groups(constant uint* sd [[buffer(0)]], device atomic_uint* ran [[buffer(1)]],\n"
    "                       uint3 id [[thread_position_in_grid]]) {\n"
    "  atomic_fetch_add_explicit(ran, 1u, memory_order_relaxed);\n"
    "}\n";

PSM_TEST(end_to_end_device_address) {
	if (Dev() == nil) {
		std::printf("no Metal device\n");
		return;
	}
	auto guard  = Build(GuardThreadsSource, @"psm_guard_threads");
	auto bound  = Build(kUse, @"use_threads");
	auto groups = Build(kUse, @"use_groups");
	PSM_CHECK(guard != nil && bound != nil && groups != nil);
	if (guard == nil || bound == nil || groups == nil) return;
	const Case cases[] = {{{1000, 1, 1}, {64, 1, 1}, 0}, {{37, 29, 3}, {8, 8, 1}, 0}, {{64, 64, 1}, {8, 8, 1}, 0},
	                      {{0, 5, 1}, {64, 1, 1}, 0},    {{1, 1, 1}, {256, 1, 1}, 0}, {{12345, 7, 1}, {32, 4, 1}, 0}};
	id<MTLCommandQueue> q = [Dev() newCommandQueue];
	uint32_t            bad = 0, control_over = 0;
	for (const auto& c: cases) {
		id<MTLBuffer> src = [Dev() newBufferWithLength:16 options:MTLResourceStorageModeShared];
		id<MTLBuffer> rec = [Dev() newBufferWithLength:IndirectThreadsRecordBytes options:MTLResourceStorageModeShared];
		id<MTLBuffer> hits = [Dev() newBufferWithLength:8 options:MTLResourceStorageModeShared];
		id<MTLBuffer> ran  = [Dev() newBufferWithLength:8 options:MTLResourceStorageModeShared];
		std::copy_n(c.threads, 3, static_cast<uint32_t*>(src.contents));
		std::memset(hits.contents, 0, 8);
		std::memset(ran.contents, 0, 8);
		const uint64_t     tpg = uint64_t {c.size[0]} * c.size[1] * c.size[2];
		GuardThreadsLimits lim {DefaultMaxGroups, 0, std::min(DefaultMaxThreads / tpg, DefaultMaxTotalGroups), DefaultDispatchWork,
		                        static_cast<uint32_t>(tpg), 0, {c.size[0], c.size[1], c.size[2]}, 0};
		uint32_t sd[3];
		IndirectThreadsShaderData(rec.gpuAddress, sd);
		id<MTLCommandBuffer>         cb = [q commandBuffer];
		id<MTLComputeCommandEncoder> e  = [cb computeCommandEncoder];
		[e setComputePipelineState:guard];
		[e setBuffer:src offset:0 atIndex:0];
		[e setBuffer:rec offset:0 atIndex:1];
		[e setBytes:&lim length:sizeof(lim) atIndex:2];
		[e setBuffer:hits offset:0 atIndex:3];
		[e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
		for (int k = 0; k < 2; k++) {
			[e memoryBarrierWithScope:MTLBarrierScopeBuffers];
			[e setComputePipelineState:k == 0 ? bound : groups];
			[e useResource:rec usage:MTLResourceUsageRead];
			[e setBytes:sd length:sizeof(sd) atIndex:0];
			[e setBuffer:ran offset:4 * k atIndex:1];
			[e dispatchThreadgroupsWithIndirectBuffer:rec indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(c.size[0], c.size[1], c.size[2])];
		}
		[e endEncoding];
		[cb commit];
		[cb waitUntilCompleted];
		PSM_CHECK(cb.status == MTLCommandBufferStatusCompleted);
		const auto*    r    = static_cast<const uint32_t*>(ran.contents);
		const uint64_t want = uint64_t {c.threads[0]} * c.threads[1] * c.threads[2];
		if (r[0] != want) {
			bad++;
			std::fprintf(stderr, "threads %u %u %u: %u lanes ran, want %llu\n", c.threads[0], c.threads[1], c.threads[2], r[0],
			             static_cast<unsigned long long>(want));
		}
		control_over += r[1] > want ? 1u : 0u;
	}
	PSM_CHECK(bad == 0);
	PSM_CHECK(control_over >= 3); // negative control: unbounded lanes overshoot on the non-multiple cases
	std::printf("end to end: %zu cases, %u wrong, control overshot %u\n", std::size(cases), bad, control_over);
}

// NPS5_PSM_INDIRECT_THREADS=2 routing (RouteIndirectThreads): a simulated recording with random writer ticks. Invariants:
// a record the command processor reads (Cpu*) never has its writer in the open tick (that read would commit and drain
// it) and is never one pointer stores may write; a converted record always has one of those reasons; =1 converts all,
// =0 none; a record with no pending writer is never converted by =2 unless pointer stores may write it. Negative
// control: routing on "any pending writer" (the =1 rule restricted to written records) converts records of older ticks.
PSM_TEST(route_mode2) {
	std::mt19937 rng(11);
	uint64_t     open = 1, counted[4] {}, control_older = 0, checked = 0;
	for (int i = 0; i < 200000; i++) {
		if (rng() % 7 == 0) {
			open++; // a commit
		}
		const uint32_t kind = rng() % 4; // no writer / older tick / open tick / older but completed (0)
		uint64_t       tick = 0;
		if (kind == 1 && open > 1) {
			tick = open - 1 - rng() % std::min<uint64_t>(open - 1, 3);
		} else if (kind == 2) {
			tick = open;
		}
		const bool ptr = rng() % 5 == 0;
		const auto r2  = RouteIndirectThreads(2, tick, open, ptr);
		counted[static_cast<int>(r2)]++;
		if (!RouteOnGpu(r2)) {
			PSM_CHECK(tick == 0 || tick < open);
			PSM_CHECK(!ptr);
			PSM_CHECK((r2 == ThreadsRoute::CpuAfterWait) == (tick != 0));
		} else {
			PSM_CHECK(tick == open || ptr);
		}
		PSM_CHECK(RouteOnGpu(RouteIndirectThreads(1, tick, open, ptr)));
		PSM_CHECK(!RouteOnGpu(RouteIndirectThreads(0, tick, open, ptr)));
		PSM_CHECK(RouteIndirectThreads(3, tick, open, ptr) == r2);
		const bool control_gpu = tick != 0; // "any pending writer"
		control_older += control_gpu && tick < open && !ptr ? 1u : 0u;
		checked += 5;
	}
	PSM_CHECK(counted[0] > 0 && counted[1] > 0 && counted[2] > 0 && counted[3] > 0);
	PSM_CHECK(control_older > 0);
	std::printf("route =2: %llu records: clean %llu, after wait %llu, open tick %llu, pointer %llu; control converts %llu older-tick records\n",
	            static_cast<unsigned long long>(checked / 5), static_cast<unsigned long long>(counted[0]),
	            static_cast<unsigned long long>(counted[1]), static_cast<unsigned long long>(counted[2]),
	            static_cast<unsigned long long>(counted[3]), static_cast<unsigned long long>(control_older));
}

PSM_TEST_MAIN()
