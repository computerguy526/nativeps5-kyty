// GPU parity test for MeshDissolve::Kernel(false) and MeshDissolve::Kernel(true) (psm_mesh_dissolve.h).
// Compiles both MSL kernels on Metal and verifies byte-for-byte agreement between the GPU compute output,
// the C++ twin MeshDissolve::Record(), and CPU Dissolve::Decision::IssueRanges().
// Skips cleanly when no Metal device is present (e.g. headless/sandboxed CI).

#include "graphics/psm/psm_dissolve.h"
#include "graphics/psm/psm_mesh_dissolve.h"
#include "psm_test.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace Libs::Graphics::Psm;

namespace {

struct Case {
	uint32_t groups;
	uint32_t instances;
	uint32_t count;
	uint32_t base;
	uint32_t stride;
	uint32_t tail_budget;
	bool     cap;
	bool     skip;
};

void VerifyKernel(id<MTLDevice> device, bool tail, const std::vector<Case>& cases) {
	NSString*      source   = [NSString stringWithUTF8String:MeshDissolve::Kernel(tail).c_str()];
	id<MTLLibrary> library  = PsmTest::Library(source);
	PSM_CHECK(library != nil);
	if (library == nil) {
		return;
	}
	NSError*                    error    = nil;
	id<MTLFunction>             fn       = [library newFunctionWithName:@"psm_mesh_dissolve"];
	id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
	PSM_CHECK(pipeline != nil);
	if (pipeline == nil) {
		return;
	}

	constexpr uint32_t Slots = MeshDissolve::Bins + 1u;
	constexpr uint32_t Words = 36u;

	for (const auto& c: cases) {
		std::array<uint32_t, Words> src {c.groups, c.instances, 1u, 0u, c.count, 17u, c.base, 4u, 0x50u, 0x19u};
		for (uint32_t i = 10; i < Words; ++i) {
			src[i] = 200u + i;
		}
		const MeshDissolve::Params params {c.stride, Dissolve::Minimum(c.tail_budget), MeshDissolve::Bins};

		id<MTLBuffer> src_buf = PsmTest::Buffer(src.data(), sizeof(src));
		id<MTLBuffer> dst_buf = PsmTest::Buffer(nullptr, Slots * Words * sizeof(uint32_t));
		std::memset(dst_buf.contents, 0xaa, Slots * Words * sizeof(uint32_t));

		const bool ok = PsmTest::Run(^(id<MTLCommandBuffer> cb) {
			id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
			[enc setComputePipelineState:pipeline];
			[enc setBuffer:src_buf offset:0 atIndex:0];
			[enc setBuffer:dst_buf offset:0 atIndex:1];
			[enc setBytes:&params length:sizeof(params) atIndex:2];
			[enc dispatchThreads:MTLSizeMake(Slots, 1, 1) threadsPerThreadgroup:MTLSizeMake(Slots, 1, 1)];
			[enc endEncoding];
		});
		PSM_CHECK(ok);

		// Compare every slot byte-for-byte with the C++ twin MeshDissolve::Record().
		const auto* gpu_out = static_cast<const uint32_t*>(dst_buf.contents);
		for (uint32_t slot = 0; slot < Slots; ++slot) {
			std::array<uint32_t, Words> expected {};
			MeshDissolve::Record(src.data(), expected.data(), params, slot, tail);
			PSM_EQ(std::memcmp(gpu_out + slot * Words, expected.data(), sizeof(expected)), 0);
		}

		// Compare selected GPU instances with CPU Decision::IssueRanges().
		const Dissolve::Decision dec {c.cap, true, 12.0, 0, c.stride, c.skip, c.tail_budget};
		const Dissolve::Draw     draw {Dissolve::Vertex, Dissolve::Pixel, 1280, 720, 115, 1, 7, 1, c.count, c.instances,
		                               true, 4, 0, 1, true, true, false, 3, false};
		const bool               matches = c.groups != 0 && Dissolve::Matches(draw, c.tail_budget);
		const auto               cpu_dec = matches ? dec : Dissolve::Decision {};
		std::vector<uint32_t>    cpu_ids, gpu_ids;
		if (c.groups != 0) {
			cpu_dec.IssueRanges(c.instances, [&](uint32_t offset, uint32_t length) {
				for (uint32_t i = 0; i < length; ++i) {
					cpu_ids.push_back(c.base + offset + i);
				}
			});
		}
		const auto sel = MeshDissolve::Select(dec);
		for (uint32_t i = 0; i < sel.runs; ++i) {
			const uint32_t* rec = sel.reduced ? (gpu_out + (sel.first + i) * Words) : src.data();
			if (rec[0] != 0) {
				for (uint32_t j = 0; j < rec[1]; ++j) {
					gpu_ids.push_back(rec[6] + j);
				}
			}
		}
		PSM_CHECK(cpu_ids == gpu_ids);
	}
}

} // namespace

PSM_TEST(mesh_dissolve_gpu_legacy_parity) {
	id<MTLDevice> device = PsmTest::Device();
	if (device == nil) {
		return;
	}
	std::vector<Case> cases;
	for (uint32_t n: {0u, 1u, 8191u, 8192u, 8193u, 16894u, 65535u}) {
		cases.push_back({n ? 1u : 0u, n, 1u, 37u, 1u, 0u, true, false});  // cap
		cases.push_back({n ? 1u : 0u, n, 1u, 37u, 4u, 0u, false, false}); // stride=4
		cases.push_back({n ? 1u : 0u, n, 1u, 37u, 4u, 0u, false, true});  // skip
		cases.push_back({n ? 1u : 0u, n, 2u, 37u, 4u, 0u, false, false}); // count != 1
	}
	for (uint32_t s = 2; s <= 8; ++s) {
		cases.push_back({1u, 16894u, 1u, 99u, s, 0u, false, false});
	}
	cases.push_back({0u, 16894u, 1u, 37u, 4u, 0u, false, false}); // groups == 0
	VerifyKernel(device, false, cases);
}

PSM_TEST(mesh_dissolve_gpu_tail_parity) {
	id<MTLDevice> device = PsmTest::Device();
	if (device == nil) {
		return;
	}
	std::vector<Case> cases;
	for (uint32_t n: {0u, 1u, 2999u, 3000u, 3001u, 8191u, 8192u, 11999u, 12000u, 12001u, 16894u, 65535u}) {
		cases.push_back({n ? 1u : 0u, n, 1u, 37u, 4u, 3000u, false, false}); // playtest combo
		cases.push_back({n ? 1u : 0u, n, 1u, 37u, 4u, 3000u, false, true});  // skip with tail
		cases.push_back({n ? 1u : 0u, n, 2u, 37u, 4u, 3000u, false, false}); // count != 1
	}
	for (uint32_t s = 2; s <= 8; ++s) {
		cases.push_back({1u, 16894u, 1u, UINT32_MAX - 100u, s, 3000u, false, false});
	}
	cases.push_back({0u, 16894u, 1u, 37u, 4u, 3000u, false, false}); // groups == 0
	VerifyKernel(device, true, cases);
}

PSM_TEST_MAIN()
