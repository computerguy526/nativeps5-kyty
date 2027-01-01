// NPS5_PSM_GPU_INSTANCES (psm_gpu_instances.h): the inherited instance count read on the GPU. Synthetic data only.
// CPU: the Metal indirect layouts, the records the CPU builds, the bounds, which draws qualify, the inherited address.
// GPU (skipped without a device): the kernel against its CPU twin, and real indirect draws from its records drawing the
// number of instances the guest word holds.

#include "graphics/psm/psm_gpu_instances.h"
#include "psm_test.h"

#include <cstddef>

using namespace Libs::Graphics::Psm::GpuInstances;

// The instance count is dword 1 of every Metal indirect layout (what the kernel writes).
static_assert(offsetof(MTLDrawPrimitivesIndirectArguments, instanceCount) == InstanceDword * 4);
static_assert(offsetof(MTLDrawIndexedPrimitivesIndirectArguments, instanceCount) == InstanceDword * 4);
static_assert(offsetof(MTLDispatchThreadgroupsIndirectArguments, threadgroupsPerGrid) == 0);
static_assert(sizeof(MTLDrawPrimitivesIndirectArguments) == 16);
static_assert(sizeof(MTLDrawIndexedPrimitivesIndirectArguments) == 20);
static_assert(sizeof(MTLDispatchThreadgroupsIndirectArguments) == 12);

PSM_TEST(word_and_turns) {
	PSM_EQ(ParseWord(nullptr), 0u);
	PSM_EQ(ParseWord(""), 0u);
	PSM_EQ(ParseWord("0"), 0u);
	PSM_EQ(ParseWord("1"), 1u);
	PSM_EQ(ParseWord("2"), 2u);
	PSM_EQ(ParseWord("7"), 0u);
	PSM_CHECK(!On(0, 300));
	PSM_CHECK(On(1, 0) && On(1, 199) && On(1, 200));
	PSM_CHECK(!On(2, 0) && !On(2, 199) && On(2, 200) && On(2, 399) && !On(2, 400));
}

// The PS5's indexed record {count, instances, first index, base vertex, first instance} = Metal's layout: the CPU's
// record plus the guest instance dword gives exactly the record a native indirect draw of the same values would read.
PSM_TEST(indexed_record_matches_metal_layout) {
	const auto r = Indexed(36, 3, -7, 2);
	uint32_t   out[5] {};
	Apply(r, 5, out);
	MTLDrawIndexedPrimitivesIndirectArguments m {};
	std::memcpy(&m, out, sizeof(m));
	PSM_EQ(m.indexCount, 36u);
	PSM_EQ(m.instanceCount, 5u);
	PSM_EQ(m.indexStart, 3u);
	PSM_EQ(m.baseVertex, -7);
	PSM_EQ(m.baseInstance, 2u);
	PSM_EQ(r.dwords, 5u);
}

PSM_TEST(auto_record_matches_metal_layout) {
	const auto r = Auto(6, 10, 1, 6);
	uint32_t   out[5] {0xdead, 0xdead, 0xdead, 0xdead, 0xbeef};
	Apply(r, 3, out);
	MTLDrawPrimitivesIndirectArguments m {};
	std::memcpy(&m, out, sizeof(m));
	PSM_EQ(m.vertexCount, 6u);
	PSM_EQ(m.instanceCount, 3u);
	PSM_EQ(m.vertexStart, 10u);
	PSM_EQ(m.baseInstance, 1u);
	PSM_EQ(out[4], 0xbeefu); // only dwords words are written
}

PSM_TEST(mesh_record_and_bounds) {
	const auto r = Mesh(40, 1000);
	PSM_EQ(r.dwords, 3u);
	PSM_EQ(r.max_instances, std::min(65536u / 40u, (1u << 20u) / 1000u));
	uint32_t out[3] {};
	Apply(r, 4, out);
	PSM_EQ(out[0], 40u);
	PSM_EQ(out[1], 4u);
	PSM_EQ(out[2], 1u);
	Apply(r, r.max_instances + 1u, out); // over MeshDrawFits: nothing drawn (y = 0)
	PSM_EQ(out[1], 0u);
	PSM_EQ(MeshMaxInstances(0, 0), 0u);
	PSM_EQ(MeshMaxInstances(65536, 1), 0u);
	PSM_EQ(MeshMaxInstances(1, 1), 65535u); // the grid dimension
}

PSM_TEST(vertex_bounds_are_the_direct_draws) {
	PSM_EQ(VertexMaxInstances(0), 0u);
	PSM_EQ(VertexMaxInstances(3), 1u << 20u);
	PSM_EQ(VertexMaxInstances(1u << 10u), 1u << 16u);
	PSM_EQ(VertexMaxInstances((1u << 24u) + 1u), 0u);
	uint32_t out[5] {};
	Apply(Indexed(1u << 10u, 0, 0, 0), (1u << 16u) + 1u, out);
	PSM_EQ(out[1], 0u);
	Apply(Indexed(1u << 10u, 0, 0, 0), 1u << 16u, out);
	PSM_EQ(out[1], 1u << 16u);
	Apply(Indexed(3, 0, 0, 0), 0, out); // zero instances: nothing, as the CPU read's early return
	PSM_EQ(out[1], 0u);
}

PSM_TEST(index_offset_alignment) {
	auto p = AlignIndexOffset(64, 2);
	PSM_CHECK(p.ok && p.offset == 64 && p.first == 0);
	p = AlignIndexOffset(66, 2);
	PSM_CHECK(p.ok && p.offset == 64 && p.first == 1);
	p = AlignIndexOffset(67, 1);
	PSM_CHECK(p.ok && p.offset == 64 && p.first == 3);
	p = AlignIndexOffset(68, 4);
	PSM_CHECK(p.ok && p.offset == 68 && p.first == 0);
	PSM_CHECK(!AlignIndexOffset(66, 4).ok);
	PSM_CHECK(!AlignIndexOffset(64, 3).ok);
}

PSM_TEST(eligibility) {
	Facts f;
	f.on = f.address = f.resolved = true;
	PSM_CHECK(Eligible(f));
	auto g = f;
	g.on = false;
	PSM_CHECK(!Eligible(g));
	g = f;
	g.indirect = true;
	PSM_CHECK(!Eligible(g));
	g = f;
	g.resolved = false;
	PSM_CHECK(!Eligible(g));
	g = f;
	g.mesh        = true;
	g.mesh_groups = 12;
	PSM_CHECK(Eligible(g));
	g.mesh_split = true;
	PSM_CHECK(!Eligible(g));
	g.mesh_split   = false;
	g.mesh_restart = true;
	PSM_CHECK(!Eligible(g));
	g.mesh_restart = false;
	g.mesh_groups  = 0;
	PSM_CHECK(!Eligible(g));
	g.mesh_groups = 70000;
	PSM_CHECK(!Eligible(g));
}

// Propagation: the address handed over is the instance dword of the last record of the newest source.
PSM_TEST(inherited_address) {
	PSM_EQ(InheritedAddress(0x1000, 1, 20, 0), 0x1004ull);
	PSM_EQ(InheritedAddress(0x1000, 3, 32, 0), 0x1000ull + 2 * 32 + 4);
	PSM_EQ(InheritedAddress(0x1000, 0, 20, 0), 0ull);
	PSM_EQ(InheritedAddress(0x1000, 3, 20, 0x2000), 0ull); // a count buffer: the CPU decides
}

static id<MTLComputePipelineState> KernelPipeline(id<MTLDevice> device) {
	NSError* error   = nil;
	auto     library = [device newLibraryWithSource:[NSString stringWithUTF8String:KernelSource] options:nil error:&error];
	if (library == nil) {
		return nil;
	}
	return [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"psm_gpu_instances"] error:&error];
}

PSM_TEST(kernel_matches_cpu_twin) {
	id<MTLDevice> device = PsmTest::Device();
	if (device == nil) {
		return;
	}
	auto pipeline = KernelPipeline(device);
	PSM_CHECK(pipeline != nil);
	if (pipeline == nil) {
		return;
	}
	const Record   records[] = {Indexed(36, 1, -4, 3), Auto(9, 2, 0, 9), Mesh(40, 1000), Indexed(1u << 10u, 0, 0, 0)};
	const uint32_t counts[]  = {0, 1, 7, 26, 1u << 16u, (1u << 16u) + 1u, 0xffffffffu};
	for (const auto& r: records) {
		for (uint32_t n: counts) {
			id<MTLBuffer> in  = [device newBufferWithBytes:&n length:4 options:MTLResourceStorageModeShared];
			id<MTLBuffer> out = [device newBufferWithLength:32 options:MTLResourceStorageModeShared];
			std::memset(out.contents, 0xab, 32);
			PsmTest::Run(^(id<MTLCommandBuffer> cb) {
			  auto e = [cb computeCommandEncoder];
			  [e setComputePipelineState:pipeline];
			  [e setBuffer:in offset:0 atIndex:0];
			  [e setBuffer:out offset:0 atIndex:1];
			  [e setBytes:&r length:sizeof(r) atIndex:2];
			  [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
			  [e endEncoding];
			});
			uint32_t want[8];
			std::memset(want, 0xab, sizeof(want));
			Apply(r, n, want);
			PSM_CHECK(std::memcmp(out.contents, want, sizeof(want)) == 0);
		}
	}
}

// End to end: an instanced point draw whose record the kernel made draws as many instances as the guest word says
// (each instance writes its own pixel of a 64x1 target).
PSM_TEST(indirect_draw_uses_guest_count) {
	id<MTLDevice> device = PsmTest::Device();
	if (device == nil) {
		return;
	}
	auto pipeline = KernelPipeline(device);
	PSM_CHECK(pipeline != nil);
	if (pipeline == nil) {
		return;
	}
	NSError*   error   = nil;
	NSString*  source  = @R"(
#include <metal_stdlib>
using namespace metal;
struct V { float4 p [[position]]; float size [[point_size]]; };
vertex V vs(uint i [[instance_id]]) { V v; v.p = float4((float(i) + 0.5) / 32.0 - 1.0, 0.0, 0.0, 1.0); v.size = 1.0; return v; }
fragment float4 fs() { return float4(1.0); }
)";
	auto       library = [device newLibraryWithSource:source options:nil error:&error];
	auto       desc    = [MTLRenderPipelineDescriptor new];
	desc.vertexFunction                  = [library newFunctionWithName:@"vs"];
	desc.fragmentFunction                = [library newFunctionWithName:@"fs"];
	desc.colorAttachments[0].pixelFormat = MTLPixelFormatR8Unorm;
	desc.inputPrimitiveTopology          = MTLPrimitiveTopologyClassPoint;
	auto draw = [device newRenderPipelineStateWithDescriptor:desc error:&error];
	PSM_CHECK(draw != nil);
	if (draw == nil) {
		return;
	}
	auto tdesc        = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm width:64 height:1 mipmapped:NO];
	tdesc.usage       = MTLTextureUsageRenderTarget;
	tdesc.storageMode = MTLStorageModeShared;
	for (uint32_t guest: {0u, 1u, 13u, 64u}) {
		id<MTLTexture> target = [device newTextureWithDescriptor:tdesc];
		id<MTLBuffer>  word   = [device newBufferWithBytes:&guest length:4 options:MTLResourceStorageModeShared];
		id<MTLBuffer>  record = [device newBufferWithLength:32 options:MTLResourceStorageModeShared];
		const Record   r      = Auto(1, 0, 0, 1);
		PsmTest::Run(^(id<MTLCommandBuffer> cb) {
		  auto e = [cb computeCommandEncoder];
		  [e setComputePipelineState:pipeline];
		  [e setBuffer:word offset:0 atIndex:0];
		  [e setBuffer:record offset:0 atIndex:1];
		  [e setBytes:&r length:sizeof(r) atIndex:2];
		  [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
		  [e endEncoding];
		  auto pass                        = [MTLRenderPassDescriptor renderPassDescriptor];
		  pass.colorAttachments[0].texture = target;
		  pass.colorAttachments[0].loadAction  = MTLLoadActionClear;
		  pass.colorAttachments[0].storeAction = MTLStoreActionStore;
		  pass.colorAttachments[0].clearColor  = MTLClearColorMake(0, 0, 0, 0);
		  auto re = [cb renderCommandEncoderWithDescriptor:pass];
		  [re setRenderPipelineState:draw];
		  [re drawPrimitives:MTLPrimitiveTypePoint indirectBuffer:record indirectBufferOffset:0];
		  [re endEncoding];
		});
		uint8_t pixels[64] {};
		[target getBytes:pixels bytesPerRow:64 fromRegion:MTLRegionMake2D(0, 0, 64, 1) mipmapLevel:0];
		uint32_t lit = 0;
		for (uint8_t p: pixels) {
			lit += p != 0 ? 1u : 0u;
		}
		PSM_EQ(lit, guest);
	}
}

PSM_TEST_MAIN()
