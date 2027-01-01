// psm-src: src/graphics/psm/psm_ngg.mm
// psm-flags: -DXXH_INLINE_ALL -Wno-invalid-offsetof
// Focused v2rc3-mesh tests for mesh indirect conversion (ConvertMeshRecord, ClampRecord):
//   1. OFF = UNCHANGED: default MeshIndirectInputs (clamp_first == 0) golden 10-dword outputs
//   2. Mode 4 clamp_first == 1 vs mode 3 clamp_first == 0 boundary checks
//   3. Edge cases: 0 instances, 65535/65536, groups*instances and primitives*instances limits,
//      huge counts, 32-bit wrap-around in first + count.

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_ngg.h"
#include "graphics/psm/psm_sync.h"
#include "psm_test.h"

#import <Metal/Metal.h>

#include <array>
#include <cstdint>
#include <cstring>

namespace Libs::Graphics::Psm {
void                         Unsupported(const char*) {}
id<MTLComputeCommandEncoder> ComputeEncoder() { return nil; }
namespace Sync {
void BeforeDispatch(id<MTLComputeCommandEncoder>, bool) {}
} // namespace Sync
namespace Compute {
void                        ExpectBuiltin(const char*) {}
id<MTLComputePipelineState> BuiltinPipeline(const char*, NSString*, NSString*) { return nil; }
} // namespace Compute
} // namespace Libs::Graphics::Psm

using namespace Libs::Graphics::Psm;

// 1. OFF = UNCHANGED: pin default MeshIndirectInputs (clamp_first == 0) and golden 10-dword outputs.
PSM_TEST(off_mesh_indirect_conversion_golden) {
	// Default-constructed MeshIndirectInputs has clamp_first == 0 (pre-migration rule).
	const MeshIndirectInputs def {};
	PSM_EQ(def.indexed, 0u);
	PSM_EQ(def.index_size, 0u);
	PSM_EQ(def.index_buffer_size, 0u);
	PSM_EQ(def.primitive_size, 3u);
	PSM_EQ(def.primitive_step, 3u);
	PSM_EQ(def.primitives_per_group, 1u);
	PSM_EQ(def.clamp_first, 0u);

	// Golden indexed conversion with clamp_first == 0 (pre-migration mode 3 behavior).
	{
		MeshIndirectInputs in {};
		in.indexed              = 1;
		in.index_size           = 2;
		in.index_base_lo        = 0xfffffff0u;
		in.index_base_hi        = 5;
		in.index_buffer_size    = 900;
		in.primitive_size       = 3;
		in.primitive_step       = 3;
		in.primitives_per_group = 32;
		const uint32_t rec[5]   = {300, 4, 12, 7, 3}; // 100 prims -> 4 groups, addr = 0x5fffffff0 + 24 = 0x600000008
		uint32_t       out[10] {};
		ConvertMeshRecord(in, rec, out);
		const uint32_t golden[10] = {4u, 4u, 1u, 0u, 300u, 7u, 3u, 2u, 0x00000008u, 6u};
		PSM_EQ(std::memcmp(out, golden, sizeof(golden)), 0);

		// With clamp_first == 0, first + count > index_buffer_size was still drawn (legacy behavior).
		const uint32_t past_rec[5] = {6, 1, 898, 0, 0};
		ConvertMeshRecord(in, past_rec, out);
		PSM_EQ(out[0], 1u);
		PSM_EQ(out[1], 1u);

		// With clamp_first == 1 (mode 4), first + count > index_buffer_size draws nothing.
		in.clamp_first = 1;
		ConvertMeshRecord(in, past_rec, out);
		PSM_EQ(out[0], 0u);
		PSM_EQ(out[1], 0u);
	}

	// Golden non-indexed (AutoIndirect) conversion: record = {vertex_count, instances, first_vertex, first_instance}.
	{
		MeshIndirectInputs in {};
		in.indexed              = 0;
		in.primitive_size       = 1; // point list (debris particles)
		in.primitive_step       = 1;
		in.primitives_per_group = 1;
		const uint32_t rec[5]   = {1, 16894, 5, 37, 999};
		uint32_t       out[10] {};
		ConvertMeshRecord(in, rec, out);
		const uint32_t golden[10] = {1u, 16894u, 1u, 0u, 1u, 5u, 37u, 0u, 0u, 0u};
		PSM_EQ(std::memcmp(out, golden, sizeof(golden)), 0);
	}
}

// 4. Edge cases: 0 instances, 65535/65536 limits, huge counts, wrap-around, and ClampRecord boundaries.
PSM_TEST(edge_convert_and_clamp_huge_counts) {
	MeshIndirectInputs pts {};
	pts.indexed              = 0;
	pts.primitive_size       = 1;
	pts.primitive_step       = 1;
	pts.primitives_per_group = 1;
	pts.clamp_first          = 1;

	uint32_t out[10] {};

	// 0 instances or 0 vertices -> 0 groups, 0 instances.
	const uint32_t zero_inst[5]  = {1, 0, 0, 0, 0};
	const uint32_t zero_verts[5] = {0, 100, 0, 0, 0};
	ConvertMeshRecord(pts, zero_inst, out);
	PSM_CHECK(out[0] == 0u && out[1] == 0u);
	ConvertMeshRecord(pts, zero_verts, out);
	PSM_CHECK(out[0] == 0u && out[1] == 0u);

	// Instance boundary: 65535 fits, 65536 is rejected (MaxGroups = 65535).
	const uint32_t inst_65535[5] = {1, 65535, 0, 0, 0};
	const uint32_t inst_65536[5] = {1, 65536, 0, 0, 0};
	ConvertMeshRecord(pts, inst_65535, out);
	PSM_CHECK(out[0] == 1u && out[1] == 65535u);
	ConvertMeshRecord(pts, inst_65536, out);
	PSM_CHECK(out[0] == 0u && out[1] == 0u);

	// Total groups boundary: groups * instances == 65536 fits, 65537 is rejected.
	const uint32_t tg_ok[5]   = {256, 256, 0, 0, 0}; // 256 * 256 == 65536
	const uint32_t tg_over[5] = {257, 256, 0, 0, 0}; // 257 * 256 == 65792 > 65536
	ConvertMeshRecord(pts, tg_ok, out);
	PSM_CHECK(out[0] == 256u && out[1] == 256u);
	ConvertMeshRecord(pts, tg_over, out);
	PSM_CHECK(out[0] == 0u && out[1] == 0u);

	// Total primitives boundary: primitives * instances == 2^20 fits, 2^20 + 1 is rejected.
	MeshIndirectInputs big_group = pts;
	big_group.primitives_per_group = 64;
	const uint32_t prim_ok[5]   = {1024, 1024, 0, 0, 0}; // 1,048,576 == 2^20
	const uint32_t prim_over[5] = {1025, 1024, 0, 0, 0}; // 1,049,600 > 2^20
	ConvertMeshRecord(big_group, prim_ok, out);
	PSM_CHECK(out[0] == 16u && out[1] == 1024u);
	ConvertMeshRecord(big_group, prim_over, out);
	PSM_CHECK(out[0] == 0u && out[1] == 0u);

	// Huge counts (UINT32_MAX) and indexed first + count 32-bit wrap-around.
	const uint32_t huge[5] = {UINT32_MAX, UINT32_MAX, 0, 0, 0};
	ConvertMeshRecord(pts, huge, out);
	PSM_CHECK(out[0] == 0u && out[1] == 0u);

	MeshIndirectInputs idx {};
	idx.indexed              = 1;
	idx.index_size           = 4;
	idx.index_buffer_size    = 1000;
	idx.primitive_size       = 3;
	idx.primitive_step       = 3;
	idx.primitives_per_group = 32;
	idx.clamp_first          = 1;
	const uint32_t wrap[5]   = {6, 1, UINT32_MAX - 2u, 0, 0};
	ConvertMeshRecord(idx, wrap, out);
	PSM_CHECK(out[0] == 0u && out[1] == 0u);

	// ClampRecord boundaries (NPS5_PSM_CLAMP_DRAWS).
	ClampInputs ci {};
	ci.indexed = 1;
	uint32_t clamped[5] {};
	const uint32_t c_ok[5]   = {1024, 65536, 0, 0, 9}; // 1024 * 65536 == 2^26 == max_total
	const uint32_t c_over[5] = {1025, 65536, 0, 0, 9}; // > max_total
	const uint32_t c_inst[5] = {1, 65537, 0, 0, 9};    // > max_instances
	const uint32_t c_huge[5] = {UINT32_MAX, UINT32_MAX, 0, 0, 9};
	ClampRecord(ci, c_ok, clamped);
	PSM_EQ(clamped[1], 65536u);
	PSM_EQ(clamped[4], 9u);
	ClampRecord(ci, c_over, clamped);
	PSM_EQ(clamped[1], 0u);
	ClampRecord(ci, c_inst, clamped);
	PSM_EQ(clamped[1], 0u);
	ClampRecord(ci, c_huge, clamped);
	PSM_EQ(clamped[1], 0u);
	ci.indexed = 0;
	ClampRecord(ci, c_ok, clamped);
	PSM_EQ(clamped[1], 65536u);
	PSM_EQ(clamped[4], 0u); // non-indexed clears 5th dword
}

PSM_TEST_MAIN()
