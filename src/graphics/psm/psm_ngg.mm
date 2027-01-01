// psmetal: mesh-shader (NGG) draws (psm_ngg.h).

#include "graphics/psm/psm_ngg.h"

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_sync.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>

namespace Libs::Graphics::Psm {

namespace {
// Apple GPU family 7+: mesh threadgroups of up to 1024 threads, 256 vertices and 512 primitives
// (Metal's limits; 32 KiB of threadgroup memory).
constexpr uint32_t MaxMeshThreads    = 1024;
constexpr uint32_t MaxMeshVertices   = 256;
constexpr uint32_t MaxMeshPrimitives = 512;
constexpr uint32_t MaxMeshMemory     = 32u * 1024u;
// A garbage count cannot hang the GPU.
constexpr uint32_t MaxGroups      = 65535;
constexpr uint32_t MaxTotalGroups = 1u << 16u; // groups x instances
constexpr uint64_t MaxPrimitives  = uint64_t {1} << 20u; // of all instances
} // namespace

bool FinishMeshStage(ShaderVertexInputInfo& info) {
	auto& mesh              = info.mesh;
	mesh.host_subgroup_size = 32;
	mesh.split_groups       = 0;
	mesh.passes             = mesh.PassesFor(MaxMeshThreads);
	if (mesh.passes == 0 || mesh.max_vertices > MaxMeshVertices ||
	    mesh.max_primitives > MaxMeshPrimitives ||
	    mesh.lds_size_dwords * sizeof(uint32_t) > MaxMeshMemory || mesh.primitives_per_group == 0) {
		Unsupported("mesh shader over Metal's limits");
		return false;
	}
	return true;
}

namespace {
// (Metal counts vertices in fours.)
uint32_t Fours(uint32_t vertices) {
	return (vertices + 3u) & ~3u;
}
} // namespace

uint32_t MeshOutputBytes(const ShaderMeshInputInfo& mesh, uint32_t vectors) {
	return Fours(mesh.max_vertices) * 16u * (vectors + 1u);
}

namespace {
// The guest's limits hold for whole groups: what a primitive may put out stays the same.
uint32_t Share(const ShaderMeshInputInfo& mesh, uint32_t value, uint32_t primitives) {
	return (value * primitives + mesh.primitives_per_group - 1u) / mesh.primitives_per_group;
}
uint32_t SharedVertices(const ShaderMeshInputInfo& mesh, uint32_t primitives) {
	return std::max(Share(mesh, mesh.max_vertices, primitives), mesh.InputVertexCount(primitives));
}
} // namespace

uint32_t FitMesh(const ShaderMeshInputInfo& mesh, uint64_t bytes) {
	if (mesh.fast_launch || mesh.primitives_per_group < 2 || mesh.max_vertices == 0) {
		return 0; // a meshlet is one threadgroup
	}
	if (bytes == 0) {
		return mesh.primitives_per_group / 2u;
	}
	for (uint32_t primitives = mesh.primitives_per_group - 1u; primitives > 1; primitives--) {
		if (Fours(SharedVertices(mesh, primitives)) * bytes <= uint64_t {MaxMeshOutput} * Fours(mesh.max_vertices)) {
			return primitives;
		}
	}
	return 1;
}

bool ShrinkMesh(ShaderMeshInputInfo& mesh, uint32_t primitives) {
	if (mesh.fast_launch || primitives == 0 || primitives >= mesh.primitives_per_group) {
		return false;
	}
	const auto vertices       = SharedVertices(mesh, primitives);
	const auto out            = Share(mesh, mesh.max_primitives, primitives);
	mesh.primitives_per_group = primitives;
	mesh.vertices_per_group   = mesh.InputVertexCount(primitives);
	mesh.max_vertices         = vertices;
	mesh.max_primitives       = std::max(out, primitives);
	return true;
}

uint32_t MeshGroups(const ShaderMeshInputInfo& mesh, uint32_t count) {
	const auto primitives = mesh.InputPrimitiveCount(count);
	return primitives == 0 ? 0u : (primitives - 1u) / mesh.primitives_per_group + 1u;
}

bool MeshDrawFits(const ShaderMeshInputInfo& mesh, uint32_t count, uint32_t instances) {
	const uint64_t groups = MeshGroups(mesh, count);
	return groups <= MaxGroups && groups * instances <= MaxTotalGroups &&
	       uint64_t {mesh.InputPrimitiveCount(count)} * instances <= MaxPrimitives;
}

void MeshPush(const MeshDraw& draw, uint32_t* push, bool split_groups) {
	push[0] = draw.count;
	push[1] = draw.first_vertex;
	push[2] = draw.first_instance;
	push[3] = draw.index_size;
	push[4] = static_cast<uint32_t>(draw.index_address);
	push[5] = static_cast<uint32_t>(draw.index_address >> 32u);
	if (split_groups) {
		push[ShaderRecompiler::IR::PushData::MeshFirstGroupDword] = 0;
	}
}

MeshSplit SplitMeshDraw(const ShaderMeshInputInfo& mesh, uint32_t count, uint32_t instances, std::vector<MeshPart>& out) {
	out.clear();
	const uint32_t primitives = mesh.InputPrimitiveCount(count);
	if (primitives == 0 || instances == 0 || mesh.primitives_per_group == 0) {
		return MeshSplit::Empty;
	}
	if (MeshDrawFits(mesh, count, instances)) {
		return MeshSplit::Fits;
	}
	const auto type = static_cast<Prospero::PrimitiveType>(mesh.input_primitive);
	if (type == Prospero::PrimitiveType::kTriFan) {
		return MeshSplit::Fan;
	}
	const bool strip = mesh.InputPrimitiveStep() != mesh.InputPrimitiveSize();
	// Instances a part: as many as fit with one group each.
	const uint32_t inst_part = std::min<uint32_t>(instances, MaxTotalGroups);
	// Groups a part with that many instances, then primitives (whole groups; strips: even).
	uint64_t groups = std::min<uint64_t>(MaxGroups, MaxTotalGroups / inst_part);
	uint64_t prims  = std::min<uint64_t>(groups * mesh.primitives_per_group, MaxPrimitives / inst_part);
	if (prims > mesh.primitives_per_group) {
		prims -= prims % mesh.primitives_per_group;
	}
	if (strip && prims > 1) {
		prims &= ~uint64_t {1};
	}
	if (prims == 0) {
		return MeshSplit::TooMany;
	}
	const uint64_t prim_parts = (primitives + prims - 1) / prims;
	const uint64_t inst_parts = (instances + inst_part - 1) / inst_part;
	if (prim_parts * inst_parts > MaxSplitParts) {
		return MeshSplit::TooMany;
	}
	for (uint64_t i = 0; i < inst_parts; i++) {
		const auto first_instance = static_cast<uint32_t>(i * inst_part);
		const auto n_inst         = std::min<uint32_t>(inst_part, instances - first_instance);
		for (uint64_t p = 0; p < prim_parts; p++) {
			const auto first = static_cast<uint32_t>(p * prims);
			out.push_back({first, static_cast<uint32_t>(std::min<uint64_t>(prims, primitives - first)), first_instance, n_inst});
		}
	}
	return MeshSplit::Split;
}

MeshDraw MeshPartDraw(const ShaderMeshInputInfo& mesh, const MeshDraw& draw, const MeshPart& part) {
	MeshDraw   d     = draw;
	const auto start = part.first_primitive * mesh.InputPrimitiveStep();
	d.count          = mesh.InputVertexCount(part.primitives);
	if (draw.index_size != 0) {
		d.index_address += uint64_t {start} * draw.index_size;
	} else {
		d.first_vertex += start;
	}
	d.first_instance += part.first_instance;
	d.instance_count = part.instances;
	return d;
}

// As DrawPrep::DecidePrimitiveRestart with custom markers allowed (host_gpu/renderer/renderDraw.cpp).
std::optional<uint32_t> RestartMarker(uint32_t control, uint32_t reset_index,
                                      Prospero::PrimitiveType type, uint32_t index_size) {
	if ((control & ~0x3u) != 0 || (control & 0x1u) == 0 ||
	    (index_size != 1 && index_size != 2 && index_size != 4)) {
		return std::nullopt;
	}
	if (type != Prospero::PrimitiveType::kLineStrip && type != Prospero::PrimitiveType::kTriFan &&
	    type != Prospero::PrimitiveType::kTriStrip) {
		return std::nullopt;
	}
	const auto mask = UINT32_MAX >> ((4u - index_size) * 8u);
	if ((control & 0x2u) != 0 && (reset_index & ~mask) != 0) { // all 32 bits are compared: no match
		return std::nullopt;
	}
	return reset_index & mask;
}

void SplitAtMarkers(std::span<const uint32_t> indices, uint32_t marker,
                    const ShaderMeshInputInfo& mesh, std::vector<MeshSegment>& out) {
	out.clear();
	const auto total = static_cast<uint32_t>(indices.size());
	uint32_t   start = 0;
	for (uint32_t i = 0; i <= total; i++) {
		if (i < total && indices[i] != marker) {
			continue;
		}
		if (mesh.InputPrimitiveCount(i - start) != 0) {
			out.push_back({start, i - start});
		}
		start = i + 1u;
	}
}

void ConvertMeshRecord(const MeshIndirectInputs& in, const uint32_t record[5], uint32_t out[10]) {
	const bool     indexed = in.indexed != 0;
	const uint32_t count =
	    indexed && in.index_buffer_size != 0 ? std::min(record[0], in.index_buffer_size) : record[0];
	const uint32_t primitives =
	    count < in.primitive_size ? 0u : (count - in.primitive_size) / in.primitive_step + 1u;
	uint32_t groups    = primitives == 0 ? 0u : (primitives - 1u) / in.primitives_per_group + 1u;
	uint32_t instances = record[1];
	// As EncodeMesh: a garbage record draws nothing.
	if (groups > MaxGroups || instances > MaxGroups || groups == 0 || instances == 0 ||
	    groups * instances > MaxTotalGroups || primitives > MaxPrimitives / instances) {
		groups = instances = 0;
	}
	if (in.clamp_first != 0 && indexed &&
	    (in.index_buffer_size == 0 || record[2] > in.index_buffer_size || count > in.index_buffer_size - record[2])) {
		groups = instances = 0;
	}
	const uint64_t base    = uint64_t {in.index_base_lo} | (uint64_t {in.index_base_hi} << 32u);
	const uint64_t address = indexed ? base + uint64_t {record[2]} * in.index_size : 0u;
	out[0] = groups;
	out[1] = instances;
	out[2] = 1;
	out[3] = 0;
	out[4] = count;
	out[5] = indexed ? record[3] : record[2];
	out[6] = indexed ? record[4] : record[3];
	out[7] = indexed ? in.index_size : 0u;
	out[8] = static_cast<uint32_t>(address);
	out[9] = static_cast<uint32_t>(address >> 32u);
}

void ClampRecord(const ClampInputs& in, const uint32_t record[5], uint32_t out[5], uint32_t elements) {
	std::copy_n(record, 5, out);
	if (in.indexed == 0) {
		out[4] = 0;
	}
	if (in.watch == 0 && ClampCheck(in, record, elements) != ClampVerdict::Fits) {
		out[1] = 0;
	}
}

NSString* const ClampRecordsKernel = @R"(
#include <metal_stdlib>
using namespace metal;
struct In { uint stride, indexed, max_vertices, max_instances; ulong max_total; uint watch, reserved; };
kernel void psm_clamp_records(device const uint* r [[buffer(0)]], device uint* o [[buffer(1)]], constant In& in [[buffer(2)]],
                              device atomic_uint* left_out [[buffer(3)]], device const uint* e [[buffer(4)]],
                              uint i [[thread_position_in_grid]]) {
  device const uint* s = r + i * (in.stride / 4u);
  device uint* d = o + i * 8u;
  const uint vertices = s[0], instances = s[1], first = s[2], elements = e[i]; // (each word of the game's is read once)
  const bool large = vertices > in.max_vertices || instances > in.max_instances ||
                     ulong(vertices) * ulong(instances) > in.max_total;
  const bool draws = vertices != 0u && instances != 0u;
  const bool outside = !large && draws && in.indexed != 0u && elements != 0xffffffffu &&
                       (first > elements || vertices > elements - first);
  if (large && draws) atomic_fetch_add_explicit(&left_out[0], 1u, memory_order_relaxed);
  if (outside && atomic_fetch_add_explicit(&left_out[1], 1u, memory_order_relaxed) == 0u) {
    atomic_store_explicit(&left_out[2], vertices, memory_order_relaxed);
    atomic_store_explicit(&left_out[3], instances, memory_order_relaxed);
    atomic_store_explicit(&left_out[4], first, memory_order_relaxed);
    atomic_store_explicit(&left_out[5], s[3], memory_order_relaxed);
    atomic_store_explicit(&left_out[6], s[4], memory_order_relaxed);
    atomic_store_explicit(&left_out[7], elements, memory_order_relaxed);
  }
  d[0] = vertices; d[1] = (large || outside) && in.watch == 0u ? 0u : instances; d[2] = first; d[3] = s[3];
  d[4] = in.indexed != 0u ? s[4] : 0u;
}
)";

bool EncodeClampRecords(id<MTLBuffer> records, uint64_t offset, const ClampInputs& in, uint32_t count, id<MTLBuffer> out,
                        uint64_t out_offset, id<MTLBuffer> left_out, id<MTLBuffer> elements, uint64_t elements_offset) {
	id<MTLComputePipelineState> pipeline =
	    Compute::BuiltinPipeline("psm_clamp_records", ClampRecordsKernel, @"psm_clamp_records");
	if (pipeline == nil || records == nil || out == nil || left_out == nil || elements == nil || count == 0) {
		return false;
	}
	id<MTLComputeCommandEncoder> encoder = ComputeEncoder();
	Sync::BeforeDispatch(encoder, true);
	[encoder setComputePipelineState:pipeline];
	[encoder setBuffer:records offset:offset atIndex:0];
	[encoder setBuffer:out offset:out_offset atIndex:1];
	[encoder setBytes:&in length:sizeof(in) atIndex:2];
	[encoder setBuffer:left_out offset:0 atIndex:3];
	[encoder setBuffer:elements offset:elements_offset atIndex:4];
	[encoder dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(count, 32u), 1, 1)];
	return true;
}

NSString* const MeshIndirectKernel = @R"(
#include <metal_stdlib>
using namespace metal;
struct In { uint indexed, index_size, base_lo, base_hi, index_buffer_size, prim_size, prim_step, per_group, clamp_first; };
kernel void psm_mesh_indirect(device const uint* r [[buffer(0)]], device uint* o [[buffer(1)]],
                              constant In& in [[buffer(2)]]) {
  const bool indexed = in.indexed != 0u;
  const uint first = r[2]; // (each word of the game's is read once)
  const uint count = indexed && in.index_buffer_size != 0u ? min(r[0], in.index_buffer_size) : r[0];
  const uint prims = count < in.prim_size ? 0u : (count - in.prim_size) / in.prim_step + 1u;
  uint groups = prims == 0u ? 0u : (prims - 1u) / in.per_group + 1u;
  uint instances = r[1];
  if (groups > 65535u || instances > 65535u || groups == 0u || instances == 0u ||
      groups * instances > 65536u || prims > 1048576u / instances) { groups = 0u; instances = 0u; }
  if (in.clamp_first != 0u && indexed &&
      (in.index_buffer_size == 0u || first > in.index_buffer_size || count > in.index_buffer_size - first)) {
    groups = 0u; instances = 0u;
  }
  const ulong base = ulong(in.base_lo) | (ulong(in.base_hi) << 32);
  const ulong address = indexed ? base + ulong(first) * ulong(in.index_size) : 0ul;
  o[0] = groups; o[1] = instances; o[2] = 1u; o[3] = 0u;
  o[4] = count;
  o[5] = indexed ? r[3] : r[2];
  o[6] = indexed ? r[4] : r[3];
  o[7] = indexed ? in.index_size : 0u;
  o[8] = uint(address);
  o[9] = uint(address >> 32);
}
)";

bool EncodeMeshIndirect(id<MTLBuffer> record, uint64_t record_offset, const MeshIndirectInputs& in,
                        id<MTLBuffer> out, uint64_t out_offset) {
	id<MTLComputePipelineState> pipeline =
	    Compute::BuiltinPipeline("psm_mesh_indirect", MeshIndirectKernel, @"psm_mesh_indirect");
	if (pipeline == nil || record == nil || out == nil) {
		return false;
	}
	id<MTLComputeCommandEncoder> encoder = ComputeEncoder();
	Sync::BeforeDispatch(encoder, true);
	[encoder setComputePipelineState:pipeline];
	[encoder setBuffer:record offset:record_offset atIndex:0];
	[encoder setBuffer:out offset:out_offset atIndex:1];
	[encoder setBytes:&in length:sizeof(in) atIndex:2];
	[encoder dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
	return true;
}

void PrebuildMeshKernels() {
	Compute::ExpectBuiltin("psm_mesh_indirect");
	Compute::ExpectBuiltin("psm_clamp_records");
	(void)Compute::BuiltinPipeline("psm_mesh_indirect", MeshIndirectKernel, @"psm_mesh_indirect");
	(void)Compute::BuiltinPipeline("psm_clamp_records", ClampRecordsKernel, @"psm_clamp_records");
}

void EncodeMesh(id<MTLRenderCommandEncoder> encoder, const ShaderMeshInputInfo& mesh,
                const MeshDraw& draw, const uint32_t workgroup[3]) {
	const auto groups    = MeshGroups(mesh, draw.count);
	const auto instances = draw.instance_count;
	if (groups == 0 || instances == 0) {
		return;
	}
	if (!MeshDrawFits(mesh, draw.count, instances)) {
		Unsupported("mesh draw too large");
		return;
	}
	[encoder drawMeshThreadgroups:MTLSizeMake(groups, instances, 1)
	    threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
	      threadsPerMeshThreadgroup:MTLSizeMake(workgroup[0], workgroup[1], workgroup[2])];
}

} // namespace Libs::Graphics::Psm
