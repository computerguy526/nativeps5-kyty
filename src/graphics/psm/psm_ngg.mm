// psmetal: mesh-shader (NGG) draws (psm_ngg.h).

#include "graphics/psm/psm_ngg.h"

#include "graphics/psm/psm.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

namespace Libs::Graphics::Psm {

namespace {
// Apple GPU family 7+: mesh threadgroups of up to 1024 threads, 256 vertices and 512 primitives
// (Metal's limits; 32 KiB of threadgroup memory).
constexpr uint32_t MaxMeshThreads    = 1024;
constexpr uint32_t MaxMeshVertices   = 256;
constexpr uint32_t MaxMeshPrimitives = 512;
constexpr uint32_t MaxMeshMemory     = 32u * 1024u;
// A garbage count cannot hang the GPU.
constexpr uint32_t MaxGroups = 65535;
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

uint32_t MeshGroups(const ShaderMeshInputInfo& mesh, uint32_t count) {
	const auto primitives = mesh.InputPrimitiveCount(count);
	return primitives == 0 ? 0u : (primitives - 1u) / mesh.primitives_per_group + 1u;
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

void EncodeMesh(id<MTLRenderCommandEncoder> encoder, const ShaderMeshInputInfo& mesh,
                const MeshDraw& draw, const uint32_t workgroup[3]) {
	const auto groups    = MeshGroups(mesh, draw.count);
	const auto instances = draw.instance_count;
	if (groups == 0 || instances == 0) {
		return;
	}
	if (groups > MaxGroups || uint64_t {groups} * instances > (uint64_t {1} << 22u)) {
		Unsupported("mesh draw with too many groups");
		return;
	}
	[encoder drawMeshThreadgroups:MTLSizeMake(groups, instances, 1)
	    threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
	      threadsPerMeshThreadgroup:MTLSizeMake(workgroup[0], workgroup[1], workgroup[2])];
}

} // namespace Libs::Graphics::Psm
