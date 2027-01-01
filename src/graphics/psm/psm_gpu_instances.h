#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_GPU_INSTANCES_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_GPU_INSTANCES_H_

// NPS5_PSM_GPU_INSTANCES (default off): a draw without its own instance count inherits the instance count of the last
// record a native indirect draw drew (CommandProcessor::NumInstances, DrawFlagInheritInstances). That count is GPU data:
// read on the CPU it waits for the GPU (Wolverine: ~27 ms a frame at a CPU-bound spot, behind NATIVE_MESH_INDIRECT=4).
// With the word the front end hands the draw the count's guest address (RenderExecutor::GpuInstanceCountEnabled, a
// PSM_OFF seam before) and psm makes the draw indirect: a one-thread kernel (psm_gpu_instances) copies a record the CPU
// built, the instance dword taken from guest memory, into upload memory; the draw reads it there. The three Metal
// indirect layouts all keep the instance count in dword 1:
//   MTLDrawPrimitivesIndirectArguments            {vertexCount, instanceCount, vertexStart, baseInstance}
//   MTLDrawIndexedPrimitivesIndirectArguments     {indexCount, instanceCount, indexStart, baseVertex, baseInstance}
//   MTLDispatchThreadgroupsIndirectArguments (mesh) {x = groups, y = instances, z = 1}
// (the PS5's draw-indirect records have the same order, so a record of theirs and one of ours differ only in what the
// CPU knows). A count over the draw's bound (the direct draw's "absurd count" check, MeshDrawFits for meshes) draws
// nothing, as a garbage record would on the mode-4 path.
// 1: always; 2: only in odd NPS5_PSM_MESH_TURNS-style windows of 200 presents (in-run A/B; even windows read on the CPU).
// Pure (CPU twin of the kernel, the limits, which draws qualify): tests/psm/psm_gpu_instances_test.cpp.

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics::Psm::GpuInstances {

inline constexpr uint32_t InstanceDword = 1;
inline constexpr uint32_t MaxDwords     = 5;

// The word: 0 off, 1 on, 2 turns.
[[nodiscard]] inline uint32_t ParseWord(const char* value) {
	if (value == nullptr || *value == '\0') {
		return 0;
	}
	const long v = std::strtol(value, nullptr, 0);
	return v == 1 ? 1u : (v == 2 ? 2u : 0u);
}
// Whether this present's window takes the GPU path (MeshTurnOn's windows).
[[nodiscard]] constexpr bool On(uint32_t word, uint64_t presents, uint64_t period = 200) {
	if (word == 0) {
		return false;
	}
	return word == 1 || period == 0 || (presents / period) % 2u == 1u;
}

// What the kernel takes (constant buffer 2): the record without its instance count, how many dwords, the largest count
// that is drawn.
struct Record {
	uint32_t words[MaxDwords] {};
	uint32_t dwords        = 0;
	uint32_t max_instances = 0;
};
static_assert(sizeof(Record) == 28);

// The direct draw's bound (PrepareInputs: count <= 2^24, instances <= 2^20, count x instances <= 2^26).
[[nodiscard]] constexpr uint32_t VertexMaxInstances(uint32_t count) {
	if (count == 0 || count > (1u << 24u)) {
		return 0;
	}
	return std::min<uint32_t>(1u << 20u, (1u << 26u) / count);
}
// MeshDrawFits' bound: groups <= max_groups, groups x instances <= max_total, primitives x instances <= max_primitives;
// Metal's threadgroup grid dimension is at most 65,535 too.
[[nodiscard]] constexpr uint32_t MeshMaxInstances(uint32_t groups, uint32_t primitives, uint32_t max_groups = 65535,
                                                  uint64_t max_total = 1u << 16u, uint64_t max_primitives = uint64_t {1} << 20u) {
	if (groups == 0 || primitives == 0 || groups > max_groups) {
		return 0;
	}
	uint64_t most = std::min<uint64_t>(65535u, max_total / groups);
	most          = std::min<uint64_t>(most, max_primitives / primitives);
	return static_cast<uint32_t>(most);
}

// Index buffer offsets of indirect indexed draws: 4-byte aligned; the rest becomes the first index.
struct IndexPlace {
	uint64_t offset = 0;
	uint32_t first  = 0;
	bool     ok     = false;
};
[[nodiscard]] constexpr IndexPlace AlignIndexOffset(uint64_t offset, uint32_t index_size) {
	IndexPlace p;
	if (index_size != 1 && index_size != 2 && index_size != 4) {
		return p;
	}
	const uint64_t rest = offset & 3u;
	if (rest % index_size != 0) {
		return p;
	}
	p.offset = offset - rest;
	p.first  = static_cast<uint32_t>(rest / index_size);
	p.ok     = true;
	return p;
}

[[nodiscard]] constexpr Record Indexed(uint32_t index_count, uint32_t first_index, int32_t base_vertex, uint32_t first_instance) {
	Record r;
	r.words[0]      = index_count;
	r.words[2]      = first_index;
	r.words[3]      = static_cast<uint32_t>(base_vertex);
	r.words[4]      = first_instance;
	r.dwords        = 5;
	r.max_instances = VertexMaxInstances(index_count);
	return r;
}
[[nodiscard]] constexpr Record Auto(uint32_t vertex_count, uint32_t first_vertex, uint32_t first_instance,
                                    uint32_t guest_count) {
	Record r;
	r.words[0]      = vertex_count;
	r.words[2]      = first_vertex;
	r.words[3]      = first_instance;
	r.dwords        = 4;
	r.max_instances = VertexMaxInstances(guest_count);
	return r;
}
[[nodiscard]] constexpr Record Mesh(uint32_t groups, uint32_t primitives) {
	Record r;
	r.words[0]      = groups;
	r.words[2]      = 1;
	r.dwords        = 3;
	r.max_instances = MeshMaxInstances(groups, primitives);
	return r;
}

// The kernel (MSL; function psm_gpu_instances): buffer 0 the guest count dword, 1 the record out, 2 a Record.
inline constexpr const char* KernelSource = R"(
#include <metal_stdlib>
using namespace metal;
struct In { uint w[5]; uint dwords, max_instances; };
kernel void psm_gpu_instances(device const uint* c [[buffer(0)]], device uint* o [[buffer(1)]],
                              constant In& in [[buffer(2)]]) {
  const uint n = c[0];
  for (uint i = 0u; i < in.dwords; i++) o[i] = in.w[i];
  o[1] = n <= in.max_instances ? n : 0u;
}
)";

// The kernel, on the CPU: `out` gets dwords words.
constexpr void Apply(const Record& r, uint32_t guest_instances, uint32_t* out) {
	for (uint32_t i = 0; i < r.dwords && i < MaxDwords; i++) {
		out[i] = r.words[i];
	}
	out[InstanceDword] = guest_instances <= r.max_instances ? guest_instances : 0u;
}

// Which draws take the GPU path; the others read the count on the CPU as before.
struct Facts {
	bool     on             = false; // the word, in this window
	bool     address        = false; // the front end gave a guest address
	bool     indirect       = false; // has its own records
	bool     mesh           = false;
	bool     mesh_split     = false; // split_groups (a part push dword per part)
	bool     mesh_restart   = false; // cut at restart markers on the CPU
	uint32_t mesh_groups    = 0;     // MeshGroups of the draw
	bool     resolved       = false; // the count's guest word has a buffer
};
[[nodiscard]] constexpr bool Eligible(const Facts& f) {
	if (!f.on || !f.address || f.indirect || !f.resolved) {
		return false;
	}
	if (f.mesh && (f.mesh_split || f.mesh_restart || f.mesh_groups == 0 || f.mesh_groups > 65535u)) {
		return false;
	}
	return true;
}

// The guest address the front end hands over (CommandProcessor::GpuInstanceCountAddress): the instance dword of the last
// record of the newest native indirect draw without a count buffer.
[[nodiscard]] constexpr uint64_t InheritedAddress(uint64_t args_addr, uint32_t max_count, uint32_t stride,
                                                  uint64_t count_addr) {
	if (count_addr != 0 || max_count == 0) {
		return 0;
	}
	return args_addr + uint64_t {max_count - 1u} * stride + 4u;
}

} // namespace Libs::Graphics::Psm::GpuInstances

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_GPU_INSTANCES_H_
