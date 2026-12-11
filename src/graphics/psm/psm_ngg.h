#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_NGG_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_NGG_H_

// psmetal: NGG primitive shaders that need a workgroup (LDS, merged ES/GS, fast launch). Kyty's
// recompiler lowers them to mesh shaders (ShaderType::Mesh); they read their indices from guest
// memory themselves. NGG shaders without LDS are plain vertex shaders and never come here.

#include "graphics/shader/shader.h"

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::Psm {

// Completes vertex_info.mesh with the host's mesh limits (before GetProgram: part of the program
// key). False: the shader does not fit; its draws are skipped.
bool FinishMeshStage(ShaderVertexInputInfo& info);
// A shader whose outputs exceed what a Metal mesh threadgroup may put out ("Total mesh size") is drawn in smaller
// groups.
inline constexpr uint32_t MaxMeshOutput = 32u * 1024u;
// What a group puts out at most, with this many vectors a vertex besides its position: Metal's number.
[[nodiscard]] uint32_t MeshOutputBytes(const ShaderMeshInputInfo& mesh, uint32_t vectors);
// The most primitives a group may have for that to fit, where with as many as the mesh has now it is `bytes` (0:
// not known). 0: no smaller group is possible.
[[nodiscard]] uint32_t FitMesh(const ShaderMeshInputInfo& mesh, uint64_t bytes);
// So many primitives in a group, and as much less of what it may put out. Before FinishMeshStage's caller asks for
// the program. False: it has no more than that, or cannot be made smaller.
bool ShrinkMesh(ShaderMeshInputInfo& mesh, uint32_t primitives);

struct MeshDraw {
	uint32_t count          = 0; // vertices or indices
	uint32_t instance_count = 1;
	uint32_t first_vertex   = 0; // base vertex of an indexed draw
	uint32_t first_instance = 0;
	uint32_t index_size     = 0; // bytes; 0: not indexed
	uint64_t index_address  = 0; // guest
};
// The draw's mesh threadgroups, and the 6 (7) push-constant dwords it starts with.
[[nodiscard]] uint32_t MeshGroups(const ShaderMeshInputInfo& mesh, uint32_t count);
// Whether a mesh draw is small enough to hand to the GPU: a garbage record must not become a draw
// that runs for seconds. (It bounds the work of the mesh stage; overdraw it cannot bound.)
[[nodiscard]] bool     MeshDrawFits(const ShaderMeshInputInfo& mesh, uint32_t count, uint32_t instances);
void                   MeshPush(const MeshDraw& draw, uint32_t* push, bool split_groups);

// Primitive restart (KYTY_MESH_RESTART=1). A mesh shader fetches its own indices and knows no
// marker, so every run of a strip or fan between two of them is drawn by itself.
struct MeshSegment {
	uint32_t first = 0, count = 0; // indices of the draw
};
// The marker of an indexed draw; nothing: it has none. control: GE_MULTI_PRIM_IB_RESET_EN.
[[nodiscard]] std::optional<uint32_t> RestartMarker(uint32_t control, uint32_t reset_index,
                                                    Prospero::PrimitiveType type,
                                                    uint32_t                index_size);
// The runs that hold a primitive.
void SplitAtMarkers(std::span<const uint32_t> indices, uint32_t marker,
                    const ShaderMeshInputInfo& mesh, std::vector<MeshSegment>& out);

// An indirect mesh draw (one record): a one-thread kernel turns the record the GPU wrote into the
// mesh threadgroup counts and the push-constant dwords MeshPush makes of a CPU-read record.
struct MeshIndirectInputs {
	uint32_t indexed           = 0;
	uint32_t index_size        = 0; // bytes
	uint32_t index_base_lo     = 0;
	uint32_t index_base_hi     = 0;
	uint32_t index_buffer_size = 0; // indices; 0: no clamp
	uint32_t primitive_size    = 3;
	uint32_t primitive_step    = 3;
	uint32_t primitives_per_group = 1;
};
static constexpr uint32_t MeshIndirectPushOffset = 16;  // bytes: the 128-byte push block
static constexpr uint32_t MeshIndirectBytes      = 144; // {groups, instances, 1, 0}, push block
// The kernel's result as the CPU computes it (tests): out[0..2] the counts, out[4..9] the push dwords.
void ConvertMeshRecord(const MeshIndirectInputs& in, const uint32_t record[5], uint32_t out[10]);

#ifdef __OBJC__
extern NSString* const MeshIndirectKernel; // MSL; function psm_mesh_indirect
// Records the kernel on the compute encoder (ends the open pass). `out`: MeshIndirectBytes of upload
// memory, the push block already in it. False: nothing recorded.
bool EncodeMeshIndirect(id<MTLBuffer> record, uint64_t record_offset, const MeshIndirectInputs& in,
                        id<MTLBuffer> out, uint64_t out_offset);
// Pipeline, arguments and push constants (buffer 1) are already set on `encoder`.
void EncodeMesh(id<MTLRenderCommandEncoder> encoder, const ShaderMeshInputInfo& mesh,
                const MeshDraw& draw, const uint32_t workgroup[3]);
#endif

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_NGG_H_
