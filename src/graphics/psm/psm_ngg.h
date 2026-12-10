#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_NGG_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_NGG_H_

// psmetal: NGG primitive shaders that need a workgroup (LDS, merged ES/GS, fast launch). Kyty's
// recompiler lowers them to mesh shaders (ShaderType::Mesh); they read their indices from guest
// memory themselves. NGG shaders without LDS are plain vertex shaders and never come here.

#include "graphics/shader/shader.h"

#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::Psm {

// Completes vertex_info.mesh with the host's mesh limits (before GetProgram: part of the program
// key). False: the shader does not fit; its draws are skipped.
bool FinishMeshStage(ShaderVertexInputInfo& info);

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
void                   MeshPush(const MeshDraw& draw, uint32_t* push, bool split_groups);

#ifdef __OBJC__
// Pipeline, arguments and push constants (buffer 1) are already set on `encoder`.
void EncodeMesh(id<MTLRenderCommandEncoder> encoder, const ShaderMeshInputInfo& mesh,
                const MeshDraw& draw, const uint32_t workgroup[3]);
#endif

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_NGG_H_
