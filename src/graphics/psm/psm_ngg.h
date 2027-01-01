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
inline constexpr uint32_t MaxMeshOutput = 32u * 1024u - 512u; // (what a primitive has of its own is not counted: 384 seen)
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

// NPS5_PSM_MESH_SPLIT=1 (default off): a direct mesh draw over MeshDrawFits' bounds (more than 65,535 groups, groups x
// instances over 65,536 or primitives x instances over 2^20) is drawn as parts that each fit, instead of being left
// out. A part is whole primitives (strips: an even number, so the winding stays) and a range of instances; each part
// is pushed as a draw of its own (as the primitive-restart segments are), so a shader's primitive and group ids start
// again at each part: hence opt-in. Fans cannot be cut (every triangle shares the first vertex). A draw of more than
// MaxSplitParts parts stays left out (a garbage count must not become a long GPU job).
struct MeshPart {
	uint32_t first_primitive = 0, primitives = 0;
	uint32_t first_instance = 0, instances = 0; // relative to the draw's
};
inline constexpr uint32_t MaxSplitParts = 64;
enum class MeshSplit : uint8_t { Fits, Split, Fan, TooMany, Empty };
// The parts of a draw of `count` vertices/indices and `instances` (out is cleared; filled only for Split).
[[nodiscard]] MeshSplit SplitMeshDraw(const ShaderMeshInputInfo& mesh, uint32_t count, uint32_t instances,
                                      std::vector<MeshPart>& out);
// The draw of one part.
[[nodiscard]] MeshDraw MeshPartDraw(const ShaderMeshInputInfo& mesh, const MeshDraw& draw, const MeshPart& part);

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
	// Mode 4 (meshdesign 12-13): an indexed record whose first index + count is not inside the index buffer, or one
	// without a known index buffer size, draws nothing (the mesh shader reads its indices at base + first x size).
	// 0: as before (mode 3, byte for byte).
	uint32_t clamp_first = 0;
};
static constexpr uint32_t MeshIndirectPushOffset = 16;  // bytes: the 128-byte push block
static constexpr uint32_t MeshIndirectBytes      = 144; // {groups, instances, 1, 0}, push block
// The kernel's result as the CPU computes it (tests): out[0..2] the counts, out[4..9] the push dwords.
void ConvertMeshRecord(const MeshIndirectInputs& in, const uint32_t record[5], uint32_t out[10]);

// The records of indirect draws as the GPU finds them, bounded: a record with more than that is one of no instances
// (NPS5_PSM_CLAMP_DRAWS). Metal reads them itself, and nothing else bounds a garbage record.
struct ClampInputs {
	uint32_t stride = 20, indexed = 0;   // bytes from one record to the next; five dwords, else four
	uint32_t max_vertices = 1u << 24u, max_instances = 1u << 16u;
	uint64_t max_total = uint64_t {1} << 26u; // vertices x instances
	uint32_t watch = 0;                  // 1 (NPS5_PSM_CLAMP_DRAWS=2): records are counted and stay as they are
	uint32_t reserved = 0;
};
static_assert(sizeof(ClampInputs) == 32);
inline constexpr uint32_t ClampedStride = 32; // of the bounded records
inline constexpr uint32_t ClampedMost   = 4096;
// An indexed record must stay inside its draw's index buffer: Metal reads the indices at first index + n itself, and
// a record the game's kernel has not written yet (the command processor runs ahead of the GPU with NPS5_PSM_LABELS=auto)
// or one of memory the game took back reads past the end of the buffer under it: a GPU address fault, which ends the
// process. `elements`: the indices the draw's index buffer holds (ClampUnknownElements: not known, not checked).
inline constexpr uint32_t ClampUnknownElements = UINT32_MAX;
enum class ClampVerdict : uint8_t { Fits, Large, Outside };
// What the kernel decides of one record (record: vertices, instances, first index or vertex, ...). A record that draws
// nothing (no vertices or no instances) fits.
[[nodiscard]] constexpr ClampVerdict ClampCheck(const ClampInputs& in, const uint32_t record[5],
                                                uint32_t elements = ClampUnknownElements) {
	if (record[0] > in.max_vertices || record[1] > in.max_instances || uint64_t {record[0]} * record[1] > in.max_total) {
		return ClampVerdict::Large;
	}
	if (in.indexed != 0 && elements != ClampUnknownElements && record[0] != 0 && record[1] != 0 &&
	    (record[2] > elements || record[0] > elements - record[2])) {
		return ClampVerdict::Outside;
	}
	return ClampVerdict::Fits;
}
void ClampRecord(const ClampInputs& in, const uint32_t record[5], uint32_t out[5], uint32_t elements = ClampUnknownElements);
// The kernel's counters (the `left_out` buffer): dwords. First*: the first record that was outside its index buffer.
inline constexpr uint32_t ClampLeftLarge = 0, ClampLeftOutside = 1, ClampLeftFirst = 2 /* 5 dwords */, ClampLeftFirstElements = 7,
                          ClampLeftDwords = 8;
// The bounded records of the open render pass: those of a run of records are made with the first one asked for (it ends
// the pass before), as many as may be there. In a pass nothing writes them.
struct ClampedRun {
	static constexpr uint32_t Ahead = 32; // records made for a draw of one
	uint64_t first = 0, pass = 0, last = 0; // pass: its serial; last: the address asked for before
	uint32_t stride = 20, count = 0;
	bool     indexed = false;
	// The place of the record at `address` in the run; -1: it has none. open: the open pass (0: none).
	[[nodiscard]] int Find(uint64_t address, bool is_indexed, uint64_t open) const {
		if (count == 0 || is_indexed != indexed || open == 0 || open != pass || address < first ||
		    (address - first) % stride != 0 || (address - first) / stride >= count) {
			return -1;
		}
		return static_cast<int>((address - first) / stride);
	}
	// The stride of a new run that starts at `address`: the way from the record before it, when it is a short one.
	[[nodiscard]] uint32_t StrideAt(uint64_t address, uint32_t record_bytes) const {
		const uint64_t way = address > last ? address - last : 0;
		return last != 0 && way >= record_bytes && way <= 256 && way % 4 == 0 ? static_cast<uint32_t>(way) : stride;
	}
};

#ifdef __OBJC__
extern NSString* const ClampRecordsKernel; // MSL; function psm_clamp_records
// Records the kernel on the compute encoder (ends the open pass): `count` records into `out`, ClampedStride apart.
// `left_out` (ClampLeftDwords dwords) counts those that were too large or outside their index buffer. `elements`: one
// dword a record, the indices of its draw's index buffer (ClampUnknownElements: not checked); the kernel reads them when
// it runs, so a draw that asks for a record later may still write its dword until the command buffer is committed.
// False: nothing recorded.
bool EncodeClampRecords(id<MTLBuffer> records, uint64_t offset, const ClampInputs& in, uint32_t count, id<MTLBuffer> out,
                        uint64_t out_offset, id<MTLBuffer> left_out, id<MTLBuffer> elements, uint64_t elements_offset);
extern NSString* const MeshIndirectKernel; // MSL; function psm_mesh_indirect
// meshnow K5: builds psm_mesh_indirect and psm_clamp_records now (at start), so no draw waits for their compile.
void PrebuildMeshKernels();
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
