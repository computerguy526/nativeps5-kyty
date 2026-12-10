#ifndef KYTY_GRAPHICS_PSM_VBUF_H_
#define KYTY_GRAPHICS_PSM_VBUF_H_

// psm: GFX10 buffer descriptors (V#), vertex, index and constant buffers -> guest memory on the GPU
// (psm_memory.h). Recording thread.

#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/shader/shaderBindings.h"

#include <cstdint>

namespace Libs::Graphics::Psm {

// --- plain C++ (unit-tested without Metal objects) ------------------------------------------------

// A V# as numbers (sq_buf_rsrc, 4 dwords).
struct VSharp {
	uint64_t address       = 0; // 48 bits
	uint32_t stride        = 0; // bytes, 14 bits
	uint32_t num_records   = 0; // elements (stride != 0) or bytes
	uint32_t format        = 0; // Prospero::BufferFormat
	uint8_t  index_stride  = 0; // 0..3 = 8, 16, 32, 64
	uint8_t  out_of_bounds = 0; // OOB_SELECT: 0 structured, 1 structured no offset, 2 num_records == 0, 3 raw
	uint8_t  dst_sel[4]    = {};
	bool     swizzle       = false;
	bool     add_tid       = false;
	[[nodiscard]] uint64_t Bytes() const { // what the V# spans
		return stride == 0 ? num_records : uint64_t(stride) * num_records;
	}
	[[nodiscard]] bool IsNull() const { return address == 0 || num_records == 0; }
};
[[nodiscard]] VSharp DecodeVSharp(const uint32_t* words);

// A vertex attribute of a guest format read with `components` (1..4) used ones: MTLVertexFormat
// (0: Metal has none: read it in the shader), and its size in bytes. Scaled formats map to the
// integer twin (scaled = true: the shader sees integers).
struct VertexFormatInfo {
	uint32_t format = 0; // MTLVertexFormat
	uint32_t bytes  = 0;
	bool     scaled = false;
};
[[nodiscard]] VertexFormatInfo VertexFormat(Prospero::BufferFormat format, uint32_t components = 4);
// Bytes of one element of a guest buffer format (0: unknown).
[[nodiscard]] uint32_t BufferFormatBytes(Prospero::BufferFormat format);

// PS5 buffers read past a vertex buffer's end as zero; Metal's stage_in does not check. Vertices
// [0, result) of the buffer are inside `bytes`.
[[nodiscard]] uint32_t VerticesInside(uint64_t bytes, uint32_t stride, uint32_t attribute_end);

#ifdef __OBJC__

// A buffer for a shader: never nil (a null or unmapped V# gives Memory::Null() with size 0).
struct BufferView {
	Memory::BufferRef ref;          // ref.size: usable bytes
	uint64_t          address = 0;  // guest; 0 for a null V#
	uint64_t          asked   = 0;  // bytes the V# spans
	bool              null    = false;
};
// `words`: the V#. max_bytes: the shader's largest access (IR::BufferResource::max_byte_extent), used
// for zero-stride payload V#s (0: unknown). Write/ReadWrite: the range is marked GPU-written.
BufferView BindBuffer(const uint32_t* words, Memory::Access access = Memory::Access::Read,
                      uint64_t max_bytes = 0);
inline BufferView BindBuffer(const ShaderBufferResource& resource,
                             Memory::Access access = Memory::Access::Read, uint64_t max_bytes = 0) {
	return BindBuffer(resource.fields, access, max_bytes);
}
// A plain guest range (embedded constants, streamout, indirect arguments...).
BufferView BindRange(uint64_t address, uint64_t bytes, Memory::Access access = Memory::Access::Read);

// One vertex binding. stride 0 = constant for every vertex: MTLVertexStepFunctionConstant.
// The bytes past the mapping are not readable: a buffer that ends early is copied into the upload
// ring with a zeroed tail when a draw asks for more (`vertices` from the index range; 0: unknown).
BufferView BindVertexBuffer(const ShaderVertexInputBuffer& binding, uint32_t vertices = 0);

// An index buffer. Guest 8-bit indices are widened to 16 bits in the upload ring. The offset is
// aligned as Metal asks (a misaligned guest address is copied). Clamped: count may come back smaller.
struct IndexView {
	__unsafe_unretained id<MTLBuffer> buffer = nil; // nil: not mapped, skip the draw
	uint64_t     offset   = 0;
	MTLIndexType type     = MTLIndexTypeUInt16;
	uint32_t     count    = 0;
	uint64_t     address  = 0; // guest, 0 when widened/copied
};
// index_type: Prospero::IndexType (0 = 16 bit, 1 = 32 bit, 2 = 8 bit). restart: primitive restart is
// on (an 8-bit 0xff becomes Metal's 16-bit 0xffff).
IndexView BindIndexBuffer(uint64_t address, uint32_t count, uint32_t index_type, bool restart = false);
// The largest index + 1 in an index buffer (primitive-restart values skipped), for
// BindVertexBuffer; scans on the CPU: only small draws (count <= 64 Ki), else 0. 0 also while the
// GPU still writes the indices.
uint32_t IndexedVertexCount(uint64_t address, uint32_t count, uint32_t index_type);

#endif // __OBJC__

} // namespace Libs::Graphics::Psm

#endif // KYTY_GRAPHICS_PSM_VBUF_H_
