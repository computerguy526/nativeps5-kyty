#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_DRAW_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_DRAW_H_

// psmetal: a guest draw packet -> a Metal draw. Plain C++ header (no Objective-C types): guest_gpu's
// seam includes it.

#include <cstdint>

namespace Libs::Graphics {

namespace HW {
class Context;
class UserConfig;
class Shader;
} // namespace HW

namespace Psm {

struct DrawArgs {
	enum class Kind : uint8_t {
		Auto,            // index_count = vertex count
		Indexed,         // index_addr, index_count, index_type
		AutoIndirect,    // args_addr: max_count records of VkDrawIndirectCommand, `stride` apart
		IndexedIndirect, // args_addr: max_count records of VkDrawIndexedIndirectCommand
	};
	Kind kind = Kind::Auto;

	// Direct draws.
	uint32_t index_count    = 0; // indices (Indexed) or vertices (Auto)
	uint32_t instance_count = 0;
	uint64_t index_addr     = 0; // guest address
	int32_t  base_vertex    = 0;
	uint32_t first_vertex   = 0; // Auto
	uint32_t first_instance = 0;
	// The offsets come from the packet (a CPU-read indirect record); otherwise from the draw state
	// (GE_INDX_OFFSET and the shader's offset SGPRs, resolved by Draw).
	bool     offsets_from_args = false;
	uint32_t render_target_slice_offset = 0;
	// Nonzero: the instance count is this guest dword, read by the GPU (instance_count is then 1).
	uint64_t gpu_instance_address = 0;

	// Prospero::IndexType: 0 = 16 bit, 1 = 32 bit, 2 = 8 bit. Both indexed kinds.
	uint32_t index_type = 0;

	// Indirect draws.
	uint64_t args_addr         = 0;
	uint32_t stride            = 0;
	uint32_t max_count         = 1;
	uint64_t count_addr        = 0; // nonzero: min(*count_addr, max_count) records
	uint64_t index_base_addr   = 0; // IndexedIndirect: INDEX_BASE
	uint32_t index_buffer_size = 0; // IndexedIndirect: elements
};

// CP thread, in packet order. False: the draw was not encoded (an unsupported case; counted and
// logged). An indirect caller may then read the record on the CPU and try a direct draw.
bool Draw(const HW::Context& ctx, const HW::UserConfig& user_config, const HW::Shader& shaders,
          const DrawArgs& args);

// Counters for psmlead's perf line; Reset-on-read.
struct DrawCounters {
	uint64_t draws             = 0; // encoded
	uint64_t skipped_compiling = 0; // dropped while a pipeline compiles in the background
	uint64_t apart             = 0; // in a pass of their own until the pipeline for a larger one is built
	uint64_t unsupported       = 0;
	uint64_t no_target         = 0; // nothing to draw into / no shader
	uint64_t pipelines_created = 0;
	uint64_t pipeline_compile_ns = 0;
	uint64_t pipeline_wait_ns    = 0; // draws waiting for shaders and pipelines
	uint64_t query_only        = 0; // left out: can write nothing (KYTY_OCCLUSION_QUERY_DRAW_SKIP)
	uint64_t switched_off      = 0; // left out: psm_draw_skip.h (KYTY_SCENE_SKIP_FILE, KYTY_DRAW_SKIP_*)
	uint64_t stage_reuse       = 0; // stages bound as by the draw before (no resolve)
	uint64_t mesh_draws        = 0;
	uint64_t indirect_draws    = 0;
	uint64_t encode_ns         = 0; // CPU time in Draw()
};
DrawCounters TakeDrawCounters();
// Draws encoded since the start, never reset (the level-start rule reads the difference per frame).
uint64_t DrawsEncodedTotal();

// At a flip: counters, background compiles and the periodic pipeline-archive save.
void DrawFrameEnd();
// At exit: writes the pipeline binary archive.
void DrawShutdown();

} // namespace Psm
} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_DRAW_H_
