#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_PIPELINE_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_PIPELINE_H_

// psmetal: MTLRenderPipelineState / MTLDepthStencilState caches. Recording thread; pipelines are
// built on background threads.

#include "graphics/psm/psm_shader.h"

#include <cstdint>
#include <cstring>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::HW {
class Context;
struct BlendControl;
} // namespace Libs::Graphics::HW

namespace Libs::Graphics::Psm {

// Everything a render pipeline depends on. No padding may stay uninitialised: value-initialise.
struct PipelineKey {
	struct Blend {
		uint8_t write_mask = 0; // MTLColorWriteMask
		uint8_t enable     = 0;
		uint8_t src = 0, dst = 0, op = 0; // MTLBlendFactor / MTLBlendOperation
		uint8_t asrc = 0, adst = 0, aop = 0;
	};
	struct VertexBuffer {
		uint16_t stride = 0; // 0: constant
		uint8_t  step   = 0; // MTLVertexStepFunction
		uint8_t  used   = 0;
	};
	struct Attribute {
		uint16_t offset  = 0;
		uint8_t  format  = 0; // MTLVertexFormat; 0: unused
		uint8_t  binding = 0; // the Kyty binding b, at [[buffer(30 - b)]]
	};
	// variant. NPS5_PSM_SEEN: the pre-pass's draws that write which triangle they are, the later draws of one instance,
	// and the rest of the draws in the former's pass (nothing special, only not for the lists of pipelines).
	// NPS5_PSM_SPLIT_IN_PASS: the pixel function's outputs of two slots change places (| one << 8 | the other << 12).
	static constexpr uint32_t WritesIds = 1, OneInstance = 2, BesideIds = 3, SwapOutputs = 4;
	[[nodiscard]] uint32_t VariantKind() const { return variant & 0xffu; }
	[[nodiscard]] bool     OwnFunctions() const { return variant != 0 && VariantKind() != BesideIds; }
	static constexpr uint32_t MaxVertexBuffers = 24;
	static constexpr uint32_t MaxAttributes    = 31;

	uint64_t     vertex_key   = 0; // ShaderModule::key
	uint64_t     fragment_key = 0; // 0: none
	uint32_t     color_format[8] {};
	uint32_t     depth_format   = 0;
	uint32_t     stencil_format = 0;
	uint8_t      samples           = 1;
	uint8_t      topology          = 3; // MTLPrimitiveTopologyClass
	uint8_t      alpha_to_coverage = 0;
	uint8_t      mesh              = 0;
	uint32_t     variant           = 0; // 0: none
	Blend        blend[8] {};
	VertexBuffer buffers[MaxVertexBuffers] {};
	Attribute    attributes[MaxAttributes] {};
	uint32_t     reserved2 = 0;

	bool operator==(const PipelineKey& o) const { return std::memcmp(this, &o, sizeof(*this)) == 0; }
};
static_assert(std::is_trivially_copyable_v<PipelineKey>);
static_assert(std::has_unique_object_representations_v<PipelineKey>);

enum class PipelineState : uint8_t { Pending, Ready, Failed };

// Guest blend state -> the key's blend entry (write_mask is left alone). `blendable`: the format
// can blend (not an integer format).
void SetBlend(PipelineKey::Blend& out, const HW::BlendControl& control, bool enable);
[[nodiscard]] bool FormatIsInteger(uint32_t pixel_format);
// A fragment function's outputs (its reflection's color_type) do not go with the key's colour targets, whether or not
// it writes them: Metal has no such pipeline. A draw that leaves such a target alone can have a pass without it.
[[nodiscard]] bool OutputsMismatch(const PipelineKey& key, const OutputType (&outputs)[8]);
// A mesh pipeline of this vertex module failed because the shader's outputs exceed Metal's limit; `bytes`: what they
// are, 0 when that is not known.
[[nodiscard]] bool MeshTooLarge(uint64_t vertex_key, uint64_t& bytes);

struct DepthStencilKey {
	struct Face {
		uint8_t func = 7; // MTLCompareFunction
		uint8_t fail = 0, depth_fail = 0, pass = 0; // MTLStencilOperation
		uint8_t read_mask = 0, write_mask = 0;
		uint8_t pad[2] {};
	};
	uint8_t depth_func  = 7; // MTLCompareFunctionAlways
	uint8_t depth_write = 0;
	uint8_t stencil     = 0;
	uint8_t pad         = 0;
	Face    front, back;

	bool operator==(const DepthStencilKey& o) const {
		return std::memcmp(this, &o, sizeof(*this)) == 0;
	}
};
static_assert(std::has_unique_object_representations_v<DepthStencilKey>);

struct StencilRefs {
	uint32_t front = 0, back = 0;
};
// DB_DEPTH_CONTROL & co -> the key. depth_clear: DB_RENDER_CONTROL clears depth in this draw (no
// depth writes: the clear itself is the pass's load action).
DepthStencilKey MakeDepthStencil(const HW::Context& ctx, bool has_depth, bool has_stencil,
                                 StencilRefs& refs);

struct PipelineCounters {
	uint64_t requested = 0, ready = 0, failed = 0, pending = 0, compile_ns = 0;
	uint64_t archive_hits = 0;
	bool     archive_open = false;
};
PipelineCounters GetPipelineCounters();

// NPS5_PSM_ARCHIVE=1: binary archive in cache_dir ("" / null: none), one for each GPU and OS build: those of others are
// left alone. Render pipelines only (a compute pipeline in an archive crashes M5 + macOS 27.2).
void InitPipelines(const char* cache_dir); // once; again: ignored
void SavePipelines();                      // writes the archive when it grew (whole, then renamed)
// Nothing more is looked up in the archive (what it holds was built ahead): it leaves memory.
void ReleasePipelineArchive();
void ShutdownPipelines();

#ifdef __OBJC__
// nil: not there (yet): state tells. wait_ms: how long to wait for a new one (< 0: until done).
id<MTLRenderPipelineState> GetRenderPipeline(const PipelineKey& key, const ShaderModule* vertex,
                                             const ShaderModule* fragment, int64_t wait_ms,
                                             PipelineState& state);
// For a draw that does without it: nil until it is built, when nothing more urgent is (Jobs::Need::Spare). Nobody waits,
// so it counts as built ahead when a draw first has it. The recording thread.
id<MTLRenderPipelineState> SparePipeline(const PipelineKey& key, const ShaderModule* vertex, const ShaderModule* fragment);
id<MTLDepthStencilState>   GetDepthStencilState(const DepthStencilKey& key);
// Whether GetRenderPipeline has it without waiting (or for a list's, with Metal's cache on disk: within a
// millisecond). The recording thread.
[[nodiscard]] bool RenderPipelineBuilt(const PipelineKey& key);
// Builds a pipeline that a draw will ask for (NormalizeKey's form, psm_cache_state.h), on this
// thread; any thread. keep: it stays in memory for the draw (else in Metal's cache on disk only).
// False: it failed.
bool PreparePipeline(const PipelineKey& key, const ShaderModule* vertex, const ShaderModule* fragment, bool keep = true);
// The descriptor of a key (tests).
MTLRenderPipelineDescriptor* MakePipelineDescriptor(const PipelineKey& key, id<MTLFunction> vertex,
                                                    id<MTLFunction> fragment);
#endif

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_PIPELINE_H_
