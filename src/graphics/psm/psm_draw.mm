// psmetal: guest draw packets -> Metal draws (psm_draw.h).

#include "graphics/psm/psm_waitonce.h"
#include "graphics/psm/psm_draw.h"

#include "common/liveSwitch.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/viewportTransform.h"
#include "graphics/host_gpu/renderer/lodStatsEarlyDraw.h"
#include "graphics/host_gpu/renderer/occlusionDrawSkip.h"
#include "graphics/psm/psm.h"
#include "graphics/psm/psm_flightrec.h"
#include "graphics/psm/psm_drawapart.h"
#include "graphics/psm/psm_early_census.h"
#include "graphics/psm/psm_fe2verify.h"
#include "graphics/psm/psm_feedback_early.h"
#include "graphics/psm/psm_gputime_hooks.h"
#include "graphics/psm/psm_bind.h"
#include "graphics/psm/psm_cache_prepare.h"
#include "graphics/psm/psm_cache_state.h"
#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_dump.h"
#include "graphics/psm/psm_dissolve.h"
#include "graphics/psm/psm_draw_skip.h"
#include "graphics/psm/psm_draw_util.h"
#include "graphics/psm/psm_foliage.h"
#include "graphics/psm/psm_gpu_instances.h"
#include "graphics/psm/psm_guard.h"
#include "graphics/psm/psm_jobs.h"
#include "graphics/psm/psm_lodstats.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_mesh_bypass.h"
#include "graphics/psm/psm_mesh_dissolve.h"
#include "graphics/psm/psm_ngg.h"
#include "graphics/psm/psm_output_adapt.h"
#include "graphics/psm/psm_pass.h"
#include "graphics/psm/psm_pipeline.h"
#include "graphics/psm/psm_pointer_reads.h"
#include "graphics/psm/psm_program.h"
#include "graphics/psm/psm_records.h"
#include "graphics/psm/psm_seen.h"
#include "graphics/psm/psm_settings.h"
#include "graphics/psm/psm_shader.h"
#include "graphics/psm/psm_stage.h"
#include "graphics/psm/psm_sync.h"
#include "graphics/psm/psm_target.h"
#include "graphics/psm/psm_upscale.h"
#include "graphics/psm/psm_vbuf.h"
#include "graphics/shader/recompiler/ir/BindlessBindings.h"
#include "graphics/shader/recompiler/ir/passes/BindingLayout.h"
#include "graphics/shader/recompiler/ir/passes/WriteRangeAnalysis.h"
#include "graphics/shader/recompiler/CodegenOptions.h"
#include "graphics/shader/shaderCompiler.h"

#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include "graphics/psm/psm_depth_export.h"
#include <memory>
#include <mutex>
#include <unordered_set>
#include <type_traits>
#include <unordered_map>
#include <unistd.h>
#include <utility>
#include <vector>

namespace Libs::Graphics::Psm {

static std::atomic<uint64_t> g_draws_total {0}; // draws encoded since the start (the level-start rule, psm_level_start.h)
uint64_t                     DrawsEncodedTotal() { return g_draws_total.load(std::memory_order_relaxed); }

namespace {

namespace IR = ShaderRecompiler::IR;

// KYTY_DRAW_SKIP_VS / _PS (psm_draw_skip.h).
ProgramList  g_skip_vertex, g_skip_pixel;
Live::Switch g_skip_vertex_switch("KYTY_DRAW_SKIP_VS",
                                  [](const char* value) { return g_skip_vertex.Parse(value); });
Live::Switch g_skip_pixel_switch("KYTY_DRAW_SKIP_PS",
                                 [](const char* value) { return g_skip_pixel.Parse(value); });

uint64_t NowNs() {
	return ClockNs();
}

// Vulkan's clip space has y down and Metal's y up: a viewport of negative height turns it (the
// recompiler's SPIR-V is Vulkan's).
MTLViewport GuestViewport(const HW::Context& ctx, uint32_t index) {
	const auto&    guest   = ctx.GetScreenViewport().viewports[index];
	const uint32_t control = ShaderRecompiler::GetCodegenOptions().vte_cntl
	                             ? ctx.GetScreenViewport().transform_control
	                             : ViewportTransform::DefaultControl;
	const float xscale  = ViewportTransform::Scale<0>(control, guest.xscale);
	const float yscale  = ViewportTransform::Scale<1>(control, guest.yscale);
	const float zscale  = ViewportTransform::Scale<2>(control, guest.zscale);
	const float xoffset = ViewportTransform::Offset<0>(control, guest.xoffset);
	const float yoffset = ViewportTransform::Offset<1>(control, guest.yoffset);
	const float zoffset = ViewportTransform::Offset<2>(control, guest.zoffset);
	float       x = 0, y = 0, width = 16384, height = 16384;
	if (!ctx.GetClipControl().clip_disable) {
		x      = xoffset - xscale;
		y      = yoffset - yscale;
		width  = xscale * 2.0f;
		height = yscale * 2.0f;
	}
	MTLViewport out;
	out.originX = x;
	out.originY = y + height;
	out.width   = width;
	out.height  = -height;
	const float near = zoffset - (ctx.GetClipControl().dx_clip_space ? 0.0f : zscale);
	out.znear        = std::clamp(near, 0.0f, 1.0f);
	out.zfar         = std::clamp(zscale + zoffset, 0.0f, 1.0f);
	return out;
}

// --- shader stages (PipelineCache::GetGraphicsPrograms' static part) ------------------------------

bool DualSource(uint8_t factor) {
	switch (static_cast<Prospero::BlendFactor>(factor)) {
		case Prospero::BlendFactor::kSrc1Color:
		case Prospero::BlendFactor::kOneMinusSrc1Color:
		case Prospero::BlendFactor::kSrc1Alpha:
		case Prospero::BlendFactor::kOneMinusSrc1Alpha: return true;
		default: return false;
	}
}

// NPS5_PSM_NOOP_PS_STORES: one line per pixel program the word looked at (first 64).
void NoteNoopPs(uint64_t hash, bool writes, bool kept, uint64_t c0) {
	static std::mutex                   mutex;
	static std::unordered_set<uint64_t> seen;
	std::lock_guard                     lock(mutex);
	if (seen.size() >= 64 || !seen.insert(hash).second) {
		return;
	}
	std::fprintf(stderr, "[psm] noop ps: %016llx writes memory %d drawn %d (c0 %llx)\n", static_cast<unsigned long long>(hash),
	             writes ? 1 : 0, kept ? 1 : 0, static_cast<unsigned long long>(c0));
}

bool PixelShaderActive(const HW::Context& ctx, const HW::Shader& shaders) {
	const auto& sh = ctx.GetShaderRegisters();
	const auto& db = sh.db_shader_control;
	return shaders.GetPs().ps_regs.data_addr != 0 &&
	       ((ctx.GetRenderTargetMask() & sh.m_cbShaderMask) != 0 || db.shader_kill_enable ||
	        db.shader_z_export_enable || db.shader_mask_export_enable ||
	        db.shader_dual_export_enable || db.shader_execute_on_noop || sh.AlphaToMask());
}

void ApplyPixelState(const HW::Context& ctx, const HW::UserConfig& ucfg, bool mesh,
                     const PassInfo& pass, ShaderPixelInputInfo& info) {
	if (!mesh && Prospero::IsRectList(ucfg.GetPrimType())) {
		info.parameter_mode = ShaderPixelParameterMode::Rectangle;
	} else if (ctx.GetModeControl().provoking_vtx_last) {
		info.parameter_mode = ShaderPixelParameterMode::LastVertex;
	} else {
		info.parameter_mode = ShaderPixelParameterMode::FirstVertex;
	}
	const auto& blend    = ctx.GetBlendControl(0);
	const bool  blending = blend.enable && !ctx.GetRenderTarget(0).info.blend_bypass;
	info.alpha_blend_source   = ShaderAlphaBlendSource::None;
	info.dual_source_blending =
	    blending && (DualSource(blend.color_srcblend) || DualSource(blend.color_destblend) ||
	                 (blend.separate_alpha_blend &&
	                  (DualSource(blend.alpha_srcblend) || DualSource(blend.alpha_destblend))));
	if (info.dual_source_blending) {
		info.target_output_mode[1]    = info.target_output_mode[0];
		info.target_export_mapping[1] = info.target_export_mapping[0];
	}
	// Integer targets take integer outputs (Metal refuses the pipeline otherwise): the internal
	// export modes 7 (uint4) and 10 (int4) carry the raw bits (ApplyUint32Targets).
	for (uint32_t i = 0; i < 8; i++) {
		const auto mode = info.target_output_mode[i];
		const auto slot = ShaderPixelExportTarget(info.target_shader_mask, i);
		if (mode == 0 || slot >= 8 || !pass.color[slot].bound ||
		    !FormatIsInteger(pass.formats.color[slot])) {
			continue;
		}
		const bool sint =
		    ctx.GetRenderTarget(slot).info.channel_type == Prospero::ChannelType::kSInt;
		if (mode == 1 || mode == 2 || mode == 3 || mode == 9) {
			info.target_output_mode[i] = sint ? 10 : 7;
		}
	}
}

void ApplyClipSpace(const HW::Context& ctx, ShaderVertexInputInfo& info) {
	const auto&    clip    = ctx.GetClipControl();
	const bool     vte     = ShaderRecompiler::GetCodegenOptions().vte_cntl;
	const uint32_t control = vte ? ctx.GetScreenViewport().transform_control
	                             : ViewportTransform::DefaultControl;
	info.clip_space.vte_format = ViewportTransform::PackPositionFormat(control);
	if (!clip.clip_disable) {
		if (clip.user_clip_planes != 0) {
			if ((info.pa_cl_vs_out_cntl & 0xffffu) != 0) {
				Unsupported("user clip planes next to shader clip distances");
			} else {
				info.user_clip_planes = clip.user_clip_planes;
			}
		}
		return;
	}
	const auto& viewport           = ctx.GetScreenViewport().viewports[0];
	info.clip_space.scale[0]       = ViewportTransform::Scale<0>(control, viewport.xscale);
	info.clip_space.scale[1]       = ViewportTransform::Scale<1>(control, viewport.yscale);
	info.clip_space.offset[0]      = ViewportTransform::Offset<0>(control, viewport.xoffset);
	info.clip_space.offset[1]      = ViewportTransform::Offset<1>(control, viewport.yoffset);
	info.clip_space.half_extent[0] = 8192.0f;
	info.clip_space.half_extent[1] = 8192.0f;
	info.clip_space.enabled        = true;
}

// --- primitives ----------------------------------------------------------------------------------

struct Primitive {
	MTLPrimitiveType          type  = MTLPrimitiveTypeTriangle;
	MTLPrimitiveTopologyClass cls   = MTLPrimitiveTopologyClassTriangle;
	bool                      fan   = false; // triangle fan (one)
	bool                      quads = false; // a fan of 4 vertices per quad
	bool                      rects = false;
};

bool GuestPrimitive(Prospero::PrimitiveType type, Primitive& out) {
	switch (type) {
		case Prospero::PrimitiveType::kPointList:
			out.type = MTLPrimitiveTypePoint;
			out.cls  = MTLPrimitiveTopologyClassPoint;
			return true;
		case Prospero::PrimitiveType::kLineList:
			out.type = MTLPrimitiveTypeLine;
			out.cls  = MTLPrimitiveTopologyClassLine;
			return true;
		case Prospero::PrimitiveType::kLineStrip:
			out.type = MTLPrimitiveTypeLineStrip;
			out.cls  = MTLPrimitiveTopologyClassLine;
			return true;
		case Prospero::PrimitiveType::kTriList: return true;
		case Prospero::PrimitiveType::kTriFan:
		case Prospero::PrimitiveType::kPolygon: out.fan = true; return true;
		case Prospero::PrimitiveType::kTriStrip: out.type = MTLPrimitiveTypeTriangleStrip; return true;
		case Prospero::PrimitiveType::kRectList:
		case Prospero::PrimitiveType::kRectListLegacy: out.rects = true; return true;
		case Prospero::PrimitiveType::kQuadListLegacy: out.quads = true; return true;
		case Prospero::PrimitiveType::kNone: return false;
		case Prospero::PrimitiveType::kPatch: Unsupported("tessellated draw"); return false;
		default: Unsupported("primitive type"); return false;
	}
}

bool ReadGuestIndices(uint64_t address, uint32_t count, uint32_t type, std::vector<uint32_t>& out) {
	const uint32_t size = type == 1 ? 4 : (type == 2 ? 1 : 2);
	if (count > (1u << 22u)) {
		return false;
	}
	(void)Memory::ReadbackRange(address, uint64_t {count} * size);
	std::vector<uint8_t> bytes(uint64_t {count} * size);
	if (!Memory::Read(address, bytes.data(), bytes.size())) {
		return false;
	}
	out.resize(count);
	for (uint32_t i = 0; i < count; i++) {
		if (size == 4) {
			std::memcpy(&out[i], bytes.data() + i * 4u, 4);
		} else if (size == 2) {
			uint16_t v = 0;
			std::memcpy(&v, bytes.data() + i * 2u, 2);
			out[i] = v;
		} else {
			out[i] = bytes[i];
		}
	}
	return true;
}

// ResolveDrawOffsets (renderDraw.cpp).
void DrawOffsets(uint32_t index_offset, const ShaderVertexInputInfo& info, int32_t& vertex,
                 uint32_t& instance) {
	vertex   = static_cast<int32_t>(index_offset);
	instance = 0;
	if (!info.fetch_embedded || !info.stage) {
		return;
	}
	const auto& program = *info.stage.program;
	const auto& data    = info.stage.resources->user_data;
	const auto  read    = [&](int32_t sgpr, uint32_t& value) {
		if (sgpr >= static_cast<int32_t>(program.user_data_base)) {
			const auto index = static_cast<uint32_t>(sgpr) - program.user_data_base;
			if (index < data.size()) {
				value = data[index];
			}
		}
	};
	if (index_offset == 0) {
		uint32_t value = 0;
		read(program.info.vertex_offset_sgpr, value);
		vertex = static_cast<int32_t>(value);
	}
	read(program.info.instance_offset_sgpr, instance);
}

// --- the recording state of the open encoder -----------------------------------------------------

struct EncoderState {
	uint64_t serial = 0;
	__unsafe_unretained id<MTLRenderPipelineState> pipeline = nil;
	__unsafe_unretained id<MTLDepthStencilState>   depth_stencil = nil;
	MTLViewport    viewports[16] {};
	MTLScissorRect scissors[16] {};
	uint32_t       viewport_count = 0;
	int            cull = -1, winding = -1, clip = -1;
	float          bias[3] {};
	bool           bias_set = false;
	float          blend[4] {};
	bool           blend_set = false;
	uint32_t       stencil_front = 0, stencil_back = 0;
	bool           stencil_set = false;
	struct {
		__unsafe_unretained id<MTLBuffer> buffer = nil;
		uint64_t                          offset = 0;
	} vertex[PipelineKey::MaxVertexBuffers];
};

// --- statics --------------------------------------------------------------------------------------

// The resources a stage was bound with last, and its argument block.
struct StageSlot {
	StagePrep     prep; // what `bind` was resolved from
	StageBindings bind;
	uint64_t      pass = 0; // PassSerial() of the draw that used it; 0: not to be used again
};

// A draw between its two halves (PrepareDraw, EncodeDraw). The programs' infos point into it.
struct DrawJob {
	ShaderVertexInputInfo vertex_info;
	ShaderPixelInputInfo  pixel_info;
	StagePrep             vertex_prep, pixel_prep;
	PassInfo              pass;
	Primitive             primitive;
	const Program*        vertex      = nullptr;
	const Program*        pixel       = nullptr;
	const Program*        counting    = nullptr; // pixel's twin with the mip statistics, where the draw asks for it
	uint64_t              vertex_hash = 0;
	uint64_t              programs    = 0; // a key of both stages' guest programs
	ShaderParams          vertex_params, pixel_params; // between PrepareInputs and PreparePrograms
	bool                  ps_active   = false;
	bool                  noop_ps     = false; // prepared only for NPS5_PSM_NOOP_PS_STORES
	bool                  query_only  = false; // NPS5_PSM_QUERY_SKIP=2: it would have been left out
	// NPS5_PSM_SPLIT_IN_PASS: the draw once more in the same pass, with the pixel program's output of slot `twice` in
	// slot `twice_to`. 0: not.
	uint8_t               twice = 0, twice_to = 0, twice_mask = 0;
	// A queued draw's own copies (psm_stage.h).
	uint32_t       barriers = 0; // Sync::BarrierKinds (bits) before it
	DrawArgs       args;
	HW::Context    ctx;
	HW::UserConfig ucfg;
	// NPS5_PSM_THREADS=3: and these (split: of PrepareInputs, 0 for a queued draw).
	HW::Shader shaders;
	bool       skip           = false; // there is nothing to draw
	bool       whole          = false; // it is prepared by the stage
	bool       probe_dissolve = false; // NPS5_PSM_MESH_BYPASS=2: record GPU output in Mode4 probe ring
};

struct DrawState {
	DrawJob               job; // of a draw that is encoded at once
	StageSlot             vertex_slot, pixel_slot;
	EncoderState          encoder;
	DrawCounters          counters; // EncodeDraw's
	DrawCounters          prepared; // PrepareDraw's: unsupported, no_target, encode_ns
	DrawCounters          prepared_ahead; // and on the thread that prepares for the stage
	std::vector<uint32_t> guest_indices, fan_indices;
	std::vector<MeshSegment> mesh_segments; // the runs between a mesh draw's restart markers
	std::unordered_map<uint64_t, ShaderModule*> modules; // program id ^ variant
	std::mutex                             large_mutex;
	std::unordered_map<uint64_t, uint32_t> large_meshes; // guest shader -> the most primitives a group of it may have
	std::atomic<bool>                      large_any {false}; // large_meshes holds one
	KnownPrograms                          query_programs; // write no memory (NPS5_PSM_QUERY_SKIP)
	uint64_t              pipelines_seen = 0, pipeline_ns_seen = 0;
	uint64_t              frame = 0;
	bool                  initialized = false;
};

DrawState& D() {
	static auto* state = new DrawState;
	return *state;
}

// The outputs of a mesh threadgroup of this shader are `bytes` (0: not known), more than Metal takes: draws prepared
// from now on use smaller groups. (Those on their way find the same, and change nothing.) False: they cannot.
bool LimitMesh(DrawState& d, uint64_t shader, const ShaderMeshInputInfo& mesh, uint64_t bytes) {
	const auto primitives = FitMesh(mesh, bytes);
	if (primitives == 0) {
		return false;
	}
	const std::lock_guard lock(d.large_mutex);
	auto&                 known = d.large_meshes[shader];
	if (known == 0 || primitives < known) {
		known = primitives;
		d.large_any.store(true, std::memory_order_release);
		PSM_LOG("mesh shader %016llx: %llu bytes are over Metal's output size: %u primitives a group instead of %u",
		        static_cast<unsigned long long>(shader), static_cast<unsigned long long>(bytes), primitives,
		        mesh.primitives_per_group);
	}
	return true;
}

// How long a draw waits for a pipeline or shader that is not there yet: until it is built, or for
// targets drawn every frame within NPS5_PSM_PIPE_BUDGET_MS a frame (default 6), see PipelineBudget.
// NPS5_PSM_PIPE_WAIT_MS fixes it for every draw (-1: until built; 0: never wait), or the profile's
// KYTY_PIPELINE_SKIP=0 (Settings::DrawWaitMs).
constexpr int64_t NoFixedWait = Settings::NoFixedWait;
int64_t           FixedWaitMs() {
	static const int64_t ms =
	    Settings::DrawWaitMs(std::getenv("NPS5_PSM_PIPE_WAIT_MS"), std::getenv("KYTY_PIPELINE_SKIP"),
	                         std::getenv("KYTY_PIPELINE_TAKE_TIMEOUT_MS"));
	return ms;
}

PipelineBudget& Budget() {
	static auto* budget = new PipelineBudget(
	    static_cast<uint64_t>(std::max<int64_t>(EnvInt("NPS5_PSM_PIPE_BUDGET_MS", 6), 0)) * 1000000u);
	return *budget;
}

// Waits for `module` (wait_ns < 0: until it is built). Returns whether it is ready.
bool WaitModule(const ShaderModule* module, int64_t wait_ns) {
	const auto pending = [&] {
		return module->state.load(std::memory_order_acquire) == ShaderState::Pending;
	};
	static const bool wait_once = [] {
		const bool on = WaitOnce::ParseOn(std::getenv("NPS5_PSM_WAIT_ONCE"));
		if (on) PSM_LOG("draw: NPS5_PSM_WAIT_ONCE: a module whose wait ran out once is not waited for again until it is built");
		return on;
	}();
	wait_ns = WaitOnce::WaitNs(wait_once, module->waited_out.load(std::memory_order_relaxed), wait_ns);
	if (pending() && wait_ns != 0) {
		auto&          d     = D();
		const uint64_t begin = NowNs();
		// Built until then, or Metal's compiler is gone: nothing more to wait for.
		Jobs::WaitScope waiting;
		RaiseShaderModule(module);
		const uint64_t limit = wait_ns < 0 ? uint64_t {30} * 1000000000u : static_cast<uint64_t>(wait_ns);
		while (pending() && NowNs() - begin < limit) {
			usleep(100);
		}
		const uint64_t waited = NowNs() - begin;
		if (WaitOnce::RanOut(wait_ns, waited, limit, pending()) && !module->waited_out.exchange(true, std::memory_order_relaxed)) {
			PSM_LOG("draw: a wait of %.1f s for shader %016llx ran out; %s", static_cast<double>(waited) / 1e9,
			        static_cast<unsigned long long>(module->record.guest), wait_once ? "its draws are left out until it is built" : "later draws wait again");
		}
		d.counters.pipeline_wait_ns += waited;
		Budget().Spend(waited);
	}
	return module->state.load(std::memory_order_acquire) == ShaderState::Ready;
}

// Whether both stages read their argument block and push constants alike.
bool SameArguments(const ShaderReflection& a, const ShaderReflection& b) {
	return a.slot_count == b.slot_count && a.sizes_slot == b.sizes_slot && a.uses_bindless == b.uses_bindless && a.uses_push == b.uses_push &&
	       std::ranges::equal(a.bindings, b.bindings, [](const SlotBinding& x, const SlotBinding& y) {
		       return x.kind == y.kind && x.cls == y.cls && x.slot == y.slot && x.count == y.count;
	       });
}

// spare: the draw does without it until it is built.
ShaderModule* Module(const Program& program, uint32_t flags, uint32_t missing_inputs, bool spare = false) {
	auto&          d   = D();
	const uint64_t key = program.id ^ (program.guest_key * 0x94d049bb133111ebull) ^ (uint64_t {flags} * 0x9e3779b97f4a7c15ull) ^
	                     (uint64_t {missing_inputs} * 0xc2b2ae3d27d4eb4full) ^
	                     (static_cast<uint64_t>(program.stage) << 60u);
	auto& slot = d.modules[key];
	if (slot == nullptr) {
		// The guest's hash is for psm_shader's list of shaders that hang the GPU (they come back
		// Failed and their draws are skipped).
		slot = GetShaderModule(program.spirv, program.stage, program.id, flags, false, missing_inputs,
		                       program.info.shader_hash, program.guest_key, spare);
	}
	return slot;
}

// A draw's vertex buffers and the key's vertex layout.
bool BindVertexInput(const ShaderVertexInputInfo& info, const ShaderModule& module, PipelineKey& key,
                     BufferView (&views)[PipelineKey::MaxVertexBuffers]) {
	if (module.refl.attributes == 0 || info.buffers_num == 0) {
		return true;
	}
	if (info.buffers_num > static_cast<int>(PipelineKey::MaxVertexBuffers)) {
		Unsupported("more than 24 vertex buffers");
		return false;
	}
	for (int b = 0; b < info.buffers_num; b++) {
		const auto& buffer = info.buffers[b];
		uint32_t    end    = 0;
		bool        used   = false;
		for (int a = 0; a < buffer.attr_num; a++) {
			const auto index = buffer.attr_indices[a];
			if (index < 0 || index >= static_cast<int>(PipelineKey::MaxAttributes) ||
			    (module.refl.attributes & (1u << index)) == 0) {
				continue;
			}
			const auto& resource   = info.resources[index];
			const auto  compiled   = info.stage.program->info.vertex_fetch_components[index];
			const auto  components = compiled != 0 ? static_cast<uint32_t>(compiled)
			                                       : static_cast<uint32_t>(std::clamp(
			                                             info.resources_dst[index].registers_num, 1, 4));
			auto guest = resource.Format();
			if (resource.RawFormat() == 113) {
				guest = Prospero::BufferFormat::k32_32_32_32Float;
			} else if (resource.RawFormat() == 121) {
				guest = Prospero::BufferFormat::k16_16Float;
			}
			const auto format = VertexFormat(guest, components);
			if (format.format == 0) {
				Unsupported("vertex attribute format");
				return false;
			}
			// A scaled format is its integer twin: Metal converts an integer vertex format for a
			// float attribute.
			auto& attribute   = key.attributes[index];
			attribute.format  = static_cast<uint8_t>(format.format);
			attribute.offset  = static_cast<uint16_t>(buffer.attr_offsets[a]);
			attribute.binding = static_cast<uint8_t>(b);
			end               = std::max(end, buffer.attr_offsets[a] + format.bytes);
			used              = true;
		}
		if (!used) {
			continue;
		}
		auto& layout = key.buffers[b];
		layout.used  = 1;
		if (buffer.stride == 0) {
			layout.stride = static_cast<uint16_t>((end + 3u) & ~3u);
			layout.step   = MTLVertexStepFunctionConstant;
		} else {
			layout.stride = static_cast<uint16_t>(buffer.stride);
			layout.step   = buffer.fetch_index != 0 ? MTLVertexStepFunctionPerInstance
			                                        : MTLVertexStepFunctionPerVertex;
		}
		views[b] = BindVertexBuffer(buffer);
	}
	// Attributes the shader reads but no buffer holds: Metal needs every one described.
	for (uint32_t i = 0; i < PipelineKey::MaxAttributes; i++) {
		if ((module.refl.attributes & (1u << i)) != 0 && key.attributes[i].format == 0) {
			Unsupported("vertex attribute without a buffer");
			return false;
		}
	}
	return true;
}

// Keep the full raster state in es for a possible continuation. Scale after
// jitter, including negative viewport heights, leaving the depth range alone.
void SetReducedRaster(id<MTLRenderCommandEncoder> encoder, const EncoderState& es, uint32_t divisor) {
	// The low-res gate excludes shaders that select multiple viewports.
	auto v = es.viewports[0];
	v.originX /= divisor;
	v.originY /= divisor;
	v.width /= divisor;
	v.height /= divisor;
	const auto& r = es.scissors[0];
	const auto x = Dissolve::ReduceSpan(r.x, r.width, divisor);
	const auto y = Dissolve::ReduceSpan(r.y, r.height, divisor);
	const MTLScissorRect scissor {x.origin, y.origin, x.length, y.length};
	[encoder setViewport:v];
	[encoder setScissorRect:scissor];
}

// A second draw may already have resolved new stages when it proves this
// isn't a single-draw pass. Preserve the resolved bindings in reusable slots.
// The encoder cache itself is unchanged until after BeginOrContinue returns.
struct DissolveReplay {
	StageBindings vertex, pixel;
	uint32_t push[32];
	bool mesh, vertex_push, pixel_push;
	ShaderMeshInputInfo shape;
	MeshDraw mesh_draw;
	decltype(ShaderModule::refl.workgroup) threads;
	IndexView index;
	int64_t base;
	uint32_t count, first, first_instance;
};

DissolveReplay& ReplayState() {
	static DissolveReplay replay;
	return replay;
}

void RebindDissolve(id<MTLRenderCommandEncoder> encoder) {
	const auto& es = D().encoder;
	auto& r = ReplayState();
	[encoder setViewports:es.viewports count:es.viewport_count];
	[encoder setScissorRects:es.scissors count:es.viewport_count];
	[encoder setCullMode:static_cast<MTLCullMode>(es.cull)];
	[encoder setFrontFacingWinding:static_cast<MTLWinding>(es.winding)];
	[encoder setDepthClipMode:static_cast<MTLDepthClipMode>(es.clip)];
	[encoder setDepthBias:es.bias[0] slopeScale:es.bias[1] clamp:es.bias[2]];
	[encoder setBlendColorRed:es.blend[0] green:es.blend[1] blue:es.blend[2] alpha:es.blend[3]];
	[encoder setDepthStencilState:es.depth_stencil];
	[encoder setRenderPipelineState:es.pipeline];
	ApplyStage(encoder, r.mesh ? EncoderStage::Mesh : EncoderStage::Vertex, r.vertex);
	ApplyStage(encoder, EncoderStage::Fragment, r.pixel);
	for (uint32_t b = 0; b < PipelineKey::MaxVertexBuffers; ++b) {
		const auto& v = es.vertex[b];
		if (v.buffer) [encoder setVertexBuffer:v.buffer offset:v.offset atIndex:VertexBufferTop - b];
	}
	if (r.mesh) [encoder setMeshBytes:r.push length:PushConstantBytes atIndex:PushBufferIndex];
	else if (r.vertex_push) [encoder setVertexBytes:r.push length:PushConstantBytes atIndex:PushBufferIndex];
	if (r.pixel_push) [encoder setFragmentBytes:r.push length:PushConstantBytes atIndex:PushBufferIndex];
}

// Keep the converted record intact until FinishDissolve knows whether the pass stood alone.
Memory::UploadRef ExpandMeshDissolve(const Memory::UploadRef& source, const Dissolve::Options& options) {
	static_assert(MeshIndirectBytes == 36 * sizeof(uint32_t) && MeshIndirectPushOffset == 16);
	static NSString* const code = [NSString stringWithUTF8String:MeshDissolve::Kernel(options.tail_budget != 0).c_str()];
	auto pipeline = Compute::BuiltinPipeline("psm_mesh_dissolve", code, @"psm_mesh_dissolve");
	if (!pipeline) return {};
	constexpr uint32_t slots = MeshDissolve::Bins + 1;
	auto out = Memory::Alloc(slots * MeshIndirectBytes, 16);
	if (!out.buffer) return {};
	const MeshDissolve::Params params {options.stride, Dissolve::Minimum(options.tail_budget)};
	auto encoder = ComputeEncoder();
	Sync::BeforeDispatch(encoder, true); // order after EncodeMeshIndirect on concurrent encoders
	[encoder setComputePipelineState:pipeline];
	[encoder setBuffer:source.buffer offset:source.offset atIndex:0];
	[encoder setBuffer:out.buffer offset:out.offset atIndex:1];
	[encoder setBytes:&params length:sizeof(params) atIndex:2];
	[encoder dispatchThreads:MTLSizeMake(slots, 1, 1) threadsPerThreadgroup:MTLSizeMake(slots, 1, 1)];
	return out;
}

struct MeshDissolveReplay {
	Memory::UploadRef full, reduced;
	MTLSize threads;
};
MeshDissolveReplay& MeshReplay() {
	static MeshDissolveReplay replay;
	return replay;
}

void IssueMeshDissolve(id<MTLRenderCommandEncoder> encoder, const Dissolve::Decision& decision, uint32_t, bool) {
	const auto& r = MeshReplay();
	const auto selection = MeshDissolve::Select(decision);
	const auto& records = selection.reduced ? r.reduced : r.full;
	for (uint32_t i = 0; i < selection.runs; ++i) {
		const auto offset = records.offset + (selection.first + i) * MeshIndirectBytes;
		[encoder setMeshBuffer:records.buffer offset:offset + MeshIndirectPushOffset atIndex:PushBufferIndex];
		[encoder drawMeshThreadgroupsWithIndirectBuffer:records.buffer indirectBufferOffset:offset
		                   threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1) threadsPerMeshThreadgroup:r.threads];
	}
}

void IssueDissolve(id<MTLRenderCommandEncoder> encoder, const Dissolve::Decision& decision, uint32_t total, bool rebind) {
	auto& r = ReplayState();
	if (rebind) RebindDissolve(encoder);
	decision.IssueRanges(total, [&](uint32_t offset, uint32_t n) {
		if (r.mesh) {
			if (n != r.mesh_draw.instance_count || r.mesh_draw.first_instance != r.first_instance + offset) {
				r.mesh_draw.first_instance = r.first_instance + offset;
				r.mesh_draw.instance_count = n;
				MeshPush(r.mesh_draw, r.push, r.shape.split_groups != 0);
				[encoder setMeshBytes:r.push length:PushConstantBytes atIndex:PushBufferIndex];
			}
			EncodeMesh(encoder, r.shape, r.mesh_draw, r.threads);
		} else if (r.index.buffer) {
			[encoder drawIndexedPrimitives:MTLPrimitiveTypePoint indexCount:r.count indexType:r.index.type
			                   indexBuffer:r.index.buffer indexBufferOffset:r.index.offset instanceCount:n
			                    baseVertex:r.base baseInstance:(r.first_instance + offset)];
		} else {
			[encoder drawPrimitives:MTLPrimitiveTypePoint vertexStart:r.first vertexCount:1
			          instanceCount:n baseInstance:(r.first_instance + offset)];
		}
	});
	r.index = {};
}

void SetRasterState(id<MTLRenderCommandEncoder> encoder, EncoderState& es, const HW::Context& ctx,
                    const HW::UserConfig& ucfg, const ActivePass& active, const PassInfo& pass,
                    bool indexed_viewports, const float (&move)[2], bool& empty, uint32_t divisor) {
	const auto& vp    = ctx.GetScreenViewport();
	const auto  count = indexed_viewports ? 16u : 1u;

	MTLViewport    viewports[16];
	MTLScissorRect scissors[16];
	empty = true;
	for (uint32_t i = 0; i < count; i++) {
		viewports[i] = GuestViewport(ctx, i);
		viewports[i].originX += move[0];
		viewports[i].originY += move[1];
		const auto rect =
		    FinalScissor(vp, ctx.GetScanModeControl(), i, active.width, active.height);
		scissors[i] = {static_cast<NSUInteger>(rect.left), static_cast<NSUInteger>(rect.top),
		               static_cast<NSUInteger>(rect.right - rect.left),
		               static_cast<NSUInteger>(rect.bottom - rect.top)};
		if (viewports[i].width == 0.0) {
			viewports[i].width = 1.0;
			scissors[i]        = {0, 0, 0, 0};
		}
		if (active.depth_clear_in_draw) {
			viewports[i].znear = viewports[i].zfar =
			    std::clamp(pass.depth.depth_clear_value, 0.0f, 1.0f);
		}
		empty = empty && scissors[i].width == 0;
	}
	if (empty) {
		return;
	}
	if (divisor) [[unlikely]] {
		es.viewport_count = count;
		std::memcpy(es.viewports, viewports, sizeof(MTLViewport) * count);
		std::memcpy(es.scissors, scissors, sizeof(MTLScissorRect) * count);
		SetReducedRaster(encoder, es, divisor);
	} else {
		if (es.viewport_count != count ||
		    std::memcmp(es.viewports, viewports, sizeof(MTLViewport) * count) != 0) {
			[encoder setViewports:viewports count:count];
			std::memcpy(es.viewports, viewports, sizeof(MTLViewport) * count);
		}
		if (es.viewport_count != count ||
		    std::memcmp(es.scissors, scissors, sizeof(MTLScissorRect) * count) != 0) {
			[encoder setScissorRects:scissors count:count];
			std::memcpy(es.scissors, scissors, sizeof(MTLScissorRect) * count);
		}
		es.viewport_count = count;
	}

	const auto& mode = ctx.GetModeControl();
	const bool  rect = Prospero::IsRectList(ucfg.GetPrimType());
	const int   cull = rect || (mode.cull_front && mode.cull_back) ? MTLCullModeNone
	                   : mode.cull_back                            ? MTLCullModeBack
	                   : mode.cull_front                           ? MTLCullModeFront
	                                                               : MTLCullModeNone;
	if (es.cull != cull) {
		[encoder setCullMode:static_cast<MTLCullMode>(cull)];
		es.cull = cull;
	}
	const int winding = mode.face ? MTLWindingClockwise : MTLWindingCounterClockwise;
	if (es.winding != winding) {
		[encoder setFrontFacingWinding:static_cast<MTLWinding>(winding)];
		es.winding = winding;
	}
	const int clip =
	    ctx.GetClipControl().IsZClipEnabled() ? MTLDepthClipModeClip : MTLDepthClipModeClamp;
	if (es.clip != clip) {
		[encoder setDepthClipMode:static_cast<MTLDepthClipMode>(clip)];
		es.clip = clip;
	}

	const auto& offset    = ctx.GetPolyOffset();
	const bool  use_front = mode.poly_offset_front_enable && !mode.cull_front;
	const bool  use_back  = mode.poly_offset_back_enable && !mode.cull_back;
	float       bias[3] {}; // constant, slope, clamp
	if (use_front || use_back) {
		bias[0] = use_front ? offset.front_offset : offset.back_offset;
		bias[1] = (use_front ? offset.front_scale : offset.back_scale) / 16.0f;
		bias[2] = offset.clamp;
		if (!offset.db_is_float_fmt && pass.formats.depth == MTLPixelFormatDepth16Unorm) {
			bias[0] = std::ldexp(bias[0], 16 + offset.neg_num_db_bits);
		}
	}
	if (!es.bias_set || std::memcmp(es.bias, bias, sizeof(bias)) != 0) {
		[encoder setDepthBias:bias[0] slopeScale:bias[1] clamp:bias[2]];
		std::memcpy(es.bias, bias, sizeof(bias));
		es.bias_set = true;
	}

	const auto& color    = ctx.GetBlendColor();
	const float blend[4] = {color.red, color.green, color.blue, color.alpha};
	if (!es.blend_set || std::memcmp(es.blend, blend, sizeof(blend)) != 0) {
		[encoder setBlendColorRed:blend[0] green:blend[1] blue:blend[2] alpha:blend[3]];
		std::memcpy(es.blend, blend, sizeof(blend));
		es.blend_set = true;
	}
}

void SetDepthState(id<MTLRenderCommandEncoder> encoder, EncoderState& es, const HW::Context& ctx,
                   const ActivePass& active, const PassInfo& pass) {
	StencilRefs refs;
	const bool  has_depth   = active.has_depth && pass.depth.bound;
	const bool  has_stencil = active.has_stencil && pass.depth.bound && pass.depth.has_stencil;
	auto        key         = MakeDepthStencil(ctx, has_depth, has_stencil, refs);
	if (active.depth_clear_in_draw) {
		key.depth_func  = MTLCompareFunctionAlways;
		key.depth_write = 1;
	}
	if (active.stencil_clear_in_draw) {
		key.stencil          = 1;
		key.front            = {};
		key.front.func       = MTLCompareFunctionAlways;
		key.front.pass       = MTLStencilOperationReplace;
		key.front.fail       = MTLStencilOperationReplace;
		key.front.depth_fail = MTLStencilOperationReplace;
		key.front.read_mask  = 0xff;
		key.front.write_mask = 0xff;
		key.back             = key.front;
		refs.front = refs.back = pass.depth.stencil_clear_value;
	}
	id<MTLDepthStencilState> state = GetDepthStencilState(key);
	if (es.depth_stencil != state) {
		[encoder setDepthStencilState:state];
		es.depth_stencil = state;
	}
	if (key.stencil != 0 &&
	    (!es.stencil_set || es.stencil_front != refs.front || es.stencil_back != refs.back)) {
		[encoder setStencilFrontReferenceValue:refs.front backReferenceValue:refs.back];
		es.stencil_front = refs.front;
		es.stencil_back  = refs.back;
		es.stencil_set   = true;
	}
}

// NPS5_PSM_INDEX_STATS=<frame> (off): how many vertices that frame's triangle lists make the GPU shade. Apple's keeps about
// the last 32 (M6: a grid indexed in columns of up to 30 cells is shaded once, in columns of 40 twice).
void NoteIndices(const DrawState& d, const DrawArgs& args, uint64_t vertex, uint32_t instances, bool blended, bool depth_only) {
	static const int64_t wanted = EnvInt("NPS5_PSM_INDEX_STATS", -1);
	static bool          done   = wanted < 0;
	if (done || static_cast<int64_t>(d.frame) < wanted) [[likely]] {
		return;
	}
	struct Sum {
		uint64_t draws = 0, triangles = 0, distinct = 0, shaded = 0; // the last three times the instances
		void     Add(const Sum& o, uint64_t times) {
			draws += o.draws, triangles += o.triangles * times, distinct += o.distinct * times, shaded += o.shaded * times;
		}
	};
	struct List {
		Sum      sum;
		uint64_t bytes = 0;
	};
	static std::unordered_map<uint64_t, Sum>                   programs;
	static std::unordered_map<uint64_t, List>                  lists;
	static Sum                                                 groups[3]; // depth only, colour, blended
	static int64_t                                             frame = -1;
	static const auto line = [](const char* what, const Sum& s) {
		PSM_LOG("indices: %s: %llu draws, %.3f M triangles, distinct vertices a triangle %.3f, shaded %.3f", what, static_cast<unsigned long long>(s.draws),
		        double(s.triangles) / 1e6, double(s.distinct) / double(std::max<uint64_t>(s.triangles, 1)), double(s.shaded) / double(std::max<uint64_t>(s.triangles, 1)));
	};
	if (frame >= 0 && static_cast<int64_t>(d.frame) != frame) {
		done = true;
		uint64_t bytes = 0;
		for (const auto& [key, list]: lists) bytes += list.bytes;
		PSM_LOG("indices: frame %lld: %zu different lists, %.2f MB", static_cast<long long>(frame), lists.size(), double(bytes) / 1e6);
		static const char* const names[3] = {"depth only", "colour", "blended"};
		for (int i = 0; i < 3; i++) line(names[i], groups[i]);
		std::vector<std::pair<uint64_t, Sum>> order(programs.begin(), programs.end());
		std::ranges::sort(order, [](const auto& a, const auto& b) { return a.second.shaded > b.second.shaded; });
		for (size_t i = 0; i < order.size() && i < 24; i++) {
			char name[24];
			std::snprintf(name, sizeof(name), "vs %016llx", static_cast<unsigned long long>(order[i].first));
			line(name, order[i].second);
		}
		return;
	}
	frame = static_cast<int64_t>(d.frame);
	if (args.kind != DrawArgs::Kind::Indexed || args.index_type > 1 || args.index_count < 3 || args.index_count > 1u << 22u) {
		return;
	}
	const uint32_t size = args.index_type == 0 ? 2 : 4;
	auto&          list = lists[args.index_addr ^ uint64_t {args.index_count} << 44u ^ uint64_t {size} << 40u];
	if (list.bytes == 0) {
		list.bytes = uint64_t {args.index_count} * size;
		std::vector<uint8_t> data(list.bytes);
		if (!Memory::Read(args.index_addr, data.data(), data.size())) {
			return;
		}
		std::unordered_map<uint32_t, uint64_t> when; // the index -> the number of vertices shaded when it was last one of them
		auto&                                  s = list.sum;
		for (uint32_t i = 0; i < args.index_count / 3 * 3; i++) {
			uint32_t index = 0;
			std::memcpy(&index, data.data() + size_t {i} * size, size);
			const auto [it, first] = when.try_emplace(index, 0);
			if (first || s.shaded - it->second >= 32) {
				it->second = ++s.shaded;
			}
		}
		s.triangles = args.index_count / 3;
		s.distinct  = when.size();
		s.draws     = 1;
	}
	programs[vertex].Add(list.sum, instances);
	groups[blended ? 2 : depth_only ? 0 : 1].Add(list.sum, instances);
}

// NPS5_PSM_DRAWLOG=n: n draws, one line each, from frame NPS5_PSM_DRAWLOG_FRAME (default 0) on.
bool DrawLogTake(const DrawState& d) {
	static int64_t       left  = EnvInt("NPS5_PSM_DRAWLOG", 0);
	static const int64_t first = EnvInt("NPS5_PSM_DRAWLOG_FRAME", 0);
	if (DumpBusy()) {
		return true;
	}
	if (left <= 0 || static_cast<int64_t>(d.frame) < first) {
		return false;
	}
	left--;
	return true;
}

void LogDraw(const HW::Context& ctx, const HW::UserConfig& ucfg, const DrawArgs& args,
             const DrawState& d, const DrawJob& job, const ActivePass& active, const char* what) {
	// NPS5_PSM_DRAWLOG_VS=<hex hash> (diagnostic): only the draws of that vertex program are logged (and counted).
	static const uint64_t only_vs = [] {
		const char* v = std::getenv("NPS5_PSM_DRAWLOG_VS");
		return v != nullptr && *v != 0 ? std::strtoull(v, nullptr, 16) : 0ull;
	}();
	if (only_vs != 0 && (d.vertex_slot.prep.program == nullptr || d.vertex_slot.prep.program->info.shader_hash != only_vs)) {
		return;
	}
	if (!DrawLogTake(d)) {
		return;
	}
	const bool  ps          = job.ps_active;
	const auto& pass        = job.pass;
	const auto& vertex_info = job.vertex_info;
	char   text[4096];
	size_t at  = 0;
	const auto add = [&](const char* format, auto... values) {
		if (at < sizeof(text)) {
			const int n = std::snprintf(text + at, sizeof(text) - at, format, values...);
			at += n > 0 ? static_cast<size_t>(n) : 0u;
		}
	};
	using ULL = unsigned long long;
	add("draw f%llu p%llu%s %s k%u prim %u n %u x%u bv %d fi %u vs %016llx ps %016llx", ULL {d.frame},
	    ULL {active.serial}, active.new_pass ? "*" : "", what, static_cast<unsigned>(args.kind),
	    static_cast<unsigned>(ucfg.GetPrimType()), args.index_count, args.instance_count,
	    args.base_vertex, args.first_instance,
	    static_cast<ULL>(d.vertex_slot.prep.program != nullptr ? d.vertex_slot.prep.program->info.shader_hash
	                                                      : 0),
	    static_cast<ULL>(ps && d.pixel_slot.prep.program != nullptr
	                         ? d.pixel_slot.prep.program->info.shader_hash
	                         : 0));
	if (args.kind != DrawArgs::Kind::Auto) { // index type (0 16-bit, 1 32-bit, 2 8-bit), restart control and index
		add(" it %u rs %x/%x", args.index_type, ucfg.GetPrimitiveResetControl(), ctx.GetPrimitiveResetIndex());
	}
	add(" %ux%u", active.width, active.height);
	if (args.kind == DrawArgs::Kind::AutoIndirect || args.kind == DrawArgs::Kind::IndexedIndirect) {
		uint32_t w[5] {};
		(void)Memory::Read(args.args_addr, w, sizeof(w));
		add(" args %llx x%u/%u (%u %u %u %u %u) io %x", static_cast<ULL>(args.args_addr), args.max_count, args.stride,
		    w[0], w[1], w[2], w[3], w[4], ucfg.GetIndexOffset());
		if (DumpBusy()) {
			const auto address = args.args_addr;
			const auto serial  = active.serial;
			[CommandBuffer() addCompletedHandler:^(id<MTLCommandBuffer>) {
				uint32_t done[5] {};
				(void)Memory::Read(address, done, sizeof(done));
				PSM_LOG("drawdone p%llu args %llx (%u %u %u %u %u)", static_cast<unsigned long long>(serial),
				        static_cast<unsigned long long>(address), done[0], done[1], done[2], done[3], done[4]);
			}];
		}
	}
	const auto user_words = [&](const char* name, const StagePrep& prep) {
		add(" %s", name);
		for (size_t i = 0; i < prep.resources.user_data.size() && i < 16; i++) {
			add(" %x", prep.resources.user_data[i]);
		}
	};
	if (DumpBusy() && d.vertex_slot.prep.program != nullptr) {
		user_words("vu", d.vertex_slot.prep);
	}
	if (DumpBusy() && ps && d.pixel_slot.prep.program != nullptr) {
		const auto& prep = d.pixel_slot.prep;
		const auto& info = prep.program->info.info;
		for (size_t i = 0; i < info.images.size() && i < prep.resources.images.size(); i++) {
			if (info.images[i].written) {
				auto       words = prep.resources.images[i].dwords;
				const auto ref   = GetTexture(words.data(), ViewUseOf(info.images[i]));
				DumpDrawImage(ref.null ? nil : ref.texture);
				add(" W%zu", i);
			}
		}
	}
	for (uint32_t i = 0; i < 8; i++) {
		if (!pass.color[i].bound) {
			continue;
		}
		const auto& b = ctx.GetBlendControl(i);
		add(" c%u:%llx.%u/%u m%x", i, static_cast<ULL>(pass.color[i].surface.address),
		    pass.color[i].mip, pass.formats.color[i], pass.color[i].write_mask);
		if (b.enable) {
			add(" b%u-%u-%u", b.color_srcblend, b.color_comb_fcn, b.color_destblend);
		}
	}
	if (pass.depth.bound) {
		const auto& dc = ctx.GetDepthControl();
		add(" z:%llx t%d w%d f%u%s%s s%d", static_cast<ULL>(pass.depth.surface.address),
		    dc.z_enable ? 1 : 0, pass.depth.depth_write ? 1 : 0, dc.zfunc,
		    pass.depth.depth_clear ? " CLR" : "",
		    active.depth_clear_in_draw ? " clr-in-draw" : "", dc.stencil_enable ? 1 : 0);
		add(" ht:%llx+%llx", static_cast<ULL>(pass.depth.meta.address), static_cast<ULL>(pass.depth.meta.size));
	}
	const auto& v = ctx.GetScreenViewport().viewports[0];
	add(" vp %g,%g %gx%g z %g+%g", v.xoffset, v.yoffset, v.xscale, v.yscale, v.zoffset, v.zscale);
	// The vertex stage's buffers: address, stride x records, and the floats at bytes 0 and 64.
	const auto stage_buffers = [&](const char* name, const StagePrep& prep) {
		for (size_t i = 0; i < prep.resources.buffers.size() && i < 4; i++) {
			ShaderBufferResource resource;
			std::memcpy(resource.fields, prep.resources.buffers[i].dwords.data(), 16);
			float head[4] {}, next[4] {};
			(void)Memory::Read(resource.Base48(), head, sizeof(head));
			(void)Memory::Read(resource.Base48() + 64, next, sizeof(next));
			add(" | %s%zu %llx %ux%u [%g %g %g %g][%g %g %g %g]", name, i,
			    static_cast<ULL>(resource.Base48()), resource.Stride(), resource.NumRecords(), head[0],
			    head[1], head[2], head[3], next[0], next[1], next[2], next[3]);
		}
	};
	if (d.vertex_slot.prep.program != nullptr) {
		stage_buffers("vb", d.vertex_slot.prep);
		for (int i = 0; i < vertex_info.buffers_num && i < 2; i++) {
			const auto& b = vertex_info.buffers[i];
			float       head[3] {};
			(void)Memory::Read(b.addr, head, sizeof(head));
			add(" | in%d %llx %ux%u/%u [%g %g %g]", i, static_cast<ULL>(b.addr), b.stride,
			    b.num_records, b.fetch_index, head[0], head[1], head[2]);
		}
	}
	// A fullscreen draw's constants: the pixel stage's buffers.
	if (ps && d.pixel_slot.prep.program != nullptr && args.index_count <= 6) {
		const auto& buffers = d.pixel_slot.prep.resources.buffers;
		for (size_t i = 0; i < buffers.size() && i < 8; i++) {
			ShaderBufferResource resource;
			std::memcpy(resource.fields, buffers[i].dwords.data(), 16);
			float head[16] {};
			(void)Memory::Read(resource.Base48(), head, sizeof(head));
			add(" | pb%zu %llx %ux%u [", i, static_cast<ULL>(resource.Base48()), resource.Stride(),
			    resource.NumRecords());
			for (const float v: head) add("%.4g ", static_cast<double>(v));
			add("%s", "]");
		}
	}
	// The pixel stage's textures: address, guest format, size, mips.
	if (ps && d.pixel_slot.prep.program != nullptr) {
		const auto& images = d.pixel_slot.prep.resources.images;
		for (size_t i = 0; i < images.size() && i < 10; i++) {
			ShaderTextureResource t;
			std::memcpy(t.fields, images[i].dwords.data(), sizeof(t.fields));
			add(" | t%zu %llx f%u %ux%u l%u-%u", i, static_cast<ULL>(t.Base40()),
			    static_cast<unsigned>(t.Format()), t.Width5() + 1u, t.Height5() + 1u, t.BaseLevel(),
			    t.LastLevel());
			if (const auto& info = d.pixel_slot.prep.program->info.info; DumpBusy() && i < info.images.size()) {
				auto       words = images[i].dwords;
				const auto ref   = GetTexture(words.data(), ViewUseOf(info.images[i]));
				const auto mf    = TextureMetaOf(words.data(), ViewUseOf(info.images[i]));
				if (!ref.null && !ref.target && ref.base != nil && ref.base.width >= 32) {
					char name[96];
					std::snprintf(name, sizeof(name), "p%llu_t%llx_%lux%lu_pf%lu_v%u", ULL {d.frame}, static_cast<ULL>(t.Base40()),
					              static_cast<unsigned long>(ref.base.width), static_cast<unsigned long>(ref.base.height),
					              static_cast<unsigned long>(ref.base.pixelFormat), static_cast<unsigned>(ref.first_level));
					QueueTextureDump(ref.texture, name); // the view that is sampled, its first level
				}
				add(" w1 %08x minlod %u first %u", images[i].dwords[1], static_cast<unsigned>(t.MinLod()),
				    static_cast<unsigned>(ref.first_level));
				add(" -> %p pf%lu%s m%llx%s%s%s", (__bridge void*)ref.base, static_cast<unsigned long>(ref.texture.pixelFormat),
				    ref.null ? " NULL" : "", static_cast<ULL>(mf.raw_meta), mf.compressed ? "c" : "",
				    mf.clear_waits ? " CLEARWAITS" : "", mf.fill_waits ? " FILLWAITS" : "");
			}
		}
	}
	PSM_LOG("%s", text);
}

// KYTY_MRT_SPLIT: the slots that write the same surface as a lower slot (one image cannot be two
// attachments): they are drawn in a second pass.
uint32_t AliasedSlots(const PassInfo& pass) {
	uint32_t out = 0;
	for (uint32_t slot = 1; slot < MaxColorTargets; slot++) {
		const auto& a = pass.color[slot];
		for (uint32_t lower = 0; a.bound && lower < slot; lower++) {
			const auto& b = pass.color[lower];
			if (b.bound && (out & (1u << lower)) == 0 && a.surface.address == b.surface.address &&
			    a.mip == b.mip && a.base_layer == b.base_layer) {
				out |= 1u << slot;
				break;
			}
		}
	}
	return out;
}

// The draw's vertices, taken straight from attribute 0 (a vertex shader without buffers can only pass
// them on), are the corners of the whole clip space: a strip of four, or three of a rectangle or of
// the triangle around it.
bool CoversClipSpace(const ShaderVertexInputInfo& info, uint32_t first, uint32_t count) {
	if (count > 4) {
		return false;
	}
	const ShaderVertexInputBuffer* buffer = nullptr;
	uint32_t                       offset = 0;
	for (int b = 0; b < info.buffers_num && buffer == nullptr; b++) {
		for (int a = 0; a < info.buffers[b].attr_num; a++) {
			if (info.buffers[b].attr_indices[a] == 0) {
				buffer = &info.buffers[b];
				offset = info.buffers[b].attr_offsets[a];
				break;
			}
		}
	}
	if (buffer == nullptr || buffer->stride == 0 || buffer->fetch_index != 0) {
		return false;
	}
	uint32_t components = 0;
	switch (info.resources[0].Format()) {
		case Prospero::BufferFormat::k32_32Float: components = 2; break;
		case Prospero::BufferFormat::k32_32_32Float: components = 3; break;
		case Prospero::BufferFormat::k32_32_32_32Float: components = 4; break;
		default: return false;
	}
	float x[4] {}, y[4] {};
	for (uint32_t i = 0; i < count; i++) {
		float v[4] = {0, 0, 0, 1};
		if (!Memory::Read(buffer->addr + offset + uint64_t {buffer->stride} * (first + i), v,
		                  components * 4u) ||
		    v[3] != 1.0f) {
			return false;
		}
		x[i] = v[0];
		y[i] = v[1];
	}
	return CornersCoverClipSpace(x, y, count);
}

bool WritesMemory(const IR::CompiledShaderInfo& info) {
	return info.has_address_writes ||
	       std::any_of(info.info.buffers.begin(), info.info.buffers.end(),
	                   [](const auto& buffer) { return buffer.written; }) ||
	       std::any_of(info.info.images.begin(), info.info.images.end(),
	                   [](const auto& image) { return image.written || image.atomic; });
}

bool SameResources(const IR::ResourceSnapshot& a, const IR::ResourceSnapshot& b) {
	return a.user_data == b.user_data && a.flattened_srt == b.flattened_srt &&
	       a.buffers == b.buffers && a.images == b.images && a.samplers == b.samplers &&
	       a.bindless_heaps.empty() && b.bindless_heaps.empty() &&
	       a.bindless_sampler_heaps.empty() && b.bindless_sampler_heaps.empty();
}

// ResolveStage, unless the stage is bound exactly as by the previous draw of the open pass: the same
// program and resources in the same tick. Stages that write, or that read images the GPU writes (a
// target of the open pass may be among them), are always resolved.
// NPS5_PSM_STAGE_MEMO=1 turns it on. Off by default: in the hub it reused 5,046 of about 2 million
// stages (every draw has data of its own), so it saves nothing there.
bool ResolveDrawStage(StageSlot& slot, StagePrep& prep, ShaderStageRuntime& runtime,
                      const ShaderModule& module, uint64_t& reused) {
	static const bool enabled = EnvBool("NPS5_PSM_STAGE_MEMO", false);
	if (enabled && slot.pass != 0 && PassOpen() && PassSerial() == slot.pass && !Sync::HoldsDispatches() &&
	    slot.bind.module == &module && slot.bind.tick == Sync::CurrentTick() &&
	    !slot.bind.writes_memory && !slot.bind.unknown_access && !slot.bind.reads_images &&
	    !slot.bind.counts_levels &&
	    slot.prep.program == prep.program &&
	    SameResources(slot.prep.resources, prep.resources)) {
		reused++;
		return true;
	}
	slot.pass = 0;
	// The snapshot moves into the slot; the other one's vectors keep their capacity for the next draw.
	std::swap(slot.prep, prep);
	runtime.resources = &slot.prep.resources;
	return ResolveStage(runtime, module, slot.bind);
}

// The guest memory a stage reads through computed addresses, with these index bytes of a mesh draw. False: not known.
bool PointerSpans(const StagePrep& prep, uint64_t indices, uint64_t indices_end,
                  std::vector<std::pair<uint64_t, uint64_t>>& spans) {
	static auto* evaluator = new ShaderRecompiler::IR::WriteRangeEvaluator;
	const auto&  ranges    = prep.program->info.write_ranges;
	if (!ranges.dma.bounded) {
		return false;
	}
	evaluator->Evaluate(ranges, {.user_data = prep.resources.user_data, .flattened_srt = prep.resources.flattened_srt});
	ShaderRecompiler::IR::DmaReachInputs reach;
	reach.read = [](void*, uint64_t address, std::span<uint32_t> words) {
		return !Memory::IsGpuWritten(address, words.size_bytes()) &&
		       Memory::Read(address, words.data(), words.size_bytes());
	};
	reach.mesh_index_known = true;
	reach.mesh_index_begin = indices;
	reach.mesh_index_end   = indices_end;
	spans.clear();
	ShaderRecompiler::IR::DmaReachFailure why;
	return evaluator->DmaSpans(ranges, reach, spans, why);
}

int64_t NativeMeshIndirect() {
	// 1 is not available: two runs had a GPU fault at the first indirect mesh draw whose record the
	// CPU had not waited for (one of them without this path), and the reason is not known yet.
	static const int64_t mode = [] {
		const auto value = EnvInt("NPS5_PSM_NATIVE_MESH_INDIRECT", 0);
		// 4 (meshdesign 12-13): mode 1's same-frame conversion, hardened (first + count clamp, MESH_SAFE, frame wait),
		// per record site after a proof on the CPU path (Mode4Draw). Only with NPS5_PSM_MESH_SAFE=1 (psm_settings.h).
		return value == 2 || value == 3 || value == 4 ? value : int64_t {0};
	}();
	return mode;
}

MeshIndirectInputs MeshInputs(const ShaderMeshInputInfo& mesh, const DrawArgs& args, bool indexed) {
	MeshIndirectInputs in;
	in.indexed       = indexed ? 1 : 0;
	in.index_size    = indexed ? (args.index_type == 1 ? 4 : (args.index_type == 2 ? 1 : 2)) : 0;
	in.index_base_lo = static_cast<uint32_t>(args.index_base_addr);
	in.index_base_hi = static_cast<uint32_t>(args.index_base_addr >> 32u);
	in.index_buffer_size    = args.index_buffer_size;
	in.primitive_size       = mesh.InputPrimitiveSize();
	in.primitive_step       = mesh.InputPrimitiveStep();
	in.primitives_per_group = mesh.primitives_per_group;
	return in;
}

// What the conversion kernel makes of the record of this draw (nothing is drawn from it): the
// results of 32 draws, read once the GPU is done with them, and the largest counts after that.
void CheckMeshIndirect(const ShaderMeshInputInfo& mesh, const DrawArgs& args, bool indexed,
                       uint64_t frame) {
	struct Slot {
		id<MTLBuffer> buffer = nil;
		uint64_t      tick   = 0;
		uint64_t      frame  = 0;
	};
	static Slot     slots[16];
	static uint32_t next = 0, logged = 0;
	static uint64_t checked = 0, largest = 0;
	auto&           slot    = slots[next++ % 16u];
	if (slot.buffer == nil) {
		slot.buffer = [Device() newBufferWithLength:MeshIndirectBytes
		                                    options:MTLResourceStorageModeShared |
		                                            MTLResourceHazardTrackingModeUntracked];
		Memory::AddResident(slot.buffer);
	} else if (slot.tick != 0) {
		if (!Sync::IsFree(slot.tick)) {
			return; // still with the GPU: this draw is not checked
		}
		const auto* out   = static_cast<const uint32_t*>(slot.buffer.contents);
		const auto  total = uint64_t {out[0]} * out[1];
		checked++;
		if (logged < 32 || total > largest) {
			logged++;
			PSM_LOG("mesh record f%llu: groups %u x%u, count %u voff %u finst %u isize %u addr %x%08x",
			        static_cast<unsigned long long>(slot.frame), out[0], out[1], out[4], out[5], out[6],
			        out[7], out[9], out[8]);
		}
		largest   = std::max(largest, total);
		slot.tick = 0;
		if (checked % 1000u == 0) {
			PSM_LOG("mesh records checked: %llu, at most %llu groups",
			        static_cast<unsigned long long>(checked), static_cast<unsigned long long>(largest));
		}
	}
	const auto record = Memory::Resolve(args.args_addr, indexed ? 20 : 16);
	if (record && EncodeMeshIndirect(record.buffer, record.offset, MeshInputs(mesh, args, indexed),
	                                 slot.buffer, 0)) {
		Sync::NoteGpuRead(args.args_addr, indexed ? 20 : 16);
		slot.tick  = Sync::CurrentTick();
		slot.frame = frame;
	}
}

// NPS5_PSM_CLAMP_DRAWS=1 (off): the records of indirect draws go through ClampRecords. (A garbage one keeps the GPU busy
// for seconds: 16 million vertices of full-screen triangles are enough.)
// A direct mesh draw over MeshDrawFits' bounds (psm_ngg.h MeshSplit): left out, as before, unless NPS5_PSM_MESH_SPLIT=1
// draws it in parts. Counted either way; the first 8 and then one in 64 get a line.
void EncodeMeshOver(id<MTLRenderCommandEncoder> encoder, const ShaderMeshInputInfo& mesh, const MeshDraw& draw,
                    const uint32_t workgroup[3], uint32_t* push, bool split_groups, uint64_t shader) {
	static const bool             word = EnvBool("NPS5_PSM_MESH_SPLIT", false);
	static std::atomic<uint64_t>  over {0}, split {0}, parts_total {0}, dropped {0};
	thread_local std::vector<MeshPart> parts;
	const auto verdict = SplitMeshDraw(mesh, draw.count, draw.instance_count, parts);
	const auto n       = over.fetch_add(1, std::memory_order_relaxed) + 1;
	const bool drawn   = word && verdict == MeshSplit::Split;
	if (drawn) {
		split.fetch_add(1, std::memory_order_relaxed);
		parts_total.fetch_add(parts.size(), std::memory_order_relaxed);
		for (const auto& part: parts) {
			const auto one = MeshPartDraw(mesh, draw, part);
			MeshPush(one, push, split_groups);
			[encoder setMeshBytes:push length:PushConstantBytes atIndex:PushBufferIndex];
			EncodeMesh(encoder, mesh, one, workgroup);
		}
		// The push block holds the draw's own dwords again (later stages of this draw read it).
		MeshPush(draw, push, split_groups);
	} else {
		dropped.fetch_add(1, std::memory_order_relaxed);
		Unsupported("mesh draw too large");
	}
	if (n <= 8 || n % 64 == 0) {
		const char* what = drawn                           ? "drawn in parts"
		                   : verdict == MeshSplit::Split   ? "left out (NPS5_PSM_MESH_SPLIT=1 draws it in parts)"
		                   : verdict == MeshSplit::Fan     ? "left out (a fan cannot be cut)"
		                   : verdict == MeshSplit::TooMany ? "left out (more parts than a draw may have)"
		                                                   : "left out";
		PSM_LOG("mesh draw over the bounds (shader %016llx): %u vertices, %u instances, %u groups of %u primitives, type %u: %s, "
		        "%zu parts; so far %llu over, %llu split (%llu parts), %llu left out",
		        static_cast<unsigned long long>(shader), draw.count, draw.instance_count, MeshGroups(mesh, draw.count),
		        mesh.primitives_per_group, mesh.input_primitive, what, drawn ? parts.size() : size_t {0},
		        static_cast<unsigned long long>(n), static_cast<unsigned long long>(split.load()),
		        static_cast<unsigned long long>(parts_total.load()), static_cast<unsigned long long>(dropped.load()));
	}
}

// NPS5_PSM_CLAMP_DRAWS: 0 off; 1 records over the bounds, or (indexed) outside their draw's index buffer, draw nothing;
// 2 only counts them (the draws read what the kernel copied, unchanged): what a run that faults had, in its log.
int ClampMode() {
	static const int mode = static_cast<int>(std::clamp<int64_t>(EnvInt("NPS5_PSM_CLAMP_DRAWS", 0), 0, 2));
	return mode;
}
bool ClampsDraws() {
	return ClampMode() != 0;
}

ClampedRun g_clamped_run;
id<MTLBuffer> g_clamp_left = nil; // the kernel's counters (ClampLeftDwords dwords)
std::atomic<const uint32_t*> g_clamp_left_words {nullptr}; // its contents, for the error report (any thread)

// Bounds the records of an indirect draw that the GPU reads: `arguments` and `stride` become those of the bounded ones.
// Ends the open pass, but for a draw whose record was bounded with one before it. False: they stay as they are.
bool ClampRecords(const DrawArgs& args, bool indexed, uint32_t count, Memory::BufferRef& arguments, uint64_t& stride) {
	auto&                    run = g_clamped_run;
	static Memory::UploadRef records, elements; // elements: one dword a record (ClampInputs), written until the commit
	static uint64_t          run_tick = 0;      // the tick that holds the run's kernel
	auto&                    left_out = g_clamp_left;
	const uint32_t           bytes    = indexed ? 20 : 16;
	const uint32_t           known    = indexed && args.index_buffer_size != 0 ? args.index_buffer_size : ClampUnknownElements;
	const auto               use      = [&](uint32_t place, uint32_t places) {
		// The kernel has not run yet (its command buffer is still being recorded): it checks each record against the
		// index buffer of the draw that reads it. Two draws of one record: the smaller buffer.
		auto* dwords = static_cast<uint32_t*>(elements.cpu);
		for (uint32_t i = place; i < place + places; i++) {
			dwords[i] = std::min(dwords[i], known);
		}
		arguments.buffer = records.buffer;
		arguments.offset = records.offset + uint64_t {place} * ClampedStride;
		stride           = ClampedStride;
		run.last         = args.args_addr;
		return true;
	};
	if (count == 1 && run_tick == Sync::CurrentTick()) {
		if (const int place = run.Find(args.args_addr, indexed, PassSerial()); place >= 0) {
			return use(static_cast<uint32_t>(place), 1);
		}
	}
	if (left_out == nil) {
		left_out = [Device() newBufferWithLength:ClampLeftDwords * sizeof(uint32_t)
		                                 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
		std::memset(left_out.contents, 0, ClampLeftDwords * sizeof(uint32_t));
		Memory::AddResident(left_out);
		g_clamp_left_words.store(static_cast<const uint32_t*>(left_out.contents), std::memory_order_release);
	}
	ClampInputs in;
	in.indexed = indexed ? 1 : 0;
	in.watch   = ClampMode() == 2 ? 1 : 0;
	in.stride  = count > 1 ? static_cast<uint32_t>(args.stride) : run.StrideAt(args.args_addr, bytes);
	auto           all  = arguments;
	const uint32_t mine = count; // the records of this draw
	if (count == 1) { // and those that may follow it
		if (const auto more = Memory::Resolve(args.args_addr, uint64_t {ClampedRun::Ahead} * in.stride); more && more.buffer == arguments.buffer) {
			all   = more;
			count = more.size < bytes ? 1u : static_cast<uint32_t>(std::min<uint64_t>((more.size - bytes) / in.stride + 1u, ClampedRun::Ahead));
		}
	}
	const auto made  = Memory::Alloc(uint64_t {count} * ClampedStride, 16);
	const auto sizes = Memory::Alloc(uint64_t {count} * sizeof(uint32_t), 16);
	if (made.buffer == nil || sizes.buffer == nil) {
		return false;
	}
	for (uint32_t i = 0; i < count; i++) { // nothing is drawn until the kernel has written them
		std::memset(static_cast<uint8_t*>(made.cpu) + uint64_t {i} * ClampedStride, 0, ClampedStride);
		static_cast<uint32_t*>(sizes.cpu)[i] = ClampUnknownElements;
	}
	Sync::NoteGpuRead(args.args_addr, uint64_t {count - 1u} * in.stride + bytes);
	if (!EncodeClampRecords(all.buffer, all.offset, in, count, made.buffer, made.offset, left_out, sizes.buffer, sizes.offset)) {
		return false;
	}
	records     = made;
	elements    = sizes;
	run_tick    = Sync::CurrentTick();
	run.first   = args.args_addr;
	run.stride  = in.stride;
	run.count   = count;
	run.indexed = indexed;
	run.pass    = 0; // (the one that begins now: EncodeDraw)
	static uint64_t runs = 0;
	static uint32_t said = 0, said_outside = 0;
	const auto*     left    = static_cast<const uint32_t*>(left_out.contents);
	const auto      now     = __atomic_load_n(&left[ClampLeftLarge], __ATOMIC_RELAXED);
	const auto      outside = __atomic_load_n(&left[ClampLeftOutside], __ATOMIC_RELAXED);
	if (runs++; now != said || outside != said_outside || runs == 1 || runs % 5000 == 0) {
		if (outside != 0 && said_outside == 0) {
			PSM_LOG("indirect draws: the first record outside its index buffer: %u vertices, %u instances, first index %u, "
			        "base vertex %d, first instance %u; the buffer holds %u indices",
			        left[ClampLeftFirst], left[ClampLeftFirst + 1], left[ClampLeftFirst + 2],
			        static_cast<int32_t>(left[ClampLeftFirst + 3]), left[ClampLeftFirst + 4], left[ClampLeftFirstElements]);
		}
		said         = now;
		said_outside = outside;
		PSM_LOG("indirect draws: %llu runs of records bounded, %u records were too large to be drawn, %u were outside their "
		        "index buffer (%s)",
		        static_cast<unsigned long long>(runs), now, outside, in.watch != 0 ? "counted only" : "they draw nothing");
	}
	return use(0, mine);
}

// The last frame (+ 1; 0: none) with an indirect draw whose counts the GPU reads from the game's memory (the command
// processor's thread, or the stage thread on a whole-draw fallback).
std::atomic<uint64_t> g_native_counts_frame {0};

// Mode 3: the GPU converts the record into a slot of its address, behind whatever wrote it; the draw
// is a direct one with the newest result the GPU is done with, one or two frames old.
// Only where nothing else of the frame draws with counts that the GPU reads from the game's memory: nothing bounds those,
// and the wait for the record, which this saves, is what kept the game from overwriting them before the GPU has read
// them. Two levels with such draws (instances culled by a kernel) stalled the GPU without it, those that have none never
// did. NPS5_PSM_DELAYED_ANYWAY=1: there too.
enum class DelayedRecord : uint8_t { Cpu, Nothing, Draw }; // Cpu: the caller reads the record
DelayedRecord DelayedMeshDraw(const ShaderMeshInputInfo& mesh, const DrawArgs& args, bool indexed,
                              uint64_t frame, bool copy, DrawArgs& direct) {
	static const bool     anyway = EnvBool("NPS5_PSM_DELAYED_ANYWAY", false);
	static Records::Start start {static_cast<uint64_t>(std::clamp<int64_t>(EnvInt("NPS5_PSM_MESH_START_MS", 2000), 50, 60000)) * 1'000'000u};
	const uint64_t        counts  = anyway ? 0 : g_native_counts_frame.load(std::memory_order_relaxed);
	const uint64_t        started = Records::On() ? start.Draw(frame, NowNs()) : 0; // (NPS5_PSM_MESH_SAFE)
	// NPS5_PSM_MESH_HOLD (psm_records.h HoldFrames): how many frames that is, 300 unless the word says fewer.
	static const uint64_t hold = [] {
		const uint64_t frames = Records::HoldFrames(std::getenv("NPS5_PSM_MESH_HOLD"));
		if (frames != Records::HoldDefault) {
			PSM_LOG("delayed mesh record: read on the CPU for %llu frames behind a level's start or an unknown kernel's counts (NPS5_PSM_MESH_HOLD)",
			        static_cast<unsigned long long>(frames));
		}
		return frames;
	}();
	const auto            held    = Records::HoldAt(frame, counts, started, hold);
	const bool            waits   = held.waits;
	static uint64_t       held_frames = 0;
	held_frames += waits ? 1u : 0u;
	if (static bool waited = false; waits != waited) {
		waited = waits;
		PSM_LOG("delayed mesh record f%llu: %s (no mesh draw for %llu ms before this one; %llu frames held so far)", static_cast<unsigned long long>(frame),
		        !waits ? "delayed again" : started > counts ? "read on the CPU, a level starts"
		                                                    : "read on the CPU while the game draws with counts of its own kernels",
		        static_cast<unsigned long long>(start.Gap() / 1'000'000u), static_cast<unsigned long long>(held_frames));
	}
	if (!held.converts) { // (from HoldLead frames before its end there is a result for the first frame that does not wait)
		return DelayedRecord::Cpu;
	}
	struct Record {
		DelayedRing   ring;
		id<MTLBuffer> buffer = nil; // DelayedRing::Size results
	};
	static auto*    records = new RecentAddresses<Record>;
	static uint64_t drawn = 0, nothing = 0;
	static constexpr uint32_t Stride = 256;
	bool        reused = false;
	auto* const found  = records->Get(args.args_addr, frame, &reused);
	if (found == nullptr) {
		if (const auto refused = records->Refused(); refused == 1 || refused % 2000u == 0) {
			PSM_LOG("delayed mesh record 0x%llx: no room for its address, read on the CPU (%llu times)",
			        static_cast<unsigned long long>(args.args_addr),
			        static_cast<unsigned long long>(refused));
		}
		return DelayedRecord::Cpu;
	}
	auto& record = *found;
	if (reused) {
		// Its buffer stays: what the GPU still writes into it comes before what is recorded from now on.
		record.ring = {};
		PSM_LOG("delayed mesh record 0x%llx: takes the place of an old address (%llu so far)",
		        static_cast<unsigned long long>(args.args_addr),
		        static_cast<unsigned long long>(records->Evicted()));
	}
	if (record.buffer == nil) {
		record.buffer = [Device() newBufferWithLength:Stride * DelayedRing::Size
		                                      options:MTLResourceStorageModeShared |
		                                              MTLResourceHazardTrackingModeUntracked];
		if (record.buffer == nil) {
			return DelayedRecord::Cpu;
		}
		Memory::AddResident(record.buffer);
	}
	const auto done   = [](uint64_t tick) { return Sync::IsFree(tick); };
	const int  newest = record.ring.Newest(frame, done);
	uint32_t   out[10] {};
	if (newest >= 0) {
		std::memcpy(out, static_cast<const uint8_t*>(record.buffer.contents) + Stride * newest,
		            sizeof(out));
	}
	// (Read before this frame's copy, which may go into its slot.)
	static const bool steady = EnvBool("NPS5_PSM_MESH_STEADY", true);
	const int         before = steady ? record.ring.Before(newest, done) : -1;
	uint32_t          prev[10] {};
	if (before >= 0) {
		std::memcpy(prev, static_cast<const uint8_t*>(record.buffer.contents) + Stride * before, sizeof(prev));
	}
	if (copy) {
		const int  slot   = record.ring.Writable(newest, done);
		const auto source = Memory::Resolve(args.args_addr, indexed ? 20 : 16);
		if (slot >= 0 && source) {
			Sync::NoteGpuRead(args.args_addr, indexed ? 20 : 16);
			if (EncodeMeshIndirect(source.buffer, source.offset, MeshInputs(mesh, args, indexed),
			                       record.buffer, Stride * static_cast<uint32_t>(slot))) {
				record.ring.Written(slot, Sync::CurrentTick(), frame);
			}
		}
	}
	if (waits) {
		return DelayedRecord::Cpu;
	}
	if (steady && newest >= 0) {
		static uint64_t still = 0, moved = 0;
		const auto      use = SteadyRecord(out, before >= 0 ? prev : nullptr);
		(use == StaleRecord::Cpu ? moved : still)++;
		if (use == StaleRecord::Cpu && (moved <= 4 || moved % 1000u == 0)) {
			PSM_LOG("delayed mesh record f%llu 0x%llx: changed (groups %u x%u count %u, before %u x%u count %u), read on the CPU "
			        "this frame (NPS5_PSM_MESH_STEADY; %llu so, %llu held still)",
			        static_cast<unsigned long long>(frame), static_cast<unsigned long long>(args.args_addr), out[0], out[1],
			        out[4], prev[0], prev[1], prev[4], static_cast<unsigned long long>(moved),
			        static_cast<unsigned long long>(still));
		}
		if (use == StaleRecord::Cpu) {
			return DelayedRecord::Cpu;
		}
	}
	const bool draws = newest >= 0 && DirectMeshDraw(out, args, direct);
	(draws ? drawn : nothing)++;
	if (drawn + nothing <= 16 || (drawn + nothing) % 2000u == 0) {
		PSM_LOG("delayed mesh record f%llu 0x%llx: %s, groups %u x%u count %u (%llu drawn, %llu not)",
		        static_cast<unsigned long long>(frame),
		        static_cast<unsigned long long>(args.args_addr),
		        newest < 0 ? "no result yet" : (draws ? "drawn" : "empty"), out[0], out[1], out[4],
		        static_cast<unsigned long long>(drawn), static_cast<unsigned long long>(nothing));
	}
	return draws ? DelayedRecord::Draw : DelayedRecord::Nothing;
}

// --- NPS5_PSM_NATIVE_MESH_INDIRECT=4 (meshdesign 12-13) -----------------------------------------------------------------
// The record of an indirect mesh draw is converted on the GPU right before the draw, in the same frame (mode 1's path:
// EncodeMeshIndirect into the draw's upload slot, drawMeshThreadgroupsWithIndirectBuffer), with the first + count clamp
// (MeshIndirectInputs::clamp_first). A record site (its address) is drawn that way only once it has proved itself
// (MeshSite, psm_draw_util.h): its first NPS5_PSM_MESH_PROVE draws (3; "all": every draw, a watch) are read on the CPU as in
// mode 0, and the GPU's conversion of the same record, encoded where a trusted draw's would be, is compared with the CPU
// twin's of the words the CPU read. A difference: the site stays on the CPU path until it is idle for
// NPS5_PSM_MESH_START_MS (2 s, a level's end). Not eligible (CPU, as mode 0): MeshEligible's reasons, no room, no kernel.
// No hold: mode 4 never looks at g_native_counts_frame (FRAME_DONE and the bounded records of MESH_SAFE are that guard).
struct Mode4 {
	struct Check {
		uint64_t address = 0, tick = 0; // tick 0: free
		uint32_t gen = 0, expected[10] {}, words[5] {};
		uint64_t frame = 0;
	};
	struct ProbeSlot {
		uint64_t tick = 0; // 0: free
	};
	static constexpr uint32_t Checks = 32, CheckBytes = 64, MostSites = 64, ProbeSlots = 8;
	id<MTLBuffer>                          checks = nil;
	Check                                  check[Checks];
	id<MTLBuffer>                          probes = nil;
	uint32_t                               probe_stride = 0;
	ProbeSlot                              probe[ProbeSlots];
	MeshDissolveGate                       dissolve_gate;
	std::atomic<uint64_t>                  direct_dissolve_frame {0}; // frame + 1 of last direct dissolve draw
	std::unordered_map<uint64_t, MeshSite> sites;
	uint64_t gpu = 0, prove = 0, cpu = 0, ok = 0, differ = 0, refused_sites = 0, no_check = 0, bypassed = 0;
	uint64_t refusal[static_cast<int>(MeshRefusal::Total)] {};
	uint64_t told_reason[static_cast<int>(MeshRefusal::Total)] {};
	uint64_t last_line = 0;
	uint32_t told_differ = 0;
	bool     told_bypass = false;
};
Mode4& M4() {
	static auto* m = new Mode4; // the GPU writes its check buffer
	return *m;
}
MeshBypassMode Mode4BypassMode() {
	if (MeshDissolve::Enabled()) return MeshBypassMode::Off;
	static const MeshBypassMode mode = ParseMeshBypass(std::getenv("NPS5_PSM_MESH_BYPASS"));
	return mode;
}
void Mode4ProbeHarvest(uint64_t frame) {
	auto& m = M4();
	if (const uint64_t df = m.direct_dissolve_frame.load(std::memory_order_acquire); df != 0) {
		m.dissolve_gate.NoteDirectDissolve(df - 1u);
	}
	if (m.probes == nil) {
		return;
	}
	const auto* base = static_cast<const uint8_t*>(m.probes.contents);
	for (uint32_t i = 0; i < Mode4::ProbeSlots; i++) {
		if (m.probe[i].tick == 0 || !Sync::IsFree(m.probe[i].tick)) {
			continue;
		}
		uint32_t out[2] {};
		std::memcpy(out, base + uint64_t {i} * m.probe_stride, sizeof(out));
		m.dissolve_gate.NoteGpuResult(out[0], out[1], frame);
		m.probe[i].tick = 0;
	}
}
int Mode4ProbeAcquire(Memory::UploadRef& out) {
	auto& m = M4();
	if (m.probes == nil) {
		m.probe_stride = static_cast<uint32_t>((MeshIndirectBytes + 255u) & ~255u);
		m.probes       = [Device() newBufferWithLength:uint64_t {Mode4::ProbeSlots} * m.probe_stride
		                                      options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
		if (m.probes == nil) {
			return -1;
		}
		Memory::AddResident(m.probes);
	}
	for (uint32_t i = 0; i < Mode4::ProbeSlots; i++) {
		if (m.probe[i].tick == 0) {
			out.buffer = m.probes;
			out.offset = uint64_t {i} * m.probe_stride;
			out.cpu    = static_cast<uint8_t*>(m.probes.contents) + out.offset;
			return static_cast<int>(i);
		}
	}
	return -1;
}
void Mode4ProbeMark(int slot) {
	if (slot >= 0) {
		M4().probe[slot].tick = Sync::CurrentTick();
	}
}
uint32_t Mode4Prove() {
	static const uint32_t prove = MeshProveDraws(std::getenv("NPS5_PSM_MESH_PROVE"));
	return prove;
}
bool Mode4ProveNonZero() {
	static const bool nonzero = MeshProveNonZero(std::getenv("NPS5_PSM_MESH_PROVE_NONZERO"));
	return nonzero;
}
uint64_t Mode4Idle() {
	static const uint64_t idle = static_cast<uint64_t>(std::clamp<int64_t>(EnvInt("NPS5_PSM_MESH_START_MS", 2000), 50, 60000)) * 1'000'000u;
	return idle;
}
// (raw bytes as the key: no padding may hide in them, or a site would prove itself again on every draw)
static_assert(std::has_unique_object_representations_v<MeshIndirectInputs>);
uint64_t InputsKey(const MeshIndirectInputs& in) {
	uint64_t h = 1469598103934665603ull;
	const auto* p = reinterpret_cast<const uint8_t*>(&in);
	for (size_t i = 0; i < sizeof(in); i++) {
		h = (h ^ p[i]) * 1099511628211ull;
	}
	return h;
}
// The compares the GPU is done with.
void Mode4Harvest() {
	auto& m = M4();
	if (m.checks == nil) {
		return;
	}
	const auto prove = Mode4Prove();
	for (uint32_t i = 0; i < Mode4::Checks; i++) {
		auto& c = m.check[i];
		if (c.tick == 0 || !Sync::IsFree(c.tick)) {
			continue;
		}
		if (c.address == 0) { // its CPU read failed: the GPU is done with the slot, nothing to compare
			c.tick = 0;
			continue;
		}
		const auto* got   = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(m.checks.contents) + uint64_t {i} * Mode4::CheckBytes);
		const bool  equal = std::memcmp(got, c.expected, sizeof(c.expected)) == 0;
		(equal ? m.ok : m.differ)++;
		if (!equal && m.told_differ++ < 16) {
			PSM_LOG("mesh site 0x%llx f%llu: compare DIFFERS, record %x %x %x %x %x | gpu %x %x %x %x %x %x %x %x %x %x | cpu %x %x %x %x %x %x %x %x %x %x",
			        static_cast<unsigned long long>(c.address), static_cast<unsigned long long>(c.frame), c.words[0], c.words[1],
			        c.words[2], c.words[3], c.words[4], got[0], got[1], got[2], got[3], got[4], got[5], got[6], got[7], got[8],
			        got[9], c.expected[0], c.expected[1], c.expected[2], c.expected[3], c.expected[4], c.expected[5],
			        c.expected[6], c.expected[7], c.expected[8], c.expected[9]);
		}
		const bool nonzero = MeshRecordNonZero(c.expected);
		if (const auto it = m.sites.find(c.address);
		    it != m.sites.end() && it->second.Result(c.gen, equal, prove, nonzero, Mode4ProveNonZero())) {
			m.refused_sites++;
			PSM_LOG("mesh site 0x%llx: refused for the level (its GPU conversion differed from the CPU's; %llu sites so)",
			        static_cast<unsigned long long>(c.address), static_cast<unsigned long long>(m.refused_sites));
		}
		c.tick = 0;
	}
}
// The counters, every 100 frames (K6).
void Mode4Line(uint64_t frame) {
	auto& m = M4();
	if (frame < m.last_line + 100u) {
		return;
	}
	m.last_line = frame;
	uint64_t trusted = 0, proving = 0, refused = 0;
	for (const auto& [address, site]: m.sites) {
		trusted += site.state == MeshSite::State::Trusted ? 1u : 0u;
		proving += site.state == MeshSite::State::Proving ? 1u : 0u;
		refused += site.state == MeshSite::State::Refused ? 1u : 0u;
	}
	const auto* r = m.refusal;
	PSM_LOG("mesh sites f%llu: trusted %llu proving %llu refused %llu | draws gpu %llu cpu %llu prove %llu (count %llu split %llu "
	        "restart %llu nosize %llu noroom %llu nokernel %llu; no check slot %llu) | compare ok %llu differ %llu | lazy builds %llu",
	        static_cast<unsigned long long>(frame), static_cast<unsigned long long>(trusted), static_cast<unsigned long long>(proving),
	        static_cast<unsigned long long>(refused), static_cast<unsigned long long>(m.gpu), static_cast<unsigned long long>(m.cpu),
	        static_cast<unsigned long long>(m.prove), static_cast<unsigned long long>(r[1]), static_cast<unsigned long long>(r[2]),
	        static_cast<unsigned long long>(r[3]), static_cast<unsigned long long>(r[4]), static_cast<unsigned long long>(r[5]),
	        static_cast<unsigned long long>(r[6]), static_cast<unsigned long long>(m.no_check), static_cast<unsigned long long>(m.ok),
	        static_cast<unsigned long long>(m.differ), static_cast<unsigned long long>(Compute::LazyBuiltinBuilds()));
	if (const auto bypass = Mode4BypassMode(); bypass != MeshBypassMode::Off) {
		PSM_LOG("mesh bypass f%llu: mode %u bypassed %llu triggers %llu", static_cast<unsigned long long>(frame),
		        static_cast<unsigned>(bypass), static_cast<unsigned long long>(m.bypassed),
		        static_cast<unsigned long long>(m.dissolve_gate.Triggers()));
	}
}
void Mode4Refuse(MeshRefusal why, const DrawArgs& args) {
	auto& m = M4();
	m.cpu++;
	static const char* const names[] = {"-", "multi-draw or count address", "shrunk mesh (split groups)", "restart markers",
	                                    "indexed without an index buffer size", "no room for its site", "no conversion kernel"};
	if (m.told_reason[static_cast<int>(why)]++ == 0) {
		PSM_LOG("mesh indirect mode 4: 0x%llx read on the CPU: %s (once per reason)", static_cast<unsigned long long>(args.args_addr),
		        names[static_cast<int>(why)]);
	}
	m.refusal[static_cast<int>(why)]++;
}
// Which path this mode-4 draw takes. Prove: the check conversion is recorded and the record read on the CPU here; the
// caller draws from the CPU read as mode 0 does (Prepared::Refused).
MeshPath Mode4Draw(const ShaderMeshInputInfo& mesh, const DrawArgs& args, bool indexed, bool restart, bool shrunk,
                   uint64_t frame) {
	auto& m = M4();
	Mode4Harvest();
	Mode4Line(frame);
	auto why = MeshEligible(args.max_count, args.count_addr, shrunk ? 1u : mesh.split_groups, restart, indexed,
	                        args.index_buffer_size);
	if (why == MeshRefusal::None &&
	    Compute::BuiltinPipeline("psm_mesh_indirect", MeshIndirectKernel, @"psm_mesh_indirect") == nil) {
		why = MeshRefusal::NoKernel;
	}
	if (why != MeshRefusal::None) {
		Mode4Refuse(why, args);
		return MeshPath::Cpu;
	}
	auto in        = MeshInputs(mesh, args, indexed);
	in.clamp_first = 1;
	const uint64_t now = NowNs();
	auto           it  = m.sites.find(args.args_addr);
	if (it == m.sites.end()) {
		if (m.sites.size() >= Mode4::MostSites) {
			std::erase_if(m.sites, [&](const auto& e) { return e.second.last_ns + Mode4Idle() <= now; });
		}
		if (m.sites.size() >= Mode4::MostSites) {
			Mode4Refuse(MeshRefusal::NoRoom, args);
			return MeshPath::Cpu;
		}
		it = m.sites.emplace(args.args_addr, MeshSite {}).first;
	}
	uint32_t   gen  = 0;
	const auto path = it->second.Draw(InputsKey(in), 0, now, Mode4Idle(), Mode4Prove(), &gen);
	if (path == MeshPath::Gpu) {
		m.gpu++;
		return path;
	}
	if (path == MeshPath::Cpu) {
		m.cpu++;
		return path;
	}
	m.prove++;
	// The check: the GPU conversion where a trusted draw's would be (before the CPU's wait), then the CPU's read.
	const uint32_t bytes = indexed ? 20 : 16;
	if (m.checks == nil) {
		m.checks = [Device() newBufferWithLength:uint64_t {Mode4::Checks} * Mode4::CheckBytes
		                                 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
		if (m.checks != nil) {
			Memory::AddResident(m.checks);
		}
	}
	int slot = -1;
	for (uint32_t i = 0; i < Mode4::Checks && m.checks != nil; i++) {
		if (m.check[i].tick == 0) {
			slot = static_cast<int>(i);
			break;
		}
	}
	const auto record = Memory::Resolve(args.args_addr, bytes);
	if (slot < 0 || !record) {
		m.no_check++; // drawn from the CPU read all the same; the site stays proving
		return path;
	}
	auto& c = m.check[slot];
	std::memset(static_cast<uint8_t*>(m.checks.contents) + uint64_t(slot) * Mode4::CheckBytes, 0xff, Mode4::CheckBytes);
	Sync::NoteGpuRead(args.args_addr, bytes);
	if (!EncodeMeshIndirect(record.buffer, record.offset, in, m.checks, uint64_t(slot) * Mode4::CheckBytes)) {
		m.no_check++;
		return path;
	}
	(void)Sync::OnCpuRead(args.args_addr, bytes);
	uint32_t words[5] {};
	if (!Memory::Read(args.args_addr, words, bytes)) {
		m.no_check++;
		c.tick = Sync::CurrentTick(); // (let the GPU finish with the slot; not compared)
		c.gen  = UINT32_MAX;
		c.address = 0;
		return path;
	}
	c.address = args.args_addr;
	c.gen     = gen;
	c.frame   = frame;
	std::memcpy(c.words, words, sizeof(words));
	ConvertMeshRecord(in, words, c.expected);
	c.tick = Sync::CurrentTick();
	return path;
}

// NPS5_PSM_DRAWPROF=1: where a draw's CPU time goes, one line every 300 frames.
enum class Lap : uint8_t { Targets, PrepareVs, PreparePs, ProgramPs, ProgramVs, Modules, Resolve, Input, Pipeline, Pass, State, Encode, Count };
struct DrawProfile {
	bool     on = EnvBool("NPS5_PSM_DRAWPROF", false);
	uint64_t last = 0, draws = 0, reused = 0, ns[static_cast<int>(Lap::Count)] {};
	void     Begin() {
		if (on) {
			last = NowNs();
			draws++;
		}
	}
	void Mark(Lap lap) {
		if (on) {
			const auto now = NowNs();
			ns[static_cast<int>(lap)] += now - last;
			last = now;
		}
	}
	void Report(DrawProfile& encode, DrawProfile& ahead) {
		if (!on || draws == 0) {
			return;
		}
		static const char* const names[] = {"targets", "prep-vs", "prep-ps", "prog-ps", "prog-vs", "modules",
		                                    "resolve", "input", "pipeline", "pass", "state", "encode"};
		char text[512];
		int  at = 0;
		for (int i = 0; i < static_cast<int>(Lap::Count); i++) {
			at += std::snprintf(text + at, sizeof(text) - static_cast<size_t>(at), " %s %.0f", names[i],
			                    static_cast<double>(ns[i] + encode.ns[i] + ahead.ns[i]) / static_cast<double>(draws));
			ns[i] = encode.ns[i] = ahead.ns[i] = 0;
		}
		PSM_LOG("draw profile, ns a draw (%llu draws, %llu stages reused):%s",
		        static_cast<unsigned long long>(draws), static_cast<unsigned long long>(reused), text);
		reused = 0;
		draws = 0;
	}
};
DrawProfile& Profile() {
	static auto* profile = new DrawProfile;
	return *profile;
}
DrawProfile& EncodeProfile() { // EncodeDraw's, which may run on the draw stage's thread
	static auto* profile = new DrawProfile;
	return *profile;
}
DrawProfile& AheadProfile() { // PreparePrograms', on the thread that prepares for the stage
	static auto* profile = new DrawProfile;
	return *profile;
}
// PrepareDraw's of the calling thread: with NPS5_PSM_THREADS=3 any of the three may prepare at once.
DrawProfile& PrepareProfile() {
	return StageQueue::OnAhead() ? AheadProfile() : StageQueue::OnStage() ? EncodeProfile() : Profile();
}
DrawCounters& PrepareCounters() {
	auto& d = D();
	return StageQueue::OnAhead() ? d.prepared_ahead : StageQueue::OnStage() ? d.counters : d.prepared;
}

bool DrawImpl(const HW::Context& ctx, const HW::UserConfig& ucfg, const HW::Shader& shaders,
              const DrawArgs& args, uint32_t target_filter, uint32_t& split);

// The first half of a draw: its targets, programs and resources, from the registers and guest memory,
// into `job`. With the draw stage (NPS5_PSM_THREADS=1) the stage records earlier draws meanwhile, so
// for a Queueable() draw this touches nothing of the renderer but the programs and what any thread
// may ask (memory maps, pending GPU writes).
// target_filter: the colour slots this pass of the draw may write; split: receives the slots left
// for a second pass.
enum class Prepared : uint8_t { Done, Refused, Encode, Sync }; // nothing to draw | Draw() returns false | EncodeDraw | drain and draw synchronously
// NPS5_PSM_RECT_INDIRECT=1 (default off): a non-indexed indirect draw of a rectangle list without vertex buffers is drawn
// natively (the vertex variant that makes the fourth corner, ShaderFlagRectList) from records converted on the GPU behind
// whatever wrote them (psm_rect_indirect: n guest vertices -> n / 3 * 6, the first vertex doubled, as the direct draw does)
// instead of going back to the caller, whose CPU read of the record waits for the whole frame. Pure: RectIndirectRecord.
bool RectIndirectOn() {
	static const bool on = EnvBool("NPS5_PSM_RECT_INDIRECT", false);
	return on;
}

// NPS5_PSM_REFUSE_LOG=1 (off, diagnostic; psm_draw_util.h RefusalLog): why an indirect draw goes back to the caller's CPU read.
Prepared RefusedBecause(const char* why, const DrawArgs& args, uint32_t primitive, bool indexed, int mesh) {
	static const bool on = EnvBool("NPS5_PSM_REFUSE_LOG", false);
	if (on) [[unlikely]] {
		static std::mutex mutex;
		static RefusalLog log;
		std::lock_guard   lock(mutex);
		if (log.Take(why, primitive)) {
			PSM_LOG("indirect draw refused (%s): prim %u indexed %d mesh %d record 0x%llx count %u at 0x%llx stride %llu", why, primitive,
			        indexed ? 1 : 0, mesh, static_cast<unsigned long long>(args.args_addr), args.max_count,
			        static_cast<unsigned long long>(args.count_addr), static_cast<unsigned long long>(args.stride));
		}
	}
	return Prepared::Refused;
}

NSString* const RectIndirectKernel = @R"(
#include <metal_stdlib>
using namespace metal;
kernel void psm_rect_indirect(device const uint* r [[buffer(0)]], device uint* o [[buffer(1)]],
                              constant uint2& in [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if (i >= in.x) return;
  device const uint* s = r + i * (in.y / 4u);
  device uint* d = o + i * 4u;
  const uint rects = s[0] / 3u;
  const bool ok = rects <= 4194304u && s[1] <= 65536u;
  d[0] = ok ? rects * 6u : 0u; d[1] = ok ? s[1] : 0u; d[2] = s[2] * 2u; d[3] = s[3];
}
)";

// NPS5_PSM_GPU_INSTANCES (psm_gpu_instances.h): the inherited instance count goes from guest memory into the draw's
// indirect record on the GPU. One thread: the CPU's record, its dword 1 from the guest word (bounded).
NSString* const GpuInstancesKernel = [NSString stringWithUTF8String:GpuInstances::KernelSource];
uint32_t GpuInstancesWord() {
	static const uint32_t word = GpuInstances::ParseWord(std::getenv("NPS5_PSM_GPU_INSTANCES"));
	return word;
}
struct GpuInstanceCounts {
	std::atomic<uint64_t> gpu {0}, cpu {0}, no_source {0}, no_kernel {0};
	uint64_t              last_line = 0;
};
GpuInstanceCounts& GI() {
	static auto* counts = new GpuInstanceCounts;
	return *counts;
}
void GpuInstancesLine(uint64_t frame) {
	auto& g = GI();
	if (frame < g.last_line + 300u) {
		return;
	}
	g.last_line = frame;
	PSM_LOG("gpu instances f%llu: word %u | inherited counts read on the GPU %llu, on the CPU %llu (no source %llu, no kernel %llu)",
	        static_cast<unsigned long long>(frame), GpuInstancesWord(), static_cast<unsigned long long>(g.gpu.load()),
	        static_cast<unsigned long long>(g.cpu.load()), static_cast<unsigned long long>(g.no_source.load()),
	        static_cast<unsigned long long>(g.no_kernel.load()));
}
// Records the kernel on the compute encoder (ends the open pass). False: nothing recorded.
bool EncodeGpuInstances(const Memory::BufferRef& source, const GpuInstances::Record& record, const Memory::UploadRef& out) {
	id<MTLComputePipelineState> pipeline = Compute::BuiltinPipeline("psm_gpu_instances", GpuInstancesKernel, @"psm_gpu_instances");
	if (pipeline == nil || !source || out.buffer == nil) {
		return false;
	}
	id<MTLComputeCommandEncoder> encoder = ComputeEncoder();
	Sync::BeforeDispatch(encoder, true);
	[encoder setComputePipelineState:pipeline];
	[encoder setBuffer:source.buffer offset:source.offset atIndex:0];
	[encoder setBuffer:out.buffer offset:out.offset atIndex:1];
	[encoder setBytes:&record length:sizeof(record) atIndex:2];
	[encoder dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
	return true;
}

// Its first part: what the registers say (targets, the stages' inputs). The second, PreparePrograms, finds the programs
// and their resources; with NPS5_PSM_THREADS=3 it runs on a thread of its own, beside this part of later draws.
Prepared PrepareInputs(const HW::Context& ctx, const HW::UserConfig& ucfg, const HW::Shader& shaders,
                       const DrawArgs& args, uint32_t target_filter, uint32_t& split, DrawJob& job,
                       bool queuing = false) {
	auto& d       = D();
	auto& profile = PrepareProfile();
	auto& counts  = PrepareCounters();
	profile.Begin();
	if (!d.initialized) {
		d.initialized = true;
		InitPipelines(std::getenv("NPS5_PSM_CACHE_DIR"));
		Cache::WaitPrepared();
	}
	const bool indirect =
	    args.kind == DrawArgs::Kind::AutoIndirect || args.kind == DrawArgs::Kind::IndexedIndirect;
	const bool indexed =
	    args.kind == DrawArgs::Kind::Indexed || args.kind == DrawArgs::Kind::IndexedIndirect;
	if (!indirect && (args.index_count == 0 || args.instance_count == 0)) {
		return Prepared::Done;
	}
	if (!Guard::MaySubmit() && !Guard::AwaitRecovery()) {
		return Prepared::Done; // the guard stopped the renderer: nothing more is encoded
	}
	// A garbage count can hang the GPU.
	if (!indirect && (args.index_count > (1u << 24u) || args.instance_count > (1u << 20u) ||
	                  uint64_t {args.index_count} * args.instance_count > (uint64_t {1} << 26u))) {
		Unsupported("draw with an absurd count");
		counts.unsupported++;
		return Prepared::Done;
	}
	if (ConsumeTargetOp(ctx)) {
		return Prepared::Done;
	}
	if (shaders.GetVs().es_regs.data_addr == 0) {
		counts.no_target++;
		return Prepared::Done;
	}
	Primitive primitive;
	if (!GuestPrimitive(ucfg.GetPrimType(), primitive)) {
		counts.unsupported++;
		return Prepared::Done;
	}
	if (indirect && (primitive.fan || primitive.quads || primitive.rects) &&
	    !(primitive.rects && !indexed && RectIndirectOn())) {
		return RefusedBecause(primitive.rects ? "rect list" : primitive.quads ? "quad list" : "fan", args, static_cast<uint32_t>(ucfg.GetPrimType()), indexed,
		                      -1); // the caller reads the record on the CPU
	}

	job.probe_dissolve = false;
	auto& pass = job.pass;
	pass       = PassInfo {};
	BuildPass(ctx, pass);
	// Without a target a draw can still write memory from its pixel shader (decided below).
	static const bool noop_ps_stores = NoopPsStoresOn(std::getenv("NPS5_PSM_NOOP_PS_STORES"));
	const bool        ps_flags       = PixelShaderActive(ctx, shaders);
	const bool        ps_tried       = PixelProgramTried(ps_flags, noop_ps_stores, pass.Empty(), pass.unsupported != nullptr,
	                                                     shaders.GetPs().ps_regs.data_addr);
	if (pass.Empty() && (pass.unsupported != nullptr || !ps_tried)) {
		counts.no_target++;
		if (DrawLogTake(d)) {
			PSM_LOG("draw f%llu no target (%s) prim %u n %u mode %u target mask %x shader mask %x c0 %llx "
			        "ps %llx z %d zinfo %u stencil %d",
			        static_cast<unsigned long long>(d.frame),
			        pass.unsupported != nullptr ? pass.unsupported : "none",
			        static_cast<unsigned>(ucfg.GetPrimType()), args.index_count,
			        ctx.GetColorControl().mode, ctx.GetRenderTargetMask(),
			        ctx.GetShaderRegisters().m_cbShaderMask,
			        static_cast<unsigned long long>(ctx.GetRenderTarget(0).base.addr),
			        static_cast<unsigned long long>(shaders.GetPs().ps_regs.data_addr),
			        ctx.GetDepthControl().z_enable ? 1 : 0,
			        static_cast<unsigned>(ctx.GetDepthRenderTarget().z_info.format),
			        ctx.GetDepthControl().stencil_enable ? 1 : 0);
		}
		return Prepared::Done;
	}

	profile.Mark(Lap::Targets);
	// Shader stages.
	const bool ps_active = ps_tried;
	job.noop_ps          = ps_tried && !ps_flags;
	(void)ShaderTakePrepareFailed();
	auto&      vertex_info   = job.vertex_info;
	auto&      vertex_params = job.vertex_params;
	vertex_params            = PrepareProgram(shaders.GetVs(), ctx, ucfg, vertex_info);
	if (ShaderTakePrepareFailed()) {
		counts.unsupported++;
		return Prepared::Done;
	}
	const bool mesh = vertex_info.logical_stage == ShaderType::Mesh;
	profile.Mark(Lap::PrepareVs);
	// NPS5_PSM_RECT_INDIRECT let indirect rectangle lists through above; those the native path cannot draw go to the CPU read.
	if (indirect && primitive.rects &&
	    !RectIndirectNative(RectIndirectOn(), indexed, mesh, vertex_info.buffers_num, args.max_count, args.stride)) {
		return RefusedBecause("rect list, not native", args, static_cast<uint32_t>(ucfg.GetPrimType()), indexed, mesh ? 1 : 0);
	}
	if (queuing && indirect && mesh) {
		return Prepared::Sync; // mesh indirect draws run synchronously (may touch DelayedMeshDraw/CheckMeshIndirect)
	}
	// (Records that are known and bounded keep nothing waiting: psm_records.h.)
	if (!mesh && indirect && !(Records::On() && args.count_addr == 0 && Records::Known(args.args_addr, args.max_count, args.stride, indexed, args.index_buffer_size))) {
		g_native_counts_frame.store(d.frame + 1u, std::memory_order_relaxed);
	}
	if (mesh && indirect) {
		// The engine's per-flip draw with fewer indices than one primitive: it draws nothing,
		// whatever its record holds (host_gpu/renderer/meshIndirect.h AlwaysEmpty).
		if (indexed && args.index_buffer_size != 0 &&
		    vertex_info.mesh.InputPrimitiveCount(args.index_buffer_size) == 0) {
			return Prepared::Done;
		}
		// NPS5_PSM_NATIVE_MESH_INDIRECT: 1 converts the record on the GPU, 2 only checks what that
		// gives (logged; the draw itself takes the CPU path), 3 draws with the record of one or two
		// frames ago, 0 (default: a GPU hang was seen in a build that had 1 on) leaves it all to the
		// CPU.
		if (NativeMeshIndirect() == 3 && args.max_count == 1 && args.count_addr == 0 &&
		    FinishMeshStage(vertex_info)) {
			DrawArgs direct;
			switch (DelayedMeshDraw(vertex_info.mesh, args, indexed, d.frame, target_filter == ~0u,
			                        direct)) {
				case DelayedRecord::Cpu: return RefusedBecause("mesh mode 3 record", args, static_cast<uint32_t>(ucfg.GetPrimType()), indexed, 1);
				case DelayedRecord::Nothing: return Prepared::Done;
				case DelayedRecord::Draw:
					return DrawImpl(ctx, ucfg, shaders, direct, target_filter, split)
					           ? Prepared::Done
					           : Prepared::Refused;
			}
		}
		bool mode4_gpu = false;
		static const bool mesh_turns = EnvInt("NPS5_PSM_MESH_TURNS", 0) != 0;
		if (NativeMeshIndirect() == 4 && Settings::MeshTurnOn(mesh_turns, GetCounters().presents.load(std::memory_order_relaxed))) {
			if (const auto bypass = Mode4BypassMode(); bypass != MeshBypassMode::Off) {
				const auto&          b = ctx.GetBlendControl(0);
				const MeshBypassInfo info {
				    .dissolve_on   = Dissolve::Config().ms > 0,
				    .vertex_hash   = vertex_params.hash,
				    .dissolve_hash = Dissolve::Vertex,
				    .point_list    = primitive.type == MTLPrimitiveTypePoint,
				    .blend_enable  = static_cast<bool>(b.enable),
				    .blend_bypass  = static_cast<bool>(ctx.GetRenderTarget(0).info.blend_bypass),
				    .color_mask    = pass.color_mask,
				    .layers        = pass.layers,
				    .depth_bound   = pass.depth.bound,
				    .depth_clear   = pass.depth.depth_clear,
				    .stencil_clear = pass.depth.stencil_clear,
				    .stencil_write = pass.depth.stencil_write,
				};
				if (MeshBypassMatches(bypass, info)) {
					auto& m         = M4();
					bool  do_bypass = bypass != MeshBypassMode::Demand;
					if (bypass == MeshBypassMode::Demand) {
						Mode4ProbeHarvest(d.frame);
						do_bypass = m.dissolve_gate.ShouldBypass(d.frame);
					}
					if (do_bypass) {
						m.bypassed++;
						Mode4Line(d.frame);
						if (!m.told_bypass) {
							m.told_bypass = true;
							PSM_LOG("mesh indirect mode 4: 0x%llx vs %016llx bypassed to CPU path (NPS5_PSM_MESH_BYPASS=%u)",
							        static_cast<unsigned long long>(args.args_addr),
							        static_cast<unsigned long long>(vertex_params.hash),
							        static_cast<unsigned>(bypass));
						}
						return RefusedBecause("mesh mode 4 bypass", args, static_cast<uint32_t>(ucfg.GetPrimType()), indexed, 1);
					}
					job.probe_dissolve = true;
				}
			}
			static const bool restart_on = EnvBool("KYTY_MESH_RESTART", false) && EnvBool("NPS5_PSM_MESH_RESTART", false);
			const uint32_t    isize      = args.index_type == 1 ? 4 : (args.index_type == 2 ? 1 : 2);
			const bool        restart    = restart_on && indexed &&
			                       RestartMarker(ucfg.GetPrimitiveResetControl(), ctx.GetPrimitiveResetIndex(), ucfg.GetPrimType(), isize)
			                           .has_value();
			bool shrunk = false; // a large mesh is drawn in parts (ShrinkMesh below): its push block needs a group dword per part
			if (d.large_any.load(std::memory_order_acquire)) {
				const std::lock_guard lock(d.large_mutex);
				shrunk = d.large_meshes.find(vertex_params.hash) != d.large_meshes.end();
			}
			if (!FinishMeshStage(vertex_info)) {
				counts.unsupported++;
				return Prepared::Done;
			}
			mode4_gpu = Mode4Draw(vertex_info.mesh, args, indexed, restart, shrunk, d.frame) == MeshPath::Gpu;
		}
		if (!mode4_gpu && (NativeMeshIndirect() != 1 || args.max_count != 1 || args.count_addr != 0)) {
			if (NativeMeshIndirect() == 2 && args.max_count == 1 && FinishMeshStage(vertex_info)) {
				CheckMeshIndirect(vertex_info.mesh, args, indexed, d.frame);
			}
			return RefusedBecause(NativeMeshIndirect() == 4 ? "mesh mode 4 cpu" : "mesh indirect", args, static_cast<uint32_t>(ucfg.GetPrimType()), indexed,
			                      1); // the caller reads the records on the CPU
		}
	}
	if (mesh && d.large_any.load(std::memory_order_acquire)) {
		const std::lock_guard lock(d.large_mutex);
		if (const auto it = d.large_meshes.find(vertex_params.hash); it != d.large_meshes.end()) {
			(void)ShrinkMesh(vertex_info.mesh, it->second);
		}
	}
	if (mesh && !FinishMeshStage(vertex_info)) {
		counts.unsupported++;
		return Prepared::Done;
	}
	auto& pixel_params = job.pixel_params;
	auto& pixel_info   = job.pixel_info;
	pixel_params       = {};
	pixel_info         = {};
	if (ps_active) {
		std::array<Prospero::ColorComponentMapping, 8> mapping {};
		for (uint32_t slot = 0; slot < 8; slot++) {
			if (pass.color[slot].bound) {
				mapping[slot] = pass.color[slot].export_mapping;
			}
		}
		pixel_params = PrepareProgram(shaders.GetPs(), ctx.GetShaderRegisters(), mapping, pixel_info);
		ApplyPixelState(ctx, ucfg, mesh, pass, pixel_info);
	}
	ApplyClipSpace(ctx, vertex_info);
	ApplyFoliage(vertex_info, vertex_params.hash, pixel_params.hash, vertex_params.code); // (KYTY_FOLIAGE_FILE)
	if (DrawSwitchedOff(g_skip_vertex, g_skip_pixel, vertex_params.hash, pixel_params.hash, ps_active,
	                    indirect ? 0u : args.index_count)) [[unlikely]] {
		counts.switched_off++;
		return Prepared::Done;
	}
	// NPS5_PSM_QUERY_SKIP (off): an occlusion query's box, which EncodeDraw leaves out, is left out here once
	// its programs are known to write no memory; 2: it goes on, and EncodeDraw says where that would be wrong.
	static const int64_t query_skip = EnvInt("NPS5_PSM_QUERY_SKIP", 0);
	job.programs   = vertex_params.hash ^ (ps_active ? std::rotl(pixel_params.hash, 17) : 0u);
	job.query_only = query_skip != 0 && !mesh && OcclusionDrawSkip::Enabled() &&
	                 !WritesTargets(pass.color_mask, pass.depth.bound, pass.depth.depth_write, pass.depth.depth_clear,
	                                pass.depth.stencil_write, pass.depth.stencil_clear) &&
	                 d.query_programs.Has(job.programs);
	if (job.query_only && query_skip == 1) {
		counts.query_only++;
		return Prepared::Done;
	}
	job.primitive = primitive;
	job.ps_active = ps_active;
	profile.Mark(Lap::PreparePs);
	return Prepared::Encode;
}

Prepared PrepareDraw(const HW::Context& ctx, const HW::UserConfig& ucfg, const HW::Shader& shaders,
                     const DrawArgs& args, uint32_t target_filter, uint32_t& split, DrawJob& job,
                     bool queuing = false);

Prepared PreparePrograms(const HW::Context& ctx, const HW::UserConfig& ucfg, const HW::Shader& shaders,
                         const DrawArgs& args, uint32_t target_filter, uint32_t& split, DrawJob& job) {
	auto&      d             = D();
	auto&      profile       = PrepareProfile();
	auto&      counts        = PrepareCounters();
	auto&      pass          = job.pass;
	auto&      vertex_info   = job.vertex_info;
	auto&      pixel_info    = job.pixel_info;
	const auto &vertex_params = job.vertex_params, &pixel_params = job.pixel_params;
	const auto& primitive    = job.primitive;
	const bool  ps_active    = job.ps_active;
	const bool  mesh         = vertex_info.logical_stage == ShaderType::Mesh;
	const bool  indirect =
	    args.kind == DrawArgs::Kind::AutoIndirect || args.kind == DrawArgs::Kind::IndexedIndirect;
	if (StageQueue::OnAhead()) {
		profile.Begin();
	}
	uint32_t push_cursor = IR::PushData::GraphicsPushStart(
	    mesh ? IR::PushData::MeshDrawDwords(vertex_info.mesh.split_groups != 0) : 0,
	    vertex_info.user_clip_planes);
	const Program* pixel = nullptr;
	job.counting         = nullptr;
	if (ps_active) {
		// The twin with the mip statistics has its depth test before the shader: what it discards would leave its depth.
		const bool may_count = !((pixel_info.ps_pixel_kill_enable || ctx.GetShaderRegisters().AlphaToMask()) &&
		                         ShaderRecompiler::DrawWritesDepthOrStencil(ctx));
		pixel = GetProgram(pixel_params, pixel_info, job.pixel_prep, push_cursor, may_count, LodStats::Waits(), job.counting);
		if (pixel == nullptr) {
			counts.unsupported++;
			return Prepared::Done;
		}
	}
	profile.Mark(Lap::ProgramPs);
	// The targets are those the pixel program exports to.
	uint32_t exported = 0;
	if (pixel != nullptr) {
		for (const auto& output: pixel->info.info.outputs) {
			if (output.kind == IR::StageOutputKind::Mrt) {
				exported |= 1u << (output.location & 7u);
			}
		}
	}
	LimitColorSlots(pass, exported & target_filter);
	job.twice = 0;
	if (target_filter == ~0u) {
		split = AliasedSlots(pass);
		const auto second = split;
		// One slot more on the same image (its alpha, say): not in a pass of its own.
		static const bool in_pass = EnvBool("NPS5_PSM_SPLIT_IN_PASS", false);
		if (in_pass && std::has_single_bit(split) && !indirect) {
			const auto slot = static_cast<uint32_t>(std::countr_zero(split));
			for (uint32_t lower = 0; lower < slot && job.twice == 0; lower++) {
				const auto &a = pass.color[lower], &b = pass.color[slot];
				if (a.bound && a.surface.address == b.surface.address && a.mip == b.mip && a.base_layer == b.base_layer &&
				    a.layer_count == b.layer_count && a.pixel_format == b.pixel_format) {
					job.twice      = static_cast<uint8_t>(slot);
					job.twice_to   = static_cast<uint8_t>(lower);
					job.twice_mask = b.write_mask;
					split          = 0;
				}
			}
		}
		if (in_pass && split != 0) {
			static std::atomic<uint32_t> logged {0};
			if (logged.fetch_add(1, std::memory_order_relaxed) < 8) {
				const auto  slot = static_cast<uint32_t>(std::countr_zero(split));
				const auto &a = pass.color[slot], &b = pass.color[0];
				PSM_LOG("split: in two passes: slots %x of %x, mesh %d, indirect %d | slot %u: layers %u+%u format %u, slot 0: %u+%u %u, the same image %d",
				        split, pass.color_mask, mesh ? 1 : 0, indirect ? 1 : 0, slot, a.base_layer, a.layer_count,
				        static_cast<uint32_t>(a.pixel_format), b.base_layer, b.layer_count, static_cast<uint32_t>(b.pixel_format),
				        a.surface.address == b.surface.address ? 1 : 0);
			}
		}
		LimitColorSlots(pass, exported & ~second);
	}
	if (pass.Empty()) {
		// A pixel shader that writes buffers or images draws without attachments. (Not the second
		// half of a split draw: its targets were taken away from it.)
		const bool kept = target_filter == ~0u && pixel != nullptr && WritesMemory(pixel->info) && UseNoTargets(ctx, pass);
		if (job.noop_ps) {
			NoteNoopPs(pixel != nullptr ? pixel->info.shader_hash : 0, pixel != nullptr && WritesMemory(pixel->info), kept,
			           ctx.GetRenderTarget(0).base.addr);
		}
		if (!kept) {
			counts.no_target++;
			return Prepared::Done;
		}
	}
	static const bool mesh_fields = EnvBool("NPS5_PSM_MESH_FIELDS", false); // (psm_draw_util.h)
	if (LinksPixelParameters(ps_active, mesh, primitive.rects, mesh_fields)) {
		ShaderLinkVertexPixelParameters(vertex_info, pixel_info);
	} else {
		vertex_info.param_alias_mask = 0;
	}
	const Program* vertex = GetProgram(vertex_params, vertex_info, job.vertex_prep, push_cursor);
	if (vertex == nullptr) {
		counts.unsupported++;
		return Prepared::Done;
	}
	// NPS5_PSM_VS_WRITES=1: name each vertex program that writes memory (a feedback store, e.g. the wind
	// programs' atomic) once, with the foliage lever's ops it got and whether its row has any: the
	// candidates for lever rows. (Elided stores keep their bindings, so a lever variant still counts.)
	static const bool vs_writes = EnvBool("NPS5_PSM_VS_WRITES", false);
	if (vs_writes && !mesh && WritesMemory(vertex->info)) [[unlikely]] {
		static std::mutex                   mu;
		static std::unordered_set<uint64_t> seen;
		std::lock_guard                     lock(mu);
		if (seen.insert(vertex_params.hash).second) {
			const auto row = FoliageLever::ForDraw(vertex_params.hash, ps_active ? pixel_params.hash : 0, ps_active);
			std::fprintf(stderr, "[psm] vs writes memory: %016llx ps %016llx wind_ops %u lever row %s (ops %u pins %u)\n",
			             static_cast<unsigned long long>(vertex_params.hash),
			             static_cast<unsigned long long>(ps_active ? pixel_params.hash : 0), vertex_info.wind_ops,
			             row.Any() ? "yes" : "no", row.ops, row.pins.count);
		}
	}
	if (mesh) {
		// More than Metal takes: once more, with smaller groups. (The first pipeline would fail, and the draws
		// until then be missing.)
		const auto& outputs = vertex->info.info.outputs;
		const auto  bytes   = MeshOutputBytes(vertex_info.mesh, static_cast<uint32_t>(std::count_if(outputs.begin(), outputs.end(), [](const auto& output) {
			                                                      return output.kind == IR::StageOutputKind::Parameter;
		                                                      })));
		if (bytes > MaxMeshOutput && LimitMesh(d, vertex_params.hash, vertex_info.mesh, bytes)) {
			return PrepareDraw(ctx, ucfg, shaders, args, target_filter, split, job);
		}
	}
	job.vertex      = vertex;
	job.pixel       = pixel;
	job.vertex_hash = vertex_params.hash;
	profile.Mark(Lap::ProgramVs);
	return Prepared::Encode;
}

Prepared PrepareDraw(const HW::Context& ctx, const HW::UserConfig& ucfg, const HW::Shader& shaders,
                     const DrawArgs& args, uint32_t target_filter, uint32_t& split, DrawJob& job,
                     bool queuing) {
	const auto inputs = PrepareInputs(ctx, ucfg, shaders, args, target_filter, split, job, queuing);
	return inputs == Prepared::Encode ? PreparePrograms(ctx, ucfg, shaders, args, target_filter, split, job) : inputs;
}

// The second half: binds the resources of a prepared draw and records it. `args` are the prepared
// draw's, ctx and ucfg the registers it was prepared with.
// NPS5_PSM_FEEDBACK_EARLY=2: the word (psm_feedback_early.h Mode), its in-run turns (NPS5_PSM_FEEDBACK_EARLY_TURNS=1: only in odd
// windows of 200 presents, as NPS5_PSM_MESH_TURNS; measurement) and, for NPS5_PSM_FEEDBACK_EARLY_VERIFY (psm_fe2verify.h), the
// twin draw this thread is in: 1 the early one, 2 the plain one after it.
bool KillEarlyOn() {
	static const bool on = FeedbackEarly::Mode(std::getenv("NPS5_PSM_FEEDBACK_EARLY")) == 2;
	return on;
}
struct KillTwin {
	int  phase = 0;
	bool early_drawn = false, drawn = false;
};
thread_local KillTwin t_kill_twin;

// The draw facts TakesKillEarly reads: the pixel program's and this draw's own depth / stencil writes.
EarlyCensus::Draw KillEarlyFacts(const HW::Context& ctx, const ShaderModule& pixel, bool has_depth, bool has_stencil, bool coverage,
                                 bool clear_in_draw) {
	EarlyCensus::Draw cd;
	cd.has_pixel           = pixel.state.load(std::memory_order_acquire) == ShaderState::Ready;
	cd.depth_bound         = has_depth || has_stencil;
	cd.early_tests         = pixel.refl.early_tests;
	cd.uses_bindless       = pixel.refl.uses_bindless;
	cd.has_discard         = pixel.refl.has_discard;
	cd.writes_depth_export = pixel.refl.writes_depth;
	StencilRefs refs;
	const auto  dsk        = MakeDepthStencil(ctx, has_depth, has_stencil, refs);
	cd.depth_write         = dsk.depth_write != 0;
	cd.stencil_write       = dsk.stencil != 0 && (dsk.front.write_mask != 0 || dsk.back.write_mask != 0);
	cd.alpha_to_coverage   = coverage;
	cd.clear_in_draw       = clear_in_draw;
	cd.gpu_occlusion_counter = false; // psm never sets a visibility result mode (queries are answered without the GPU)
	return cd;
}

bool EncodeDrawOne(const HW::Context& ctx, const HW::UserConfig& ucfg, const DrawArgs& args, DrawJob& job);

bool EncodeDraw(const HW::Context& ctx, const HW::UserConfig& ucfg, const DrawArgs& args,
                DrawJob& job) {
	const bool ok = EncodeDrawOne(ctx, ucfg, args, job);
	if (t_kill_twin.phase == 2) [[unlikely]] {
		Fe2Verify::End(t_kill_twin.early_drawn, t_kill_twin.drawn, job.pixel != nullptr ? job.pixel->info.shader_hash : 0);
		t_kill_twin = {};
	}
	return ok;
}

bool EncodeDrawOne(const HW::Context& ctx, const HW::UserConfig& ucfg, const DrawArgs& args,
                DrawJob& job) {
	auto&          d           = D();
	auto&          profile     = EncodeProfile();
	auto&          pass        = job.pass;
	auto&          vertex_info = job.vertex_info;
	auto&          pixel_info  = job.pixel_info;
	const auto&    primitive   = job.primitive;
	const Program* vertex      = job.vertex;
	const Program* pixel       = job.pixel;
	const bool     ps_active   = job.ps_active;
	const bool     mesh        = vertex_info.logical_stage == ShaderType::Mesh;
	const bool     indirect =
	    args.kind == DrawArgs::Kind::AutoIndirect || args.kind == DrawArgs::Kind::IndexedIndirect;
	const bool indexed =
	    args.kind == DrawArgs::Kind::Indexed || args.kind == DrawArgs::Kind::IndexedIndirect;
	profile.Begin();
	// Nothing of the draw is resolved yet, so it may begin the next tick.
	static const FlushWord dry_word {std::getenv("NPS5_PSM_FLUSH_DRY")};
	if (CommitBeforePass(Sync::FlushState()) && CommandBufferOpen() && OpensPass(pass)) {
		Sync::CommitBeforePass();
	} else if (static FlushDry dry; dry_word.count != 0 &&
	           dry.BeforeDraw(Sync::CurrentTick(), dry_word.At(GetCounters().presents.load(std::memory_order_relaxed)), Sync::Backlog) &&
	           CommandBufferOpen()) {
		Sync::CommitDry();
	}
	// MTLFunctions.
	uint32_t vertex_flags = ctx.GetClipControl().dx_clip_space ? ShaderFlagNone
	                                                           : ShaderFlagFixupClipSpace;
	// How long this draw may wait, in ns (< 0: until it is built).
	const bool other_target = Budget().NoteTarget(
	    pass.color_mask != 0 ? pass.color[std::countr_zero(pass.color_mask)].surface.address
	                         : pass.depth.surface.address,
	    d.frame);
	if (other_target && Compute::SkipsDispatches()) [[unlikely]] {
		for (uint32_t mask = pass.color_mask; mask != 0; mask &= mask - 1u) {
			Compute::NoteDrawTarget(pass.color[std::countr_zero(mask)].surface.address);
		}
		if (pass.depth.bound) {
			Compute::NoteDrawTarget(pass.depth.surface.address);
		}
	}
	// NPS5_PSM_SKIP_HOLES=1 (off): also one that leaves a hole may be left out (StandsAlone), and any number in a frame.
	static const bool skip_holes = EnvBool("NPS5_PSM_SKIP_HOLES", false);
	const auto&       depth      = ctx.GetDepthControl();
	const bool        counted    = args.kind == DrawArgs::Kind::Auto || args.kind == DrawArgs::Kind::Indexed;
	const bool        must_wait  = Budget().MustWait(pass.width, pass.height, pass.color_mask != 0) ||
	                       (!skip_holes && (Budget().LeftOutEnough() ||
	                                        !StandsAlone(depth.z_enable, pass.depth.bound && pass.depth.depth_write, depth.zfunc,
	                                                     counted ? args.index_count : UINT32_MAX)));
	const auto wait_ns   = [&]() -> int64_t {
		if (FixedWaitMs() != NoFixedWait) {
			return FixedWaitMs() < 0 ? -1 : FixedWaitMs() * 1000000;
		}
		return must_wait ? -1 : static_cast<int64_t>(Budget().RemainingNs());
	};
	const auto wait_ms = [&]() -> int64_t {
		const auto ns = wait_ns();
		return ns <= 0 ? ns : (ns + 999999) / 1000000;
	};
	const auto skip_pending = [&](const ShaderModule* module) {
		if (module->state.load(std::memory_order_acquire) == ShaderState::Ready ||
		    WaitModule(module, wait_ns())) {
			return false;
		}
		if (module->state.load(std::memory_order_acquire) == ShaderState::Failed) {
			d.counters.unsupported++;
		} else {
			d.counters.skipped_compiling++;
			Budget().NoteLeftOut();
		}
		if (pass.depth.bound && (pass.depth.depth_clear || pass.depth.stencil_clear)) {
			(void)BeginOrContinue(pass); // the clear is the pass's load action
		}
		return true;
	};
	// Rectangles: the vertex variant that makes the fourth corner (no vertex buffers).
	const bool rect_variant = primitive.rects && !mesh && vertex_info.buffers_num == 0 &&
	                          (args.kind == DrawArgs::Kind::Auto ||
	                           (args.kind == DrawArgs::Kind::AutoIndirect && RectIndirectOn())); // NPS5_PSM_RECT_INDIRECT
	if (rect_variant) {
		vertex_flags |= ShaderFlagRectList;
	} else if (primitive.rects) {
		Unsupported("rectangle list drawn as triangles");
	}
	auto* vertex_module = Module(*vertex, vertex_flags, 0); // both are requested before any wait
	auto* pixel_base    = pixel != nullptr ? Module(*pixel, ShaderFlagNone, 0) : nullptr;
	if (skip_pending(vertex_module)) {
		return true;
	}
	const ShaderModule* pixel_module    = nullptr;
	const ShaderModule* counting_module = nullptr; // its twin with the mip statistics, if that is built
	uint32_t            pixel_missing   = 0;       // (FEEDBACK_EARLY=2's variant is asked with the same)
	if (pixel != nullptr) {
		auto* module = pixel_base;
		if (skip_pending(module)) {
			return true;
		}
		const auto missing = module->refl.input_locations & ~vertex_module->refl.output_locations;
		pixel_missing      = missing;
		if (missing != 0) {
			module = Module(*pixel, ShaderFlagNone, missing);
			if (skip_pending(module)) {
				return true;
			}
		}
		static const bool drop_depth = [] {
			const bool on = DepthExport::ParseOn(std::getenv("NPS5_PSM_DROP_DEPTH_EXPORT"));
			if (on) PSM_LOG("draw: NPS5_PSM_DROP_DEPTH_EXPORT: pixel programs drop their depth export in passes without a depth target");
			return on;
		}();
		if (DepthExport::Drop(drop_depth, module->refl.writes_depth, pass.depth.bound)) [[unlikely]] {
			module = Module(*pixel, ShaderFlagNoDepthExport, missing);
			if (skip_pending(module)) {
				return true;
			}
		}
		pixel_module = module;
		if (job.counting != nullptr) {
			auto* twin = Module(*job.counting, ShaderFlagNone, missing, true);
			if (LodStats::Waits()) {
				(void)WaitModule(twin, -1);
			}
			if (twin->state.load(std::memory_order_acquire) == ShaderState::Ready && SameArguments(twin->refl, module->refl)) {
				counting_module = twin;
			}
		}
	}

	// A draw that can write nothing (an occlusion query's box; the queries are answered without the
	// GPU): host_gpu/renderer/occlusionDrawSkip.h.
	if (OcclusionDrawSkip::Enabled()) {
		OcclusionDrawSkip::DrawFacts facts;
		facts.mesh          = mesh;
		facts.color_count   = pass.color_mask;
		facts.depth_write   = pass.depth.bound && pass.depth.depth_write;
		facts.depth_clear   = pass.depth.bound && pass.depth.depth_clear;
		facts.stencil_write = pass.depth.bound && pass.depth.stencil_write;
		facts.stencil_clear = pass.depth.bound && pass.depth.stencil_clear;
		facts.shader_writes =
		    vertex_module->refl.writes_memory || vertex->info.has_address_writes ||
		    (pixel_module != nullptr &&
		     (pixel_module->refl.writes_memory || pixel->info.has_address_writes));
		if (OcclusionDrawSkip::Classify(facts) == OcclusionDrawSkip::Verdict::Skip) {
			d.counters.query_only++;
			d.query_programs.Add(job.programs);
			return true;
		}
		if (job.query_only) [[unlikely]] {
			PSM_LOG("query skip: WRONG, programs %016llx write", static_cast<unsigned long long>(job.programs));
		}
	}

	// Draw offsets.
	int32_t  vertex_offset  = 0;
	uint32_t first_instance = args.first_instance;
	if (!indirect && !args.offsets_from_args) {
		DrawOffsets(ucfg.GetIndexOffset(), vertex_info, vertex_offset, first_instance);
	}

	// CPU reads of bytes the GPU may still write: they can wait and commit, so before anything of
	// this draw is uploaded.
	uint32_t instance_count = args.instance_count;
	// NPS5_PSM_GPU_INSTANCES: the inherited count stays on the GPU (instance_count stays the front end's placeholder 1).
	bool gpu_instances = false;
	if (args.gpu_instance_address != 0 && GpuInstancesWord() != 0) {
		static const bool restart_word = EnvBool("KYTY_MESH_RESTART", false) && EnvBool("NPS5_PSM_MESH_RESTART", false);
		GpuInstances::Facts facts;
		facts.on           = GpuInstances::On(GpuInstancesWord(), GetCounters().presents.load(std::memory_order_relaxed));
		facts.address      = true;
		facts.indirect     = indirect;
		facts.mesh         = mesh;
		facts.mesh_split   = mesh && vertex_info.mesh.split_groups != 0;
		facts.mesh_restart = mesh && indexed && restart_word;
		facts.mesh_groups  = mesh ? MeshGroups(vertex_info.mesh, args.index_count) : 0u;
		facts.resolved     = facts.on && Memory::Resolve(args.gpu_instance_address, 4);
		gpu_instances      = GpuInstances::Eligible(facts);
		if (facts.on && !facts.resolved) {
			GI().no_source.fetch_add(1, std::memory_order_relaxed);
		}
		(gpu_instances ? GI().gpu : GI().cpu).fetch_add(1, std::memory_order_relaxed);
		GpuInstancesLine(d.frame);
	}
	if (args.gpu_instance_address != 0 && !gpu_instances) {
		BeforeCpRead(args.gpu_instance_address, 4);
		(void)Memory::ReadbackRange(args.gpu_instance_address, 4);
		(void)Memory::Read(args.gpu_instance_address, &instance_count, 4);
		if (instance_count == 0) {
			return true;
		}
	}
	uint32_t record_count = args.max_count;
	if (indirect && args.count_addr != 0) {
		uint32_t count = 0;
		BeforeCpRead(args.count_addr, 4);
		(void)Memory::ReadbackRange(args.count_addr, 4);
		(void)Memory::Read(args.count_addr, &count, 4);
		record_count = std::min(count, args.max_count);
		if (record_count == 0) {
			return true;
		}
	}
	d.guest_indices.clear();
	if (!mesh && (primitive.fan || primitive.quads) &&
	    (args.index_count > (1u << 22u) ||
	     (indexed && !ReadGuestIndices(args.index_addr, args.index_count, args.index_type,
	                                   d.guest_indices)))) {
		d.counters.unsupported++;
		return true;
	}
	// A strip with restart markers for a mesh shader: its runs.
	d.mesh_segments.clear();
	// NPS5_PSM_MESH_RESTART=1 besides the word, which every title's preset has: off until a game ran with
	// it (it reads the indices of each such draw on the CPU).
	static const bool mesh_restart =
	    EnvBool("KYTY_MESH_RESTART", false) && EnvBool("NPS5_PSM_MESH_RESTART", false);
	if (mesh && indexed && !indirect && mesh_restart) {
		const uint32_t size = args.index_type == 1 ? 4 : (args.index_type == 2 ? 1 : 2);
		const auto     marker = RestartMarker(ucfg.GetPrimitiveResetControl(), ctx.GetPrimitiveResetIndex(),
		                                      ucfg.GetPrimType(), size);
		if (marker.has_value() && ReadGuestIndices(args.index_addr, args.index_count,
		                                           args.index_type, d.guest_indices)) {
			SplitAtMarkers(d.guest_indices, *marker, vertex_info.mesh, d.mesh_segments);
			if (d.mesh_segments.empty()) {
				return true; // markers only
			}
		}
	}

	profile.Mark(Lap::Modules);
	if (Upscale::DrawActive() && pixel_module != nullptr) [[unlikely]] {
		if (Upscale::BeforeDraw(pixel->info, job.pixel_prep.resources, pass)) { // may end the open pass
			return true;
		}
	}
	// Resources: may upload, detile or end the open pass; nothing may be open after this.
	if (!ResolveDrawStage(d.vertex_slot, job.vertex_prep, vertex_info.stage, *vertex_module,
	                      d.counters.stage_reuse) ||
	    (pixel_module != nullptr &&
	     !ResolveDrawStage(d.pixel_slot, job.pixel_prep, pixel_info.stage, *pixel_module,
	                       d.counters.stage_reuse))) {
		d.vertex_slot.pass = d.pixel_slot.pass = 0;
		d.counters.unsupported++;
		return true;
	}
	// One stage's uploads can commit: the other stage's argument block then belongs to the old tick,
	// whose memory is used again once the GPU is done with it.
	const auto resolve_again = [&] {
		for (uint32_t attempt = 0; attempt < 3; attempt++) {
			const auto tick = Sync::CurrentTick();
			if (d.vertex_slot.bind.tick != tick) {
				d.vertex_slot.pass = 0;
				(void)ResolveStage(vertex_info.stage, *vertex_module, d.vertex_slot.bind);
			}
			if (pixel_module != nullptr && d.pixel_slot.bind.tick != tick) {
				d.pixel_slot.pass = 0;
				(void)ResolveStage(pixel_info.stage, *pixel_module, d.pixel_slot.bind);
			}
			if (tick == Sync::CurrentTick()) {
				break;
			}
		}
	};
	resolve_again();
	auto& vertex_bind = d.vertex_slot.bind;
	auto& pixel_bind  = d.pixel_slot.bind;
	profile.Mark(Lap::Resolve);
	// The vertex buffers, indices and arguments. False: the draw is left out.
	PipelineKey       key {};
	BufferView        vertex_views[PipelineKey::MaxVertexBuffers] {};
	IndexView         index;
	uint32_t          draw_count = args.index_count;
	Memory::BufferRef arguments;
	const auto        bind_inputs = [&]() -> bool {
		if (!mesh && !BindVertexInput(vertex_info, *vertex_module, key, vertex_views)) {
			d.counters.unsupported++;
			return false;
		}
		// Indices.
		if (!mesh && (primitive.fan || primitive.quads)) {
			ExpandFans(d.fan_indices, args.index_count, primitive.quads ? 4 : args.index_count,
			           d.guest_indices);
			if (d.fan_indices.empty()) {
				return false;
			}
			const auto upload = Memory::Upload(d.fan_indices.data(), d.fan_indices.size() * 4u, 16);
			index.buffer      = upload.buffer;
			index.offset      = upload.offset;
			index.type        = MTLIndexTypeUInt32;
			index.count       = static_cast<uint32_t>(d.fan_indices.size());
			draw_count        = index.count;
		} else if (!mesh && indexed) {
			const bool from_base = args.kind == DrawArgs::Kind::IndexedIndirect;
			index = BindIndexBuffer(from_base ? args.index_base_addr : args.index_addr,
			                        from_base ? args.index_buffer_size : args.index_count,
			                        args.index_type);
			if (index.buffer == nil) {
				d.counters.unsupported++;
				return false;
			}
			draw_count = index.count;
		}
		if (indirect) {
			arguments = Memory::Resolve(args.args_addr,
			                            uint64_t {args.max_count - 1u} * args.stride +
			                                (indexed ? 20u : 16u));
			if (!arguments) {
				d.counters.unsupported++;
				return false;
			}
		}
		return true;
	};
	if (!bind_inputs()) {
		return true;
	}
	// One of these ranges made pages change buffer while recorded work writes them (a first use over
	// a window border): that work is committed and waited for, and everything is resolved again.
	if (const auto tick = Memory::TakeUnorderedTick(); tick != 0 && !Sync::IsFree(tick)) [[unlikely]] {
		Sync::Wait(tick, Sync::WaitReason::CpuRead);
		resolve_again();
		key = {};
		std::fill(std::begin(vertex_views), std::end(vertex_views), BufferView {});
		index = {};
		if (!bind_inputs()) {
			return true;
		}
	}
	// The bindless tables of a vertex stage take the argument slots of the last vertex buffers.
	const bool bindless_vertex = !mesh && vertex_module->refl.uses_bindless;
	const auto bindless_slot   = [](uint32_t b) {
		return VertexBufferTop - b <= BindlessBufferIndex + IR::BindlessRuntimeRequests;
	};
	for (uint32_t b = 0; bindless_vertex && b < PipelineKey::MaxVertexBuffers; b++) {
		if (key.buffers[b].used != 0 && bindless_slot(b)) {
			Unsupported("bindless vertex shader with too many vertex buffers");
			d.counters.unsupported++;
			return true;
		}
	}

	profile.Mark(Lap::Input);
	// The pipeline of the draw in a pass of `formats`.
	key.vertex_key        = vertex_module->key;
	key.fragment_key      = pixel_module != nullptr ? pixel_module->key : 0;
	key.topology          = static_cast<uint8_t>(primitive.cls);
	key.mesh              = mesh ? 1 : 0;
	const auto set_formats = [&](const TargetFormats& formats) {
		for (uint32_t slot = 0; slot < 8; slot++) {
			key.color_format[slot] = formats.color[slot];
			key.blend[slot]        = {};
			// Only what the draw's own targets and the pixel shader's exports have is written: an
			// open pass may hold more attachments.
			if (key.color_format[slot] == 0 || !pass.color[slot].bound || pixel_module == nullptr ||
			    pixel_module->refl.color_type[slot] == OutputType::None) {
				continue;
			}
			auto& blend      = key.blend[slot];
			blend.write_mask = static_cast<uint8_t>(MetalWriteMask(pass.color[slot].write_mask));
			const auto& control = ctx.GetBlendControl(slot);
			SetBlend(blend, control,
			         control.enable && !ctx.GetRenderTarget(slot).info.blend_bypass &&
			             !FormatIsInteger(key.color_format[slot]));
		}
		if (key.variant == PipelineKey::WritesIds) {
			key.blend[Seen::Slot].write_mask = MTLColorWriteMaskAll;
		}
		key.depth_format      = formats.depth;
		key.stencil_format    = formats.stencil;
		key.samples           = formats.samples;
		key.alpha_to_coverage =
		    ps_active && key.samples > 1 && ctx.GetShaderRegisters().AlphaToMask() ? 1 : 0;
	};
	const auto pipeline_of = [&](const TargetFormats& formats, int64_t wait, PipelineState& state) {
		set_formats(formats);
		const auto                 begin    = NowNs();
		id<MTLRenderPipelineState> pipeline = GetRenderPipeline(key, vertex_module, pixel_module,
		                                                        wait, state);
		if (const auto waited = NowNs() - begin; waited > 100000) { // it waited or compiled
			d.counters.pipeline_wait_ns += waited;
			Budget().Spend(waited);
		}
		return pipeline;
	};
	PipelineState state = PipelineState::Pending;
	// A fullscreen draw that covers every pixel of its targets: no load of them, if it really is
	// encoded. Its vertices come from the vertex index alone.
	// A rectangle list or triangle of 3 vertices, or a strip of 4: made from the vertex index alone
	// (nothing opaque, unblended and undepthed is drawn that way but a fullscreen pass), or from
	// vertices at the corners.
	const bool fullscreen_shape =
	    primitive.cls == MTLPrimitiveTopologyClassTriangle && !mesh && !indirect && !gpu_instances &&
	    instance_count == 1 && !primitive.fan && !primitive.quads &&
	    (args.index_count == 3 ||
	     (args.index_count == 4 && primitive.type == MTLPrimitiveTypeTriangleStrip)) &&
	    (rect_variant || !primitive.rects) && pixel_module != nullptr && pass.color_mask != 0;
	const bool fullscreen =
	    fullscreen_shape && !indexed &&
	    (vertex_module->refl.attributes == 0
	         ? args.index_count == 3
	         : vertex->info.info.buffers.empty() && !vertex->info.info.uses_dma &&
	               CoversClipSpace(vertex_info,
	                               static_cast<uint32_t>(vertex_offset +
	                                                     static_cast<int32_t>(args.first_vertex)),
	                               args.index_count));
	if (fullscreen && FullOverwriteState(ctx, pass)) {
		static const bool enabled = EnvBool("NPS5_PSM_FULL_OVERWRITE", true);
		pass.full_overwrite =
		    enabled && pipeline_of(pass.formats, wait_ms(), state) != nil;
		for (uint32_t slot = 0; slot < 8; slot++) {
			if (pass.color[slot].bound && key.blend[slot].write_mask == 0) {
				pass.full_overwrite = false;
			}
		}
	} else if (fullscreen_shape) {
		if (DrawLogTake(d)) {
			PSM_LOG("fullscreen-shaped draw loads its targets: vs %016llx attributes %x buffers %zu dma %d "
			        "user data %zu state %d",
			        static_cast<unsigned long long>(vertex->info.shader_hash),
			        vertex_module->refl.attributes, vertex->info.info.buffers.size(),
			        vertex->info.info.uses_dma ? 1 : 0,
			        vertex->info.bindings.user_data_registers.size(),
			        FullOverwriteState(ctx, pass) ? 1 : 0);
		}
	}

	// The draw's push-constant block.
	uint32_t push[32] {};
	MeshDraw mesh_draw;
	if (mesh) {
		mesh_draw.count          = args.index_count;
		mesh_draw.instance_count = instance_count;
		mesh_draw.first_vertex =
		    static_cast<uint32_t>(vertex_offset + (indexed ? args.base_vertex
		                                                   : static_cast<int32_t>(args.first_vertex)));
		mesh_draw.first_instance = first_instance;
		mesh_draw.index_size  = indexed ? (args.index_type == 1 ? 4 : (args.index_type == 2 ? 1 : 2)) : 0;
		mesh_draw.index_address = indexed ? args.index_addr : 0;
		MeshPush(mesh_draw, push, vertex_info.mesh.split_groups != 0);
	}
	if (vertex_info.user_clip_planes != 0) {
		const auto& planes = ctx.GetUserClipPlanes();
		uint32_t    dword  = IR::PushData::UserClipPlaneDword;
		uint32_t    source = 0;
		for (uint32_t mask = vertex_info.user_clip_planes; mask != 0 && dword + 4 <= 32; mask >>= 1u) {
			for (uint32_t i = 0; i < 4; i++) {
				push[dword++] = planes[source++];
			}
		}
	}
	PackPush(vertex_bind, push);
	if (pixel_module != nullptr) {
		PackPush(pixel_bind, push);
	}
	// An indirect mesh draw: its record becomes threadgroup counts and push dwords on the GPU.
	Memory::UploadRef mesh_args;
	int               probe_slot = -1;
	if (mesh && indirect) {
		if (job.probe_dissolve) {
			probe_slot = Mode4ProbeAcquire(mesh_args);
		}
		if (probe_slot < 0) {
			mesh_args = Memory::Alloc(MeshIndirectBytes, 16);
		}
		if (mesh_args.buffer == nil) {
			d.counters.unsupported++;
			return true;
		}
		// No threadgroups until the kernel has written them: upload memory holds older bytes.
		std::memset(mesh_args.cpu, 0, MeshIndirectPushOffset);
		std::memcpy(static_cast<uint8_t*>(mesh_args.cpu) + MeshIndirectPushOffset, push, sizeof(push));
		auto in = MeshInputs(vertex_info.mesh, args, indexed);
		in.clamp_first = NativeMeshIndirect() == 4 ? 1u : 0u; // (mode 4: first + count inside the index buffer)
		Sync::NoteGpuRead(args.args_addr, indexed ? 20 : 16);
		if (!EncodeMeshIndirect(arguments.buffer, arguments.offset, in, mesh_args.buffer,
		                        mesh_args.offset)) {
			d.counters.unsupported++;
			return true;
		}
		if (probe_slot >= 0) {
			Mode4ProbeMark(probe_slot);
		}
	}
	// NPS5_PSM_GPU_INSTANCES: the record with the inherited instance count, made on the GPU before the pass.
	Memory::UploadRef inst_args;
	uint64_t          inst_index_offset = index.offset;
	if (gpu_instances) {
		GpuInstances::Record record;
		if (mesh) {
			record = GpuInstances::Mesh(MeshGroups(vertex_info.mesh, args.index_count),
			                            vertex_info.mesh.InputPrimitiveCount(args.index_count));
		} else if (index.buffer != nil) {
			const uint32_t size  = index.type == MTLIndexTypeUInt32 ? 4u : 2u;
			const auto     place = GpuInstances::AlignIndexOffset(index.offset, size);
			if (!place.ok) {
				d.counters.unsupported++;
				return true;
			}
			inst_index_offset   = place.offset;
			const int64_t base  = indexed ? int64_t {vertex_offset} + args.base_vertex : int64_t {vertex_offset} + args.first_vertex;
			record              = GpuInstances::Indexed(draw_count, place.first, static_cast<int32_t>(base), first_instance);
		} else {
			const auto first = static_cast<uint32_t>(vertex_offset + static_cast<int32_t>(args.first_vertex));
			record = rect_variant ? GpuInstances::Auto(args.index_count / 3u * 6u, first * 2u, first_instance, args.index_count)
			                      : GpuInstances::Auto(args.index_count, first, first_instance, args.index_count);
		}
		inst_args          = Memory::Alloc(GpuInstances::MaxDwords * 4u, 16);
		const auto source  = Memory::Resolve(args.gpu_instance_address, 4);
		Sync::NoteGpuRead(args.gpu_instance_address, 4);
		if (inst_args.buffer == nil || !EncodeGpuInstances(source, record, inst_args)) {
			GI().no_kernel.fetch_add(1, std::memory_order_relaxed);
			d.counters.unsupported++;
			return true;
		}
	}

	// Dispatches wait for the open pass to end (Sync::HoldDispatch): not if this draw may see what they write, or
	// writes itself. Its bindings have looked already (NoteGpuRead, NoteSampled); vertices and indices have not.
	// (First of all: what a pass's draws share, ClampRecords, knows of no dispatch inside of one.)
	if (Sync::HoldsDispatches()) [[unlikely]] {
		const auto free = [](const StageBindings& b, const ShaderModule& m) {
			return !b.writes_memory && !b.unknown_access && !b.reads_pointers && !b.shares_memory && !m.refl.uses_bda && !m.refl.uses_bindless;
		};
		bool first = mesh || indirect || gpu_instances || !free(vertex_bind, *vertex_module) || (pixel_module != nullptr && !free(pixel_bind, *pixel_module)) ||
		             (indexed && Sync::HeldWrites(args.index_addr, uint64_t {args.index_count} * 4u));
		for (int i = 0; i < vertex_info.buffers_num; i++) {
			const auto& b = vertex_info.buffers[i];
			first |= Sync::HeldWrites(b.addr, uint64_t {std::max(b.stride, 64u)} * std::max(b.num_records, 1u));
		}
		if (first) {
			(void)ComputeEncoder(); // ends the pass
		}
	}

	// The records of an indirect draw, made plausible on the GPU behind whatever wrote them.
	uint64_t record_stride = args.stride;
	uint64_t taken_by      = 0; // the encoder that took them (psm_records.h)
	if (!mesh && indirect && Records::OnlyWatches()) [[unlikely]] {
		Records::WatchDraw(args.args_addr, record_count, args.stride, indexed, args.index_buffer_size);
	}
	if (!mesh && indirect && Records::On()) {
		if (const auto place = Records::ForDraw(args.args_addr, record_count, args.stride, indexed, args.index_buffer_size); place.buffer != nullptr) {
			arguments.buffer = (__bridge id<MTLBuffer>)place.buffer;
			arguments.offset = place.offset;
			record_stride    = Records::RecordStride;
			taken_by         = place.encoder;
		}
	}
	const bool clamped = !mesh && indirect && taken_by == 0 && ClampsDraws() &&
	                     ClampRecords(args, indexed, std::min(record_count, ClampedMost), arguments, record_stride);
	if (!mesh && indirect && Records::On() && taken_by == 0 && !clamped) {
		Unsupported("indirect draw whose records cannot be bounded");
		d.counters.unsupported++;
		return true;
	}

	// NPS5_PSM_RECT_INDIRECT: the records become six vertices a rectangle on the GPU (before the pass: a compute encoder).
	if (rect_variant && indirect) {
		const uint32_t n         = std::min(record_count, 4096u);
		auto           converted = Memory::Alloc(uint64_t {n} * 16u, 16);
		id<MTLComputePipelineState> convert =
		    Compute::BuiltinPipeline("psm_rect_indirect", RectIndirectKernel, @"psm_rect_indirect");
		if (converted.buffer == nil || convert == nil || n == 0 || (n > 1u && record_stride % 4u != 0)) {
			d.counters.unsupported++;
			return true;
		}
		std::memset(converted.cpu, 0, uint64_t {n} * 16u); // (nothing drawn until the kernel has written them)
		Sync::NoteGpuRead(args.args_addr, uint64_t {n - 1u} * args.stride + 16u);
		id<MTLComputeCommandEncoder> ce = ComputeEncoder();
		Sync::BeforeDispatch(ce, true);
		const uint32_t in[2] = {n, n > 1u ? static_cast<uint32_t>(record_stride) : 16u}; // (one record: its stride is not used)
		[ce setComputePipelineState:convert];
		[ce setBuffer:arguments.buffer offset:arguments.offset atIndex:0];
		[ce setBuffer:converted.buffer offset:converted.offset atIndex:1];
		[ce setBytes:in length:sizeof(in) atIndex:2];
		[ce dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(n, 64u), 1, 1)];
		arguments.buffer = converted.buffer;
		arguments.offset = converted.offset;
		record_stride    = 16;
		static std::atomic<uint32_t> logged {0};
		if (logged.fetch_add(1, std::memory_order_relaxed) < 4) {
			PSM_LOG("rect indirect: %u record(s) of 0x%llx drawn natively", n, static_cast<unsigned long long>(args.args_addr));
		}
	}

	// NPS5_PSM_SEEN (psm_seen.h): a draw behind an equal test, and one of the pre-pass before it.
	const auto seen_draw = [&](Seen::Draw& out) {
		out.mesh        = {args.index_addr, index.count, vertex_offset + args.base_vertex};
		out.gpu_indices = index.buffer.gpuAddress + index.offset;
		out.instances   = instance_count;
		out.vertex      = vertex->info.shader_hash;
	};
	const bool seen_kind = Seen::On() && !mesh && !indirect && !gpu_instances && indexed && pass.depth.bound && index.buffer != nil &&
	                       index.type == MTLIndexTypeUInt16 && primitive.type == MTLPrimitiveTypeTriangle && !primitive.fan &&
	                       !primitive.quads && first_instance == 0 && pixel_module != nullptr && !vertex_bind.writes_memory &&
	                       !vertex_bind.unknown_access;
	static Seen::Draw         seen;
	std::span<const uint32_t> seen_entries;
	if (seen_kind && pass.color_mask != 0 && ctx.GetDepthControl().z_enable && ctx.GetDepthControl().zfunc == 2u &&
	    std::ranges::none_of(key.buffers, [](const auto& b) { return b.used != 0 && b.step == MTLVertexStepFunctionPerInstance; })) {
		seen_draw(seen);
		seen_entries = Seen::Find(seen, pass.depth.surface.address, d.vertex_slot.prep.resources.buffers);
	}
	if (Seen::On() && !seen_kind && indexed && pass.depth.bound && pass.color_mask != 0 && ctx.GetDepthControl().z_enable && ctx.GetDepthControl().zfunc == 2u) {
		Seen::LogDraw("equal, of another kind", {args.index_addr, index.count, vertex_offset + args.base_vertex}, instance_count, 0,
		              d.vertex_slot.prep.resources.buffers, vertex->info.shader_hash);
	}
	if (Seen::On() && Seen::Unlisted() && OpensPass(pass)) {
		Seen::List();
	}
	if (!seen_entries.empty() && !Seen::Listed()) {
		seen_entries = {};
	}

	// The pass.
	profile.Mark(Lap::Pipeline);
	// A vertex stage that samples what an earlier pass drew: its pass has to wait for that one.
	if (vertex_bind.reads_images && Sync::OrdersVertices()) {
		if (Sync::WrittenInPass(vertex_bind.images_mark)) {
			EndPass(EndReason::Barrier);
		}
	} else if (vertex_bind.reads_images && Sync::VertexSamples(vertex_bind.images_mark)) {
		NoteVertexSplit(pass);
		EndPass(EndReason::Barrier);
	}
	const auto indexed_viewports = [&] {
		const auto& outputs = vertex_info.stage.program->info.outputs;
		return std::any_of(outputs.begin(), outputs.end(), [](const auto& output) {
			return output.kind == IR::StageOutputKind::ViewportIndex;
		});
	};
	// Only the observed programs, with the observed guest state. No extra outputs, shader stores or
	// instrumentation variants. Mode 4 checks both counts on the GPU. Begin checks actual loads.
	const auto& options = Dissolve::Config();
	const bool gpu_candidate = mesh && indirect && MeshDissolve::Enabled() && NativeMeshIndirect() == 4 && !options.divisor;
	Memory::UploadRef reduced;
	bool dissolve = false;
	if (options.ms > 0 && !gpu_instances && vertex->info.shader_hash == Dissolve::Vertex && (!options.divisor || !indexed_viewports()) &&
	    (counted || gpu_candidate) && primitive.type == MTLPrimitiveTypePoint &&
	    pixel_module != nullptr && counting_module == nullptr && !Seen::On() &&
	    job.twice == 0 && d.mesh_segments.empty() && pass.color_mask == 1 && pass.layers == 1 &&
	    pass.depth.bound && !pass.depth.depth_clear && !pass.depth.stencil_clear &&
	    !pass.depth.stencil_write && !ctx.GetRenderTarget(0).info.blend_bypass) [[unlikely]] {
		const auto& b = ctx.GetBlendControl(0);
		const auto stores = [](const Program& program, const ShaderModule& module, const StageBindings& bind) {
			return WritesMemory(program.info) || program.info.info.bda_writes || module.refl.writes_memory ||
			       bind.writes_memory || bind.unknown_access;
		};
		const Dissolve::Draw draw {
		    vertex->info.shader_hash, pixel->info.shader_hash, pass.width, pass.height,
		    pass.formats.color[0], pass.formats.samples, pass.color[0].write_mask,
		    static_cast<uint32_t>(ucfg.GetPrimType()), args.index_count, instance_count,
		    b.enable != 0, static_cast<uint32_t>(b.color_srcblend), static_cast<uint32_t>(b.color_comb_fcn),
		    static_cast<uint32_t>(b.color_destblend),
		    depth.z_enable != 0, pass.depth.depth_write, depth.stencil_enable != 0, static_cast<uint32_t>(depth.zfunc),
		    stores(*vertex, *vertex_module, vertex_bind) || stores(*pixel, *pixel_module, pixel_bind)};
		if (gpu_candidate) {
			if (Dissolve::MatchesState(draw)) reduced = ExpandMeshDissolve(mesh_args, options);
			dissolve = reduced.buffer != nil;
		} else {
			dissolve = Dissolve::Matches(draw, options.tail_budget);
		}
		if (dissolve && Mode4BypassMode() == MeshBypassMode::Demand) [[unlikely]] {
			M4().direct_dissolve_frame.store(d.frame + 1u, std::memory_order_release);
		}
	}
	// NPS5_PSM_FEEDBACK_EARLY_VERIFY (psm_fe2verify.h, diagnosis): this draw once with the early variant, once plain, compared.
	if (KillEarlyOn() && t_kill_twin.phase == 0 && pixel_module != nullptr && counting_module == nullptr && !dissolve &&
	    job.twice == 0 && !Seen::On() && !pass.no_targets && pass.formats.samples <= 1 &&
	    Fe2Verify::Wanted(GetCounters().presents.load(std::memory_order_relaxed))) [[unlikely]] {
		const bool has_depth = pass.depth.bound, has_stencil = pass.depth.bound && pass.depth.has_stencil;
		if (EarlyCensus::TakesKillEarly(KillEarlyFacts(ctx, *pixel_module, has_depth, has_stencil, false, false)) && Fe2Verify::Begin(pass)) {
			t_kill_twin = {1, false, false};
			(void)EncodeDrawOne(ctx, ucfg, args, job);
			const bool early = t_kill_twin.early_drawn && t_kill_twin.drawn;
			Fe2Verify::Middle();
			t_kill_twin = {2, early, false};
		}
	}
	const auto&                 active  = t_kill_twin.phase != 0 ? BeginApart(pass) : BeginOrContinue(pass, dissolve ? options.ms : 0);
	id<MTLRenderCommandEncoder> encoder = active.encoder;
	profile.Mark(Lap::Pass);
	id<MTLRenderPipelineState> pipeline = nil;
	// In a pass with more targets than its own, which asks for another pipeline: while that one is not built and
	// the one for its own targets is (a list has it), it takes a pass of its own instead of waiting. The same if
	// Metal has no pipeline for the larger set. NPS5_PSM_APART=1 (off). Always: a draw that blends with two
	// sources, where that pass has several colour targets (Metal ends the process at such a pipeline), and one
	// whose shader has an output of another type than a target of that pass (a mask of integers, its colours off).
	static const bool apart = EnvBool("NPS5_PSM_APART", false);
	if (encoder != nil && !pass.no_targets &&
	    (active.color_mask != pass.color_mask || active.has_depth != pass.depth.bound || active.has_stencil != pass.depth.has_stencil)) {
		set_formats(active.formats);
		bool leave = Cache::BlendProblem(key) != nullptr ||
		             (!OutputAdapt::AdaptOutputsEnabled() && pixel_module != nullptr && OutputsMismatch(key, pixel_module->refl.color_type));
		if (apart && !leave) {
			pipeline = pipeline_of(active.formats, 0, state);
			if (pipeline == nil) [[unlikely]] {
				set_formats(pass.formats);
				leave = state == PipelineState::Failed || RenderPipelineBuilt(key);
			}
		}
		if (leave) {
			encoder = BeginApart(pass).encoder; // (`active` is that pass now)
			d.counters.apart++;
		}
	}
	if (encoder == nil) {
		d.counters.no_target++;
		return true;
	}
	// NPS5_PSM_DRAW_APART (psm_drawapart.h, diagnosis, off): one encoder per draw in the listed frames, named after it.
	static const DrawApart draw_apart = DrawApart::Parse(std::getenv("NPS5_PSM_DRAW_APART"), std::getenv("NPS5_PSM_DRAW_APART_FMT"));
	// NPS5_PSM_EARLY_CENSUS=1 (psm_early_census.h, diagnosis, off): the class of this draw for FEEDBACK_EARLY=2, counted a frame.
	// NPS5_PSM_DRAW_APART_TS=1 (off): a GPU_TS capture frame (the device has opened its hooks) puts every draw in an encoder of its own, as
	// DRAW_APART does, and the label carries the class, so the capture's `enc` lines give GPU ms per class.
	static const bool census_on = EnvBool("NPS5_PSM_EARLY_CENSUS", false);
	static const bool apart_ts  = EnvBool("NPS5_PSM_DRAW_APART_TS", false);
	const char*       census_name = nullptr;
	if (census_on && !pass.no_targets) [[unlikely]] {
		EarlyCensus::Draw cd;
		cd.has_pixel   = pixel_module != nullptr && pixel_module->state.load() == ShaderState::Ready;
		cd.depth_bound = pass.depth.bound;
		if (cd.has_pixel) {
			const auto& refl         = pixel_module->refl;
			cd.early_tests           = refl.early_tests;
			cd.uses_bindless         = refl.uses_bindless;
			cd.has_discard           = refl.has_discard;
			cd.writes_depth_export   = refl.writes_depth;
		}
		{ // this draw's own depth / stencil writes (DB_DEPTH_CONTROL & co), not the pass's surface flags
			StencilRefs census_refs;
			const auto  dsk  = MakeDepthStencil(ctx, pass.depth.bound, pass.depth.bound && pass.depth.has_stencil, census_refs);
			cd.depth_write   = dsk.depth_write != 0;
			cd.stencil_write = dsk.stencil != 0 && (dsk.front.write_mask != 0 || dsk.back.write_mask != 0);
		}
		cd.alpha_to_coverage  = ps_active && active.formats.samples > 1 && ctx.GetShaderRegisters().AlphaToMask();
		const auto klass      = EarlyCensus::Classify(cd);
		EarlyCensus::The().Note(klass);
		census_name = EarlyCensus::Name(klass);
	}
	const bool ts_apart = apart_ts && GpuTime::TheHooks().render != nullptr;
	if ((draw_apart.On() || ts_apart) && !pass.no_targets) [[unlikely]] {
		static DrawApartTrack apart_track;
		const uint64_t        frame = GetCounters().presents.load(std::memory_order_relaxed);
		if (ts_apart || draw_apart.Wants(frame, active.formats.color[0])) {
			if (apart_track.Before(active.serial)) {
				encoder = BeginApart(pass).encoder; // (`active` is that pass now)
				if (encoder == nil) {
					d.counters.no_target++;
					return true;
				}
			}
			apart_track.After(active.serial);
			encoder.label = [NSString stringWithFormat:@"%@ | vs %016llx ps %016llx k%u%s%s n %u x %u ib %llx args %llx%s%s",
			                                           encoder.label, static_cast<unsigned long long>(vertex->info.shader_hash),
			                                           static_cast<unsigned long long>(pixel != nullptr ? pixel->info.shader_hash : 0),
			                                           static_cast<unsigned>(args.kind), mesh ? " mesh" : "", indirect ? " ind" : "",
			                                           static_cast<unsigned>(args.index_count), static_cast<unsigned>(instance_count),
			                                           static_cast<unsigned long long>(args.index_addr),
			                                           static_cast<unsigned long long>(args.args_addr),
			                                           census_name != nullptr ? " ec=" : "", census_name != nullptr ? census_name : ""];
			if (ts_apart && GpuTime::TheHooks().relabel != nullptr) {
				GpuTime::TheHooks().relabel(encoder.label.UTF8String);
			}
		}
	}
	// NPS5_PSM_FEEDBACK_EARLY=2 (psm_early_census.h TakesKillEarly, psm_feedback_early.h KillEarlyOk): a program with a discard and
	// the bindless feedback, in a draw that writes neither depth nor stencil, takes its early-tests variant. Until that pipeline is
	// built the draw goes on with the plain one (nobody waits; the verify twin does).
	if (KillEarlyOn() && pixel != nullptr && pixel_module != nullptr && counting_module == nullptr && !pass.no_targets &&
	    t_kill_twin.phase != 2) [[unlikely]] {
		const bool coverage = ps_active && active.formats.samples > 1 && ctx.GetShaderRegisters().AlphaToMask();
		const auto facts    = KillEarlyFacts(ctx, *pixel_module, active.has_depth && pass.depth.bound,
		                                     active.has_stencil && pass.depth.bound && pass.depth.has_stencil, coverage,
		                                     active.depth_clear_in_draw || active.stencil_clear_in_draw);
		static const bool turns = EnvInt("NPS5_PSM_FEEDBACK_EARLY_TURNS", 0) != 0;
		if (EarlyCensus::TakesKillEarly(facts)) {
			const bool forced = t_kill_twin.phase == 1;
			if (!forced && !Settings::MeshTurnOn(turns, GetCounters().presents.load(std::memory_order_relaxed))) {
				EarlyCensus::TheApplied().Note(EarlyCensus::Took::TurnOff);
			} else {
				auto* early = Module(*pixel, ShaderFlagKillEarly, pixel_missing, !forced);
				if (forced) {
					(void)WaitModule(early, -1);
				}
				id<MTLRenderPipelineState> took = nil;
				const bool built = early->state.load(std::memory_order_acquire) == ShaderState::Ready;
				const bool kept  = built && !early->refl.early_tests; // the converter left the text as it was (other writes...)
				if (built && !kept && SameArguments(early->refl, pixel_module->refl)) {
					set_formats(active.formats);
					key.fragment_key = early->key;
					PipelineState early_state = PipelineState::Pending;
					took = forced ? GetRenderPipeline(key, vertex_module, early, -1, early_state) : SparePipeline(key, vertex_module, early);
					if (took == nil) {
						key.fragment_key = pixel_module->key;
					}
				}
				if (kept) {
					EarlyCensus::TheApplied().Note(EarlyCensus::Took::Kept);
				} else if (took != nil) {
					pixel_module = early;
					pipeline     = took;
					t_kill_twin.early_drawn = forced; // (set again below once it is issued)
					EarlyCensus::TheApplied().Note(EarlyCensus::Took::Early);
				} else {
					EarlyCensus::TheApplied().Note(EarlyCensus::Took::Pending);
				}
			}
		}
	}
	// The pixel stage that counts texture levels in the plain one's place. It draws the same picture: until its
	// pipeline is built nobody waits, the draw is not counted.
	if (counting_module != nullptr) {
		set_formats(active.formats);
		key.fragment_key = counting_module->key;
		id<MTLRenderPipelineState> counts = LodStats::Waits() ? nil : SparePipeline(key, vertex_module, counting_module);
		if (counts != nil || LodStats::Waits()) {
			pixel_module = counting_module;
			pipeline     = counts; // (NPS5_PSM_APART has the plain one's)
		} else {
			key.fragment_key = pixel_module->key;
		}
	}
	if (clamped) {
		g_clamped_run.pass = active.serial;
	}
	auto& es = d.encoder;
	if (es.serial != active.serial) {
		es        = EncoderState {};
		es.serial = active.serial;
	}
	Seen::Ids seen_ids;
	if (Seen::On() && Seen::Writes(active.serial)) [[unlikely]] {
		const Seen::Mesh mesh_drawn {args.index_addr, index.count, vertex_offset + args.base_vertex};
		pipeline    = nil;
		if (indexed && pass.depth.depth_write && Seen::Wanted(mesh_drawn)) {
			if (seen_kind && !pixel_module->refl.writes_memory) {
				key.variant = PipelineKey::WritesIds;
				pipeline    = pipeline_of(active.formats, 0, state);
				if (pipeline != nil) {
					seen_draw(seen);
					seen_ids = Seen::AddDraw(seen, d.vertex_slot.prep.resources.buffers);
				}
			}
			if (seen_ids.buffer == nil) {
				pipeline = nil;
				Seen::Miss(mesh_drawn, pass.depth.surface.address);
			}
		}
		if (pipeline == nil) {
			key.variant = PipelineKey::BesideIds;
			Seen::LogDraw("pre-pass, not", mesh_drawn, instance_count, 0, d.vertex_slot.prep.resources.buffers, vertex->info.shader_hash);
		}
	} else if (!seen_entries.empty()) {
		key.variant = PipelineKey::OneInstance;
		pipeline    = pipeline_of(active.formats, 0, state);
		if (pipeline == nil) { // not yet
			key.variant  = 0;
			seen_entries = {};
		}
	} else if (Seen::On() && indexed && pass.depth.bound && pass.depth.depth_write) {
		const Seen::Mesh mesh_drawn {args.index_addr, index.count, vertex_offset + args.base_vertex};
		if (pass.color_mask == 0) {
			Seen::Miss(mesh_drawn, pass.depth.surface.address);
		}
		Seen::LogDraw(pass.color_mask == 0 ? "depth, another pass" : "depth and colours", mesh_drawn, instance_count, 0,
		              d.vertex_slot.prep.resources.buffers, vertex->info.shader_hash);
	}
	if (pipeline == nil) {
		pipeline = pipeline_of(active.formats, wait_ms(), state);
	}
	if (pipeline == nil) {
		if (state == PipelineState::Failed) {
			d.counters.unsupported++;
			if (uint64_t bytes = 0; mesh && MeshTooLarge(key.vertex_key, bytes)) {
				LimitMesh(d, job.vertex_hash, vertex_info.mesh, bytes); // from the next one on
			}
		} else {
			d.counters.skipped_compiling++;
			Budget().NoteLeftOut();
		}
		LogDraw(ctx, ucfg, args, d, job, active, "no pipeline");
		return true;
	}

	profile.Mark(Lap::Pipeline);
	// State.
	// NPS5_PSM_METALFX_JITTER: what is drawn of the scene. Not what only covers the screen: it would read beside its pixels.
	float move[2] {};
	if (pass.depth.bound && !ctx.GetClipControl().clip_disable && Upscale::DrawActive() &&
	    (indirect || gpu_instances || args.index_count > 6 || instance_count > 1 || pass.depth.depth_write || ctx.GetDepthControl().zfunc == 2u)) {
		(void)Upscale::SceneMove(pass.depth.surface.width, pass.depth.surface.height, move);
	}
	bool empty = false;
	const auto divisor = dissolve && active.new_pass ? DissolveDivisor() : 0;
	SetRasterState(encoder, es, ctx, ucfg, active, pass, indexed_viewports(), move, empty, divisor);
	if (empty) {
		LogDraw(ctx, ucfg, args, d, job, active, "empty scissor");
		return true;
	}
	SetDepthState(encoder, es, ctx, active, pass);
	if (es.pipeline != pipeline) {
		[encoder setRenderPipelineState:pipeline];
		es.pipeline = pipeline;
	}

	profile.Mark(Lap::State);
	// What the vertex stage reads that the GPU writes.
	bool reads_anywhere = pixel_module != nullptr && pixel_bind.reads_pointers;
	if (Sync::OrdersVertices()) {
		using Why = Sync::VertexWhy;
		Mark       mark;
		Why        why  = Why::Range;
		const auto take = [&](const Mark& m, Why w) {
			why = m.strict > mark.strict ? w : why;
			mark.Take(m);
		};
		// Memory read otherwise than through a binding (those have noted it: NoteGpuRead).
		const auto range = [&](uint64_t address, uint64_t size, Why w) {
			take(Sync::WriteMark(address, size), w);
			Sync::NoteDrawRead(address, size);
		};
		take(vertex_bind.memory_mark, Why::Range);
		const bool     from_base = args.kind == DrawArgs::Kind::IndexedIndirect;
		const uint64_t indices   = from_base ? args.index_base_addr : args.index_addr;
		const uint64_t size      = args.index_type == 1 ? 4 : (args.index_type == 2 ? 1 : 2);
		const uint64_t bytes = indexed ? size * (from_base ? args.index_buffer_size : args.index_count) : 0;
		if ((mesh && indirect) || gpu_instances || clamped || !seen_entries.empty()) {
			take(Sync::MemoryMark(), Why::Mesh); // its arguments come from a kernel of ours
		}
		if (taken_by != 0) {
			take({taken_by, 0}, Why::Mesh);
		}
		if (vertex_bind.reads_pointers) {
			static std::vector<std::pair<uint64_t, uint64_t>> spans;
			if (PointerSpans(d.vertex_slot.prep, indices, indices + bytes, spans)) {
				for (const auto& [lo, hi]: spans) {
					range(lo, hi - lo, Why::Pointer);
				}
			} else {
				take(Sync::MemoryMark(), Why::Pointer);
				reads_anywhere = true;
			}
		} else if (bytes != 0) {
			range(indices, bytes, Why::Index);
		}
		if (vertex_bind.has_images) {
			take({std::max(Sync::BlitMark(), vertex_bind.reads_images ? vertex_bind.images_mark : 0), 0}, Why::Image);
		}
		for (uint32_t b = 0; b < PipelineKey::MaxVertexBuffers; b++) {
			if (key.buffers[b].used != 0) {
				range(vertex_views[b].address, vertex_views[b].ref.size, Why::Input);
			}
		}
		if (indirect) {
			range(args.args_addr, uint64_t {args.max_count} * args.stride + 20u, Why::Arguments);
		}
		// Its own stores: behind everything that may read or write there.
		if (vertex_bind.writes_memory || vertex_bind.unknown_access) {
			take({AnyEncoder, Sync::MemoryMark().loose}, Why::Store);
		}
		Sync::VertexNeeds(encoder, mark, why);
	}
	// Arguments.
	ApplyStage(encoder, mesh ? EncoderStage::Mesh : EncoderStage::Vertex, vertex_bind);
	if (pixel_module != nullptr) {
		ApplyStage(encoder, EncoderStage::Fragment, pixel_bind);
	}
	for (uint32_t b = 0; bindless_vertex && b < PipelineKey::MaxVertexBuffers; b++) {
		if (bindless_slot(b)) {
			es.vertex[b] = {}; // the tables are bound there now
		}
	}
	for (uint32_t b = 0; b < PipelineKey::MaxVertexBuffers; b++) {
		if (key.buffers[b].used == 0) {
			continue;
		}
		const auto& ref = vertex_views[b].ref;
		if (es.vertex[b].buffer != ref.buffer) {
			[encoder setVertexBuffer:ref.buffer offset:ref.offset atIndex:VertexBufferTop - b];
		} else if (es.vertex[b].offset != ref.offset) {
			[encoder setVertexBufferOffset:ref.offset atIndex:VertexBufferTop - b];
		}
		es.vertex[b].buffer = ref.buffer;
		es.vertex[b].offset = ref.offset;
	}
	if (vertex_module->refl.uses_push || mesh) {
		if (mesh_args.buffer != nil) {
			[encoder setMeshBuffer:mesh_args.buffer
			                offset:mesh_args.offset + MeshIndirectPushOffset
			               atIndex:PushBufferIndex];
		} else if (mesh) {
			[encoder setMeshBytes:push length:PushConstantBytes atIndex:PushBufferIndex];
		} else {
			[encoder setVertexBytes:push length:PushConstantBytes atIndex:PushBufferIndex];
		}
	}
	if (seen_ids.buffer != nil) {
		[encoder setVertexBuffer:seen_ids.buffer offset:seen_ids.offset atIndex:Seen::InstanceIndex];
	}
	if (pixel_module != nullptr && pixel_module->refl.uses_push) {
		[encoder setFragmentBytes:push length:PushConstantBytes atIndex:PushBufferIndex];
	}

	// The draw.
	Guard::NoteShader(vertex->info.shader_hash);
	if (pixel != nullptr && pixel_module != nullptr) {
		Guard::NoteShader(pixel->info.shader_hash);
	}
	const auto issue = [&] {
		if (mesh) {
			if (mesh_args.buffer != nil) {
				const auto* threads = vertex_module->refl.workgroup;
				[encoder drawMeshThreadgroupsWithIndirectBuffer:mesh_args.buffer
				                           indirectBufferOffset:mesh_args.offset
				                    threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
				                      threadsPerMeshThreadgroup:MTLSizeMake(threads[0], threads[1],
				                                                            threads[2])];
				d.counters.indirect_draws++;
			} else if (inst_args.buffer != nil) {
				const auto* threads = vertex_module->refl.workgroup;
				[encoder drawMeshThreadgroupsWithIndirectBuffer:inst_args.buffer
				                           indirectBufferOffset:inst_args.offset
				                    threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
				                      threadsPerMeshThreadgroup:MTLSizeMake(threads[0], threads[1],
				                                                            threads[2])];
				d.counters.indirect_draws++;
			} else {
				// pushed: the push block already holds this draw's dwords.
				const auto encode = [&](const MeshDraw& one, bool pushed) {
					if (!MeshDrawFits(vertex_info.mesh, one.count, one.instance_count)) {
						EncodeMeshOver(encoder, vertex_info.mesh, one, vertex_module->refl.workgroup, push,
						               vertex_info.mesh.split_groups != 0, vertex->info.shader_hash);
						return;
					}
					if (!pushed) {
						MeshPush(one, push, vertex_info.mesh.split_groups != 0);
						[encoder setMeshBytes:push length:PushConstantBytes atIndex:PushBufferIndex];
					}
					EncodeMesh(encoder, vertex_info.mesh, one, vertex_module->refl.workgroup);
				};
				if (!d.mesh_segments.empty()) {
					for (const auto& segment: d.mesh_segments) {
						MeshDraw part = mesh_draw;
						part.count    = segment.count;
						part.index_address += uint64_t {segment.first} * mesh_draw.index_size;
						encode(part, false);
					}
				} else {
					encode(mesh_draw, true);
				}
			}
			d.counters.mesh_draws++;
		} else if (inst_args.buffer != nil) {
			if (index.buffer != nil) {
				[encoder drawIndexedPrimitives:primitive.type
				                     indexType:index.type
				                   indexBuffer:index.buffer
				             indexBufferOffset:inst_index_offset
				                indirectBuffer:inst_args.buffer
				          indirectBufferOffset:inst_args.offset];
			} else {
				[encoder drawPrimitives:rect_variant ? MTLPrimitiveTypeTriangle : primitive.type
				          indirectBuffer:inst_args.buffer
				    indirectBufferOffset:inst_args.offset];
			}
			d.counters.indirect_draws++;
		} else if (indirect) {
			for (uint32_t i = 0; i < std::min(record_count, 4096u); i++) {
				const auto offset = arguments.offset + uint64_t {i} * record_stride;
				if (indexed) {
					[encoder drawIndexedPrimitives:primitive.type
					                     indexType:index.type
					                   indexBuffer:index.buffer
					             indexBufferOffset:index.offset
					                indirectBuffer:arguments.buffer
					          indirectBufferOffset:offset];
				} else {
					[encoder drawPrimitives:rect_variant ? MTLPrimitiveTypeTriangle : primitive.type
					          indirectBuffer:arguments.buffer
					    indirectBufferOffset:offset];
				}
			}
			d.counters.indirect_draws++;
		} else if (!seen_entries.empty()) {
			for (uint32_t i = 0; i < seen_entries.size(); i++) {
				[encoder setVertexBytes:&i length:sizeof(i) atIndex:Seen::InstanceIndex];
				[encoder drawIndexedPrimitives:MTLPrimitiveTypeTriangle
				                     indexType:MTLIndexTypeUInt16
				                   indexBuffer:Seen::Indices()
				             indexBufferOffset:0
				                indirectBuffer:Seen::Records()
				          indirectBufferOffset:uint64_t {seen_entries[i]} * Seen::RecordBytes];
			}
		} else if (index.buffer != nil) {
			const int64_t base = indexed ? int64_t {vertex_offset} + args.base_vertex
			                             : int64_t {vertex_offset} + args.first_vertex;
			[encoder drawIndexedPrimitives:primitive.type
			                    indexCount:draw_count
			                     indexType:index.type
			                   indexBuffer:index.buffer
			             indexBufferOffset:index.offset
			                 instanceCount:instance_count
			                    baseVertex:base
			                  baseInstance:first_instance];
		} else {
			const auto first = static_cast<uint32_t>(vertex_offset + static_cast<int32_t>(args.first_vertex));
			if (rect_variant) {
				// Six vertices for every three of the guest (the variant divides vertex_id again).
				[encoder drawPrimitives:MTLPrimitiveTypeTriangle
				            vertexStart:first * 2u
				            vertexCount:args.index_count / 3u * 6u
				          instanceCount:instance_count
				           baseInstance:first_instance];
			} else {
				[encoder drawPrimitives:primitive.type
				            vertexStart:first
				            vertexCount:args.index_count
				          instanceCount:instance_count
				           baseInstance:first_instance];
			}
		}
	};
	// One pending draw at most. Keep its values in a reusable slot, including
	// the original base instance and, for scratch only, the full-size bindings.
	if (reduced.buffer && active.new_pass && TimingDissolve()) [[unlikely]] {
		const auto* threads = vertex_module->refl.workgroup;
		MeshReplay() = {mesh_args, reduced, MTLSizeMake(threads[0], threads[1], threads[2])};
		d.counters.mesh_draws++;
		d.counters.indirect_draws++;
		// The pass uses the scalar count for logging only. Both real counts stay on the GPU.
		HoldDissolve(0, IssueMeshDissolve, es.scissors[0]);
	} else if (dissolve && active.new_pass && TimingDissolve()) [[unlikely]] {
		auto& r = ReplayState();
		r.mesh = mesh;
		r.first_instance = first_instance;
		if (divisor) {
			r.vertex = vertex_bind;
			r.pixel = pixel_bind;
			r.vertex_push = vertex_module->refl.uses_push;
			r.pixel_push = pixel_module->refl.uses_push;
		}
		if (divisor || mesh) std::memcpy(r.push, push, sizeof(push));
		if (mesh) {
			r.shape = vertex_info.mesh;
			r.mesh_draw = mesh_draw;
			std::memcpy(r.threads, vertex_module->refl.workgroup, sizeof(r.threads));
			d.counters.mesh_draws++;
		} else if (index.buffer != nil) {
			r.index = index;
			r.count = draw_count;
			r.base = int64_t {vertex_offset} + args.base_vertex;
		} else {
			r.index = {};
			r.first = static_cast<uint32_t>(vertex_offset + static_cast<int32_t>(args.first_vertex));
		}
		HoldDissolve(instance_count, IssueDissolve, es.scissors[0]);
	} else {
		issue();
		t_kill_twin.drawn = true; // (NPS5_PSM_FEEDBACK_EARLY_VERIFY: this twin was drawn)
	}
	if (probe_slot >= 0) {
		Mode4ProbeMark(probe_slot);
	}
	if (job.twice != 0 && pixel_module != nullptr && pixel_module->refl.color_type[job.twice] != OutputType::None) {
		const uint32_t slot = job.twice, to = job.twice_to;
		set_formats(active.formats);
		key.variant = PipelineKey::SwapOutputs | (to << 8u) | (slot << 12u);
		for (auto& blend: key.blend) {
			blend = {};
		}
		const auto& control      = ctx.GetBlendControl(slot);
		key.blend[to].write_mask = static_cast<uint8_t>(MetalWriteMask(job.twice_mask));
		SetBlend(key.blend[to], control, control.enable && !ctx.GetRenderTarget(slot).info.blend_bypass && !FormatIsInteger(key.color_format[to]));
		PipelineState              second_state = PipelineState::Pending;
		id<MTLRenderPipelineState> second       = GetRenderPipeline(key, vertex_module, pixel_module, wait_ms(), second_state);
		if (second != nil) {
			[encoder setRenderPipelineState:second];
			es.pipeline = second;
			issue();
		} else if (second_state == PipelineState::Failed) {
			d.counters.unsupported++;
		} else {
			d.counters.skipped_compiling++;
			Budget().NoteLeftOut();
		}
	}
	d.counters.draws++;
	g_draws_total.fetch_add(1, std::memory_order_relaxed);
	NoteDrawEncoded(pass);
	Sync::DrawEncoded(reads_anywhere);
	d.vertex_slot.pass = active.serial;
	if (pixel_module != nullptr) {
		d.pixel_slot.pass = active.serial;
	}
	// NPS5_PSM_PASSWRITE_LOG=n (off): n lines, from frame NPS5_PSM_PASSWRITE_FRAME on, naming the draws that mark their pass
	// as writing memory (the next passes' vertex stage then waits for it): stage, shader hash, which flag and why.
	const auto note = [&](const StageBindings& bindings, char stage, const ShaderModule* module, uint64_t hash) {
		if (bindings.writes_memory || bindings.unknown_access) {
			Sync::NotePassWritesMemory();
			static int64_t       left  = EnvInt("NPS5_PSM_PASSWRITE_LOG", 0);
			static const int64_t first = EnvInt("NPS5_PSM_PASSWRITE_FRAME", 0);
			if (left > 0 && static_cast<int64_t>(d.frame) >= first) [[unlikely]] {
				left--;
				PSM_LOG("passwrite f%llu p%llu %cs %016llx wm %d (refl %d) ua %d bda %d addr %d", static_cast<unsigned long long>(d.frame),
				        static_cast<unsigned long long>(active.serial), stage, static_cast<unsigned long long>(hash),
				        bindings.writes_memory ? 1 : 0, module != nullptr && module->refl.writes_memory ? 1 : 0,
				        bindings.unknown_access ? 1 : 0, (stage == 'v' ? vertex : pixel)->info.info.bda_writes ? 1 : 0,
				        (stage == 'v' ? vertex : pixel)->info.has_address_writes ? 1 : 0);
			}
		}
	};
	note(vertex_bind, 'v', vertex_module, vertex->info.shader_hash);
	if (pixel_module != nullptr) {
		note(pixel_bind, 'p', pixel_module, pixel->info.shader_hash);
	}
	if (vertex_bind.reads_images) {
		Sync::NoteVertexReadsImages();
	}
	LogDraw(ctx, ucfg, args, d, job, active, "ok");
	if (Fr::On()) {
		Fr::Draw(vertex->info.shader_hash,
		         pixel_module != nullptr && d.pixel_slot.prep.program != nullptr ? d.pixel_slot.prep.program->info.shader_hash : 0,
		         args.index_count, active.serial);
	}
	NoteIndices(d, args, vertex->info.shader_hash, instance_count, std::ranges::any_of(key.blend, [](const auto& b) { return b.enable != 0; }), pass.color_mask == 0);
	profile.Mark(Lap::Encode);
	if (Upscale::DrawActive() && pixel_module != nullptr) [[unlikely]] {
		Upscale::AfterDraw();
	}
	return true;
}

bool DrawImpl(const HW::Context& ctx, const HW::UserConfig& ucfg, const HW::Shader& shaders,
              const DrawArgs& args, uint32_t target_filter, uint32_t& split) {
	auto& job = D().job;
	switch (PrepareDraw(ctx, ucfg, shaders, args, target_filter, split, job)) {
		case Prepared::Done: return true;
		case Prepared::Refused: return false;
		case Prepared::Encode: case Prepared::Sync: break;
	}
	return EncodeDraw(ctx, ucfg, args, job);
}

// --- the draw stage (psm_stage.h) ----------------------------------------------------------------

struct DrawStage {
	static constexpr uint32_t Slots = 64;

	const std::unique_ptr<DrawJob[]> jobs {new DrawJob[Slots]};
	uint64_t                         encode_ns = 0; // the stage's
	uint64_t                         last_drains = 0, last_drain_ns = 0, last_published = 0, last_parks = 0, last_full = 0;
	// Drains of queued draws by DrawPacket's kind, and what they waited.
	static constexpr uint32_t        FenceReads = 92, FenceWrites = 94, FenceOther = 95; // (Reads: of the third thread only)
	std::array<uint64_t, 96>         fences {}, fence_ns {};
	uint32_t                         barriers = 0; // BarrierKinds (bits) behind the queued draws
	uint64_t                         recording = 0; // the stage's: the draw it records, from 1
	const bool                       labels; // an end-of-pipe label lets queued draws wait
	std::mutex                       writes_mutex;
	std::vector<std::pair<uint64_t, uint64_t>> writes; // (writes_mutex) NoteWrites: [lo, hi)
	std::atomic<size_t>              noted {0}; // how many
	std::unique_ptr<StageQueue>      ahead; // the third thread; null: the CP thread prepares
	uint64_t                         ahead_ns = 0, ahead_full = 0, last_ahead_parks = 0, wholes = 0, settled = 0; // ahead_ns, wholes, settled: its
	bool                             unprepared = false; // draws were queued since the CP thread last knew what all of them store
	StoredRanges                     stored;             // what draws have stored to so far
	uint64_t                         reads_waited = 0;   // CountPrepareWaits
	StageQueue                       queue {Slots, Run, this, "psm draws"}; // last: its thread uses the rest

	DrawStage(bool keep_labels, bool prepare_ahead): labels(keep_labels) {
		if (prepare_ahead) {
			ahead = std::make_unique<StageQueue>(Slots, RunAhead, this, "psm prepares", false);
		}
	}
	[[nodiscard]] bool     Busy() const noexcept { return (ahead != nullptr && ahead->Busy()) || queue.Busy(); }
	[[nodiscard]] uint64_t Queued() const noexcept { return ahead != nullptr ? ahead->published : queue.published; }
	static void RunAhead(void* self, uint32_t slot);
	// What is queued and prepared is recorded (the thread that prepares, or the CP thread while that one is idle).
	void        SettleStage() {
		queue.Drain();
		const std::lock_guard lock(writes_mutex);
		if (!writes.empty()) {
			writes.clear();
			noted.store(0, std::memory_order_release);
			if (ahead == nullptr) {
				Sync::SetQueuedWrites(nullptr);
			}
		}
	}
	static void RunBarriers(uint32_t kinds) {
		for (; kinds != 0; kinds &= kinds - 1u) {
			Sync::Barrier(static_cast<Sync::BarrierKind>(std::countr_zero(kinds)));
		}
	}
	static void Run(void* self, uint32_t slot) {
		auto&      stage = *static_cast<DrawStage*>(self);
		auto&      job   = stage.jobs[slot];
		const auto begin = NowNs();
		stage.recording++;
		@autoreleasepool {
			RunBarriers(job.barriers);
			if (job.skip) {
			} else if (job.whole) { // (the thread that prepares waits meanwhile)
				uint32_t split = 0, none = 0;
				(void)DrawImpl(job.ctx, job.ucfg, job.shaders, job.args, ~0u, split);
				if (split != 0) {
					(void)DrawImpl(job.ctx, job.ucfg, job.shaders, job.args, split, none);
				}
			} else {
				(void)EncodeDraw(job.ctx, job.ucfg, job.args, job);
			}
		}
		stage.encode_ns += NowNs() - begin;
	}
	// The guest ranges a stage of a draw about to be queued may write, by its descriptors: a CPU read
	// of one has the queued draws recorded first (SettleWrites). False: they do not tell.
	static void SettleWrites(uint64_t address, uint64_t size);
	bool        NoteWrites(const Program* program, const StagePrep& prep) {
        if (program == nullptr) {
            return true;
        }
        // Stores through pointers: CPU reads do not wait for them by default (Sync::OnCpuRead).
        static const bool pointers =
            EnvBool("NPS5_PSM_PTR_WAIT", false) || EnvBool("NPS5_PSM_PTR_LEARN", false);
        const auto& info = program->info.info;
        if (std::any_of(info.images.begin(), info.images.end(),
                        [](const auto& image) { return image.written || image.atomic; }) ||
            IR::FindBinding(program->info.bindings, IR::DescriptorBindingKind::Gds) != nullptr ||
            (pointers && (info.bda_writes || program->info.has_address_writes))) {
            stored.AddUnknown(queue.published);
            return false;
        }
        for (size_t i = 0; i < info.buffers.size() && i < prep.resources.buffers.size(); i++) {
            if (!info.buffers[i].written) {
                continue;
            }
            ShaderBufferResource resource;
            std::memcpy(resource.fields, prep.resources.buffers[i].dwords.data(), 16);
            const auto lo = resource.Base48();
            const auto hi = lo + std::min<uint64_t>(resource.GetSize(), uint64_t {1} << 32u);
            if (lo != 0 && hi != lo) {
                stored.Add(lo, hi);
            }
            const std::lock_guard lock(writes_mutex);
            if (lo == 0 || hi == lo ||
                std::any_of(writes.begin(), writes.end(),
                            [&](const auto& w) { return w.first <= lo && hi <= w.second; })) {
                continue;
            }
            if (writes.size() >= 16) {
                return false;
            }
            writes.emplace_back(lo, hi);
            noted.store(writes.size(), std::memory_order_release);
            Sync::SetQueuedWrites(SettleWrites);
        }
        return true;
	}
	// The producer: everything queued is recorded.
	void Settle(uint32_t fence) {
		if (Busy()) {
			const auto begin = NowNs();
			if (ahead != nullptr) {
				ahead->Drain();
			}
			queue.Drain(); // (this thread's from here on)
			unprepared = false;
			fences[fence % fences.size()]++;
			fence_ns[fence % fences.size()] += NowNs() - begin;
		}
		SettleStage();
		if (barriers != 0) {
			RunBarriers(std::exchange(barriers, 0u));
		}
	}
};
static_assert(static_cast<uint32_t>(Sync::BarrierKind::Count) <= 32u);

// This thread runs the command processor's packets (DrawPacket): its draws may be queued.
thread_local bool t_packets = false;

// NPS5_PSM_THREADS: 0 (default) no stage; 1 the stage; 2 and neither an end-of-pipe label (it belongs
// to the tick that holds the draws before it: Sync::SetDrawOrder) nor a draw that writes memory
// (DrawStage::NoteWrites) drains it.
DrawStage* Stage() {
	static auto* stage = []() -> DrawStage* {
		const auto mode = EnvInt("NPS5_PSM_THREADS", 0);
		return mode > 0 ? new DrawStage(mode >= 2, mode >= 3) : nullptr;
	}();
	static const bool ordered = [] {
		if (stage != nullptr) {
			Sync::SetDrawOrder([]() -> uint64_t { return t_packets ? Stage()->Queued() : 0u; },
			                   []() -> uint64_t {
				                   return StageQueue::OnStage() ? Stage()->recording : UINT64_MAX;
			                   });
			if (const auto check = EnvInt("NPS5_PSM_OWNER_CHECK", 0); check != 0) {
				g_owner_check.fatal = check >= 2;
				g_owner_check.ahead = stage->ahead.get();
				g_owner_check.queue = &stage->queue;
			}
			if (stage->ahead != nullptr) {
				Sync::SetQueuedWrites(DrawStage::SettleWrites);
			}
			PSM_LOG("threads: draws are recorded on a second thread%s%s",
			        stage->labels ? ", labels do not wait for them" : "",
			        stage->ahead != nullptr ? ", prepared on a third" : "");
		}
		return stage != nullptr;
	}();
	(void)ordered;
	return stage;
}

void DrawStage::SettleWrites(uint64_t address, uint64_t size) {
	const bool prepares = StageQueue::OnAhead();
	if (!t_packets && !prepares) {
		return;
	}
	auto* stage = Stage();
	// What queued draws store is known for certain when they are prepared. Until then they are taken to store where draws have
	// stored before: the CP thread reads between two draws what a wait packet asks for, which asks again, and the tables
	// and headers of shaders, and to have it wait for each of these would be to have no third thread.
	if (!prepares && stage->unprepared && stage->stored.May(address, address + size, stage->ahead->published)) {
		const auto begin = NowNs();
		stage->ahead->Drain();
		stage->unprepared = false;
		stage->fences[FenceReads]++;
		stage->reads_waited++;
		stage->fence_ns[FenceReads] += NowNs() - begin;
	}
	if (stage->noted.load(std::memory_order_acquire) == 0) {
		return;
	}
	{
		const std::lock_guard lock(stage->writes_mutex);
		if (std::ranges::none_of(stage->writes, [&](const auto& w) { return address < w.second && w.first < address + size; })) {
			return;
		}
	}
	if (prepares) {
		stage->settled++;
		stage->SettleStage();
	} else {
		stage->Settle(FenceWrites);
	}
}

// Whether the stores of a draw about to be recorded later are not all noted (NoteWrites).
bool UnknownStores(DrawStage& stage, const DrawJob& job, bool& any) {
	const auto stores = [](const Program* program) {
		return program != nullptr &&
		       (WritesMemory(program->info) || program->info.info.bda_writes ||
		        IR::FindBinding(program->info.bindings, IR::DescriptorBindingKind::Gds) != nullptr);
	};
	// The next draws' resources are read with the CPU: what this one writes must be known by then.
	any = stores(job.vertex) || stores(job.pixel);
	return any && !(stage.labels && stage.NoteWrites(job.vertex, job.vertex_prep) && stage.NoteWrites(job.pixel, job.pixel_prep));
}

void DrawStage::RunAhead(void* self, uint32_t slot) {
	auto& stage = *static_cast<DrawStage*>(self);
	auto& job   = stage.jobs[slot];
	static const bool quiet = [] {
		SetQuietReads(true);
		return true;
	}();
	(void)quiet;
	const auto begin    = NowNs();
	auto&      prepared = PrepareCounters();
	const auto missing  = prepared.unsupported;
	bool       unknown = false, stores = false;
	uint32_t   split = 0;
	@autoreleasepool {
		const auto result = PreparePrograms(job.ctx, job.ucfg, job.shaders, job.args, ~0u, split, job);
		if (TakeBlockedRead()) { // it needs what the GPU writes: not here
			job.whole            = true;
			prepared.unsupported = missing;
		} else if (result != Prepared::Encode) {
			job.skip = true; // (Refused: not with a draw that is queued)
		} else if (split != 0) {
			(void)UnknownStores(stage, job, stores);
			job.whole = true;
		} else {
			unknown = UnknownStores(stage, job, stores);
		}
	}
	stage.ahead_ns += NowNs() - begin;
	(void)stage.queue.Reserve(); // `slot`: every draw goes through both
	stage.queue.Publish();
	if (job.whole) {
		stage.wholes++;
		stage.SettleStage(); // the stage uses what this thread does
	}
	if (unknown) {
		stage.settled++;
		stage.SettleStage();
	}
}

// NPS5_PSM_QUEUE_INDIRECT=1 (off): let GPU-read native indirect draws queue on the draw stage like Indexed draws.
bool QueueIndirect() {
	static const bool on = EnvBool("NPS5_PSM_QUEUE_INDIRECT", false) && EnvBool("NPS5_PSM_NATIVE_INDIRECT", true);
	return on;
}

// Whether a draw is one the stage can record later: nothing but registers and guest memory decides
// what it is, and preparing it neither waits for the GPU nor records anything.
bool Queueable(const HW::Context& ctx, const DrawArgs& args) {
	if (args.gpu_instance_address != 0 || !D().initialized) {
		return false;
	}
	const bool indirect = args.kind == DrawArgs::Kind::AutoIndirect || args.kind == DrawArgs::Kind::IndexedIndirect;
	if (indirect) {
		if (!QueueIndirect()) {
			return false;
		}
		const bool     indexed = args.kind == DrawArgs::Kind::IndexedIndirect;
		const uint64_t span    = ClampedIndirectArgsSpan(args.args_addr, indexed, args.max_count, args.stride);
		if (span == 0 || args.count_addr != 0) {
			return false;
		}
		// An earlier queued draw that may write the indirect args memory must settle first (SettleQueuedWrites /
		// OnCpuRead rule), before Records::Known or preparing the draw.
		DrawStage::SettleWrites(args.args_addr, span);
		const bool records_on = Records::On();
		const bool records_known =
		    records_on && Records::Known(args.args_addr, args.max_count, args.stride, indexed, args.index_buffer_size);
		if (!IndirectArgsQueueable(true, true, true, args.args_addr, args.count_addr, args.max_count,
		                           args.gpu_instance_address, records_on, records_known)) {
			return false;
		}
	} else if (args.kind != DrawArgs::Kind::Auto && args.kind != DrawArgs::Kind::Indexed) {
		return false;
	}
	// ConsumeTargetOp: resolves, fast-clear eliminates, depth copies.
	const auto mode = ctx.GetColorControl().mode;
	if (mode == 0) {
		const auto& override = ctx.GetDepthRenderOverride();
		return !override.force_z_dirty && !override.force_stencil_dirty;
	}
	return mode == 1;
}

enum class QueueResult : uint8_t { Done, Refused, Sync };

QueueResult QueueDraw(DrawStage& stage, const HW::Context& ctx, const HW::UserConfig& ucfg,
                      const HW::Shader& shaders, const DrawArgs& args) {
	if (stage.ahead != nullptr) {
		// Every draw goes through both queues, so a slot is free when the stage is done with it.
		const auto queued = [&] { return stage.ahead->published - stage.queue.Done(); };
		if (queued() >= DrawStage::Slots) {
			stage.ahead_full++;
			StageQueue::SleepUntil([&] { return queued() <= DrawStage::Slots * 3u / 4u; });
		}
		auto&    job   = stage.jobs[stage.ahead->Reserve()];
		uint32_t split = 0;
		switch (PrepareInputs(ctx, ucfg, shaders, args, ~0u, split, job, true)) {
			case Prepared::Done: return QueueResult::Done;
			case Prepared::Refused: return QueueResult::Refused;
			case Prepared::Sync: return QueueResult::Sync;
			case Prepared::Encode: break;
		}
		job.skip = job.whole = false;
		job.args             = args;
		job.ctx              = ctx;
		job.ucfg             = ucfg;
		job.shaders          = shaders;
		job.barriers         = std::exchange(stage.barriers, 0u);
		stage.ahead->Publish();
		stage.unprepared = true;
		return QueueResult::Done;
	}
	auto&    job   = stage.jobs[stage.queue.Reserve()];
	uint32_t split = 0;
	switch (PrepareDraw(ctx, ucfg, shaders, args, ~0u, split, job, true)) {
		case Prepared::Done: return QueueResult::Done;
		case Prepared::Refused: return QueueResult::Refused;
		case Prepared::Sync: return QueueResult::Sync;
		case Prepared::Encode: break;
	}
	if (split != 0) { // two passes: the second is prepared once the first is recorded
		DrainDraws();
		const bool ok   = EncodeDraw(ctx, ucfg, args, job);
		uint32_t   none = 0;
		(void)DrawImpl(ctx, ucfg, shaders, args, split, none);
		return ok ? QueueResult::Done : QueueResult::Refused;
	}
	bool       stores = false;
	const bool writes = UnknownStores(stage, job, stores);
	job.args = args;
	job.ctx  = ctx;
	job.ucfg = ucfg;
	job.barriers = std::exchange(stage.barriers, 0u);
	stage.queue.Publish();
	if (writes) {
		stage.Settle(DrawStage::FenceWrites);
	}
	return QueueResult::Done;
}

} // namespace

void LogClampCounters() noexcept {
	const auto* left = g_clamp_left_words.load(std::memory_order_acquire);
	if (left == nullptr) {
		return;
	}
	PSM_LOG("indirect draws at the error: %u records too large, %u outside their index buffer (%s); the first of those: %u "
	        "vertices, %u instances, first index %u, base vertex %d, first instance %u, buffer of %u indices",
	        left[ClampLeftLarge], left[ClampLeftOutside], ClampMode() == 2 ? "counted only" : "they drew nothing",
	        left[ClampLeftFirst], left[ClampLeftFirst + 1], left[ClampLeftFirst + 2], static_cast<int32_t>(left[ClampLeftFirst + 3]),
	        left[ClampLeftFirst + 4], left[ClampLeftFirstElements]);
}

void DrainDraws() noexcept {
	if (!t_packets) {
		return;
	}
	if (auto* stage = Stage(); stage != nullptr) {
		stage->Settle(DrawStage::FenceOther);
	}
}

uint64_t CountPrepareWaits() noexcept {
	const auto* stage = Stage();
	return stage != nullptr ? stage->reads_waited : 0u;
}

void DrawPacket(uint32_t fence) noexcept {
	t_packets = true;
	if (fence == DrawPacketKeeps) {
		return;
	}
	if (auto* stage = Stage(); stage != nullptr && !(fence == DrawPacketLabel && stage->labels)) {
		stage->Settle(fence);
	}
}

void DrainDrawsForLabel() noexcept {
	if (auto* stage = Stage(); stage != nullptr && !stage->labels) {
		DrainDraws();
	}
}

void DrawBarrier(uint32_t kind) noexcept {
	if (t_packets) {
		if (auto* stage = Stage(); stage != nullptr && stage->Busy()) {
			stage->barriers |= 1u << kind;
			return;
		}
	}
	DrainDraws(); // a barrier that still waits for its draw
	Sync::Barrier(static_cast<Sync::BarrierKind>(kind));
}

bool Draw(const HW::Context& ctx, const HW::UserConfig& user_config, const HW::Shader& shaders,
          const DrawArgs& args) {
	const auto begin = NowNs();
	bool       ok    = false;
	@autoreleasepool {
		bool sync = true;
		if (auto* stage = Stage(); stage != nullptr && t_packets && Queueable(ctx, args)) {
			switch (QueueDraw(*stage, ctx, user_config, shaders, args)) {
				case QueueResult::Done:
					ok   = true;
					sync = false;
					break;
				case QueueResult::Refused:
					DrainDraws(); // keep stage drained before caller's CPU indirect fallback
					ok   = false;
					sync = false;
					break;
				case QueueResult::Sync:
					break;
			}
		}
		if (sync) {
			DrainDraws();
			uint32_t split = 0;
			ok             = DrawImpl(ctx, user_config, shaders, args, ~0u, split);
			if (split != 0) {
				uint32_t none = 0;
				(void)DrawImpl(ctx, user_config, shaders, args, split, none);
			}
		}
	}
	D().prepared.encode_ns += NowNs() - begin;
	return ok;
}

DrawCounters TakeDrawCounters() {
	DrainDraws();
	auto&      d         = D();
	auto       out       = d.counters;
	out.unsupported += d.prepared.unsupported;
	out.no_target += d.prepared.no_target;
	out.switched_off += d.prepared.switched_off;
	out.query_only += d.prepared.query_only;
	out.encode_ns += d.prepared.encode_ns;
	out.unsupported += d.prepared_ahead.unsupported;
	out.no_target += d.prepared_ahead.no_target;
	out.switched_off += d.prepared_ahead.switched_off;
	out.query_only += d.prepared_ahead.query_only;
	d.prepared = d.prepared_ahead = {};
	if (auto* stage = Stage(); stage != nullptr) {
		auto&  q = stage->queue;
		char   text[512];
		size_t at = 0;
		for (size_t i = 0; i < stage->fences.size() && at < sizeof(text); i++) {
			if (stage->fences[i] != 0) {
				const int n = std::snprintf(text + at, sizeof(text) - at, " %zu:%llu/%.2fms", i,
				                            static_cast<unsigned long long>(stage->fences[i]),
				                            static_cast<double>(stage->fence_ns[i]) / 1e6);
				at += n > 0 ? static_cast<size_t>(n) : 0u;
				stage->fences[i] = stage->fence_ns[i] = 0;
			}
		}
		text[std::min(at, sizeof(text) - 1)] = '\0';
		const auto* ahead = stage->ahead.get();
		if (ahead != nullptr) {
			PSM_LOG("threads: prepared on the third thread %.2f ms, slept %llu, left to the second %llu, waited for it %llu, stores in %u places",
			        static_cast<double>(stage->ahead_ns) / 1e6, static_cast<unsigned long long>(ahead->parks - stage->last_ahead_parks),
			        static_cast<unsigned long long>(stage->wholes), static_cast<unsigned long long>(stage->settled),
			        stage->stored.Count());
			stage->last_ahead_parks = ahead->parks;
			stage->ahead_ns = stage->wholes = stage->settled = 0;
		}
		const auto drains   = (ahead != nullptr ? ahead : &q)->drains;
		const auto drain_ns = (ahead != nullptr ? ahead : &q)->drain_ns + (ahead != nullptr ? q.drain_ns : 0u);
		const auto full     = q.full + stage->ahead_full;
		PSM_LOG("threads: draws queued %llu, stage busy %.2f ms, CP preparing %.2f ms, drains %llu waited "
		        "%.2f ms, ring full %llu, stage slept %llu | drained by packet kind:%s",
		        static_cast<unsigned long long>(q.published - stage->last_published),
		        static_cast<double>(stage->encode_ns) / 1e6, static_cast<double>(out.encode_ns) / 1e6,
		        static_cast<unsigned long long>(drains - stage->last_drains),
		        static_cast<double>(drain_ns - stage->last_drain_ns) / 1e6,
		        static_cast<unsigned long long>(full - stage->last_full),
		        static_cast<unsigned long long>(q.parks - stage->last_parks), text);
		stage->last_published = q.published;
		stage->last_drains    = drains;
		stage->last_drain_ns  = drain_ns;
		stage->last_full      = full;
		stage->last_parks     = q.parks;
		stage->encode_ns      = 0;
	}
	Profile().reused += out.stage_reuse;
	const auto pipelines = GetPipelineCounters();
	out.pipelines_created   = pipelines.ready - d.pipelines_seen;
	out.pipeline_compile_ns = pipelines.compile_ns - d.pipeline_ns_seen;
	d.pipelines_seen        = pipelines.ready;
	d.pipeline_ns_seen      = pipelines.compile_ns;
	d.counters              = {};
	return out;
}

void DrawFrameEnd() {
	auto& d = D();
	d.frame++;
	Seen::FrameEnd();
	if (d.frame % 300u == 0) {
		Profile().Report(EncodeProfile(), AheadProfile());
	}
	if (d.frame % 1800u == 0) {
		dispatch_async(dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{
			SavePipelines(); // the program cache has a saver thread of its own
		});
	}
}

void DrawShutdown() {
	ShutdownPipelines();
	FlushProgramCache();
}

} // namespace Libs::Graphics::Psm
