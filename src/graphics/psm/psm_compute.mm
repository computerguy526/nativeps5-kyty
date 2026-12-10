// psm: compute dispatches (psm_compute.h).

#include "graphics/psm/psm_compute.h"

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/psm/psm.h"
#include "graphics/psm/psm_bind.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_program.h"
#include "graphics/psm/psm_shader.h"
#include "graphics/psm/psm_sync.h"
#include "graphics/psm/psm_target.h"
#include "graphics/shader/recompiler/CodegenOptions.h"
#include "graphics/shader/shaderBindings.h"
#include "graphics/shader/shaderCompiler.h"

#include <algorithm>
#include <cinttypes>
#include <unordered_map>
#include <unordered_set>

namespace Libs::Graphics::Psm::Compute {

namespace {

constexpr uint32_t UseThreadDimensions = 1u << 5u; // COMPUTE_DISPATCH_INITIATOR
constexpr uint32_t MetalLdsBytes       = 32768;

struct Pipeline {
	id<MTLComputePipelineState> state = nil;
	MTLSize                     group {};
};

Stats g_stats; // recording thread

Pipeline BuildPipeline(const ShaderModule& module, uint64_t hash) {
	Pipeline   result;
	const auto total = uint64_t {module.refl.workgroup[0]} * module.refl.workgroup[1] *
	                   module.refl.workgroup[2];
	auto* descriptor                          = [MTLComputePipelineDescriptor new];
	descriptor.computeFunction                = module.function;
	descriptor.maxTotalThreadsPerThreadgroup  = std::clamp<uint64_t>(total, 1, 1024);
	descriptor.label = [NSString stringWithFormat:@"cs %016llx", static_cast<unsigned long long>(hash)];
	NSError* error   = nil;
	result.state     = [Device() newComputePipelineStateWithDescriptor:descriptor
                                                          options:MTLPipelineOptionNone
                                                       reflection:nil
                                                            error:&error];
	g_stats.pipelines_built++;
	if (result.state == nil) {
		PSM_LOG("compute pipeline %016" PRIx64 " failed: %s", hash,
		        error != nil ? error.localizedDescription.UTF8String : "?");
		return result;
	}
	if (total > result.state.maxTotalThreadsPerThreadgroup) {
		PSM_LOG("compute pipeline %016" PRIx64 ": workgroup of %llu threads, the device allows %lu",
		        hash, static_cast<unsigned long long>(total),
		        static_cast<unsigned long>(result.state.maxTotalThreadsPerThreadgroup));
		result.state = nil;
		return result;
	}
	result.group = MTLSizeMake(module.refl.workgroup[0], module.refl.workgroup[1],
	                           module.refl.workgroup[2]);
	return result;
}

const Pipeline* GetPipeline(const Program& program) {
	static std::unordered_map<const Program*, Pipeline> pipelines;
	const auto it = pipelines.find(&program);
	if (it != pipelines.end()) {
		return it->second.state != nil ? &it->second : nullptr;
	}
	// Compute is never skipped for a pending compile: what it writes is kept for many frames.
	auto* module = GetShaderModule(program.spirv, ShaderType::Compute, program.id, ShaderFlagNone,
	                               /*wait=*/true);
	Pipeline pipeline;
	if (module->state.load(std::memory_order_acquire) == ShaderState::Ready &&
	    module->function != nil) {
		program.host.store(module, std::memory_order_release);
		pipeline = BuildPipeline(*module, program.info.shader_hash);
	} else {
		PSM_LOG("compute shader %016" PRIx64 " failed: %s", program.info.shader_hash,
		        module->error.c_str());
	}
	const auto& stored = pipelines.emplace(&program, pipeline).first->second;
	return stored.state != nil ? &stored : nullptr;
}

// A dispatch the recompiler proved to be a plain fill of a whole buffer with one dword
// (RenderExecutor's ResolveComputeBufferFill).
bool ResolveBufferFill(const ShaderComputeInputInfo& input, const uint32_t groups[3], uint32_t mode,
                       bool thread_dimensions, uint64_t& address, uint64_t& size, uint32_t& word) {
	const auto& resources = *input.stage.resources;
	const auto& fill      = resources.uniform_fill;
	if (fill.kind != ShaderRecompiler::IR::UniformFillKind::Buffer || fill.words == 0 ||
	    fill.words > 4 || fill.resource >= resources.buffers.size()) {
		return false;
	}
	ShaderBufferResource descriptor;
	std::copy_n(resources.buffers[fill.resource].dwords.begin(), 4, descriptor.fields);
	constexpr Prospero::BufferFormat formats[] {
	    Prospero::BufferFormat::k32UInt, Prospero::BufferFormat::k32_32UInt,
	    Prospero::BufferFormat::k32_32_32UInt, Prospero::BufferFormat::k32_32_32_32UInt};
	if (descriptor.Stride() != fill.words * 4u || descriptor.Format() != formats[fill.words - 1] ||
	    descriptor.SwizzleEnabled() || descriptor.IndexStride() != 0 || descriptor.AddTid() ||
	    descriptor.Base48() == 0) {
		return false;
	}
	if (input.threads_num[0] == 0 || input.threads_num[0] != fill.group_stride[0] ||
	    input.threads_num[1] != 1 || input.threads_num[2] != 1 || groups[0] == 0 ||
	    groups[1] != 1 || groups[2] != 1 || mode != (thread_dimensions ? 0x61u : 0x41u)) {
		return false;
	}
	const uint64_t invocations = thread_dimensions ? input.dispatch_threads_num[0]
	                                               : uint64_t {groups[0]} * input.threads_num[0];
	size = descriptor.GetSize();
	if (invocations != descriptor.NumRecords() || size == 0 || size > UINT32_MAX) {
		return false;
	}
	address = descriptor.Base48();
	word    = fill.value;
	return true;
}

// The first large dispatches and fills, for the log.
void LogLarge(const Program& program, const ShaderComputeInputInfo& input, const uint32_t groups[3],
              bool fill, uint64_t address, uint64_t size, uint32_t word) {
	static uint32_t                     logged = 0;
	static std::unordered_set<uint64_t> seen;
	if (logged >= 24 || (!fill && groups[0] <= 65535u)) {
		return;
	}
	if (!seen.insert(program.info.shader_hash ^ (address * 31u)).second) {
		return;
	}
	logged++;
	char  text[512];
	int   at = std::snprintf(text, sizeof(text), "cs %016" PRIx64 " groups %ux%ux%u of %ux%ux%u",
                          program.info.shader_hash, groups[0], groups[1], groups[2],
                          input.threads_num[0], input.threads_num[1], input.threads_num[2]);
	if (fill) {
		at += std::snprintf(text + at, sizeof(text) - static_cast<size_t>(at),
		                    " FILL 0x%" PRIx64 "+0x%" PRIx64 " with %08x", address, size, word);
	}
	const auto& resources = *input.stage.resources;
	for (size_t i = 0; i < resources.buffers.size() && i < 4 && at < 440; i++) {
		ShaderBufferResource v;
		std::copy_n(resources.buffers[i].dwords.begin(), 4, v.fields);
		at += std::snprintf(text + at, sizeof(text) - static_cast<size_t>(at),
		                    " b%zu%s=0x%" PRIx64 "+0x%" PRIx64, i,
		                    program.info.info.buffers[i].written ? "w" : "", v.Base48(),
		                    v.GetSize());
	}
	PSM_LOG("%s", text);
}

NSString* const g_guard_source =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "struct Limits { uint groups; uint pad; ulong total; };\n"
     "kernel void psm_guard(const device uint* s [[buffer(0)]], device uint* d [[buffer(1)]],\n"
     "                      constant Limits& l [[buffer(2)]],\n"
     "                      uint i [[thread_position_in_grid]]) {\n"
     "  if (i != 0) return;\n"
     "  uint3 g = uint3(s[0], s[1], s[2]);\n"
     "  bool ok = all(g <= uint3(l.groups)) && ulong(g.x) * ulong(g.y) * ulong(g.z) <= l.total;\n"
     "  if (!ok) g = uint3(0);\n"
     "  d[0] = g.x; d[1] = g.y; d[2] = g.z;\n"
     "}\n";

uint32_t MaxGroups() {
	static const auto value =
	    static_cast<uint32_t>(EnvInt("NPS5_PSM_MAX_GROUPS", DefaultMaxGroups));
	return value;
}

// Whether a dispatch is small enough to run (a garbage count hangs the GPU).
bool Plausible(const uint32_t groups[3], uint64_t threads_per_group) {
	const auto max = MaxGroups();
	if (groups[0] > max || groups[1] > max || groups[2] > max) {
		return false;
	}
	const auto total = uint64_t {groups[0]} * groups[1] * groups[2];
	return total <= DefaultMaxThreads / std::max<uint64_t>(threads_per_group, 1u);
}

void LogRefused(uint64_t hash, const uint32_t groups[3], const char* why) {
	static uint32_t logged = 0;
	g_stats.refused++;
	if (logged++ < 16) {
		PSM_LOG("dispatch refused (%s): cs %016" PRIx64 " groups %ux%ux%u", why, hash, groups[0],
		        groups[1], groups[2]);
	}
}

// Encodes the bound dispatch from a GPU-written argument record: a guard kernel copies the three
// counts into the upload ring, or zeros when they are not plausible.
bool EncodeIndirect(id<MTLComputeCommandEncoder> encoder, const Memory::BufferRef& source,
                    const Pipeline& pipeline, uint64_t threads_per_group,
                    Memory::UploadRef& guarded) {
	guarded    = Memory::Alloc(16, 16);
	auto guard = BuiltinPipeline("psm_guard", g_guard_source, @"psm_guard");
	if (guarded.buffer == nil || guard == nil) {
		return false;
	}
	struct {
		uint32_t groups, pad;
		uint64_t total;
	} limits {MaxGroups(), 0, DefaultMaxThreads / std::max<uint64_t>(threads_per_group, 1u)};
	Sync::BeforeDispatch(encoder, true);
	[encoder setComputePipelineState:guard];
	[encoder setBuffer:source.buffer offset:source.offset atIndex:0];
	[encoder setBuffer:guarded.buffer offset:guarded.offset atIndex:1];
	[encoder setBytes:&limits length:sizeof(limits) atIndex:2];
	[encoder dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
	(void)pipeline;
	return true;
}

void DispatchImpl(HW::Context& registers, HW::Shader& shaders, const DispatchArgs& args) {
	const auto& cs = shaders.GetCs();
	if (cs.cs_regs.data_addr == 0 || Sync::DeviceLost()) {
		return;
	}
	const bool indirect = args.indirect != 0;
	uint32_t   counts[3] = {args.groups[0], args.groups[1], args.groups[2]};
	bool       gpu_counts = false;
	if (indirect) {
		g_stats.indirect++;
		if (Sync::GpuWritePending(args.indirect, sizeof(counts))) {
			gpu_counts = true;
		} else if (!Memory::Read(args.indirect, counts, sizeof(counts))) {
			Unsupported("indirect dispatch arguments unmapped");
			return;
		}
	}
	if (!gpu_counts && (counts[0] == 0 || counts[1] == 0 || counts[2] == 0)) {
		g_stats.skipped_zero++;
		return;
	}

	// The program (the register part of RenderExecutor::DispatchDirectOne and
	// PipelineCache::LookupComputeProgram).
	ShaderComputeInputInfo input {};
	const bool thread_dimensions = !indirect && (args.mode & UseThreadDimensions) != 0;
	if (!indirect) {
		input.dispatch_thread_dimensions = thread_dimensions;
		std::copy_n(counts, 3, input.workgroup_counts);
		if (thread_dimensions) {
			const uint32_t sizes[3] = {cs.cs_regs.num_thread_x, cs.cs_regs.num_thread_y,
			                           cs.cs_regs.num_thread_z};
			for (uint32_t axis = 0; axis < 3; axis++) {
				const auto size = std::max(sizes[axis], 1u);
				input.workgroup_counts[axis] = counts[axis] / size + (counts[axis] % size != 0u);
			}
		}
	}
	input.async_compute      = args.async;
	input.host_subgroup_size = 32;
	const auto params = PrepareProgram(cs, registers.GetShaderRegisters(), input);
	const auto lds    = ShaderRecompiler::PlanComputeLds(input.lds_size_dwords, MetalLdsBytes);
	input.lds_size_dwords = lds.dwords;
	input.lds_storage     = lds.storage;

	static StagePrep prep; // keeps its capacity
	uint32_t         push_cursor = 0;
	const auto*      program     = GetProgram(params, input, prep, push_cursor);
	if (program == nullptr) {
		g_stats.no_program++;
		return;
	}
	if (thread_dimensions) {
		std::copy_n(counts, 3, input.dispatch_threads_num);
		std::copy_n(input.workgroup_counts, 3, counts);
	}
	const auto* pipeline = GetPipeline(*program);
	if (pipeline == nullptr) {
		g_stats.no_pipeline++;
		return;
	}
	const auto& module = *static_cast<const ShaderModule*>(
	    program->host.load(std::memory_order_acquire));
	const uint64_t threads = pipeline->group.width * pipeline->group.height * pipeline->group.depth;
	if (!gpu_counts && !Plausible(counts, threads)) {
		LogRefused(program->info.shader_hash, counts, indirect ? "indirect" : "direct");
		return;
	}

	uint64_t   fill_address = 0, fill_size = 0;
	uint32_t   fill_word = 0;
	const bool fill      = !indirect && ResolveBufferFill(input, counts, args.mode, thread_dimensions,
	                                                      fill_address, fill_size, fill_word);
	LogLarge(*program, input, counts, fill, fill_address, fill_size, fill_word);
	if (fill && ConsumeSurfaceFill(fill_address, fill_size, fill_word)) {
		g_stats.surface_fills++; // a surface's next pass clears instead
		return;
	}

	// Resources first (they may end a render pass), the compute encoder after them.
	static StageBindings bindings;
	DispatchBind         dispatch;
	std::copy_n(input.dispatch_threads_num, 3, dispatch.threads);
	if (!gpu_counts) {
		std::copy_n(counts, 3, dispatch.groups);
	}
	dispatch.lds_dwords = input.lds_size_dwords;
	if (!ResolveStage(input.stage, module, bindings, &dispatch)) {
		g_stats.no_pipeline++;
		return;
	}
	Memory::BufferRef source;
	if (gpu_counts) {
		source = Memory::Resolve(args.indirect, 16);
		if (!source || source.size < sizeof(counts)) {
			Unsupported("indirect dispatch arguments unmapped");
			return;
		}
		Sync::NoteGpuRead(args.indirect, sizeof(counts));
	}

	auto              encoder = ComputeEncoder();
	Memory::UploadRef guarded;
	if (gpu_counts) {
		if (!EncodeIndirect(encoder, source, *pipeline, threads, guarded)) {
			return;
		}
		Sync::BeforeDispatch(encoder, true);
	} else {
		Sync::BeforeDispatch(encoder, bindings.unknown_access || module.refl.uses_bda);
	}
	[encoder setComputePipelineState:pipeline->state];
	ApplyStage(encoder, EncoderStage::Compute, bindings);
	if (module.refl.uses_push) {
		uint32_t push[ShaderRecompiler::IR::PushData::DwordCount] = {};
		PackPush(bindings, push);
		[encoder setBytes:push length:sizeof(push) atIndex:PushBufferIndex];
	}
	if (gpu_counts) {
		[encoder dispatchThreadgroupsWithIndirectBuffer:guarded.buffer
		                           indirectBufferOffset:guarded.offset
		                          threadsPerThreadgroup:pipeline->group];
	} else {
		[encoder dispatchThreadgroups:MTLSizeMake(counts[0], counts[1], counts[2])
		        threadsPerThreadgroup:pipeline->group];
	}
	g_stats.dispatches++;
}

} // namespace

void Dispatch(HW::Context& registers, HW::Shader& shaders, const DispatchArgs& args) {
	@autoreleasepool {
		DispatchImpl(registers, shaders, args);
	}
}

Stats GetStats() noexcept {
	return g_stats;
}

void Shutdown() {}

} // namespace Libs::Graphics::Psm::Compute
