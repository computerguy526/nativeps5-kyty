// psm: compute dispatches (psm_compute.h).

#include "graphics/psm/psm_buildwatch.h"
#include "graphics/psm/psm_compile_gate.h"
#include "graphics/psm/psm_compute.h"
#include "keel/stall.h"
#include "graphics/psm/psm_ptrcap.h"
#include "graphics/psm/psm_dispcap.h"

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/pipeline/rtSession.h"
#include "graphics/psm/psm.h"
#include "graphics/psm/psm_flightrec.h"
#include "graphics/psm/psm_bind.h"
#include "graphics/psm/psm_cache_run.h"
#include "graphics/psm/psm_counts.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_gputime_hooks.h"
#include "graphics/psm/psm_dump.h"
#include "graphics/psm/psm_draw_util.h"
#include "graphics/psm/psm_fills.h"
#include "graphics/psm/psm_guard.h"
#include "graphics/psm/psm_jobs.h"
#include "graphics/psm/psm_laps.h"
#include "graphics/psm/psm_loops.h"
#include "graphics/psm/psm_maskcopy.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_merge.h"
#include "graphics/psm/psm_pipeline.h"
#include "graphics/psm/psm_pointer_reads.h"
#include "graphics/psm/psm_program.h"
#include "graphics/psm/psm_records.h"
#include "graphics/psm/psm_settings.h"
#include "graphics/psm/psm_shader.h"
#include "graphics/psm/psm_sync.h"
#include "graphics/psm/psm_target.h"
#include "graphics/psm/psm_texture.h"
#include "graphics/psm/psm_shader_calls.h"
#include "graphics/psm/psm_kernel_wait.h"
#include "graphics/shader/recompiler/CodegenOptions.h"
#include "graphics/shader/recompiler/ShaderCalls.h"
#include "graphics/shader/recompiler/frontend/decode/ShaderFunctions.h"
#include "common/guestAddress.h"
#include "kernel/memory.h"
#include "graphics/shader/recompiler/ir/passes/BindingLayout.h"
#include "graphics/shader/shaderBindings.h"
#include "graphics/shader/shaderCompiler.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <span>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics::Psm::Compute {

namespace {

constexpr uint32_t UseThreadDimensions = 1u << 5u; // COMPUTE_DISPATCH_INITIATOR
constexpr uint32_t MetalLdsBytes       = 32768;

struct Pipeline {
	id<MTLComputePipelineState> state = nil;
	MTLSize                     group {};
};

Stats g_stats; // recording thread

// NPS5_PSM_SHADER_CALLS=1 (default off; with KYTY_SHADER_CALLS): a compute program that calls functions through
// S_SWAPPC_B64 is replaced by its expansion (ShaderRecompiler::ShaderCallExpander, as the Vulkan renderer's
// PipelineCache ExpandComputeCalls does): the callee bodies are placed in the program, the key takes the expansion's
// digest. Without it such programs are refused ("S_SWAPPC_B64 call") and their dispatches skipped.
bool ShaderCallsOn() {
	static const bool on = [] {
		return ShaderCalls::ParseOn(std::getenv("NPS5_PSM_SHADER_CALLS"), ShaderRecompiler::GetCodegenOptions().shader_calls);
	}();
	return on;
}

bool ReadCalleeMemory(uint64_t address, std::span<uint32_t> words) {
	const auto size = words.size_bytes();
	if (size == 0 || LibKernel::Memory::TryReadGpuCleanBacking(address, words.data(), size)) return true;
	if (!LibKernel::Memory::IsGpuMapped(address, size)) return false;
	std::memcpy(words.data(), Guest::Ptr<const void>(address), size);
	return true;
}

// KYTY_CALL_TARGET_SLOTS: the call-target dwords of the expansion ExpandCalls applied to the current dispatch (CP
// thread; null when none).
std::shared_ptr<const std::vector<uint32_t>> g_call_slots;

void ExpandCalls(ShaderParams& params, const ShaderComputeInputInfo& input) {
	g_call_slots.reset();
	if (!ShaderCalls::Eligible(params)) return;
	static ShaderCalls::MayCallMemo may_call; // CP thread
	const auto key = ShaderCalls::MayCallKey(params.Base(), params.hash, params.code.size());
	if (!may_call.Lookup(key, [&] { return ShaderRecompiler::Decoder::MayCallFunctions(params.code); })) return;
	static ShaderRecompiler::ShaderCallExpander expander;
	expander.target_slots = ShaderRecompiler::GetCodegenOptions().call_target_slots;
	if (expander.target_slots) {
		static std::once_flag memory;
		std::call_once(memory, [] {
			std::string dir;
			if (const char* d = std::getenv("NPS5_PSM_CACHE_DIR"); d != nullptr && *d != 0) dir = d;
			else if (const char* home = std::getenv("HOME"); home != nullptr) dir = std::string(home) + "/Library/Caches/nps5-psm";
			if (!dir.empty()) expander.SetSlotMemory(dir + "/psm.calltargets"); // local cache: callee digests only
		});
	}
	ShaderRecompiler::CompileOptions options;
	options.stage       = ShaderType::Compute;
	options.wave_size   = input.wave_size;
	options.shader_hash = params.hash;
	options.user_data   = std::span(params.user_data).first(params.user_data_count);
	ShaderRecompiler::ShaderCallExpander::Expanded expanded;
	if (!expander.Expand(params.code, params.Base(), options, ReadCalleeMemory, expanded) || expanded.code == nullptr) {
		return; // refused as before (logged once by the expander)
	}
	ShaderCalls::Apply(params, params.Base(), *expanded.code, expanded.digest); // the key (and the logs' cs id) is the expansion's
	g_call_slots = expanded.slots;
}

Pipeline BuildPipeline(const ShaderModule& module, uint64_t hash) {
	Pipeline   result;
	const auto total = uint64_t {module.refl.workgroup[0]} * module.refl.workgroup[1] *
	                   module.refl.workgroup[2];
	auto* descriptor                          = [MTLComputePipelineDescriptor new];
	descriptor.computeFunction                = module.function;
	descriptor.maxTotalThreadsPerThreadgroup  = std::clamp<uint64_t>(total, 1, 1024);
	descriptor.label = [NSString stringWithFormat:@"cs %016llx", static_cast<unsigned long long>(hash)];
	NSError* error   = nil;
	{
		CompileGate::Scope gate(TheCompileGate(), module.msl_bytes); // NPS5_PSM_COMPILE_GATE
		const auto watch = BuildWatch::Begin(BuildWatch::Kind::ComputePipeline, hash, 0, "cs");
		result.state     = [Device() newComputePipelineStateWithDescriptor:descriptor
		                                                          options:MTLPipelineOptionNone
		                                                       reflection:nil
		                                                            error:&error];
		BuildWatch::End(watch);
	}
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

// Kernels built by any thread, by module key.
struct Built {
	std::mutex                             mutex;
	std::condition_variable                changed; // also: a Kernel's state
	std::unordered_map<uint64_t, Pipeline> pipelines;
	std::unordered_set<uint64_t>           building;
	std::atomic<uint64_t>                  live {0}; // built because a dispatch asked
};
Built& TheBuilt() {
	static auto* built = new Built; // never destroyed: the building threads may outlive main()
	return *built;
}

// The pipeline of a module that is Ready; one thread builds it. keep: it stays for the dispatch that
// asks for it (else only Metal's own cache on disk has it then).
Pipeline BuildOnce(const ShaderModule& module, uint64_t hash, bool keep) {
	auto&            b = TheBuilt();
	std::unique_lock lock(b.mutex);
	for (;;) {
		if (const auto found = b.pipelines.find(module.key); found != b.pipelines.end()) {
			return found->second;
		}
		if (b.building.insert(module.key).second) {
			break;
		}
		Keel::Stall::Scope stall(Keel::Stall::Site::Build, module.key, 3);
		b.changed.wait(lock);
	}
	lock.unlock();
	const auto pipeline = BuildPipeline(module, hash);
	lock.lock();
	b.building.erase(module.key);
	if (keep && pipeline.state != nil) {
		b.pipelines.emplace(module.key, pipeline);
	}
	b.changed.notify_all();
	return pipeline;
}

// A kernel that a dispatch asked for. Never moved or freed.
struct Kernel {
	std::atomic<PipelineState> state {PipelineState::Pending};
	Pipeline                   pipeline; // and module: once not Pending
	const ShaderModule*        module = nullptr;
	Jobs::Handle               job;
	uint32_t                   place = UINT32_MAX; // of its loops' count (LoopCounts)
};

// The ShaderFlags of a program's kernel.
uint32_t RayFlags(const Program& program) {
	return program.info.info.uses_bvh && RayNodeLimit() != 0 ? ShaderFlagRayLimit : ShaderFlagNone;
}

// On a building thread.
void BuildKernel(Kernel& kernel, const Program& program) {
	@autoreleasepool {
		auto* module = GetShaderModule(program.spirv, ShaderType::Compute, program.id, RayFlags(program),
		                               /*wait=*/true, 0, program.info.shader_hash, program.guest_key);
		Pipeline pipeline;
		if (module->state.load(std::memory_order_acquire) == ShaderState::Ready && module->function != nil) {
			pipeline = program.guest_key != 0 ? BuildOnce(*module, program.info.shader_hash, true)
			                                  : BuildPipeline(*module, program.info.shader_hash);
			TheBuilt().live.fetch_add(1, std::memory_order_relaxed);
		} else {
			PSM_LOG("compute shader %016" PRIx64 " failed: %s", program.info.shader_hash, module->error.c_str());
		}
		if (program.guest_key != 0 && pipeline.state == nil) {
			Cache::NoteFailed(Cache::Failed::Kernel);
		}
		kernel.pipeline = pipeline;
		kernel.module   = module;
		auto& b         = TheBuilt();
		{
			std::scoped_lock lock(b.mutex);
			kernel.state.store(pipeline.state != nil ? PipelineState::Ready : PipelineState::Failed,
			                   std::memory_order_release);
		}
		b.changed.notify_all();
	}
}

// The kernel of a program; the first time it is asked for, its build starts.
Kernel& AskKernel(const Program& program) {
	static std::unordered_map<const Program*, std::unique_ptr<Kernel>> kernels;
	auto& slot = kernels[&program];
	if (slot != nullptr) {
		return *slot;
	}
	slot         = std::make_unique<Kernel>();
	auto& kernel = *slot;
	// (Its record goes to the journal now, whatever happens to the build.)
	auto* module = GetShaderModule(program.spirv, ShaderType::Compute, program.id, RayFlags(program),
	                               /*wait=*/false, 0, program.info.shader_hash, program.guest_key);
	bool  ready  = false;
	if (program.guest_key != 0 && module->state.load(std::memory_order_acquire) == ShaderState::Ready) {
		auto&            b = TheBuilt();
		std::scoped_lock lock(b.mutex);
		if (const auto found = b.pipelines.find(module->key); found != b.pipelines.end()) {
			kernel.pipeline = found->second;
			kernel.module   = module;
			ready           = true;
		}
	}
	if (program.guest_key != 0) {
		Cache::NoteKernel(module->record, ready || module->warm.load(std::memory_order_relaxed));
	}
	if (ready) {
		kernel.state.store(PipelineState::Ready, std::memory_order_release);
	} else {
		kernel.job = Jobs::ThePool().Submit(Jobs::Need::Now, [&kernel, &program] { BuildKernel(kernel, program); });
	}
	return kernel;
}

// --- a dispatch whose kernel is not built yet ---------------------------------------------------

// NPS5_PSM_COMPUTE_BUDGET_MS (default 6): what a frame waits for dispatches it can do without.
KernelBudget& Budget() {
	static auto* budget = new KernelBudget(
	    static_cast<uint64_t>(std::max<int64_t>(EnvInt("NPS5_PSM_COMPUTE_BUDGET_MS", 6), 0)) * 1000000u);
	return *budget;
}

uint64_t Frame() {
	return GetCounters().presents.load(std::memory_order_relaxed);
}

struct Picture {
	uint64_t address = 0, shape = 0, pixels = 0;
};

// NPS5_PSM_COMPUTE_SKIP=1 (default 0: every dispatch waits for its kernel).
bool MaySkip() {
	static const bool on = EnvBool("NPS5_PSM_COMPUTE_SKIP", false);
	return on;
}

// The images a dispatch writes. True: it writes nothing else, and reads none of them.
bool PicturesOnly(const Program& program, const StagePrep& prep, std::vector<Picture>& out) {
	namespace IR     = ShaderRecompiler::IR;
	const auto& info = program.info.info;
	out.clear();
	const auto images = std::min(info.images.size(), prep.resources.images.size());
	bool       only   = images == info.images.size() && !info.uses_dma && !info.bda_writes &&
	            !program.info.has_address_writes &&
	            IR::FindBinding(program.info.bindings, IR::DescriptorBindingKind::Gds) == nullptr;
	for (const auto& buffer: info.buffers) {
		only = only && !buffer.written && !buffer.atomic;
	}
	const auto descriptor = [&](size_t i) {
		ShaderTextureResource t;
		std::copy_n(prep.resources.images[i].dwords.begin(), 8, t.fields);
		return t;
	};
	for (size_t i = 0; i < images; i++) {
		const auto& image = info.images[i];
		if (!image.written && !image.atomic) {
			only = only && !image.bindless;
			continue;
		}
		const auto t = descriptor(i);
		only         = only && !image.atomic && !image.read && !image.bindless;
		out.push_back({t.Base40(), (uint64_t {t.fields[1]} << 32u | t.fields[2]) ^ (uint64_t {t.fields[3]} * 0x9e3779b97f4a7c15ull),
		               uint64_t {t.Width5() + 1u} * (t.Height5() + 1u)});
	}
	for (size_t i = 0; i < images && only; i++) {
		if (!info.images[i].written) {
			const auto address = descriptor(i).Base40();
			only = std::none_of(out.begin(), out.end(), [&](const Picture& p) { return p.address == address; });
		}
	}
	return only && !out.empty();
}

// Whether this frame can do without the dispatch (KernelBudget).
bool MayLeaveOut(const std::vector<Picture>& pictures, uint64_t frame) {
	return std::all_of(pictures.begin(), pictures.end(), [&](const Picture& p) {
		       return p.pixels >= KernelBudget::SmallPixels && Budget().EveryFrame(p.address, p.shape, frame);
	       });
}

// NPS5_PSM_RT_NOWAIT=1 (default off, psm_kernel_wait.h): ray kernels that are not built yet are left out, not waited for.
bool RayNoWait() {
	static const bool on = [] {
		const bool word = KernelWait::ParseRayNoWait(std::getenv("NPS5_PSM_RT_NOWAIT"));
		if (word) {
			PSM_LOG("compute: NPS5_PSM_RT_NOWAIT: ray kernels that are not built yet are left out");
		}
		return word;
	}();
	return on;
}

// Waits for a kernel: while the frame's budget lasts if the frame can do without it, else until it
// is built (what it writes may be kept for many frames, be read by the CPU or hold arguments). The
// card shows meanwhile (psm_cache_card.mm). A ray kernel under NPS5_PSM_RT_NOWAIT: not at all.
PipelineState WaitKernel(Kernel& kernel, const Program& program, bool may_leave_out) {
	auto state = kernel.state.load(std::memory_order_acquire);
	if (state != PipelineState::Pending) {
		return state;
	}
	const auto frame = Frame();
	const bool ray   = program.info.info.uses_bvh;
	const auto limit = KernelWait::LimitNs(may_leave_out, may_leave_out ? Budget().RemainingNs(frame) : 0, ray, ray && RayNoWait());
	if (limit == 0 && ray && RayNoWait()) {
		static uint32_t told = 0;
		if (told++ < 16) {
			PSM_LOG("compute: ray kernel cs %016" PRIx64 " not built yet: left out (NPS5_PSM_RT_NOWAIT)", program.info.shader_hash);
		}
		return state;
	}
	const auto         begin   = Jobs::Waits::Now();
	uint64_t           waited  = 0;
	{
		Jobs::WaitScope    waiting;
		Keel::Stall::Scope stall(Keel::Stall::Site::Build, program.info.shader_hash, 4);
		auto&              b = TheBuilt();
		std::unique_lock   lock(b.mutex);
		while ((state = kernel.state.load(std::memory_order_acquire)) == PipelineState::Pending && waited < limit) {
			b.changed.wait_for(lock, std::chrono::nanoseconds(std::min<uint64_t>(limit - waited, 20'000'000u)));
			if (Jobs::ThePool().Dropped(kernel.job)) { // shutting down
				break;
			}
			waited = Jobs::Waits::Now() - begin;
		}
	}
	waited = Jobs::Waits::Now() - begin;
	Budget().Spend(frame, waited);
	g_stats.wait_ns += waited;
	static uint32_t logged = 0;
	if (waited > 500'000'000u && logged++ < 64) {
		PSM_LOG("compute: waited %llu ms for cs %016" PRIx64, static_cast<unsigned long long>(waited / 1000000u),
		        program.info.shader_hash);
	}
	return state;
}

void NotePictures(const std::vector<Picture>& pictures) {
	const auto frame = Frame();
	for (const auto& p: pictures) {
		Budget().NoteWrite(p.address, p.shape, frame);
	}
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

// NPS5_PSM_META_MASKCOPY (psm_maskcopy.h): a dispatch of a masked-copy kernel whose source words are all one word, over
// all of its destination, is a fill with that word - of an image's memory too (its next pass clears, ConsumeSurfaceFill).
// The source is the game's own memory; one that the GPU still writes is not read.
bool ResolveMaskCopyFill(const Program& program, const ShaderComputeInputInfo& input, uint64_t& address, uint64_t& size,
                         uint32_t& word) {
	const auto& rules = MaskCopy::EnvRules();
	if (rules.empty()) {
		return false;
	}
	const auto& info      = program.info.info;
	const auto& resources = *input.stage.resources;
	for (const auto& rule: rules) {
		if (rule.hash != program.info.shader_hash || rule.dst >= info.buffers.size() || rule.src >= info.buffers.size() ||
		    resources.buffers.size() != info.buffers.size() || !info.buffers[rule.dst].written || info.buffers[rule.dst].read ||
		    info.buffers[rule.src].written) {
			continue;
		}
		ShaderBufferResource dst, src;
		std::copy_n(resources.buffers[rule.dst].dwords.begin(), 4, dst.fields);
		std::copy_n(resources.buffers[rule.src].dwords.begin(), 4, src.fields);
		const uint64_t bytes = dst.GetSize();
		const auto     w     = MaskCopy::Decide(rule, resources.flattened_srt, bytes / 4u, 0);
		if (!w.known || dst.Base48() == 0 || (dst.Base48() & 3u) != 0 || src.Base48() == 0 || w.bytes < 256 || w.bytes != (bytes & ~uint64_t {3})) {
			return false;
		}
		const uint64_t n = w.fill ? 1 : MaskCopy::SourceWords(w.mask, w.bytes / 4u);
		uint32_t       words[64];
		if (n == 0 || n > std::size(words) || Sync::GpuWritePending(src.Base48(), n * 4u) || !Memory::Read(src.Base48(), words, n * 4u) ||
		    !MaskCopy::UniformWord({words, static_cast<size_t>(n)}, word)) {
			return false;
		}
		address = dst.Base48();
		size    = w.bytes;
		static const int64_t lines = EnvInt("NPS5_PSM_META_MASKCOPY_LOG", 0);
		if (static int64_t logged = 0; logged < lines) {
			logged++;
			PSM_LOG("metadata maskcopy: cs %016llx is a fill of 0x%llx+0x%llx with %08x (mask %08x)",
			        static_cast<unsigned long long>(rule.hash), static_cast<unsigned long long>(address),
			        static_cast<unsigned long long>(size), word, w.mask);
		}
		return true;
	}
	return false;
}

// The game's own fill kernels, which the recompiler does not prove: one written buffer, no images,
// one invocation per dword of it, and the dword in a 4-byte buffer of its own (or, the SDK's kernel,
// four times in the user data). The shape of the dispatch decides.
bool ResolvePatternFill(const Program& program, const ShaderComputeInputInfo& input,
                        const uint32_t groups[3], uint64_t& address, uint64_t& size, uint32_t& word) {
	const auto& info      = program.info.info;
	const auto& resources = *input.stage.resources;
	if (!info.images.empty() || info.buffers.empty() || info.buffers.size() > 3 ||
	    resources.buffers.size() != info.buffers.size() || groups[0] == 0 || groups[1] != 1 ||
	    groups[2] != 1 || input.threads_num[1] != 1 || input.threads_num[2] != 1) {
		return false;
	}
	uint32_t destination = UINT32_MAX, pattern = UINT32_MAX;
	for (uint32_t i = 0; i < info.buffers.size(); i++) {
		ShaderBufferResource v;
		std::copy_n(resources.buffers[i].dwords.begin(), 4, v.fields);
		if (info.buffers[i].written) {
			if (info.buffers[i].read || info.buffers[i].atomic || destination != UINT32_MAX) {
				return false;
			}
			destination = i;
			address     = v.Base48();
			size        = v.GetSize();
		} else if (v.GetSize() == 4) {
			pattern = i;
		}
	}
	if (destination == UINT32_MAX || address == 0 || size < 256 || (size & 3u) != 0 ||
	    (address & 3u) != 0) {
		return false;
	}
	const uint64_t invocations = uint64_t {groups[0]} * input.threads_num[0];
	const uint64_t dwords      = size / 4u;
	if (pattern != UINT32_MAX) {
		if (invocations < dwords || invocations - dwords >= input.threads_num[0]) {
			return false;
		}
		ShaderBufferResource v;
		std::copy_n(resources.buffers[pattern].dwords.begin(), 4, v.fields);
		return !Sync::GpuWritePending(v.Base48(), 4) && Memory::Read(v.Base48(), &word, 4);
	}
	// s[0:3] the V#, s8 the number of dwords. The engine's metadata fill stores s4 (s[5:7] hold
	// leftovers); the SDK's pattern fill s[4 + (i & 3)].
	constexpr uint64_t MetadataFill = 0x400fe8bf533bc575u;
	const auto&        user         = resources.user_data;
	if (info.buffers.size() != 1 || user.size() < 9 || user[8] == 0 || invocations < user[8] ||
	    invocations - user[8] >= input.threads_num[0] ||
	    (program.info.shader_hash != MetadataFill &&
	     (user[4] != user[5] || user[4] != user[6] || user[4] != user[7]))) {
		return false;
	}
	ShaderBufferResource v;
	std::copy_n(resources.buffers[destination].dwords.begin(), 4, v.fields);
	if (v.Stride() != 4 || v.SwizzleEnabled() || v.AddTid()) {
		return false;
	}
	size = std::min<uint64_t>(size, uint64_t {user[8]} * 4u);
	word = user[4];
	return true;
}

// The first large dispatches and fills, and every kernel that only writes buffers, for the log.
void LogLarge(const Program& program, const ShaderComputeInputInfo& input, const uint32_t groups[3],
              bool fill, uint64_t address, uint64_t size, uint32_t word) {
	static uint32_t                     logged = 0;
	static std::unordered_set<uint64_t> seen;
	const bool writes_buffers =
	    program.info.info.images.empty() &&
	    std::any_of(program.info.info.buffers.begin(), program.info.info.buffers.end(),
	                [](const auto& buffer) { return buffer.written; });
	if (logged >= 48 || (!fill && !writes_buffers && groups[0] <= 65535u)) {
		return;
	}
	if (!seen.insert(program.info.shader_hash ^ (address * 31u)).second) {
		return;
	}
	logged++;
	char  text[640];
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
		if (uint32_t words[4] = {}; !program.info.info.buffers[i].written && v.GetSize() >= 4 &&
		                            Memory::Read(v.Base48(), words, std::min<uint64_t>(v.GetSize(), 16))) {
			at += std::snprintf(text + at, sizeof(text) - static_cast<size_t>(at), "{%x %x %x %x}",
			                    words[0], words[1], words[2], words[3]);
		}
	}
	at += std::snprintf(text + at, sizeof(text) - static_cast<size_t>(at), " user");
	for (size_t i = 0; i < resources.user_data.size() && i < 10 && at < 490; i++) {
		at += std::snprintf(text + at, sizeof(text) - static_cast<size_t>(at), " %x",
		                    resources.user_data[i]);
	}
	PSM_LOG("%s", text);
}

// NPS5_PSM_CSLOG=<present>: every dispatch of the frame after that present (and of the next one).
bool LogFrame() {
	static const int64_t at = EnvInt("NPS5_PSM_CSLOG", -1);
	if (DumpBusy()) {
		return true;
	}
	if (at < 0) {
		return false;
	}
	const auto present = static_cast<int64_t>(GetCounters().presents.load(std::memory_order_relaxed));
	return present == at || present == at + 1;
}

void LogDispatch(const Program& program, const StagePrep& prep, const char* kind,
                 const uint32_t groups[3], const ShaderModule* module) {
	const auto& info = program.info.info;
	std::string text;
	char        part[320];
	std::snprintf(part, sizeof(part), "cslog cs %016" PRIx64 " %s %ux%ux%u of %ux%ux%u bda %d lds %u",
	              program.info.shader_hash, kind, groups[0], groups[1], groups[2],
	              module != nullptr ? module->refl.workgroup[0] : 0,
	              module != nullptr ? module->refl.workgroup[1] : 0,
	              module != nullptr ? module->refl.workgroup[2] : 0, info.uses_dma ? 1 : 0,
	              static_cast<unsigned>(info.uses_bvh));
	text = part;
	for (size_t i = 0; i < info.images.size() && i < prep.resources.images.size(); i++) {
		const auto& image = info.images[i];
		ShaderTextureResource t;
		std::copy_n(prep.resources.images[i].dwords.begin(), 8, t.fields);
		auto words = prep.resources.images[i].dwords;
		const auto ref = GetTexture(words.data(), ViewUseOf(image));
		const auto mf  = TextureMetaOf(words.data(), ViewUseOf(image));
		std::snprintf(part, sizeof(part), " | i%zu%s%s %" PRIx64 " f%u %ux%u l%u-%u -> %p base %p %lux%lu pf%lu%s%s m%" PRIx64 "%s%s%s",
		              i, image.written ? "W" : "", image.read ? "r" : "", t.Base40(),
		              static_cast<unsigned>(t.Format()), t.Width5() + 1u, t.Height5() + 1u,
		              t.BaseLevel(), t.LastLevel(), (__bridge void*)ref.texture,
		              (__bridge void*)ref.base, static_cast<unsigned long>(ref.texture.width),
		              static_cast<unsigned long>(ref.texture.height),
		              static_cast<unsigned long>(ref.texture.pixelFormat), ref.null ? " NULL" : "",
		              ref.target ? " target" : "", mf.raw_meta, mf.compressed ? "c" : "", mf.clear_waits ? " CLEARWAITS" : "",
		              mf.fill_waits ? " FILLWAITS" : "");
		text += part;
		if (DumpArmed() && !ref.null) [[unlikely]] { // NPS5_PSM_CAPTURE_AFTER_LEVEL: where each image comes from
			char what[48];
			std::snprintf(what, sizeof(what), "cs %016" PRIx64 " i%zu", program.info.shader_hash, i);
			LogSurface(what, ref.surface);
		}
	}
	for (size_t i = 0; i < info.buffers.size() && i < prep.resources.buffers.size() && i < 12; i++) {
		ShaderBufferResource v;
		std::copy_n(prep.resources.buffers[i].dwords.begin(), 4, v.fields);
		std::snprintf(part, sizeof(part), " | b%zu%s %" PRIx64 "+%" PRIx64, i,
		              info.buffers[i].written ? "w" : "", v.Base48(), v.GetSize());
		text += part;
	}
	PSM_LOG("%s", text.c_str());
}

// A dumped frame: pictures of what the dispatch stored into; with the command buffer's end, the group counts the GPU
// used and the first words of the buffers written.
void DumpDispatch(const Program& program, const StagePrep& prep, const uint32_t* counts) {
	const auto& info = program.info.info;
	const auto  hash = program.info.shader_hash;
	std::vector<std::pair<uint32_t, uint64_t>> written;
	for (size_t i = 0; i < info.buffers.size() && i < prep.resources.buffers.size(); i++) {
		ShaderBufferResource v;
		std::copy_n(prep.resources.buffers[i].dwords.begin(), 4, v.fields);
		if (info.buffers[i].written && written.size() < 4) {
			written.emplace_back(static_cast<uint32_t>(i), v.Base48());
		}
	}
	static uint32_t number = 0;
	const auto      index  = ++number;
	PSM_LOG("cslog number %u", index);
	[CommandBuffer() addCompletedHandler:^(id<MTLCommandBuffer>) {
		std::string text;
		char        part[160];
		if (counts != nullptr) {
			std::snprintf(part, sizeof(part), " groups %ux%ux%u", counts[0], counts[1], counts[2]);
			text += part;
		}
		for (const auto& [slot, address]: written) {
			uint32_t w[8] {};
			(void)Memory::Read(address, w, sizeof(w));
			std::snprintf(part, sizeof(part), " | b%u %" PRIx64 " %x %x %x %x %x %x %x %x", slot, address, w[0], w[1],
			              w[2], w[3], w[4], w[5], w[6], w[7]);
			text += part;
		}
		PSM_LOG("csdone %u %016" PRIx64 "%s", index, hash, text.c_str());
	}];
	for (size_t i = 0; i < info.images.size() && i < prep.resources.images.size(); i++) {
		if (info.images[i].written) {
			auto       words = prep.resources.images[i].dwords;
			const auto ref   = GetTexture(words.data(), ViewUseOf(info.images[i]));
			DumpKernelImage(ref.null ? nil : ref.texture, hash);
		} else if (DumpArmed()) {
			auto       words = prep.resources.images[i].dwords;
			const auto ref   = GetTexture(words.data(), ViewUseOf(info.images[i]));
			DumpReadImage(ref.null ? nil : ref.texture, hash, static_cast<uint32_t>(i));
		}
	}
}

NSString* const g_guard_source =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "struct Limits { uint groups; uint words; ulong total; ulong work; uint tpg; uint pad; };\n"
     "kernel void psm_guard(const device uint* s [[buffer(0)]], device uint* d [[buffer(1)]],\n"
     "                      constant Limits& l [[buffer(2)]], device atomic_uint* hits [[buffer(3)]],\n"
     "                      uint i [[thread_position_in_grid]]) {\n"
     "  if (i != 0) return;\n"
     "  uint3 g = uint3(s[0], s[1], s[2]);\n"
     "  bool ok = all(g <= uint3(l.groups)) && ulong(g.x) * ulong(g.y) * ulong(g.z) <= l.total;\n"
     "  if (!ok) { g = uint3(0); atomic_fetch_add_explicit(hits, 1u, memory_order_relaxed); }\n"
     "  d[0] = g.x; d[1] = g.y; d[2] = g.z;\n"
     "  uint b = 0xffffffffu;\n"
     "  if (l.words != 0u) {\n"
     "    ulong threads = max(ulong(g.x) * ulong(g.y) * ulong(g.z), 1ul) * ulong(max(l.tpg, 1u));\n"
     "    ulong each = l.work / (threads * ulong(l.words));\n"
     "    b = each >= 0xfffffffful ? 0xffffffffu : each == 0ul ? 1u : uint(each);\n"
     "    if (b < 262144u) atomic_fetch_add_explicit(hits + 1, 1u, memory_order_relaxed);\n"
     "  }\n"
     "  d[3] = b;\n"
     "}\n";

NSString* const g_guard_threads_source = @(GuardThreadsSource); // (psm_indirect_threads.h)

uint32_t MaxGroups() {
	static const auto value =
	    static_cast<uint32_t>(EnvInt("NPS5_PSM_MAX_GROUPS", DefaultMaxGroups));
	return value;
}

uint64_t MaxThreads() {
	static const auto value = static_cast<uint64_t>(EnvInt("NPS5_PSM_MAX_THREADS", DefaultMaxThreads));
	return value;
}

uint64_t MaxTotalGroups() {
	static const auto value = static_cast<uint64_t>(EnvInt("NPS5_PSM_MAX_TOTAL_GROUPS", DefaultMaxTotalGroups));
	return value;
}

// The most groups of this size one dispatch may have: by threads and by groups (KosmicKrisp's clamp).
uint64_t MaxGroupsOf(uint64_t threads_per_group) {
	return std::min(MaxThreads() / std::max<uint64_t>(threads_per_group, 1u), MaxTotalGroups());
}

std::atomic<const volatile uint32_t*> g_hits_cpu {nullptr};

uint64_t DispatchWork() {
	static const auto value = [] {
		const auto mega = EnvInt("NPS5_PSM_DISPATCH_WORK", 0);
		return mega > 0 ? static_cast<uint64_t>(mega) << 20u : DefaultDispatchWork;
	}();
	return value;
}

// Counts the GPU-side guard's zeroed dispatches (one dword in a buffer of its own that stays resident).
id<MTLBuffer> GuardHits() {
	static id<MTLBuffer> buffer = [] {
		id<MTLBuffer> b = [Device() newBufferWithLength:64 options:MTLResourceStorageModeShared];
		if (b != nil) {
			std::memset(b.contents, 0, 64);
			Memory::AddResident(b, Memory::ResidencyClass::Static);
			g_hits_cpu.store(static_cast<const volatile uint32_t*>(b.contents), std::memory_order_release);
		}
		return b;
	}();
	return buffer;
}

// Whether a dispatch is small enough to run (a garbage count hangs the GPU).
bool Plausible(const uint32_t groups[3], uint64_t threads_per_group) {
	return DispatchPlausible(groups, threads_per_group, MaxGroups(), MaxTotalGroups(), MaxThreads());
}

// What buffer 5 holds for a dispatch of known counts (only .w is read); counts a cut below the converter's own budget.
// most: the loop iterations that a thread may run at most (Counts::BeforeDispatch; UINT32_MAX: as many as that).
std::array<uint32_t, 4> DirectBudgetRecord(uint32_t words, const uint32_t counts[3], uint64_t threads_per_group, uint32_t most) {
	std::array<uint32_t, 4> record {0, 0, 0, UnboundedLoops};
	if (words != 0) {
		const uint64_t groups = uint64_t {counts[0]} * counts[1] * counts[2];
		record[3]             = DispatchLoopBudget(groups, threads_per_group, words, DispatchWork());
		record[3]             = std::min(record[3], most);
		if (record[3] < SharedLoopBudget) {
			g_stats.budget_cut++;
		}
	}
	return record;
}

} // namespace

int IndirectThreadsMode() noexcept {
	static const int mode = static_cast<int>(EnvInt("NPS5_PSM_INDIRECT_THREADS", 0));
	return mode;
}

bool IndirectThreadsOnGpu() noexcept {
	return IndirectThreadsMode() != 0;
}

namespace {
std::atomic<uint64_t> g_route_counts[4] {};
} // namespace

bool IndirectThreadsOnGpuAt(uint64_t address, uint64_t size) noexcept {
	const int mode = IndirectThreadsMode();
	if (mode == 0) {
		return false;
	}
	const auto open  = Sync::CurrentTick();
	const auto tick  = Sync::PendingWriteTick(address, size);
	const bool ptr   = mode >= 2 && (tick == 0 || tick < open) && PointerMayWrite(address);
	const auto route = RouteIndirectThreads(mode, tick, open, ptr);
	g_route_counts[static_cast<int>(route)].fetch_add(1, std::memory_order_relaxed);
	return RouteOnGpu(route);
}

ThreadsRouteStats GetThreadsRouteStats() noexcept {
	ThreadsRouteStats out;
	out.clean      = g_route_counts[static_cast<int>(ThreadsRoute::Cpu)].load(std::memory_order_relaxed);
	out.after_wait = g_route_counts[static_cast<int>(ThreadsRoute::CpuAfterWait)].load(std::memory_order_relaxed);
	out.open_tick  = g_route_counts[static_cast<int>(ThreadsRoute::GpuOpenTick)].load(std::memory_order_relaxed);
	out.pointer    = g_route_counts[static_cast<int>(ThreadsRoute::GpuPointer)].load(std::memory_order_relaxed);
	return out;
}

namespace {

// NPS5_PSM_LOOP_COUNT=1 (psm_loops.h): every kernel's text is made with ShaderFlagLoopCount, and counts in a place of its own.
bool LoopCountOn() {
	static const bool on = EnvBool("NPS5_PSM_LOOP_COUNT", false);
	return on;
}

struct LoopCounts {
	std::mutex                 mutex;
	id<MTLBuffer>              buffer = nil; // Loops::Slot for each of:
	std::vector<Loops::Kernel> kernels;      // ([0]: those that found no place)
};
LoopCounts& TheLoopCounts() {
	static auto* counts = [] {
		auto* c = new LoopCounts;
		c->kernels.resize(1);
		// (Not tracked: every kernel stores there, in no order, and none may wait for another because of it.)
		c->buffer = [Device() newBufferWithLength:sizeof(Loops::Slot) * Loops::MaxKernels
		                                  options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
		if (c->buffer != nil) {
			std::memset(c->buffer.contents, 0, c->buffer.length);
			c->buffer.label = @"psm loop counts";
		}
		return c;
	}();
	return *counts;
}

// A dispatch of the kernel: its place. threads: 0, only the GPU knows. bound: the iterations a thread may run.
uint32_t NoteLoops(Kernel& kernel, uint64_t hash, uint32_t words, uint64_t threads, uint32_t bound) {
	auto&            c = TheLoopCounts();
	std::scoped_lock lock(c.mutex);
	if (kernel.place == UINT32_MAX) {
		kernel.place = c.kernels.size() < Loops::MaxKernels ? static_cast<uint32_t>(c.kernels.size()) : 0u;
		if (kernel.place != 0) {
			c.kernels.push_back({hash, words});
		}
	}
	auto& known = c.kernels[kernel.place];
	known.Note(threads, words != 0 ? bound : UINT32_MAX);
	known.unknown = known.unknown || threads == 0;
	return kernel.place;
}

void BindLoopCount(id<MTLComputeCommandEncoder> encoder, uint32_t place) {
	[encoder setBuffer:TheLoopCounts().buffer offset:sizeof(Loops::Slot) * place atIndex:LoopCountBufferIndex];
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
// group_size: the guest's group size when the arguments are thread counts (NPS5_PSM_INDIRECT_THREADS; `guarded` was
// allocated by the caller, IndirectThreadsRecordBytes, since the program's shader data names it); null: group counts.
bool EncodeIndirect(id<MTLComputeCommandEncoder> encoder, const Memory::BufferRef& source,
                    const Pipeline& pipeline, uint64_t threads_per_group, uint32_t loop_words,
                    Memory::UploadRef& guarded, const uint32_t* group_size = nullptr) {
	if (group_size == nullptr) {
		guarded = Memory::Alloc(16, loop_words != 0 ? 256 : 16); // (.w is bound as a constant: [[buffer(5)]])
	}
	auto guard = group_size != nullptr ? BuiltinPipeline("psm_guard_threads", g_guard_threads_source, @"psm_guard_threads")
	                                   : BuiltinPipeline("psm_guard", g_guard_source, @"psm_guard");
	if (guarded.buffer == nil || guard == nil) {
		return false;
	}
	// (psm_guard reads the first 32 bytes, psm_guard_threads all of them)
	const GuardThreadsLimits limits {MaxGroups(), loop_words, MaxGroupsOf(threads_per_group), DispatchWork(),
	                                 static_cast<uint32_t>(threads_per_group), 0,
	                                 {group_size != nullptr ? group_size[0] : 1u, group_size != nullptr ? group_size[1] : 1u,
	                                  group_size != nullptr ? group_size[2] : 1u},
	                                 0};
	const auto hits = GuardHits();
	if (hits == nil) {
		return false;
	}
	Sync::BeforeDispatch(encoder, true);
	[encoder setComputePipelineState:guard];
	[encoder setBuffer:source.buffer offset:source.offset atIndex:0];
	[encoder setBuffer:guarded.buffer offset:guarded.offset atIndex:1];
	[encoder setBytes:&limits length:sizeof(limits) atIndex:2];
	[encoder setBuffer:hits offset:0 atIndex:3];
	[encoder dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
	(void)pipeline;
	return true;
}

DispatchHook g_dispatch_hook = nullptr;

// The shipped renderer's guard (rtSession.h, KYTY_RT_BUDGET_GUARD): a ray kernel over a hierarchy that is not valid
// runs every ray to the node budget. Once their count in GDS jumps, ray kernels are left out for a while. The first
// such dispatch it cannot help (NPS5_PSM_RAY_NODES makes it shorter).
bool HoldsRays() {
	static const bool on = Settings::RayGuard(std::getenv("NPS5_PSM_RT_GUARD"), std::getenv("KYTY_RT_BUDGET_GUARD"));
	if (!on) {
		return false;
	}
	static RtSession::BudgetGuard guard;
	uint32_t                      exhausted = 0;
	std::memcpy(&exhausted, Sync::GdsData() + Sync::GdsBytes - ShaderRecompiler::RtNodeBudgetGdsFromEnd * 4u, 4);
	const auto now   = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch());
	const auto trips = guard.Trips();
	const bool allow = guard.Allow(exhausted, static_cast<uint64_t>(now.count()));
	if (guard.Trips() != trips) {
		PSM_LOG("ray guard: %u rays ran out of nodes (an invalid hierarchy?): ray kernels left out for %llu ms", exhausted,
		        static_cast<unsigned long long>(guard.CurrentHoldMs()));
	}
	return !allow;
}

bool PublishActive() {
	static const bool active = Settings::Publish(std::getenv("NPS5_PSM_PUBLISH"),
	                                             std::getenv("KYTY_COMPUTE_IMAGE_COPY"));
	return active;
}

// The drawn images this dispatch reads through buffers (a surface copied as plain words): guest
// memory gets their texels.
void PublishSources(const ShaderRecompiler::IR::CompiledShaderInfo& info,
                    const ShaderRecompiler::IR::ResourceSnapshot&   resources) {
	const auto count = std::min(info.info.buffers.size(), resources.buffers.size());
	for (size_t i = 0; i < count; i++) {
		if (!info.info.buffers[i].read) {
			continue;
		}
		ShaderBufferResource descriptor {};
		std::copy_n(resources.buffers[i].dwords.begin(), 4, descriptor.fields);
		if (const auto size = descriptor.GetSize(); size >= 4096u) {
			(void)PublishTarget(descriptor.Base48(), size);
		}
	}
}

// NPS5_PSM_HTILE_EXPAND (psm_htile_expand.h): an HTILE this dispatch binds, which draws wrote since the game last
// wrote it, gets the words the depth block would have left before the kernel runs. (A plain fill is left alone: it
// only writes the words.)
void ExpandHtiles(const ShaderRecompiler::IR::CompiledShaderInfo& info,
                  const ShaderRecompiler::IR::ResourceSnapshot&   resources) {
	if (!HtileExpandOn()) [[likely]] {
		return;
	}
	const auto count = std::min(info.info.buffers.size(), resources.buffers.size());
	for (size_t i = 0; i < count; i++) {
		ShaderBufferResource descriptor {};
		std::copy_n(resources.buffers[i].dwords.begin(), 4, descriptor.fields);
		if (const auto base = descriptor.Base48(); base != 0) {
			(void)ExpandHtileBeforeUse(base, descriptor.GetSize());
		}
	}
}
// NPS5_PSM_DISPATCHPROF=1: where a dispatch's CPU time goes (as NPS5_PSM_DRAWPROF for draws), one line every 300 frames.
enum DLap : size_t { DQuery, DPrep, DProgram, DKernel, DFill, DHooks, DResolve, DLoops, DHold, DPlan, DSync, DEncode, DAfter, DEnd, DPool, DCount };
const char* const g_dlap_names[DCount] = {"query", "prep", "program", "kernel", "fill", "hooks", "resolve", "loops",
                                          "hold", "plan", "sync", "encode", "after", "end", "pool"};
struct DispatchProfile {
	bool        on = EnvBool("NPS5_PSM_DISPATCHPROF", false);
	Laps<DCount> laps;
	uint64_t    frame = 0, frames = 0;
};
DispatchProfile& DProf() {
	static auto* p = new DispatchProfile;
	return *p;
}
inline uint64_t DNow() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
inline void DMark(DLap lap) {
	auto& p = DProf();
	if (p.on) [[unlikely]] {
		p.laps.Mark(lap, DNow());
	}
}
struct DispatchScope {
	DispatchScope() {
		auto& p = DProf();
		if (p.on) [[unlikely]] {
			const auto f = Frame();
			if (f != p.frame) {
				p.frame = f;
				if (++p.frames % 300u == 0 && p.laps.count != 0) {
					const auto n = p.laps.count;
					PSM_LOG("dispatch profile, ns a dispatch (%llu dispatches, %.1f a frame):%s",
					        static_cast<unsigned long long>(n), static_cast<double>(n) / 300.0, p.laps.Line(g_dlap_names).c_str());
				}
			}
			p.laps.Begin(DNow());
		}
	}
	~DispatchScope() {
		auto& p = DProf();
		if (p.on) [[unlikely]] {
			p.laps.End(DEnd, DNow());
		}
	}
};

// --- KYTY_DISPATCH_MERGE (psm_merge.h): runs of single-group dispatches of a listed kernel as one dispatch -------------

namespace MergeRun {

const std::vector<uint64_t>& Hashes() {
	static const auto hashes = [] {
		auto h = Merge::ParseHashes(std::getenv("KYTY_DISPATCH_MERGE"));
		if (!h.empty()) {
			PSM_LOG("dispatch merge: on for %zu kernel%s (KYTY_DISPATCH_MERGE)", h.size(), h.size() == 1 ? "" : "s");
		}
		return h;
	}();
	return hashes;
}
bool On() {
	static const bool on = !Hashes().empty();
	return on;
}

struct Held {
	id<MTLComputePipelineState> state = nil; // its own pipeline (a run of one is encoded as it was)
	id<MTLBuffer>               args  = nil;
	uint64_t                    args_offset = 0;
	std::array<uint32_t, ShaderRecompiler::IR::PushData::DwordCount> push {};
	bool                        pushes = false;
	uint32_t                    groups[3] = {1, 1, 1}; // its own group counts
};

struct Run {
	std::vector<Held>           held;
	uint64_t                    hash = 0;
	const void*                 pipeline = nullptr; // the run's kernel (its pipeline state)
	id<MTLComputePipelineState> merged = nil;
	MTLSize                     group {};
	id<MTLBuffer>               table = nil;
	uint64_t                    table_offset = 0, table_gpu = 0;
	void*                       table_cpu = nullptr;
	Merge::RunRanges            ranges;
	uint32_t                    groups = 0; // merged groups (table entries) so far
	pthread_t                   owner {};
};
Run& TheRun() {
	static auto* run = new Run;
	return *run;
}
std::atomic<bool> g_open {false};
bool              g_quiet  = false; // the run's own ComputeEncoder() call
bool              g_noting = false;
std::vector<Merge::Range>& Noted() {
	static auto* noted = new std::vector<Merge::Range>;
	return *noted;
}

struct Tally {
	uint64_t runs = 0, merged = 0, singles = 0, dispatches = 0, not_ready = 0, no_table = 0, lost = 0, most = 0;
	std::unordered_map<std::string, uint64_t> causes;
} g_counts; // (Tally: not psm_counts.h)

void Log(bool force) {
	auto& c = g_counts;
	std::string causes;
	for (const auto& [k, v]: c.causes) causes += " " + k + "=" + std::to_string(v);
	if (force || c.runs % 2000 == 0) {
		PSM_LOG("dispatch merge: %llu runs (%llu merged, %llu of one), %llu dispatches, longest %llu; not built yet %llu, no table %llu, "
		        "lost %llu; ends:%s",
		        static_cast<unsigned long long>(c.runs), static_cast<unsigned long long>(c.merged), static_cast<unsigned long long>(c.singles),
		        static_cast<unsigned long long>(c.dispatches), static_cast<unsigned long long>(c.most), static_cast<unsigned long long>(c.not_ready),
		        static_cast<unsigned long long>(c.no_table), static_cast<unsigned long long>(c.lost), causes.c_str());
	}
}

// The merged kernel of a program (ShaderFlagMergedGroups; no journal record: guest key 0). Built on a job thread; until it
// is Ready the dispatches go one by one.
void BuildMergedKernel(Kernel& kernel, const Program& program) {
	@autoreleasepool {
		auto* module = GetShaderModule(program.spirv, ShaderType::Compute, program.id, RayFlags(program) | ShaderFlagMergedGroups,
		                               /*wait=*/true, 0, program.info.shader_hash, 0);
		Pipeline pipeline;
		if (module->state.load(std::memory_order_acquire) == ShaderState::Ready && module->function != nil) {
			pipeline = BuildPipeline(*module, program.info.shader_hash);
			TheBuilt().live.fetch_add(1, std::memory_order_relaxed);
		}
		PSM_LOG("dispatch merge: merged kernel of cs %016" PRIx64 " %s%s", program.info.shader_hash, pipeline.state != nil ? "built" : "FAILED: ",
		        pipeline.state != nil ? "" : module->error.c_str());
		kernel.pipeline = pipeline;
		kernel.module   = module;
		auto& b         = TheBuilt();
		{
			std::scoped_lock lock(b.mutex);
			kernel.state.store(pipeline.state != nil ? PipelineState::Ready : PipelineState::Failed, std::memory_order_release);
		}
		b.changed.notify_all();
	}
}
Kernel& AskMergedKernel(const Program& program) {
	static std::unordered_map<const Program*, std::unique_ptr<Kernel>> kernels;
	auto& slot = kernels[&program];
	if (slot == nullptr) {
		slot         = std::make_unique<Kernel>();
		auto& kernel = *slot;
		kernel.job   = Jobs::ThePool().Submit(Jobs::Need::Soon, [&kernel, &program] { BuildMergedKernel(kernel, program); });
	}
	return *slot;
}

// Encodes the open run into the open compute encoder (it is the one the run's dispatches were planned for: anything that
// would change it comes here first).
void Flush(const char* cause) {
	if (!g_open.load(std::memory_order_relaxed)) return;
	auto& r = TheRun();
	if (pthread_equal(r.owner, pthread_self()) == 0) return;
	g_open.store(false, std::memory_order_relaxed);
	const auto n = static_cast<uint32_t>(r.held.size());
	auto&      c = g_counts;
	c.causes[cause]++;
	id<MTLComputeCommandEncoder> encoder = OpenComputeEncoder();
	if (encoder == nil) [[unlikely]] { // (cannot happen: every end of an encoder flushes first)
		c.lost += n;
		PSM_LOG("dispatch merge: %u dispatches of cs %016" PRIx64 " LOST (no open compute encoder at %s)", n, r.hash, cause);
	} else if (n == 1) {
		const auto& h = r.held[0];
		[encoder setComputePipelineState:h.state];
		if (h.args != nil) [encoder setBuffer:h.args offset:h.args_offset atIndex:ArgsBufferIndex];
		if (h.pushes) [encoder setBytes:h.push.data() length:h.push.size() * sizeof(uint32_t) atIndex:PushBufferIndex];
		[encoder dispatchThreadgroups:MTLSizeMake(h.groups[0], h.groups[1], h.groups[2]) threadsPerThreadgroup:r.group];
		GpuTime::TsDispatch(r.hash, Merge::GroupCount(h.groups));
		c.singles++;
	} else if (n > 1) {
		[encoder setComputePipelineState:r.merged];
		[encoder setBuffer:r.table offset:r.table_offset atIndex:ArgsBufferIndex];
		[encoder dispatchThreadgroups:MTLSizeMake(r.groups, 1, 1) threadsPerThreadgroup:r.group];
		GpuTime::TsDispatch(r.hash, r.groups);
		c.merged++;
	}
	c.runs++;
	c.dispatches += n;
	c.most = std::max<uint64_t>(c.most, n);
	if (c.merged == 1 && n > 1) Log(true);
	else Log(false);
	r.held.clear();
	r.ranges.Clear();
	r.groups = 0;
	r.table = nil;
	r.merged = nil;
	r.pipeline = nullptr;
}

const char* CutName(Merge::Cut cut) {
	switch (cut) {
		case Merge::Cut::Shape: return "pipeline";
		case Merge::Cut::Ranges: return "ranges";
		case Merge::Cut::Full: return "full";
		default: return "dispatch";
	}
}

} // namespace MergeRun

void DispatchImpl(HW::Context& registers, HW::Shader& shaders, const DispatchArgs& args) {
	DispatchScope profile_scope; // (before `ranges`: its end lap takes Sync::EndDispatchRanges)
	Sync::FlushQueryResults(); // the kernel may count them; before its own ranges are collected
	const auto& cs = shaders.GetCs();
	if (cs.cs_regs.data_addr == 0 || Sync::DeviceLost() ||
	    (!Guard::MaySubmit() && !Guard::AwaitRecovery())) {
		return;
	}
	const bool indirect = args.indirect != 0;
	uint32_t   counts[3] = {args.groups[0], args.groups[1], args.groups[2]};
	bool       gpu_counts = false;
	if (indirect) {
		g_stats.indirect++;
		if (Sync::GpuWritePending(args.indirect, sizeof(counts)) || PointerStoresPending()) {
			gpu_counts = true; // the GPU reads them, behind what may write them
		} else if (!Memory::Read(args.indirect, counts, sizeof(counts))) {
			Unsupported("indirect dispatch arguments unmapped");
			return;
		}
	}
	if (!gpu_counts && (counts[0] == 0 || counts[1] == 0 || counts[2] == 0)) {
		g_stats.skipped_zero++;
		if (LogFrame()) {
			PSM_LOG("cslog cs at 0x%" PRIx64 ": %s zero groups %ux%ux%u (args 0x%" PRIx64 ")",
			        cs.cs_regs.data_addr, indirect ? "indirect" : "direct", counts[0], counts[1],
			        counts[2], args.indirect);
		}
		return;
	}

	DMark(DQuery);
	// The program (the register part of RenderExecutor::DispatchDirectOne and
	// PipelineCache::LookupComputeProgram).
	ShaderComputeInputInfo input {};
	// Thread counts (initiator bit 5): known here (direct, or clean indirect arguments read above), or GPU-written
	// (NPS5_PSM_INDIRECT_THREADS: the guard pass converts them, the program reads its copy through a device address).
	const bool threads_mode      = (args.mode & UseThreadDimensions) != 0;
	const bool thread_dimensions = threads_mode && !gpu_counts;
	const bool gpu_threads       = threads_mode && gpu_counts;
	if (gpu_threads) {
		g_stats.gpu_threads++;
		input.dispatch_thread_dimensions   = true;
		input.dispatch_dimensions_indirect = true;
	}
	if (!indirect || thread_dimensions) {
		input.dispatch_thread_dimensions = thread_dimensions;
		std::copy_n(counts, 3, input.workgroup_counts);
		if (thread_dimensions) {
			const uint32_t sizes[3] = {cs.cs_regs.num_thread_x, cs.cs_regs.num_thread_y,
			                           cs.cs_regs.num_thread_z};
			ThreadsToGroups(counts, sizes, input.workgroup_counts);
		}
	}
	input.async_compute      = args.async;
	input.host_subgroup_size = 32;
	auto params = PrepareProgram(cs, registers.GetShaderRegisters(), input);
	g_call_slots.reset();
	if (ShaderCallsOn()) [[unlikely]] {
		ExpandCalls(params, input);
	}
	const auto lds    = ShaderRecompiler::PlanComputeLds(input.lds_size_dwords, MetalLdsBytes);
	input.lds_size_dwords = lds.dwords;
	input.lds_storage     = lds.storage;
	DMark(DPrep);

	static StagePrep prep; // keeps its capacity
	uint32_t         push_cursor = 0;
	const auto*      program     = GetProgram(params, input, prep, push_cursor);
	DMark(DProgram);
	if (program == nullptr) {
		g_stats.no_program++;
		if (LogFrame()) {
			PSM_LOG("cslog cs at 0x%" PRIx64 ": no program", cs.cs_regs.data_addr);
		}
		return;
	}
	if (thread_dimensions) {
		std::copy_n(counts, 3, input.dispatch_threads_num);
		std::copy_n(input.workgroup_counts, 3, counts);
	}
	static std::vector<Picture> pictures;
	const bool                  pictures_only = MaySkip() && PicturesOnly(*program, prep, pictures);
	auto&                       kernel        = AskKernel(*program);
	if (kernel.state.load(std::memory_order_acquire) != PipelineState::Ready) [[unlikely]] {
		const auto state = WaitKernel(kernel, *program, pictures_only && MayLeaveOut(pictures, Frame()));
		if (state != PipelineState::Ready) {
			if (state == PipelineState::Pending) {
				g_stats.left_out++;
				NotePictures(pictures); // (asked for: the next frame may go without it too)
			} else {
				g_stats.no_pipeline++;
			}
			if (LogFrame()) {
				LogDispatch(*program, prep, state == PipelineState::Pending ? "NOT BUILT YET" : "NO PIPELINE", counts,
				            nullptr);
			}
			return;
		}
	}
	const auto* pipeline = &kernel.pipeline;
	const auto& module   = *kernel.module;
	if (program->host.load(std::memory_order_relaxed) == nullptr) {
		program->host.store(const_cast<ShaderModule*>(kernel.module), std::memory_order_release);
	}
	const uint64_t threads = pipeline->group.width * pipeline->group.height * pipeline->group.depth;
	if (!gpu_counts && !Plausible(counts, threads)) {
		LogRefused(program->info.shader_hash, counts, indirect ? "indirect" : "direct");
		return;
	}
	if (program->info.info.uses_bvh && HoldsRays()) [[unlikely]] {
		return;
	}

	DMark(DKernel);
	if (LogFrame()) {
		LogDispatch(*program, prep, gpu_counts ? "gpu-indirect" : indirect ? "indirect" : "direct",
		            counts, &module);
	}
	uint64_t   fill_address = 0, fill_size = 0;
	uint32_t   fill_word = 0;
	const bool fill      = !indirect && (ResolveBufferFill(input, counts, args.mode, thread_dimensions,
	                                                       fill_address, fill_size, fill_word) ||
	                                (!thread_dimensions &&
	                                 ResolvePatternFill(*program, input, counts, fill_address,
	                                                    fill_size, fill_word)) ||
	                                ResolveMaskCopyFill(*program, input, fill_address, fill_size, fill_word));
	LogLarge(*program, input, counts, fill, fill_address, fill_size, fill_word);
	if (fill) {
		NoteSmallFill(fill_address, fill_size, fill_word);
	}
	if (fill && ConsumeSurfaceFill(fill_address, fill_size, fill_word)) {
		g_stats.surface_fills++; // a surface's next pass clears instead
		Fr::Fill(fill_address, fill_size, fill_word, Fr::FillSurface);
		return;
	}
	if (fill) { // NPS5_PSM_PROVEN_FILL_TAKES_IMAGES (off: nothing)
		(void)NoteProvenFill(fill_address, fill_size, fill_word);
		Fr::Fill(fill_address, fill_size, fill_word, Fr::FillEncoded);
	}

	if (!fill) {
		ExpandHtiles(program->info, *input.stage.resources); // NPS5_PSM_HTILE_EXPAND
	}
	DMark(DFill);
	if (g_dispatch_hook != nullptr && !gpu_counts) [[unlikely]] {
		if (g_dispatch_hook(program->info, *input.stage.resources)) {
			return;
		}
	}
	uint32_t most_loops = UINT32_MAX;
	if (Counts::Active()) [[unlikely]] {
		most_loops = Counts::BeforeDispatch(program->info.shader_hash, input.stage.resources->flattened_srt, counts);
		if (most_loops != UINT32_MAX && (module.refl.loop_words == 0 || gpu_counts)) { // it cannot be told to run fewer
			g_stats.refused++;
			return;
		}
	}
	if (Fills::DispatchActive()) [[unlikely]] {
		Fills::BeforeDispatch(program->info, *input.stage.resources, indirect);
	}
	if (PublishActive()) {
		PublishSources(program->info, *input.stage.resources);
	}
	DMark(DHooks);
	// Resources first (they may end a render pass), the compute encoder after them.
	static StageBindings bindings;
	DispatchBind         dispatch;
	std::copy_n(input.dispatch_threads_num, 3, dispatch.threads);
	Memory::UploadRef guarded; // (the guard's record; with gpu_threads made here: the shader data names it)
	if (gpu_threads) {
		guarded = Memory::Alloc(IndirectThreadsRecordBytes, module.refl.loop_words != 0 ? 256 : 16);
		if (guarded.buffer == nil) {
			g_stats.no_pipeline++;
			return;
		}
		IndirectThreadsShaderData(guarded.gpu_address, dispatch.threads);
	}
	if (!gpu_counts) {
		std::copy_n(counts, 3, dispatch.groups);
	}
	dispatch.lds_dwords = input.lds_size_dwords;
	if (g_call_slots != nullptr) dispatch.call_targets = *g_call_slots;
	dispatch.fill       = fill;
	dispatch.fill_word  = fill_word;
	struct Ranges {
		~Ranges() { Sync::EndDispatchRanges(); }
	} ranges;
	Records::BeginDispatch();
	// NPS5_PSM_PUBLISH_LINEAR: the linear images this dispatch writes (noted while its resources resolve) go to guest
	// memory once it is encoded; every return before that leaves them out.
	struct LinearWrites {
		bool on = PublishLinearOn();
		LinearWrites() {
			if (on) [[unlikely]] BeginLinearWrites();
		}
		~LinearWrites() {
			if (on) [[unlikely]] CancelLinearWrites();
		}
	} linear_writes;
	// NPS5_PSM_DISPCAP (psm_dispcap.h): a chosen dispatch starts on an idle GPU and its bindings are noted.
	const bool ray_alias = DispCap::Enabled() && program->info.info.uses_bvh && DispCap::WantsRayAlias() &&
	                       (gpu_counts ? DispCap::RayMinGroups() == 0
	                                   : uint64_t {counts[0]} * counts[1] * counts[2] >= DispCap::RayMinGroups());
	const auto capture = DispCap::Wants(ray_alias ? DispCap::RayKernels : program->info.shader_hash);
	if (capture == DispCap::Want::Full) [[unlikely]] {
		Sync::WaitIdle();
	}
	if (capture != DispCap::Want::No) [[unlikely]] {
		DispCap::BeginNotes();
	}
	// KYTY_DISPATCH_MERGE: a direct dispatch of a listed kernel that fits a table notes its bound buffer ranges (MergeRun).
	const bool merge_candidate = MergeRun::On() && !indirect && Merge::GroupCount(counts) >= 1 && Merge::GroupCount(counts) <= Merge::MostGroups &&
	                             Merge::Listed(MergeRun::Hashes(), program->info.shader_hash);
	if (merge_candidate) [[unlikely]] {
		MergeRun::Noted().clear();
		MergeRun::g_noting = true;
	}
	const bool resolved = ResolveStage(input.stage, module, bindings, &dispatch);
	MergeRun::g_noting  = false;
	if (capture != DispCap::Want::No) [[unlikely]] {
		DispCap::EndNotes();
	}
	if (!resolved) {
		g_stats.no_pipeline++;
		return;
	}
	const bool publish_linear = linear_writes.on && LinearWritesPending() > 0;
	Memory::BufferRef source;
	if (gpu_counts) {
		source = Memory::Resolve(args.indirect, 16);
		if (!source || source.size < sizeof(counts)) {
			Unsupported("indirect dispatch arguments unmapped");
			return;
		}
		Sync::NoteGpuRead(args.indirect, sizeof(counts));
	}

	struct CaptureEnd { // a Full capture whose dispatch is left out on the way
		bool on;
		~CaptureEnd() {
			if (on) [[unlikely]] DispCap::Abandon();
		}
	} capture_end {capture == DispCap::Want::Full};
	if (capture != DispCap::Want::No) [[unlikely]] {
		DispCap::DispatchInfo info;
		info.hash         = program->info.shader_hash;
		info.key          = module.key;
		info.spirv_digest = module.spirv;
		info.flags        = module.flags;
		std::copy_n(module.refl.workgroup, 3, info.workgroup);
		info.spirv    = &program->spirv;
		info.uses_bda = module.refl.uses_bda;
		info.indirect = indirect;
		std::copy_n(counts, 3, info.groups);
		std::copy_n(input.dispatch_threads_num, 3, info.threads);
		info.lds_dwords = input.lds_size_dwords;
		if (module.refl.loop_words != 0 && !gpu_counts) {
			const auto record = DirectBudgetRecord(module.refl.loop_words, counts, threads, most_loops);
			std::copy_n(record.begin(), 4, info.budget);
		}
		if (module.refl.uses_push) {
			info.push.assign(ShaderRecompiler::IR::PushData::DwordCount, 0);
			PackPush(bindings, info.push.data());
		}
		DispCap::Pre(info, capture);
		// (Full: the GPU was waited for, the argument block belonged to the committed tick)
		if (capture == DispCap::Want::Full && !ResolveStage(input.stage, module, bindings, &dispatch)) {
			g_stats.no_pipeline++;
			return;
		}
	}
	DMark(DResolve);
	const bool timed = PassTimesWanted();
	if (timed) [[unlikely]] {
		char what[96];
		std::snprintf(what, sizeof(what), "cs %016" PRIx64 " %s%ux%ux%u", program->info.shader_hash,
		              gpu_counts ? "gpu-indirect " : "", counts[0], counts[1], counts[2]);
		NoteDispatch(what);
	}
	Guard::NoteShader(program->info.shader_hash);
	uint32_t loops_place = 0;
	if (LoopCountOn()) [[unlikely]] {
		if (TheLoopCounts().buffer == nil) { // (its text counts there)
			g_stats.refused++;
			return;
		}
		const uint64_t all = gpu_counts ? 0 : uint64_t {counts[0]} * counts[1] * counts[2] * threads;
		uint32_t       bound = SharedLoopBudget;
		if ((module.flags & ShaderFlagSizedBudget) != 0 && module.refl.loop_words != 0) {
			bound = std::min(bound, SizedComputeBudget(module.refl.loop_words));
		}
		if (!gpu_counts) {
			bound = std::min({bound, most_loops, DispatchLoopBudget(uint64_t {counts[0]} * counts[1] * counts[2], threads, module.refl.loop_words, DispatchWork())});
		}
		loops_place = NoteLoops(kernel, program->info.shader_hash, module.refl.loop_words, all, bound);
	}
	DMark(DLoops);
	const bool unknown = bindings.unknown_access || module.refl.uses_bda || module.refl.uses_bindless || bindings.shares_memory;
	if (Sync::HoldWanted()) [[unlikely]] { // (NPS5_PSM_HOLD_DISPATCH: why this one is not held, for the sync line)
		using No = Sync::HoldNo;
		if (!Sync::MayHoldDispatch()) {
			Sync::NoteHoldRefused(No::Plan);
		} else if (unknown) {
			Sync::NoteHoldRefused(No::Unknown);
		} else if (gpu_counts) {
			Sync::NoteHoldRefused(No::Indirect);
		} else if (timed) {
			Sync::NoteHoldRefused(No::Timed);
		} else if (bindings.reads_pointers) {
			Sync::NoteHoldRefused(No::Pointers);
		} else if (bindings.tick != Sync::CurrentTick()) {
			Sync::NoteHoldRefused(No::Tick);
		} else if (Fills::DispatchActive() || DumpBusy()) {
			Sync::NoteHoldRefused(No::Busy);
		}
	}
	// In the middle of a render pass that has no use for what it makes: behind the pass (Sync::HoldDispatch).
	if (Sync::MayHoldDispatch() && !unknown && !gpu_counts && !timed && !bindings.reads_pointers && bindings.tick == Sync::CurrentTick() &&
	    !Fills::DispatchActive() && !DumpBusy() && !publish_linear && capture != DispCap::Want::Full) {
		std::array<uint32_t, ShaderRecompiler::IR::PushData::DwordCount> push {};
		const bool pushes = module.refl.uses_push;
		if (pushes) {
			PackPush(bindings, push.data());
		}
		const auto record = DirectBudgetRecord(module.refl.loop_words, counts, threads, most_loops);
		Sync::HoldDispatch([held = bindings, state = pipeline->state, group = pipeline->group,
		                    groups = MTLSizeMake(counts[0], counts[1], counts[2]), push, pushes, record,
		                    words = module.refl.loop_words, loops_place](id<MTLComputeCommandEncoder> encoder) {
			[encoder setComputePipelineState:state];
			ApplyStage(encoder, EncoderStage::Compute, held);
			if (words != 0) {
				[encoder setBytes:record.data() length:sizeof(uint32_t) * 4 atIndex:DispatchBudgetBufferIndex];
			}
			if (LoopCountOn()) [[unlikely]] {
				BindLoopCount(encoder, loops_place);
			}
			if (pushes) {
				[encoder setBytes:push.data() length:push.size() * sizeof(uint32_t) atIndex:PushBufferIndex];
			}
			[encoder dispatchThreadgroups:groups threadsPerThreadgroup:group];
		});
		DMark(DHold);
		g_stats.dispatches++;
		Fr::Dispatch(program->info.shader_hash, counts[0], counts[1], counts[2], Sync::CurrentTick());
		if (!pictures.empty()) {
			NotePictures(pictures);
		}
		return;
	}
	// KYTY_DISPATCH_MERGE: join the open run, begin one, or encode the run first and go on as usual.
	auto merge_step = Merge::Step::Serial;
	if (MergeRun::On()) [[unlikely]] {
		auto&      run = MergeRun::TheRun();
		const bool open = MergeRun::g_open.load(std::memory_order_relaxed);
		Merge::Cut cut  = Merge::Cut::Other;
		if (merge_candidate) {
			Merge::Shape shape;
			shape.hash     = program->info.shader_hash;
			shape.pipeline = (__bridge const void*)pipeline->state;
			std::copy_n(counts, 3, shape.groups);
			shape.direct = !indirect && !gpu_counts;
			shape.plain  = !timed && capture == DispCap::Want::No && !PtrCap::Capturing() && !LoopCountOn() && module.refl.loop_words == 0 &&
			              !DumpBusy() && !publish_linear && !Fills::DispatchActive() && !Counts::Active() && !fill && !bindings.shares_memory &&
			              bindings.gpu_images.empty() && bindings.bindless == nullptr && !module.refl.uses_bindless;
			const auto& merged = MergeRun::AskMergedKernel(*program);
			shape.merged_ready = merged.state.load(std::memory_order_acquire) == PipelineState::Ready;
			if (!shape.merged_ready) MergeRun::g_counts.not_ready++;
			merge_step = Merge::Decide(shape, true, open ? run.held.size() : 0, open ? run.groups : 0, run.pipeline,
			                           !open || run.ranges.Fits(MergeRun::Noted()), &cut);
			if (merge_step == Merge::Step::Start || merge_step == Merge::Step::CutStart) {
				if (merge_step == Merge::Step::CutStart) MergeRun::Flush(MergeRun::CutName(cut));
				// The table before the encoder: an allocation may commit (which ends the encoders).
				const auto table = Memory::Alloc(Merge::TableBytes(Merge::TableCapacity), 16);
				if (table.buffer == nil) {
					MergeRun::g_counts.no_table++;
					merge_step = Merge::Step::Serial;
				} else {
					run.held.clear();
					run.ranges.Clear();
					run.groups       = 0;
					run.hash         = shape.hash;
					run.pipeline     = shape.pipeline;
					run.merged       = merged.pipeline.state;
					run.group        = pipeline->group;
					run.table        = table.buffer;
					run.table_offset = table.offset;
					run.table_gpu    = table.gpu_address;
					run.table_cpu    = table.cpu;
					run.owner        = pthread_self();
				}
			}
		}
		if (merge_step == Merge::Step::Serial && MergeRun::g_open.load(std::memory_order_relaxed)) {
			MergeRun::Flush(MergeRun::CutName(cut));
		}
	}
	Sync::PlanDispatch({.strict         = unknown || gpu_counts || timed || bindings.writes_images || capture == DispCap::Want::Full,
	                    .reads_anywhere = bindings.reads_pointers,
	                    .images         = bindings.has_images,
	                    .images_mark    = bindings.images_mark});
	MergeRun::g_quiet         = merge_step != Merge::Step::Serial;
	auto              encoder = ComputeEncoder();
	MergeRun::g_quiet         = false;
	DMark(DPlan);
	if (gpu_counts) {
		const uint32_t sizes[3] = {cs.cs_regs.num_thread_x, cs.cs_regs.num_thread_y, cs.cs_regs.num_thread_z};
		if (!EncodeIndirect(encoder, source, *pipeline, threads, module.refl.loop_words, guarded, gpu_threads ? sizes : nullptr)) {
			return;
		}
		Sync::BeforeDispatch(encoder, true);
	} else {
		Sync::BeforeDispatch(encoder, unknown);
	}
	DMark(DSync);
	if (merge_step != Merge::Step::Serial) [[unlikely]] {
		auto& run = MergeRun::TheRun();
		// A Join whose run was encoded meanwhile (a new encoder): this one goes alone (its run's table is gone).
		const bool joined = merge_step == Merge::Step::Join ? MergeRun::g_open.load(std::memory_order_relaxed) : run.table != nil;
		if (joined) {
			MergeRun::Held h;
			h.state       = pipeline->state;
			h.args        = bindings.args;
			h.args_offset = bindings.args_offset;
			h.pushes      = module.refl.uses_push;
			if (h.pushes) PackPush(bindings, h.push.data());
			std::copy_n(counts, 3, h.groups);
			const auto i = static_cast<uint32_t>(run.held.size());
			run.groups += Merge::PackDispatch(run.table_cpu, run.table_gpu, Merge::TableCapacity, i, run.groups,
			                                  bindings.args != nil ? bindings.args.gpuAddress + bindings.args_offset : 0,
			                                  h.pushes ? h.push.data() : nullptr, static_cast<uint32_t>(h.push.size()), h.groups);
			run.held.push_back(std::move(h));
			run.ranges.Add(MergeRun::Noted());
			MergeRun::g_open.store(true, std::memory_order_relaxed);
			DMark(DEncode);
			g_stats.dispatches++;
			Fr::Dispatch(program->info.shader_hash, counts[0], counts[1], counts[2], Sync::CurrentTick());
			Records::AfterDispatch(program->info.shader_hash);
			if (!pictures.empty()) {
				NotePictures(pictures);
			}
			DMark(DAfter);
			return;
		}
	}
	[encoder setComputePipelineState:pipeline->state];
	ApplyStage(encoder, EncoderStage::Compute, bindings);
	if (module.refl.uses_push) {
		uint32_t push[ShaderRecompiler::IR::PushData::DwordCount] = {};
		PackPush(bindings, push);
		[encoder setBytes:push length:sizeof(push) atIndex:PushBufferIndex];
	}
	if (PtrCap::Capturing() && !gpu_counts) [[unlikely]] { // NPS5_PSM_PTRCAP (psm_ptrcap.h)
		uint32_t capture_push[ShaderRecompiler::IR::PushData::DwordCount] = {};
		if (module.refl.uses_push) PackPush(bindings, capture_push);
		const uint32_t group[3] = {static_cast<uint32_t>(pipeline->group.width), static_cast<uint32_t>(pipeline->group.height), static_cast<uint32_t>(pipeline->group.depth)};
		PtrCap::OnDispatch(module, bindings, counts, group, module.refl.uses_push ? capture_push : nullptr, ShaderRecompiler::IR::PushData::DwordCount);
	}
	if (module.refl.loop_words != 0) {
		if (gpu_counts) {
			[encoder setBuffer:guarded.buffer offset:guarded.offset atIndex:DispatchBudgetBufferIndex]; // (.w: the guard's)
		} else {
			const auto record = DirectBudgetRecord(module.refl.loop_words, counts, threads, most_loops);
			[encoder setBytes:record.data() length:sizeof(uint32_t) * 4 atIndex:DispatchBudgetBufferIndex];
		}
	}
	if (LoopCountOn()) [[unlikely]] {
		BindLoopCount(encoder, loops_place);
	}
	if (gpu_counts) {
		[encoder dispatchThreadgroupsWithIndirectBuffer:guarded.buffer
		                           indirectBufferOffset:guarded.offset
		                          threadsPerThreadgroup:pipeline->group];
	} else {
		[encoder dispatchThreadgroups:MTLSizeMake(counts[0], counts[1], counts[2])
		        threadsPerThreadgroup:pipeline->group];
	}
	GpuTime::TsDispatch(program->info.shader_hash, gpu_counts ? 0 : static_cast<uint64_t>(counts[0]) * counts[1] * counts[2]);
	if (capture == DispCap::Want::Full) [[unlikely]] {
		capture_end.on = false;
		DispCap::Post(gpu_counts ? static_cast<const uint32_t*>(guarded.cpu) : nullptr);
	}
	DMark(DEncode);
	g_stats.dispatches++;
	Fr::Dispatch(program->info.shader_hash, gpu_counts ? 0 : counts[0], gpu_counts ? 0 : counts[1], gpu_counts ? 0 : counts[2],
	             Sync::CurrentTick());
	Records::AfterDispatch(program->info.shader_hash);
	if (publish_linear) [[unlikely]] {
		(void)PublishLinearWrites(); // (a blit after the dispatch, in the same command buffer)
	}
	if (DumpBusy()) [[unlikely]] {
		DumpDispatch(*program, prep, gpu_counts ? static_cast<const uint32_t*>(guarded.cpu) : nullptr);
	}
	if (!pictures.empty()) {
		NotePictures(pictures);
	}
	DMark(DAfter);
	if (timed) [[unlikely]] {
		EndDispatch();
	}
}

} // namespace

void Dispatch(HW::Context& registers, HW::Shader& shaders, const DispatchArgs& args) {
	@autoreleasepool {
		DispatchImpl(registers, shaders, args);
	}
	if (auto& p = DProf(); p.on) [[unlikely]] {
		const auto now = DNow();
		p.laps.ns[DPool] += now - p.laps.last; // the pool's drain, after the end lap
		p.laps.last = now;
	}
}

Stats GetStats() noexcept {
	auto stats            = g_stats;
	stats.pipelines_built = TheBuilt().live.load(std::memory_order_relaxed);
	if (const auto* hits = g_hits_cpu.load(std::memory_order_acquire); hits != nullptr) {
		stats.gpu_refused = hits[0];
		stats.gpu_budget_cut = hits[1];
	}
	return stats;
}

std::vector<std::string> LoopReport(size_t most_kernels) {
	if (!LoopCountOn()) {
		return {};
	}
	auto&            c = TheLoopCounts();
	std::scoped_lock lock(c.mutex);
	if (c.buffer == nil) {
		return {};
	}
	std::vector<Loops::Slot> slots(c.kernels.size()); // (as far as the GPU has come)
	std::memcpy(slots.data(), c.buffer.contents, slots.size() * sizeof(Loops::Slot));
	static const bool page_verify = Settings::ComputePageGroups(std::getenv("NPS5_PSM_PAGE_GROUPS")) == Settings::PageGroups::Verify;
	return Loops::Report(c.kernels, slots, std::log2(static_cast<double>(DispatchWork())), most_kernels, page_verify);
}

void SetDispatchHook(DispatchHook hook) {
	g_dispatch_hook = hook;
}

// (One that fails: the dispatch builds and reports it.)
bool PrepareKernel(const ShaderModule& module) {
	return BuildOnce(module, module.record.program, true).state != nil;
}

bool WarmKernel(const ShaderModule& module) {
	const bool built = BuildOnce(module, module.record.program, false).state != nil;
	module.warm.store(built, std::memory_order_relaxed);
	return built;
}

bool SkipsDispatches() noexcept {
	return MaySkip();
}

void NoteDrawTarget(uint64_t address) {
	Budget().NoteWrite(address, KernelBudget::AnyDraw, Frame());
}

void Shutdown() {}

} // namespace Libs::Graphics::Psm::Compute

namespace Libs::Graphics::Psm::Merge {

bool Noting() noexcept {
	return Compute::MergeRun::g_noting;
}
void NoteBuffer(uint64_t base, uint64_t bytes, bool written) {
	Compute::MergeRun::Noted().push_back({base, base + bytes, written});
}
void FlushRun(const char* cause) {
	if (Compute::MergeRun::g_open.load(std::memory_order_relaxed)) [[unlikely]] {
		Compute::MergeRun::Flush(cause);
	}
}
void FlushRunAny() {
	FlushRun("other");
}
void FlushRunIfMeets(uint64_t address, uint64_t size, bool write, const char* cause) {
	if (!Compute::MergeRun::g_open.load(std::memory_order_relaxed)) [[likely]] return;
	static const bool ranges = [] { const char* v = std::getenv("NPS5_PSM_MERGE_CP_RANGES"); return v == nullptr || std::atoi(v) != 0; }();
	auto& r = Compute::MergeRun::TheRun();
	if (ranges && pthread_equal(r.owner, pthread_self()) != 0 && size != 0 && !r.ranges.Meets(address, address + size, write)) {
		Compute::MergeRun::g_counts.causes[std::string("kept ") + cause]++;
		return;
	}
	Compute::MergeRun::Flush(cause);
}
void OnComputeEncoderAsked() {
	if (Compute::MergeRun::g_open.load(std::memory_order_relaxed) && !Compute::MergeRun::g_quiet) [[unlikely]] {
		Compute::MergeRun::Flush("encoder");
	}
}

} // namespace Libs::Graphics::Psm::Merge
