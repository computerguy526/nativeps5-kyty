// psm: compute dispatches (psm_compute.h).

#include "graphics/psm/psm_compute.h"
#include "keel/stall.h"
#include "graphics/psm/psm_ptrcap.h"

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/pipeline/rtSession.h"
#include "graphics/psm/psm.h"
#include "graphics/psm/psm_flightrec.h"
#include "graphics/psm/psm_bind.h"
#include "graphics/psm/psm_cache_run.h"
#include "graphics/psm/psm_counts.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_dump.h"
#include "graphics/psm/psm_draw_util.h"
#include "graphics/psm/psm_fills.h"
#include "graphics/psm/psm_guard.h"
#include "graphics/psm/psm_jobs.h"
#include "graphics/psm/psm_loops.h"
#include "graphics/psm/psm_maskcopy.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_pipeline.h"
#include "graphics/psm/psm_pointer_reads.h"
#include "graphics/psm/psm_program.h"
#include "graphics/psm/psm_records.h"
#include "graphics/psm/psm_settings.h"
#include "graphics/psm/psm_shader.h"
#include "graphics/psm/psm_sync.h"
#include "graphics/psm/psm_target.h"
#include "graphics/psm/psm_texture.h"
#include "graphics/shader/recompiler/CodegenOptions.h"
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
#include <memory>
#include <mutex>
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

// Waits for a kernel: while the frame's budget lasts if the frame can do without it, else until it
// is built (what it writes may be kept for many frames, be read by the CPU or hold arguments). The
// card shows meanwhile (psm_cache_card.mm).
PipelineState WaitKernel(Kernel& kernel, const Program& program, bool may_leave_out) {
	auto state = kernel.state.load(std::memory_order_acquire);
	if (state != PipelineState::Pending) {
		return state;
	}
	constexpr uint64_t Longest = 30'000'000'000ull; // Metal's compiler is gone
	const auto         frame   = Frame();
	const auto         limit   = may_leave_out ? Budget().RemainingNs(frame) : Longest;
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
bool EncodeIndirect(id<MTLComputeCommandEncoder> encoder, const Memory::BufferRef& source,
                    const Pipeline& pipeline, uint64_t threads_per_group, uint32_t loop_words,
                    Memory::UploadRef& guarded) {
	guarded    = Memory::Alloc(16, loop_words != 0 ? 256 : 16); // (.w is bound as a constant: [[buffer(5)]])
	auto guard = BuiltinPipeline("psm_guard", g_guard_source, @"psm_guard");
	if (guarded.buffer == nil || guard == nil) {
		return false;
	}
	struct {
		uint32_t groups, words;
		uint64_t total, work;
		uint32_t tpg, pad;
	} limits {MaxGroups(), loop_words, MaxGroupsOf(threads_per_group), DispatchWork(), static_cast<uint32_t>(threads_per_group), 0};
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

void DispatchImpl(HW::Context& registers, HW::Shader& shaders, const DispatchArgs& args) {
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
	// Resources first (they may end a render pass), the compute encoder after them.
	static StageBindings bindings;
	DispatchBind         dispatch;
	std::copy_n(input.dispatch_threads_num, 3, dispatch.threads);
	if (!gpu_counts) {
		std::copy_n(counts, 3, dispatch.groups);
	}
	dispatch.lds_dwords = input.lds_size_dwords;
	dispatch.fill       = fill;
	dispatch.fill_word  = fill_word;
	struct Ranges {
		~Ranges() { Sync::EndDispatchRanges(); }
	} ranges;
	Records::BeginDispatch();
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
	    !Fills::DispatchActive() && !DumpBusy()) {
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
		g_stats.dispatches++;
		Fr::Dispatch(program->info.shader_hash, counts[0], counts[1], counts[2], Sync::CurrentTick());
		if (!pictures.empty()) {
			NotePictures(pictures);
		}
		return;
	}
	Sync::PlanDispatch({.strict         = unknown || gpu_counts || timed || bindings.writes_images,
	                    .reads_anywhere = bindings.reads_pointers,
	                    .images         = bindings.has_images,
	                    .images_mark    = bindings.images_mark});
	auto              encoder = ComputeEncoder();
	Memory::UploadRef guarded;
	if (gpu_counts) {
		if (!EncodeIndirect(encoder, source, *pipeline, threads, module.refl.loop_words, guarded)) {
			return;
		}
		Sync::BeforeDispatch(encoder, true);
	} else {
		Sync::BeforeDispatch(encoder, unknown);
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
	g_stats.dispatches++;
	Fr::Dispatch(program->info.shader_hash, gpu_counts ? 0 : counts[0], gpu_counts ? 0 : counts[1], gpu_counts ? 0 : counts[2],
	             Sync::CurrentTick());
	Records::AfterDispatch(program->info.shader_hash);
	if (DumpBusy()) [[unlikely]] {
		DumpDispatch(*program, prep, gpu_counts ? static_cast<const uint32_t*>(guarded.cpu) : nullptr);
	}
	if (!pictures.empty()) {
		NotePictures(pictures);
	}
	if (timed) [[unlikely]] {
		EndDispatch();
	}
}

} // namespace

void Dispatch(HW::Context& registers, HW::Shader& shaders, const DispatchArgs& args) {
	@autoreleasepool {
		DispatchImpl(registers, shaders, args);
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
