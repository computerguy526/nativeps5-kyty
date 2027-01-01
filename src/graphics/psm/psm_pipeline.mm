// psmetal: render pipeline and depth-stencil state caches (psm_pipeline.h).

#include "graphics/psm/psm_buildwatch.h"
#include "graphics/psm/psm_compile_gate.h"
#include "graphics/psm/psm_pipeline.h"
#include "keel/stall.h"

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/psm/psm.h"
#include "graphics/psm/psm_cache_run.h"
#include "graphics/psm/psm_cache_state.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_jobs.h"
#include "graphics/psm/psm_output_adapt.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <sys/sysctl.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics::Psm {

namespace {

uint64_t NowNs() {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                 std::chrono::steady_clock::now().time_since_epoch())
	                                 .count());
}

struct Entry {
	std::atomic<PipelineState> state {PipelineState::Pending};
	id<MTLRenderPipelineState> pipeline = nil;
	// Recording thread:
	bool     used       = false; // a draw asked for it
	uint64_t record_key = 0;     // of its journal record
	uint64_t uses       = 0;
	Jobs::Handle job; // its build, when a draw asked for it first
};

template <typename Key>
struct BytesHash {
	size_t operator()(const Key& key) const noexcept { return XXH3_64bits(&key, sizeof(key)); }
};

struct State {
	// By the draw's key (recording thread) and by its normal form (normal_mutex: draws and the
	// threads that build ahead).
	std::unordered_map<PipelineKey, std::shared_ptr<Entry>, BytesHash<PipelineKey>> pipelines, normal;
	std::mutex              normal_mutex;
	std::unordered_set<PipelineKey, BytesHash<PipelineKey>> warm; // (normal_mutex) in Metal's cache on disk only
	std::unordered_map<DepthStencilKey, id<MTLDepthStencilState>, BytesHash<DepthStencilKey>>
	                        depth_stencil;
	std::mutex              mutex; // done_cv, archive
	std::unordered_map<uint64_t, uint64_t> large_meshes; // vertex modules over Metal's mesh output size: theirs
	std::condition_variable done_cv;
	id<MTLBinaryArchive>   archive      = nil;
	NSURL*                  archive_url  = nil;
	NSMutableArray<MTLRenderPipelineDescriptor*>* archive_all = [NSMutableArray new]; // what belongs in it
	bool                    archive_old = false; // some of those are not in the file
	std::atomic<uint64_t>   requested {0}, ready {0}, failed {0}, compile_ns {0}, archive_hits {0};
};

State& S() {
	static auto* state = new State;
	return *state;
}

uint8_t BlendFactor(uint8_t factor) {
	switch (static_cast<Prospero::BlendFactor>(factor)) {
		case Prospero::BlendFactor::kZero: return MTLBlendFactorZero;
		case Prospero::BlendFactor::kOne: return MTLBlendFactorOne;
		case Prospero::BlendFactor::kSrcColor: return MTLBlendFactorSourceColor;
		case Prospero::BlendFactor::kOneMinusSrcColor: return MTLBlendFactorOneMinusSourceColor;
		case Prospero::BlendFactor::kSrcAlpha: return MTLBlendFactorSourceAlpha;
		case Prospero::BlendFactor::kOneMinusSrcAlpha: return MTLBlendFactorOneMinusSourceAlpha;
		case Prospero::BlendFactor::kDstAlpha: return MTLBlendFactorDestinationAlpha;
		case Prospero::BlendFactor::kOneMinusDstAlpha: return MTLBlendFactorOneMinusDestinationAlpha;
		case Prospero::BlendFactor::kDstColor: return MTLBlendFactorDestinationColor;
		case Prospero::BlendFactor::kOneMinusDstColor: return MTLBlendFactorOneMinusDestinationColor;
		case Prospero::BlendFactor::kSrcAlphaSaturate: return MTLBlendFactorSourceAlphaSaturated;
		case Prospero::BlendFactor::kConstantColor: return MTLBlendFactorBlendColor;
		case Prospero::BlendFactor::kOneMinusConstantColor: return MTLBlendFactorOneMinusBlendColor;
		case Prospero::BlendFactor::kSrc1Color: return MTLBlendFactorSource1Color;
		case Prospero::BlendFactor::kOneMinusSrc1Color: return MTLBlendFactorOneMinusSource1Color;
		case Prospero::BlendFactor::kSrc1Alpha: return MTLBlendFactorSource1Alpha;
		case Prospero::BlendFactor::kOneMinusSrc1Alpha: return MTLBlendFactorOneMinusSource1Alpha;
		case Prospero::BlendFactor::kConstantAlpha: return MTLBlendFactorBlendAlpha;
		case Prospero::BlendFactor::kOneMinusConstantAlpha: return MTLBlendFactorOneMinusBlendAlpha;
	}
	return MTLBlendFactorZero;
}

uint8_t BlendOp(uint8_t op) {
	switch (static_cast<Prospero::BlendOp>(op)) {
		case Prospero::BlendOp::kAdd: return MTLBlendOperationAdd;
		case Prospero::BlendOp::kSubtract: return MTLBlendOperationSubtract;
		case Prospero::BlendOp::kMin: return MTLBlendOperationMin;
		case Prospero::BlendOp::kMax: return MTLBlendOperationMax;
		case Prospero::BlendOp::kReverseSubtract: return MTLBlendOperationReverseSubtract;
	}
	return MTLBlendOperationAdd;
}

uint8_t StencilOp(uint8_t value, uint8_t write_mask, uint8_t op_value) {
	if (write_mask == 0) {
		return MTLStencilOperationKeep;
	}
	switch (static_cast<Prospero::StencilOp>(value)) {
		case Prospero::StencilOp::kKeep: return MTLStencilOperationKeep;
		case Prospero::StencilOp::kZero: return MTLStencilOperationZero;
		case Prospero::StencilOp::kReplaceTest: return MTLStencilOperationReplace;
		case Prospero::StencilOp::kReplaceOp:
			return (op_value & write_mask) == 0 ? MTLStencilOperationZero : MTLStencilOperationReplace;
		case Prospero::StencilOp::kAddClamp: return MTLStencilOperationIncrementClamp;
		case Prospero::StencilOp::kSubClamp: return MTLStencilOperationDecrementClamp;
		case Prospero::StencilOp::kInvert: return MTLStencilOperationInvert;
		case Prospero::StencilOp::kAddWrap: return MTLStencilOperationIncrementWrap;
		case Prospero::StencilOp::kSubWrap: return MTLStencilOperationDecrementWrap;
		case Prospero::StencilOp::kXor:
			return (write_mask & op_value) == 0 ? MTLStencilOperationKeep
			                                    : MTLStencilOperationInvert;
		default: return MTLStencilOperationKeep;
	}
}

// Guest compare functions (0 never .. 7 always) have Metal's numbering.
uint8_t Compare(uint8_t func) {
	return func & 7u;
}

// One stencil face; Vulkan/Metal share one reference between the test and every replacement.
DepthStencilKey::Face StencilFace(uint8_t func, uint8_t fail, uint8_t zpass, uint8_t zfail,
                                  uint8_t op_value, uint8_t mask, uint8_t write_mask,
                                  uint8_t test_value, uint32_t& reference) {
	DepthStencilKey::Face face;
	face.func       = Compare(func);
	face.read_mask  = mask;
	face.write_mask = write_mask;
	const uint8_t ops[3] = {fail, zpass, zfail};
	uint8_t       out[3] {};
	reference = test_value;
	for (int i = 0; i < 3; i++) {
		out[i] = StencilOp(ops[i], write_mask, op_value);
		if (out[i] == MTLStencilOperationReplace) {
			const uint8_t replacement =
			    static_cast<Prospero::StencilOp>(ops[i]) == Prospero::StencilOp::kReplaceOp
			        ? op_value
			        : test_value;
			reference = (reference & ~uint32_t {write_mask}) | (replacement & write_mask);
		}
	}
	face.fail       = out[0];
	face.pass       = out[1];
	face.depth_fail = out[2];
	return face;
}

// Metal refuses a mesh pipeline without a fragment function: one that writes nothing.
id<MTLFunction> EmptyFragment() {
	static id<MTLFunction> const function = [] {
		NSError*       error   = nil;
		id<MTLLibrary> library =
		    [Device() newLibraryWithSource:@"fragment void psm_empty() {}" options:nil error:&error];
		return [library newFunctionWithName:@"psm_empty"];
	}();
	return function;
}

// A mesh function was refused for its size: "Total mesh size (36864) exceeds the maximum mesh size allowed (32768)",
// "Threadgroup memory size (45176) exceeds the maximum threadgroup memory allowed (32768)".
bool MeshRefused(NSError* error) {
	return [error.localizedDescription containsString:@"mesh size"] || [error.localizedDescription containsString:@"hreadgroup memory size"];
}

// vs, fs: the modules the two functions are from.
void Compile(Entry* entry, const PipelineKey& key, id<MTLFunction> vertex, id<MTLFunction> fragment, const ShaderModule* vs,
             const ShaderModule* fs) {
	if (Keel::Stall::Inject::Take(Keel::Stall::Inject::Where::Build)) [[unlikely]] {
		std::fprintf(stderr, "[psm] NPS5_STALL_INJECT build: this pipeline's compile does not come back (test)\n");
		Keel::Stall::Inject::Hold();
	}
	auto&                      s     = S();
	const auto                 begin = NowNs();
	NSError*                   error = nil;
	id<MTLRenderPipelineState> pipeline = nil;
	const char* const          problem  = Cache::BlendProblem(key);
	const bool                 adapt    = OutputAdapt::AdaptOutputsEnabled() && fs != nullptr &&
	                                      (key.VariantKind() == PipelineKey::SwapOutputs ||
	                                       OutputAdapt::NeedsAdapt(key.color_format, fs->refl.color_type));
	const uint32_t* const      adapt_fmts = adapt ? key.color_format : nullptr;
	// NPS5_PSM_COMPILE_GATE: the pipeline's compile (and any linked or variant library it makes) waits until its memory
	// fits beside the others; counted by the two texts.
	CompileGate::Scope gate(TheCompileGate(), (vs != nullptr ? vs->msl_bytes : 0) + (fs != nullptr ? fs->msl_bytes : 0));
	id<MTLFunction> mesh_fragment = fragment;
	if (problem == nullptr && key.mesh != 0 && key.OwnFunctions()) {
		mesh_fragment = VariantFunctions(vs, fs, key.variant, adapt_fmts).fragment;
	} else if (problem == nullptr && key.mesh != 0 && adapt) {
		if (id<MTLFunction> adapted = AdaptFragmentFunction(fs, key.color_format); adapted != nil) {
			mesh_fragment = adapted;
		}
	}
	if (problem != nullptr) { // (Metal would end the process)
	} else if (key.mesh != 0 && mesh_fragment == nil && key.OwnFunctions()) {
		error = [NSError errorWithDomain:@"psm" code:1 userInfo:@{NSLocalizedDescriptionKey: @"no such variant of a mesh shader's pipeline"}];
	} else if (key.mesh != 0) {
		auto* d                     = [MTLMeshRenderPipelineDescriptor new];
		d.meshFunction              = vertex;
		d.fragmentFunction          = mesh_fragment != nil ? mesh_fragment : EmptyFragment();
		d.rasterSampleCount         = key.samples;
		d.alphaToCoverageEnabled    = key.alpha_to_coverage != 0;
		for (uint32_t i = 0; i < 8; i++) {
			auto* c        = d.colorAttachments[i];
			c.pixelFormat  = static_cast<MTLPixelFormat>(key.color_format[i]);
			c.writeMask    = key.blend[i].write_mask;
			if (key.blend[i].enable != 0) {
				c.blendingEnabled             = YES;
				c.sourceRGBBlendFactor        = static_cast<MTLBlendFactor>(key.blend[i].src);
				c.destinationRGBBlendFactor   = static_cast<MTLBlendFactor>(key.blend[i].dst);
				c.rgbBlendOperation           = static_cast<MTLBlendOperation>(key.blend[i].op);
				c.sourceAlphaBlendFactor      = static_cast<MTLBlendFactor>(key.blend[i].asrc);
				c.destinationAlphaBlendFactor = static_cast<MTLBlendFactor>(key.blend[i].adst);
				c.alphaBlendOperation         = static_cast<MTLBlendOperation>(key.blend[i].aop);
			}
		}
		d.depthAttachmentPixelFormat   = static_cast<MTLPixelFormat>(key.depth_format);
		d.stencilAttachmentPixelFormat = static_cast<MTLPixelFormat>(key.stencil_format);
		pipeline = [Device() newRenderPipelineStateWithMeshDescriptor:d
		                                                      options:MTLPipelineOptionNone
		                                                   reflection:nil
		                                                        error:&error];
		if (pipeline == nil && MeshRefused(error)) {
			if (id<MTLFunction> smaller = FitMeshFunction(vs, fs); smaller != nil) {
				d.meshFunction       = smaller;
				NSError* again       = nil;
				pipeline             = [Device() newRenderPipelineStateWithMeshDescriptor:d
				                                                                  options:MTLPipelineOptionNone
				                                                               reflection:nil
				                                                                    error:&again];
				error = again != nil ? again : error;
			}
		}
	} else {
		const bool own    = key.OwnFunctions();
		const auto linked = own ? VariantFunctions(vs, fs, key.variant, adapt_fmts) : LinkFunctions(vs, fs, adapt_fmts);
		id<MTLFunction> base_fragment = fragment;
		if (!own && linked.vertex == nil && adapt) {
			if (id<MTLFunction> adapted = AdaptFragmentFunction(fs, key.color_format); adapted != nil) {
				base_fragment = adapted;
			}
		}
		auto*      d      = linked.vertex != nil ? MakePipelineDescriptor(key, linked.vertex, linked.fragment)
		                                         : MakePipelineDescriptor(key, vertex, base_fragment);
		id<MTLBinaryArchive> archive = nil;
		{
			std::lock_guard lock(s.mutex);
			archive = s.archive;
		}
		if (archive != nil) {
			d.binaryArchives = @[ archive ];
			pipeline         = [Device() newRenderPipelineStateWithDescriptor:d
			                                                  options:MTLPipelineOptionFailOnBinaryArchiveMiss
			                                               reflection:nil
			                                                    error:&error];
			d.binaryArchives = nil;
		}
		const bool hit = pipeline != nil;
		if (own && linked.vertex == nil) { // the draw goes its usual way
			pipeline = nil;
		} else if (hit) {
			s.archive_hits.fetch_add(1, std::memory_order_relaxed);
		} else {
			error    = nil;
			const auto watch = BuildWatch::Begin(BuildWatch::Kind::RenderPipeline, key.vertex_key, 0, linked.vertex != nil ? "linked vs+ps" : "vs+ps");
			pipeline = [Device() newRenderPipelineStateWithDescriptor:d error:&error];
			BuildWatch::End(watch);
		}
		if (pipeline == nil && linked.vertex != nil && !own) {
			PSM_LOG("link: vs %016llx ps %016llx used as they are: %s", static_cast<unsigned long long>(key.vertex_key),
			        static_cast<unsigned long long>(key.fragment_key), error != nil ? error.localizedDescription.UTF8String : "?");
			if (adapt) {
				if (id<MTLFunction> adapted = AdaptFragmentFunction(fs, key.color_format); adapted != nil) {
					base_fragment = adapted;
				}
			}
			d        = MakePipelineDescriptor(key, vertex, base_fragment);
			error    = nil;
			const auto watch = BuildWatch::Begin(BuildWatch::Kind::RenderPipeline, key.vertex_key, 0, "vs+ps (unlinked)");
			pipeline = [Device() newRenderPipelineStateWithDescriptor:d error:&error];
			BuildWatch::End(watch);
		}
		if (pipeline != nil && s.archive_url != nil) {
			std::lock_guard lock(s.mutex);
			[s.archive_all addObject:d];
			s.archive_old = s.archive_old || !hit;
		}
	}
	s.compile_ns.fetch_add(NowNs() - begin, std::memory_order_relaxed);
	if (pipeline == nil && key.OwnFunctions()) {
		s.failed.fetch_add(1, std::memory_order_relaxed);
		if (error != nil) { // (VariantFunctions has said what else it may be)
			PSM_LOG("variant: no pipeline (vs %016llx ps %016llx): %s", static_cast<unsigned long long>(key.vertex_key),
			        static_cast<unsigned long long>(key.fragment_key), error.localizedDescription.UTF8String);
		}
	} else if (pipeline == nil) {
		static std::atomic<uint32_t> logged {0};
		if (logged.fetch_add(1) < 64) {
			PSM_LOG("pipeline failed (vs %016llx ps %016llx c0 %u depth %u samples %u): %s",
			        static_cast<unsigned long long>(key.vertex_key),
			        static_cast<unsigned long long>(key.fragment_key), key.color_format[0],
			        key.depth_format, key.samples,
			        problem != nullptr ? problem : error != nil ? error.localizedDescription.UTF8String : "?");
		}
		const bool mesh_size = key.mesh != 0 && [error.localizedDescription containsString:@"mesh size"];
		if (key.mesh != 0 && MeshRefused(error)) {
			// "Total mesh size (36864) exceeds the maximum mesh size allowed (32768)". ("Threadgroup memory size
			// (45176) ..." is not of the outputs alone: not known.)
			const char*     open  = std::strchr(error.localizedDescription.UTF8String, '(');
			const uint64_t  bytes = mesh_size && open != nullptr ? std::strtoull(open + 1, nullptr, 10) : 0;
			std::lock_guard lock(s.mutex);
			s.large_meshes[key.vertex_key] = bytes;
		}
		s.failed.fetch_add(1, std::memory_order_relaxed);
		Cache::NoteFailed(Cache::Failed::Pipeline);
	} else {
		s.ready.fetch_add(1, std::memory_order_relaxed);
	}
	entry->pipeline = pipeline;
	{
		std::lock_guard lock(s.mutex);
		entry->state.store(pipeline != nil ? PipelineState::Ready : PipelineState::Failed,
		                   std::memory_order_release);
	}
	s.done_cv.notify_all();
}

// A draw's first use of a pipeline: its journal record (when both shaders' guest identity is known).
void NoteUse(Entry& entry, const PipelineKey& normal, const ShaderModule& vertex, const ShaderModule* fragment, bool warm) {
	if (normal.variant != 0 || vertex.record.guest == 0 || (fragment != nullptr && fragment->record.guest == 0)) {
		return;
	}
	const Cache::PipelineRecord record {vertex.record.Key(), fragment != nullptr ? fragment->record.Key() : 0,
	                                    Cache::EncodeState(normal)};
	entry.record_key = record.Key();
	Cache::NotePipeline(record, warm || entry.state.load(std::memory_order_acquire) == PipelineState::Ready);
}

// "<gpu>-<OS build>": what an archive's contents are good for.
std::string ArchiveTag() {
	char   build[64] = "os";
	size_t size      = sizeof(build);
	(void)sysctlbyname("kern.osversion", build, &size, nullptr, 0);
	std::string tag = std::string(Device().name.UTF8String != nullptr ? Device().name.UTF8String : "gpu") + "-" + build;
	for (auto& c: tag) {
		c = std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '-' ? c : '_';
	}
	return tag;
}

} // namespace

namespace {
// What the file holds, or an empty archive (no file yet, or an unreadable one: start over).
id<MTLBinaryArchive> OpenArchive() {
	auto& s = S();
	auto* d = [MTLBinaryArchiveDescriptor new];
	if ([[NSFileManager defaultManager] fileExistsAtPath:s.archive_url.path]) {
		d.url = s.archive_url;
	}
	NSError*             error   = nil;
	id<MTLBinaryArchive> archive = [Device() newBinaryArchiveWithDescriptor:d error:&error];
	if (archive == nil && d.url != nil) {
		d.url   = nil;
		archive = [Device() newBinaryArchiveWithDescriptor:d error:&error];
	}
	return archive;
}
} // namespace

void ReleasePipelineArchive() {
	auto&           s = S();
	std::lock_guard lock(s.mutex);
	s.archive = nil;
}

bool PreparePipeline(const PipelineKey& key, const ShaderModule* vertex, const ShaderModule* fragment, bool keep) {
	auto&                  s      = S();
	const PipelineKey      normal = Cache::NormalizeKey(key);
	std::shared_ptr<Entry> entry;
	if (!keep) {
		{
			std::lock_guard lock(s.normal_mutex);
			if (s.normal.contains(normal)) {
				return true;
			}
		}
		entry = std::make_shared<Entry>(); // gone with this call: Metal's cache on disk has it
	} else {
		std::lock_guard lock(s.normal_mutex);
		auto&           known = s.normal[normal];
		if (known != nullptr) {
			return true; // a draw was quicker
		}
		known = std::make_shared<Entry>();
		entry = known;
	}
	s.requested.fetch_add(1, std::memory_order_relaxed);
	Compile(entry.get(), normal, vertex->function, fragment != nullptr ? fragment->function : nil, vertex, fragment);
	const bool built = entry->state.load(std::memory_order_acquire) == PipelineState::Ready;
	if (built && !keep) {
		std::lock_guard lock(s.normal_mutex);
		s.warm.insert(normal);
	}
	return built;
}

bool MeshTooLarge(uint64_t vertex_key, uint64_t& bytes) {
	auto&           s = S();
	std::lock_guard lock(s.mutex);
	const auto      it = s.large_meshes.find(vertex_key);
	bytes              = it != s.large_meshes.end() ? it->second : 0;
	return it != s.large_meshes.end();
}

bool FormatIsInteger(uint32_t f) {
	switch (f) {
		case MTLPixelFormatR8Uint:
		case MTLPixelFormatR8Sint:
		case MTLPixelFormatR16Uint:
		case MTLPixelFormatR16Sint:
		case MTLPixelFormatRG8Uint:
		case MTLPixelFormatRG8Sint:
		case MTLPixelFormatR32Uint:
		case MTLPixelFormatR32Sint:
		case MTLPixelFormatRG16Uint:
		case MTLPixelFormatRG16Sint:
		case MTLPixelFormatRGBA8Uint:
		case MTLPixelFormatRGBA8Sint:
		case MTLPixelFormatRGB10A2Uint:
		case MTLPixelFormatRG32Uint:
		case MTLPixelFormatRG32Sint:
		case MTLPixelFormatRGBA16Uint:
		case MTLPixelFormatRGBA16Sint:
		case MTLPixelFormatRGBA32Uint:
		case MTLPixelFormatRGBA32Sint: return true;
		default: return false;
	}
}

bool OutputsMismatch(const PipelineKey& key, const OutputType (&outputs)[8]) {
	for (uint32_t i = 0; i < 8; i++) {
		if (key.color_format[i] == 0 || outputs[i] == OutputType::None) {
			continue;
		}
		const bool integer = FormatIsInteger(key.color_format[i]);
		// (Signed against unsigned is left to Metal: no draw is known that has it.)
		if (integer != (outputs[i] != OutputType::Float)) {
			return true;
		}
	}
	return false;
}

void SetBlend(PipelineKey::Blend& out, const HW::BlendControl& control, bool enable) {
	if (!enable) {
		return;
	}
	out.enable = 1;
	out.src    = BlendFactor(control.color_srcblend);
	out.dst    = BlendFactor(control.color_destblend);
	out.op     = BlendOp(control.color_comb_fcn);
	out.asrc   = control.separate_alpha_blend ? BlendFactor(control.alpha_srcblend) : out.src;
	out.adst   = control.separate_alpha_blend ? BlendFactor(control.alpha_destblend) : out.dst;
	out.aop    = control.separate_alpha_blend ? BlendOp(control.alpha_comb_fcn) : out.op;
}

DepthStencilKey MakeDepthStencil(const HW::Context& ctx, bool has_depth, bool has_stencil,
                                 StencilRefs& refs) {
	DepthStencilKey key;
	const auto&     dc = ctx.GetDepthControl();
	const auto&     rc = ctx.GetRenderControl();
	const auto&     z  = ctx.GetDepthRenderTarget();
	refs               = {};
	if (has_depth && dc.z_enable) {
		key.depth_func  = Compare(dc.zfunc);
		key.depth_write = dc.z_write_enable && !z.depth_view.depth_write_disable &&
		                          !rc.depth_clear_enable
		                      ? 1
		                      : 0;
	}
	if (has_stencil && dc.stencil_enable) {
		const auto&   sc       = ctx.GetStencilControl();
		const auto&   sm       = ctx.GetStencilMask();
		const bool    disabled = rc.stencil_clear_enable || z.depth_view.stencil_write_disable;
		const uint8_t wf       = disabled ? 0 : sm.stencil_writemask;
		const uint8_t wb       = disabled ? 0 : sm.stencil_writemask_bf;
		key.stencil            = 1;
		key.front = StencilFace(dc.stencilfunc, sc.stencil_fail, sc.stencil_zpass, sc.stencil_zfail,
		                        sm.stencil_opval, sm.stencil_mask, wf, sm.stencil_testval, refs.front);
		if (dc.backface_enable) {
			key.back = StencilFace(dc.stencilfunc_bf, sc.stencil_fail_bf, sc.stencil_zpass_bf,
			                       sc.stencil_zfail_bf, sm.stencil_opval_bf, sm.stencil_mask_bf, wb,
			                       sm.stencil_testval_bf, refs.back);
		} else {
			key.back  = key.front;
			refs.back = refs.front;
		}
	}
	return key;
}

MTLRenderPipelineDescriptor* MakePipelineDescriptor(const PipelineKey& key, id<MTLFunction> vertex,
                                                    id<MTLFunction> fragment) {
	auto* d                          = [MTLRenderPipelineDescriptor new];
	d.vertexFunction                 = vertex;
	d.fragmentFunction               = fragment;
	d.rasterSampleCount              = key.samples;
	d.alphaToCoverageEnabled         = key.alpha_to_coverage != 0;
	d.inputPrimitiveTopology         = static_cast<MTLPrimitiveTopologyClass>(key.topology);
	for (uint32_t i = 0; i < 8; i++) {
		if (key.color_format[i] == 0) {
			continue;
		}
		auto* c       = d.colorAttachments[i];
		c.pixelFormat = static_cast<MTLPixelFormat>(key.color_format[i]);
		c.writeMask   = key.blend[i].write_mask;
		if (key.blend[i].enable != 0) {
			c.blendingEnabled             = YES;
			c.sourceRGBBlendFactor        = static_cast<MTLBlendFactor>(key.blend[i].src);
			c.destinationRGBBlendFactor   = static_cast<MTLBlendFactor>(key.blend[i].dst);
			c.rgbBlendOperation           = static_cast<MTLBlendOperation>(key.blend[i].op);
			c.sourceAlphaBlendFactor      = static_cast<MTLBlendFactor>(key.blend[i].asrc);
			c.destinationAlphaBlendFactor = static_cast<MTLBlendFactor>(key.blend[i].adst);
			c.alphaBlendOperation         = static_cast<MTLBlendOperation>(key.blend[i].aop);
		}
	}
	d.depthAttachmentPixelFormat   = static_cast<MTLPixelFormat>(key.depth_format);
	d.stencilAttachmentPixelFormat = static_cast<MTLPixelFormat>(key.stencil_format);

	bool                 any        = false;
	MTLVertexDescriptor* descriptor = [MTLVertexDescriptor vertexDescriptor];
	for (uint32_t i = 0; i < PipelineKey::MaxAttributes; i++) {
		const auto& a = key.attributes[i];
		if (a.format == 0) {
			continue;
		}
		any                                   = true;
		descriptor.attributes[i].format      = static_cast<MTLVertexFormat>(a.format);
		descriptor.attributes[i].offset      = a.offset;
		descriptor.attributes[i].bufferIndex = VertexBufferTop - a.binding;
	}
	for (uint32_t b = 0; b < PipelineKey::MaxVertexBuffers; b++) {
		const auto& buffer = key.buffers[b];
		if (buffer.used == 0) {
			continue;
		}
		auto* layout = descriptor.layouts[VertexBufferTop - b];
		layout.stride       = buffer.stride;
		layout.stepFunction = static_cast<MTLVertexStepFunction>(buffer.step);
		layout.stepRate     = buffer.step == MTLVertexStepFunctionConstant ? 0 : 1;
	}
	if (any) {
		d.vertexDescriptor = descriptor;
	}
	return d;
}

id<MTLRenderPipelineState> GetRenderPipeline(const PipelineKey& key, const ShaderModule* vertex,
                                             const ShaderModule* fragment, int64_t wait_ms,
                                             PipelineState& state) {
	auto& s    = S();
	auto& slot = s.pipelines[key];
	if (slot == nullptr) {
		const PipelineKey normal = Cache::NormalizeKey(key);
		bool              mine   = false; // nobody builds it yet
		bool              warm   = false;
		{
			std::lock_guard lock(s.normal_mutex);
			auto&           known = s.normal[normal];
			if (known == nullptr) {
				known = std::make_shared<Entry>();
				mine  = true;
			}
			slot = known;
			warm = s.warm.contains(normal);
		}
		if (!slot->used) {
			slot->used = true;
			NoteUse(*slot, normal, *vertex, fragment, warm);
		}
		if (mine) {
			std::shared_ptr<Entry> entry = slot;
			id<MTLFunction>        vs    = vertex->function;
			id<MTLFunction>        fs    = fragment != nullptr ? fragment->function : nil;
			s.requested.fetch_add(1, std::memory_order_relaxed);
			if (wait_ms < 0) {
				Jobs::WaitScope    waiting;
				Keel::Stall::Scope stall(Keel::Stall::Site::Build, normal.vertex_key, 1);
				Compile(entry.get(), normal, vs, fs, vertex, fragment);
			} else {
				entry->job = Jobs::ThePool().Submit(Jobs::Need::Soon, [entry, normal, vs, fs, vertex, fragment] {
					@autoreleasepool {
						Compile(entry.get(), normal, vs, fs, vertex, fragment);
					}
				});
			}
		}
	}
	slot->uses++;
	state = slot->state.load(std::memory_order_acquire);
	if (state == PipelineState::Pending && wait_ms != 0) {
		Jobs::WaitScope waiting;
		if (wait_ms >= 0) {
			Jobs::ThePool().Raise(slot->job, Jobs::Need::Now);
		} else if (const auto work = Jobs::ThePool().Take(slot->job)) {
			work(); // nobody had started it
		}
		std::unique_lock lock(s.mutex);
		const auto       done = [&] {
			return slot->state.load(std::memory_order_acquire) != PipelineState::Pending;
		};
		if (wait_ms < 0) {
			Keel::Stall::Scope stall(Keel::Stall::Site::Build, key.vertex_key, 2);
			s.done_cv.wait(lock, done);
		} else {
			s.done_cv.wait_for(lock, std::chrono::milliseconds(wait_ms), done);
		}
		state = slot->state.load(std::memory_order_acquire);
	}
	return state == PipelineState::Ready ? slot->pipeline : nil;
}

id<MTLRenderPipelineState> SparePipeline(const PipelineKey& key, const ShaderModule* vertex, const ShaderModule* fragment) {
	auto& s    = S();
	auto& slot = s.pipelines[key];
	if (slot == nullptr) {
		const PipelineKey normal = Cache::NormalizeKey(key);
		bool              mine   = false;
		{
			std::lock_guard lock(s.normal_mutex);
			auto&           known = s.normal[normal];
			if (known == nullptr) {
				known = std::make_shared<Entry>();
				mine  = true;
			}
			slot = known;
		}
		if (mine) {
			std::shared_ptr<Entry> entry = slot;
			id<MTLFunction>        vs    = vertex->function;
			id<MTLFunction>        fs    = fragment != nullptr ? fragment->function : nil;
			s.requested.fetch_add(1, std::memory_order_relaxed);
			entry->job = Jobs::ThePool().Submit(Jobs::Need::Spare, [entry, normal, vs, fs, vertex, fragment] {
				@autoreleasepool {
					Compile(entry.get(), normal, vs, fs, vertex, fragment);
				}
			});
		}
	}
	if (slot->state.load(std::memory_order_acquire) != PipelineState::Ready) {
		return nil;
	}
	if (!slot->used) {
		slot->used = true;
		NoteUse(*slot, Cache::NormalizeKey(key), *vertex, fragment, true);
	}
	return slot->pipeline;
}

bool RenderPipelineBuilt(const PipelineKey& key) {
	auto& s = S();
	if (const auto it = s.pipelines.find(key); it != s.pipelines.end()) {
		return it->second->state.load(std::memory_order_acquire) == PipelineState::Ready;
	}
	const PipelineKey normal = Cache::NormalizeKey(key);
	std::lock_guard   lock(s.normal_mutex);
	if (const auto it = s.normal.find(normal); it != s.normal.end()) {
		return it->second->state.load(std::memory_order_acquire) == PipelineState::Ready;
	}
	return s.warm.contains(normal);
}

id<MTLDepthStencilState> GetDepthStencilState(const DepthStencilKey& key) {
	auto& slot = S().depth_stencil[key];
	if (slot == nil) {
		auto* d                = [MTLDepthStencilDescriptor new];
		d.depthCompareFunction = static_cast<MTLCompareFunction>(key.depth_func);
		d.depthWriteEnabled    = key.depth_write != 0;
		if (key.stencil != 0) {
			const auto face = [](const DepthStencilKey::Face& f) {
				auto* out                     = [MTLStencilDescriptor new];
				out.stencilCompareFunction    = static_cast<MTLCompareFunction>(f.func);
				out.stencilFailureOperation   = static_cast<MTLStencilOperation>(f.fail);
				out.depthFailureOperation     = static_cast<MTLStencilOperation>(f.depth_fail);
				out.depthStencilPassOperation = static_cast<MTLStencilOperation>(f.pass);
				out.readMask                  = f.read_mask;
				out.writeMask                 = f.write_mask;
				return out;
			};
			d.frontFaceStencil = face(key.front);
			d.backFaceStencil  = face(key.back);
		}
		slot = [Device() newDepthStencilStateWithDescriptor:d];
	}
	return slot;
}

PipelineCounters GetPipelineCounters() {
	auto&            s = S();
	PipelineCounters c;
	c.requested  = s.requested.load(std::memory_order_relaxed);
	c.ready      = s.ready.load(std::memory_order_relaxed);
	c.failed     = s.failed.load(std::memory_order_relaxed);
	c.pending    = PendingOf(c.requested, c.ready, c.failed);
	c.compile_ns   = s.compile_ns.load(std::memory_order_relaxed);
	c.archive_hits = s.archive_hits.load(std::memory_order_relaxed);
	{
		std::lock_guard lock(s.mutex);
		c.archive_open = s.archive != nil;
	}
	return c;
}

void InitPipelines(const char* cache_dir) {
	auto& s = S();
	// Off by default: an open archive costs about three times its file's size in process memory, which
	// macOS does not give back, and Metal's own on-disk cache makes a known pipeline as quickly
	// (300 synthetic ones on an M6: 0.09 s and 76 MB without, 0.07 s and 421 MB with).
	if (cache_dir == nullptr || *cache_dir == '\0' || s.archive_url != nil || !EnvBool("NPS5_PSM_ARCHIVE", false)) {
		return;
	}
	@autoreleasepool {
		NSString* path = [NSString stringWithFormat:@"%s/psm-%s.metalar", cache_dir, ArchiveTag().c_str()];
		s.archive_url  = [NSURL fileURLWithPath:path];
		s.archive      = OpenArchive();
		PSM_LOG("pipeline archive %s: %s", path.UTF8String, s.archive != nil ? "open" : "off");
	}
}

void SavePipelines() {
	auto& s = S();
	@autoreleasepool {
		// A process that ends meanwhile leaves the old archive, not half of one.
		static std::mutex    saving;
		std::lock_guard      one(saving);
		NSArray<MTLRenderPipelineDescriptor*>* all = nil;
		{
			std::lock_guard lock(s.mutex);
			// (While the known ones are still being built, it would lose the rest of them.)
			if (s.archive_url == nil || !s.archive_old || Cache::GetCounters().preparing) {
				return;
			}
			all           = [s.archive_all copy];
			s.archive_old = false;
		}
		// A new one each time. macOS 27.2 often cannot write one that was read from a file and added
		// to: "expecting 'fragment' stage in pipeline no. ..".
		NSError*             error   = nil;
		id<MTLBinaryArchive> archive = [Device() newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&error];
		const auto           begin   = NowNs();
		for (MTLRenderPipelineDescriptor* d in all) {
			if (NowNs() - begin > 5000000000ull) {
				PSM_LOG("pipeline archive not written: too long"); // (what it was about stays in the journal)
				return;
			}
			[archive addRenderPipelineFunctionsWithDescriptor:d error:nil];
		}
		NSURL* temporary = [s.archive_url URLByAppendingPathExtension:[NSString stringWithFormat:@"tmp%d", getpid()]];
		if (![archive serializeToURL:temporary error:&error]) {
			PSM_LOG("pipeline archive not written: %s", error.localizedDescription.UTF8String);
		} else if (::rename(temporary.path.fileSystemRepresentation, s.archive_url.path.fileSystemRepresentation) != 0) {
			PSM_LOG("pipeline archive not replaced");
		}
	}
}

void ShutdownPipelines() {
	auto& s = S();
	for (const auto& [key, entry]: s.pipelines) {
		if (entry->record_key != 0 && entry->uses != 0) {
			Cache::UseRecord(entry->record_key, entry->uses);
			entry->uses = 0;
		}
	}
	SavePipelines();
}

} // namespace Libs::Graphics::Psm
