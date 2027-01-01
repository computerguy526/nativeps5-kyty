// psm-src: tests/psm/psm_dispcap_stub.mm
// psm-src: src/graphics/psm/psm_segptr.cpp
// psm-src: tests/psm/psm_ptrcap_stub.cpp
// psm_compute + psm_bind: a dispatch from guest registers to Metal on a real device: buffers,
// null V#s, flattened SRT, push data, GDS, the sizes table, direct, indirect and
// GPU-written indirect arguments, refused sizes. The shader is hand-written MSL in the psm binding
// ABI; the recompiler, memory and texture packages are small stand-ins.
// psm-src: src/graphics/psm/psm_sync.mm
// psm-src: src/graphics/psm/psm_bind.mm
// psm-src: src/graphics/psm/psm_bindless.mm
// psm-src: src/graphics/psm/psm_compute.mm
// psm-src: src/graphics/psm/psm_cache.cpp
// psm-src: src/graphics/psm/psm_cache_run.cpp
// psm-src: src/common/flightRec.cpp
// psm-flags: -DXXH_INLINE_ALL

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/psm/psm.h"
#include "graphics/psm/psm_bind.h"
#include "graphics/psm/psm_compute.h"
#include "graphics/psm/psm_counts.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_guard.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_merge.h"
#include "graphics/psm/psm_pass.h"
#include "graphics/psm/psm_program.h"
#include "graphics/psm/psm_sync.h"
#include "graphics/psm/psm_target.h"
#include "graphics/psm/psm_texture.h"
#include "graphics/shader/recompiler/CodegenOptions.h"
#include "graphics/shader/recompiler/ir/passes/BindingLayout.h"
#include "graphics/shader/recompiler/ir/passes/WriteRangeAnalysis.h"
#include "psm_test.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <unistd.h>
#include <vector>

namespace Guest {
uint64_t g_bias = 0;
uint64_t (*g_call_guest)(uint64_t, const uint64_t*) = nullptr;
} // namespace Guest

namespace Libs::Graphics {

namespace IR = ShaderRecompiler::IR;

namespace {
id<MTLCommandBuffer>         g_cb        = nil;
id<MTLComputeCommandEncoder> g_compute   = nil;
id<MTLBuffer>                g_memory    = nil;
id<MTLBuffer>                g_null      = nil;
id<MTLResidencySet>          g_residency = nil;
NSMutableArray*              g_keep      = nil;
constexpr uint64_t           Base        = uint64_t {1} << 32u;
constexpr uint64_t           Bytes       = uint64_t {1} << 20u;
struct Write {
	uint64_t begin, end, tick;
};
std::vector<Write> g_writes;
int                g_metadata = 0;
Psm::Program*      g_program  = nullptr;
Psm::ShaderModule* g_module   = nullptr;
IR::ResourceSnapshot g_resources;
bool                 g_has_program = true;
std::atomic<uint32_t> g_build_ms {0}; // how long a kernel takes to build
// Before the first dispatch reads it.
const int g_skip = setenv("NPS5_PSM_COMPUTE_SKIP", "1", 1);
} // namespace

// --- recompiler stand-ins -------------------------------------------------------------------------
ShaderParams PrepareProgram(const HW::ComputeShaderInfo&, const HW::ShaderRegisters&,
                            ShaderComputeInputInfo&) {
	return {};
}
namespace ShaderRecompiler {
const CodegenOptions& GetCodegenOptions() {
	static const CodegenOptions options {};
	return options;
}
ComputeLdsPlan PlanComputeLds(uint32_t dwords, uint32_t) {
	ComputeLdsPlan plan;
	plan.dwords = dwords;
	return plan;
}
namespace IR {
const DescriptorBinding* FindBinding(const BindingLayout& layout, DescriptorBindingKind kind) {
	for (const auto& binding: layout.descriptors) {
		if (binding.kind == kind) return &binding;
	}
	return nullptr;
}
void WriteRangeEvaluator::Evaluate(const WriteRangeProgram&, const WriteRangeInputs&) {}
bool WriteRangeEvaluator::Spans(const WriteRangeProgram&, uint32_t, uint64_t,
                                std::vector<WriteRangeSpan>& spans) const {
	spans = {{0, 64}};
	return true;
}
} // namespace IR
} // namespace ShaderRecompiler

namespace Prospero {
TextureNumericClass SampledTextureNumericClass(BufferFormat) {
	return TextureNumericClass::Float;
}
} // namespace Prospero

namespace Psm {

const Program* GetProgram(const ShaderParams&, ShaderComputeInputInfo& input, StagePrep& prep,
                          uint32_t&) {
	if (!g_has_program) return nullptr;
	prep.resources = g_resources;
	input.stage    = {&g_program->info, &prep.resources};
	return g_program;
}
ShaderModule* GetShaderModule(std::span<const uint32_t>, ShaderType, uint64_t, uint32_t, bool wait, uint32_t, uint64_t,
                              uint64_t, bool) {
	if (wait) usleep(g_build_ms.load() * 1000u); // (on a building thread)
	return g_module;
}
uint32_t SizedComputeBudget(uint32_t) {
	return 262144;
}
uint32_t RayNodeLimit() {
	return 0;
}
ViewUse ViewUseOf(const IR::ImageResource&) {
	return {};
}
// A 1x1 texture whose red is the T#'s first word (0: null).
uint64_t TextureStamp() noexcept { return 0; }
uint64_t TexturePlanGlobal() noexcept { return 0; }
uint64_t TexturePlanSurfaceGen(const void*) noexcept { return 0; }
uint64_t TexturePlanAddressGen(uint64_t) noexcept { return 0; }
uint64_t TexturePlanTouch(void*) { return 0; }
uint64_t TextureAddressOf(const uint32_t*) noexcept { return 0; }
TexturePlanCounts GetTexturePlanCounts() noexcept { return {}; }
void TouchTexture(void*) {}
void LogSurface(const char*, void*) {}
TextureMetaFacts TextureMetaOf(const uint32_t*, const ViewUse&) {
	return {};
}
TextureRef GetTexture(const uint32_t* words, const ViewUse&) {
	static NSMutableDictionary* made = [NSMutableDictionary new];
	id<MTLTexture>              texture = made[@(words[0])];
	if (texture == nil) {
		auto* d   = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
		                                                               width:1 height:1 mipmapped:NO];
		d.usage       = MTLTextureUsageShaderRead;
		d.storageMode = MTLStorageModeShared;
		texture       = [PsmTest::Device() newTextureWithDescriptor:d];
		const auto red = static_cast<uint8_t>(words[0]);
		[texture replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&red bytesPerRow:1];
		[g_residency addAllocation:texture];
		[g_residency commit];
		made[@(words[0])] = texture;
	}
	TextureRef ref;
	ref.texture = ref.base = texture;
	ref.resource_id        = texture.gpuResourceID._impl;
	ref.null               = words[0] == 0;
	return ref;
}
id<MTLSamplerState> GetSampler(const uint32_t*, bool) {
	return nil;
}
MTLSamplerDescriptor* SamplerDescriptor(const uint32_t*, bool) {
	return [MTLSamplerDescriptor new];
}
MTLResourceID GetSamplerId(const uint32_t*, bool) {
	return {};
}
void NoteSampled(id<MTLTexture>) {}
bool PointerStoresPending() noexcept { return false; }
bool PublishTarget(uint64_t, uint64_t) { return false; }
namespace LodStats {
bool     Enabled() noexcept { return false; }
bool     CountClamped() noexcept { return false; }
uint64_t CounterAddress() { return 0; }
} // namespace LodStats
namespace Guard {
void NoteShader(uint64_t) noexcept {}
bool MaySubmit() noexcept { return true; }
bool AwaitRecovery() noexcept { return true; }
ErrorVerdict OnError(id<MTLCommandBuffer>, const char*) { return ErrorVerdict::NotGuarded; }
bool         Injected(id<MTLCommandBuffer>) noexcept { return false; }
} // namespace Guard
namespace Records {
void BeginDispatch() noexcept {}
void NoteBuffer(uint32_t, uint64_t, uint64_t) {}
void AfterDispatch(uint64_t) {}
} // namespace Records
namespace Counts {
bool Active() noexcept { return false; }
uint32_t BeforeDispatch(uint64_t, std::span<const uint32_t>, const uint32_t*) { return UINT32_MAX; }
} // namespace Counts
namespace Fills {
bool DispatchActive() { return false; }
bool PrefillActive() { return false; }
bool StandInActive() { return false; }
void BeforeDispatch(const IR::CompiledShaderInfo&, const IR::ResourceSnapshot&, bool) {}
uint64_t Prefill(const IR::CompiledShaderInfo&, uint32_t, uint64_t) { return 0; }
bool StandIn(const IR::CompiledShaderInfo&, uint32_t, const uint32_t*, const ViewUse&, TextureRef&) { return false; }
} // namespace Fills
void NoteEndReason(EndReason) {}
void NoteGuestFlush() {}
void NoteMetadataWrite(uint64_t, uint64_t, bool, uint32_t) {
	g_metadata++;
}
void NoteMemoryWritten(uint64_t, uint64_t) {}
uint32_t NoteProvenFill(uint64_t, uint64_t, uint32_t) { return 0; }
uint32_t NoteMetadataCopy(uint64_t, uint64_t, uint64_t, uint32_t) { return 0; }
uint64_t MemoryNoteEpoch() { return 1; }
uint64_t MemoryNoteChanges() { return 0; }
void NoteSmallFill(uint64_t, uint64_t, uint32_t) {}
bool ConsumeSurfaceFill(uint64_t, uint64_t, uint32_t) {
	return false;
}
bool IsMetadataRange(uint64_t, uint64_t) {
	return false;
}
bool HtileExpandOn() {
	return false;
}
uint32_t ExpandHtileBeforeUse(uint64_t, uint64_t) {
	return 0;
}

void Unsupported(const char* what) {
	std::fprintf(stderr, "unsupported: %s\n", what);
}
void FatalGpu(const char* why, int) {
	std::fprintf(stderr, "FAIL fatal: %s\n", why);
	std::_Exit(3);
}
Counters& GetCounters() noexcept {
	static Counters counters;
	return counters;
}
id<MTLDevice> Device() noexcept {
	return PsmTest::Device();
}
bool CommandBufferOpen() noexcept {
	return g_cb != nil;
}
bool PassTimesWanted() noexcept {
	return false;
}
void NoteDispatch(const char*) {}
void EndDispatch() {}
bool DumpBusy() {
	return false;
}
void DumpKernelImage(id<MTLTexture>, uint64_t) {}
bool DumpArmed() { return false; }
void DumpReadImage(id<MTLTexture>, uint64_t, uint32_t) {}
id<MTLCommandBuffer> CommandBuffer() {
	if (g_cb == nil) g_cb = [PsmTest::Queue() commandBuffer];
	return g_cb;
}
id<MTLComputeCommandEncoder> OpenComputeEncoder() noexcept { return g_compute; }
void EndEncoders() {
	if (g_compute != nil) {
		Merge::FlushRun("encoder end");
		Sync::OnComputeEncoderEnd(g_compute);
		[g_compute endEncoding];
		g_compute = nil;
	}
}
id<MTLComputeCommandEncoder> ComputeEncoder() {
	Merge::OnComputeEncoderAsked();
	if (g_compute == nil) {
		g_compute = [CommandBuffer() computeCommandEncoder];
		Sync::OnComputeEncoderBegin(g_compute);
	}
	return g_compute;
}
id<MTLBlitCommandEncoder> BlitEncoder() {
	std::_Exit(4);
}
uint64_t Commit(const char*) {
	if (g_cb == nil) return 0;
	EndEncoders();
	const auto tick = Sync::OnCommit(g_cb);
	[g_cb commit];
	g_cb = nil;
	return tick;
}

namespace Memory {
void AddResident(id<MTLAllocation> a, ResidencyClass) {
	[g_residency addAllocation:a];
	[g_residency commit];
}
void RemoveResident(id<MTLAllocation>) {}
// psm_bindless_publish (resident-first): AddResident above commits at once, so the set is never dirty.
bool ResidencyDirty() noexcept {
	return false;
}
void CommitNewResidents() {}
bool IsMapped(uint64_t address, uint64_t size) noexcept {
	return address >= Base && size <= Bytes && address - Base <= Bytes - size;
}
uint64_t MappedSpan(uint64_t address, uint64_t size) noexcept {
	return address >= Base && address < Base + Bytes ? std::min(size, Base + Bytes - address) : 0;
}
void LogGuestWrite(const char*, uint64_t, uint64_t) {}
bool NoteCpuWrite(uint64_t, uint64_t) noexcept {
	return false;
}
void NoteWriterForLog(uint64_t) noexcept {}
bool Read(uint64_t address, void* out, uint64_t size) {
	if (!IsMapped(address, size)) return false;
	std::memcpy(out, static_cast<uint8_t*>(g_memory.contents) + (address - Base), size);
	return true;
}
BufferRef Resolve(uint64_t address, uint64_t size, Access) {
	if (address < Base || address >= Base + Bytes) return {};
	const auto offset = address - Base;
	return {g_memory, offset, g_memory.gpuAddress + offset, std::min(size, Bytes - offset)};
}
BufferRef ResolveOrdered(uint64_t address, uint64_t size, Access access) {
	return Resolve(address, size, access);
}
void MarkGpuWrittenAnywhere() {}
BufferRef Null() {
	return {g_null, 0, g_null.gpuAddress, 65536};
}
id<MTLBuffer> BdaPageTable() {
	return g_null;
}
id<MTLBuffer> BdaFaultBuffer() {
	return g_null;
}
uint64_t MapGeneration() noexcept {
	return 1;
}
uint64_t FlipCount() noexcept {
	return 0;
}
Heaps::Walker& HeapWalker() noexcept {
	static Heaps::Walker walker;
	return walker;
}
uint32_t BackPointer(uint64_t, uint64_t) {
	return 0;
}
UploadRef Alloc(uint64_t size, uint64_t) {
	id<MTLBuffer> b = [PsmTest::Device() newBufferWithLength:size options:MTLResourceStorageModeShared];
	[g_keep addObject:b];
	AddResident(b, ResidencyClass::Static);
	return {b, 0, b.gpuAddress, b.contents};
}
UploadRef Upload(const void* data, uint64_t size, uint64_t align) {
	auto ref = Alloc(size, align);
	std::memcpy(ref.cpu, data, size);
	return ref;
}
void MarkGpuWritten(uint64_t address, uint64_t size) {
	g_writes.push_back({address, address + size, Sync::CurrentTick()});
}
uint64_t GpuWriteTick(uint64_t address, uint64_t size) noexcept {
	uint64_t tick = 0;
	for (const auto& w: g_writes) {
		if (w.begin < address + size && address < w.end && w.tick > Sync::KnownGpuTick()) {
			tick = std::max(tick, w.tick);
		}
	}
	return tick;
}
bool IsGpuWritten(uint64_t address, uint64_t size) noexcept {
	return GpuWriteTick(address, size) != 0;
}
int  WriteNoteOnce() noexcept { return 0; }
bool ResolveLaps() noexcept { return false; }
uint64_t BeginWriteNote() noexcept { return 1; }
bool VersionsReadSince(uint64_t, uint64_t, uint64_t) noexcept { return true; }
void CountResolve(ResolveCount, uint64_t) noexcept {}
} // namespace Memory
} // namespace Psm
} // namespace Libs::Graphics

using namespace Libs::Graphics;
using namespace Libs::Graphics::Psm;

namespace {

HW::Context g_context;
HW::Shader  g_shaders;

uint32_t* Word(uint64_t offset) {
	return reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(g_memory.contents) + offset);
}

ShaderRecompiler::IR::DescriptorValue VSharp(uint64_t address, uint32_t bytes) {
	ShaderRecompiler::IR::DescriptorValue v;
	v.dword_count = 4;
	v.dwords[0]   = static_cast<uint32_t>(address);
	v.dwords[1]   = static_cast<uint32_t>(address >> 32u) & 0xffffu; // stride 0
	v.dwords[2]   = bytes;
	return v;
}

// dst[i] = src[i] + push[0] + srt[1], i < 64; GDS[0..1] = the byte sizes the shader sees.
NSString* const g_source =
    @"#include <metal_stdlib>\nusing namespace metal;\n"
     "struct Args { device uint* src; device uint* dst; constant uint* srt; device uint* gds;\n"
     "              constant uint* sizes; };\n"
     "kernel void main0(constant Args& a [[buffer(0)]], constant uint* push [[buffer(1)]],\n"
     "                  uint i [[thread_position_in_grid]]) {\n"
     "  uint s = (push[2] & 255u) / 4u, d = ((push[2] >> 8u) & 255u) / 4u;\n"
     "  if (i * 4u + 4u <= a.sizes[0]) a.dst[i + d] = a.src[i + s] + push[0] + a.srt[1];\n"
     "  if (i == 0) { a.gds[0] = a.sizes[0]; a.gds[1] = a.sizes[1]; a.gds[2] += 1u; }\n"
     "}\n";

bool Start() {
	if (PsmTest::Device() == nil) return false;
	if (g_memory != nil) {
		g_writes.clear();
		return true;
	}
	g_keep      = [NSMutableArray new];
	g_residency = [PsmTest::Device() newResidencySetWithDescriptor:[MTLResidencySetDescriptor new]
	                                                         error:nil];
	[PsmTest::Queue() addResidencySet:g_residency];
	g_memory = [PsmTest::Device() newBufferWithLength:Bytes options:MTLResourceStorageModeShared];
	g_null   = [PsmTest::Device() newBufferWithLength:65536 options:MTLResourceStorageModeShared];
	Memory::AddResident(g_memory, Memory::ResidencyClass::Static);
	Memory::AddResident(g_null, Memory::ResidencyClass::Static);
	Guest::g_bias = reinterpret_cast<uint64_t>(g_memory.contents) - Base;
	Sync::Initialize();

	g_module         = new ShaderModule;
	g_module->stage  = ShaderType::Compute;
	g_module->library  = PsmTest::Library(g_source);
	g_module->function = [g_module->library newFunctionWithName:@"main0"];
	auto& refl         = g_module->refl;
	using Kind         = IR::DescriptorBindingKind;
	refl.bindings      = {{Kind::Buffers, SlotClass::Buffer, 0, 2},
	                      {Kind::FlattenedSrt, SlotClass::Buffer, 2, 1},
	                      {Kind::Gds, SlotClass::Buffer, 3, 1}};
	refl.slot_count    = 5;
	refl.sizes_slot    = 4;
	refl.uses_push     = true;
	refl.workgroup[0]  = 64;
	g_module->state    = ShaderState::Ready;

	g_program              = new Program;
	g_program->stage       = ShaderType::Compute;
	auto& info             = g_program->info;
	info.stage             = ShaderType::Compute;
	info.shader_hash       = 0x1234;
	info.user_data_count   = 4;
	info.info.buffers.resize(2);
	info.info.buffers[0].read    = true;
	info.info.buffers[1].written = true;
	info.bindings.push_data_start_dword = 0;
	info.bindings.user_data_registers   = {2, 3};
	info.bindings.memory_offset_dword   = 2;
	info.bindings.memory_offset_count   = 2;
	info.bindings.descriptors = {{Kind::Buffers, {0, 1}}, {Kind::FlattenedSrt, {}}, {Kind::Gds, {}}};

	HW::ComputeShaderInfo cs;
	cs.cs_regs.data_addr    = 0x1000;
	cs.cs_regs.num_thread_x = 64;
	cs.cs_regs.num_thread_y = 1;
	cs.cs_regs.num_thread_z = 1;
	g_shaders.SetCsShader(cs.cs_regs);
	return true;
}

void Reset(uint64_t src, uint64_t dst, uint32_t bytes) {
	std::memset(g_memory.contents, 0, 65536);
	for (uint32_t i = 0; i < 64; i++) *Word(src + i * 4u) = 1000u + i;
	g_resources               = {};
	g_resources.buffers       = {VSharp(Base + src, bytes), VSharp(Base + dst, bytes)};
	g_resources.user_data     = {7, 8, 100, 9}; // push[0] = user_data[2]
	g_resources.flattened_srt = {5, 10};
	uint32_t zero = 0;
	std::memcpy(Sync::GdsData() + 8, &zero, 4);
}

uint32_t Runs() {
	uint32_t runs = 0;
	Sync::ReadGds(&runs, 2, 1);
	return runs;
}

Compute::DispatchArgs Direct(uint32_t x) {
	Compute::DispatchArgs args;
	args.groups[0] = x;
	return args;
}

} // namespace

PSM_TEST(direct_dispatch_binds_everything) {
	if (!Start()) return;
	Reset(1024, 4096, 256);
	Compute::Dispatch(g_context, g_shaders, Direct(1));
	PSM_CHECK(Sync::GpuWritePending(Base + 4096, 4));
	Sync::WaitIdle();
	for (uint32_t i = 0; i < 64; i++) PSM_EQ(*Word(4096 + i * 4u), 1110u + i);
	uint32_t gds[3] = {};
	Sync::ReadGds(gds, 0, 3);
	PSM_EQ(gds[0], 256u); // sizes the shader bounds-checks with
	PSM_EQ(gds[1], 256u);
	PSM_EQ(gds[2], 1u);
}

PSM_TEST(num_records_bounds_the_shader) {
	if (!Start()) return;
	Reset(1024, 4096, 64);
	Compute::Dispatch(g_context, g_shaders, Direct(1));
	Sync::WaitIdle();
	PSM_EQ(*Word(4096 + 60), 1110u + 15u);
	PSM_EQ(*Word(4096 + 64), 0u); // past NUM_RECORDS
}

PSM_TEST(null_buffers_are_harmless) {
	if (!Start()) return;
	Reset(1024, 4096, 256);
	g_resources.buffers[0] = VSharp(0, 0);
	g_resources.buffers[1] = VSharp(uint64_t {3} << 40u, 4096); // not mapped
	Compute::Dispatch(g_context, g_shaders, Direct(1));
	Sync::WaitIdle();
	PSM_EQ(*Word(4096), 0u);
	PSM_EQ(Runs(), 1u);
	PSM_CHECK(GetBindStats().null_buffers >= 2);
}

// Set 1 (psm_bindless): the heap's words of the flattened SRT, the image array, T#s that change
// between two dispatches of one command buffer.
PSM_TEST(bindless_images) {
	if (!Start()) return;
	::setenv("NPS5_PSM_BINDLESS", "1", 1);
	Reset(1024, 4096, 256);
	ShaderModule module;
	module.stage   = ShaderType::Compute;
	module.library = PsmTest::Library(
	    @"#include <metal_stdlib>\nusing namespace metal;\n"
	     "struct Args { device uint* src; device uint* dst; constant uint* srt; };\n"
	     "struct Slot { texture2d<float> t; };\n"
	     "kernel void main0(constant Args& a [[buffer(0)]], const device Slot* images [[buffer(6)]],\n"
	     "                  const device uint* translation [[buffer(10)]],\n"
	     "                  device uint* feedback [[buffer(11)]], uint i [[thread_position_in_grid]]) {\n"
	     "  uint index = i < a.srt[3] ? a.srt[2] + i : 0u;\n"
	     "  uint raw = translation[index];\n"
	     "  a.dst[i] = 256u + uint(images[raw == ~0u ? 2u : raw].t.read(uint2(0)).x * 255.0 + 0.5);\n"
	     "}\n");
	module.function = [module.library newFunctionWithName:@"main0"];
	using Kind      = IR::DescriptorBindingKind;
	module.refl.bindings      = {{Kind::Buffers, SlotClass::Buffer, 0, 2}, {Kind::FlattenedSrt, SlotClass::Buffer, 2, 1}};
	module.refl.slot_count    = 3;
	module.refl.uses_bindless = true;
	module.refl.workgroup[0]  = 64;
	module.state = ShaderState::Ready;
	Program program;
	program.stage                         = ShaderType::Compute;
	program.info                          = g_program->info;
	program.info.shader_hash              = 0x1235;
	program.info.bindings.descriptors     = {{Kind::Buffers, {0, 1}}, {Kind::FlattenedSrt, {}}};
	program.info.info.images.resize(1);
	program.info.info.images[0].dimension = ShaderRecompiler::Decoder::ImageDimension::Dim2D;
	program.info.info.images[0].bindless  = true;
	auto* const old_program = std::exchange(g_program, &program);
	auto* const old_module  = std::exchange(g_module, &module);
	for (uint32_t i = 0; i < 8; i++) { // T#s: a 2D texture (Type 9) at address i + 1
		*Word(8192 + i * 32u)      = i + 1;
		*Word(8192 + i * 32u + 4)  = 56u << 20u;
		*Word(8192 + i * 32u + 12) = 9u << 28u;
	}
	g_resources.flattened_srt  = {5, 10, 0, 0};
	g_resources.bindless_heaps = {{.base = Base + 8192, .size = 256, .image = 0, .mapping_offset = 2}};
	Compute::Dispatch(g_context, g_shaders, Direct(1));
	*Word(8192 + 2 * 32u)  = 77;
	g_resources.buffers[1] = VSharp(Base + 12288, 256);
	Compute::Dispatch(g_context, g_shaders, Direct(1));
	Sync::WaitIdle();
	for (uint32_t i = 0; i < 64; i++) {
		const uint32_t want = i < 8 ? i + 1 : 0;
		PSM_EQ(*Word(4096 + i * 4u), 256u + want);
		PSM_EQ(*Word(12288 + i * 4u), 256u + (i == 2 ? 77u : want));
	}
	PSM_EQ(g_resources.flattened_srt[3], 0u); // the snapshot itself is not touched
	g_program = old_program;
	g_module  = old_module;
}

// psm_upscale's hook: what it takes is not recorded, what it leaves is.
PSM_TEST(a_hooked_dispatch_is_left_out) {
	if (!Start()) return;
	static uint32_t asked = 0;
	for (const bool take: {true, false}) {
		Reset(1024, 4096, 64);
		asked = 0;
		Compute::SetDispatchHook(take ? Compute::DispatchHook([](const IR::CompiledShaderInfo&, const IR::ResourceSnapshot& r) {
			asked += r.buffers.empty() ? 0 : 1;
			return true;
		})
		                              : Compute::DispatchHook([](const IR::CompiledShaderInfo&, const IR::ResourceSnapshot&) {
			                                asked++;
			                                return false;
		                                }));
		Compute::Dispatch(g_context, g_shaders, Direct(1));
		Sync::WaitIdle();
		PSM_EQ(asked, 1u);
		PSM_EQ(*Word(4096 + 60), take ? 0u : 1110u + 15u);
	}
	Compute::SetDispatchHook(nullptr);
}

PSM_TEST(thread_dimensions_round_up) {
	if (!Start()) return;
	Reset(1024, 4096, 256);
	auto args = Direct(33); // threads: one group of 64
	args.groups[1] = args.groups[2] = 1;
	args.mode = 1u << 5u;
	Compute::Dispatch(g_context, g_shaders, args);
	Sync::WaitIdle();
	PSM_EQ(*Word(4096 + 4), 1111u);
}

PSM_TEST(indirect_dispatch_reads_its_arguments) {
	if (!Start()) return;
	Reset(1024, 4096, 256);
	const uint64_t at = 32768;
	for (int i = 0; i < 3; i++) *Word(at + static_cast<uint64_t>(i) * 4u) = 1;
	Compute::DispatchArgs args;
	args.indirect = Base + at;
	Compute::Dispatch(g_context, g_shaders, args); // known on the CPU
	Sync::WaitIdle();
	PSM_EQ(Runs(), 1u);
	// Written by the GPU in this tick: read by the GPU, in order.
	Reset(1024, 4096, 256);
	(void)CommandBuffer();
	Sync::NoteGpuRead(Base + at, 12);
	Sync::FillBuffer(Base + at, 12, 1, false);
	PSM_CHECK(Sync::GpuWritePending(Base + at, 12));
	Compute::Dispatch(g_context, g_shaders, args);
	Sync::WaitIdle();
	PSM_EQ(Runs(), 1u);
	PSM_EQ(*Word(4096), 1110u);
}

PSM_TEST(absurd_dispatches_do_not_run) {
	if (!Start()) return;
	Reset(1024, 4096, 256);
	const auto before = Compute::GetStats();
	Compute::Dispatch(g_context, g_shaders, Direct(100000000));
	auto after = Compute::GetStats();
	PSM_EQ(after.refused - before.refused, uint64_t {1});
	Compute::Dispatch(g_context, g_shaders, Direct(0));
	after = Compute::GetStats();
	PSM_EQ(after.skipped_zero - before.skipped_zero, uint64_t {1});
	// The same from the GPU: the guard kernel turns it into nothing.
	const uint64_t at = 32768;
	(void)CommandBuffer();
	Sync::NoteGpuRead(Base + at, 12);
	Sync::FillBuffer(Base + at, 12, 0x7fffffffu, false);
	Compute::DispatchArgs args;
	args.indirect = Base + at;
	Compute::Dispatch(g_context, g_shaders, args);
	Sync::WaitIdle();
	PSM_EQ(Runs(), 0u);
	PSM_EQ(Sync::GetStats().cb_errors, uint64_t {0});
	PSM_EQ(Compute::GetStats().gpu_refused - before.gpu_refused, uint64_t {1}); // and it is counted (totals line)
	// Just over KosmicKrisp's 4,194,304 groups in one axis, and over it in all three together: nothing either.
	const uint32_t over[2][3] = {{4194305u, 1, 1}, {2048, 2049, 1}};
	for (const auto& o: over) {
		(void)CommandBuffer();
		Sync::NoteGpuRead(Base + at, 12);
		for (int i = 0; i < 3; i++) Sync::FillBuffer(Base + at + static_cast<uint64_t>(i) * 4u, 4, o[i], false);
		Compute::Dispatch(g_context, g_shaders, args);
		Sync::WaitIdle();
		PSM_EQ(Runs(), 0u);
	}
	PSM_EQ(Compute::GetStats().gpu_refused - before.gpu_refused, uint64_t {3});
}

// The ceiling: no looser than KosmicKrisp's clamp of 4,194,304 groups, whatever the group size; the old limits
// (2^23 an axis, 2^28 threads) allowed twice as many groups of 8 threads, and groups of 1.
PSM_TEST(dispatch_ceiling_is_kosmickrisps) {
	const auto ok = [](uint32_t x, uint32_t y, uint32_t z, uint64_t tpg) {
		const uint32_t g[3] = {x, y, z};
		return Compute::DispatchPlausible(g, tpg, Compute::DefaultMaxGroups, Compute::DefaultMaxTotalGroups,
		                                  Compute::DefaultMaxThreads);
	};
	PSM_CHECK(ok(4194304, 1, 1, 8) && ok(130560, 1, 1, 64) && ok(2048, 2048, 1, 8));
	PSM_CHECK(!ok(4194305, 1, 1, 1));       // over in an axis (the old limit allowed 2^23)
	PSM_CHECK(!ok(2048, 2049, 1, 8));       // over together, each axis fine, 33.6 M threads (old: allowed)
	PSM_CHECK(!ok(1, 1, 4194305, 64));
	PSM_CHECK(!ok(100000000, 1, 1, 64));
	PSM_CHECK(!ok(0xffffffffu, 0xffffffffu, 1, 64)); // (the product does not wrap)
	PSM_CHECK(!ok(65536, 65536, 1, 1));
	PSM_CHECK(!ok(4096, 1024, 1024, 1));
}

PSM_TEST(missing_program_skips) {
	if (!Start()) return;
	Reset(1024, 4096, 256);
	g_has_program = false;
	Compute::Dispatch(g_context, g_shaders, Direct(1));
	g_has_program = true;
	Sync::WaitIdle();
	PSM_EQ(Runs(), 0u);
	PSM_CHECK(Compute::GetStats().no_program >= 1);
}

namespace {
// A program of its own: its kernel is not built yet.
void NewProgram() {
	auto* program  = new Program;
	program->stage = ShaderType::Compute;
	program->info  = g_program->info;
	g_program      = program;
}
void NextFrame() { GetCounters().presents.fetch_add(1); }
} // namespace

// A kernel is built on another thread; what it writes cannot be told to be replaceable: it waits.
PSM_TEST(a_dispatch_waits_for_its_kernel) {
	if (!Start()) return;
	Reset(1024, 4096, 256);
	NewProgram();
	g_build_ms        = 120;
	const auto before = Compute::GetStats();
	Compute::Dispatch(g_context, g_shaders, Direct(1));
	g_build_ms       = 0;
	const auto after = Compute::GetStats();
	PSM_EQ(after.dispatches - before.dispatches, uint64_t {1});
	PSM_EQ(after.left_out - before.left_out, uint64_t {0});
	PSM_CHECK(after.wait_ns - before.wait_ns >= 100'000'000u && after.wait_ns - before.wait_ns < 5'000'000'000u);
	Compute::Dispatch(g_context, g_shaders, Direct(1)); // built now
	PSM_EQ(Compute::GetStats().wait_ns, after.wait_ns);
	Sync::WaitIdle();
	PSM_EQ(Runs(), 2u);
	PSM_EQ(*Word(4096), 1110u);
}

// With NPS5_PSM_COMPUTE_SKIP=1: a kernel that only writes a large picture which is made every frame is
// left out of the frame; the same kernel waits when the picture is new, small, or a draw's target too.
PSM_TEST(a_picture_of_every_frame_goes_without_its_dispatch) {
	if (!Start()) return;
	auto* const real_module = g_module;
	auto* const real        = g_program;
	g_module                = new ShaderModule;
	g_module->stage         = ShaderType::Compute;
	g_module->key           = 77;
	g_module->library       = PsmTest::Library(@"#include <metal_stdlib>\nkernel void main0() {}\n");
	g_module->function      = [g_module->library newFunctionWithName:@"main0"];
	g_module->state         = ShaderState::Ready;
	const auto picture      = [&](uint32_t address, uint32_t width, uint32_t height) {
		ShaderRecompiler::IR::DescriptorValue t;
		t.dword_count         = 8;
		t.dwords[0]           = address;
		t.dwords[1]           = ((width - 1u) & 3u) << 30u;
		t.dwords[2]           = ((width - 1u) >> 2u) | ((height - 1u) << 14u);
		g_resources           = {};
		g_resources.user_data = {0, 0, 0, 0};
		g_resources.images    = {t};
	};
	const auto program = [&] {
		auto* p                = new Program;
		p->stage               = ShaderType::Compute;
		p->info.stage          = ShaderType::Compute;
		p->info.shader_hash    = 0x5678;
		p->info.info.images.resize(1);
		p->info.info.images[0].written = true;
		g_program              = p;
	};
	const auto frames = [&](uint32_t n) { // of an earlier kernel that makes the picture
		program();
		for (uint32_t i = 0; i < n; i++) {
			NextFrame();
			Compute::Dispatch(g_context, g_shaders, Direct(1));
		}
	};
	// What a dispatch with a kernel that takes 150 ms does: 0 it runs (waiting), 1 it is left out.
	const auto slow = [&]() -> uint64_t {
		program();
		g_build_ms        = 150;
		const auto before = Compute::GetStats();
		const auto begin  = std::chrono::steady_clock::now();
		Compute::Dispatch(g_context, g_shaders, Direct(1));
		const auto took  = std::chrono::steady_clock::now() - begin;
		const auto after = Compute::GetStats();
		g_build_ms       = 0;
		PSM_EQ(after.left_out - before.left_out + after.dispatches - before.dispatches, uint64_t {1});
		if (after.left_out != before.left_out) PSM_CHECK(took < std::chrono::milliseconds(100)); // (its 6 ms)
		else PSM_CHECK(took >= std::chrono::milliseconds(140));
		return after.left_out - before.left_out;
	};
	picture(0x1000, 1920, 1080);
	NextFrame();
	PSM_EQ(slow(), uint64_t {0}); // a new picture
	frames(3);
	NextFrame();
	PSM_EQ(slow(), uint64_t {1}); // made in each of the last frames
	for (int i = 0; i < 3; i++) { // and in the next ones, until the kernel is there
		NextFrame();
		Compute::Dispatch(g_context, g_shaders, Direct(1));
	}
	PSM_CHECK(Compute::GetStats().left_out >= 2);
	usleep(400'000);
	const auto ran = Compute::GetStats().dispatches;
	NextFrame();
	Compute::Dispatch(g_context, g_shaders, Direct(1));
	PSM_EQ(Compute::GetStats().dispatches - ran, uint64_t {1});
	picture(0x2000, 1920, 1080);
	frames(4);
	Compute::NoteDrawTarget(uint64_t {0x2000} << 8u); // a draw renders there too
	NextFrame();
	PSM_EQ(slow(), uint64_t {0});
	picture(0x3000, 640, 360);
	frames(4);
	NextFrame();
	PSM_EQ(slow(), uint64_t {0}); // a small one: a lookup table, a probe
	picture(0x4000, 1920, 1080);
	frames(4);
	NextFrame();
	NextFrame();
	PSM_EQ(slow(), uint64_t {0}); // not every frame
	Sync::WaitIdle();
	g_module  = real_module;
	g_program = real;
}

PSM_TEST(dispatches_in_order_see_each_other) {
	if (!Start()) return;
	Reset(1024, 4096, 256);
	Compute::Dispatch(g_context, g_shaders, Direct(1)); // 4096 = src + 110
	g_resources.buffers[0] = VSharp(Base + 4096, 256);
	g_resources.buffers[1] = VSharp(Base + 8192, 256);
	Compute::Dispatch(g_context, g_shaders, Direct(1)); // 8192 = 4096 + 110
	Sync::WaitIdle();
	for (uint32_t i = 0; i < 64; i++) PSM_EQ(*Word(8192 + i * 4u), 1220u + i);
}

// meshnow K5: a kernel expected at start and built only at its first use afterwards counts as a lazy build; one built at
// start (before MarkBuiltinsReady) or not expected does not, nor does a lookup of one already built.
PSM_TEST(lookup_after_init_compiles_nothing) {
	if (PsmTest::Device() == nil) return;
	NSString* const src = @"#include <metal_stdlib>\nusing namespace metal;\n"
	                       "kernel void k5_a(device uint* d [[buffer(0)]]) { d[0] = 1u; }\n"
	                       "kernel void k5_b(device uint* d [[buffer(0)]]) { d[0] = 2u; }\n"
	                       "kernel void k5_c(device uint* d [[buffer(0)]]) { d[0] = 3u; }\n";
	const auto before = Psm::Compute::LazyBuiltinBuilds();
	Psm::Compute::ExpectBuiltin("k5_a");
	Psm::Compute::ExpectBuiltin("k5_b");
	PSM_CHECK(Psm::Compute::BuiltinPipeline("k5_a", src, @"k5_a") != nil); // at start
	Psm::Compute::MarkBuiltinsReady();
	PSM_CHECK(Psm::Compute::BuiltinPipeline("k5_a", src, @"k5_a") != nil); // cached: nothing compiled
	PSM_EQ(Psm::Compute::LazyBuiltinBuilds(), before);
	PSM_CHECK(Psm::Compute::BuiltinPipeline("k5_c", src, @"k5_c") != nil); // not expected at start
	PSM_EQ(Psm::Compute::LazyBuiltinBuilds(), before);
	PSM_CHECK(Psm::Compute::BuiltinPipeline("k5_b", src, @"k5_b") != nil); // control: expected, left for its first use
	PSM_EQ(Psm::Compute::LazyBuiltinBuilds(), before + 1);
}

PSM_TEST_MAIN()
