#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_SPIRV_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_SPIRV_H_

// psmetal: Kyty's SPIR-V -> MSL text + reflection (SPIRV-Cross; no Metal objects here).
// The binding ABI of the generated MSL (work/psmetal/SHADER_ABI.md), the same for every stage:
//
//   [[buffer(0)]]  the stage's argument buffer: ShaderReflection::slot_count 8-byte slots. A slot
//                  holds a buffer's GPU address (MTLBuffer.gpuAddress + offset), a texture's or a
//                  sampler's gpuResourceID. Fill it with ArgWriter (below). Resources are reached
//                  through it, so they must be resident (residency set / useResource).
//   [[buffer(1)]]  Kyty's 128-byte push constants (IR::PushData), when uses_push.
//   [[buffer(6..14)]] bindless set 1 (uses_bindless): its binding b at 6 + b; psm_bindless.h.
//   [[buffer(30-b)]] fixed-function vertex buffer b (attribute index = SPIR-V location).
//
// Nothing is flipped: position is as Vulkan has it (y down, depth 0..w), unless a flag asks.

#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/psm/psm_feedback_early.h"
#include "graphics/shader/shader.h"

#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace Libs::Graphics::Psm {

inline constexpr uint32_t ArgsBufferIndex     = 0;
inline constexpr uint32_t PushBufferIndex     = 1;
inline constexpr uint32_t BindlessBufferIndex = 6; // + the binding of set 1
inline constexpr uint32_t VertexBufferTop     = 30; // vertex buffer b -> [[buffer(30 - b)]]
inline constexpr uint32_t PushConstantBytes   = 128;

// Variant flags: part of the module key.
enum ShaderFlags : uint32_t {
	ShaderFlagNone = 0,
	// dx_clip_space = false (OpenGL clip space): z = (z + w) / 2 at the end of the vertex shader.
	ShaderFlagFixupClipSpace = 1u << 0u,
	// position.y = -position.y.
	ShaderFlagFlipY = 1u << 1u,
	// No per-dword bounds checks: OpArrayLength reads as "everything fits" (no sizes table either).
	ShaderFlagUnchecked = 1u << 2u,
	// Vertex, no attributes: PS5 RECTLIST drawn as a triangle list of 6 vertices per rectangle:
	// vertex_id v -> guest vertices 3*(v/6) + 0..2, the 4th corner is made from them.
	ShaderFlagRectList = 1u << 3u,
	// (NPS5_PSM_HELPER_CALLS=1, no bit of NPS5_PSM_SHADER_OPT) In a text of at least HelperCallMinBytes, the helpers the recompiler calls from
	// many places (get_bda_pointer, the indirect_* buffer loads, bvh_node_test) are called, not inlined (MslCallHelpers): Metal's
	// compiler takes minutes on software-RT kernels of 600k SPIR-V words with ~1,200-1,600 inlined copies.
	ShaderFlagHelperCalls = 1u << 4u,
	// Pixel (NPS5_PSM_DROP_DEPTH_EXPORT=1, chosen per draw): the depth export is left out (MslDropDepthExport: a local nothing reads),
	// for a pass without a depth target. On the guest's GPU a Z export with no depth buffer goes nowhere; Metal refuses such a
	// pipeline ("depthAttachmentPixelFormat is not valid and shader writes to depth") and the draw is lost.
	ShaderFlagNoDepthExport = 1u << 5u,
	// Compute (KYTY_DISPATCH_MERGE, psm_merge.h; never from NPS5_PSM_SHADER_OPT): [[buffer(0)]] is a table of {argument block,
	// push constants} pointers, one entry per thread group; group g runs with entry g, and its gl_WorkGroupID reads 0 (a
	// run of single-group dispatches as one dispatch). Refused for kernels that read the grid or take a loop budget.
	ShaderFlagMergedGroups = 1u << 6u,
	// Pixel (NPS5_PSM_FEEDBACK_EARLY=1, every pixel module; psm_feedback_early.h): a program whose only memory writes are the
	// bindless feedback, with no discard and no depth / sample-mask export, declares [[early_fragment_tests]] (Metal otherwise
	// tests depth after a memory-writing fragment function: no early-Z, no hidden-surface removal).
	ShaderFlagFeedbackEarly = 1u << 7u,
	// GPU time (on by default: GetShaderModule adds them, NPS5_PSM_SHADER_OPT=<mask of 1, 2, 4>):
	// V_CVT_PKRTZ_F16_F32's integer emulation -> the hardware's half conversion (to nearest, so up
	// to 1 ulp off; saturated at 65504 as the guest's).
	ShaderFlagFastHalf = 1u << 8u,
	// Reads of a shader that writes no buffer, at a dword index provably below 2^14: no bounds check.
	ShaderFlagNearUnchecked = 1u << 9u,
	// A shader that writes no buffer reads its buffers in the constant address space.
	ShaderFlagConstantReads = 1u << 10u,
	// The same for a shader whose only buffer writes are our own feedback (a missing page of the guest
	// pointer table, mip statistics): everything else, guest pointers included, is constant.
	ShaderFlagConstantSplit = 1u << 11u,
	// The loop budget is spent in a loop's own exit test where it has one (else at its top).
	ShaderFlagLoopExit = 1u << 12u,
	// Uncontracted maths only in the functions that ask for it (the entry point is free when none of
	// its operations is NoContraction); a wide multiply is inlined.
	ShaderFlagLocalExact = 1u << 13u,
	// The flush of a denormal operand: one float comparison instead of two integer operations, and
	// none before exp2 (2^x is 1 for all of them). The GPU does not flush by itself.
	ShaderFlagShortFlush = 1u << 14u,
	// Reads off one guest pointer in a row: one look-up of the page table for the first and the last
	// byte instead of one per dword.
	ShaderFlagPageGroups = 1u << 15u,
	// Metal's fast sin and cos instead of the precise ones. The same bits for angles up to 2^17 (every
	// f32 tried, tests/psm/psm_maths_test.mm); precise:: only adds the exact reduction of larger
	// ones, about 50 instructions each. The guest's are defined up to 2^11.
	ShaderFlagFastTrig  = 1u << 16u,
	// Metal's fast sqrt (up to 2 units in the last place off) and rsqrt: the same bits by itself, but
	// the compiler combines it with what is around it, which moves the last bit of some normals.
	ShaderFlagFastRoots = 1u << 17u,
	// Each outermost loop of the entry point starts with a budget of its own. One budget handed from
	// loop to loop makes everything behind a loop conditional: the compiler then keeps loops that run
	// once, and branches, that it removes otherwise.
	ShaderFlagLoopReset = 1u << 18u,
	// The ray tracing node test is a function that is called, not a copy at every place.
	ShaderFlagNodeCall = 1u << 19u,
	// Vertex shaders: a bounds-checked read of a dword loads either that dword or the buffer's first one, and then
	// selects: no branch around each load, so the compiler can move the loads to where they are used.
	ShaderFlagSelectReads = 1u << 20u,
	// Vertex shaders: bounds-checked reads of two to four dwords in a row are one load (bone matrices);
	// the dwords outside the buffer are left out of it. Best with ShaderFlagSelectReads.
	ShaderFlagVectorReads = 1u << 21u,
	// Ray kernels (no bit of NPS5_PSM_SHADER_OPT): SetRayNodeLimit's budget instead of the recompiler's.
	ShaderFlagRayLimit = 1u << 22u,
	// Wave operations run in all lanes of their block (NPS5_PSM_WAVE_ALL): each is a statement of its own. Without
	// it one that only an && or a ?: uses runs in the lanes where the condition holds.
	ShaderFlagWaveAll = 1u << 23u,
	// Compute: the loop budget depends on the program's loops: iterations = 2^29 words / the words of its largest loop
	// (between 4,096 and the 262,144 of the shared budget), so that what a thread may spend has a worst case that does
	// not grow with the program. Real inputs have to stay below it (NPS5_PSM_LOOP_COUNT=1; tests/psm/val/cs_ab.mm --budget).
	ShaderFlagSizedBudget = 1u << 24u,
	// A compare-and-swap's retry loop has 1,024 retries of its own per execution, not the shared budget.
	ShaderFlagSwapCap = 1u << 25u,
	// Compute: the loop budget is also capped per dispatch, from a constant the dispatch hands in ([[buffer(5)]], a uint4
	// whose .w is the most loop iterations one thread may run, PsmDispatchBudget in psm_compute.h): work / (threads x words
	// of the largest loop). ShaderReflection::loop_words says the program takes it. Not with ShaderFlagLoopReset.
	ShaderFlagDispatchBudget = 1u << 26u,
	// Compute (no bit of NPS5_PSM_SHADER_OPT: NPS5_PSM_LOOP_COUNT, a diagnostic): each thread says at its end whether it used up
	// its loop budget, and the most iterations of all of them are kept (psm_loops.h), in the uint4 at [[buffer(2)]]. Not with
	// ShaderFlagLoopReset, where a budget is none of the thread's.
	ShaderFlagLoopCount = 1u << 27u,
	// (NPS5_PSM_SHADER_OPT bit 1048576; keel-gmem A2, off until tests/psm/val/ptr_ab.mm has measured it.) get_bda_pointer first
	// tests the affine guest -> GPU segments of the page table buffer's tail (psm_segptr.h), then the table.
	ShaderFlagSegmentPtr = 1u << 28u,
	// Compute (no bit of NPS5_PSM_SHADER_OPT: NPS5_PSM_PAGE_GROUPS=verify, a diagnostic, with NPS5_PSM_LOOP_COUNT=1): the reads keep
	// their own look-ups (the values are those without groups) and each one is compared with what ShaderFlagPageGroups would
	// have read; a difference sets bit 31 of the kernel's loop count slot word 3, and each thread that compared adds 1 to its
	// low bits (psm_loops.h: Slot::pages). Without the loop count (no loop, or no NPS5_PSM_LOOP_COUNT) the reads stay ungrouped.
	ShaderFlagPageVerify = 1u << 29u,
	// Compute (NPS5_PSM_PAGE_GROUPS=strict, with NPS5_PSM_LOOP_COUNT=1): ShaderFlagPageGroups only in kernels that have a loop budget and only
	// in the reads the verify form compares (behind the budget's line); every other kernel and read keeps its own look-ups.
	ShaderFlagPageStrict = 1u << 30u,
	// Pixel (NPS5_PSM_FEEDBACK_DROP=1, every pixel module; psm_feedback_early.h DropFeedback): the bindless feedback stores are
	// taken out of programs whose other writes allow it (the host resolves every key of every non-runtime heap instead), so
	// Metal tests depth early (also around discard) and hidden-surface removal works again.
	ShaderFlagFeedbackDrop = 1u << 31u,
};
// Pixel (NPS5_PSM_FEEDBACK_EARLY=2, chosen per draw: psm_early_census.h TakesKillEarly): a program with a discard whose only memory
// writes are the bindless feedback declares [[early_fragment_tests]] (psm_feedback_early.h KillEarlyOk). All 32 bits are taken, so it
// shares ShaderFlagMergedGroups' bit, which only compute kernels may carry (a pixel stage never asks for merged groups).
inline constexpr uint32_t ShaderFlagKillEarly = ShaderFlagMergedGroups;
// Compute (NPS5_PSM_VECTOR_ROWS=1, every compute module; MslVectorRows). Shares ShaderFlagFeedbackEarly's bit, which only pixel
// stages may carry.
inline constexpr uint32_t ShaderFlagVectorRows = ShaderFlagFeedbackEarly;
// Compute (NPS5_PSM_BDA_FAST=1, every compute module; MslBdaFast; changes only texts with ShaderFlagHelperCalls' called helper).
// Shares ShaderFlagNoDepthExport's bit, which only pixel stages may carry.
inline constexpr uint32_t ShaderFlagBdaFast = ShaderFlagNoDepthExport;
inline constexpr uint32_t DispatchBudgetBufferIndex = 5;
inline constexpr uint32_t LoopCountBufferIndex      = 2;
// NPS5_PSM_BOUNDS=1: every bound on a kernel's loops, whatever NPS5_PSM_SHADER_OPT says (its bits 65536, 131072 and 262144):
// no loop of a kernel can keep the GPU busy for long. Off until a run of each title with NPS5_PSM_LOOP_COUNT=1 has shown that
// no thread of it ever runs out (psm_loops.h).
inline constexpr bool     BoundsDefault    = false;
inline constexpr uint32_t ShaderFlagBounds = ShaderFlagSizedBudget | ShaderFlagSwapCap | ShaderFlagDispatchBudget;
// NPS5_PSM_WAVE_ALL's default.
inline constexpr bool WaveAllDefault = true;
// NPS5_PSM_SHADER_OPT's bits are these flags shifted down: 1 = ShaderFlagFastHalf and so on.
inline constexpr uint32_t ShaderOptShift   = 8;
inline constexpr uint32_t ShaderOptMask    = 0x173fffu; // (bits 14 and 15 are flags that are no options)
inline constexpr uint32_t ShaderOptDefault = 7;

enum class SlotClass : uint8_t { Buffer, Texture, StorageTexture, Sampler };

// One of Kyty's descriptor bindings (BindingLayout::descriptors, in no particular order): element i
// (the i-th of DescriptorBinding::resources; 0 for single buffers) is argument slot `slot + i`.
struct SlotBinding {
	ShaderRecompiler::IR::DescriptorBindingKind kind =
	    ShaderRecompiler::IR::DescriptorBindingKind::Buffers;
	SlotClass cls   = SlotClass::Buffer;
	uint16_t  slot  = 0;
	uint16_t  count = 0;
};

enum class OutputType : uint8_t { None, Float, Uint, Sint };

struct ShaderReflection {
	ShaderType               stage = ShaderType::Unknown;
	std::vector<SlotBinding> bindings;
	uint16_t                 slot_count = 0;  // 8-byte slots (sizes_slot included)
	int16_t                  sizes_slot = -1; // >= 0: holds the GPU address of a uint32_t[slot_count]
	                                          // table, entry s = byte size of the buffer in slot s
	bool       uses_push      = false;
	bool       uses_bindless  = false;
	bool       uses_bda       = false; // reads the BDA page table (binding BdaPagetable)
	uint32_t   loop_words     = 0;     // compute, ShaderFlagDispatchBudget: words of the largest loop; != 0: buffer 5 is read
	bool       writes_memory  = false; // stores/atomics to buffers or storage textures
	bool       early_tests    = false; // pixel: [[early_fragment_tests]]
	bool       writes_depth   = false;
	bool       has_discard    = false;
	uint32_t   workgroup[3]   = {1, 1, 1}; // compute, mesh: threads per threadgroup
	uint32_t   attributes     = 0;         // vertex: mask of stage_in attribute locations
	OutputType attribute_type[32] {};      // vertex: component type of each attribute
	OutputType color_type[8] {};           // pixel: [[color(n)]] type
	uint32_t   input_locations  = 0;       // pixel: mask of [[user(locnN)]] read
	uint32_t   output_locations = 0;       // vertex, mesh: mask of [[user(locnN)]] written
	bool       dual_source   = false;
	uint32_t   mesh_vertices = 0, mesh_primitives = 0;

	[[nodiscard]] const SlotBinding* Find(ShaderRecompiler::IR::DescriptorBindingKind kind) const {
		for (const auto& b: bindings) {
			if (b.kind == kind) return &b;
		}
		return nullptr;
	}
	// Bytes of the stage's argument block: the slots, then the sizes table.
	[[nodiscard]] uint32_t ArgBytes() const {
		return slot_count * 8u + (sizes_slot >= 0 ? (slot_count * 4u + 7u) / 8u * 8u : 0u);
	}
};

// Fills one stage's argument block: ArgBytes() bytes of CPU-visible memory (8-byte aligned; use 16),
// bound at [[buffer(0)]]. `gpu` = the block's own GPU address. Write every slot: unset slots are 0
// (a null texture reads 0, a null buffer faults), so bind a zero page for null V#s.
struct ArgWriter {
	uint64_t* slots = nullptr;
	uint32_t* sizes = nullptr;

	ArgWriter(const ShaderReflection& r, void* cpu, uint64_t gpu) {
		slots = static_cast<uint64_t*>(cpu);
		std::memset(cpu, 0, r.ArgBytes());
		if (r.sizes_slot >= 0) {
			sizes               = reinterpret_cast<uint32_t*>(slots + r.slot_count);
			slots[r.sizes_slot] = gpu + r.slot_count * 8u;
		}
	}
	void Buffer(uint32_t slot, uint64_t address, uint64_t bytes) {
		slots[slot] = address;
		if (sizes != nullptr) sizes[slot] = bytes > 0xfffffffcu ? 0xfffffffcu : uint32_t(bytes);
	}
	// Texture or sampler: id.gpuResourceID (MTLResourceID is 8 bytes).
	template <typename ResourceId>
	void Resource(uint32_t slot, ResourceId id) {
		static_assert(sizeof(ResourceId) == 8);
		std::memcpy(&slots[slot], &id, 8);
	}
};

// Bumped when the generated MSL or the reflection changes (part of every cache key).
inline constexpr uint32_t SpirvConverterVersion = 8;
// The version of the texts made with the options that are off by default: a change to one of those
// raises this one, and what is stored for the default options stays valid.
inline constexpr uint32_t SpirvOptionsVersion = 11;
constexpr uint32_t ConverterVersion(uint32_t flags) {
	return (flags >> ShaderOptShift & ShaderOptMask & ~7u) != 0 ? SpirvOptionsVersion : SpirvConverterVersion;
}

// (What is stored under a key stays found only as long as this is as it is.)
constexpr uint64_t MixKey(uint64_t h, uint64_t v) {
	h ^= v + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
	h = (h ^ (h >> 30u)) * 0xbf58476d1ce4e5b9ull;
	h = (h ^ (h >> 27u)) * 0x94d049bb133111ebull;
	return h ^ (h >> 31u);
}
// ShaderFlagSizedBudget's words: 2^29, or NPS5_PSM_SIZED_BUDGET_WORDS (for tests: how much margin real inputs have). Read once.
[[nodiscard]] uint32_t SizedBudgetWords();
// What a text depends on besides the guest shader and its SPIR-V: the converter and the options. graphics_budget, ray_nodes and
// sized_words are those of this run; the last two count only for the texts that have them in it.
constexpr uint64_t TextKey(uint32_t flags, uint32_t graphics_budget, uint32_t ray_nodes, uint32_t sized_words) {
	auto key = MixKey(MixKey(ConverterVersion(flags), flags), graphics_budget);
	if ((flags & ShaderFlagRayLimit) != 0) key = MixKey(key, ray_nodes);
	if ((flags & ShaderFlagSizedBudget) != 0) key = MixKey(key, sized_words);
	return key;
}

struct MslResult {
	bool             ok = false;
	std::string      msl; // entry point "main0"
	std::string      error;
	ShaderReflection refl;
};

// Thread-safe. flags: ShaderFlags. missing_inputs (pixel): mask of input locations the vertex
// function does not write (Metal refuses such a pipeline): they read as zero.
// NPS5_PSM_FEEDBACK_EARLY: pixel texts converted with verdict v so far (psm_feedback_early.h; for tests and logs).
[[nodiscard]] uint32_t FeedbackEarlyCount(FeedbackEarly::Verdict v);
// NPS5_PSM_FEEDBACK_DROP: pixel texts converted with the flag so far, and how many of them had their feedback taken out.
[[nodiscard]] uint32_t FeedbackDropCount(bool dropped);
// NPS5_PSM_FEEDBACK_EARLY=2: pixel texts converted with ShaderFlagKillEarly so far; added: those that got early tests.
[[nodiscard]] uint32_t KillEarlyCount(bool added);
MslResult SpirvToMsl(std::span<const uint32_t> spirv, ShaderType stage, uint32_t flags,
                     uint32_t missing_inputs = 0);

// The text is the one of ShaderFlagWaveAll that these flags ask for. One without wave operations is both.
[[nodiscard]] bool MslFits(const std::string& msl, uint32_t flags);

// Loop iterations a vertex or pixel shader invocation may run (0: the default, 4096).
void SetGraphicsLoopBudget(uint32_t iterations);
// The hierarchy nodes one ray of a kernel may test (ShaderFlagRayLimit); then every loop of it is left. The
// recompiler's own budget (KYTY_RT_NODE_BUDGET, 8192) bounds a kernel over an invalid hierarchy to seconds.
// 0: the recompiler's.
void                   SetRayNodeLimit(uint32_t nodes);
[[nodiscard]] uint32_t RayNodeLimit();

// A step of SpirvToMsl (tests): a new budget in front of every outermost loop of the entry point.
// Returns the loops found.
uint32_t MslResetLoopBudget(std::string& msl, uint32_t total);

// ShaderFlagSizedBudget's budget of a kernel whose largest loop has so many words (ShaderReflection::loop_words).
[[nodiscard]] uint32_t SizedComputeBudget(uint32_t loop_words);

// A step of SpirvToMsl (tests): ShaderFlagLoopCount. False: not the expected form, the text stays. uncounted: the
// compare-and-swap loops with a cap of their own outside of the entry point, whose end is not seen.
// page_verify: also counts the threads that compared grouped page look-ups (MslGroupPages(msl, true) before it).
bool MslLoopCount(std::string& msl, uint32_t* uncounted = nullptr, bool page_verify = false);

// A step of SpirvToMsl (tests): bounds-checked dword reads without a branch. Returns the reads.
uint32_t MslSelectReads(std::string& msl);
// The same for reads of neighbouring dwords: one load for two to four of them. Returns the loads.
uint32_t MslVectorReads(std::string& msl);
// Compute (ShaderFlagVectorRows, NPS5_PSM_VECTOR_ROWS=1): runs of two to four bounds-checked dword reads of one descriptor buffer at
// (X + 4k) + c, k = 0.. (the recompiler's buffer_load_dwordx2..x4 and s_buffer_load shapes) become one vector load when the whole
// row is inside the buffer and its byte address does not wrap; otherwise the original reads run (exact on every input, no
// read outside the buffer). Returns the rows. 0: no such row, or a volatile buffer in the text (the text stays).
uint32_t MslVectorRows(std::string& msl);
// Compute (ShaderFlagBdaFast, NPS5_PSM_BDA_FAST=1): in a text whose get_bda_pointer is a called function (ShaderFlagHelperCalls),
// the look-up that finds its page becomes inline and only a missing page (fault bit + 0) calls the original, renamed
// psm_bda_miss. Exact: a hit returns what the original returns. False: no such helper, or not the recompiler's form.
bool MslBdaFast(std::string& msl);

// A step of SpirvToMsl (tests): three or more reads in a row off one guest pointer look the page table
// up once or twice (the first and the last read's page), as far as no read may be skipped in between.
// The same pages are asked for, so the same ones are noted as missing. Returns the groups found.
// verify (ShaderFlagPageVerify, needs MslLoopCount(msl, .., true) after it): the reads stay as they are and are compared.
// behind_budget (also implied by verify; ShaderFlagPageStrict): only reads behind the entry point's psm_budget line are grouped.
uint32_t MslGroupPages(std::string& msl, bool verify = false, bool behind_budget = false);

// The text steps of SpirvToMsl (tests). Both return false when the text has not the expected form.
bool MslDropInputs(std::string& msl, uint32_t missing_inputs);
bool MslRectList(std::string& msl);
// ShaderFlagNodeCall: a ray kernel's node test (bvh_node_test, emitted always inline) becomes a function that is called. True: there
// was one. (Its kernels compile in 11-12 s instead of 18-20 s.)
bool MslCallNodeTest(std::string& msl);
// ShaderFlagHelperCalls: in a text of at least min_bytes, every always-inline helper named get_bda_pointer, psm_ptr_table, bvh_node_test
// or indirect_* becomes a function that is called (noinline). Returns how many changed (0: a smaller text, or none there).
inline constexpr size_t HelperCallMinBytes = size_t {1} << 20u; // 1 MiB of MSL (the RT kernels: 2.9-3.4 MB; ordinary kernels < 200 KB)
uint32_t MslCallHelpers(std::string& msl, size_t min_bytes);
// ShaderFlagNoDepthExport: the out struct's gl_FragDepth [[depth(..)]] goes, its writes go to a local. True: there was one.
bool MslDropDepthExport(std::string& msl);

// The texts of a pipeline's vertex and pixel function, rewritten so that the vertex function hands over only the
// components the pixel function reads, packed into as few parameters as they need (inputs interpolated in the same
// way share one). Every export is a float4 otherwise: Metal leaves out parameters nobody reads, but not components,
// and a triangle that reaches the screen pays for each (M6: 8 x float4 1.54 ms a million, 8 x float2 1.00, 4 x float4
// 0.87). What each input holds does not change. False: nothing to gain, or not the expected form; the texts stay.
struct LinkStats {
	uint32_t slots_before = 0, slots_after = 0, components_before = 0, components_after = 0;
};
bool MslLink(std::string& vertex, std::string& pixel, LinkStats* stats = nullptr);

// NPS5_PSM_SEEN (psm_seen.h). Both return false, and leave the texts, when those have not the expected form.
// The texts of a pipeline that draws depth alone (what else its pixel function puts out has no target), rewritten so that each pixel gets
// the number of the triangle it shows, in colour slot 7: the instance's entry of a table at [[buffer(5)]] + the
// triangle's number in its instance. Not for a pixel function that discards behind early tests: what it discards has
// its depth.
bool MslWriteIds(std::string& vertex, std::string& pixel);
// A vertex function whose instance is the number at [[buffer(5)]], for a draw of one instance (base instance 0).
bool MslOneInstance(std::string& vertex);

// NPS5_PSM_SPLIT_IN_PASS (psm_draw.mm): a pixel function's outputs `a` and `b` change places. False: it has no output b,
// or blends with two sources; the text stays.
bool MslSwapOutputs(std::string& pixel, uint32_t a, uint32_t b);

// A mesh function that puts out, or keeps in threadgroup memory, more than Metal's 32 KiB, rewritten for a pixel
// function that reads these locations (a mask): outputs it does not read are left out, and what a primitive hands
// over from its vertices is made at the end from those. What the pixel function gets is the same. False: there is
// nothing of that kind, or it is not in the expected form; the text stays.
bool MslFitMesh(std::string& msl, uint32_t pixel_inputs);

// A mesh function's clip distances: the per-vertex block member of the text SPIRV-Cross makes has the vertex array's
// dimension in front of the distance count ("[[clip_distance]] [32][1]", which Metal refuses) and is never copied
// into the vertex. It becomes "[1]" (the distances of one vertex) and the copy is added. False: no such member, or
// not in the expected form; the text stays.
bool MslMeshClipDistance(std::string& msl);

// NPS5_PSM_MESH_ENTRY_SIZES (default off): a mesh entry hands the size tables of its storage buffers
// (`spvDescriptorSet0_buffersBufferSize`, a view's `buffers_u16BufferSize`) to the functions it calls, but SPIRV-Cross
// declares them only in compute, vertex and pixel entries. `sizes`: (name, slot in spvBufferSizeConstants). Each name
// that main0's body uses as a word, and that is neither a parameter of main0 nor declared in it, is declared at the
// top of the body. Returns how many were added (0: the text stays).
bool     MeshEntrySizesOn();
uint32_t MslDeclareEntrySizes(std::string& msl, std::span<const std::pair<std::string, uint32_t>> sizes);

// Reflection as bytes for the disk cache.
std::vector<uint8_t> EncodeReflection(const ShaderReflection& refl);
bool                 DecodeReflection(std::span<const uint8_t> bytes, ShaderReflection& refl);

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_SPIRV_H_
