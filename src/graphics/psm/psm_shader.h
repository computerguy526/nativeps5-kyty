#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_SHADER_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_SHADER_H_

// psmetal: SPIR-V program -> MTLFunction + reflection (background compile, disk cache).
//
//   auto* module = Psm::GetShaderModule(program->spirv, program->stage, program->id, flags);
//   if (module->state.load(std::memory_order_acquire) != ShaderState::Ready) skip the draw;
//   module->function, module->refl (psm_spirv.h: argument buffer ABI, ArgWriter)
//
// The builds run on the pool (psm_jobs.h). Compiled with -fobjc-arc.
// A build that fails without a compile error in the MSL (Metal's compiler service went away) is
// tried again up to 3 times, a second apart; the module stays Pending until then.

#include "graphics/psm/psm_cache.h"
#include "graphics/psm/psm_spirv.h"

#include <atomic>
#include <cstdint>
#include <span>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::Psm {

enum class ShaderState : uint32_t { Pending, Ready, Failed };

struct ShaderModule {
	std::atomic<ShaderState> state {ShaderState::Pending};
	uint64_t                 key = 0; // of pipelines: the record's key, or content hash + flags + converter version
	Cache::ShaderRecord      record;  // the guest shader it is (psm_cache.h); guest 0: unknown
	uint64_t                 spirv = 0;    // digest of the SPIR-V the text was made from
	Cache::TextHash          text;         // of the MSL (with a record)
	bool                     live = false; // asked for by the game (not only built ahead)
	bool                     ahead = false; // made by PrepareShaderModule
	bool                     kept  = false; // (then:) it stays in memory
	bool                     parked = false; // not in memory (ParkShaderModules) until it is asked for
	mutable std::atomic<bool> warm {false};  // its kernel is in Metal's cache on disk
	mutable std::atomic<bool> waited_out {false}; // a draw's wait for it ran out (NPS5_PSM_WAIT_ONCE)
	ShaderType              stage = ShaderType::Unknown;
	uint32_t                 flags = 0;
	ShaderReflection         refl;    // valid once Ready
	std::string              error;   // once Failed
	uint64_t                 msl_bytes = 0; // of its text, once converted (NPS5_PSM_COMPILE_GATE: pipelines are counted by it)
#ifdef __OBJC__
	id<MTLLibrary>  library  = nil;
	id<MTLFunction> function = nil;
#else
	void* library  = nullptr;
	void* function = nullptr;
#endif
};

// Once, from the device setup (psm_device). cache_dir: "" = no disk cache.
#ifdef __OBJC__
void InitShaders(id<MTLDevice> device, const std::string& cache_dir);
#endif
void ShutdownShaders(); // joins the compile threads
namespace CompileGate {
class Gate;
}
// NPS5_PSM_COMPILE_GATE (psm_compile_gate.h): the process's gate in front of Metal's compiler; null when the word is off.
CompileGate::Gate* TheCompileGate();

// missing_inputs: psm_spirv.h (part of the key). guest_hash: the guest shader's hash, for the deny
// list and the log (0: unknown).
// Never null; the module is never moved or freed. The first call for (id, flags) queues the compile
// (wait = true: compiles it, or waits for it, before returning). Any thread. spirv is copied.
ShaderModule* GetShaderModule(std::span<const uint32_t> spirv, ShaderType stage, uint64_t id,
                              uint32_t flags = ShaderFlagNone, bool wait = false,
                              uint32_t missing_inputs = 0, uint64_t guest_hash = 0, uint64_t guest_key = 0,
                              bool spare = false);
// spare: the draw does without it until it is built, when nothing more urgent is (Jobs::Need::Spare).
// guest_key: the guest shader's identity (Cache::GuestShader): with it the module's key and its
// journal record name the guest's own data only, and the text goes to the store under it. A module
// built ahead from the store is used when it was made from the same SPIR-V (id); else the SPIR-V is
// converted, and only a text that differs is compiled.

// Builds the module of a record from the store, on this thread. Null: the store has no text for it
// from this converter version, or it is denied. The module may still be Pending (a retry).
// With spirv (and its id): converted from that when the store has no text. keep: it stays in memory
// until it is asked for; the others leave it with ParkShaderModules (all of them, or `only`; the
// number that did), and are made again from the stored text and Metal's cache when they are asked for.
ShaderModule* PrepareShaderModule(const Cache::ShaderRecord& record, std::span<const uint32_t> spirv = {},
                                  uint64_t id = 0, bool keep = true);
uint32_t ParkShaderModules(const ShaderModule* only = nullptr);
// Builds a module that was asked for and not started, on this thread. False: there is none to build
// (it is being built, or done).
bool HelpShaderModule(ShaderModule* module);
// Somebody waits for it.
void RaiseShaderModule(const ShaderModule* module);
// The size of a record's stored text (0: none).
[[nodiscard]] uint64_t StoredTextBytes(const Cache::ShaderRecord& record);
// What all texts depend on besides their shaders: the converter's version and this run's switches.
[[nodiscard]] uint64_t ShaderTextAbi();
// The recompiler's identity (ProgramCodegenTag) as part of the store's key, before the prepare looks anything up: a run with
// other KYTY_* recompiler words reads and writes its own entries (psm_cache.h CodegenAbi). NPS5_PSM_STORE_CODEGEN=0: 0, the old key.
// codegen: what joins the key (psm_cache.h KeyCodegen: 0 for the store's base identity); current, base: for the log line.
void SetShaderCodegen(uint64_t codegen, uint64_t current, uint64_t base);

#ifdef __OBJC__
// NPS5_PSM_LINK=1 (default 0): a render pipeline's two functions, made again from their modules' texts so that the
// vertex function hands over only what the pixel function reads (MslLink). Nil: use the modules' own (switched off,
// nothing to gain, or a text that does not fit). Any thread; takes as long as compiling both. Neither the modules'
// keys nor the pipelines' change: the same switch holds for the whole run.
struct LinkedFunctions {
	id<MTLFunction> vertex = nil, fragment = nil;
};
LinkedFunctions LinkFunctions(const ShaderModule* vertex, const ShaderModule* fragment,
                              const uint32_t* color_formats = nullptr);
// The functions of a pipeline variant (PipelineKey::variant), linked as above. Nil: it cannot be.
LinkedFunctions VariantFunctions(const ShaderModule* vertex, const ShaderModule* fragment, uint32_t variant,
                                 const uint32_t* color_formats = nullptr);
// NPS5_PSM_ADAPT_OUTPUTS=1 (default 0): a pixel function whose [[color(n)]] outputs have a different
// numeric class than color_formats[n], rewritten with MslAdaptOutputs (psm_output_adapt.h). Nil: off,
// no mismatch, or not in the expected form.
id<MTLFunction> AdaptFragmentFunction(const ShaderModule* fragment, const uint32_t (&color_formats)[8]);
// A mesh function that Metal refused as too large, made again for this pixel function with less to hand over
// (MslFitMesh). Nil: it cannot be. Any thread; takes as long as compiling it.
id<MTLFunction> FitMeshFunction(const ShaderModule* mesh, const ShaderModule* fragment);
#endif

// Guest shaders that are never run (Failed at once): those known to hang the GPU, and
// NPS5_PSM_SHADER_DENY=<hash>[,<hash>...] (hexadecimal; "none" first: without the built-in ones).
[[nodiscard]] bool ShaderDenied(uint64_t guest_hash);

// Tests: the next `builds` library builds fail as a lost compiler connection does.
void SetShaderFaultsForTest(uint32_t builds, uint32_t retry_ms);

// Modules asked for and not built yet. A module may be built more than once (a second build to compare its text with the
// one built ahead of it), so builds can outnumber requests: never below 0 (the totals line showed 2^64 - 57).
[[nodiscard]] constexpr uint64_t PendingOf(uint64_t requested, uint64_t ready, uint64_t failed) {
	return requested - (requested < ready + failed ? requested : ready + failed);
}

struct ShaderCounters {
	uint64_t requested = 0, ready = 0, failed = 0, pending = 0, disk_hits = 0;
	uint64_t convert_ns = 0, library_ns = 0;
};
ShaderCounters GetShaderCounters();

// NPS5_PSM_OFFLINE_METAL=1|0 (default: on in a prepare run, KYTY_PIPELINE_LIST_PREPARE=1, when Xcode's Metal toolchain is
// there): a library is made from its MSL by `xcrun metal` + `metallib` into the store (store/metallib/<text>-<compiler>.metallib,
// which MakeLibrary loads before compiling from source), with the runtime's options (Metal 3.2, NPS5_PSM_MATH, preserve invariance,
// this OS's deployment target). Big modules take seconds there and minutes in the runtime compiler. Any failure: the runtime
// compile as before. Local and test machines; a player has no toolchain, so the runtime path stays.
struct OfflineMetalCounters {
	uint64_t built = 0, failed = 0, ns = 0;
};
OfflineMetalCounters GetOfflineMetalCounters();

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_SHADER_H_
