#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_PROGRAM_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_PROGRAM_H_

// psmetal: guest shader -> SPIR-V program + this draw's resources (no Vulkan, no Metal). The
// equivalent of PipelineCache::ProgramCache, shared by draws (psm_draw) and dispatches (psm_compute):
//
//   ShaderComputeInputInfo input {...};                     // dispatch fields filled by the caller
//   ShaderParams params = PrepareProgram(cs_regs, sh_regs, input);
//   uint32_t push_cursor = 0;
//   StagePrep prep;                                         // reuse one object: keeps its capacity
//   const Program* program = GetProgram(params, input, prep, push_cursor);
//   // null: skip the dispatch (the recompiler refused it, or its tables cannot be read; logged)
//   program->info      (CompiledShaderInfo: bindings layout, buffers/images/samplers, inputs)
//   program->spirv     -> psmshader's SPIR-V -> MSL -> MTLFunction, cached in program->host
//   prep.resources     (V#/T#/S# dwords, flattened SRT, user data of this draw)

#include "graphics/host_gpu/renderer/pipeline/shaderPrecompile.h"
#include "graphics/shader/recompiler/ir/ResourceSnapshot.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/shaderCompiler.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace Libs::Graphics::Psm {

// One compiled permutation. Never moved or freed.
struct Program {
	uint64_t                                     id = 0; // content hash of the SPIR-V
	uint64_t                                     guest_key = 0; // the guest's own identity (psm_cache.h)
	ShaderType                                   stage = ShaderType::Unknown;
	ShaderRecompiler::IR::CompiledShaderInfo     info;
	ShaderRecompiler::IR::ResourceSpecialization specialization;
	std::vector<uint32_t>                        spirv;
	// The Metal side's object for this program (psmshader's ShaderModule*), filled lazily.
	mutable std::atomic<void*> host {nullptr};
	// A pixel program that samples textures: its instrumented twin (psm_lodstats.h), once a draw asked and it is translated.
	mutable std::atomic<const Program*> counting {nullptr};
	mutable std::atomic<bool>           counting_asked {false};
};

struct StagePrep {
	ShaderRecompiler::IR::ResourceSnapshot       resources;
	ShaderRecompiler::IR::ResourceSpecialization specialization;
	const Program*                               program = nullptr;
};

// This thread's resource walks do not wait for the GPU: one that meets memory the GPU still writes gives up, which
// TakeBlockedRead says once (GetProgram then returns null, and nothing is counted as missing).
void               SetQuietReads(bool quiet) noexcept;
[[nodiscard]] bool TakeBlockedRead() noexcept;

// CP thread. Also sets input.stage = {&program->info, &prep.resources} and advances push_cursor.
const Program* GetProgram(const ShaderParams& params, ShaderVertexInputInfo& input, StagePrep& prep,
                          uint32_t& push_cursor);
// counting: the twin with the mip statistics if the draw asks for it and it is translated, else null. It has the
// program's bindings and resources, and draws the same picture, so the draw goes on with the program until the twin is
// built (it is translated on the pool, when nothing more urgent is; wait: now). may_count: false, never
// (recompiler/LodStatsEarlyTests.h).
const Program* GetProgram(const ShaderParams& params, ShaderPixelInputInfo& input, StagePrep& prep,
                          uint32_t& push_cursor, bool may_count, bool wait, const Program*& counting);
const Program* GetProgram(const ShaderParams& params, ShaderComputeInputInfo& input, StagePrep& prep,
                          uint32_t& push_cursor);

// A program of a pipeline list (pipelineList.h: its stage inputs and code are in `source`),
// translated ahead of the draw that will ask for it. Any thread. Null: this build cannot use it (why).
// With the persistent program cache it is in memory only as long as the caller has it. counting: the pixel
// program's twin with the mip statistics.
std::shared_ptr<const Program> PrepareProgram(const ShaderJournal::Source& source, const ShaderJournal::Entry& entry,
                                              std::string& why, bool counting = false);

struct ProgramCounters {
	uint64_t translated = 0, permutations = 0, refused = 0, materialize_failed = 0, compile_ns = 0;
};
ProgramCounters GetProgramCounters();
// The program cache's identity (the recompiler's version and translation switches, diagnostic words left out) as a 64-bit
// digest, for the shader store's key (SetShaderCodegen); 0 without NPS5_PSM_CACHE_DIR. Opens the program cache.
uint64_t ProgramCodegenTag();
// The same digest of the identity psm.programs.bin had when this run opened it (nullopt: none): psm_cache.h StoreBaseCodegen.
std::optional<uint64_t> ProgramFileIdentityAtOpen();
// Writes the persistent program cache ($NPS5_PSM_CACHE_DIR/psm.programs.bin) now.
void FlushProgramCache();
// The same on the exits that skip the renderer's teardown (ps5audit 2026-12-20): the window close (the host ends the process
// right after it) and, with KYTY_PIPELINE_CACHE_SAVE_ON_TERM=1 (how timed runs end), SIGTERM: the program cache's own saver
// holds back during and after level loads (KYTY_SAVE_LOAD_QUIET_S, up to 180 s), so what a session translated was translated
// again at every start. KYTY_PROGRAM_CACHE_SAVE_ON_EXIT=0: neither (exitProgramFlush.h). why: for the log line.
void FlushProgramCacheForExit(const char* why);

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_PROGRAM_H_
