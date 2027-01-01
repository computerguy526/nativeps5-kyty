#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_RUN_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_RUN_H_

// psmetal: the running game's shader/pipeline cache: opens the journal and the store (psm_cache.h),
// builds what earlier sessions used before it is drawn, records and counts what this one uses.
//
//   <cache dir>/<title>.journal   every shader and pipeline used, first-use order (keep it)
//   <cache dir>/<title>.list      records from elsewhere (other machines, converted lists); optional
//   <cache dir>/store/            compiled results, all titles'
//   NPS5_PSM_PREPARE=0            nothing is built ahead
//   NPS5_PSM_PREPARE_THREADS=<n>  (default: the performance cores - 2)
//   NPS5_PSM_PREPARE_WAIT_S=<n>   the first draw waits this long for it at most (default 60; with a list 3600)
//   NPS5_PSM_PREPARE_HOLD=<how>   how much of a list (NPS5_PSM_LIST) it waits for, while this Mac has not built
//                                 it all once: "all" (default), "scene" (the scene the game starts in; all of a
//                                 list that names none) or "none"; the rest is built beside the game, what the
//                                 scene it enters needs before the rest
//   NPS5_PSM_PREPARE_WARM_HOLD=1  the same wait in the first session after a prepare run (the list is built on this Mac,
//                                 the journal names no scene yet): seconds, from Metal's cache; default 0: none
//   NPS5_PSM_PREPARE_SCENES=a,b   these count as the scene it starts in
//   KYTY_PIPELINE_LIST_PREPARE=1  a prepare run: everything is built, then the process ends (exit code 0)
//   NPS5_PSM_DIAG_LIVE_KEYS=1     names every live build's nearest record and what differs

#include "graphics/psm/psm_cache.h"

namespace Libs::Graphics::Psm {
struct ShaderModule;
struct PipelineKey;
} // namespace Libs::Graphics::Psm

namespace Libs::Graphics::Psm::Cache {

// Once, before the shader cache starts. dir "": everything here is off. title "": "psm".
void Open(const std::string& dir, const std::string& title = {});
// Counters line, use counts, sync. Also what a normal exit calls.
void Close();
[[nodiscard]] bool   IsOpen();
[[nodiscard]] Store& GetStore();

// First uses this session. ready: it was built before it was needed.
void NoteShader(const ShaderRecord& record, bool ready);
void NoteKernel(const ShaderRecord& record, bool ready);
void NotePipeline(const PipelineRecord& record, bool ready);
enum class Failed { Shader, Pipeline, Kernel };
void NoteFailed(Failed kind);
void NoteVerified(bool same_text); // a text made again: the same / another one
// A guest program the recompiler translated for a draw or dispatch (the program cache did not have it). Counted even before
// Open: the game may ask before the cache opens.
void NoteTranslation();
void UseRecord(uint64_t key, uint64_t count);
void NoteSkipped(uint64_t draws, uint64_t wait_ns);
// Each frame (one thread): a line every 10 s, what was built while the game ran (FormatLive).
void NoteFrame(uint64_t now_ns);

[[nodiscard]] Counters GetCounters();
void                   Report(); // the counters line when it changed, and the journal's sync

// What the journal and the list held when the game started (psm_cache_prepare.mm).
[[nodiscard]] const Records& Known();
void NotePrepare(uint64_t done, uint64_t total, uint64_t ns, bool running);
// The scene the game is in ("": not known), and a file of the title's beside its journal ("": closed).
[[nodiscard]] std::string           CurrentScene();
[[nodiscard]] std::filesystem::path TitleFile(const char* ending);
[[nodiscard]] bool                  DiagLiveKeys();
void SetDescribe(DescribeFn describe); // DescribeState (psm_cache_state.h)

} // namespace Libs::Graphics::Psm::Cache

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_RUN_H_
