#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_PREPARE_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_PREPARE_H_

// psmetal: builds the shaders, pipelines and kernels of the journal and the list before the game
// draws them (psm_cache_run.h has the switches).

#include "graphics/progressEta.h"
#include "graphics/psm/psm_cache.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics::Psm {
struct ShaderModule;
}

namespace Libs::Graphics::Psm::Cache {

// The compute package's: builds and keeps a kernel's pipeline (any thread).
using KernelBuilder = bool (*)(const ShaderModule& module);

// A pipeline list: records no session of this player made, and the programs of its shaders (any
// thread; nullopt: the game's files have not that shader).
struct ListedProgram {
	std::span<const uint32_t>   spirv;
	uint64_t                    id = 0, guest_key = 0;
	std::shared_ptr<const void> owner; // of spirv (null: it is never freed)
	uint32_t                    variant = 0; // the form it is asked for in, besides the record's (Variant bits)
};
inline constexpr const char* NotNeeded = "not needed"; // ListInput::why of a shader that no draw can ask for: no failure
struct ListInput {
	Records                                                          records;
	std::function<std::optional<ListedProgram>(const ShaderRecord&)> program;
	std::function<std::string(const ShaderRecord&)>                  why; // program gave nothing
	std::vector<std::string>                                         left_out; // entries that made no record
	size_t own = 0; // the list's own pipelines, which come first (then what sessions learned: tools)
	size_t pending = 0; // shaders whose code this player's store has not yet: the list is not all built then
	std::unordered_set<uint64_t> spare; // pixel stages (record keys) that draws do without until they are built: the
	                                    // first draw does not wait for them and their pipelines
};
using ListLoader = std::function<ListInput()>;

// "[psm] cache: prepare time: ..." : where a prepare's time went, added up over all its threads (so it can be more than the
// wall time; each step's wall time on its thread, waits inside it included), and how many builds ran at once while the
// game's first draw waited (held; 0: it did not) and beside the game (the pool's own count).
struct PrepareTimes {
	uint32_t held = 0, beside = 0;
	uint64_t wall_ns = 0, translate_ns = 0, convert_ns = 0, library_ns = 0, pipeline_ns = 0, kernel_ns = 0;
	uint32_t start = 0, learned = 0, final_threads = 0; // the prepare's thread count: first, what this Mac had learned (0: nothing), and where the adapting ended
};
[[nodiscard]] inline std::string FormatPrepareTimes(const PrepareTimes& t) {
	const auto sec  = [](uint64_t ns) { return static_cast<double>(ns) / 1e9; };
	char       line[460];
	std::snprintf(line, sizeof(line),
	              "[psm] cache: prepare time: %.1f s, builds at once %u while held (start %u, learned %u, final %u), %u beside the game; added up: "
	              "list programs %.1f s, MSL %.1f s, Metal libraries %.1f s, render pipelines %.1f s, kernels %.1f s",
	              sec(t.wall_ns), t.held, t.start, t.learned, t.final_threads, t.beside, sec(t.translate_ns), sec(t.convert_ns), sec(t.library_ns), sec(t.pipeline_ns),
	              sec(t.kernel_ns));
	return line;
}

// After Cache::Open, InitShaders and InitPipelines: the journal's records are built on the pool
// (psm_jobs.h) and stay in memory. list (on a thread of its own): what is built behind them, its
// kernels first and by `warm`; none of that stays in memory. As long as this Mac has not built all of
// it once, the first draw waits for a part of it too (NPS5_PSM_PREPARE_HOLD).
//
// guest (psm_guest_code.h; its loader is called here, before anything is queued): the guest programs an earlier session
// translated, kept in the cache folder. A shader whose text is not stored for this build's words is translated again from
// its guest code (guest code -> SPIR-V -> MSL -> library), so that a prepare run builds a new codegen variant before any
// game run. In a prepare run (KYTY_PIPELINE_LIST_PREPARE=1) it comes first for every shader, so a stored text made from the
// SPIR-V of other codegen words is not taken for the variant's.
void StartPrepare(KernelBuilder kernel, ListLoader list = {}, KernelBuilder warm = nullptr, ListLoader guest = {});
// The KYPLST1 list NPS5_PSM_LIST names (1: this title's, psm_settings.h ListPath), its shaders from the
// game's files; empty without it (psm_cache_translate.cpp).
[[nodiscard]] ListLoader PipelineListLoader();
// Until the journal's records of the scene the game starts in are built (NPS5_PSM_PREPARE_ALL=1, or a first start with a
// list: all of the journal's), or NPS5_PSM_PREPARE_WAIT_S (wait_ms < 0) / wait_ms. For the CP thread's first
// draw; never the main thread. True: done.
bool WaitPrepared(int64_t wait_ms = -1);
bool WaitListed(int64_t wait_ms); // everything, the list's too (tools, tests)
// Each frame: what the scene the game has entered needs of the list is built before the rest of it.
void FollowScene();
void StopPrepare(); // what is being built is finished, the rest is left
[[nodiscard]] bool PrepareStopped();
// When WaitPrepared gave up (its limit; CACurrentMediaTime in ms), 0: it did not. For the card.
[[nodiscard]] uint64_t PrepareGaveUpMs();
// Any number that changes when the prepare or a build makes progress of any kind (the stall supervisor's "work").
[[nodiscard]] uint64_t PrepareProgressSignature();
// The prepare is holding the game's first draw (its card is up): the stall supervisor reads the prepare's progress then, not the labels.
[[nodiscard]] bool PrepareHoldsGame();
// Whether everything the prepare will build is counted (the list is read and queued): until then a total is not the total and
// the card shows no percent.
[[nodiscard]] bool PrepareTotalKnown();
// done of total of what WaitPrepared waits for; running. For the card.
bool PrepareProgress(uint64_t& done, uint64_t& total);
// The same by kind (shaders, pipelines, kernels), for the card's bar and the time left: what the first draw waits for, and
// everything that is queued (running: something is still built).
bool PrepareWork(ProgressEta::Work& first, ProgressEta::Work& all);

// What a second start on this Mac finds on disk (said once a prepare is done): our cache folder and Metal's own cache of
// this app, which keeps every library and pipeline built (a warm prepare of a whole list takes seconds). Metal's is
// <user cache folder>/<bundle id>/com.apple.metal; empty: not known (no bundle id). Bytes of all files under a folder, 0: none.
[[nodiscard]] std::filesystem::path MetalCacheFolder(const std::string& user_cache, const std::string& bundle);
[[nodiscard]] uint64_t              FolderBytes(const std::filesystem::path& folder);

// The card over the game's window (psm_cache_card.mm): "PREPARING SHADERS" while that runs,
// "COMPILING SHADERS" while the game waits for builds.
void StartCard();

} // namespace Libs::Graphics::Psm::Cache

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_PREPARE_H_
