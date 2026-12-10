#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_PREPARE_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_PREPARE_H_

// psmetal: builds the shaders, pipelines and kernels of the journal and the list before the game
// draws them (psm_cache_run.h has the switches).

#include "graphics/psm/psm_cache.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <span>

namespace Libs::Graphics::Psm {
struct ShaderModule;
}

namespace Libs::Graphics::Psm::Cache {

// The compute package's: builds and keeps a kernel's pipeline (any thread).
using KernelBuilder = bool (*)(const ShaderModule& module);

// A pipeline list: records no session of this player made, and the programs of its shaders (any
// thread; nullopt: the game's files have not that shader).
struct ListedProgram {
	std::span<const uint32_t> spirv; // never freed
	uint64_t                  id = 0, guest_key = 0;
};
struct ListInput {
	Records                                                          records;
	std::function<std::optional<ListedProgram>(const ShaderRecord&)> program;
};
using ListLoader = std::function<ListInput()>;

// After Cache::Open, InitShaders and InitPipelines: starts the threads. list (runs on one of them):
// what to build besides the journal.
void StartPrepare(KernelBuilder kernel, ListLoader list = {});
// The KYPLST1 list NPS5_PSM_LIST names, its shaders from the game's files; empty without it
// (psm_cache_translate.cpp).
[[nodiscard]] ListLoader PipelineListLoader();
// Until everything is built, or NPS5_PSM_PREPARE_WAIT_S (wait_ms < 0) / wait_ms. For the CP
// thread's first draw; never the main thread. True: done.
bool WaitPrepared(int64_t wait_ms = -1);
void StopPrepare(); // what is being built is finished, the rest is left
// done of total; running. For the card.
bool PrepareProgress(uint64_t& done, uint64_t& total);

// The "PREPARING SHADERS" card over the game's window while that runs (psm_cache_card.mm).
void StartCard();

} // namespace Libs::Graphics::Psm::Cache

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_PREPARE_H_
