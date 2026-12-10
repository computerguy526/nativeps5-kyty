#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_PREPARE_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_PREPARE_H_

// psmetal: builds the shaders, pipelines and kernels of the journal and the list before the game
// draws them (psm_cache_run.h has the switches).

#include <cstdint>

namespace Libs::Graphics::Psm {
struct ShaderModule;
}

namespace Libs::Graphics::Psm::Cache {

// The compute package's: builds and keeps a kernel's pipeline (any thread).
using KernelBuilder = bool (*)(const ShaderModule& module);

// After Cache::Open, InitShaders and InitPipelines: starts the threads.
void StartPrepare(KernelBuilder kernel);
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
