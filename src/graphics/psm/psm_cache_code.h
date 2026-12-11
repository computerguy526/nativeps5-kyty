#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_CODE_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_CODE_H_

// psm: the code of a pipeline list's shaders that is in none of the game's files as such, but in its packed
// shader library (UE5). On a player's first start the runtime has the game's own decoder unpack the library,
// before the game runs (KytyGpuApi.h guest_ready), and what the list names goes into the player's code store:
// host_gpu/renderer/pipeline/ue5CodeWarm.h has the words (KYTY_PIPELINE_LIST_CODE_STORE, KYTY_UE5_*) and the
// work, shared with the Vulkan renderer.

#include "graphics/host_gpu/renderer/pipeline/pipelineList.h"

#include <array>
#include <cstdint>
#include <functional>

namespace Libs::Graphics::Psm::Cache {

// A list is going to be loaded: the game's start waits until FetchListCode or ListCodeDecided says what it
// lacks. (Nothing without the words, or a runtime that can unpack nothing.)
void ExpectListCode();
// The list's loader, with what PipelineList::Resolve gets: has the code it lacks fetched, and returns when the
// store has it. False: it lacks none, or nobody can fetch it. stopped: the preparing is given up.
bool FetchListCode(const PipelineList::File& list, const std::array<uint32_t, 3>& sizes, PipelineList::ReadCodeFn read,
                   const std::function<bool()>& stopped);
void ListCodeDecided(); // nothing is fetched (any more): the game may start

// The game is loaded and has not started (never: it has, and nobody said so).
void GuestReady(bool never);

} // namespace Libs::Graphics::Psm::Cache

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_CODE_H_
