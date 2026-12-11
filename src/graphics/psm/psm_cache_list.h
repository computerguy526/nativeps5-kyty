#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_LIST_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_LIST_H_

// psmetal: the Vulkan renderer's pipeline lists (KYPLST1, pipelineList.h) as records of this
// renderer's journal (psm_cache.h). The front end is the same, so the guest identities are; the
// Vulkan state becomes a Metal pipeline key. No game needed.

#include "graphics/host_gpu/renderer/pipeline/pipelineList.h"
#include "graphics/psm/psm_cache.h"
#include "graphics/psm/psm_pipeline.h"

#include <string>
#include <vector>

namespace Libs::Graphics::Psm::Cache {

struct ListStats {
	uint64_t permutations = 0, shaders = 0;    // of the list; records made
	uint64_t pipelines = 0, converted = 0;     // of the list; records made (equal ones fall together)
	uint64_t merged = 0;                       // equal to another once converted
	uint64_t unresolved = 0, bad_state = 0, unknown_format = 0;
	uint64_t rect_lists = 0;                   // pipelines with the generated tessellation pair
	std::vector<std::string> left_out;         // a line for each entry that makes no record, and why
};

// Before FromPipelineList: the list's pipelines as this renderer's draws name their stages. It keeps
// the colour targets that the Vulkan renderer has in images of blue before red in red before blue
// (psm_format.h), so their pixel stages write them swapped; pixel stages write integers to integer
// targets; and the push data of its mesh draws is a word shorter. Adds the shaders and permutations
// that needs.
struct MatchStats {
	uint32_t shaders = 0, permutations = 0, pipelines = 0; // added, added, changed
};
MatchStats MatchDraws(PipelineList::File& list, PipelineList::Resolved& resolved);

// Appends the list's records to `out`, the list's order kept.
void FromPipelineList(const PipelineList::File& list, Records& out, ListStats& stats);

// The Metal key (shader keys 0 / 1: without / with a pixel stage) of a Vulkan pipeline's recorded
// words. False: they do not parse (bad), or a format has no Metal equivalent (unknown).
enum class StateResult { Ok, Bad, UnknownFormat };
[[nodiscard]] StateResult StateFromVulkan(std::span<const uint32_t> words, uint32_t snapshot_words, PipelineKey& out);

// VkFormat -> MTLPixelFormat of a colour target / MTLVertexFormat; 0: none.
[[nodiscard]] uint32_t ColorFormatOf(uint32_t vk_format);
[[nodiscard]] uint32_t VertexFormatOf(uint32_t vk_format);
[[nodiscard]] uint8_t  BlendFactorOf(uint32_t vk_factor);

} // namespace Libs::Graphics::Psm::Cache

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_CACHE_LIST_H_
