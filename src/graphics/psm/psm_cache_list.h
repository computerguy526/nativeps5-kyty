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

// A pixel stage of the list once more, in the form a draw of a session asked for it: the session's pipeline is in no
// list (so MatchDraws, which goes by the list's pipelines, makes no twin), and its targets are others than the
// Vulkan renderer's (a swapped channel order, integers: the forms of MatchDraws). `guest` is the session's
// GuestShader of it; keys are hashes, so the form is found by trying each written target's forms, with the
// permutation's own push data and then every one up to max_push. Adds the shader and one permutation of
// `permutation` to the list (keys and state only, as the list's own). The permutation's number; UINT32_MAX: not a
// pixel stage, its inputs are not what its key says, or no form makes the key (then the list is unchanged).
// cache_tool harvest.
uint32_t AddPixelForm(PipelineList::File& list, uint32_t permutation, uint64_t guest, uint32_t max_push = 40);

// What this renderer's own sessions learned, in the list itself (its section MetalPipelines): pipelines of
// the list's stages that the Vulkan renderer does not have, above all those of passes with more targets than
// a draw has (psm_pass.h). Written by cache_tool harvest.
//   AddLearned        they follow the list's own records. How many.
//   AddMergedPasses   records[0, listed) are the list's pipelines, the others learned: which sets of targets
//                     draws of which set were drawn in is learned from those, and every pipeline of such a
//                     set follows with the larger one. How many.
size_t AddLearned(const PipelineList::File& list, Records& records);
size_t AddMergedPasses(Records& records, size_t listed);

// Pixel stages with the mip statistics (psm_lodstats.h). A list has none, but what sessions learned names some that
// draws asked for, and so says that this title has textures which are counted. records.shaders[0, listed) are the
// list's own. All: then every pipeline with a pixel stage follows with that stage's counting one (which one a draw asks
// for depends on its textures, so a level nobody played yet may ask for any); Seen: those of the pixel stages that were
// asked for, in whatever pass and with whatever vertex stage. How many. None: nothing asks for them, they are taken out.
enum class CountingStages : uint8_t { None, Seen, All };
size_t AddCounting(Records& records, size_t listed, CountingStages which);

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
