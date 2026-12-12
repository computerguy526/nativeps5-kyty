#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_FOLIAGE_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_FOLIAGE_H_

// psmetal: the foliage lever (host_gpu/renderer/foliageLever.h) on psm's draws: what the Vulkan
// pipeline cache does with it. The table, the keys, the scene and the recompiler's half are the
// shared code; KYTY_FOLIAGE_FILE / _START mean what they mean there. Off without a file, but for the
// titles whose plants stand still by default (psm_plants.h). A pipeline list gets the launch state;
// with KYTY_FOLIAGE_PREWARM=1 also the states the keys switch to (0: neither).

#include "graphics/host_gpu/renderer/foliageLever.h"
#include "graphics/host_gpu/renderer/pipeline/foliageListExpand.h"
#include "graphics/psm/psm_foliage_counts.h"
#include "graphics/shader/shader.h"
#include "graphics/shader/shaderCompiler.h"
#include "graphics/shader/shaderVertexAliases.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>

namespace Libs::Graphics::Psm {

static_assert(FoliageCounts::kOpNoStore == FoliageLever::kOpNoStore && FoliageCounts::kOpAlias == FoliageLever::kOpAlias);

// One effect into a vertex program's input info, and so into its static key (none: cleared).
inline void ApplyFoliageEffect(ShaderVertexInputInfo& info, const FoliageLever::Effect& effect) {
	info.cb_pin_count = effect.pins.count;
	info.cb_pin_value = effect.pins.count != 0 ? effect.pins.value : 0u;
	info.wind_ops     = effect.ops;
	info.wind_alias_count =
	    (effect.ops & FoliageLever::kOpAlias) != 0 ? effect.alias.count : 0u;
	for (uint32_t i = 0; i < 4; i++) {
		info.cb_pin_offsets[i] =
		    i < effect.pins.count ? static_cast<uint16_t>(effect.pins.offset[i]) : uint16_t {0};
		const bool alias       = i < info.wind_alias_count;
		info.wind_alias_dst[i] = alias ? effect.alias.dst[i] : uint8_t {0};
		info.wind_alias_src[i] = alias ? effect.alias.src[i] : uint8_t {0};
	}
}

// A draw's vertex program, before its program is looked up (pixel: 0 without a pixel program).
// Mesh and tessellation programs are never touched.
inline void ApplyFoliage(ShaderVertexInputInfo& info, uint64_t vertex, uint64_t pixel) {
	if (!FoliageLever::Active()) [[likely]] {
		return;
	}
	if (info.logical_stage != ShaderType::Vertex) {
		static const bool count_other = [] {
			const char* w = std::getenv("NPS5_PSM_FOLIAGE_STAGES");
			return w != nullptr && *w == '1';
		}();
		if (count_other) { // NPS5_PSM_FOLIAGE_STAGES=1: are listed programs drawn as mesh programs?
			const auto e = FoliageLever::ForDraw(vertex, pixel, pixel != 0);
			if (e.Any()) FoliageCounts::The().NoteOtherStage(e.ops);
		}
		return;
	}
	const auto effect = FoliageLever::ForDraw(vertex, pixel, pixel != 0);
	FoliageCounts::The().Note(effect.ops, effect.pins.count);
	ApplyFoliageEffect(info, effect);
}

// A pipeline list: its wind pipelines once more in the state they are drawn in, so that the first draw
// compiles nothing. Before the list becomes cache records.
template <typename Source, typename File, typename Resolved, typename IsVertex, typename IsPixel>
FoliageListExpand::Stats ExpandFoliageList(File& file, Resolved& resolved, IsVertex&& is_vertex,
                                           IsPixel&& is_pixel) {
	if (!FoliageLever::PrewarmEnabled()) {
		return {};
	}
	return FoliageListExpand::ExpandListVariants(
	    file, resolved, is_vertex, is_pixel,
	    [](const Source& vertex, const Source* pixel) {
		    static const bool every = [] {
			    const char* word = std::getenv("KYTY_FOLIAGE_PREWARM");
			    return word != nullptr && *word == '1';
		    }();
		    const auto hash = pixel != nullptr ? pixel->hash : 0;
		    return every ? FoliageLever::PrewarmEffectsLoaded(vertex.hash, hash, pixel != nullptr)
		                 : FoliageLever::LaunchEffectsLoaded(vertex.hash, hash, pixel != nullptr);
	    },
	    [](const Source& stock, const FoliageLever::Effect& effect, Source& out) {
		    constexpr auto stored = ShaderStoredInputInfoSize<ShaderVertexInputInfo>();
		    if (stock.input_info.size() != stored) {
			    return false;
		    }
		    auto info = std::make_unique<ShaderVertexInputInfo>();
		    std::memcpy(static_cast<void*>(info.get()), stock.input_info.data(), stored);
		    info->stage = {};
		    ShaderSanitizeStoredInputInfo(*info);
		    if (!ShaderRestoreVertexAliases(*info, stock.static_state)) {
			    info->param_alias_mask = 0;
		    }
		    ApplyFoliageEffect(*info, effect);
		    out.static_state.clear();
		    BuildStageStaticKey(*info, out.static_state);
		    return true;
	    });
}

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_FOLIAGE_H_
