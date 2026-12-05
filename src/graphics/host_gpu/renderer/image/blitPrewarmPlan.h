#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITPREWARMPLAN_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITPREWARMPLAN_H_

// nps5 (manalive): which BlitHelper graphics pipelines KYTY_HELPER_PREWARM builds at start-up.
// BlitHelper::CopyColor32ToDepth (texture-cache colour -> depth alias copy) created its pipeline
// lazily, on the first such copy in play. The pipeline is in no list (it is not a guest pipeline),
// so a prepare never built it and a player compiled 2 Metal libraries + 1 pipeline live the first
// time a level did the copy (ASTRO path_maker_mana_tree, 12-05). The pipeline key is only the
// destination depth format (single sample), so the whole set is two entries. Pure logic, no Vulkan.

namespace Libs::Graphics::BlitPrewarm {

struct Plan {
	bool d32      = false; // Color32ToDepth into D32_SFLOAT
	bool d32_s8   = false; // Color32ToDepth into D32_SFLOAT_S8_UINT (stencil bound, kept)
	[[nodiscard]] constexpr int Count() const { return (d32 ? 1 : 0) + (d32_s8 ? 1 : 0); }
};

// reinterpret_supported: BlitHelper built its colour <-> depth reinterpretation objects (it did not
// when the device lacks push descriptors / R32_UINT storage); *_attachable: the device can render
// to that depth format (optimal tiling, depth/stencil attachment). A format the device cannot
// render to is never asked of the helper (SupportsColor32ToDepth), so it is not built either.
[[nodiscard]] constexpr Plan PlanFor(bool reinterpret_supported, bool d32_attachable,
                                     bool d32_s8_attachable) {
	Plan plan {};
	if (!reinterpret_supported) {
		return plan;
	}
	plan.d32    = d32_attachable;
	plan.d32_s8 = d32_s8_attachable;
	return plan;
}

} // namespace Libs::Graphics::BlitPrewarm

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITPREWARMPLAN_H_
