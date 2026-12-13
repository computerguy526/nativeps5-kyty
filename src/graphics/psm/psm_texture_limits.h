#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_TEXTURE_LIMITS_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_TEXTURE_LIMITS_H_

// psm: Metal's texture limits, and what a target's registers may ask beyond them.
// A texture descriptor over a limit does not fail softly: -[MTLTextureDescriptorInternal validateWithDevice:] asserts
// and the process aborts (seen in a game run: "arrayLength (6212) greater than the maximum allowed size of 2048",
// a 2D colour target whose slice max register holds a large value). Pure C++ (tests/psm/psm_texture_limits_test.cpp).
//
// NPS5_PSM_TARGET_LIMITS=1 (default off):
//  - a colour / depth target whose last slice index is beyond Metal's array limit (CB_COLOR_VIEW / DB_DEPTH_VIEW
//    slice max) is not a real array (none is that long; the hardware only clamps the render-target array index
//    to the register and never touches the memory of slices that are not selected): it is made as the one slice
//    it starts at, a 2D target. Keeping 2048 slices instead would allocate gigabytes for one screen target;
//  - a texture descriptor still over a limit is refused (the "texture allocation failed" path) instead of aborting.

#include <algorithm>
#include <cstdint>

namespace Libs::Graphics::Psm::TextureLimits {

inline constexpr uint32_t MaxExtent2D = 16384; // width / height, Apple family 7+
inline constexpr uint32_t MaxExtent3D = 2048;  // width / height / depth of a 3D texture
inline constexpr uint32_t MaxLayers   = 2048;  // arrayLength
inline constexpr uint32_t MaxLevels   = 15;    // log2(16384) + 1

// Why a texture of this shape cannot be made, or nullptr if it can.
inline const char* Beyond(uint32_t width, uint32_t height, uint32_t depth, uint32_t layers, uint32_t levels,
                          bool volume) {
	if (width == 0 || height == 0 || depth == 0 || layers == 0 || levels == 0) {
		return "an extent of 0";
	}
	if (volume) {
		if (width > MaxExtent3D || height > MaxExtent3D || depth > MaxExtent3D) {
			return "3D extent";
		}
		if (layers != 1) {
			return "3D with layers";
		}
	} else {
		if (width > MaxExtent2D || height > MaxExtent2D) {
			return "2D extent";
		}
		if (layers > MaxLayers) {
			return "array length";
		}
	}
	if (levels > MaxLevels) {
		return "mip levels";
	}
	return nullptr;
}

// A target's last slice index: unchanged within the array limit, else the first slice only. False: not even the
// first slice fits (refuse the target). When this returns true, `first` <= `last` < MaxLayers.
inline bool ClampTargetSlices(uint32_t first, uint32_t& last) {
	if (first >= MaxLayers || first > last) {
		return false;
	}
	if (last >= MaxLayers) {
		last = first;
	}
	return true;
}

// NPS5_PSM_BLOCK_VIEWS: a block-compressed T# over a target whose texels are its blocks (the game makes them on the
// GPU and stores them through an image of plain words). `mode` 0: never; 1: a target with the T#'s extent in blocks
// and exactly its layers; 2: also a target with fewer layers than the T# - a game that stores an array slice by slice
// through an image that so far has only the slices it stored (its other slices are whatever guest memory holds: they
// are read from there first). A target with more layers than the T# is other memory.
enum class BlockViewLayers { None, All, First };
inline BlockViewLayers BlockViewOf(int mode, uint32_t block, uint32_t view_width, uint32_t view_height, uint32_t view_layers,
                                   uint32_t target_width, uint32_t target_height, uint32_t target_layers) {
	if (mode <= 0 || block <= 1 || view_layers == 0 || target_layers == 0 ||
	    target_width != (view_width + block - 1) / block || target_height != (view_height + block - 1) / block) {
		return BlockViewLayers::None;
	}
	if (target_layers == view_layers) {
		return BlockViewLayers::All;
	}
	return mode >= 2 && target_layers < view_layers ? BlockViewLayers::First : BlockViewLayers::None;
}

} // namespace Libs::Graphics::Psm::TextureLimits

#endif /* EMULATOR_SRC_GRAPHICS_PSM_PSM_TEXTURE_LIMITS_H_ */
