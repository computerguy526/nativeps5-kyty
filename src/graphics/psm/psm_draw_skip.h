#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_DRAW_SKIP_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_DRAW_SKIP_H_

// psmetal: the draws the player or a test switched off, as the Vulkan renderer leaves them out:
//   KYTY_SCENE_SKIP_FILE   the scenery table (host_gpu/renderer/sceneSkip.h: the profile's draw skip
//                          rows, "flowers off" and the scenery keys), in the scene it names;
//   KYTY_DRAW_SKIP_VS/_PS  =<hex hash>[,<hex hash>...] (live, diagnostic): every draw of a program.
// Nothing is read and nothing left out by default.

#include "graphics/host_gpu/renderer/sceneSkip.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics::Psm {

// Up to 64 program hashes. Parsed at a flip, read by the draws.
struct ProgramList {
	static constexpr uint32_t              Max = 64;
	std::array<std::atomic<uint64_t>, Max> hashes {};
	std::atomic<uint32_t>                  count {0};

	// Stores the list, returns its size (a live switch's value).
	int64_t Parse(const char* value) {
		uint32_t n = 0;
		while (value != nullptr && *value != '\0' && n < Max) {
			char*      end  = nullptr;
			const auto hash = std::strtoull(value, &end, 16);
			if (end == value) {
				break;
			}
			if (hash != 0) {
				hashes[n++].store(hash, std::memory_order_relaxed);
			}
			if (*end != ',') {
				break;
			}
			value = end + 1;
		}
		count.store(n, std::memory_order_release);
		return n;
	}
	[[nodiscard]] bool Contains(uint64_t hash) const {
		const auto n = count.load(std::memory_order_acquire);
		for (uint32_t i = 0; i < n; i++) {
			if (hashes[i].load(std::memory_order_relaxed) == hash) {
				return true;
			}
		}
		return false;
	}
};

// A draw of programs `vertex` and (has_pixel) `pixel`; count: its indices or vertices, 0 when the
// GPU has them (an indirect draw: rows that name a count leave it alone).
[[nodiscard]] inline bool DrawSwitchedOff(const ProgramList& vertices, const ProgramList& pixels,
                                          uint64_t vertex, uint64_t pixel, bool has_pixel,
                                          uint32_t count) {
	if (SceneSkip::Active() && SceneSkip::Skips(vertex, has_pixel ? pixel : 0, has_pixel, count))
	    [[unlikely]] {
		return true;
	}
	return (vertices.count.load(std::memory_order_relaxed) != 0 && vertices.Contains(vertex)) ||
	       (has_pixel && pixels.count.load(std::memory_order_relaxed) != 0 && pixels.Contains(pixel));
}

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_DRAW_SKIP_H_
