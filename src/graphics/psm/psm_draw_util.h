#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_DRAW_UTIL_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_DRAW_UTIL_H_

// psmetal: the parts of psm_draw that need no Metal (tests/psm/psm_draw_util_test.cpp).

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/psm/psm.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace Libs::Graphics::Psm {

// --- scissor (host_gpu/renderer/debug.cpp calc_final_scissor) ------------------------------------

struct Rect {
	int left = 0, top = 0, right = 0, bottom = 0;
	[[nodiscard]] bool Valid() const { return right > left && bottom > top; }
};

inline Rect Intersect(const Rect& a, const Rect& b) {
	return {std::max(a.left, b.left), std::max(a.top, b.top), std::min(a.right, b.right),
	        std::min(a.bottom, b.bottom)};
}

inline bool ClipRuleMask(uint16_t rule, uint8_t& mask) {
	for (uint32_t candidate = 0; candidate < 16; candidate++) {
		uint16_t bits = 0;
		for (uint32_t combination = 0; combination < 16; combination++) {
			if ((combination & candidate) == candidate) {
				bits |= static_cast<uint16_t>(1u << combination);
			}
		}
		if (bits == rule) {
			mask = static_cast<uint8_t>(candidate);
			return true;
		}
	}
	return false;
}

inline Rect FinalScissor(const HW::ScreenViewport& vp, const HW::ScanModeControl& smc, uint32_t index,
                  uint32_t width, uint32_t height) {
	Rect       final {vp.screen_scissor_left, vp.screen_scissor_top, vp.screen_scissor_right,
	                  vp.screen_scissor_bottom};
	const auto add = [&](Rect r, bool window_offset) {
		if (window_offset) {
			r.left += vp.window_offset_x;
			r.right += vp.window_offset_x;
			r.top += vp.window_offset_y;
			r.bottom += vp.window_offset_y;
		}
		final = Intersect(final, r);
	};
	add({vp.window_scissor_left, vp.window_scissor_top, vp.window_scissor_right,
	     vp.window_scissor_bottom},
	    vp.window_scissor_window_offset_enable);
	add({vp.generic_scissor_left, vp.generic_scissor_top, vp.generic_scissor_right,
	     vp.generic_scissor_bottom},
	    vp.generic_scissor_window_offset_enable);
	const auto& v = vp.viewports[index];
	if (smc.vport_scissor_enable) {
		add({v.viewport_scissor_left, v.viewport_scissor_top, v.viewport_scissor_right,
		     v.viewport_scissor_bottom},
		    v.viewport_scissor_window_offset_enable);
	}
	if (vp.clip_rect_rule == 0) {
		final = {};
	} else if (vp.clip_rect_rule != 0xffffu) {
		uint8_t mask = 0;
		if (ClipRuleMask(vp.clip_rect_rule, mask)) {
			for (uint32_t i = 0; i < 4; i++) {
				if ((mask & (1u << i)) != 0) {
					add({vp.clip_rect_left[i], vp.clip_rect_top[i], vp.clip_rect_right[i],
					     vp.clip_rect_bottom[i]},
					    vp.clip_rect_window_offset_enable[i]);
				}
			}
		} else {
			Unsupported("clip-rect rule");
		}
	}
	const int w  = static_cast<int>(width);
	const int h  = static_cast<int>(height);
	final.left   = std::clamp(final.left, 0, w);
	final.right  = std::clamp(final.right, 0, w);
	final.top    = std::clamp(final.top, 0, h);
	final.bottom = std::clamp(final.bottom, 0, h);
	if (!final.Valid()) {
		final = {};
	}
	return final;
}

// A fan or quad list of `count` vertices as a triangle list (the first vertex of each triangle is
// the one Vulkan calls provoking). guest: the draw's own indices, or empty.
inline void ExpandFans(std::vector<uint32_t>& out, uint32_t count, uint32_t per_fan,
                const std::vector<uint32_t>& guest) {
	out.clear();
	const auto index = [&](uint32_t i) { return guest.empty() ? i : guest[i]; };
	for (uint32_t base = 0; base + per_fan <= count; base += per_fan) {
		for (uint32_t i = 0; i + 2 < per_fan; i++) {
			out.push_back(index(base + i + 1));
			out.push_back(index(base + i + 2));
			out.push_back(index(base));
		}
	}
}

// Whether a triangle strip of 4 vertices, or a triangle of 3, covers the whole clip space [-1, 1]^2.
inline bool CornersCoverClipSpace(const float* x, const float* y, uint32_t count) {
	const auto corner = [&](uint32_t i) { return std::fabs(x[i]) == 1.0f && std::fabs(y[i]) == 1.0f; };
	if (count == 4) {
		uint32_t corners = 0;
		for (uint32_t i = 0; i < 4; i++) {
			if (corner(i)) {
				corners |= 1u << ((x[i] > 0 ? 1u : 0u) | (y[i] > 0 ? 2u : 0u));
			}
		}
		// The strip's middle two vertices are opposite corners.
		return corners == 0xfu && x[1] == -x[2] && y[1] == -y[2];
	}
	if (count != 3) {
		return false;
	}
	// A right angle in one corner, with legs of at least twice the clip space.
	for (uint32_t i = 0; i < 3; i++) {
		const uint32_t j = (i + 1u) % 3u, k = (i + 2u) % 3u;
		const auto     legs = [&](uint32_t h, uint32_t v) {
			return y[h] == y[i] && x[v] == x[i] && (x[h] - x[i]) * -x[i] >= 4.0f &&
			       (y[v] - y[i]) * -y[i] >= 4.0f;
		};
		if (corner(i) && (legs(j, k) || legs(k, j))) {
			return true;
		}
	}
	return false;
}

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_DRAW_UTIL_H_
