#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_DRAW_UTIL_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_DRAW_UTIL_H_

// psmetal: the parts of psm_draw that need no Metal (tests/psm/psm_draw_util_test.cpp).

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/psm/psm.h"
#include "graphics/psm/psm_draw.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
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

// How long draws wait for shaders and pipelines that are not built yet. A draw into a target the
// game renders every frame waits only while the frame's budget lasts and is then skipped: the next
// frame draws it again. Anything else (a target younger than RecurrentFrames frames or drawn now and
// then, a small or depth-only target: a cached shadow map, a probe, a lookup table) waits until the
// pipeline is there: skipped, its contents would be missing for good.
class PipelineBudget {
public:
	static constexpr uint32_t RecurrentFrames = 4;
	static constexpr uint32_t SmallPixels     = 1280u * 720u;

	explicit PipelineBudget(uint64_t budget_ns): m_budget_ns(budget_ns) {}

	// Once for every draw (cheap while the target stays the same).
	void NoteTarget(uint64_t target, uint64_t frame) {
		if (target == m_target && frame == m_frame) {
			return;
		}
		if (frame != m_frame) {
			m_frame    = frame;
			m_spent_ns = 0;
		}
		m_target = target;
		auto& t  = m_targets[target];
		if (t.streak == 0 || frame > t.last + 1) {
			t.streak = 1;
		} else if (frame == t.last + 1) {
			t.streak++;
		}
		t.last      = frame;
		m_recurrent = t.streak >= RecurrentFrames;
	}
	// The noted target's draws must not be lost.
	[[nodiscard]] bool MustWait(uint32_t width, uint32_t height, bool has_color) const {
		return !m_recurrent || !has_color || uint64_t {width} * height < SmallPixels;
	}
	[[nodiscard]] uint64_t RemainingNs() const {
		return m_spent_ns >= m_budget_ns ? 0 : m_budget_ns - m_spent_ns;
	}
	void Spend(uint64_t ns) { m_spent_ns += ns; }

private:
	struct Target {
		uint64_t last   = 0;
		uint32_t streak = 0; // consecutive frames that drew to it
	};
	std::unordered_map<uint64_t, Target> m_targets;
	uint64_t m_budget_ns = 0, m_spent_ns = 0;
	uint64_t m_target = 0, m_frame = UINT64_MAX;
	bool     m_recurrent = false;
};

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

// Which of a few GPU-written copies of an indirect record a draw uses: the newest one the GPU is done
// with, so that nothing waits. done(tick): the GPU has completed that tick.
class DelayedRing {
public:
	static constexpr uint32_t Size   = 4;
	static constexpr uint64_t MaxAge = 8; // frames: an older copy is of another time, not of this draw

	// The copy for a draw of this frame; -1: none (the draw is left out).
	template <class Done>
	[[nodiscard]] int Newest(uint64_t frame, Done done) const {
		int best = -1;
		for (uint32_t i = 0; i < Size; i++) {
			const auto& slot = m_slots[i];
			if (slot.serial != 0 && done(slot.tick) && frame - slot.frame <= MaxAge &&
			    (best < 0 || slot.serial > m_slots[best].serial)) {
				best = static_cast<int>(i);
			}
		}
		return best;
	}
	// Where the next copy goes: never a slot still with the GPU, nor `keep` (Newest's). -1: none.
	template <class Done>
	[[nodiscard]] int Writable(int keep, Done done) const {
		int best = -1;
		for (uint32_t i = 0; i < Size; i++) {
			const auto& slot = m_slots[i];
			if (static_cast<int>(i) != keep && (slot.serial == 0 || done(slot.tick)) &&
			    (best < 0 || slot.serial < m_slots[best].serial)) {
				best = static_cast<int>(i);
			}
		}
		return best;
	}
	void Written(int slot, uint64_t tick, uint64_t frame) { m_slots[slot] = {tick, frame, ++m_serial}; }

private:
	struct Slot {
		uint64_t tick = 0, frame = 0, serial = 0; // serial 0: never written
	};
	Slot     m_slots[Size];
	uint64_t m_serial = 0;
};

// The direct draw of a converted record (psm_ngg.h ConvertMeshRecord); false: it draws nothing.
inline bool DirectMeshDraw(const uint32_t out[10], const DrawArgs& indirect, DrawArgs& direct) {
	if (out[0] == 0 || out[1] == 0 || out[4] == 0) {
		return false;
	}
	const bool indexed = indirect.kind == DrawArgs::Kind::IndexedIndirect;
	direct             = {};
	direct.kind        = indexed ? DrawArgs::Kind::Indexed : DrawArgs::Kind::Auto;
	direct.index_count = out[4];
	direct.instance_count = out[1];
	if (indexed) {
		direct.index_addr  = uint64_t {out[8]} | (uint64_t {out[9]} << 32u);
		direct.base_vertex = static_cast<int32_t>(out[5]);
		direct.index_type  = indirect.index_type;
	} else {
		direct.first_vertex = out[5];
	}
	direct.first_instance             = out[6];
	direct.offsets_from_args          = true;
	direct.render_target_slice_offset = indirect.render_target_slice_offset;
	return true;
}

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_DRAW_UTIL_H_
