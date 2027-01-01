#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_MESH_BYPASS_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_MESH_BYPASS_H_

// psm: optional bypass of native mesh-indirect mode 4 back to the CPU direct-draw path
// (NPS5_PSM_MESH_BYPASS, default off / 0: byte-identical to existing mode 4).
//
// Why: in mode 4, trusted indirect mesh draws stay IndexedIndirect/AutoIndirect into EncodeDraw,
// where `counted` is false and the Dissolve governor (NPS5_PSM_DISSOLVE_*) is skipped. Returning
// Prepared::Refused hands the draw back to the CPU path so Dissolve can throttle/stride it.
// Pure C++20, no Metal dependencies (tests/psm/psm_mesh_bypass_test.cpp).

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace Libs::Graphics::Psm {

// NPS5_PSM_MESH_BYPASS:
//   0 / unset / invalid ("off"): disabled (default, byte-identical).
//   1 ("dissolve"):              always bypass mode 4 for draws matching the static Dissolve
//                                criteria when NPS5_PSM_DISSOLVE* is enabled.
//   2 ("demand"):                like 1, but stays on the GPU path while converted records are
//                                empty (0 groups or 0 instances) and switches to CPU bypass for
//                                HoldFrames once a completed GPU conversion is non-empty, extended
//                                by each direct dissolve draw.
//   3 ("points"):                bypass mode 4 for any blended point-list indirect mesh draw
//                                (diagnostic / broader particle fallback regardless of shader hash
//                                or Dissolve enable).
enum class MeshBypassMode : uint8_t {
	Off           = 0,
	Dissolve      = 1,
	Demand        = 2,
	BlendedPoints = 3,
};

[[nodiscard]] inline MeshBypassMode ParseMeshBypass(const char* word) {
	if (word == nullptr || *word == '\0') {
		return MeshBypassMode::Off;
	}
	if (std::strcmp(word, "dissolve") == 0) {
		return MeshBypassMode::Dissolve;
	}
	if (std::strcmp(word, "demand") == 0) {
		return MeshBypassMode::Demand;
	}
	if (std::strcmp(word, "points") == 0) {
		return MeshBypassMode::BlendedPoints;
	}
	char*      end   = nullptr;
	const auto value = std::strtoll(word, &end, 10);
	if (end == word || *end != '\0') {
		return MeshBypassMode::Off;
	}
	switch (value) {
		case 1: return MeshBypassMode::Dissolve;
		case 2: return MeshBypassMode::Demand;
		case 3: return MeshBypassMode::BlendedPoints;
		default: return MeshBypassMode::Off;
	}
}

struct MeshBypassInfo {
	bool     dissolve_on   = false;
	uint64_t vertex_hash   = 0;
	uint64_t dissolve_hash = 0;
	bool     point_list    = false;
	bool     blend_enable  = false;
	bool     blend_bypass  = false;
	uint32_t color_mask    = 0;
	uint32_t layers        = 0;
	bool     depth_bound   = false;
	bool     depth_clear   = false;
	bool     stencil_clear = false;
	bool     stencil_write = false;
};

[[nodiscard]] constexpr bool MeshBypassMatches(MeshBypassMode mode, const MeshBypassInfo& info) {
	switch (mode) {
		case MeshBypassMode::Off: return false;
		case MeshBypassMode::Dissolve:
		case MeshBypassMode::Demand:
			return info.dissolve_on && info.vertex_hash == info.dissolve_hash && info.point_list &&
			       info.blend_enable && !info.blend_bypass && info.color_mask == 1u && info.layers == 1u &&
			       info.depth_bound && !info.depth_clear && !info.stencil_clear && !info.stencil_write;
		case MeshBypassMode::BlendedPoints:
			return info.point_list && info.blend_enable && !info.blend_bypass;
	}
	return false;
}

// Demand-gated bypass state machine for MeshBypassMode::Demand.
// Stays on GPU while indirect records convert to 0 work (zero CPU readbacks on quiet frames).
// As soon as a completed GPU conversion produces non-zero groups & instances, enables CPU bypass
// for `hold_frames`, extended on every direct dissolve draw until debris finishes fading.
class MeshDissolveGate {
public:
	static constexpr uint64_t DefaultHoldFrames = 60;

	explicit constexpr MeshDissolveGate(uint64_t hold_frames = DefaultHoldFrames)
	    : m_hold_frames(hold_frames == 0 ? 1u : hold_frames) {}

	void NoteGpuResult(uint32_t groups_x, uint32_t instances, uint64_t frame) {
		if (groups_x != 0 && instances != 0) {
			const uint64_t until = frame + m_hold_frames;
			if (!ShouldBypass(frame)) {
				m_triggers++;
			}
			m_bypass_until = std::max(m_bypass_until, until);
		}
	}

	void NoteDirectDissolve(uint64_t frame) {
		m_bypass_until = std::max(m_bypass_until, frame + m_hold_frames);
	}

	[[nodiscard]] constexpr bool ShouldBypass(uint64_t frame) const {
		return m_bypass_until != 0 && frame < m_bypass_until;
	}

	[[nodiscard]] constexpr uint64_t Triggers() const { return m_triggers; }
	[[nodiscard]] constexpr uint64_t BypassUntil() const { return m_bypass_until; }

private:
	uint64_t m_hold_frames  = DefaultHoldFrames;
	uint64_t m_bypass_until = 0;
	uint64_t m_triggers     = 0;
};

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_MESH_BYPASS_H_
