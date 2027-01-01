#ifndef KYTY_GRAPHICS_PSM_MESH_DISSOLVE_H_
#define KYTY_GRAPHICS_PSM_MESH_DISSOLVE_H_

#include "graphics/psm/psm_dissolve.h"
#include <string>

namespace Libs::Graphics::Psm::MeshDissolve {

inline bool Enabled() {
	static const bool on = [] {
		const char* word = std::getenv("NPS5_PSM_MESH_DISSOLVE");
		return word && std::strcmp(word, "1") == 0;
	}();
	return on;
}

inline constexpr uint32_t Bins = 16;
struct Selection {
	bool reduced;
	uint32_t first, runs;
};
inline Selection Select(const Dissolve::Decision& decision) {
	if (decision.skip) return {true, Bins, 1};
	if (decision.stride > 1) return {true, 0, Bins};
	return {decision.cap, 0, 1};
}

struct Params {
	uint32_t stride, minimum = Dissolve::MinInstances, bins = Bins;
};

// One lane per output. Slots [0,bins) are centered runs (slot zero alone for cap).
// The extra slot implements skip, which must still draw a sub-threshold record.
// Compile the same body as C++ for the synthetic test and as Metal for dispatch.
// Conversion limits nonempty records to 65535 instances, so products fit in uint.
// Both legacy and tail reductions keep at least one instance per bin.
#define PSM_DISSOLVE_RECORD(KEEP, START) \
	for (uint i = 0; i < 36; ++i) dst[i] = src[i]; \
	const uint n = src[1]; \
	if (!src[0] || src[4] != 1u || n < p.minimum) { \
		if (slot != 0 && slot != p.bins) dst[1] = 0; \
	} else if (slot == p.bins) { \
		dst[1] = 0; \
	} else if (p.stride == 1u) { \
		dst[1] = slot == 0 ? n / 2u : 0u; \
	} else { \
		const uint kept = KEEP; \
		const uint first = n * slot / p.bins; \
		const uint end = n * (slot + 1u) / p.bins; \
		const uint count = kept * (slot + 1u) / p.bins - kept * slot / p.bins; \
		dst[1] = count; \
		dst[6] += START; \
	}

// Specialize at shader creation so the disabled kernel and its three-word
// parameter block stay byte-identical. Tail mode starts at budget + 1.
#define PSM_DISSOLVE_LEGACY PSM_DISSOLVE_RECORD(n / p.stride + uint(n % p.stride != 0), first + (end - first - count) / 2u)
#define PSM_DISSOLVE_TAIL PSM_DISSOLVE_RECORD(StrideKept(n, p.stride, p.minimum - 1u), \
	RunStart(n, p.stride, p.minimum - 1u, p.bins, slot, first, end, kept * slot / p.bins, count))

inline void Record(const uint32_t* src, uint32_t* dst, Params p, uint32_t slot, bool tail = false) {
	using uint = uint32_t;
	using Dissolve::StrideKept;
	using Dissolve::RunStart;
	if (tail) {
		PSM_DISSOLVE_TAIL
	} else {
		PSM_DISSOLVE_LEGACY
	}
}

#define PSM_DISSOLVE_STRING_IMPL(...) #__VA_ARGS__
#define PSM_DISSOLVE_STRING(...) PSM_DISSOLVE_STRING_IMPL(__VA_ARGS__)
inline std::string Kernel(bool tail) {
	std::string code = R"(
#include <metal_stdlib>
using namespace metal;
)";
	if (tail) code += Dissolve::MetalMath;
	code += R"(struct Params { uint stride, minimum, bins; };
kernel void psm_mesh_dissolve(device const uint* src [[buffer(0)]],
                              device uint* output [[buffer(1)]],
                              constant Params& p [[buffer(2)]],
                              uint slot [[thread_position_in_grid]]) {
    device uint* dst = output + 36u * slot;
)";
	code += tail ? PSM_DISSOLVE_STRING(PSM_DISSOLVE_TAIL) : PSM_DISSOLVE_STRING(PSM_DISSOLVE_LEGACY);
	return code + "\n}\n";
}
#undef PSM_DISSOLVE_TAIL
#undef PSM_DISSOLVE_LEGACY
#undef PSM_DISSOLVE_STRING
#undef PSM_DISSOLVE_STRING_IMPL
#undef PSM_DISSOLVE_RECORD

} // namespace Libs::Graphics::Psm::MeshDissolve
#endif
