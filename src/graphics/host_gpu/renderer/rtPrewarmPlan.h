#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RTPREWARMPLAN_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RTPREWARMPLAN_H_

// nps5 KYTY_RT_HW prewarm: the pure part of PrewarmNativeRayTracing (nativeRayTracing.cpp),
// header-only so tests/RtPrewarmPlanTests.cpp runs without a GPU.
//
// The first ray tracing work of a session (NativeRayTracing::Prepare) needs, besides its TLAS and
// BLAS walk pipelines, driver helper kernels that KosmicKrisp builds when the commands are
// RECORDED: the Vulkan -> Metal instance conversion of a top-level build (kk-rt-instances) and the
// vk_meta copy kernel behind vkCmdUpdateBuffer, one per chunk size. vk_meta picks the chunk from
// the lowest set bit of (source | destination | size), at most 16 bytes; the source is the
// driver's own upload memory (16-byte aligned or better) and NativeRayTracing's updates are dword
// multiples at dword offsets (UpdateBuffer), so they reach the chunks 4, 8 and 16. Without the
// prewarm these six pipelines were compiled in play at the first ray tracing frame of a level
// (about 0.5 s in one measured title; no cache prepare reached them). The prewarm is best effort:
// a failed pipeline, structure or command step is named on its stdout line and the start goes on
// (shader module creation and buffer allocation stay fatal, as everywhere in the renderer).
#include <array>
#include <cstdint>

namespace Libs::Graphics::RtPrewarm {

// Whether the prewarm runs: the device has host ray tracing and KYTY_RT_HW is on (both as for
// NativeRayTracing::Enabled), and KYTY_RT_HW_PREWARM (default on) is not "0".
constexpr bool Wanted(bool device_rt, bool rt_hw, const char* env) noexcept {
	if (!device_rt || !rt_hw) {
		return false;
	}
	return env == nullptr || env[0] != '0' || env[1] != '\0';
}

// vk_meta's chunk size for a copy of `size` bytes from `src` to `dst` (copy_memory_region in
// vk_meta_copy_fill_update.c: MIN2(16, 1 << (ffs(src | dst | size) - 1))).
constexpr uint32_t MetaCopyChunk(uint64_t src, uint64_t dst, uint64_t size) noexcept {
	const uint64_t align = src | dst | size;
	uint32_t       chunk = 1;
	while (chunk < 16 && (align & chunk) == 0) {
		chunk <<= 1u;
	}
	return chunk;
}

// One vkCmdUpdateBuffer of the prewarm, at `offset` of its target buffer.
struct Update {
	uint32_t offset = 0;
	uint32_t size   = 0;
};

// The target buffer of the updates (device-local, its address aligned far beyond 16 bytes).
constexpr uint32_t TargetBytes = 64;

// One update per chunk size: 16 (offset 0, 16 bytes), 8 (offset 16, 8 bytes), 4 (offset 24,
// 4 bytes). The data are zeros.
constexpr std::array<Update, 3> Updates() noexcept {
	return {{{0, 16}, {16, 8}, {24, 4}}};
}

// The chunk sizes (a mask: bit n = 2^n bytes) the updates reach for a target at `base` with
// upload memory at `src`.
constexpr uint32_t ChunksReached(uint64_t base, uint64_t src) noexcept {
	uint32_t mask = 0;
	for (const auto& u: Updates()) {
		mask |= MetaCopyChunk(src, base + u.offset, u.size);
	}
	return mask;
}

// The chunk sizes NativeRayTracing's own updates can reach (dword offsets, dword multiples,
// 16-byte aligned upload memory): 4, 8 and 16.
constexpr uint32_t NativeChunks = 4u | 8u | 16u;

// The top-level build of the prewarm: one instance of zeros, i.e. a null BLAS reference (an
// inactive instance; KosmicKrisp converts it to mask 0). The command buffer is never submitted:
// KosmicKrisp builds its helper pipelines while the commands are recorded.
constexpr uint32_t TlasInstances = 1;

// Best effort: the prewarm's two parts (the walk pipelines, the recorded driver helpers) each name
// the step that failed (nullptr: done). The start goes on either way; the stdout line names the
// first failure, the walk pipelines' before the helpers'.
constexpr const char* FirstFailure(const char* walk, const char* helpers) noexcept {
	return walk != nullptr ? walk : helpers;
}

// The status word of the stdout line ("ok", or "FAILED at " followed by the step).
constexpr const char* Status(const char* failed) noexcept {
	return failed == nullptr ? "ok" : "FAILED at ";
}

// Whether NativeRayTracing adopts the prewarmed walk pipelines: a complete set made on its own
// device. Otherwise it builds them itself at the first ray tracing work (fatal there on a failure,
// as without the prewarm).
constexpr bool Adopt(bool complete, bool same_device) noexcept {
	return complete && same_device;
}

} // namespace Libs::Graphics::RtPrewarm

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RTPREWARMPLAN_H_
