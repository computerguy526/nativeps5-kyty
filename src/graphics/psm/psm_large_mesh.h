#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_LARGE_MESH_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_LARGE_MESH_H_

// psm: mesh shaders whose output is over Metal's 32 KiB. They are drawn in smaller groups (psm_ngg.h
// ShrinkMesh): how often a guest shader's groups are halved is learned when Metal refuses a pipeline of
// it, by a draw or by a list that is built ahead (psm_cache_prepare.h), and holds for both.

#include <atomic>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace Libs::Graphics::Psm::LargeMesh {

inline constexpr uint32_t Most = 4;

struct State {
	std::mutex                             mutex;
	std::unordered_map<uint64_t, uint32_t> halvings; // by guest shader
	std::atomic<bool>                      any {false};
};
inline State& TheState() {
	static auto* state = new State;
	return *state;
}

// How often the shader's groups are halved. Any thread.
[[nodiscard]] inline uint32_t Halvings(uint64_t shader) {
	auto& s = TheState();
	if (!s.any.load(std::memory_order_acquire)) [[likely]] {
		return 0;
	}
	const std::lock_guard lock(s.mutex);
	const auto            it = s.halvings.find(shader);
	return it != s.halvings.end() ? it->second : 0;
}

// A pipeline of the shader with groups halved `from` times was too large. False: smaller groups than
// those are not tried.
inline bool Halve(uint64_t shader, uint32_t from) {
	auto&                 s = TheState();
	const std::lock_guard lock(s.mutex);
	auto&                 n = s.halvings[shader];
	if (n > from) {
		return true; // (another of its pipelines said so)
	}
	if (n >= Most) {
		return false;
	}
	n++;
	s.any.store(true, std::memory_order_release);
	return true;
}

} // namespace Libs::Graphics::Psm::LargeMesh

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_LARGE_MESH_H_
