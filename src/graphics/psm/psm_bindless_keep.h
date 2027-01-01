// psm: whether a bindless key keeps its translation word in a new tick without a texture lookup
// (NPS5_PSM_BINDLESS_KEEP, default 0). Pure: tests/psm/psm_bindless_keep_test.cpp.
//
// BindlessTable::Update looks every key of a heap up again (GetTexture) in every tick that uses the heap, even when
// its T# is the same: on Wolverine ~4,000 lookups a frame for ~300 keys, ~2 ms a frame of the CP thread (wolvperf14
// sample: 138 commits a frame, so a heap meets ~13 new ticks a frame). The lookup's job in a new tick is to bring the
// texture up to date (TouchTexture) and to notice a replaced texture object. BIND_PLAN (psm_bindplan.h, 0 wrong in
// 27.5 M compares, bindplan 12-13) decides the same for a draw's images: the global generation and the surface's
// generation unchanged, a touch that gives the same serial, the generations still unchanged after the touch. A key
// whose texture is a GPU target, a null texture or not plannable is never kept (global 0): it is looked up as before.
#ifndef KYTY_GRAPHICS_PSM_PSM_BINDLESS_KEEP_H_
#define KYTY_GRAPHICS_PSM_PSM_BINDLESS_KEEP_H_

#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics::Psm::BindlessKeep {

[[nodiscard]] inline int ParseMode(const char* text) {
	if (text == nullptr) {
		return 0;
	}
	const long v = std::strtol(text, nullptr, 10);
	return v == 1 || v == 2 ? static_cast<int>(v) : 0;
}

struct Entry {
	void*    surface = nullptr;
	uint64_t global  = 0; // 0: may not be kept
	uint64_t gen     = 0;
	uint64_t serial  = 0;
};

// World: Global(), SurfaceGen(const void*), Touch(void*) (Touch brings the texture up to date and gives its serial,
// 0 for one that may not be kept). The order is BindPlan::Holds's: generations, touch, generations again.
template <typename World>
[[nodiscard]] bool Holds(const Entry& e, World& world) {
	if (e.global == 0 || e.surface == nullptr || e.serial == 0) {
		return false;
	}
	if (world.Global() != e.global || world.SurfaceGen(e.surface) != e.gen) {
		return false;
	}
	if (world.Touch(e.surface) != e.serial) {
		return false;
	}
	return world.Global() == e.global && world.SurfaceGen(e.surface) == e.gen;
}

} // namespace Libs::Graphics::Psm::BindlessKeep

#endif // KYTY_GRAPHICS_PSM_PSM_BINDLESS_KEEP_H_
