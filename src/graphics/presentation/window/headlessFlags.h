#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_HEADLESSFLAGS_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_HEADLESSFLAGS_H_

#include <SDL3/SDL_video.h>
#include <cstdint>

// KEEL_HEADLESS: set and neither empty nor "0". SDL's dummy video driver then; no Vulkan, hidden, windowed.
inline bool HeadlessRequested(const char* v) noexcept {
	return v != nullptr && v[0] != 0 && !(v[0] == '0' && v[1] == 0);
}

inline uint32_t HeadlessWindowFlags(uint32_t flags, bool headless) noexcept {
	if (!headless) {
		return flags;
	}
	flags &= ~static_cast<uint32_t>(SDL_WINDOW_VULKAN | SDL_WINDOW_FULLSCREEN);
	return flags | static_cast<uint32_t>(SDL_WINDOW_HIDDEN);
}

#endif
