#ifndef KEEL_HOST_H_
#define KEEL_HOST_H_

// Keel host shell (workstream C): window, pads, haptics, present pacing, cards. Public header: plain types only.
// KEEL_HOST=0|1 (default 0, read once at start): 0 = Kyty's own shell, 1 = Keel's. Exists only on keel/*.

#include <cstdint>
#include <cstdlib>

namespace Keel {

// What the renderer needs from the window: handed to the renderer at start (keel/render.h `start`).
struct HostWindow {
	void*    ns_window   = nullptr; // NSWindow*
	void*    metal_layer = nullptr; // CAMetalLayer*
	uint32_t pixel_w     = 0;
	uint32_t pixel_h     = 0;
	double   refresh_hz  = 0.0; // 0: unknown
	bool     adaptive    = false;
};

namespace Host {

enum class Impl : uint8_t { Kyty = 0, Keel = 1 };

// "1" selects Keel's shell; everything else (unset, "0", junk) keeps Kyty's.
inline Impl ParseSelected(const char* value) {
	return value != nullptr && value[0] == '1' && value[1] == '\0' ? Impl::Keel : Impl::Kyty;
}
inline Impl Selected() {
	static const Impl impl = ParseSelected(std::getenv("KEEL_HOST"));
	return impl;
}

} // namespace Host
} // namespace Keel

#endif
