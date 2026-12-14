#ifndef KEEL_HOST_LAYER_H_
#define KEEL_HOST_LAYER_H_

// The CAMetalLayer's configuration, as data: what psm_device.mm SetLayer() and psm_seam.mm CreateVulkan() set today, in one place.
// window_mac.mm applies it; tests check the numbers. No objc here.

#include "keel/host.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace Keel::Host {

struct LayerSettings {
	bool     bgra8            = true;  // MTLPixelFormatBGRA8Unorm
	bool     framebuffer_only = true;
	bool     display_sync     = false; // NPS5_PSM_VSYNC
	int      drawables        = 2;     // maximumDrawableCount (2 or 3)
	bool     drawable_timeout = true;  // allowsNextDrawableTimeout
	double   scale            = 1.0;   // contentsScale = the window's backing scale
	uint32_t pixel_w          = 0;     // drawableSize = points * scale
	uint32_t pixel_h          = 0;
};

inline bool EnvBool(const char* v, bool def) {
	if (v == nullptr || *v == '\0') return def;
	return !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
}

// plan_drawables: the PresentPlan's choice (3 paced, 2 not). NPS5_PSM_DRAWABLES overrides: >= 3 gives 3, anything else 2.
inline LayerSettings MakeLayerSettings(double points_w, double points_h, double scale, int plan_drawables, const char* vsync_env,
                                       const char* drawables_env) {
	LayerSettings s;
	s.scale        = scale > 0.0 ? scale : 1.0;
	s.display_sync = EnvBool(vsync_env, false);
	int d          = plan_drawables >= 3 ? 3 : 2;
	if (drawables_env != nullptr && *drawables_env != '\0') d = std::atoi(drawables_env) >= 3 ? 3 : 2;
	s.drawables = d;
	s.pixel_w   = points_w > 0.0 ? static_cast<uint32_t>(std::llround(points_w * s.scale)) : 0;
	s.pixel_h   = points_h > 0.0 ? static_cast<uint32_t>(std::llround(points_h * s.scale)) : 0;
	return s;
}

// The window the renderer is handed.
inline HostWindow MakeHostWindow(void* ns_window, void* layer, const LayerSettings& s, double refresh_hz, bool adaptive) {
	HostWindow w;
	w.ns_window = ns_window; w.metal_layer = layer; w.pixel_w = s.pixel_w; w.pixel_h = s.pixel_h;
	w.refresh_hz = refresh_hz; w.adaptive = adaptive;
	return w;
}

} // namespace Keel::Host

#endif
