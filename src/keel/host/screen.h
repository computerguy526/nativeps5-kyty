#ifndef KEEL_HOST_SCREEN_H_
#define KEEL_HOST_SCREEN_H_

// Keel window placement: NPS5_WINDOW_SCREEN / NPS5_WINDOW_PERCENT / the slot stacking, as pure functions (a transcription of
// PlaceWindow() in graphics/presentation/window/window.cpp, same words, same arithmetic, same log text). The SDL/CoreGraphics
// queries stay in window_mac.mm; tests/keel/KeelScreenTests.cpp pins the results against what the original computes.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace Keel::Host {

struct Rect {
	int x = 0, y = 0, w = 0, h = 0;
	bool operator==(const Rect&) const = default;
};

struct Display {
	Rect usable;               // SDL_GetDisplayUsableBounds
	bool builtin = false;      // CGDisplayIsBuiltin (the laptop panel)
	bool primary = false;
};

enum class Corner : char { TopLeft = 't', TopRight = 'r', BottomLeft = 'l', BottomRight = 'b', Center = 'c' };

struct ScreenSpec {
	std::string which  = "builtin"; // builtin | main | <index>
	Corner      corner = Corner::TopLeft;
	bool        from_env = false;
};

// NPS5_WINDOW_SCREEN=<builtin|main|index>[:tl|:tr|:bl|:br|:corner|:center]. Unset/empty = builtin:tl (the laptop panel, top-left).
// A bare value without a corner centres the window; an unknown corner word centres too (as the original).
inline ScreenSpec ParseScreenSpec(const char* env) {
	ScreenSpec s;
	if (env == nullptr || *env == '\0') return s;
	s.from_env = true;
	const std::string spec = env;
	if (const auto colon = spec.find(':'); colon != std::string::npos) {
		s.which          = spec.substr(0, colon);
		const auto where = spec.substr(colon + 1);
		s.corner = where == "tl"                          ? Corner::TopLeft
		           : where == "tr"                        ? Corner::TopRight
		           : where == "bl"                        ? Corner::BottomLeft
		           : (where == "br" || where == "corner") ? Corner::BottomRight
		                                                  : Corner::Center;
	} else {
		s.which  = spec;
		s.corner = Corner::Center;
	}
	return s;
}

// Fullscreen + an explicit NPS5_WINDOW_SCREEN: the window must be placed on the chosen display first and enter fullscreen there
// (a window created already fullscreen lands on the primary display, so builtin/index words were ignored).
inline bool PlaceBeforeFullscreen(const char* env) { return env != nullptr && *env != '\0'; }

struct DisplayChoice {
	int         index = 0;          // into the display list (0 when empty)
	const char* kind  = "main";
	bool        ignored = false;    // the word named a display that does not exist
};

inline DisplayChoice ChooseDisplay(const ScreenSpec& s, const std::vector<Display>& d) {
	DisplayChoice c;
	int primary = 0;
	for (size_t i = 0; i < d.size(); ++i)
		if (d[i].primary) primary = static_cast<int>(i);
	c.index = primary;
	if (s.which == "builtin") {
		int found = -1;
		for (size_t i = 0; i < d.size() && found < 0; ++i)
			if (d[i].builtin) found = static_cast<int>(i);
		c.kind = found >= 0 ? "builtin" : "main (no builtin)";
		if (found >= 0) c.index = found;
	} else if (s.which != "main") {
		char*      end   = nullptr;
		const auto index = std::strtol(s.which.c_str(), &end, 10);
		if (end != s.which.c_str() && *end == '\0' && index >= 0 && index < static_cast<long>(d.size())) {
			c.index = static_cast<int>(index);
			c.kind  = "index";
		} else {
			c.ignored = true;
		}
	}
	return c;
}

// NPS5_WINDOW_PERCENT: 1..100, default 33; anything else keeps the default.
inline long ParsePercent(const char* v) {
	long percent = 33;
	if (v != nullptr && *v != '\0') {
		char*      end    = nullptr;
		const auto parsed = std::strtol(v, &end, 10);
		if (end != v && *end == '\0' && parsed >= 1 && parsed <= 100) percent = parsed;
	}
	return percent;
}

struct Placement {
	Rect rect;                 // content rectangle (x, y, w, h)
	int  slot = -1;
};

// The window of content size w x h (the guest's picture) placed on `usable` at `percent`, aspect kept, in `corner`, or in the grid
// slot (>= 0) when slot stacking is on. title_bar: the room the title bar takes (28).
inline Placement PlaceRect(const Rect& usable, int w, int h, long percent, Corner corner, int slot, int title_bar = 28) {
	const int bound_w = std::max(320, static_cast<int>(static_cast<int64_t>(usable.w) * percent / 100));
	const int bound_h = std::max(180, static_cast<int>(static_cast<int64_t>(usable.h) * percent / 100));
	int       ww      = bound_w;
	int       wh      = static_cast<int>(static_cast<int64_t>(bound_w) * h / w);
	if (wh > bound_h) {
		wh = bound_h;
		ww = static_cast<int>(static_cast<int64_t>(bound_h) * w / h);
	}
	const bool left = corner == Corner::TopLeft || corner == Corner::BottomLeft;
	const bool top  = corner == Corner::TopLeft || corner == Corner::TopRight;
	int        x    = usable.x + (usable.w - ww) / 2;
	int        y    = usable.y + (usable.h - wh) / 2;
	if (corner != Corner::Center) {
		x = left ? usable.x : usable.x + usable.w - ww;
		y = top ? usable.y + title_bar : usable.y + usable.h - wh;
	}
	// the first window (slot 0) keeps the corner or centre it asked for; the grid is for a second
	// window onward (and for the default top-left, where slot 0 is the same spot)
	if (slot > 0 || (slot == 0 && corner == Corner::TopLeft)) {
		const int pitch = wh + title_bar;
		const int rows  = std::max(1, usable.h / pitch);
		const int cols  = std::max(1, usable.w / ww);
		x               = usable.x + ((slot / rows) % cols) * ww;
		y               = usable.y + title_bar + (slot % rows) * pitch;
	}
	return {{x, y, ww, wh}, slot};
}

// "[window] display 0 (builtin) at 0,28 size 1024x576 slot -1" (the text tools parse).
inline std::string FormatPlacement(int display_no, const char* kind, const Placement& p) {
	char b[160];
	std::snprintf(b, sizeof b, "[window] display %d (%s) at %d,%d size %dx%d slot %d", display_no, kind, p.rect.x, p.rect.y, p.rect.w,
	              p.rect.h, p.slot);
	return b;
}

} // namespace Keel::Host

#endif
