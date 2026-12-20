// Keel window placement (src/keel/host/screen.h) against what PlaceWindow() of window.cpp computes (values worked out from that code).
#include "keel/host/screen.h"

#include <cstdio>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); g_fail++; } } while (0)
using namespace Keel::Host;

int main() {
	// ---- spec parsing
	{
		auto s = ParseScreenSpec(nullptr);
		CHECK(s.which == "builtin" && s.corner == Corner::TopLeft && !s.from_env);
		s = ParseScreenSpec("");
		CHECK(s.which == "builtin" && s.corner == Corner::TopLeft && !s.from_env);
		s = ParseScreenSpec("builtin");
		CHECK(s.which == "builtin" && s.corner == Corner::Center && s.from_env); // a bare word centres
		s = ParseScreenSpec("builtin:tl"); CHECK(s.corner == Corner::TopLeft);
		s = ParseScreenSpec("main:tr");    CHECK(s.which == "main" && s.corner == Corner::TopRight);
		s = ParseScreenSpec("1:bl");       CHECK(s.which == "1" && s.corner == Corner::BottomLeft);
		s = ParseScreenSpec("2:br");       CHECK(s.corner == Corner::BottomRight);
		s = ParseScreenSpec("2:corner");   CHECK(s.corner == Corner::BottomRight);
		s = ParseScreenSpec("main:center");CHECK(s.corner == Corner::Center);
		s = ParseScreenSpec("main:zz");    CHECK(s.corner == Corner::Center);
	}
	// ---- display choice: laptop panel + an external main display
	{
		std::vector<Display> d = {{{0, 0, 3000, 1700}, false, true}, {{0, 0, 1512, 945}, true, false}}; // [0] external primary, [1] builtin
		auto c = ChooseDisplay(ParseScreenSpec(nullptr), d);
		CHECK(c.index == 1 && std::string(c.kind) == "builtin");           // default: the laptop panel
		c = ChooseDisplay(ParseScreenSpec("main:tl"), d);
		CHECK(c.index == 0 && std::string(c.kind) == "main");
		c = ChooseDisplay(ParseScreenSpec("1:tl"), d);
		CHECK(c.index == 1 && std::string(c.kind) == "index");
		c = ChooseDisplay(ParseScreenSpec("7:tl"), d);
		CHECK(c.index == 0 && c.ignored);                                   // unknown index: ignored, primary
		c = ChooseDisplay(ParseScreenSpec("-1:tl"), d);
		CHECK(c.ignored && c.index == 0);
		c = ChooseDisplay(ParseScreenSpec("x:tl"), d);
		CHECK(c.ignored);
		std::vector<Display> nob = {{{0, 0, 2560, 1440}, false, true}};     // no builtin (a desktop)
		c = ChooseDisplay(ParseScreenSpec("builtin"), nob);
		CHECK(c.index == 0 && std::string(c.kind) == "main (no builtin)");
		CHECK(ChooseDisplay(ParseScreenSpec(nullptr), {}).index == 0);       // no display at all: no crash
	}
	// ---- fullscreen on the chosen display (12-15: fullscreen runs opened on the external primary display)
	{
		CHECK(!PlaceBeforeFullscreen(nullptr) && !PlaceBeforeFullscreen("") && PlaceBeforeFullscreen("builtin") && PlaceBeforeFullscreen("builtin:tl"));
		std::vector<Display> d = {{{0, 0, 3840, 2160}, false, true}, {{-1512, 0, 1512, 945}, true, false}};
		auto c = ChooseDisplay(ParseScreenSpec("builtin"), d);
		CHECK(c.index == 1);                                                   // external main + panel: builtin picks the panel
		c = ChooseDisplay(ParseScreenSpec("builtin:tl"), d);
		CHECK(c.index == 1 && std::string(c.kind) == "builtin");
		const auto placed = PlaceRect(d[1].usable, 1920, 1080, 40, Corner::TopLeft, -1); // builtin:tl + NPS5_WINDOW_PERCENT=40
		CHECK(placed.rect.x == -1512 && placed.rect.w == 604 && placed.rect.x + placed.rect.w <= 0); // wholly on the panel, not on [0]
	}
	// ---- percent
	CHECK(ParsePercent(nullptr) == 33 && ParsePercent("") == 33 && ParsePercent("50") == 50 && ParsePercent("100") == 100);
	CHECK(ParsePercent("0") == 33 && ParsePercent("101") == 33 && ParsePercent("5x") == 33 && ParsePercent("-3") == 33);
	// ---- rectangles on a 1512x945 usable area, guest 1920x1080, 33 %: 498x280
	{
		const Rect u {0, 0, 1512, 945};
		auto p = PlaceRect(u, 1920, 1080, 33, Corner::TopLeft, -1);
		CHECK(p.rect == (Rect {0, 28, 498, 280}));
		p = PlaceRect(u, 1920, 1080, 33, Corner::TopRight, -1);
		CHECK(p.rect == (Rect {1014, 28, 498, 280}));
		p = PlaceRect(u, 1920, 1080, 33, Corner::BottomLeft, -1);
		CHECK(p.rect == (Rect {0, 665, 498, 280}));
		p = PlaceRect(u, 1920, 1080, 33, Corner::BottomRight, -1);
		CHECK(p.rect == (Rect {1014, 665, 498, 280}));
		p = PlaceRect(u, 1920, 1080, 33, Corner::Center, -1);
		CHECK(p.rect == (Rect {507, 332, 498, 280}));
		// stacking slots: pitch 308, 3 rows, 3 columns
		p = PlaceRect(u, 1920, 1080, 33, Corner::TopLeft, 0);   CHECK(p.rect == (Rect {0, 28, 498, 280}) && p.slot == 0);
		p = PlaceRect(u, 1920, 1080, 33, Corner::TopLeft, 1);   CHECK(p.rect == (Rect {0, 336, 498, 280}));
		p = PlaceRect(u, 1920, 1080, 33, Corner::TopLeft, 3);   CHECK(p.rect == (Rect {498, 28, 498, 280}));
		p = PlaceRect(u, 1920, 1080, 33, Corner::TopLeft, 4);   CHECK(p.rect == (Rect {498, 336, 498, 280}));
		p = PlaceRect(u, 1920, 1080, 33, Corner::TopLeft, 9);   CHECK(p.rect == (Rect {0, 28, 498, 280})); // wraps over the columns
		// a lone window keeps the place it asked for (NPS5_WINDOW_SCREEN=1:center put it top-left); later windows stack
		p = PlaceRect(u, 1920, 1080, 33, Corner::Center, 0);    CHECK(p.rect == (Rect {507, 332, 498, 280}) && p.slot == 0);
		p = PlaceRect(u, 1920, 1080, 33, Corner::BottomRight, 0); CHECK(p.rect == (Rect {1014, 665, 498, 280}));
		p = PlaceRect(u, 1920, 1080, 33, Corner::Center, 1);    CHECK(p.rect == (Rect {0, 336, 498, 280}));
		// 100 %: height bound wins for a 16:10 area (bound 1512x945 contains 1680 wide? 1512*1080/1920=850 < 945: width bound)
		p = PlaceRect(u, 1920, 1080, 100, Corner::Center, -1);
		CHECK(p.rect == (Rect {0, 47, 1512, 850}));
		// a tall guest picture: the height bound wins
		p = PlaceRect(u, 1080, 1920, 33, Corner::TopLeft, -1);  // bound 499x311: wh = 499*1920/1080 = 887 > 311 -> 311, ww = 311*1080/1920 = 174
		CHECK(p.rect.h == 311 && p.rect.w == 174);
		// tiny areas keep the floors 320x180
		p = PlaceRect({0, 0, 400, 300}, 1920, 1080, 10, Corner::TopLeft, -1);
		CHECK(p.rect.w == 320 && p.rect.h == 180);
		// non-zero origin (a display to the right)
		p = PlaceRect({1512, 0, 2560, 1415}, 1920, 1080, 33, Corner::TopLeft, -1);
		CHECK(p.rect.x == 1512 && p.rect.y == 28);
	}
	// ---- the log text tools parse
	CHECK(FormatPlacement(1, "builtin", PlaceRect({0, 0, 1512, 945}, 1920, 1080, 33, Corner::TopLeft, -1)) ==
	      "[window] display 1 (builtin) at 0,28 size 498x280 slot -1");
	// ---- sweep: the window always fits inside the usable area (width/height at least the floors) and never has a zero size
	for (int uw : {800, 1280, 1512, 1920, 3008}) for (int uh : {600, 800, 945, 1080, 1692}) for (long pc : {1L, 25L, 33L, 60L, 100L})
		for (int gw : {1280, 1920, 3840}) {
			const int gh = gw * 9 / 16;
			for (auto c : {Corner::TopLeft, Corner::TopRight, Corner::BottomLeft, Corner::BottomRight, Corner::Center}) {
				const auto p = PlaceRect({100, 50, uw, uh}, gw, gh, pc, c, -1);
				CHECK(p.rect.w >= 1 && p.rect.h >= 1);
				if (p.rect.w <= uw && p.rect.h <= uh) CHECK(p.rect.x >= 100 && p.rect.x + p.rect.w <= 100 + uw);
			}
		}
	std::printf(g_fail == 0 ? "KeelScreenTests: ok\n" : "KeelScreenTests: %d FAILED\n", g_fail);
	return g_fail == 0 ? 0 : 1;
}
