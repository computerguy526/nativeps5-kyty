// The window's title (window/windowTitle.h) and what the compile status makes of it (compileProgress.h). No window. Standalone:
//   clang++ -std=c++20 -O2 -Isrc tests/WindowTitleTests.cpp -o /tmp/title && /tmp/title
// CMake target: window_title_tests.
#include "graphics/compileProgress.h"
#include "graphics/presentation/window/windowTitle.h"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace Libs::Graphics;

static int g_checks = 0, g_failed = 0;
static void Is(int line, const std::string& got, const std::string& want) {
	g_checks++;
	if (got != want) {
		g_failed++;
		std::printf("FAILED line %d: '%s', not '%s'\n", line, got.c_str(), want.c_str());
	}
}
#define IS(got, want) Is(__LINE__, got, want)
static const char* Bool(bool b) { return b ? "yes" : "no"; }

int main() {
	// The version and the name; what is missing is left out.
	IS(WindowTitle::Play("v2.0.0", "A Game"), "NativePS5 v2.0.0 - A Game");
	IS(WindowTitle::Play("v2.0.0", "A Game: Part 2's End"), "NativePS5 v2.0.0 - A Game: Part 2's End");
	IS(WindowTitle::Play("v2.0.0", nullptr), "NativePS5 v2.0.0");
	IS(WindowTitle::Play("v2.0.0", ""), "NativePS5 v2.0.0");
	IS(WindowTitle::Play(nullptr, "A Game"), "NativePS5 - A Game");
	IS(WindowTitle::Play("", ""), "NativePS5");
	IS(WindowTitle::Play(nullptr, nullptr), "NativePS5");
	const auto play = WindowTitle::Play("v2.0.0", "A Game");
	IS(Bool(play.find("\xE2\x80\x94") != std::string::npos), "no"); // a plain hyphen, no em dash
	IS(Bool(play.find("fps") != std::string::npos), "no");

	// The frame rate, when it is asked for.
	IS(play + WindowTitle::Speed(60.0, nullptr), "NativePS5 v2.0.0 - A Game - fps: 60, 16.7 ms");
	IS(play + WindowTitle::Speed(29.97, "30 fps"), "NativePS5 v2.0.0 - A Game - fps: 30, 33.4 ms, limit 30 fps");
	IS(WindowTitle::Speed(0.0, ""), " - fps: 0");
	IS(WindowTitle::Speed(-1.0, nullptr), " - fps: 0");

	// Off unless the word says 1 (the first look at it decides; the menu turns it).
	IS(Bool(WindowTitle::SpeedAsked(nullptr)), "no");
	IS(Bool(WindowTitle::SpeedAsked("")), "no");
	IS(Bool(WindowTitle::SpeedAsked("0")), "no");
	IS(Bool(WindowTitle::SpeedAsked("1")), "yes");
	unsetenv("NPS5_SHOW_FPS");
	IS(Bool(WindowTitle::SpeedShown()), "no");
	WindowTitle::SpeedShown() = !WindowTitle::SpeedShown();
	IS(Bool(WindowTitle::SpeedShown()), "yes");

	// Loading before the first frame, whatever the title will be; afterwards the title, and what is being compiled.
	IS(CompileProgress::ComposeTitle(play, {}, false, 0), "NativePS5 - loading.");
	IS(CompileProgress::ComposeTitle(play, {.live = 1}, false, 500), "NativePS5 - loading..");
	IS(CompileProgress::ComposeTitle(play, {}, true, 500), play);
	IS(CompileProgress::ComposeTitle(play, {.live = 2}, true, 500), play + " - compiling shader (live) 2");
	IS(CompileProgress::ValidUtf8Title(WindowTitle::Play("v2.0.0", "A\xFFGame")), "NativePS5 v2.0.0 - A\xEF\xBF\xBDGame");

	std::printf("WindowTitleTests: %d checks, %d failed\n", g_checks, g_failed);
	return g_failed == 0 ? 0 : 1;
}
