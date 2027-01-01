#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_WINDOWTITLE_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_WINDOWTITLE_H_

// nps5: the window's title while a game runs, in one header so that tests/WindowTitleTests.cpp can run it alone:
//   NativePS5 v2.0.0 - <the game's name>
// The launcher says both (NPS5_VERSION, NPS5_WINDOW_TITLE_NAME); what it does not say is left out. Until the first
// frame the title is compileProgress.h's LoadingTitle(). The frame rate is shown only when asked for: NPS5_SHOW_FPS=1,
// or the menu bar's "Frame Rate in Window Title".
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace Libs::Graphics::WindowTitle {

[[nodiscard]] inline std::string Play(const char* version, const char* name) {
	std::string text = "NativePS5";
	if (version != nullptr && version[0] != '\0') {
		text += std::string(" ") + version;
	}
	if (name != nullptr && name[0] != '\0') {
		text += std::string(" - ") + name;
	}
	return text;
}

// What is added to it when the frame rate is shown. (Scripts look for "fps: <number>" in a log of the titles.)
[[nodiscard]] inline std::string Speed(double fps, const char* limit) {
	char text[96];
	if (fps > 0.0) {
		std::snprintf(text, sizeof(text), " - fps: %.0f, %.1f ms", fps, 1000.0 / fps);
	} else {
		std::snprintf(text, sizeof(text), " - fps: 0");
	}
	return limit != nullptr && limit[0] != '\0' ? std::string(text) + ", limit " + limit : text;
}

[[nodiscard]] inline bool SpeedAsked(const char* word) {
	return word != nullptr && std::strcmp(word, "1") == 0;
}

// The switch: the window loop reads it once a second, the menu turns it.
inline std::atomic<bool>& SpeedShown() {
	static std::atomic<bool> shown {SpeedAsked(std::getenv("NPS5_SHOW_FPS"))};
	return shown;
}

} // namespace Libs::Graphics::WindowTitle

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_WINDOWTITLE_H_
