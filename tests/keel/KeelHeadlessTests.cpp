// KEEL_HEADLESS window flag helpers. Standalone: clang++ -std=c++20 -I../../src -I/opt/homebrew/include KeelHeadlessTests.cpp
#include "graphics/presentation/window/headlessFlags.h"

#include <cstdio>

static int g_fail = 0, g_n = 0;
#define CHECK(x) do { ++g_n; if (!(x)) { ++g_fail; std::printf("FAILED %s:%d %s\n", __FILE__, __LINE__, #x); } } while (0)

int main() {
	CHECK(!HeadlessRequested(nullptr) && !HeadlessRequested("") && !HeadlessRequested("0"));
	CHECK(HeadlessRequested("1") && HeadlessRequested("yes") && HeadlessRequested("00"));
	const uint32_t base = static_cast<uint32_t>(SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_FULLSCREEN | SDL_WINDOW_HIGH_PIXEL_DENSITY);
	CHECK(HeadlessWindowFlags(base, false) == base); // default untouched
	const uint32_t h = HeadlessWindowFlags(base, true);
	CHECK((h & static_cast<uint32_t>(SDL_WINDOW_VULKAN)) == 0);
	CHECK((h & static_cast<uint32_t>(SDL_WINDOW_FULLSCREEN)) == 0);
	CHECK((h & static_cast<uint32_t>(SDL_WINDOW_HIDDEN)) != 0);
	CHECK((h & static_cast<uint32_t>(SDL_WINDOW_RESIZABLE)) != 0 && (h & static_cast<uint32_t>(SDL_WINDOW_HIGH_PIXEL_DENSITY)) != 0);
	std::printf("keel headless: %d checks, %d failed\n", g_n, g_fail);
	return g_fail != 0;
}
