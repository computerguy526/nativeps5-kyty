#ifndef EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_MACOSQUIT_H_
#define EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_MACOSQUIT_H_

namespace Libs::Graphics {

// macOS: makes Quit from the Dock (the quit Apple Event), Cmd+Q and the application menu end the
// application the way closing the window does (hostQuit.h: latch + SDL_EVENT_QUIT), whatever
// NSApplication's delegate does with it. Main thread, after SDL's video init; idempotent. No-op
// elsewhere. KYTY_DOCK_QUIT=0 leaves AppKit's own handling (off switch).
void MacosQuitInstall();

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_PRESENTATION_WINDOW_MACOSQUIT_H_
