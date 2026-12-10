#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_MESSAGES_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_MESSAGES_H_

// psmetal: the message after a settings key (flowers, GI, foliage, cheats) and the help panel of key 4,
// as Core Animation layers over the picture: no GPU work of ours, in no frame dump. The words are the
// shared code's (host_gpu/renderer/sceneSkip.h).

#include "graphics/host_gpu/renderer/sceneSkip.h"

#include <cstddef>
#ifdef __OBJC__
#import <QuartzCore/QuartzCore.h>
#endif

namespace Libs::Graphics::Psm::Messages {

// What to show now.
struct View {
	char                 toast[2][96] {};
	float                toast_alpha = 0; // 0: none
	SceneSkip::PanelText panel[SceneSkip::kPanelMaxLines] {};
	size_t               panel_lines = 0;
	float                panel_alpha = 0;
};

// Every flip (any thread): starts the messages once a key that can show one is on.
void FrameEnd();
// The layers of a view, in `root` (a layer of the whole picture, origin at the bottom left). Main
// thread. The ones of the last view go.
#ifdef __OBJC__
void Show(CALayer* root, const View& view);
#endif

} // namespace Libs::Graphics::Psm::Messages

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_MESSAGES_H_
