#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_MESSAGES_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_MESSAGES_H_

// psmetal: the message after a settings key (flowers, GI, foliage, cheats), the help panel of key 4, the
// performance overlay (F2) and an unlocked trophy, as Core Animation layers over the picture: no GPU work of ours, in no frame dump. The words are the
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
	char                 speed[2][96] {}; // the performance overlay (F2), top right; empty: off
	char                 trophy[2][96] {}; // an unlocked trophy, below it; empty: none
	char                 dialog[2][96] {}; // a window of the system's that the game waits for, in the middle; empty: none
};

// An error or sign-in window of the system's (libs/dialog.h): said for a few seconds, then closed, as a player would: the
// game waits until it is. seconds: a clock that only goes on.
void DialogView(View& view, double seconds);

// The performance overlay's numbers: feed it the presented frames, it gives the rate of the last
// half second or more.
class Speed {
public:
	// seconds: a clock that only goes on. True: `fps` is new.
	bool Update(uint64_t presents, double seconds) {
		if (m_since < 0) {
			m_presents = presents;
			m_since    = seconds;
			return false;
		}
		if (seconds - m_since < 0.5) {
			return false;
		}
		fps        = static_cast<double>(presents - m_presents) / (seconds - m_since);
		m_presents = presents;
		m_since    = seconds;
		return true;
	}
	void   Reset() { m_since = -1; }
	double fps = 0;

private:
	uint64_t m_presents = 0;
	double   m_since    = -1;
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
