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
	char                 speed[5][96] {}; // the performance overlay (F2), top right; empty: off
	char                 trophy[2][96] {}; // an unlocked trophy, below it; empty: none
	const void*          trophy_icon = nullptr; // its picture (an NSImage that somebody else keeps)
	char                 dialog[2][96] {}; // a window of the system's that the game waits for, in the middle; empty: none
	char                 stall[3][128] {}; // the stall supervisor's message (keel/stall.h), in the middle; empty: none
};

// An error or sign-in window of the system's (libs/dialog.h): said for a few seconds, then closed, as a player would: the
// game waits until it is. seconds: a clock that only goes on.
void DialogView(View& view, double seconds);

// The performance overlay's numbers: feed it the presented frames and the time the GPU was busy, it gives those of
// the last half second or more.
class Speed {
public:
	// seconds: a clock that only goes on. True: they are new.
	bool Update(uint64_t presents, double seconds, uint64_t gpu_ns = 0) {
		if (m_since < 0) {
			m_presents = presents;
			m_gpu_ns   = gpu_ns;
			m_since    = seconds;
			return false;
		}
		if (seconds - m_since < 0.5) {
			return false;
		}
		const auto frames = static_cast<double>(presents - m_presents);
		fps               = frames / (seconds - m_since);
		gpu_ms            = frames > 0 ? static_cast<double>(gpu_ns - m_gpu_ns) / 1e6 / frames : 0;
		m_presents        = presents;
		m_gpu_ns          = gpu_ns;
		m_since           = seconds;
		return true;
	}
	void   Reset() { m_since = -1; }
	double fps = 0, gpu_ms = 0; // frames a second; of the GPU for one

private:
	uint64_t m_presents = 0, m_gpu_ns = 0;
	double   m_since    = -1;
};

// The overlay's text. memory: bytes, of `limit` (0: none); picture, window: width << 32 | height.
struct Numbers {
	double   fps = 0, gpu_ms = 0;
	uint64_t memory = 0, limit = 0, picture = 0, window = 0;
	const char* frame_limit = nullptr; // the label of Ctrl+F2's frame-rate limit (videoOut.h); null: none
};
void SpeedText(View& view, const Numbers& numbers, bool details);

// Every flip (any thread): starts the messages once a key that can show one is on.
void FrameEnd();
// The stall supervisor's message (any thread; the main thread shows it at its next tick, also while the game and the GPU are idle).
// line1 null: it goes.
void ShowStall(const char* line1, const char* line2, const char* line3);
// What is shown now (tests): false when nothing.
bool StallText(char (&out)[3][128]);
// The layers of a view, in `root` (a layer of the whole picture, origin at the bottom left). Main
// thread. The ones of the last view go.
#ifdef __OBJC__
void Show(CALayer* root, const View& view);
#endif

} // namespace Libs::Graphics::Psm::Messages

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_MESSAGES_H_
