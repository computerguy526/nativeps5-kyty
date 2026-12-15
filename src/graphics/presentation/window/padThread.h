#ifndef KYTY_WINDOW_PAD_THREAD_H_
#define KYTY_WINDOW_PAD_THREAD_H_

#include "keel/host/frame_qos.h"

#include <SDL3/SDL.h>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>

namespace Libs::Graphics {

class PadThread {
public:
	// This range includes hotplug and remap. A single consumer keeps them ordered
	// with buttons, axes, touch and IMU, including events queued before RunBegin.
	static constexpr Uint32 First = SDL_EVENT_GAMEPAD_AXIS_MOTION;
	static constexpr Uint32 Last  = SDL_EVENT_GAMEPAD_STEAM_HANDLE_UPDATED;

	void Start(void (*dispatch)(SDL_Event&), void (*tick)()) {
		const char* value = std::getenv("KEEL_PAD_THREAD");
		if (!value || std::strcmp(value, "1") != 0 || Running()) return;

		worker = std::jthread([dispatch, tick](std::stop_token stop) {
			Keel::Host::ApplyFrameQos(Keel::Host::FrameThread::PadInput);
			constexpr int batch = 64;
			SDL_Event events[batch];
			while (!stop.stop_requested()) {
				// HIDAPI may need an explicit update while the window pump is stalled.
				// Never enter Controller from an SDL watch under SDL's joystick lock.
				SDL_UpdateGamepads();
				const int n = SDL_PeepEvents(events, batch, SDL_GETEVENT, First, Last);
				for (int i = 0; i < n; ++i) dispatch(events[i]);
				tick();
				if (n < batch) std::this_thread::sleep_for(std::chrono::microseconds(500));
			}
		});
	}

	// Start, Stop, Running and WaitEvent are window-thread only.
	void Stop() { worker = std::jthread {}; }
	bool Running() const { return worker.joinable(); }

	bool WaitEvent(SDL_Event* event, int timeout) const {
		if (!Running()) return SDL_WaitEventTimeout(event, timeout);

		// A null destination pumps AppKit and waits without stealing pad events.
		// Remove only the first non-pad type, even if the worker drains the queue
		// between peek and get. A pad-only wake can end this window step early.
		if (!SDL_WaitEventTimeout(nullptr, timeout)) return false;
		SDL_Event pending[8];
		const int n = SDL_PeepEvents(pending, 8, SDL_PEEKEVENT, SDL_EVENT_FIRST, SDL_EVENT_LAST);
		for (int i = 0; i < n; ++i) {
			const auto type = pending[i].type;
			if (type < First || type > Last) {
				return SDL_PeepEvents(event, 1, SDL_GETEVENT, type, type) == 1;
			}
		}
		return false;
	}

private:
	std::jthread worker;
};

extern PadThread g_pad_thread;
void HostInputPollGamepad();

} // namespace Libs::Graphics

#endif
