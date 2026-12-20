#include "graphics/presentation/window.h"

#include "common/assert.h"
#include "common/common.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/flightRec.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "common/timer.h"
#include "graphics/compileProgress.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cheatKeys.h"
#include "graphics/host_gpu/renderer/hostKeyRoute.h"
#include "graphics/host_gpu/renderer/patchLiveKey.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/sceneSkip.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/presentation/autoCap.h"
#include "graphics/presentation/performanceOverlay.h"
#include "graphics/presentation/renderDoc.h"
#include "graphics/presentation/systemOverlay.h"
#include "graphics/presentation/videoOut.h"
#include "graphics/presentation/window/eventDrain.h"
#include "graphics/presentation/window/gamepadSensorDispatch.h"
#include "graphics/presentation/window/gamepadTouchDispatch.h"
#include "graphics/presentation/window/hostInput.h"
#include "graphics/presentation/window/macosMenu.h"
#include "graphics/presentation/window/macosQuit.h"
#include "graphics/presentation/window/hostQuit.h"
#include "graphics/presentation/window/padFocus.h"
#include "graphics/presentation/window/padThread.h"
#include "graphics/presentation/window/windowInternal.h"
#include "graphics/psm/psm_capture.h"
#include "graphics/presentation/window/windowTitle.h"
#include "keel/host.h"
#include "keel/host/frame_qos.h"
#include "keel/host/keys.h"
#include "keel/host/screen.h"
#include "keel/host/signpost.h"
#include "libs/controller.h"
#include "libs/wheelHost.h"
#include "loader/systemContent.h"

#include <SDL3/SDL.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <memory>
#include <mutex>
#include <objc/message.h>
#include <objc/runtime.h>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include <vulkan/vk_platform.h>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <dxgi1_6.h>
#include <wrl/client.h>
#endif

#include "stb_image.h"

// IWYU pragma: no_include <intrin.h>

#define KYTY_DBG_INPUT

namespace Libs::Graphics {

struct EventKeyboard {
	bool     down;
	bool     up;
	bool     pressed;
	bool     released;
	bool     repeat;
	int      scan_code;
	int      key_code;
	uint16_t mod;
	double   timestamp_seconds;
};


static Controller::Axis ControllerAxisFromSdl(int axis_id) {
	switch (axis_id) {
		case SDL_GAMEPAD_AXIS_LEFTX: return Controller::Axis::LeftX;
		case SDL_GAMEPAD_AXIS_LEFTY: return Controller::Axis::LeftY;
		case SDL_GAMEPAD_AXIS_RIGHTX: return Controller::Axis::RightX;
		case SDL_GAMEPAD_AXIS_RIGHTY: return Controller::Axis::RightY;
		case SDL_GAMEPAD_AXIS_LEFT_TRIGGER: return Controller::Axis::TriggerLeft;
		case SDL_GAMEPAD_AXIS_RIGHT_TRIGGER: return Controller::Axis::TriggerRight;
		default: return Controller::Axis::AxisMax;
	}
}

static bool ControllerAxisIsTrigger(int axis_id) {
	return axis_id == SDL_GAMEPAD_AXIS_LEFT_TRIGGER ||
	       axis_id == SDL_GAMEPAD_AXIS_RIGHT_TRIGGER;
}

static int ControllerAxisValueFromSdl(int axis_id, int axis_value) {
	return ControllerAxisIsTrigger(axis_id)
	           ? Controller::controller_get_axis(0, SDL_JOYSTICK_AXIS_MAX, axis_value)
	           : Controller::controller_get_axis(SDL_JOYSTICK_AXIS_MIN, SDL_JOYSTICK_AXIS_MAX,
	                                             axis_value);
}

struct EventMouse {
	bool   down;
	bool   up;
	bool   left;
	bool   middle;
	bool   right;
	bool   x1;
	bool   x2;
	bool   touch;
	bool   pressed;
	bool   released;
	int    num_of_clicks;
	bool   wheel;
	int    x;
	int    y;
	bool   motion;
	int    motion_x;
	int    motion_y;
	double timestamp_seconds;
};

struct EventFinger {
	bool   down;
	bool   up;
	bool   motion;
	int    touch_id;
	int    finger_id;
	float  x;
	float  y;
	float  dx;
	float  dy;
	float  pressure;
	double timestamp_seconds;
};

struct EventController {
	int    id;
	int    button;
	int    axis_id;
	int    axis_value;
	bool   down;
	bool   up;
	bool   added;
	bool   removed;
	bool   remapped;
	bool   axis;
	bool   pressed;
	bool   released;
	double timestamp_seconds;
};

namespace {

std::unique_ptr<WindowContext> g_window;
Common::Mutex                  g_luminance_mutex;
DisplayLuminance               g_luminance;

} // namespace

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
// A factory caches output descriptions, so each query creates a new one.
static bool GetOutputDesc(HMONITOR monitor, DXGI_OUTPUT_DESC1* desc) {
	Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
	Microsoft::WRL::ComPtr<IDXGIAdapter1> adapter;
	Microsoft::WRL::ComPtr<IDXGIOutput>   output;
	Microsoft::WRL::ComPtr<IDXGIOutput6>  output6;
	if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
		return false;
	}
	for (UINT a = 0; factory->EnumAdapters1(a, &adapter) == S_OK; a++) {
		for (UINT o = 0; adapter->EnumOutputs(o, &output) == S_OK; o++) {
			if (SUCCEEDED(output.As(&output6)) && SUCCEEDED(output6->GetDesc1(desc)) &&
			    desc->Monitor == monitor) {
				return true;
			}
		}
	}
	return false;
}

// The DXGI values include the monitor's calibration profile when one exists.
static void RefreshDisplayLuminance(SDL_Window* window) {
	auto* hwnd = static_cast<HWND>(SDL_GetPointerProperty(
	    SDL_GetWindowProperties(window), SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));

	DXGI_OUTPUT_DESC1 desc {};
	DisplayLuminance  luminance;
	if (GetOutputDesc(MonitorFromWindow(hwnd, MONITOR_DEFAULTTOPRIMARY), &desc) &&
	    desc.MaxLuminance > 0.0f && desc.MaxFullFrameLuminance > 0.0f) {
		luminance = {desc.MaxFullFrameLuminance, desc.MaxLuminance, desc.MinLuminance};
	}
	LOGF("Display luminance: max full frame = %g, max = %g, min = %g nits\n",
	     luminance.max_full_frame, luminance.max, luminance.min);
	Common::LockGuard lock(g_luminance_mutex);
	g_luminance = luminance;
}
#else
static void RefreshDisplayLuminance(SDL_Window* /*window*/) {}
#endif


static void GameEventQuit(WindowLoopState& game) {
	LOGF("Event: quit\n");

	game.need_exit = true;
}

static void GameEventTerminate(WindowLoopState& game) {
	LOGF("Event: terminate\n");

	game.need_exit = true;
}

static void ToggleDesktopFullscreen() {
	if (g_window == nullptr || g_window->window == nullptr) {
		return;
	}

	const auto flags = static_cast<uint32_t>(SDL_GetWindowFlags(g_window->window));
	const bool fullscreen = (flags & SDL_WINDOW_FULLSCREEN) != 0u;
	if (!SDL_SetWindowFullscreen(g_window->window, !fullscreen)) {
		LOGF("Toggle fullscreen failed: %s\n", SDL_GetError());
	}
}

#if defined(__APPLE__)
// The host application exports nps5_framerate_hotkey (NPS5_FRAMERATE_HOTKEY, live frame-rate floor
// cycle); without it (a host without that module) the key does nothing.
static void CallHostFramerateHotkey() {
	static const auto hotkey =
	    reinterpret_cast<void (*)()>(dlsym(RTLD_DEFAULT, "nps5_framerate_hotkey"));
	if (hotkey != nullptr) {
		hotkey();
	}
}
#endif

static void GameEventKeyboard(const EventKeyboard& key) {
	static SDL_Keycode fullscreen_key = SDLK_UNKNOWN;

#ifdef KYTY_DBG_INPUT
	LOGF("Key: time = %.04f, %s%s, %s%s, %s, scan = %d, key = %d, mod = %04" PRIx16 "\n",
	     key.timestamp_seconds, (key.down ? "down" : ""), (key.up ? "up" : ""),
	     (key.pressed ? "pressed" : ""), (key.released ? "released" : ""),
	     (key.repeat ? "repeat" : ""), key.scan_code, key.key_code, key.mod);
#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS || KYTY_PLATFORM == KYTY_PLATFORM_LINUX
	if (key.down) {
		switch (key.key_code) {
			case SDLK_F1:
				if (!key.repeat) {
					RenderDocRequestCapture();
				}
				break;
			case SDLK_F11:
				if (!key.repeat) {
					ToggleDesktopFullscreen();
				}
				break;
			case SDLK_RETURN:
			case SDLK_KP_ENTER:
				if (!key.repeat && (key.mod & SDL_KMOD_ALT) != 0) {
					ToggleDesktopFullscreen();
					fullscreen_key = key.key_code;
				}
				break;
			default: break;
		}
	}

#endif

	const bool fullscreen_key_event =
	    fullscreen_key != SDLK_UNKNOWN && key.key_code == fullscreen_key;
	if (fullscreen_key_event && key.up) {
		fullscreen_key = SDLK_UNKNOWN;
	}
	if ((key.down || key.up) && !key.repeat && !fullscreen_key_event) {
		HostInputKey(key.key_code, key.down);
	}
}

static void GameEventMouse([[maybe_unused]] const EventMouse& mb) {
#ifdef KYTY_DBG_INPUT
	if (mb.wheel) {
		LOGF("Mouse wheel: time = %.04f, %s[%d, %d]\n", mb.timestamp_seconds,
		     (mb.touch ? "touch, " : ""), mb.x, mb.y);
	} else if (mb.motion) {
		LOGF("Mouse motion: time = %.04f, %s%s%s%s%s%s, [%d, %d], (%d, %d)\n", mb.timestamp_seconds,
		     (mb.left ? "left" : ""), (mb.middle ? "middle" : ""), (mb.right ? "right" : ""),
		     (mb.x1 ? "x1" : ""), (mb.x2 ? "x2" : ""), (mb.touch ? "_touch" : ""), mb.x, mb.y,
		     mb.motion_x, mb.motion_y);
	} else {
		LOGF("Mouse click: time = %.04f, %d, %s%s%s%s%s%s, %s%s, %s%s, [%d, %d]\n",
		     mb.timestamp_seconds, mb.num_of_clicks, (mb.left ? "left" : ""),
		     (mb.middle ? "middle" : ""), (mb.right ? "right" : ""), (mb.x1 ? "x1" : ""),
		     (mb.x2 ? "x2" : ""), (mb.touch ? "_touch" : ""), (mb.down ? "down" : ""),
		     (mb.up ? "up" : ""), (mb.pressed ? "pressed" : ""), (mb.released ? "released" : ""),
		     mb.x, mb.y);
	}
#endif

	if (mb.down || mb.up) {
		uint8_t mouse_button = 0;
		if (mb.left) {
			mouse_button = SDL_BUTTON_LEFT;
		} else if (mb.middle) {
			mouse_button = SDL_BUTTON_MIDDLE;
		} else if (mb.right) {
			mouse_button = SDL_BUTTON_RIGHT;
		} else if (mb.x1) {
			mouse_button = SDL_BUTTON_X1;
		} else if (mb.x2) {
			mouse_button = SDL_BUTTON_X2;
		}

		HostInputMouseButton(mouse_button, mb.down);
		if (!mb.touch && mb.left) {
			HostInputMouseTouchPad(mb.down, static_cast<float>(mb.x), static_cast<float>(mb.y));
		}
	} else if (mb.motion && !mb.touch) {
		if (mb.left) {
			HostInputMouseTouchPadMove(static_cast<float>(mb.x), static_cast<float>(mb.y));
		} else {
			HostInputMouseMotion(static_cast<float>(mb.x), static_cast<float>(mb.y));
		}
	}
}

static void GameEventFinger([[maybe_unused]] const EventFinger& f) {
#ifdef KYTY_DBG_INPUT
	if (f.motion) {
		LOGF("Finger motion: time = %.04f, %d, %d, (x,y) = [%f, %f], (dx,dy) = [%f, %f], pressure "
		     "= %f\n",
		     f.timestamp_seconds, f.touch_id, f.finger_id, f.x, f.y, f.dx, f.dy, f.pressure);
	} else {
		LOGF("Finger press: time = %.04f, %d, %d, %s%s, (x,y) = [%f, %f], (dx,dy) = [%f, %f], "
		     "pressure = %f\n",
		     f.timestamp_seconds, f.touch_id, f.finger_id, (f.down ? "down" : ""),
		     (f.up ? "up" : ""), f.x, f.y, f.dx, f.dy, f.pressure);
	}
#endif
}

static void GameEventController([[maybe_unused]] const EventController& f) {
	// A new mapping changes how SDL translates the device. SDL sends no release or neutral axis
	// events for the old mapping, so input held on the active controller would stay stuck.
	if (f.remapped) {
		if (Controller::GetActiveControllerId() == f.id) {
			Controller::ResetInputState();
		}
		return;
	}

#ifdef KYTY_DBG_INPUT
	if (f.added || f.removed) {
		LOGF("Controller %s: %d, time = %.04f\n", (f.added ? "added" : "removed"), f.id,
		     f.timestamp_seconds);
	} else if (f.axis) {
		LOGF("Controller axis: %d, axis = %d, value = %d, time = %.04f\n", f.id, f.axis_id,
		     f.axis_value, f.timestamp_seconds);
	} else {
		LOGF("Controller button: "
		     "%d, %s%s, %s%s, button = %d, time = %.04f\n",
		     f.id, (f.down ? "down" : ""), (f.up ? "up" : ""), (f.pressed ? "pressed" : ""),
		     (f.released ? "released" : ""), f.button, f.timestamp_seconds);
	}
#endif

	if (f.added) {
		// A wheel, pedal set or shifter that SDL also maps as a gamepad would drive the pad too.
		if (Wheel::IsBoundDevice(SDL_GetJoystickVendorForID(f.id),
		                         SDL_GetJoystickProductForID(f.id))) {
			LOGF("Controller: gamepad %d is bound to the wheel; not used as a pad\n", f.id);
			return;
		}
		auto* pad = SDL_OpenGamepad(f.id);
		if (pad == nullptr) {
			LOGF("Controller: ignoring gamepad %d that could not be opened: %s\n", f.id,
			     SDL_GetError());
			return;
		}
		int id = SDL_GetJoystickID(SDL_GetGamepadJoystick(pad));
		Controller::Connect(id);
	}

	if (f.removed) {
		HostInputDisconnectGamepad(f.id);
		if (auto* pad = SDL_GetGamepadFromID(f.id); pad != nullptr) {
			Controller::Disconnect(f.id);
			SDL_CloseGamepad(pad);
		}
	}

	if (f.down) {
		Controller::PadPressed(f.id);
	}
	if (f.down || f.up) {
		HostInputPadButton(f.id, f.button, f.down);
	}

	if (f.axis) {
		if (f.axis_id == SDL_GAMEPAD_AXIS_LEFT_TRIGGER ||
		    f.axis_id == SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) {
			HostInputPadTrigger(f.id, f.axis_id == SDL_GAMEPAD_AXIS_LEFT_TRIGGER,
			                    ControllerAxisValueFromSdl(f.axis_id, f.axis_value));
		} else if (const auto axis = ControllerAxisFromSdl(f.axis_id);
		           axis != Controller::Axis::AxisMax) {
			const int value = ControllerAxisValueFromSdl(f.axis_id, f.axis_value);
			if ((f.axis_id == SDL_GAMEPAD_AXIS_LEFTX || f.axis_id == SDL_GAMEPAD_AXIS_LEFTY) &&
			    HostInputGamepadAxis(f.id, f.axis_id == SDL_GAMEPAD_AXIS_LEFTX, value)) {
				return;
			}
			Controller::SetAxis(f.id, axis, value);
		}
	}
}

static void GameEventLowMemory() {
	LOGF("Event: low_memory\n");
}

/// Resizes the drawable surface to the given pixel dimensions.
/// Sets `minimized = false` on a positive size; sets `minimized = true` and returns early on a
/// nonpositive one.
void WindowContext::Resize(int new_width, int new_height) {
	if (new_width <= 0 || new_height <= 0) {
		LOGF("WindowContext::Resize(): ignoring nonpositive resize request (%dx%d); window is "
		     "likely minimized/hidden\n",
		     new_width, new_height);
		minimized.store(true, std::memory_order_release);
		return;
	}
	Common::LockGuard lock(mutex);
	graphic_ctx.screen_width  = static_cast<uint32_t>(new_width);
	graphic_ctx.screen_height = static_cast<uint32_t>(new_height);
	minimized.store(false, std::memory_order_release);
}

/// Queries the current drawable pixel size from SDL and calls Resize() to clear `minimized`.
/// Skips the call when the window is still minimised or SDL reports a non-positive size.
void WindowContext::RefreshSizeFromWindow() {
	if (SDL_GetWindowFlags(window) & SDL_WINDOW_MINIMIZED) {
		return;
	}
	int width  = 0;
	int height = 0;
	if (SDL_GetWindowSizeInPixels(window, &width, &height) && width > 0 && height > 0) {
		Resize(width, height);
	}
}

/// Dispatches a single SDL window event and keeps `minimized` up to date.
/// Sets `minimized = true` on HIDDEN/MINIMIZED or non-positive sizes;
/// clears it on RESTORED/MAXIMIZED, positive PIXEL_SIZE_CHANGED, SHOWN, or EXPOSED.
void WindowContext::ProcessWindowEvent(const SDL_WindowEvent& event) {
	const auto& window_event = event;
	switch (window_event.type) {
		case SDL_EVENT_WINDOW_SHOWN: {
			LOGF("Window %" PRIu32 " shown\n", window_event.windowID);
			RefreshSizeFromWindow();
			break;
		}

		case SDL_EVENT_WINDOW_HIDDEN: {
			LOGF("Window %" PRIu32 " hidden\n", window_event.windowID);
			minimized.store(true, std::memory_order_release);
			break;
		}

		case SDL_EVENT_WINDOW_EXPOSED: {
			LOGF("Window %" PRIu32 " exposed\n", window_event.windowID);
			RefreshSizeFromWindow();
			break;
		}

		case SDL_EVENT_WINDOW_MOVED:
			LOGF("Window %" PRIu32 " moved to %" PRId32 ",%" PRId32 "\n", window_event.windowID,
			     window_event.data1, window_event.data2);
			break;

		case SDL_EVENT_WINDOW_RESIZED:
			LOGF("Window %" PRIu32 " resized to %" PRId32 "x%" PRId32 "\n", window_event.windowID,
			     window_event.data1, window_event.data2);
			if (window_event.data1 <= 0 || window_event.data2 <= 0) {
				LOGF("Window %" PRIu32 " ignoring non-positive resize %" PRId32 "x%" PRId32 "\n",
				     window_event.windowID, window_event.data1, window_event.data2);
				minimized.store(true, std::memory_order_release);
			}
			break;

		case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
			LOGF("Window %" PRIu32 " size changed to %" PRId32 "x%" PRId32 "\n",
			     window_event.windowID, window_event.data1, window_event.data2);

			if (window_event.data1 > 0 && window_event.data2 > 0) {
				Resize(window_event.data1, window_event.data2);
			} else {
				LOGF("Window %" PRIu32 " ignoring non-positive size change %" PRId32 "x%" PRId32
				     "\n",
				     window_event.windowID, window_event.data1, window_event.data2);
				minimized.store(true, std::memory_order_release);
			}

			break;

		case SDL_EVENT_WINDOW_MINIMIZED:
			LOGF("Window %" PRIu32 " minimized\n", window_event.windowID);
			minimized.store(true, std::memory_order_release);
			break;
		case SDL_EVENT_WINDOW_MAXIMIZED:
			LOGF("Window %" PRIu32 " maximized\n", window_event.windowID);
			minimized.store(false, std::memory_order_release);
			// Refresh the cached drawable size in case no PIXEL_SIZE_CHANGED event follows.
			RefreshSizeFromWindow();
			break;
		case SDL_EVENT_WINDOW_RESTORED:
			LOGF("Window %" PRIu32 " restored\n", window_event.windowID);
			minimized.store(false, std::memory_order_release);
			// Refresh the cached drawable size in case no PIXEL_SIZE_CHANGED event follows.
			RefreshSizeFromWindow();
			break;
		case SDL_EVENT_WINDOW_MOUSE_ENTER:
			LOGF("Mouse entered window %" PRIu32 "\n", window_event.windowID);
			break;
		case SDL_EVENT_WINDOW_MOUSE_LEAVE:
			LOGF("Mouse left window %" PRIu32 "\n", window_event.windowID);
			HostInputSetTouchPadMode(false);
			break;
		case SDL_EVENT_WINDOW_FOCUS_GAINED:
			LOGF("Window %" PRIu32 " gained keyboard focus\n", window_event.windowID);
			break;
		case SDL_EVENT_WINDOW_FOCUS_LOST:
			LOGF("Window %" PRIu32 " lost keyboard focus\n", window_event.windowID);
			break;
		case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
			LOGF("Window %" PRIu32 " closed\n", window_event.windowID);
			loop.need_exit = true;
			break;
		case SDL_EVENT_WINDOW_DISPLAY_CHANGED:
		case SDL_EVENT_WINDOW_HDR_STATE_CHANGED: RefreshDisplayLuminance(window); break;
		default:
			LOGF("Window %" PRIu32 " got unknown event %" PRIu32 "\n", window_event.windowID,
			     static_cast<uint32_t>(window_event.type));
			break;
	}
}

void WindowContext::ProcessDisplayEvent(const SDL_DisplayEvent& display) {
	switch (display.type) {
		case SDL_EVENT_DISPLAY_ORIENTATION: {
			LOGF("Display %" PRIu32 " changed orientation to %d - ", display.displayID,
			     static_cast<int>(display.data1));

			switch (display.data1) {
				case SDL_ORIENTATION_UNKNOWN: LOGF("UNKNOWN\n"); break;
				case SDL_ORIENTATION_LANDSCAPE: LOGF("LANDSCAPE\n"); break;
				case SDL_ORIENTATION_LANDSCAPE_FLIPPED: LOGF("LANDSCAPE_FLIPPED\n"); break;
				case SDL_ORIENTATION_PORTRAIT: LOGF("PORTRAIT\n"); break;
				case SDL_ORIENTATION_PORTRAIT_FLIPPED: LOGF("PORTRAIT_FLIPPED\n"); break;
				default: LOGF("???\n");
			}

			break;
		}
		default:
			LOGF("Display %" PRIu32 " got unknown event 0x%" PRIx32 "\n", display.displayID,
			     static_cast<uint32_t>(display.type));
			break;
	}
}

// KEEL_HOST=1: the window-level keys through keel/host/keys.h (tests/keel/KeelKeysTests.cpp pins them against the switch below).
// True: the key is the window's and the game never sees it.
static bool HandleKeelKey(WindowLoopState& game, const SDL_Event& event, bool pressed) {
	namespace K = Keel::Host::Keys;
	KEEL_SIGNPOST_EVENT("key");
#if defined(__APPLE__)
	constexpr bool kApple = true;
#else
	constexpr bool kApple = false;
#endif
	const auto route = K::RouteKey(static_cast<uint32_t>(event.key.key), static_cast<uint16_t>(event.key.mod), pressed,
	                               {kApple, Keel::Host::CaptureHandler() != nullptr});
	if (!route.consumed) {
		return false;
	}
	if (!route.fire) {
		return true;
	}
	switch (route.action) {
		case K::Action::Quit: GameEventQuit(game); break;
		case K::Action::ToggleFullscreen: ToggleDesktopFullscreen(); break;
		case K::Action::FramerateHotkey:
#if defined(__APPLE__)
			if (!event.key.repeat) {
				CallHostFramerateHotkey();
			}
#endif
			break;
		case K::Action::ToggleMouseToJoystick: HostInputToggleMouseToJoystick(); break;
		case K::Action::CycleKeyboardPlayer: Controller::CycleKeyboardPlayer(); break;
		case K::Action::OverlayCycleLimit:
			// as the original: Ctrl cycles the limit (and shows the overlay); a Ctrl press that did not cycle is a Shift or plain press
			if (VideoOut::CycleFrameLimit()) {
				if (!PerformanceOverlayEnabled()) {
					TogglePerformanceOverlay();
				}
			} else if ((event.key.mod & SDL_KMOD_SHIFT) != 0) {
				TogglePerformanceOverlayDetails();
			} else {
				TogglePerformanceOverlay();
			}
			break;
		case K::Action::OverlayDetails: TogglePerformanceOverlayDetails(); break;
		case K::Action::OverlayToggle: TogglePerformanceOverlay(); break;
		case K::Action::Capture:
			if (auto* handler = Keel::Host::CaptureHandler()) {
				handler();
			}
			break;
		case K::Action::Game: return false;
	}
	return true;
}

static void DispatchPadEvent(SDL_Event* event, double time_s);

// The system overlay's input filter keeps unsynchronised session state that the window thread also updates (visibility
// events). With KEEL_PAD_THREAD=1 pad events reach it from the pad worker, so both callers take this lock; it is only
// taken while the worker runs, so the default path is unchanged. The filter body does not call SDL window APIs for pad events.
static std::mutex g_overlay_filter_mutex;
static bool FilterSystemOverlayInput(const SDL_Event& event) {
	if (!g_pad_thread.Running()) return ProcessSystemOverlayInput(event);
	std::scoped_lock lock(g_overlay_filter_mutex);
	return ProcessSystemOverlayInput(event);
}

void WindowContext::ProcessEvent(double time_s) {
	auto& game  = loop;
	auto* event = &game.event;
	if (event->type == SDL_EVENT_KEY_DOWN || event->type == SDL_EVENT_KEY_UP) {
		const bool pressed = event->type == SDL_EVENT_KEY_DOWN && event->key.repeat == 0;
		// The opt-in number keys (all default off: the keys then reach the game as before). Who
		// owns a key is KeyRoute::Route (hostKeyRoute.h): the physics key Shift+9 only
		// (NPS5_PHYS_LIVE_KEY=1; plain 9 stays the scenery key), then the cheat keys 0 / minus
		// (NPS5_CHEAT_KEYS=1), then the scenery keys 4-9 (KYTY_SCENE_KEYS=1; 1-3 stay the
		// keyboard-pad setting cycles). Physical number row / numpad (scancodes: layout
		// independent; Shift only modifies, e.g. Shift+5).
		if (SceneSkip::PhysKeyEnabled() || SceneSkip::PatchKeyEnabled() ||
		    SceneSkip::KeysEnabled()) {
			const SDL_Scancode sc    = event->key.scancode;
			const bool         shift = (event->key.mod & SDL_KMOD_SHIFT) != 0;
			const bool         minus = sc == SDL_SCANCODE_MINUS || sc == SDL_SCANCODE_KP_MINUS;
			int                digit = -1;
			if (sc >= SDL_SCANCODE_1 && sc <= SDL_SCANCODE_9) {
				digit = static_cast<int>(sc - SDL_SCANCODE_1) + 1;
			} else if (sc >= SDL_SCANCODE_KP_1 && sc <= SDL_SCANCODE_KP_9) {
				digit = static_cast<int>(sc - SDL_SCANCODE_KP_1) + 1;
			} else if (sc == SDL_SCANCODE_0 || sc == SDL_SCANCODE_KP_0) {
				digit = 0;
			}
			const bool scene_keys = SceneSkip::KeysEnabled();
			switch (KeyRoute::Route(digit, minus, shift, SceneSkip::PhysKeyEnabled(), scene_keys,
			                        scene_keys && CheatKeys::Enabled(),
			                        SceneSkip::PatchKeyEnabled())) {
				case KeyRoute::Owner::Physics:
					if (SceneSkip::HandlePhysKey(pressed)) return;
					break;
				case KeyRoute::Owner::PatchLive:
					if (PatchLive::HandleKey(pressed)) return;
					break;
				case KeyRoute::Owner::Cheat:
					if (CheatKeys::HandleKey(CheatKeys::KeyFromInput(digit, minus), pressed))
						return;
					break;
				case KeyRoute::Owner::Scenery:
					if (SceneSkip::HandleKey(SceneSkip::KeyFromDigit(digit), shift, pressed))
						return;
					break;
				case KeyRoute::Owner::Game: break;
			}
		}
		if (Keel::Host::Selected() == Keel::Host::Impl::Keel && HandleKeelKey(game, *event, pressed)) {
			return;
		}
		if (Keel::Host::Selected() == Keel::Host::Impl::Kyty) switch (event->key.key) {
#if defined(__APPLE__)
			// winresize: F11 and Cmd+Ctrl+F (the macOS shortcut) toggle desktop fullscreen;
			// Alt+Enter too. Cmd+Q quits cleanly instead of being forwarded to game pad input.
			case SDLK_Q:
				if ((event->key.mod & SDL_KMOD_GUI) != 0) {
					if (pressed) {
						GameEventQuit(game);
					}
					return;
				}
				break;
			case SDLK_F11:
				if (pressed) {
					ToggleDesktopFullscreen();
				}
				return;
			case SDLK_F:
				if ((event->key.mod & SDL_KMOD_GUI) != 0 && (event->key.mod & SDL_KMOD_CTRL) != 0) {
					if (pressed) {
						ToggleDesktopFullscreen();
					}
					return;
				}
				// Cmd+Shift+F: the host's live frame-rate floor cycle (NPS5_FRAMERATE_HOTKEY). When
				// Kyty owns the window the host's own key pump stands aside, so the key is passed
				// on from here.
				if ((event->key.mod & SDL_KMOD_GUI) != 0 &&
				    (event->key.mod & SDL_KMOD_SHIFT) != 0 &&
				    (event->key.mod & (SDL_KMOD_CTRL | SDL_KMOD_ALT)) == 0) {
					if (pressed && !event->key.repeat) {
						CallHostFramerateHotkey();
					}
					return;
				}
				break;
			case SDLK_RETURN:
			case SDLK_KP_ENTER:
				if ((event->key.mod & SDL_KMOD_ALT) != 0) {
					if (pressed) {
						ToggleDesktopFullscreen();
					}
					return;
				}
				break;
#endif
			case SDLK_EQUALS: {
				// NPS5_PSM_CAPTURE_KEY=1 (diagnostic, off): '=' captures the next frames and passes (psm_capture.h).
				static const bool capture_key = [] {
					const char* v = std::getenv("NPS5_PSM_CAPTURE_KEY");
					return v != nullptr && v[0] == '1';
				}();
				if (!capture_key) {
					break;
				}
				if (pressed && !event->key.repeat) {
					const auto n = Libs::Graphics::Psm::CaptureKeyPresses().fetch_add(1) + 1;
					std::fprintf(stderr, "[capture] key '=' pressed (%u): capturing the next frames\n", n);
					FlightRec::Trigger("key"); // KYTY_FLIGHTREC on: the rings of the moment too (no-op when off)
				}
				return;
			}
			case SDLK_F7:
				if (pressed) {
					HostInputToggleMouseToJoystick();
				}
				return;
			case SDLK_F8:
				if (pressed) {
					Controller::CycleKeyboardPlayer();
				}
				return;
#if defined(__APPLE__)
			case SDLK_P:
				if ((event->key.mod & SDL_KMOD_GUI) == 0) {
					break;
				}
				[[fallthrough]];
#endif
			case SDLK_F2:
				if (pressed) {
					if ((event->key.mod & SDL_KMOD_CTRL) != 0 && VideoOut::CycleFrameLimit()) {
						if (!PerformanceOverlayEnabled()) {
							TogglePerformanceOverlay();
						}
					} else if ((event->key.mod & SDL_KMOD_SHIFT) != 0) {
						TogglePerformanceOverlayDetails();
					} else {
						TogglePerformanceOverlay();
					}
				}
				return;
			default: break;
		}
	}
	if (FilterSystemOverlayInput(*event)) {
		return;
	}
	if (event->type >= SDL_EVENT_WINDOW_FIRST && event->type <= SDL_EVENT_WINDOW_LAST) {
		ProcessWindowEvent(event->window);
		return;
	}
	if (event->type >= SDL_EVENT_DISPLAY_FIRST && event->type <= SDL_EVENT_DISPLAY_LAST) {
		ProcessDisplayEvent(event->display);
		return;
	}

	switch (event->type) {
		case SDL_EVENT_QUIT: GameEventQuit(game); break;

		case SDL_EVENT_TERMINATING: GameEventTerminate(game); break;
		// (HostQuit::IsQuitEvent names these two: tests/HostQuitTests.cpp)

		case SDL_EVENT_LOW_MEMORY: GameEventLowMemory(); break;

		case SDL_EVENT_KEY_DOWN:
		case SDL_EVENT_KEY_UP: {
			EventKeyboard key {};

			key.down              = (event->type == SDL_EVENT_KEY_DOWN);
			key.up                = (event->type == SDL_EVENT_KEY_UP);
			key.pressed           = event->key.down;
			key.released          = !event->key.down;
			key.repeat            = (event->key.repeat != 0u);
			key.scan_code         = event->key.scancode;
			key.key_code          = event->key.key;
			key.mod               = event->key.mod;
			key.timestamp_seconds = time_s;

			GameEventKeyboard(key);

			break;
		}

		case SDL_EVENT_MOUSE_BUTTON_DOWN:
		case SDL_EVENT_MOUSE_BUTTON_UP: {
			EventMouse mb {};

			mb.down              = (event->button.type == SDL_EVENT_MOUSE_BUTTON_DOWN);
			mb.up                = (event->button.type == SDL_EVENT_MOUSE_BUTTON_UP);
			mb.left              = (event->button.button == SDL_BUTTON_LEFT);
			mb.middle            = (event->button.button == SDL_BUTTON_MIDDLE);
			mb.right             = (event->button.button == SDL_BUTTON_RIGHT);
			mb.x1                = (event->button.button == SDL_BUTTON_X1);
			mb.x2                = (event->button.button == SDL_BUTTON_X2);
			mb.touch             = (event->button.which == SDL_TOUCH_MOUSEID);
			mb.pressed           = event->button.down;
			mb.released          = !event->button.down;
			mb.num_of_clicks     = event->button.clicks;
			mb.wheel             = false;
			mb.x                 = event->button.x;
			mb.y                 = event->button.y;
			mb.motion            = false;
			mb.motion_x          = 0;
			mb.motion_y          = 0;
			mb.timestamp_seconds = time_s;

			GameEventMouse(mb);

			break;
		}

		case SDL_EVENT_MOUSE_WHEEL: {
			EventMouse mb {};

			mb.down              = false;
			mb.up                = false;
			mb.left              = false;
			mb.middle            = false;
			mb.right             = false;
			mb.x1                = false;
			mb.x2                = false;
			mb.touch             = (event->wheel.which == SDL_TOUCH_MOUSEID);
			mb.pressed           = false;
			mb.released          = false;
			mb.num_of_clicks     = 0;
			mb.wheel             = true;
			mb.x                 = event->wheel.x;
			mb.y                 = event->wheel.y;
			mb.motion            = false;
			mb.motion_x          = 0;
			mb.motion_y          = 0;
			mb.timestamp_seconds = time_s;

			GameEventMouse(mb);

			break;
		}

		case SDL_EVENT_MOUSE_MOTION: {
			EventMouse mb {};

			mb.down              = false;
			mb.up                = false;
			mb.left              = ((event->motion.state & SDL_BUTTON_LMASK) != 0u);
			mb.middle            = ((event->motion.state & SDL_BUTTON_MMASK) != 0u);
			mb.right             = ((event->motion.state & SDL_BUTTON_RMASK) != 0u);
			mb.x1                = ((event->motion.state & SDL_BUTTON_X1MASK) != 0u);
			mb.x2                = ((event->motion.state & SDL_BUTTON_X2MASK) != 0u);
			mb.touch             = (event->motion.which == SDL_TOUCH_MOUSEID);
			mb.pressed           = false;
			mb.released          = false;
			mb.num_of_clicks     = 0;
			mb.wheel             = false;
			mb.x                 = event->motion.x;
			mb.y                 = event->motion.y;
			mb.motion            = true;
			mb.motion_x          = event->motion.xrel;
			mb.motion_y          = event->motion.yrel;
			mb.timestamp_seconds = time_s;

			GameEventMouse(mb);

			break;
		}

		case SDL_EVENT_FINGER_MOTION:
		case SDL_EVENT_FINGER_DOWN:
		case SDL_EVENT_FINGER_UP: {
			EventFinger f {};

			f.down              = (event->tfinger.type == SDL_EVENT_FINGER_DOWN);
			f.up                = (event->tfinger.type == SDL_EVENT_FINGER_UP);
			f.motion            = (event->tfinger.type == SDL_EVENT_FINGER_MOTION);
			f.finger_id         = static_cast<int>(event->tfinger.fingerID);
			f.touch_id          = static_cast<int>(event->tfinger.touchID);
			f.x                 = event->tfinger.x;
			f.y                 = event->tfinger.y;
			f.dx                = event->tfinger.dx;
			f.dy                = event->tfinger.dy;
			f.pressure          = event->tfinger.pressure;
			f.timestamp_seconds = time_s;

			GameEventFinger(f);

			break;
		}

		default:
			if (event->type >= PadThread::First && event->type <= PadThread::Last) {
				DispatchPadEvent(event, time_s);
			}
	}
}

// Shared by the original window loop and the optional sole SDL pad consumer.
// Keep all mapping, device routing and Controller update entry points identical.
static void DispatchPadEvent(SDL_Event* event, double time_s) {
	switch (event->type) {
		case SDL_EVENT_GAMEPAD_AXIS_MOTION: {
			EventController c {};

			c.id                = event->gaxis.which;
			c.button            = SDL_GAMEPAD_BUTTON_INVALID;
			c.axis_id           = event->gaxis.axis;
			c.axis_value        = event->gaxis.value;
			c.down              = false;
			c.up                = false;
			c.added             = false;
			c.removed           = false;
			c.remapped          = false;
			c.axis              = true;
			c.pressed           = false;
			c.released          = false;
			c.timestamp_seconds = time_s;

			GameEventController(c);

			break;
		}

		case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
		case SDL_EVENT_GAMEPAD_BUTTON_UP: {
			EventController c {};

			c.id                = event->gbutton.which;
			c.button            = event->gbutton.button;
			c.axis_id           = SDL_GAMEPAD_AXIS_INVALID;
			c.axis_value        = 0;
			c.down              = event->gbutton.down;
			c.up                = !event->gbutton.down;
			c.added             = false;
			c.removed           = false;
			c.remapped          = false;
			c.axis              = false;
			c.pressed           = event->gbutton.down;
			c.released          = !event->gbutton.down;
			c.timestamp_seconds = time_s;

			GameEventController(c);

			break;
		}

		case SDL_EVENT_GAMEPAD_TOUCHPAD_DOWN:
		case SDL_EVENT_GAMEPAD_TOUCHPAD_MOTION:
		case SDL_EVENT_GAMEPAD_TOUCHPAD_UP: DispatchGamepadTouchpad(event->gtouchpad); break;

		case SDL_EVENT_GAMEPAD_SENSOR_UPDATE: {
			DispatchGamepadSensor(event->gsensor);
			break;
		}

		case SDL_EVENT_GAMEPAD_ADDED:
		case SDL_EVENT_GAMEPAD_REMOVED:
		case SDL_EVENT_GAMEPAD_REMAPPED: {
			EventController c {};

			c.id                = event->gdevice.which;
			c.button            = SDL_GAMEPAD_BUTTON_INVALID;
			c.axis_id           = SDL_GAMEPAD_AXIS_INVALID;
			c.axis_value        = 0;
			c.down              = false;
			c.up                = false;
			c.added             = (event->gdevice.type == SDL_EVENT_GAMEPAD_ADDED);
			c.removed           = (event->gdevice.type == SDL_EVENT_GAMEPAD_REMOVED);
			c.remapped          = (event->gdevice.type == SDL_EVENT_GAMEPAD_REMAPPED);
			c.axis              = false;
			c.pressed           = false;
			c.released          = false;
			c.timestamp_seconds = time_s;

			GameEventController(c);

			break;
		}
	}
}

namespace {

// The window title with compile progress (window thread only). `base` is the title
// UpdateTitle built (empty before the first frame); the status is appended on every poll.
struct ProgressTitle {
	std::string                    base;
	bool                           first_frame = false;
	CompileProgress::TitleThrottle throttle;
};

ProgressTitle& GetProgressTitle() {
	static ProgressTitle state;
	return state;
}

// nps5 autocap: the display the window is on, from its NSScreen (objc runtime: no AppKit link
// needed, the window exists so AppKit is loaded). Adaptive = NSScreen minimumRefreshInterval <
// maximumRefreshInterval (ProMotion / Adaptive-Sync). Runs on the window (main) thread. Returns
// false when there is no screen yet.
bool QueryWindowScreen(SDL_Window* window, AutoCap::Screen& out) {
	const auto props = SDL_GetWindowProperties(window);
	void* nswin = props != 0
	                  ? SDL_GetPointerProperty(props, SDL_PROP_WINDOW_COCOA_WINDOW_POINTER, nullptr)
	                  : nullptr;
	if (nswin == nullptr) {
		return false;
	}
	using IdFn          = void* (*)(void*, SEL);
	using DblFn         = double (*)(void*, SEL);
	using IntFn         = long (*)(void*, SEL);
	using StrFn         = const char* (*)(void*, SEL);
	const auto send_id  = reinterpret_cast<IdFn>(objc_msgSend);
	const auto send_dbl = reinterpret_cast<DblFn>(objc_msgSend);
	const auto send_int = reinterpret_cast<IntFn>(objc_msgSend);
	const auto send_str = reinterpret_cast<StrFn>(objc_msgSend);
	void*      screen   = send_id(nswin, sel_registerName("screen"));
	if (screen == nullptr) {
		return false;
	}
	const auto  fps    = send_int(screen, sel_registerName("maximumFramesPerSecond"));
	const auto  min_iv = send_dbl(screen, sel_registerName("minimumRefreshInterval"));
	const auto  max_iv = send_dbl(screen, sel_registerName("maximumRefreshInterval"));
	void*       name   = send_id(screen, sel_registerName("localizedName"));
	const char* utf8   = name != nullptr ? send_str(name, sel_registerName("UTF8String")) : nullptr;
	out.name           = utf8 != nullptr ? utf8 : "screen";
	out.refresh_hz     = static_cast<double>(fps);
	out.adaptive       = min_iv > 0.0 && max_iv > min_iv + 1e-6;
	return true;
}

void RefreshProgressTitle(SDL_Window* window, uint64_t now_ms) {
	auto&      state = GetProgressTitle();
	const auto text  = CompileProgress::ValidUtf8Title(CompileProgress::ComposeTitle(
	    state.base, CompileProgress::Read(), state.first_frame, now_ms));
	if (!state.throttle.ShouldSet(now_ms, text)) {
		return;
	}
	SDL_SetWindowTitle(window, text.c_str());
	if (CompileProgress::LogEnabled()) {
		std::fprintf(stderr, "[progress-title] %llu ms: %s\n",
		             static_cast<unsigned long long>(now_ms), text.c_str());
	}
}

} // namespace

namespace {

// winresize: while the user drags a window edge or Cocoa animates a zoom, the main thread sits in
// AppKit's tracking loop inside SDL_PumpEvents/SDL_WaitEvent and Run() does not get to see the
// events until it ends. SDL calls event watches synchronously from where the event is pushed, so
// the drawable size is updated live and the presenter's swapchain follows during the drag.
bool SDLCALL LiveResizeWatch(void* user, SDL_Event* event) {
	auto* context = static_cast<WindowContext*>(user);
	if (event->type == SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED && event->window.data1 > 0 &&
	    event->window.data2 > 0 && context->window != nullptr &&
	    event->window.windowID == SDL_GetWindowID(context->window)) {
		context->Resize(event->window.data1, event->window.data2);
	}
	return true;
}

// KYTY_TEST_RESIZE='t1:WxH,t2:max,t3:fs,t4:restore' (t = seconds after the first presented frame):
// resizes the window programmatically on the window thread; logs each step and its outcome.
struct ResizeScript {
	std::vector<PresentGeometry::Step> steps;
	size_t                             next     = 0;
	uint64_t                           start_ms = 0;
	bool                               started  = false;
	uint64_t                           last_log = 0;
	std::string                        last_what;
};

void LogWindowState(SDL_Window* window, const char* what) {
	int w = 0, h = 0, pw = 0, ph = 0;
	SDL_GetWindowSize(window, &w, &h);
	SDL_GetWindowSizeInPixels(window, &pw, &ph);
	const auto flags = static_cast<uint64_t>(SDL_GetWindowFlags(window));
	std::fprintf(stderr, "[winresize] %s: window %dx%d points, %dx%d pixels%s%s%s\n", what, w, h,
	             pw, ph, (flags & SDL_WINDOW_FULLSCREEN) != 0u ? " fullscreen" : "",
	             (flags & SDL_WINDOW_MAXIMIZED) != 0u ? " maximized" : "",
	             (flags & SDL_WINDOW_MINIMIZED) != 0u ? " minimized" : "");
}

void RunResizeStep(SDL_Window* window, const PresentGeometry::Step& step) {
	using PresentGeometry::StepKind;
	switch (step.kind) {
		case StepKind::Size:
			SDL_SetWindowFullscreen(window, false);
			SDL_RestoreWindow(window);
			SDL_SetWindowSize(window, step.w, step.h);
			std::fprintf(stderr, "[winresize] step t=%.1f: size %dx%d\n", step.at_s, step.w,
			             step.h);
			break;
		case StepKind::Maximize:
			SDL_MaximizeWindow(window);
			std::fprintf(stderr, "[winresize] step t=%.1f: maximize\n", step.at_s);
			break;
		case StepKind::Fullscreen:
			SDL_SetWindowFullscreen(window, true);
			std::fprintf(stderr, "[winresize] step t=%.1f: fullscreen\n", step.at_s);
			break;
		case StepKind::Restore:
			SDL_SetWindowFullscreen(window, false);
			SDL_RestoreWindow(window);
			std::fprintf(stderr, "[winresize] step t=%.1f: restore\n", step.at_s);
			break;
	}
}

} // namespace

namespace {
// winresize: the window loop as resumable steps. On macOS the loop runs inside a block of the
// process main queue (a serial queue): one never-returning block starves every other main-queue
// block (AppKit's fullscreen/zoom completion, Spaces transitions, CAMetalLayer layout), which is
// the maximise hang. The bridge therefore runs one step per main-queue block and re-queues itself.
struct RunState {
	Common::Timer timer;
	ResizeScript  script;
	uint64_t      title_time     = 0;
	uint64_t      title_frames   = 0;
	bool          progress_title = false;
	uint64_t      close_after_ms = 0; // KYTY_TEST_CLOSE_S: test-only window close
	uint64_t      first_frame_ms = 0;
	bool          close_sent     = false;
};
std::unique_ptr<RunState> g_run;
std::atomic<uint64_t>     g_window_steps {0};  // window-loop steps run
std::atomic<uint64_t>     g_window_events {0}; // SDL events handled by them
constexpr uint64_t        kTitleIntervalMs = 1000;
} // namespace

void WindowContext::RunBegin() {
	g_run = std::make_unique<RunState>();
	SDL_AddEventWatch(LiveResizeWatch, this);
	if (const char* text = std::getenv("KYTY_TEST_RESIZE"); text != nullptr && *text != '\0') {
		g_run->script.steps = PresentGeometry::ParseResizeScript(text);
		std::fprintf(stderr, "[winresize] KYTY_TEST_RESIZE: %zu steps\n",
		             g_run->script.steps.size());
	}
	// KYTY_TEST_CLOSE_S=<s> (test only, unset = off): <s> seconds after the first presented frame
	// the window gets the events a click on its close button produces (CLOSE_REQUESTED, then QUIT
	// for the last window), so a script can check the normal end of a session (renderer: window
	// loop ended -> stopped, exit code) without GUI scripting.
	if (const char* text = std::getenv("KYTY_TEST_CLOSE_S"); text != nullptr && *text != '\0') {
		const double s = std::strtod(text, nullptr);
		if (s > 0.0 && s < 86400.0) {
			g_run->close_after_ms = static_cast<uint64_t>(s * 1000.0);
			std::fprintf(stderr,
			             "[winclose] KYTY_TEST_CLOSE_S: close %.1f s after the first frame\n", s);
		}
	}
	loop.event     = {};
	loop.need_exit      = false;
	g_run->title_time   = SDL_GetTicks();
	g_run->title_frames = loop.presented_frames.load(std::memory_order_relaxed);
	// Compile progress in the title (KYTY_PROGRESS_TITLE=0 off): polled here on the window thread
	// every CompileProgress::kTitleIntervalMs, so the loop wakes that often.
	g_run->progress_title = CompileProgress::Enabled();
	if (g_run->progress_title) {
		RefreshProgressTitle(window, SDL_GetTicks());
	}
	g_pad_thread.Start([](SDL_Event& event) {
		// Same order as the window thread's ProcessEvent: a controller captured by a system dialog or keyboard never reaches the game.
		if (FilterSystemOverlayInput(event)) return;
		DispatchPadEvent(&event, static_cast<double>(event.common.timestamp) * 1.0e-9);
	}, HostInputPollGamepad);
}

bool WindowContext::RunStep(int max_wait_ms) {
	auto& r      = *g_run;
	auto& script = r.script;
	if (!loop.need_exit && HostQuit::Requested()) {
		// A quit that did not come as an SDL event (hostQuit.h): the loop ends all the same.
		LOGF("Event: quit (latched request)\n");
		loop.need_exit = true;
	}
	if (loop.need_exit) {
		HostQuit::MarkServed(); // a repeated Quit no longer falls back to the system's (the close-time saves run next)
		return false;
	}
	// Refresh the title on the main thread without making presentation wait for it.
	const auto now     = SDL_GetTicks();
	const auto elapsed = now - r.title_time;
	if (elapsed >= kTitleIntervalMs) {
		const auto frames = loop.presented_frames.load(std::memory_order_relaxed);
		if (frames != 0) {
			UpdateTitle(static_cast<double>(frames - r.title_frames) * 1000.0 / static_cast<double>(elapsed));
		}
		r.title_time   = now;
		r.title_frames = frames;
	}
	if (r.progress_title) {
		RefreshProgressTitle(window, now);
	}
	{
		// KYTY_FPS_LIMIT_MILLI=auto: re-read the window's screen (moved to another display, display
		// mode changed).
		static const bool autocap = [] {
			const char* v = std::getenv("KYTY_FPS_LIMIT_MILLI");
			const char* p = std::getenv("KYTY_PACER"); // nps5 pacer needs the screen's rate too
			return (v != nullptr && std::strcmp(v, "auto") == 0) ||
			       (p != nullptr && p[0] != '\0' && std::strcmp(p, "0") != 0 &&
			        std::strcmp(p, "off") != 0);
		}();
		static uint64_t last_screen_ms = 0;
		if (autocap && (last_screen_ms == 0 || now - last_screen_ms >= 500)) {
			last_screen_ms = now;
			AutoCap::Screen screen;
			if (QueryWindowScreen(window, screen)) {
				AutoCap::Publish(screen);
			}
		}
	}
	if (r.close_after_ms != 0 && !r.close_sent) {
		if (r.first_frame_ms == 0 && loop.presented_frames.load(std::memory_order_relaxed) > 0) {
			r.first_frame_ms = now;
		}
		if (r.first_frame_ms != 0 && now - r.first_frame_ms >= r.close_after_ms) {
			r.close_sent = true;
			SDL_Event ev {};
			ev.type            = SDL_EVENT_WINDOW_CLOSE_REQUESTED;
			ev.window.windowID = SDL_GetWindowID(window);
			SDL_PushEvent(&ev);
			SDL_Event quit {};
			quit.type = SDL_EVENT_QUIT;
			SDL_PushEvent(&quit);
			std::fprintf(stderr, "[winclose] close requested\n");
		}
	}
	if (script.next < script.steps.size() || script.last_log != 0) {
		const auto frames_now = loop.presented_frames.load(std::memory_order_relaxed);
		if (!script.started && frames_now > 0) {
			script.started  = true;
			script.start_ms = now;
			LogWindowState(window, "initial");
		}
		while (script.started && script.next < script.steps.size() &&
		       static_cast<double>(now - script.start_ms) >=
		           script.steps[script.next].at_s * 1000.0) {
			RunResizeStep(window, script.steps[script.next]);
			script.next++;
			script.last_log = now;
		}
		// report the state 1.5 s after each step
		if (script.last_log != 0 && now - script.last_log >= 1500) {
			LogWindowState(window, "after step");
			script.last_log = script.next >= script.steps.size() ? 0 : now;
		}
	}
	auto wait_ms = static_cast<int>(kTitleIntervalMs - (now - r.title_time));
	if (script.next < script.steps.size() || script.last_log != 0) {
		wait_ms = std::min(wait_ms, 50);
	}
	if (r.progress_title && wait_ms > static_cast<int>(CompileProgress::kTitleIntervalMs)) {
		wait_ms = static_cast<int>(CompileProgress::kTitleIntervalMs);
	}
	wait_ms = std::max(0, std::min(wait_ms, max_wait_ms));
	// Every event already queued is handled in this step, not one per step (eventDrain.h).
	g_window_steps.fetch_add(1, std::memory_order_relaxed);
	DrainEvents([&](int timeout) { return HostInputWaitEvent(&loop.event, timeout); },
	            [&] {
		            g_window_events.fetch_add(1, std::memory_order_relaxed);
		            ProcessEvent(r.timer.GetTimeS());
	            },
	            [] {
		            return static_cast<uint64_t>(
		                std::chrono::duration_cast<std::chrono::microseconds>(
		                    std::chrono::steady_clock::now().time_since_epoch())
		                    .count());
	            },
	            wait_ms);
	return !loop.need_exit;
}

void WindowContext::RunEnd() {
	g_pad_thread.Stop();
	SDL_RemoveEventWatch(LiveResizeWatch, this);
	g_run.reset();
}

void WindowContext::Run() {
	RunBegin();
	while (RunStep(1000)) {
	}
	RunEnd();
}

// nps5: window placement like AnyPS5's DisplayWindow (same env names).
// NPS5_WINDOW_SCREEN=<builtin|main|index>[:tl|:tr|:bl|:br|:center] (default builtin:tl = laptop
// panel, top-left), NPS5_WINDOW_PERCENT=1..100 of the usable display (default 33),
// NPS5_WINDOW_STACK=0 turns off the slot stacking (flock() slot files in NPS5_WINDOW_SLOT_DIR,
// shared with AnyPS5 windows), NPS5_WINDOW_TOP=1 keeps it on top.
namespace {
int g_window_slot    = -1;
int g_window_slot_fd = -1;

void ReleaseWindowSlot() noexcept {
	if (g_window_slot_fd >= 0) {
		if (ftruncate(g_window_slot_fd, 0) != 0) {
		}
		close(g_window_slot_fd);
		g_window_slot_fd = -1;
	}
	g_window_slot = -1;
}

int TakeWindowSlot() {
	const char* off = std::getenv("NPS5_WINDOW_STACK");
	if (off != nullptr && std::string(off) == "0") return -1;
	std::string dir;
	if (const char* custom = std::getenv("NPS5_WINDOW_SLOT_DIR");
	    custom != nullptr && *custom != '\0') {
		dir = custom;
	} else {
		char        tmp_buffer[1024] = {};
		const char* tmp              = std::getenv("TMPDIR");
#if defined(__APPLE__)
		if (confstr(_CS_DARWIN_USER_TEMP_DIR, tmp_buffer, sizeof(tmp_buffer)) > 0) tmp = tmp_buffer;
#endif
		dir = std::string(tmp != nullptr && *tmp != '\0' ? tmp : "/tmp");
		while (dir.size() > 1 && dir.back() == '/')
			dir.pop_back();
		dir += "/nps5-windows";
	}
	mkdir(dir.c_str(), 0700);
	struct stat info {};
	if (stat(dir.c_str(), &info) != 0 || !S_ISDIR(info.st_mode)) return -1;
	for (int slot = 0; slot < 64; ++slot) {
		const std::string path = dir + "/slot-" + std::to_string(slot);
		const int         fd   = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
		if (fd < 0) return -1;
		if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
			close(fd);
			continue;
		}
		const auto text = std::to_string(getpid());
		if (ftruncate(fd, 0) != 0) {
		}
		if (pwrite(fd, text.data(), text.size(), 0) < 0) {
		}
		static bool registered = false;
		if (!registered) {
			registered = true;
			std::atexit([] { ReleaseWindowSlot(); });
		}
		g_window_slot_fd = fd;
		return slot;
	}
	return -1;
}

// SDL display id of the built-in panel (0 if none). CoreGraphics and SDL share the global top-left
// point coordinates, so the display whose bounds start at the panel's origin is the panel.
// CoreGraphics is resolved with dlsym (the dylib does not link it).
SDL_DisplayID BuiltinDisplayId() {
#if defined(__APPLE__)
	struct Rect {
		double x, y, w, h;
	};
	using GetList   = int32_t (*)(uint32_t, uint32_t*, uint32_t*);
	using IsBuiltin = uint32_t (*)(uint32_t);
	using Bounds    = Rect (*)(uint32_t);
	auto get_list   = reinterpret_cast<GetList>(dlsym(RTLD_DEFAULT, "CGGetActiveDisplayList"));
	auto is_builtin = reinterpret_cast<IsBuiltin>(dlsym(RTLD_DEFAULT, "CGDisplayIsBuiltin"));
	auto bounds     = reinterpret_cast<Bounds>(dlsym(RTLD_DEFAULT, "CGDisplayBounds"));
	if (get_list == nullptr || is_builtin == nullptr || bounds == nullptr) return 0;
	uint32_t ids[16];
	uint32_t count = 0;
	if (get_list(16, ids, &count) != 0) return 0;
	int            n        = 0;
	SDL_DisplayID* displays = SDL_GetDisplays(&n);
	SDL_DisplayID  found    = 0;
	for (uint32_t i = 0; i < count && found == 0; ++i) {
		if (is_builtin(ids[i]) == 0) continue;
		const Rect b = bounds(ids[i]);
		for (int d = 0; d < n && displays != nullptr; ++d) {
			SDL_Rect r {};
			if (SDL_GetDisplayBounds(displays[d], &r) && r.x == static_cast<int>(b.x) &&
			    r.y == static_cast<int>(b.y)) {
				found = displays[d];
				break;
			}
		}
	}
	SDL_free(displays);
	return found;
#else
	return 0;
#endif
}

// KEEL_HOST=1: the same placement through keel/host/screen.h (pure arithmetic, tests/keel/KeelScreenTests.cpp); only the display
// queries and the SDL calls are here.
void PlaceWindowKeel(SDL_Window* window, int w, int h) {
	const auto spec = Keel::Host::ParseScreenSpec(std::getenv("NPS5_WINDOW_SCREEN"));
	int            n   = 0;
	SDL_DisplayID* ids = SDL_GetDisplays(&n);
	const SDL_DisplayID builtin = spec.which == "builtin" ? BuiltinDisplayId() : 0;
	const SDL_DisplayID primary = SDL_GetPrimaryDisplay();
	std::vector<Keel::Host::Display> displays;
	for (int i = 0; i < n && ids != nullptr; ++i) {
		SDL_Rect usable {};
		(void)SDL_GetDisplayUsableBounds(ids[i], &usable);
		displays.push_back({{usable.x, usable.y, usable.w, usable.h}, ids[i] == builtin, ids[i] == primary});
	}
	SDL_free(ids);
	const auto choice = Keel::Host::ChooseDisplay(spec, displays);
	if (choice.ignored) LOGF("[window] ignoring NPS5_WINDOW_SCREEN=%s\n", std::getenv("NPS5_WINDOW_SCREEN"));
	if (displays.empty() || displays[static_cast<size_t>(choice.index)].usable.w <= 0 || displays[static_cast<size_t>(choice.index)].usable.h <= 0) return;
	const auto&  usable = displays[static_cast<size_t>(choice.index)].usable;
	const int    slot   = TakeWindowSlot();
	if (slot >= 0) g_window_slot = slot;
	const auto placed = Keel::Host::PlaceRect(usable, w, h, Keel::Host::ParsePercent(std::getenv("NPS5_WINDOW_PERCENT")), spec.corner, slot);
	SDL_SetWindowSize(window, placed.rect.w, placed.rect.h);
	SDL_SetWindowPosition(window, placed.rect.x, placed.rect.y);
	if (const char* t = std::getenv("NPS5_WINDOW_TOP"); t != nullptr && std::atoi(t) != 0) SDL_SetWindowAlwaysOnTop(window, true);
	std::fprintf(stderr, "%s\n", Keel::Host::FormatPlacement(choice.index, choice.kind, placed).c_str());
}

// Applies the placement to a freshly created window of content size w x h. Logs '[window] display N
// (builtin) at x,y size WxH'.
void PlaceWindow(SDL_Window* window, int w, int h) {
	if (Keel::Host::Selected() == Keel::Host::Impl::Keel) {
		PlaceWindowKeel(window, w, h);
		return;
	}
	std::string spec = "builtin:tl";
	if (const char* v = std::getenv("NPS5_WINDOW_SCREEN"); v != nullptr && *v != '\0') spec = v;
	std::string screen = spec;
	char corner = 't'; // t = top-left, r = top-right, l = bottom-left, b = bottom-right, c = center
	if (const auto colon = spec.find(':'); colon != std::string::npos) {
		screen           = spec.substr(0, colon);
		const auto where = spec.substr(colon + 1);
		corner           = where == "tl"                          ? 't'
		                   : where == "tr"                        ? 'r'
		                   : where == "bl"                        ? 'l'
		                   : (where == "br" || where == "corner") ? 'b'
		                                                          : 'c';
	} else if (std::getenv("NPS5_WINDOW_SCREEN") != nullptr) {
		corner = 'c';
	}
	int            n        = 0;
	SDL_DisplayID* displays = SDL_GetDisplays(&n);
	SDL_DisplayID  id       = 0;
	const char*    kind     = "main";
	if (screen == "builtin") {
		id   = BuiltinDisplayId();
		kind = id != 0 ? "builtin" : "main (no builtin)";
	} else if (screen != "main") {
		char*      end   = nullptr;
		const auto index = std::strtol(screen.c_str(), &end, 10);
		if (end != screen.c_str() && *end == '\0' && index >= 0 && index < n &&
		    displays != nullptr) {
			id   = displays[index];
			kind = "index";
		} else {
			LOGF("[window] ignoring NPS5_WINDOW_SCREEN=%s\n", spec.c_str());
		}
	}
	if (id == 0) id = SDL_GetPrimaryDisplay();
	int display_no = 0;
	for (int d = 0; d < n && displays != nullptr; ++d) {
		if (displays[d] == id) display_no = d;
	}
	SDL_free(displays);
	SDL_Rect usable {};
	if (!SDL_GetDisplayUsableBounds(id, &usable) || usable.w <= 0 || usable.h <= 0) {
		return;
	}
	long percent = 33; // about a third of the panel
	if (const char* v = std::getenv("NPS5_WINDOW_PERCENT"); v != nullptr && *v != '\0') {
		char*      end    = nullptr;
		const auto parsed = std::strtol(v, &end, 10);
		if (end != v && *end == '\0' && parsed >= 1 && parsed <= 100) percent = parsed;
	}
	const int bound_w =
	    std::max(320, static_cast<int>(static_cast<int64_t>(usable.w) * percent / 100));
	const int bound_h =
	    std::max(180, static_cast<int>(static_cast<int64_t>(usable.h) * percent / 100));
	// contain the source aspect inside the bounds
	int ww = bound_w;
	int wh = static_cast<int>(static_cast<int64_t>(bound_w) * h / w);
	if (wh > bound_h) {
		wh = bound_h;
		ww = static_cast<int>(static_cast<int64_t>(bound_h) * w / h);
	}
	constexpr int title_bar = 28;
	const bool    left      = corner == 't' || corner == 'l';
	const bool    top       = corner == 't' || corner == 'r';
	int           x         = usable.x + (usable.w - ww) / 2;
	int           y         = usable.y + (usable.h - wh) / 2;
	if (corner != 'c') {
		x = left ? usable.x : usable.x + usable.w - ww;
		y = top ? usable.y + title_bar : usable.y + usable.h - wh;
	}
	if (const int slot = TakeWindowSlot(); slot >= 0) g_window_slot = slot;
	// the first window (slot 0) keeps the corner or centre it asked for; the grid is for a second
	// window onward
	if (const int slot = g_window_slot; slot > 0 || (slot == 0 && corner == 't')) {
		const int pitch = wh + title_bar;
		const int rows  = std::max(1, usable.h / pitch);
		const int cols  = std::max(1, usable.w / ww);
		x               = usable.x + ((slot / rows) % cols) * ww;
		y               = usable.y + title_bar + (slot % rows) * pitch;
	}
	SDL_SetWindowSize(window, ww, wh);
	SDL_SetWindowPosition(window, x, y);
	if (const char* t = std::getenv("NPS5_WINDOW_TOP"); t != nullptr && std::atoi(t) != 0)
		SDL_SetWindowAlwaysOnTop(window, true);
	std::fprintf(stderr, "[window] display %d (%s) at %d,%d size %dx%d slot %d\n", display_no, kind,
	             x, y, ww, wh, g_window_slot);
}
} // namespace

static void WindowCreate(WindowContext& context) {
	EXIT_IF(context.window != nullptr);
	EXIT_IF(context.graphic_ctx.screen_width == 0);
	EXIT_IF(context.graphic_ctx.screen_height == 0);

	int width  = static_cast<int>(context.graphic_ctx.screen_width);
	int height = static_cast<int>(context.graphic_ctx.screen_height);

#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
	// RenderDoc can hide Wayland Vulkan surface support; prefer X11 for captures.
	if (Config::RenderDocEnabled()) {
		SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "x11,wayland");
	}
#endif
	// KYTY_SDL_JOYSTICK_MFI=0: SDL does not use macOS's GameController framework for pads (a Switch
	// Pro that the framework took instead of the HIDAPI driver has no IMU); unset: SDL's default.
	if (const char* mfi = std::getenv("KYTY_SDL_JOYSTICK_MFI"); mfi != nullptr && mfi[0] != 0) {
		SDL_SetHint(SDL_HINT_JOYSTICK_MFI, mfi);
	}
	// Pad input (motion sensors above all) must not depend on the window's keyboard focus:
	// padFocus.h.
	(void)ApplyPadBackgroundInput();
	// KEEL_HEADLESS=1 (replay over ssh, no WindowServer): SDL's dummy video driver, no window of the
	// system. Only a renderer that draws without a surface (psm) starts then; it runs without
	// presentation. Default: untouched.
	const bool headless = HeadlessRequested(std::getenv("KEEL_HEADLESS"));
	if (headless) {
		SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "dummy");
	}
	if (!SDL_InitSubSystem(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD)) {
		EXIT("%s\n", SDL_GetError());
	}

	LOGF("WindowCreate(): width = %d, height = %d\n", width, height);

	// NPS5_WINDOW_SCREEN set + fullscreen: create the window windowed, place it on the chosen display, then enter
	// fullscreen there (SDL_WINDOW_FULLSCREEN at creation goes to the primary display, ignoring the word).
	const bool place_before_fullscreen =
	    Config::FullscreenEnabled() && Keel::Host::PlaceBeforeFullscreen(std::getenv("NPS5_WINDOW_SCREEN"));
	uint32_t window_flags = WindowContext::InitialWindowFlags(Config::FullscreenEnabled() && !place_before_fullscreen);
	window_flags          = HeadlessWindowFlags(window_flags, headless);
#if defined(__APPLE__)
	// SDL loads Vulkan while creating a Vulkan window, so select the bundled
	// MoltenVK loader before calling SDL_CreateWindow. Keep an explicit user
	// override, and fall back to SDL's normal loader search when no bundle is present.
	if (std::getenv("SDL_VULKAN_LIBRARY") == nullptr) {
		if (const char* base_path = SDL_GetBasePath(); base_path != nullptr) {
			const std::string base_path_str = base_path;
			std::string moltenvk_path = base_path_str + "libMoltenVK.dylib";
			if (!Common::File::IsFileExisting(moltenvk_path)) {
				moltenvk_path = base_path_str + "../Frameworks/libMoltenVK.dylib";
			}
			if (Common::File::IsFileExisting(moltenvk_path) &&
			    SDL_setenv_unsafe("SDL_VULKAN_LIBRARY", moltenvk_path.c_str(), 0) == 0) {
				LOGF("Vulkan loader: %s\n", moltenvk_path.c_str());
			}
		}
	}

	// macOS 26 window chrome (CoreUI asset decode, SwiftUI titlebar) has been observed
	// throwing NSExceptions under Rosetta during the first CATransaction commit. A
	// borderless window skips that machinery entirely.
	if (std::getenv("KYTY_BORDERLESS") != nullptr) {
		window_flags |= static_cast<uint32_t>(SDL_WINDOW_BORDERLESS);
	}
#endif
	// (the caption that the loop keeps until the first frame)
	context.window = SDL_CreateWindow(CompileProgress::LoadingTitle(0).c_str(), width, height, window_flags);

	if (context.window == nullptr) {
		EXIT("%s\n", SDL_GetError());
	}

	RefreshDisplayLuminance(context.window);
	if (Config::FullscreenEnabled() && !place_before_fullscreen) {
		SDL_SetWindowPosition(context.window, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED);
	} else {
		PlaceWindow(context.window, width, height);
		if (place_before_fullscreen && !SDL_SetWindowFullscreen(context.window, true)) {
			LOGF("[window] fullscreen on the chosen display failed: %s\n", SDL_GetError());
		}
	}
	HostInputInit(context.window);
	InitializeSystemOverlayInput(context.window);
	MacosMenuInit(context.window);
	MacosQuitInstall(); // Dock / Cmd+Q / app menu Quit end the loop like the close button (hostQuit.h)
	context.UpdateIcon();
}

uint32_t WindowContext::InitialWindowFlags(bool fullscreen) noexcept {
	auto flags = static_cast<uint32_t>(SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE);
	if (fullscreen) {
		flags |= static_cast<uint32_t>(SDL_WINDOW_FULLSCREEN);
	}
#if defined(__APPLE__)
	// crisptext: size the drawable in backing pixels (Retina 2x). Without this the swapchain is the
	// window size in points and the compositor magnifies it 2x (chunky text). KYTY_HIDPI=0 restores
	// the point-sized drawable.
	if (const char* v = std::getenv("KYTY_HIDPI"); v == nullptr || std::string_view(v) != "0") {
		flags |= static_cast<uint32_t>(SDL_WINDOW_HIGH_PIXEL_DENSITY);
	}
#endif
	return flags;
}

Presenter& WindowInit(uint32_t width, uint32_t height) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	EXIT_IF(g_window != nullptr);

	auto window = std::make_unique<WindowContext>();

	window->graphic_ctx.screen_width  = width;
	window->graphic_ctx.screen_height = height;

	WindowCreate(*window);
	window->CreateVulkan();
	auto& presenter = *window->presenter;
	g_window        = std::move(window);
	return presenter;
}

void WindowRun() {
	KYTY_PROFILER_THREAD("Thread_Window");
	EXIT_IF(g_window == nullptr);

	g_window->Run();
	g_window->render_context->GetPipelineCache().Save();
}

uint64_t WindowStepCount() {
	return g_window_steps.load(std::memory_order_relaxed);
}

void WindowRunBegin() {
	KYTY_PROFILER_THREAD("Thread_Window");
	EXIT_IF(g_window == nullptr);
	g_window->RunBegin();
}

bool WindowRunStep(int max_wait_ms) {
	EXIT_IF(g_window == nullptr);
	return g_window->RunStep(max_wait_ms);
}

namespace {
std::atomic<bool> g_close_save_abandoned {false};
} // namespace

bool WindowCloseSaveAbandoned() {
	return g_close_save_abandoned.load(std::memory_order_acquire);
}

void WindowRunEnd() {
	EXIT_IF(g_window == nullptr);
	g_window->RunEnd();
	auto& cache = g_window->render_context->GetPipelineCache();
	// mainhang (KYTY_CLOSE_SAVE_TIMEOUT_MS, default 0 = wait for ever, the old behaviour): the
	// close-time save stops the pipeline builders first (join). A build stuck in the driver
	// (2026-11-22 blame6) kept the main thread here for ever: the window never closed and the
	// process had to be killed. With the switch the save runs on a helper thread and the main
	// thread waits at most that long.
	const char*    env = std::getenv("KYTY_CLOSE_SAVE_TIMEOUT_MS");
	const uint64_t timeout_ms =
	    env != nullptr ? std::min<uint64_t>(std::strtoull(env, nullptr, 10), 600000) : 0;
	if (timeout_ms == 0) {
		cache.Save();
		return;
	}
	struct State {
		std::mutex              mutex;
		std::condition_variable done_cv;
		bool                    done = false;
	};
	auto       state = std::make_shared<State>();
	const auto begin = std::chrono::steady_clock::now();
	std::thread([&cache, state] {
		Keel::Host::ApplyFrameQos(Keel::Host::FrameThread::Loader);
		cache.Save();
		{
			std::lock_guard lock(state->mutex);
			state->done = true;
		}
		state->done_cv.notify_all();
	}).detach();
	std::unique_lock lock(state->mutex);
	if (!state->done_cv.wait_for(lock, std::chrono::milliseconds(timeout_ms),
	                             [&] { return state->done; })) {
		g_close_save_abandoned.store(true, std::memory_order_release);
		std::fprintf(
		    stderr,
		    "[mainhang] close: the pipeline cache save is still running after %llu ms (a pipeline "
		    "build "
		    "or the driver is stuck); the window loop ends without it and the renderer teardown is "
		    "skipped (KYTY_CLOSE_SAVE_TIMEOUT_MS)\n",
		    static_cast<unsigned long long>(timeout_ms));
		FlightRec::Trigger("closesave");
		return;
	}
	const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
	                    std::chrono::steady_clock::now() - begin)
	                    .count();
	if (ms > 1000) {
		std::fprintf(stderr,
		             "[mainhang] close: pipeline cache save took %lld ms "
		             "(KYTY_CLOSE_SAVE_TIMEOUT_MS=%llu)\n",
		             static_cast<long long>(ms), static_cast<unsigned long long>(timeout_ms));
	}
}

void WindowShutdown() {
	if (g_window != nullptr) {
		g_pad_thread.Stop();
		MacosMenuShutdown();
		HostInputShutdown();
		Controller::EmergencyShutdown();
		g_window.reset();
	}
}

DisplayLuminance WindowGetDisplayLuminance() {
	Common::LockGuard lock(g_luminance_mutex);
	return g_luminance;
}

static int WindowIconRead(void* user, char* data, int size) {
	auto*    src        = static_cast<Common::File*>(user);
	uint32_t bytes_read = 0;
	src->Read(data, static_cast<uint32_t>(size), &bytes_read);
	return static_cast<int>(bytes_read);
}

static void WindowIconSkip(void* user, int n) {
	auto*          src      = static_cast<Common::File*>(user);
	const uint64_t position = src->Tell();

	if (n >= 0) {
		src->Seek(position + static_cast<uint64_t>(n));
	} else {
		const uint64_t distance = static_cast<uint64_t>(-static_cast<int64_t>(n));
		EXIT_IF(distance > position);
		src->Seek(position - distance);
	}
}

static int WindowIconEof(void* user) {
	auto* src = static_cast<Common::File*>(user);
	return src->IsEOF() ? 1 : 0;
}

struct WindowIcon {
	SDL_Surface* surface = nullptr;
	void*        pixels  = nullptr;

	~WindowIcon() {
		SDL_DestroySurface(surface);
		stbi_image_free(pixels);
	}
};

static void WindowLoadPngIcon(const std::filesystem::path& path, WindowIcon* icon) {
	Common::File f;
	if (!f.Open(path, Common::File::Mode::Read)) {
		EXIT("Can't open icon file %s\n", Common::PathToString(path).c_str());
	}

	int width  = 0;
	int height = 0;

	stbi_io_callbacks cb {};
	cb.read = WindowIconRead;
	cb.skip = WindowIconSkip;
	cb.eof  = WindowIconEof;

	icon->pixels = stbi_load_from_callbacks(&cb, &f, &width, &height, nullptr, 4);
	f.Close();

	EXIT_IF(icon->pixels == nullptr);

	icon->surface = SDL_CreateSurfaceFrom(width, height, SDL_PIXELFORMAT_RGBA32, icon->pixels,
	                                      width * 4);
	EXIT_NOT_IMPLEMENTED(icon->surface == nullptr);
}

void WindowContext::UpdateIcon() {
	static WindowIcon icon;
	static bool       icon_loaded = false;

	if (!icon_loaded) {
		std::filesystem::path icon_path;
		if (Loader::SystemContentGetIconPath(&icon_path)) {
			WindowLoadPngIcon(icon_path, &icon);
		}
		icon_loaded = true;
	}

	if (icon.surface != nullptr) {
		SDL_SetWindowIcon(window, icon.surface);
	}
}

void WindowContext::UpdateTitle(double current_fps) {
	static const auto play = WindowTitle::Play(std::getenv("NPS5_VERSION"), std::getenv("NPS5_WINDOW_TITLE_NAME"));
	auto              text = play;
	if (WindowTitle::SpeedShown().load(std::memory_order_relaxed)) {
		text += WindowTitle::Speed(current_fps, VideoOut::FrameLimitLabel());
	}
	// ASTROHYBRID_WINDOW_TITLE (default unset): a fixed window title instead.
	static const char* fixed_title = std::getenv("ASTROHYBRID_WINDOW_TITLE");
	if (fixed_title != nullptr && fixed_title[0] != '\0') {
		text = fixed_title;
	}

	if (CompileProgress::Enabled()) {
		auto& state       = GetProgressTitle();
		state.base        = text;
		state.first_frame = true;
		RefreshProgressTitle(window, SDL_GetTicks());
		return;
	}
	SDL_SetWindowTitle(window, text.c_str());
}

} // namespace Libs::Graphics
