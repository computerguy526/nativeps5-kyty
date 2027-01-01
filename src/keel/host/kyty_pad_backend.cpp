#include "keel/host/kyty_pad_backend.h"

#include "keel/host/frame_qos.h"
#include "keel/host/ticker.h"

#include "common/emulatorConfig.h"
#include "common/latTrace.h"
#include "graphics/presentation/window.h"
#include "graphics/presentation/window/padFocus.h"
#include "hybrid/virtualPad.h"
#include "libs/controller.h"
#include "libs/padData.h"
#include "libs/padEvents.h"

#include <SDL3/SDL.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <thread>

namespace Keel::Host {

namespace {

namespace Controller = Libs::Controller;
namespace PM         = Hybrid::PadMotion;

uint64_t NowUs() {
	const auto now = std::chrono::steady_clock::now().time_since_epoch();
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(now).count());
}

class KytyPadBackend final : public PadBackend {
public:
	explicit KytyPadBackend(int handle): m_handle(handle) {}

	bool ReadState(PadSample& out) override {
		Controller::PadData data {};
		if (Controller::PadReadState(m_handle, &data) != 0) return false;
		Convert(data, out);
		return true;
	}

	void Convert(const Controller::PadData& data, PadSample& out) {
		out.buttons   = data.buttons;
		out.sticks[0] = data.left_stick_x;
		out.sticks[1] = data.left_stick_y;
		out.sticks[2] = data.right_stick_x;
		out.sticks[3] = data.right_stick_y;
		out.l2        = data.analog_buttons_l2;
		out.r2        = data.analog_buttons_r2;
		out.connected = data.connected;
		out.touch_num = data.touch_data.touch_num;
		for (int i = 0; i < 2; ++i) {
			out.touch[i].x  = data.touch_data.touch[i].x;
			out.touch[i].y  = data.touch_data.touch[i].y;
			out.touch[i].id = data.touch_data.touch[i].id;
		}
		out.accel_g[0] = data.acceleration_x; out.accel_g[1] = data.acceleration_y; out.accel_g[2] = data.acceleration_z;
		out.gyro[0] = data.angular_velocity_x; out.gyro[1] = data.angular_velocity_y; out.gyro[2] = data.angular_velocity_z;
		out.orientation[0] = data.orientation_x; out.orientation[1] = data.orientation_y;
		out.orientation[2] = data.orientation_z; out.orientation[3] = data.orientation_w;
		if (out.buttons != m_last_buttons) {
			Common::LatTrace::Log("pad", out.buttons);
			m_last_buttons = out.buttons;
		}
	}

	PadSensors Sensors() override {
		PadSensors s;
		// The id first: GetActiveControllerId takes the controller's mutex, and no Kyty pad mutex may be taken while holding
		// SDL's joystick lock (lock order in libs/controller.cpp).
		const int id = Controller::GetActiveControllerId();
		SDL_LockJoysticks();
		if (auto* pad = id > 0 ? SDL_GetGamepadFromID(static_cast<SDL_JoystickID>(id)) : nullptr) {
			s.has_sensors = SDL_GamepadHasSensor(pad, SDL_SENSOR_GYRO) && SDL_GamepadHasSensor(pad, SDL_SENSOR_ACCEL);
			s.type        = static_cast<int>(SDL_GetGamepadType(pad));
			s.rate_hz     = SDL_GetGamepadSensorDataRate(pad, SDL_SENSOR_GYRO);
		}
		SDL_UnlockJoysticks();
		return s;
	}

	PadMotionStatus Motion() override {
		PadMotionStatus out;
		Controller::MotionStatus st {};
		out.have = Controller::PadGetMotionStatus(m_handle, &st);
		out.live = out.have && st.live;
		out.accel_events = st.accel_events; out.gyro_events = st.gyro_events; out.events_total = st.events_total;
		out.events_unrouted = st.events_unrouted; out.rearms = st.rearms;
		return out;
	}

	int ActiveId() override { return Controller::GetActiveControllerId(); }

	std::string Describe() override {
		const int id = ActiveId();
		std::string text;
		SDL_LockJoysticks();
		if (auto* pad = id > 0 ? SDL_GetGamepadFromID(static_cast<SDL_JoystickID>(id)) : nullptr) {
			const char* path = SDL_GetGamepadPath(pad);
			char        buf[320];
			std::snprintf(buf, sizeof buf, "pad '%s' %04x:%04x type %s, connection %d, path '%.60s'",
			              SDL_GetGamepadName(pad) != nullptr ? SDL_GetGamepadName(pad) : "?", SDL_GetGamepadVendor(pad),
			              SDL_GetGamepadProduct(pad), PM::TypeName(static_cast<int>(SDL_GetGamepadType(pad))),
			              static_cast<int>(SDL_GetGamepadConnectionState(pad)), path != nullptr ? path : "?");
			text = buf;
		}
		SDL_UnlockJoysticks();
		return text;
	}

	void KeepSensors() override { Controller::KeepHostPadSensors(); }

	void SetVibration(uint8_t large, uint8_t small) override {
		const uint8_t v[2] = {large, small};
		(void)Controller::PadSetVibration(m_handle, reinterpret_cast<const Controller::PadVibrationParam*>(v));
	}
	void SetLightBar(uint8_t r, uint8_t g, uint8_t b) override {
		const uint8_t c[4] = {r, g, b, 0};
		(void)Controller::PadSetLightBar(m_handle, reinterpret_cast<const Controller::PadLightBarParam*>(c));
	}
	void ResetLightBar() override { (void)Controller::PadResetLightBar(m_handle); }
	void SetTriggerEffect(const uint8_t param[120]) override {
		(void)Controller::PadSetTriggerEffect(m_handle, reinterpret_cast<const Controller::PadTriggerEffectParam*>(param));
	}

	std::string StatusLine(bool has_sensors, const PadMotionStatus& m, bool held) override {
		const bool background = Libs::Graphics::ApplyPadBackgroundInput();
		return PM::FormatStatusLine(has_sensors, m.live, m.accel_events, m.gyro_events, m.events_total, m.events_unrouted, m.rearms,
		                            held,
		                            static_cast<uint64_t>(std::max(0, SDL_PeepEvents(nullptr, 0, SDL_PEEKEVENT, SDL_EVENT_GAMEPAD_SENSOR_UPDATE,
		                                                                              SDL_EVENT_GAMEPAD_SENSOR_UPDATE))),
		                            Libs::Graphics::WindowStepCount(), SDL_GetKeyboardFocus() != nullptr ? 1 : 0, background ? 1 : 0);
	}

private:
	int      m_handle;
	uint32_t m_last_buttons = 0;
};

} // namespace

void RunKytyPadRelay(const KytyGpuHostCallbacks& host, const std::atomic<bool>& stop, long period_us, const LogFn& log) {
	// Keep the sleeping relay selector independent of the SDL input worker.
	const char* thread_env = std::getenv("KEEL_PAD_RELAY_THREAD");
	const bool threaded = thread_env != nullptr && thread_env[0] == '1';
	if (threaded) ApplyFrameQos(FrameThread::Pad);
	if (Controller::PadInit() != 0) {
		if (log) log("input relay: Kyty's PadInit failed");
		return;
	}
	const int user   = Config::GetUserId();
	int       handle = Controller::PadOpen(user, 0, 0, nullptr);
	if (handle < 0) handle = Controller::PadGetHandle(user, 0, 0);
	if (handle < 0) {
		if (log) log("input relay: Kyty opened no pad for the user");
		return;
	}
	// ASTROHYBRID_PAD_VIRTUAL=ps5|switch: a virtual pad for regression runs without a pad in hand (as the inline relay).
	static Hybrid::VirtualPad::Player virtual_pad;
	if (Hybrid::VirtualPad::Kind kind; Hybrid::VirtualPad::ParseEnv(std::getenv("ASTROHYBRID_PAD_VIRTUAL"), &kind)) {
		if (!SDL_WasInit(SDL_INIT_GAMEPAD)) (void)SDL_InitSubSystem(SDL_INIT_GAMEPAD);
		const bool ok = virtual_pad.Start(kind);
		if (log) log(ok ? "input relay: ASTROHYBRID_PAD_VIRTUAL: virtual pad attached" : "input relay: ASTROHYBRID_PAD_VIRTUAL: FAILED to attach");
	}
	const bool events = Controller::PadEventsEnabled();
	if (log) log(events ? "input relay: event-driven (KEEL_PAD=1)" : "input relay: keel host (KEEL_HOST=1)");
	KytyPadBackend backend(handle);
	PadRelayConfig cfg;
	cfg.motion_env = std::getenv("ASTROHYBRID_PAD_MOTION");
	cfg.motion_log = [] { const char* v = std::getenv("ASTROHYBRID_PAD_MOTION_LOG"); return v != nullptr && v[0] == '1'; }();
	cfg.motion_rec = std::getenv("ASTROHYBRID_PAD_MOTION_REC");
	cfg.dyld_path  = std::getenv("DYLD_LIBRARY_PATH");
	PadRelay relay(backend, host, cfg, log);
	struct Subscription {
		KytyPadBackend& backend;
		PadRelay& relay;
		int handle;
		~Subscription() {
			if (handle >= 0) Controller::SetPadEvent(handle, nullptr, nullptr);
		}
	} subscription{backend, relay, events && host.publish_pad != nullptr ? handle : -1};
	if (subscription.handle >= 0) {
		Controller::SetPadEvent(handle, [](void* context, const Controller::PadData& data, bool sensors) {
			auto& sub = *static_cast<Subscription*>(context);
			PadSample sample;
			sub.backend.Convert(data, sample);
			sub.relay.PublishEvent(sample, sensors, NowUs());
		}, &subscription);
	}
	const auto step = [&relay, events] { relay.Step(NowUs(), events); };
	// KEEL_PAD_RELAY_THREAD=1: the old shape (a thread sleeping for the period). Default under KEEL_HOST=1: a GCD timer on a serial
	// queue at user-interactive QoS with a small leeway (input latency, and the kernel schedules it like the UI it serves).
	if (threaded) {
		while (!stop.load(std::memory_order_acquire)) {
			step();
			std::this_thread::sleep_for(std::chrono::microseconds(period_us));
		}
		return;
	}
	TickerConfig tc;
	tc.period_ns = static_cast<uint64_t>(period_us) * 1000u;
	tc.leeway_ns = std::min<uint64_t>(tc.period_ns / 20, 200000);
	tc.qos       = Qos::UserInteractive;
	tc.label     = "org.nps5.keel.pad";
	Ticker ticker(tc, step);
	ticker.Start();
	if (log) log("input relay: GCD timer, user-interactive QoS");
	while (!stop.load(std::memory_order_acquire)) {
		std::this_thread::sleep_for(std::chrono::milliseconds(20)); // this thread only waits for the stop flag
	}
	ticker.Stop();
}

} // namespace Keel::Host
