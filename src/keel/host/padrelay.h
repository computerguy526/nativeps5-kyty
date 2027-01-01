#ifndef KEEL_HOST_PADRELAY_H_
#define KEEL_HOST_PADRELAY_H_

// Keel pad relay: reads a pad (through an abstract PadBackend) and publishes it to the host's pad library through the
// KytyGpuHostCallbacks table (ABI 1.x), and applies the game's pad output (rumble, light bar, trigger effects) back.
// Same behaviour as the Relay() of hybrid/kytyGpuBridge.cpp (state, touch slots, motion plan, orientation-derived rate, output
// diffing, the 500 ms re-checks), but with no SDL and no Kyty controller in this file: tests drive it with a fake backend,
// including a scripted virtual pad (NPS5_VPAD_SCRIPT-style events) end to end to publish_pad.
// KEEL_HOST=1 selects it in the bridge; KEEL_HOST=0 (default) keeps the old inline relay untouched.

#include "hybrid/kytyGpuApi.h"
#include "hybrid/padMotion.h"
#include "hybrid/padTouch.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>

namespace Keel::Host {

// One read of the pad in the shell's own units (Kyty pad space: touch 1920x943; accel in g; rad/s).
struct PadSample {
	uint32_t buttons      = 0;
	uint8_t  sticks[4]    = {128, 128, 128, 128};
	uint8_t  l2 = 0, r2   = 0;
	bool     connected    = true;
	uint8_t  touch_num    = 0;
	struct Touch {
		uint16_t x  = 0;
		uint16_t y  = 0;
		uint8_t  id = 0;
	} touch[2];
	float accel_g[3]    = {0.0f, 1.0f, 0.0f};
	float gyro[3]       = {0.0f, 0.0f, 0.0f};
	float orientation[4] = {0.0f, 0.0f, 0.0f, 1.0f};
};

struct PadSensors {
	bool  has_sensors = false;
	int   type        = 0; // SDL_GamepadType value
	float rate_hz     = 0.0f;
};

struct PadMotionStatus {
	bool     have = false;
	bool     live = false;
	uint64_t accel_events = 0, gyro_events = 0, events_total = 0, events_unrouted = 0, rearms = 0;
};

class PadBackend {
public:
	virtual ~PadBackend() = default;
	virtual bool            ReadState(PadSample& out) = 0; // false: nothing to publish this round
	// Buttons that went down and up again since the last call (a tap shorter than the relay period). Default: none known.
	// Reference: AnyPS5 libScePad keeps every button transition (PadState.cpp, pressedSinceRead / "every button transition is kept")
	// so a tap is never lost between two polls; the relay republishes such a tap as one extra state before the current one.
	virtual uint32_t        TakeTapped() { return 0; }
	virtual PadSensors      Sensors()                 = 0;
	virtual PadMotionStatus Motion()                  = 0;
	virtual int             ActiveId() { return 0; }
	virtual std::string     Describe() { return {}; }  // one-line description of the active pad ("" = none)
	virtual void            KeepSensors() {}
	virtual void            SetVibration(uint8_t large, uint8_t small) = 0;
	virtual void            SetLightBar(uint8_t r, uint8_t g, uint8_t b) = 0;
	virtual void            ResetLightBar() = 0;
	// scePadSetTriggerEffect's parameter: mask byte, 7 bytes padding, two 56-byte commands (120 bytes).
	virtual void SetTriggerEffect(const uint8_t param[120]) = 0;
	virtual std::string StatusLine(bool pad_has_sensors, const PadMotionStatus& m, bool motion_held) {
		(void)pad_has_sensors; (void)m; (void)motion_held;
		return {};
	}
};

using LogFn = std::function<void(const char*)>;

struct PadRelayConfig {
	const char* motion_env     = nullptr; // ASTROHYBRID_PAD_MOTION
	bool        motion_log     = false;   // ASTROHYBRID_PAD_MOTION_LOG=1
	const char* motion_rec     = nullptr; // ASTROHYBRID_PAD_MOTION_REC (file path)
	const char* dyld_path      = nullptr;
	uint64_t    recheck_us     = 500000;
	uint64_t    log_period_us  = 1000000;
};

class PadRelay {
public:
	PadRelay(PadBackend& backend, const KytyGpuHostCallbacks& host, PadRelayConfig cfg = {}, LogFn log = {});
	~PadRelay();

	// One round at `now_us` (monotonic microseconds): periodic checks, read, publish, apply output.
	void Step(uint64_t now_us, bool events = false);
	// In event mode Step only services output and sensor maintenance. The
	// controller callback owns the touch map and orientation history.
	void PublishEvent(const PadSample& data, bool has_sensors, uint64_t now_us);

	// Counters for tests and status lines.
	uint64_t Published() const { return m_published; }
	uint64_t Taps() const { return m_taps; }
	uint64_t MotionPublished() const { return m_motion_n; }
	bool     MotionOn() const { return m_motion; }
	bool     MotionHeld() const { return m_motion_held; }

private:
	void Log(const char* fmt, ...) __attribute__((format(printf, 2, 3)));
	void ApplyOutput();
	KytyGpuPadState Encode(const PadSample& data);
	void PrepareGyro(const PadSample& data, uint64_t now_us, float gyro[3]);
	void SendMotion(const Hybrid::PadMotion::Sample& sample);
	void Recheck(uint64_t now_us);

	PadBackend&                m_pad;
	KytyGpuHostCallbacks       m_host;
	PadRelayConfig             m_cfg;
	LogFn                      m_log;
	Hybrid::PadTouch::SlotMap  m_slots;
	Hybrid::PadMotion::RateEstimator m_rate;
	Hybrid::PadMotion::Sample  m_last_sample;
	PadSensors                 m_sensors;
	bool                       m_pad_has_sensors = false;
	bool                       m_motion          = false;
	bool                       m_motion_held     = false;
	bool                       m_motion_seen     = false;
	bool                       m_problem_logged  = false;
	bool                       m_started         = false;
	int                        m_logged_pad_id   = -1;
	uint64_t                   m_check_us        = 0;
	uint64_t                   m_log_us          = 0;
	uint64_t                   m_published       = 0;
	uint64_t                   m_motion_n        = 0;
	uint64_t                   m_taps            = 0;
	uint64_t                   m_prev_us         = 0;
	float                      m_prev_q[4]       = {0.0f, 0.0f, 0.0f, 1.0f};
	bool                       m_prev_valid      = false;
	uint32_t                   m_out_seen        = 0;
	KytyGpuPadOutput           m_out_applied {};
	std::FILE*                 m_rec             = nullptr;
};

} // namespace Keel::Host

#endif
