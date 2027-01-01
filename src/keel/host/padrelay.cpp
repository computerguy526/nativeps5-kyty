#include "keel/host/padrelay.h"

#include "keel/host/signpost.h"

#include <algorithm>
#include <cstdarg>

namespace Keel::Host {

namespace PM = Hybrid::PadMotion;

PadRelay::PadRelay(PadBackend& backend, const KytyGpuHostCallbacks& host, PadRelayConfig cfg, LogFn log)
    : m_pad(backend), m_host(host), m_cfg(cfg), m_log(std::move(log)) {
	m_sensors         = m_pad.Sensors();
	m_pad_has_sensors = m_sensors.has_sensors;
	m_motion          = PM::Wanted(m_cfg.motion_env, m_sensors.has_sensors) && m_host.publish_pad_motion != nullptr;
	if (const auto problem = PM::HostMotionProblem(m_cfg.motion_env, m_sensors.has_sensors, m_host.publish_pad_motion != nullptr,
	                                               m_cfg.dyld_path);
	    !problem.empty()) {
		Log("%s", problem.c_str());
		m_problem_logged = true;
	}
	Log("input relay: motion sensors %s (pad type %s, %s%s, %.0f Hz)", m_motion ? "-> host" : "not relayed",
	    PM::TypeName(m_sensors.type), m_sensors.has_sensors ? "has gyro+accel" : "no sensors",
	    m_cfg.motion_env != nullptr ? ", ASTROHYBRID_PAD_MOTION set" : "", static_cast<double>(m_sensors.rate_hz));
	if (m_cfg.motion_rec != nullptr && m_cfg.motion_rec[0] != '\0') {
		m_rec = std::fopen(m_cfg.motion_rec, "w");
	}
}

PadRelay::~PadRelay() {
	if (m_rec != nullptr) std::fclose(m_rec);
}

void PadRelay::Log(const char* fmt, ...) {
	if (!m_log) return;
	char    buf[512];
	va_list ap;
	va_start(ap, fmt);
	std::vsnprintf(buf, sizeof buf, fmt, ap);
	va_end(ap);
	m_log(buf);
}

// The game's pad requests reach the pad hardware: only what changed is sent again (ABI 1.4).
void PadRelay::ApplyOutput() {
	if (m_host.fetch_pad_output == nullptr) return;
	KytyGpuPadOutput out {};
	if (m_host.fetch_pad_output(m_host.user, 0, &m_out_seen, &out) <= 0) return;
	const auto& ap          = m_out_applied;
	const uint8_t motor_large = std::max(out.vibration_large, out.audio_vibration_large);
	const uint8_t motor_small = std::max(out.vibration_small, out.audio_vibration_small);
	if (motor_large != std::max(ap.vibration_large, ap.audio_vibration_large) ||
	    motor_small != std::max(ap.vibration_small, ap.audio_vibration_small) || ap.sequence == 0) {
		m_pad.SetVibration(motor_large, motor_small);
	}
	if (out.light_bar_valid != ap.light_bar_valid || std::memcmp(out.light_bar, ap.light_bar, sizeof(out.light_bar)) != 0) {
		if (out.light_bar_valid != 0) {
			m_pad.SetLightBar(out.light_bar[0], out.light_bar[1], out.light_bar[2]);
		} else {
			m_pad.ResetLightBar();
		}
	}
	alignas(8) uint8_t param[120] {};
	for (int trigger = 0; trigger < 2; ++trigger) {
		if (out.trigger_set[trigger] != 0 &&
		    (ap.trigger_set[trigger] == 0 || std::memcmp(out.trigger_command[trigger], ap.trigger_command[trigger], 56) != 0)) {
			param[0] |= static_cast<uint8_t>(1u << trigger);
			std::memcpy(param + 8 + 56 * trigger, out.trigger_command[trigger], 56);
		}
	}
	if (param[0] != 0) m_pad.SetTriggerEffect(param);
	out.sequence = out.sequence != 0 ? out.sequence : 1;
	m_out_applied = out;
}

// Every 500 ms: the pad may connect (or change) after the relay started.
void PadRelay::Recheck(uint64_t now_us) {
	m_check_us         = now_us;
	m_sensors          = m_pad.Sensors();
	m_pad_has_sensors  = m_sensors.has_sensors;
	if (const int id = m_pad.ActiveId(); id != m_logged_pad_id) {
		m_logged_pad_id = id;
		const std::string d = m_pad.Describe();
		if (!d.empty()) Log("input relay: %s", d.c_str());
	}
	m_pad.KeepSensors();
	const bool want = PM::Wanted(m_cfg.motion_env, m_sensors.has_sensors) && m_host.publish_pad_motion != nullptr;
	if (!m_problem_logged) {
		if (const auto problem = PM::HostMotionProblem(m_cfg.motion_env, m_sensors.has_sensors,
		                                               m_host.publish_pad_motion != nullptr, m_cfg.dyld_path);
		    !problem.empty()) {
			Log("%s", problem.c_str());
			m_problem_logged = true;
		}
	}
	if (want != m_motion) {
		m_motion = want;
		Log("input relay: motion sensors %s (pad type %s)", m_motion ? "-> host" : "not relayed", PM::TypeName(m_sensors.type));
	}
}

KytyGpuPadState PadRelay::Encode(const PadSample& data) {
	KytyGpuPadState state {};
	state.buttons   = data.buttons;
	std::memcpy(state.sticks, data.sticks, 4);
	state.l2        = data.l2;
	state.r2        = data.r2;
	state.connected = data.connected ? 1 : 0;
	Hybrid::PadTouch::Contact contacts[2];
	m_slots.Map(data.touch_num, data.touch, contacts);
	for (int i = 0; i < 2; ++i) {
		state.touch[i].active = contacts[i].active ? 1 : 0;
		state.touch[i].x      = contacts[i].x;
		state.touch[i].y      = contacts[i].y;
		state.touch[i].id     = contacts[i].id;
	}
	return state;
}

void PadRelay::PrepareGyro(const PadSample& data, uint64_t now_us, float gyro[3]) {
	const float* q      = data.orientation;
	// A pad without a gyroscope (emulated tilt) reports orientation only: derive the rate.
	if (m_prev_valid && gyro[0] == 0.0f && gyro[1] == 0.0f && gyro[2] == 0.0f) {
		(void)PM::RateFromOrientation(m_prev_q, q, static_cast<float>(now_us - m_prev_us) * 1e-6f, gyro);
	}
	std::memcpy(m_prev_q, q, sizeof(m_prev_q));
	m_prev_us    = now_us;
	m_prev_valid = true;
}

void PadRelay::SendMotion(const PM::Sample& sample) {
	KytyGpuPadMotion sensors {};
	std::memcpy(sensors.acceleration, sample.accel, sizeof sensors.acceleration);
	std::memcpy(sensors.angular_velocity, sample.gyro, sizeof sensors.angular_velocity);
	m_host.publish_pad_motion(m_host.user, 0, &sensors);
}

void PadRelay::PublishEvent(const PadSample& data, bool has_sensors, uint64_t now_us) {
	if (m_host.publish_pad == nullptr) return;
	const auto state = Encode(data);
	if (m_host.publish_pad_motion != nullptr && PM::Wanted(m_cfg.motion_env, has_sensors)) {
		float gyro[3] = {data.gyro[0], data.gyro[1], data.gyro[2]};
		PrepareGyro(data, now_us, gyro);
		PM::Sample sample;
		if (PM::FromPadData(data.accel_g, gyro, now_us, &sample)) {
			SendMotion(sample);
			if (m_rec != nullptr) {
				const auto text = PM::FormatTraceLine(sample);
				std::fwrite(text.data(), 1, text.size(), m_rec);
			}
		}
	} else if (m_prev_valid) {
		// No following tick to age out a disconnected sensor's last rotation.
		SendMotion(PM::Sample{});
		m_prev_valid = false;
	}
	m_host.publish_pad(m_host.user, 0, &state);
}

void PadRelay::Step(uint64_t now_us, bool events) {
	KEEL_SIGNPOST_INTERVAL(sp, "pad_step");
	if (!m_started) {
		m_started = true;
		m_check_us = m_log_us = now_us;
	}
	if (now_us < m_check_us) m_check_us = now_us; // a clock that went back must not turn every round into a re-check
	if (now_us - m_check_us >= m_cfg.recheck_us) Recheck(now_us);

	if (events) {
		if (m_motion && m_cfg.motion_log && now_us - m_log_us >= m_cfg.log_period_us) {
			m_log_us = now_us;
			const auto status = m_pad.Motion();
			const auto plan = PM::PlanRelay(m_pad_has_sensors, status.have && status.live);
			const auto line = m_pad.StatusLine(m_pad_has_sensors, status, plan.motion_flagged);
			if (!line.empty()) Log("%s", line.c_str());
		}
		ApplyOutput();
		return;
	}

	PadSample data;
	if (m_pad.ReadState(data) && m_host.publish_pad != nullptr) {
		const auto state = Encode(data);
		if (m_motion) {
			float       gyro[3] = {data.gyro[0], data.gyro[1], data.gyro[2]};
			PrepareGyro(data, now_us, gyro);
			const PadMotionStatus st = m_pad.Motion();
			const auto plan = PM::PlanRelay(m_pad_has_sensors, st.have && st.live);
			if (plan.motion_flagged != m_motion_held) {
				m_motion_held = plan.motion_flagged;
				Log("input relay: motion %s (pad type %s, sdl sensor events accel %llu gyro %llu, unrouted %llu)",
				    plan.motion_flagged ? "NOT live: the pad claims sensors but SDL delivers none; the motion values are the neutral "
				                          "default pose (buttons and sticks unaffected)"
				                        : "live: the pad's readings",
				    PM::TypeName(m_sensors.type), static_cast<unsigned long long>(st.accel_events),
				    static_cast<unsigned long long>(st.gyro_events), static_cast<unsigned long long>(st.events_unrouted));
			}
			PM::Sample sample;
			if (PM::FromPadData(data.accel_g, gyro, now_us, &sample)) {
				SendMotion(sample);
				m_last_sample = sample;
				++m_motion_n;
				m_rate.Add(now_us);
				if (m_rec != nullptr) {
					const std::string text = PM::FormatTraceLine(sample);
					std::fwrite(text.data(), 1, text.size(), m_rec);
				}
				if (!m_motion_seen && (sample.gyro[0] != 0.0f || sample.gyro[1] != 0.0f || sample.gyro[2] != 0.0f)) {
					m_motion_seen = true;
					Log("input relay: first motion sample, accel %.2f %.2f %.2f m/s^2, gyro %.3f %.3f %.3f rad/s", sample.accel[0],
					    sample.accel[1], sample.accel[2], sample.gyro[0], sample.gyro[1], sample.gyro[2]);
				}
			}
			if (m_cfg.motion_log && now_us - m_log_us >= m_cfg.log_period_us) {
				m_log_us = now_us;
				Log("%s sensor_rate=%.0fHz", PM::FormatLogLine(PM::TypeName(m_sensors.type), m_rate.Hz(), m_last_sample, m_motion_n).c_str(),
				    static_cast<double>(m_sensors.rate_hz));
				const std::string status = m_pad.StatusLine(m_pad_has_sensors, st, m_motion_held);
				if (!status.empty()) Log("%s", status.c_str());
			}
		}
		// A tap that began and ended between two reads: show it for one state of its own (AnyPS5 keeps every transition).
		if (const uint32_t tapped = m_pad.TakeTapped() & ~data.buttons; tapped != 0) {
			KytyGpuPadState tap = state;
			tap.buttons         = data.buttons | tapped;
			m_host.publish_pad(m_host.user, 0, &tap);
			++m_published;
			++m_taps;
		}
		m_host.publish_pad(m_host.user, 0, &state);
		++m_published;
	}
	ApplyOutput();
}

} // namespace Keel::Host
