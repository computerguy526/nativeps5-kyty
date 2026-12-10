// Emulated tilt for pads without a gyroscope: right stick -> tilt angles.
//
// A stick at rest is rarely exactly 128; a resting offset of 1 LSB used to give a constant tilt
// bias and (through the angular velocity derived from tilt changes) spikes from stick jitter.
// The stick is therefore passed through a rescaled rest deadzone: |n| <= TILT_REST_DEADZONE gives
// exactly zero tilt, beyond it the value is rescaled so full deflection is unchanged and the
// mapping is continuous at the deadzone edge.
//
// The idea of a rescaled rest deadzone for emulated tilt follows the technique of AstroHybrid's
// Kyty patch 0110; this is an independent reimplementation (no code taken from it).
#pragma once

#include <algorithm>
#include <cmath>

namespace Libs::Controller::TiltMath {

constexpr float TILT_MAX_ANGLE     = 0.7853982f; // 45 degrees at full stick deflection
constexpr float TILT_REST_DEADZONE = 0.10f;      // fraction of the stick half range

// One 0..255 stick axis (128 = centre) -> tilt angle in radians (-45..+45 degrees).
inline float StickToAngle(int value) {
	const float n = std::clamp((static_cast<float>(value) - 128.0f) / 127.0f, -1.0f, 1.0f);
	const float a = std::fabs(n);
	if (a <= TILT_REST_DEADZONE) {
		return 0.0f;
	}
	const float scaled = (a - TILT_REST_DEADZONE) / (1.0f - TILT_REST_DEADZONE);
	return (n < 0.0f ? -scaled : scaled) * TILT_MAX_ANGLE;
}

} // namespace Libs::Controller::TiltMath
