// Emulated tilt rest deadzone: pure stick -> angle mapping (header only, no SDL).
#include "libs/tiltMath.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {
void Check(bool condition, const char* text) {
	if (!condition) {
		std::fprintf(stderr, "TiltMathTests: %s\n", text);
		std::abort();
	}
}
} // namespace

int main() {
	using namespace Libs::Controller::TiltMath;
	// A resting stick and its jitter: exactly zero tilt.
	for (int v = 126; v <= 130; v++) {
		Check(StickToAngle(v) == 0.0f, "rest jitter 126..130 gives tilt");
	}
	// Inside the dead zone (10 % of 127 = 12.7 counts) is zero on both sides.
	Check(StickToAngle(128 + 12) == 0.0f && StickToAngle(128 - 12) == 0.0f, "dead zone interior not zero");
	// Full deflection unchanged (45 degrees), symmetric.
	Check(std::fabs(StickToAngle(255) - TILT_MAX_ANGLE) < 1e-5f, "full positive deflection changed");
	Check(std::fabs(StickToAngle(1) + TILT_MAX_ANGLE) < 1e-5f, "value 1 is full negative");
	Check(std::fabs(StickToAngle(0) + TILT_MAX_ANGLE) < 1e-5f, "value 0 clamps to full negative");
	// Continuity at the edge: one count beyond the dead zone is a small tilt, not a jump.
	const float edge = StickToAngle(128 + 13);
	Check(edge > 0.0f && edge < 0.01f, "dead zone edge not continuous");
	// Monotonic and odd.
	float prev = StickToAngle(0);
	for (int v = 1; v <= 255; v++) {
		const float a = StickToAngle(v);
		Check(a >= prev, "mapping not monotonic");
		prev = a;
	}
	for (int d = 0; d <= 127; d++) {
		Check(StickToAngle(128 + d) == -StickToAngle(128 - d), "mapping not odd about 128");
	}
	// Out of range input is clamped.
	Check(std::fabs(StickToAngle(1000) - TILT_MAX_ANGLE) < 1e-5f, "clamp high");
	Check(std::fabs(StickToAngle(-1000) + TILT_MAX_ANGLE) < 1e-5f, "clamp low");
	std::printf("TiltMathTests: OK\n");
	return 0;
}
