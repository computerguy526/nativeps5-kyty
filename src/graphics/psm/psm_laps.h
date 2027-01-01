#ifndef KYTY_GRAPHICS_PSM_LAPS_H_
#define KYTY_GRAPHICS_PSM_LAPS_H_

// psm: where one operation's CPU time goes, lap by lap (the dispatch profile NPS5_PSM_DISPATCHPROF, psm_compute.mm;
// the draw profile NPS5_PSM_DRAWPROF has its own in psm_draw.mm). One thread. No Metal: tests/psm/psm_laps_test.cpp.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace Libs::Graphics::Psm {

template <size_t N>
struct Laps {
	uint64_t last = 0, count = 0, ns[N] {};
	bool     open = false;

	void Begin(uint64_t now) {
		last = now;
		open = true;
		count++;
	}
	// The time since the last mark goes to `lap`.
	void Mark(size_t lap, uint64_t now) {
		if (open && lap < N) {
			ns[lap] += now - last;
			last = now;
		}
	}
	void End(size_t lap, uint64_t now) {
		Mark(lap, now);
		open = false;
	}
	// " name ns-an-operation ..." and the total; resets.
	std::string Line(const char* const (&names)[N]) {
		std::string out;
		uint64_t    all = 0;
		char        buf[64];
		for (size_t i = 0; i < N; i++) {
			all += ns[i];
			std::snprintf(buf, sizeof(buf), " %s %.0f", names[i], count != 0 ? static_cast<double>(ns[i]) / static_cast<double>(count) : 0.0);
			out += buf;
			ns[i] = 0;
		}
		std::snprintf(buf, sizeof(buf), " | all %.0f", count != 0 ? static_cast<double>(all) / static_cast<double>(count) : 0.0);
		out += buf;
		count = 0;
		return out;
	}
};

} // namespace Libs::Graphics::Psm

#endif // KYTY_GRAPHICS_PSM_LAPS_H_
