#ifndef KYTY_GRAPHICS_PSM_LONGFRAME_H_
#define KYTY_GRAPHICS_PSM_LONGFRAME_H_

// NPS5_PSM_LONG_FRAME_MS=<n> (a diagnostic, off): a line for every frame whose time since the frame before is over n ms,
// with the time counters that grew during it ("window make 150.2, cpuread wait 3.3, ..."): the split of a one-frame
// hitch that the 10-s statistics average away. The counters are running totals in ns (windows made, residency
// commits, waits by reason, GPU busy, the CPU time of the threads ...); the caller names them. Pure:
// tests/psm/psm_longframe_test.cpp.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

namespace Libs::Graphics::Psm::LongFrame {

struct Counter {
	std::string name;
	uint64_t    total_ns; // running total
};

class Tracker {
public:
	explicit Tracker(uint64_t threshold_ms = 0) : threshold_ns_(threshold_ms * 1'000'000ull) {}

	[[nodiscard]] bool On() const { return threshold_ns_ != 0; }

	// Once per frame. Returns the line when the frame was long (and `frame` counts the frames so far), else empty.
	// A counter that grew by under 0.5 ms is left out; the biggest come first (at most 10). A counter not seen before
	// (a thread that began) counts with its whole total. `note` ends the line (page faults, ...).
	std::string Observe(uint64_t now_ns, uint64_t frame, const std::vector<Counter>& counters, const std::string& note = {}) {
		std::string out;
		if (!On()) return out;
		if (last_ns_ != 0 && now_ns - last_ns_ >= threshold_ns_) {
			struct Grown {
				const std::string* name;
				uint64_t           ns;
			};
			std::vector<Grown> grown;
			for (const auto& c: counters) {
				const auto     it   = last_.find(c.name);
				const uint64_t base = it != last_.end() ? it->second : 0;
				const uint64_t d    = c.total_ns >= base ? c.total_ns - base : 0;
				if (d >= 500'000ull) grown.push_back({&c.name, d});
			}
			std::sort(grown.begin(), grown.end(), [](const Grown& a, const Grown& b) { return a.ns > b.ns; });
			char buf[160];
			std::snprintf(buf, sizeof(buf), "[psm] long frame %llu: %.1f ms since the last |",
			              static_cast<unsigned long long>(frame), double(now_ns - last_ns_) / 1e6);
			out = buf;
			if (grown.empty()) out += " no counter grew by 0.5 ms (time spent in the game or the OS)";
			for (size_t i = 0; i < grown.size() && i < 10; i++) {
				std::snprintf(buf, sizeof(buf), " %s %.1f ms%s", grown[i].name->c_str(), double(grown[i].ns) / 1e6,
				              i + 1 < grown.size() && i + 1 < 10 ? "," : "");
				out += buf;
			}
			if (!note.empty()) out += " | " + note;
		}
		last_ns_ = now_ns;
		for (const auto& c: counters) last_[c.name] = c.total_ns;
		return out;
	}

private:
	uint64_t                          threshold_ns_ = 0, last_ns_ = 0;
	std::map<std::string, uint64_t>   last_;
};

} // namespace Libs::Graphics::Psm::LongFrame

#endif // KYTY_GRAPHICS_PSM_LONGFRAME_H_
