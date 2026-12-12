#ifndef KYTY_GRAPHICS_PSM_STALLSAMPLE_H_
#define KYTY_GRAPHICS_PSM_STALLSAMPLE_H_

// NPS5_PSM_LONG_FRAME_SAMPLE=1 (a diagnostic, off; needs NPS5_PSM_LONG_FRAME_MS): while no frame has ended for half the
// long-frame threshold, a sampler thread looks every few ms at the threads that are running: the instruction they are at
// (the image and symbol) and what the first registers hold, named by the memory layer (a window of such a size, a guest
// range with no window, ...). Page faults have no address in the process; a thread that is at a load or a copy in the
// middle of a fault has its pointer in a register. The long-frame line lists the most frequent (thread, code, memory)
// triples. This header is the counting and the line; the sampling is in psm_stallsample.mm. Pure:
// tests/psm/psm_stallsample_test.cpp.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace Libs::Graphics::Psm::StallSample {

struct Sample {
	std::string thread; // "psm draws"
	std::string code;   // "libsystem_platform.dylib`_platform_memmove+84"
	std::string memory; // "win 0x56e600000+64MB" or "" (no register held memory the layer knows)
};

class Counts {
public:
	void Add(const Sample& s) { counts_[std::make_tuple(s.thread, s.code, s.memory)]++; total_++; }
	[[nodiscard]] uint64_t Total() const { return total_; }
	void Clear() {
		counts_.clear();
		total_ = 0;
	}
	// "N samples: 14x psm draws in memmove+84 on win 0x..., 6x ..." (the top `n`), and the counts cleared.
	std::string Take(size_t n = 6) {
		if (total_ == 0) return {};
		std::vector<std::pair<uint64_t, std::tuple<std::string, std::string, std::string>>> v;
		for (const auto& [k, c]: counts_) v.emplace_back(c, k);
		std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
		std::string out = std::to_string(total_) + " samples:";
		for (size_t i = 0; i < v.size() && i < n; i++) {
			const auto& [thread, code, memory] = v[i].second;
			out += " " + std::to_string(v[i].first) + "x " + thread + " at " + code;
			if (!memory.empty()) out += " on " + memory;
			if (i + 1 < v.size() && i + 1 < n) out += ",";
		}
		Clear();
		return out;
	}

private:
	std::map<std::tuple<std::string, std::string, std::string>, uint64_t> counts_;
	uint64_t                                                             total_ = 0;
};

// NPS5_PSM_LONG_FRAME_SAMPLE=2: the call chain of a sampled thread as one text, the innermost first ("a < b < c"). Frames
// that repeat the one before are folded; at most `depth` are kept.
[[nodiscard]] inline std::string JoinStack(const std::vector<std::string>& frames, size_t depth = 16) {
	std::string out;
	size_t      kept = 0;
	for (size_t i = 0; i < frames.size() && kept < depth; i++) {
		if (i > 0 && frames[i] == frames[i - 1]) continue;
		if (kept++ > 0) out += " < ";
		out += frames[i];
	}
	return out;
}

// Whether a waiting (not running) thread is sampled in mode 2: only the threads a frame passes through.
[[nodiscard]] inline bool StackThread(const std::string& name, bool first_thread) {
	return first_thread || name == "psm draws" || name == "kyty:Thread_Gpu" || name == "kyty:CpSequencer" ||
	       name == "psm completion" || name == "psm events";
}

// Whether the sampler should look now: a frame is overdue by half the threshold.
[[nodiscard]] constexpr bool Overdue(uint64_t now_ns, uint64_t last_frame_ns, uint64_t threshold_ms) {
	return threshold_ms != 0 && last_frame_ns != 0 && now_ns > last_frame_ns &&
	       now_ns - last_frame_ns >= threshold_ms * 500'000ull;
}

} // namespace Libs::Graphics::Psm::StallSample

#endif // KYTY_GRAPHICS_PSM_STALLSAMPLE_H_
