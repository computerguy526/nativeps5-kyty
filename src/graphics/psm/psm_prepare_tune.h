// How many threads a cold prepare builds with, per machine and without fixed numbers (USER 12-13):
//  1. the start: max(80 % of the active cores, Metal's own count of compiles at once), at most the active cores;
//  2. while it runs: PrepareTuner hill-climbs by one thread at a time on the items finished per second;
//  3. what it learned is kept per machine (model, cores, Metal's count, OS major) and is the start next time.
// No GPU, no Metal: the tuner is fed the count of finished items and the time.
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace Libs::Graphics::Psm::Prepare {

// The first thread count. cores 0 (unknown): 2. NPS5_PSM_PREPARE_THREADS (word) replaces all of it (2..256).
[[nodiscard]] inline uint32_t StartThreads(uint32_t cores, uint32_t metal_at_once) {
	if (cores == 0) {
		return 2;
	}
	const uint32_t most = std::max(2u, static_cast<uint32_t>(uint64_t {cores} * 4u / 5u));
	return std::clamp(std::max(most, metal_at_once), std::min(2u, cores), std::max(cores, 2u));
}
[[nodiscard]] inline std::optional<uint32_t> ThreadsWord(const char* word) {
	if (word == nullptr || *word == 0) {
		return std::nullopt;
	}
	return static_cast<uint32_t>(std::clamp<int64_t>(std::strtoll(word, nullptr, 0), 2, 256));
}

// NPS5_PSM_PREPARE_SLICE=i/N (default off): one of N parallel prepare processes. Metal compiles pipelines through one compiler connection
// per process (serial); N headless prepare processes, each building every N-th item and all sharing Metal's disk cache, compile N at once.
// A last full prepare then finds everything in Metal's cache. A word that is not "i/N" with 1 < N <= 64 and i < N means no slice.
struct Slice {
	uint32_t index = 0;
	uint32_t count = 1;
	[[nodiscard]] bool Active() const { return count > 1; }
	[[nodiscard]] bool Mine(uint64_t n) const { return count <= 1 || n % count == index; }
};
[[nodiscard]] inline Slice SliceWord(const char* word) {
	if (word == nullptr || *word == 0) {
		return {};
	}
	char*      end = nullptr;
	const auto i   = std::strtoll(word, &end, 10);
	if (end == word || *end != '/') {
		return {};
	}
	char*      end2 = nullptr;
	const auto n    = std::strtoll(end + 1, &end2, 10);
	if (end2 == end + 1 || *end2 != 0 || n < 2 || n > 64 || i < 0 || i >= n) {
		return {};
	}
	return {static_cast<uint32_t>(i), static_cast<uint32_t>(n)};
}

// Hill-climb on a throughput that is not steady (the items differ, and kernels come first). A trial count is measured between
// two windows at the base count, so a slow drift of the item mix cancels; it is taken when it beats their mean by 5 %.
// Windows: 3 s and 50 items, or 6 s.
class PrepareTuner {
public:
	PrepareTuner(uint32_t start, uint32_t lo, uint32_t hi, double min_s = 3.0, uint64_t min_items = 50, double max_s = 6.0)
	    : m_lo(std::max(lo, 1u)), m_hi(std::max(hi, std::max(lo, 1u))), m_base(std::clamp(start, m_lo, m_hi)), m_count(m_base),
	      m_min_s(min_s), m_min_items(min_items), m_max_s(max_s) {}

	// items: finished so far; now_s: any steady clock. Returns the thread count to run with now.
	uint32_t Feed(uint64_t items, double now_s) {
		if (!m_started) {
			m_started = true;
			m_t0      = now_s;
			m_i0      = items;
			return m_count;
		}
		const double dt = now_s - m_t0;
		const auto   di = items - m_i0;
		if (!((dt >= m_min_s && di >= m_min_items) || (dt >= m_max_s && di > 0))) {
			return m_count;
		}
		Window(static_cast<double>(di) / dt);
		m_t0 = now_s;
		m_i0 = items;
		return m_count;
	}
	[[nodiscard]] uint32_t Count() const { return m_count; }
	// The count that held up: where the climb is (the trial is not one until it was taken).
	[[nodiscard]] uint32_t Best() const { return m_base; }
	[[nodiscard]] uint32_t Windows() const { return m_windows; }
	[[nodiscard]] bool     Settled() const { return m_closed[0] && m_closed[1]; }

private:
	enum class Phase { Base1, Trial, Base2 };

	bool InRange(int64_t n) const { return n >= m_lo && n <= m_hi; }

	// Where to look next from the base, or false (both sides are done).
	bool PickTrial() {
		for (int tries = 0; tries < 2; ++tries) {
			const int side = m_dir > 0 ? 1 : 0;
			if (!m_closed[side] && InRange(static_cast<int64_t>(m_base) + m_dir)) {
				m_trial = static_cast<uint32_t>(static_cast<int64_t>(m_base) + m_dir);
				return true;
			}
			m_closed[side] = true;
			m_dir          = -m_dir;
		}
		return false;
	}
	void GoTrial() {
		if (PickTrial()) {
			m_count = m_trial;
			m_phase = Phase::Trial;
		} else {
			m_count = m_base; // settled: stay, look again later
			m_phase = Phase::Base1;
			m_idle  = 0;
		}
	}

	void Window(double rate) {
		++m_windows;
		switch (m_phase) {
		case Phase::Base1:
			if (Settled()) {
				m_a1 = rate;
				if (++m_idle >= 12) { // the mix changed meanwhile: try again
					m_closed[0] = m_closed[1] = false;
					GoTrial();
				}
				return;
			}
			m_a1 = rate;
			GoTrial();
			return;
		case Phase::Trial:
			m_tr    = rate;
			m_count = m_base;
			m_phase = Phase::Base2;
			return;
		case Phase::Base2: {
			const double mean = 0.5 * (m_a1 + rate);
			if (m_tr > mean * 1.05) { // taken: go on the same way, the old side is behind
				const int old_side = m_dir > 0 ? 0 : 1;
				m_base             = m_trial;
				m_count            = m_base;
				m_closed[old_side] = true;
				m_closed[1 - old_side] = false;
				m_phase = Phase::Base1; // (measure the new base, then try the next)
			} else {
				m_closed[m_dir > 0 ? 1 : 0] = true;
				m_dir                       = -m_dir;
				m_a1                        = rate; // this window is the base window of the next trial
				GoTrial();
			}
			return;
		}
		}
	}

	uint32_t m_lo, m_hi, m_base, m_count, m_trial = 0, m_windows = 0, m_idle = 0;
	double   m_min_s;
	uint64_t m_min_items;
	double   m_max_s;
	int      m_dir = 1;
	bool     m_closed[2] {false, false}; // [0]: below the base is done, [1]: above
	bool     m_started = false;
	Phase    m_phase   = Phase::Base1;
	double   m_t0 = 0, m_a1 = 0, m_tr = 0;
	uint64_t m_i0 = 0;
};

// What a machine learned. One line "key=threads" per machine; a line that does not parse is dropped.
[[nodiscard]] inline std::string MachineKey(const std::string& model, uint32_t cores, uint32_t metal, int os_major) {
	std::string m = model;
	for (auto& c: m) {
		if (c == '=' || c == '\n' || c == '\r' || c == ' ') {
			c = '_';
		}
	}
	return m + "|" + std::to_string(cores) + "|" + std::to_string(metal) + "|" + std::to_string(os_major);
}
[[nodiscard]] inline std::optional<uint32_t> ParseLearned(const std::string& text, const std::string& key) {
	std::istringstream in(text);
	for (std::string line; std::getline(in, line);) {
		const auto eq = line.rfind('=');
		if (eq == std::string::npos || line.compare(0, eq, key) != 0) {
			continue;
		}
		const auto digits = line.substr(eq + 1);
		if (digits.empty() || digits.size() > 4 || digits.find_first_not_of("0123456789") != std::string::npos) {
			return std::nullopt;
		}
		const auto n = std::strtoul(digits.c_str(), nullptr, 10);
		return n >= 2 && n <= 256 ? std::optional<uint32_t>(static_cast<uint32_t>(n)) : std::nullopt;
	}
	return std::nullopt;
}
[[nodiscard]] inline std::string StoreLearned(const std::string& text, const std::string& key, uint32_t threads) {
	std::vector<std::string> keep;
	std::istringstream       in(text);
	for (std::string line; std::getline(in, line);) {
		const auto eq = line.rfind('=');
		if (eq != std::string::npos && eq > 0 && eq + 1 < line.size() && line.compare(0, eq, key) != 0) {
			keep.push_back(line);
		}
	}
	if (keep.size() > 15) {
		keep.erase(keep.begin(), keep.end() - 15);
	}
	keep.push_back(key + "=" + std::to_string(threads));
	std::string out;
	for (const auto& l: keep) {
		out += l + "\n";
	}
	return out;
}
[[nodiscard]] inline std::optional<uint32_t> LoadLearned(const std::filesystem::path& file, const std::string& key) {
	std::ifstream in(file);
	if (!in) {
		return std::nullopt;
	}
	std::stringstream text;
	text << in.rdbuf();
	return ParseLearned(text.str(), key);
}
inline void SaveLearned(const std::filesystem::path& file, const std::string& key, uint32_t threads) {
	std::string old;
	{
		std::ifstream in(file);
		std::stringstream text;
		if (in) {
			text << in.rdbuf();
			old = text.str();
		}
	}
	auto tmp = file;
	tmp += ".tmp";
	{
		std::ofstream out(tmp, std::ios::trunc);
		out << StoreLearned(old, key, threads);
		if (!out) {
			return;
		}
	}
	std::error_code ec;
	std::filesystem::rename(tmp, file, ec);
}

} // namespace Libs::Graphics::Psm::Prepare
