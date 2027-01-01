#ifndef KYTY_GRAPHICS_PSM_GAPCAUSE_H_
#define KYTY_GRAPHICS_PSM_GAPCAUSE_H_

// NPS5_PSM_GAP_CAUSE=1 (diagnosis, default off): every gap the GPU had between two of our command buffers (the "gpu gaps" line:
// `queued` = the next buffer had been committed before the one ahead ended, `late` = it had not) is tagged with the cause of the
// commit that made the buffer that ended it (slice end, eop, flip, cpu read, ...; "split" for NPS5_PSM_PASS_COMMIT / GPU_TS_SPLIT
// buffers) and with the cause of the buffer before it, and counted in a duration histogram. wolvdiag 12-23: 6-22 ms of a combat frame
// are gaps and nobody knows which commit reason precedes them. Pure counters, no Metal: tests/psm/psm_gapcause_test.cpp.

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>

namespace Libs::Graphics::Psm::GapCause {

constexpr size_t MaxCauses = 16;
constexpr size_t Buckets   = 8;
// upper edges in ms; the last bucket is open
constexpr std::array<double, Buckets - 1> Edges = {0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0};

[[nodiscard]] constexpr size_t Bucket(double ms) {
	for (size_t i = 0; i < Edges.size(); i++) {
		if (ms < Edges[i]) return i;
	}
	return Buckets - 1;
}

class Table {
public:
	// The id of a cause name (a literal or any stable text; copied). The 16th and later names share "other".
	uint8_t Intern(const char* name) {
		if (name == nullptr) name = "?";
		const size_t n = count_.load(std::memory_order_acquire);
		for (size_t i = 0; i < n; i++) {
			if (std::strcmp(names_[i].text, name) == 0) return static_cast<uint8_t>(i);
		}
		std::lock_guard lock(mutex_);
		for (size_t i = 0; i < count_.load(); i++) {
			if (std::strcmp(names_[i].text, name) == 0) return static_cast<uint8_t>(i);
		}
		if (count_.load() >= MaxCauses - 1) {
			if (count_.load() == MaxCauses - 1) { // the last slot is the shared "other"
				std::snprintf(names_[MaxCauses - 1].text, sizeof(names_[0].text), "other");
				count_.store(MaxCauses, std::memory_order_release);
			}
			return static_cast<uint8_t>(MaxCauses - 1);
		}
		const size_t i = count_.load();
		std::snprintf(names_[i].text, sizeof(names_[i].text), "%s", name);
		count_.store(i + 1, std::memory_order_release);
		return static_cast<uint8_t>(i);
	}
	[[nodiscard]] const char* Name(uint8_t id) const { return id < count_.load(std::memory_order_acquire) ? names_[id].text : "?"; }
	[[nodiscard]] size_t Count() const { return count_.load(std::memory_order_acquire); }

	// A gap of `ns` before a buffer committed for `cur`, after one committed for `prev`.
	void Note(uint8_t cur, uint8_t prev, uint64_t ns, bool queued) {
		cur  = cur < MaxCauses ? cur : static_cast<uint8_t>(MaxCauses - 1);
		prev = prev < MaxCauses ? prev : static_cast<uint8_t>(MaxCauses - 1);
		const size_t q = queued ? 1u : 0u;
		by_cur_n_[q][cur].fetch_add(1, std::memory_order_relaxed);
		by_cur_ns_[q][cur].fetch_add(ns, std::memory_order_relaxed);
		by_prev_n_[q][prev].fetch_add(1, std::memory_order_relaxed);
		by_prev_ns_[q][prev].fetch_add(ns, std::memory_order_relaxed);
		const size_t b = Bucket(static_cast<double>(ns) / 1e6);
		hist_n_[q][b].fetch_add(1, std::memory_order_relaxed);
		hist_ns_[q][b].fetch_add(ns, std::memory_order_relaxed);
	}

	// One report (and a reset): per cause "name n/frame ms/frame" for queued and late gaps, then the histogram. `frames` > 0.
	[[nodiscard]] std::string TakeReport(double frames) {
		std::string out;
		char        one[160];
		for (size_t q = 1; q != SIZE_MAX; q--) {
			const char* what = q == 1 ? "queued" : "late";
			for (int by = 0; by < 2; by++) {
				std::string line = std::string(what) + (by == 0 ? " by commit cause:" : " by previous cause:");
				bool        any  = false;
				for (size_t c = 0; c < MaxCauses; c++) {
					const uint64_t n  = (by == 0 ? by_cur_n_ : by_prev_n_)[q][c].exchange(0);
					const uint64_t ns = (by == 0 ? by_cur_ns_ : by_prev_ns_)[q][c].exchange(0);
					if (n == 0) continue;
					std::snprintf(one, sizeof(one), " %s %.2f/f %.2fms", Name(static_cast<uint8_t>(c)), static_cast<double>(n) / frames,
					              static_cast<double>(ns) / 1e6 / frames);
					line += one;
					any = true;
				}
				if (any) out += line + "\n";
			}
			std::string h = std::string(what) + " histogram (count/f ms/f):";
			bool        any = false;
			for (size_t b = 0; b < Buckets; b++) {
				const uint64_t n  = hist_n_[q][b].exchange(0);
				const uint64_t ns = hist_ns_[q][b].exchange(0);
				if (n == 0) continue;
				if (b + 1 < Buckets) {
					std::snprintf(one, sizeof(one), " <%.2g %.2f/%.2f", Edges[b], static_cast<double>(n) / frames, static_cast<double>(ns) / 1e6 / frames);
				} else {
					std::snprintf(one, sizeof(one), " >=%.2g %.2f/%.2f", Edges[b - 1], static_cast<double>(n) / frames, static_cast<double>(ns) / 1e6 / frames);
				}
				h += one;
				any = true;
			}
			if (any) out += h + "\n";
		}
		return out;
	}

private:
	struct Name_ {
		char        text[24] {};
	};
	std::array<Name_, MaxCauses>                                   names_ {};
	std::atomic<size_t>                                            count_ {0};
	std::mutex                                                     mutex_;
	std::array<std::array<std::atomic<uint64_t>, MaxCauses>, 2>    by_cur_n_ {}, by_cur_ns_ {}, by_prev_n_ {}, by_prev_ns_ {};
	std::array<std::array<std::atomic<uint64_t>, Buckets>, 2>      hist_n_ {}, hist_ns_ {};
};

} // namespace Libs::Graphics::Psm::GapCause

#endif // KYTY_GRAPHICS_PSM_GAPCAUSE_H_
