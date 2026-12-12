// psm: the list of guest ranges earlier sessions had windows over, and the queue that makes them again a
// little at a time while the level loads (NPS5_PSM_PREMAP). Pure: no Metal, no guest memory.
#pragma once

#include <algorithm>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <string>
#include <vector>

namespace Libs::Graphics::Psm::Premap {

struct Range {
	uint64_t lo = 0, hi = 0;
	bool     operator==(const Range& o) const noexcept { return lo == o.lo && hi == o.hi; }
};

// Aligned out to `align` (a power of two), empty and wrapped ranges dropped, sorted, overlapping and
// touching ones merged.
inline std::vector<Range> Normalize(std::vector<Range> in, uint64_t align) {
	std::vector<Range> out;
	if (align == 0) align = 1;
	for (auto& r: in) {
		if (r.hi <= r.lo) continue;
		r.lo &= ~(align - 1);
		if (r.hi > UINT64_MAX - align) continue;
		r.hi = (r.hi + align - 1) & ~(align - 1);
		out.push_back(r);
	}
	std::sort(out.begin(), out.end(), [](const Range& a, const Range& b) { return a.lo < b.lo; });
	size_t n = 0;
	for (const auto& r: out) {
		if (n != 0 && r.lo <= out[n - 1].hi) {
			out[n - 1].hi = std::max(out[n - 1].hi, r.hi);
		} else {
			out[n++] = r;
		}
	}
	out.resize(n);
	return out;
}

inline uint64_t Bytes(const std::vector<Range>& v) {
	uint64_t total = 0;
	for (const auto& r: v) total += r.hi - r.lo;
	return total;
}

// "lo hi" per line, hex or decimal; '#' starts a comment; a line that is not two numbers is ignored.
inline std::vector<Range> Parse(const std::string& text) {
	std::vector<Range> out;
	size_t             at = 0;
	while (at < text.size()) {
		size_t end = text.find('\n', at);
		if (end == std::string::npos) end = text.size();
		std::string line = text.substr(at, end - at);
		at               = end + 1;
		if (const auto hash = line.find('#'); hash != std::string::npos) line.resize(hash);
		const char* p = line.c_str();
		char*       q = nullptr;
		const auto  lo = std::strtoull(p, &q, 0);
		if (q == p) continue;
		p              = q;
		const auto hi  = std::strtoull(p, &q, 0);
		if (q == p) continue;
		while (*q == ' ' || *q == '\t' || *q == '\r') q++;
		if (*q != 0) continue;
		out.push_back({lo, hi});
	}
	return out;
}

inline std::string Format(const std::vector<Range>& v) {
	std::string out = "# psm premap: guest ranges that had windows\n";
	char        line[64];
	for (const auto& r: v) {
		std::snprintf(line, sizeof(line), "0x%" PRIx64 " 0x%" PRIx64 "\n", r.lo, r.hi);
		out += line;
	}
	return out;
}

// One flip's share of the work: at most `bytes` of windows made and, when `ns` is not 0, at most that long looking
// (a piece the game has not touched costs a walk over its pages every time it is asked; dozens of them a flip were
// 10-17 ms of every frame after a level's start). The first piece of a flip is always looked at.
struct StepBudget {
	uint64_t bytes = 0, ns = 0;
	[[nodiscard]] constexpr bool More(uint32_t pieces_done, uint64_t spent_bytes, uint64_t elapsed_ns) const {
		if (spent_bytes >= bytes) return false;
		return pieces_done == 0 || ns == 0 || elapsed_ns < ns;
	}
};

// Pieces of at most `piece` bytes (not crossing a multiple of it), handed out front to back. A piece the
// caller could not use yet goes back with Defer: it comes round again, up to `max_attempts` times.
class Queue {
public:
	void Load(const std::vector<Range>& ranges, uint64_t piece, uint32_t max_attempts) {
		m_max = max_attempts;
		m_q.clear();
		if (piece == 0) return;
		for (const auto& r: ranges) {
			for (uint64_t at = r.lo; at < r.hi;) {
				const uint64_t stop = std::min(r.hi, (at / piece + 1) * piece);
				m_q.push_back({{at, stop}, 0});
				at = stop;
			}
		}
	}
	bool Pop(Range& out) {
		if (m_q.empty()) return false;
		out   = m_q.front().r;
		m_cur = m_q.front().attempts;
		m_q.pop_front();
		return true;
	}
	// The piece just popped (or a part of it) back at the end; false: given up.
	bool Defer(Range r) {
		if (r.hi <= r.lo || m_cur + 1 >= m_max) return false;
		m_q.push_back({r, m_cur + 1});
		return true;
	}
	size_t   Pending() const noexcept { return m_q.size(); }
	uint64_t PendingBytes() const noexcept {
		uint64_t n = 0;
		for (const auto& e: m_q) n += e.r.hi - e.r.lo;
		return n;
	}
	void Clear() { m_q.clear(); }

private:
	struct Entry {
		Range    r;
		uint32_t attempts;
	};
	std::deque<Entry> m_q;
	uint32_t          m_max = 1, m_cur = 0;
};

} // namespace Libs::Graphics::Psm::Premap
