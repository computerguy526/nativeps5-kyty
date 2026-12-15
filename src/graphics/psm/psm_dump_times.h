#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_DUMP_TIMES_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_DUMP_TIMES_H_

// psm: which frames are saved as pictures (KYTY_DUMP_FRAMES says how many at most). Every n-th one
// (KYTY_DUMP_FRAMES_EVERY), or, with NPS5_PSM_DUMP_AT=<s>[,<s>...], NPS5_PSM_DUMP_BURST (20) frames one
// after the other from each of these times on, in seconds after the first frame: what comes and goes within a few
// frames does not show in pictures a second apart. Plain C++ (tests/psm/psm_dump_times_test.cpp).

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace Libs::Graphics::Psm {

class DumpTimes {
public:
	// `at`: NPS5_PSM_DUMP_AT's text (null: every `every`-th frame). What is no number ends the list.
	void Init(const char* at, int burst, int every) {
		*this   = DumpTimes {};
		m_every = static_cast<uint64_t>(std::max(every, 1));
		m_burst = std::max(burst, 1);
		for (const char* p = at; p != nullptr && *p != 0;) {
			char*        end = nullptr;
			const double s   = std::strtod(p, &end);
			if (end == p || !(s >= 0)) break;
			m_at.push_back(s);
			p = *end == ',' ? end + 1 : end;
		}
		std::sort(m_at.begin(), m_at.end());
		m_listed = !m_at.empty();
	}

	// Once for every frame, `frame` from 1, `now` in seconds of any clock: is it saved? A time that comes while the
	// frames of the one before are still being saved starts after them.
	// A trigger (KYTY_DUMP_FRAMES_TRIGGER: the file appeared): the next n frames are saved, before and besides what
	// the list or the every-n rule asks for.
	void Arm(int n) { m_armed = std::max(m_armed, std::max(n, 1)); }

	[[nodiscard]] bool Due(uint64_t frame, double now) {
		if (m_armed > 0) {
			m_armed--;
			return true;
		}
		if (!m_listed) return frame % m_every == 0;
		if (!m_started) m_started = true, m_zero = now;
		if (m_left == 0 && m_next < m_at.size() && now - m_zero >= m_at[m_next]) m_left = m_burst, m_next++;
		if (m_left == 0) return false;
		m_left--;
		return true;
	}

private:
	std::vector<double> m_at;
	size_t              m_next    = 0;
	uint64_t            m_every   = 1;
	int                 m_burst   = 1;
	int                 m_left    = 0;
	int                 m_armed   = 0;
	double              m_zero    = 0;
	bool                m_listed  = false;
	bool                m_started = false;
};

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_DUMP_TIMES_H_
