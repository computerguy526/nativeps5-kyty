#ifndef KYTY_GRAPHICS_PSM_SURFLOG_H_
#define KYTY_GRAPHICS_PSM_SURFLOG_H_

// NPS5_PSM_SURF_LOG=<lo>-<hi> (a diagnostic; guest addresses, hex) with NPS5_PSM_SURF_LOG_AT=<s>[,<s>...] and
// NPS5_PSM_SURF_LOG_FRAMES=<n> (6): for n frames from each of these times on (seconds after the first frame, as
// NPS5_PSM_DUMP_AT), a line for everything the renderer does with images and compression data in that memory: GPU buffer
// writes over it (with every image and metadata range there), targets taken, uploads, T# lookups, fast clears armed and
// taken, surface fills. What tells why one frame of two differs when memory is reused. Off without AT. AT=dump: the n frames
// after each frame that NPS5_PSM_DUMP_AT saves (the same frames as the pictures, whatever the clocks). Pure window logic:
// tests/psm/psm_surflog_test.cpp.

#include "graphics/psm/psm_dump_times.h"
#include "graphics/psm/psm_writelog.h"

#include <string_view>

namespace Libs::Graphics::Psm::SurfLog {

class Window {
public:
	void Init(const char* range, const char* at, int64_t frames) {
		m_range  = at != nullptr && *at != 0 ? WriteLog::Parse(range) : WriteLog::Range {};
		m_active = false;
		m_frames = static_cast<int>(frames < 1 ? 1 : frames > 64 ? 64 : frames);
		m_follow = at != nullptr && std::string_view(at) == "dump";
		m_left   = 0;
		m_times.Init(m_follow ? nullptr : at, m_frames, 1);
	}
	// A frame was saved as a picture (AT=dump): the next n frames are logged (a burst keeps it going).
	void Dumped() {
		if (m_follow) m_left = m_frames;
	}
	// Once a frame, before its work: is this frame logged?
	void Frame(uint64_t frame, double now) {
		if (m_follow) {
			m_active = m_range.On() && m_left > 0;
			m_left -= m_left > 0 ? 1 : 0;
			return;
		}
		m_active = m_range.On() && m_times.Due(frame, now);
	}
	[[nodiscard]] bool On() const { return m_range.On(); }
	[[nodiscard]] bool Active() const { return m_active; }
	[[nodiscard]] bool Hits(uint64_t address, uint64_t size) const { return m_active && m_range.Hits(address, size); }

private:
	WriteLog::Range m_range;
	DumpTimes       m_times;
	bool            m_active = false, m_follow = false;
	int             m_frames = 1, m_left = 0;
};

} // namespace Libs::Graphics::Psm::SurfLog

#endif // KYTY_GRAPHICS_PSM_SURFLOG_H_
