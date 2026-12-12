#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_CAPTURE_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_CAPTURE_H_

// psm: NPS5_PSM_CAPTURE_KEY=1 (diagnostic, off): the '=' key captures what the player stands in front of. From the next
// present on, NPS5_PSM_CAPTURE_FRAMES (60) presents one after the other are saved as full-size pictures, and every
// pass of the first NPS5_PSM_CAPTURE_PASSES (2) of them, into KYTY_DUMP_DIR; the log says "captured" when the last
// one is saved. A press during a capture starts the next one after it. Plain C++ (tests/psm/psm_capture_test.cpp).

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace Libs::Graphics::Psm {

// Presses of the capture key (the window thread counts, the renderer reads).
inline std::atomic<uint32_t>& CaptureKeyPresses() {
	static std::atomic<uint32_t> presses {0};
	return presses;
}

class CapturePlan {
public:
	void Configure(int frames, int passes) {
		m_frames = static_cast<uint64_t>(std::max(frames, 1));
		m_passes = static_cast<uint64_t>(std::clamp(passes, 0, frames));
	}

	// After each present: `presents` = the presents so far, `presses` = the key presses so far. A new press starts a
	// capture with the next present (when none is under way).
	void AfterPresent(uint64_t presents, uint32_t presses) {
		const uint64_t start = m_start.load(std::memory_order_relaxed);
		if (start != kNone && presents < start + m_frames) return;
		if (presses != m_seen) {
			m_seen = presses;
			m_number++;
			m_start.store(presents, std::memory_order_relaxed);
		} else if (start != kNone && presents >= start + m_frames) {
			m_start.store(kNone, std::memory_order_relaxed);
		}
	}
	// Is the picture of this present (`presents` counted with it) one of the capture's?
	[[nodiscard]] bool FrameDue(uint64_t presents) const {
		const uint64_t start = m_start.load(std::memory_order_relaxed);
		return start != kNone && presents > start && presents <= start + m_frames;
	}
	// While drawing the frame after `presents` presents: are its passes saved?
	[[nodiscard]] bool PassesDue(uint64_t presents) const {
		const uint64_t start = m_start.load(std::memory_order_relaxed);
		return start != kNone && presents >= start && presents < start + m_passes;
	}
	// The capture's last picture (to say "captured" once).
	[[nodiscard]] bool LastFrame(uint64_t presents) const {
		const uint64_t start = m_start.load(std::memory_order_relaxed);
		return start != kNone && presents == start + m_frames;
	}
	[[nodiscard]] int Number() const { return m_number; }

private:
	static constexpr uint64_t kNone = UINT64_MAX;
	std::atomic<uint64_t>     m_start {kNone};
	uint64_t                  m_frames = 60, m_passes = 2;
	uint32_t                  m_seen   = 0;
	int                       m_number = 0;
};

// The process's capture (NPS5_PSM_CAPTURE_KEY) and whether it is on.
inline CapturePlan& Capture() {
	static CapturePlan plan;
	return plan;
}
inline bool& CaptureOn() {
	static bool on = false;
	return on;
}

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_CAPTURE_H_
