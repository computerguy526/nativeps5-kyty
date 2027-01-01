#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_EOP_CLOCK_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_EOP_CLOCK_H_

// psmetal: KYTY_EOP_TIMESTAMPS=cbtime on psm ("honest GPU time" for end-of-pipe clock writes).
//
// The guest samples the GPU clock with end-of-pipe events (RELEASE_MEM / EVENT_WRITE_EOP, data select 3). The
// front end writes them at record time, so a game's dynamic-resolution controller (ASTRO: eboot 0x73e5060)
// measures the command processor, which is fast, and never lowers the resolution on a slow GPU. The old path's
// cbtime (eopTimestamps.cpp EopCompletionClock) rewrites each clock value with the completion time of the
// host command buffer that held it, spread over the buffer's clock writes by record time
// (EopTimestamps::CompletionGroup). psm does the same with the GPU's own times of the Metal command buffer of the
// tick: MTLCommandBuffer GPUStartTime / GPUEndTime (no timestamp queries, no counter heaps). Differences from the
// Vulkan path, both towards the GPU's real times: the group ends at GPUEndTime (not when a watcher thread saw the
// timeline move), and starts no sooner than GPUStartTime (idle time before the buffer started is not work).
//
// Words: NPS5_PSM_EOP_CBTIME=1 turns it on (default off: it changes what the game decides). KYTY_EOP_TIMESTAMPS=
// cbtime alone (profiles have it for the Vulkan path) is reported and left out on psm. gpu / gpu-verify / busy need
// timestamp queries: never on psm.
//
// Header only parts (tests/psm/psm_eop_clock_test.cpp): the word, the time conversion, the per-tick table.

#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace Libs::Graphics::Psm::EopClock {

enum class Choice : uint8_t { Record, CbTime, CbTimeLeftOut, QueriesRefused, Unknown };

// nps5: NPS5_PSM_EOP_CBTIME; kyty: KYTY_EOP_TIMESTAMPS (either may be null).
[[nodiscard]] inline Choice Choose(const char* nps5, const char* kyty) noexcept {
	const bool on = nps5 != nullptr && *nps5 != 0 && std::strcmp(nps5, "0") != 0;
	if (on) {
		return Choice::CbTime;
	}
	if (kyty == nullptr || *kyty == 0 || std::strcmp(kyty, "record") == 0 || std::strcmp(kyty, "0") == 0) {
		return Choice::Record;
	}
	if (std::strcmp(kyty, "cbtime") == 0) {
		return Choice::CbTimeLeftOut;
	}
	if (std::strcmp(kyty, "gpu") == 0 || std::strcmp(kyty, "1") == 0 || std::strcmp(kyty, "gpu-verify") == 0 ||
	    std::strcmp(kyty, "busy") == 0) {
		return Choice::QueriesRefused;
	}
	return Choice::Unknown;
}

// A host time `t` (seconds, the CACurrentMediaTime clock of GPUStartTime/GPUEndTime) in the guest reference clock
// (100 MHz), from a pair read back to back now: (now_s, now_ref). Times in the future or unknown (<= 0) are now.
[[nodiscard]] constexpr uint64_t ToReference(uint64_t now_ref, double now_s, double t) noexcept {
	if (!(t > 0.0) || t >= now_s) {
		return now_ref;
	}
	const double back = (now_s - t) * 1e8;
	if (!(back < static_cast<double>(now_ref))) {
		return 0;
	}
	return now_ref - static_cast<uint64_t>(back + 0.5);
}

// GPU begin/end of each completed tick, reference clock. Written by the command buffers' completed handlers
// before the tick counts as complete; read by the recording thread (Publish) and the completion runner
// (deferred clock writes).
class TickTimes {
public:
	static constexpr size_t Size = 4096;
	struct Entry {
		uint64_t tick = 0, begin = 0, end = 0;
	};

	void Note(uint64_t tick, uint64_t begin, uint64_t end) noexcept {
		std::lock_guard lock(m_mutex);
		auto&           e = m_entries[tick % Size];
		if (e.tick == tick) { // a tick of several command buffers (NPS5_PSM_PASS_COMMIT): the whole span
			e.begin = begin < e.begin ? begin : e.begin;
			e.end   = end > e.end ? end : e.end;
			return;
		}
		e = {tick, begin, end};
	}
	[[nodiscard]] bool Find(uint64_t tick, Entry& out) const noexcept {
		std::lock_guard lock(m_mutex);
		const auto&     e = m_entries[tick % Size];
		if (e.tick != tick || tick == 0) {
			return false;
		}
		out = e;
		return true;
	}

private:
	mutable std::mutex           m_mutex;
	std::array<Entry, Size>      m_entries {};
};

// The `previous_end` argument of CompletionGroup::Make for a group whose first tick began at `gpu_begin` (0: not
// known): the group starts no sooner than the GPU started its buffer.
[[nodiscard]] constexpr uint64_t GroupStart(uint64_t previous_end, uint64_t gpu_begin) noexcept {
	return gpu_begin > previous_end ? gpu_begin : previous_end;
}

// psm_eop_clock.mm. On(): cbtime is in force. NoteCompleted: a command buffer of `tick` completed (its handler,
// before the tick counts as complete), with its GPUStartTime / GPUEndTime.
[[nodiscard]] bool On() noexcept;
void               NoteCompleted(uint64_t tick, double gpu_start, double gpu_end) noexcept;

} // namespace Libs::Graphics::Psm::EopClock

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_EOP_CLOCK_H_
