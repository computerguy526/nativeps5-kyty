#ifndef KYTY_GRAPHICS_PSM_FLUSH_H_
#define KYTY_GRAPHICS_PSM_FLUSH_H_

// psm: what a flush of the front end does (psm_seam_sync.mm CommandScheduler::Flush). Pure:
// tests/psm/psm_stage_test.cpp.
//
// The front end flushes at the end of every slice, for every batch of end-of-pipe interrupts and at
// waits: 20 command buffers a frame and more. Each border of two command buffers is a drain of the
// GPU, and while the GPU has others to run an early commit starts nothing sooner. So the recording
// stays open then, and goes when the GPU is nearly out of work (asked every 16 draws and by the GPU
// thread's idle loop), with a flip, or with anything that waits for it.

#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics::Psm {

enum class FlushAnswer : uint8_t {
	Commit,
	Hold, // later
	Wait, // nothing to record either: later, after a little wait for the GPU
};

struct FlushQuestion {
	bool     pass    = false; // a render pass is open
	bool     idle    = false; // nothing was recorded since the flush was held: the idle loop asks
	bool     flip    = false; // a flip is in what would be held
	bool     wanted  = false; // another thread waits for what would be held (NPS5_PSM_FLIP_NOW)
	uint64_t backlog = 0;    // committed and not done
	int64_t  lazy    = 2;     // NPS5_PSM_LAZY_SUBMIT
	int64_t  hold    = 0;     // NPS5_PSM_FLUSH_HOLD: hold outside passes too while so many are left; 0 off
};

[[nodiscard]] constexpr FlushAnswer AskFlush(const FlushQuestion& q) {
	if (q.lazy <= 0) return FlushAnswer::Commit;
	if (q.idle) {
		if (q.wanted) return FlushAnswer::Commit;
		// A pass is cut only when the GPU would run dry.
		return q.backlog >= static_cast<uint64_t>(q.pass ? 1 : q.lazy) ? FlushAnswer::Wait : FlushAnswer::Commit;
	}
	// A commit inside an open pass costs a store and a load of all its targets. Nothing blocks in a
	// slice on what is recorded but not committed (GPU waits commit by themselves, flips are
	// committed outside a pass), and a queue that waits for it reaches the idle loop.
	if (q.pass) return FlushAnswer::Hold;
	if (q.hold > 0 && !q.flip && !q.wanted && q.backlog >= static_cast<uint64_t>(q.hold)) return FlushAnswer::Hold;
	return FlushAnswer::Commit;
}

// What the front end's own hold rules are told of the backlog (they hold a complete slice from 2 on
// and let a held recording go at 1 or less).
[[nodiscard]] constexpr uint64_t BacklogFor(const FlushQuestion& q) {
	if (q.lazy > 0 && q.pass) return q.backlog < 64 ? 64 : q.backlog;
	if (q.wanted) return 0;
	if (q.lazy > 0 && q.hold > 2 && q.backlog < static_cast<uint64_t>(q.hold)) return q.backlog < 1 ? q.backlog : 1;
	return q.backlog;
}

// Where a draw is about to open another pass: what is recorded goes now, because the GPU has less than
// the hold's share left. The other half of the hold: a held recording is asked for after draws, and then
// a pass is open again.
[[nodiscard]] constexpr bool CommitBeforePass(const FlushQuestion& q) {
	return q.lazy > 0 && q.hold > 0 && (q.wanted || q.backlog < static_cast<uint64_t>(q.hold));
}

// NPS5_PSM_FLUSH_DRY=<draws> (or turns of 200 frames, "0,300"; off by default): the GPU has run dry while the CPU records. A
// pass of thousands of draws goes to the GPU only when all of them are recorded, and what the CPU then waits for (a value that
// the game's packets read) is behind all of it. With the word what is recorded goes as soon as the GPU has nothing left
// and there are this many draws of it, also in the middle of a pass: that costs a store and a load of its targets, and a
// GPU that has nothing else to do. Asked by the thread that records, before a draw of which nothing is recorded yet.
class FlushDry {
public:
	// A draw is about to be recorded into tick `tick`; backlog(): committed and not done. True: commit first.
	template <typename F>
	[[nodiscard]] bool BeforeDraw(uint64_t tick, int64_t least, F&& backlog) {
		if (tick != m_tick) {
			m_tick  = tick;
			m_draws = 0;
		}
		const auto recorded = m_draws++;
		// (Every draw would do; the question costs a look at what the GPU's threads write.)
		return least > 0 && recorded >= static_cast<uint64_t>(least) && recorded % 16u == 0 && backlog() == 0;
	}

private:
	uint64_t m_tick = 0, m_draws = 0;
};

// NPS5_PSM_FLUSH_HOLD=<n>, or a list "0,3,5": one after the other in turns of 200 frames, to measure them
// in one run.
struct FlushWord {
	static constexpr uint32_t Max = 8;
	int64_t                   values[Max] {};
	uint32_t                  count = 0;

	explicit FlushWord(const char* text) {
		while (text != nullptr && *text != 0 && count < Max) {
			char* end       = nullptr;
			values[count++] = std::strtoll(text, &end, 10);
			if (end == text || *end != ',') break;
			text = end + 1;
		}
	}
	[[nodiscard]] int64_t At(uint64_t frame) const {
		return count == 0 ? 0 : values[(frame / 200u) % count];
	}
};

} // namespace Libs::Graphics::Psm

#endif
