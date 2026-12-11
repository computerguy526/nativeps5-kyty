#ifndef KYTY_GRAPHICS_PSM_RUNON_H_
#define KYTY_GRAPHICS_PSM_RUNON_H_

// psm: whether the command thread sleeps when one of the game's queues is stopped at a wait (NPS5_PSM_RUN_ON).
//
// Such a queue asks for a flush, in case the GPU has to get somewhere first. With a recording that is held back already and
// a GPU that has enough to do there is nothing to flush, and the flush slept a little (Sync::WaitProgress, 0.1 ms). It did
// not ask whether the thread could do something else meanwhile: what a side queue waits for is mostly a value that the main
// queue's next packets write, which this thread has to read. A game with three compute queues that wait at every step slept
// 70 times a frame, 10 ms, with everything ready to go on.
//
// With the word the thread goes on while a queue can run, or a command of another thread's is there. The stopped queue stays
// stopped at the same packet: nothing changes its order. When nothing can go on it sleeps as before. And it does not go
// round and round: after Most times in a row without anything done it sleeps once, whatever could run.
//
// Pure: tests/psm/psm_runon_test.cpp.

#include <cstdint>

namespace Libs::Graphics::Psm {

struct QueueState {
	bool waiting = false; // it has a submission
	bool stopped = false; // which was at a wait when it was tried last, and nothing happened since
	bool fenced  = false; // which must not start yet (the frame before it is not through)
};

[[nodiscard]] constexpr bool CanRun(const QueueState& q) { return q.waiting && !q.stopped && !q.fenced; }

class RunOn {
public:
	static constexpr uint32_t Most = 16;
	// Instead of a sleep: true = the thread goes on. can_run: something can; progress: changes with everything that gets done.
	[[nodiscard]] bool GoesOn(bool can_run, uint64_t progress) {
		if (progress != m_progress || !can_run) {
			m_progress = progress;
			m_asked    = 0;
		}
		if (!can_run) {
			return false;
		}
		if (m_asked >= Most) {
			m_asked = 0;
			return false;
		}
		m_asked++;
		return true;
	}

private:
	uint64_t m_progress = 0;
	uint32_t m_asked    = 0; // times in a row it went on
};

// graphicsRun.cpp: of the command thread, false on any other.
[[nodiscard]] bool QueuesCanGoOn(uint64_t& progress);

} // namespace Libs::Graphics::Psm

#endif // KYTY_GRAPHICS_PSM_RUNON_H_
