#ifndef KYTY_GRAPHICS_PSM_PSM_CPUTIME_H_
#define KYTY_GRAPHICS_PSM_PSM_CPUTIME_H_

// The CPU time of the calling thread since its last call (the perf line's cp_ms: the command thread
// shows the frames, so it is the one that asks). Waiting for the GPU or a drawable costs no CPU time.
// The first call, and the first one from another thread, give 0.

#include <cstdint>
#include <pthread.h>
#include <time.h>

namespace Libs::Graphics::Psm {

class ThreadCpuTime {
public:
	uint64_t Take() noexcept {
		const auto self = pthread_self();
		const auto now  = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID);
		const auto used = m_known && pthread_equal(self, m_thread) != 0 && now > m_last ? now - m_last : 0;
		m_thread        = self;
		m_last          = now;
		m_known         = true;
		return used;
	}

private:
	pthread_t m_thread {};
	uint64_t  m_last  = 0;
	bool      m_known = false;
};

} // namespace Libs::Graphics::Psm

#endif // KYTY_GRAPHICS_PSM_PSM_CPUTIME_H_
