// psm_cputime.h: work counts, waiting does not, and neither does another thread's time.
#include "graphics/psm/psm_cputime.h"
#include "psm_test.h"

#include <thread>
#include <unistd.h>

using namespace Libs::Graphics::Psm;

namespace {

// Burns this thread's CPU time for `ms`.
void Work(uint64_t ms) {
	const auto end = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) + ms * 1000000ull;
	while (clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) < end) {
	}
}

} // namespace

PSM_TEST(cputime_work_counts_and_waiting_does_not) {
	ThreadCpuTime time;
	Work(5);
	PSM_CHECK(time.Take() == 0); // the first call: nothing to compare with
	Work(20);
	const auto worked = time.Take();
	PSM_CHECK(worked >= 20000000ull);
	PSM_CHECK(worked < 40000000ull);
	usleep(60000);
	PSM_CHECK(time.Take() < 10000000ull);
}

PSM_TEST(cputime_of_another_thread_starts_at_zero) {
	ThreadCpuTime time;
	(void)time.Take();
	Work(10);
	uint64_t first = 1, second = 0;
	std::thread([&] {
		Work(15);
		first = time.Take();
		Work(10);
		second = time.Take();
	}).join();
	PSM_CHECK(first == 0);
	PSM_CHECK(second >= 10000000ull);
	PSM_CHECK(time.Take() == 0); // back on this thread
}

PSM_TEST_MAIN()
