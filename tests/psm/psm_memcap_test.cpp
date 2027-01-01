// Builds at once near the memory limit (psm_memcap.h + the pool in psm_jobs.h): the controller fed a fake footprint
// (ramps up and down, hysteresis, no limit, off), the words, and the pool under each level (needed builds never held at 0,
// background builds paused, back to all). No GPU.
#include "graphics/psm/psm_jobs.h"
#include "graphics/psm/psm_memcap.h"
#include "psm_test.h"

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

using namespace Libs::Graphics::Psm;
using MemCap::Level;

namespace {

constexpr uint64_t Limit = 18432;

// A fake footprint source: headroom h MiB at time t ms.
bool Feed(MemCap::Controller& c, uint64_t headroom, uint64_t t) {
	return c.Step(Limit - headroom, Limit, t);
}

// Jobs that run until let go, counting how many are inside at once.
struct Gate {
	std::mutex              mutex;
	std::condition_variable cv;
	bool                    open = false;
	int                     inside = 0, most = 0, finished = 0;

	void Wait() {
		std::unique_lock lock(mutex);
		inside++;
		most = std::max(most, inside);
		cv.notify_all();
		cv.wait(lock, [&] { return open; });
		inside--;
		finished++;
		cv.notify_all();
	}
	void Open() {
		std::scoped_lock lock(mutex);
		open = true;
		cv.notify_all();
	}
	bool Inside(int n, int ms = 3000) {
		std::unique_lock lock(mutex);
		return cv.wait_for(lock, std::chrono::milliseconds(ms), [&] { return inside >= n; });
	}
	bool Finished(int n, int ms = 3000) {
		std::unique_lock lock(mutex);
		return cv.wait_for(lock, std::chrono::milliseconds(ms), [&] { return finished >= n; });
	}
	int Now() {
		std::scoped_lock lock(mutex);
		return inside;
	}
	int Most() {
		std::scoped_lock lock(mutex);
		return most;
	}
};

void Settle() {
	std::this_thread::sleep_for(std::chrono::milliseconds(150));
}

} // namespace

PSM_TEST(cap_per_level_and_never_zero_for_a_needed_build) {
	PSM_CHECK(MemCap::Cap(Level::Full, 12, false) == 12);
	PSM_CHECK(MemCap::Cap(Level::Half, 12, false) == 6);
	PSM_CHECK(MemCap::Cap(Level::Half, 1, false) == 1);
	PSM_CHECK(MemCap::Cap(Level::Half, 3, false) == 1);
	PSM_CHECK(MemCap::Cap(Level::One, 12, false) == 1);
	PSM_CHECK(MemCap::Cap(Level::Pause, 12, false) == 0);
	for (uint32_t full: {0u, 1u, 2u, 9u, 256u}) {
		for (auto level: {Level::Full, Level::Half, Level::One, Level::Pause}) {
			PSM_CHECK(MemCap::Cap(level, full, true) >= 1);
			PSM_CHECK(MemCap::Cap(level, full, false) <= std::max(full, 1u));
		}
	}
}

PSM_TEST(far_from_the_limit_nothing_changes) {
	MemCap::Controller c;
	for (uint64_t t = 0; t < 100000; t += 250) {
		PSM_CHECK(!Feed(c, 3072 + (t % 5000), t)); // (3072 itself is not below the mark)
		PSM_CHECK(c.Current() == Level::Full);
	}
	PSM_CHECK(c.Steps() == 0);
}

PSM_TEST(ramp_down_steps_at_once_and_jumps) {
	MemCap::Controller c;
	PSM_CHECK(Feed(c, 3000, 0) && c.Current() == Level::Half);
	PSM_CHECK(Feed(c, 1500, 250) && c.Current() == Level::One);
	PSM_CHECK(Feed(c, 700, 500) && c.Current() == Level::Pause);
	PSM_CHECK(Feed(c, 0, 750) == false && c.Current() == Level::Pause); // (over the limit: the guard's matter)
	MemCap::Controller d;
	PSM_CHECK(d.Step(Limit - 100, Limit, 0) && d.Current() == Level::Pause); // a spike: straight to paused
	PSM_CHECK(d.Steps() == 1 && d.Lowest() == Level::Pause);
	MemCap::Controller e; // counted above the limit: headroom 0, paused
	PSM_CHECK(e.Step(Limit + 500, Limit, 0) && e.Current() == Level::Pause && e.Headroom() == 0);
}

PSM_TEST(ramp_up_one_step_at_a_time_after_the_margin_holds) {
	MemCap::Controller c; // defaults: marks 3072/1536/768, margin 512 MiB for 2000 ms
	(void)Feed(c, 100, 0);
	PSM_CHECK(c.Current() == Level::Pause);
	// plenty again at once: still one step at a time, each after 2 s
	uint64_t t = 250;
	PSM_CHECK(!Feed(c, 8000, t));
	PSM_CHECK(!Feed(c, 8000, t += 1000));
	PSM_CHECK(Feed(c, 8000, t += 1000) && c.Current() == Level::One);
	PSM_CHECK(!Feed(c, 8000, t += 1000));
	PSM_CHECK(Feed(c, 8000, t += 1000) && c.Current() == Level::Half);
	PSM_CHECK(!Feed(c, 8000, t += 1999));
	PSM_CHECK(Feed(c, 8000, t += 1) && c.Current() == Level::Full);
	PSM_CHECK(c.Steps() == 4);
}

PSM_TEST(hysteresis_no_flapping_at_a_mark) {
	MemCap::Controller c;
	// headroom wobbling around the half mark 3072 by +-300 MiB (below the 512 MiB margin): one step down, none back
	int changes = 0;
	for (uint64_t t = 0; t < 60000; t += 250) {
		changes += Feed(c, (t / 250) % 2 == 0 ? 2800 : 3350, t) ? 1 : 0;
	}
	PSM_CHECK(changes == 1);
	PSM_CHECK(c.Current() == Level::Half);
	// above the mark + margin, but only for short stretches: the timer starts again each time
	for (uint64_t t = 60000; t < 120000; t += 250) {
		const bool high = ((t - 60000) / 250) % 6 != 5; // 1.25 s high, one sample low
		changes += Feed(c, high ? 3700 : 3400, t) ? 1 : 0;
	}
	PSM_CHECK(changes == 1 && c.Current() == Level::Half);
	// steady above: back to all
	for (uint64_t t = 120000; t <= 122500; t += 250) {
		(void)Feed(c, 3700, t);
	}
	PSM_CHECK(c.Current() == Level::Full);
}

PSM_TEST(no_limit_or_off_means_all) {
	MemCap::Controller none;
	PSM_CHECK(!none.Step(17000, 0, 0) && none.Current() == Level::Full); // NPS5_SELF_MEM_LIMIT_MB=0
	MemCap::Config off;
	off.enabled = false;
	MemCap::Controller c(off);
	for (uint64_t t = 0; t < 5000; t += 250) {
		PSM_CHECK(!Feed(c, 10, t));
	}
	PSM_CHECK(c.Current() == Level::Full && c.Steps() == 0);
	// a limit that goes away (0) while held: back up without waiting
	MemCap::Controller d;
	(void)Feed(d, 100, 0);
	int ups = 0;
	for (uint64_t t = 250; t < 1250; t += 250) {
		ups += d.Step(17000, 0, t) ? 1 : 0;
	}
	PSM_CHECK(ups == 3 && d.Current() == Level::Full);
}

PSM_TEST(the_words) {
	auto c = MemCap::FromEnv(nullptr, nullptr, nullptr);
	PSM_CHECK(c.enabled && c.half_mib == 3072 && c.one_mib == 1536 && c.pause_mib == 768 && c.rise_mib == 512 && c.rise_ms == 2000);
	PSM_CHECK(!MemCap::FromEnv("0", nullptr, nullptr).enabled);
	PSM_CHECK(MemCap::FromEnv("1", nullptr, nullptr).enabled);
	PSM_CHECK(MemCap::FromEnv("00", nullptr, nullptr).enabled); // (only "0" is off)
	c = MemCap::FromEnv(nullptr, "4096,2048,1024", "256,500");
	PSM_CHECK(c.half_mib == 4096 && c.one_mib == 2048 && c.pause_mib == 1024 && c.rise_mib == 256 && c.rise_ms == 500);
	// negative controls: not falling, too few, junk -> the defaults
	for (const char* bad: {"1024,2048,4096", "3072,3072,768", "3072,1536", "a,b,c", "3072,1536,768,1", "", "99999,2,1"}) {
		const auto d = MemCap::FromEnv(nullptr, bad, "x");
		PSM_CHECK(d.half_mib == 3072 && d.one_mib == 1536 && d.pause_mib == 768 && d.rise_mib == 512);
	}
	MemCap::Controller ctl(MemCap::FromEnv(nullptr, "4096,2048,1024", nullptr));
	PSM_CHECK(Feed(ctl, 4000, 0) && ctl.Current() == Level::Half); // the word's mark, not the default's
	char line[320];
	PSM_CHECK(MemCap::FormatStep(line, sizeof(line), Level::Full, ctl, Limit - 4000, Limit, 10) > 0);
	PSM_CHECK(std::strstr(line, "all -> half") != nullptr && std::strstr(line, "at most 5 at once") != nullptr);
}

// --- the pool ----------------------------------------------------------------------------------------------------------

PSM_TEST(pool_half_and_one_limit_background_builds) {
	Jobs::Pool pool(8);
	pool.SetMemLevel(Level::Half);
	Gate gate;
	for (int i = 0; i < 8; i++) (void)pool.Submit(Jobs::Need::Later, [&] { gate.Wait(); });
	PSM_CHECK(gate.Inside(4));
	Settle();
	PSM_CHECK(gate.Now() == 4); // half of 8
	gate.Open();
	PSM_CHECK(gate.Finished(8));
	PSM_CHECK(gate.Most() == 4);

	Gate one;
	pool.SetMemLevel(Level::One);
	for (int i = 0; i < 5; i++) (void)pool.Submit(Jobs::Need::Ahead, [&] { one.Wait(); });
	PSM_CHECK(one.Inside(1));
	Settle();
	PSM_CHECK(one.Now() == 1);
	one.Open();
	PSM_CHECK(one.Finished(5));
	PSM_CHECK(one.Most() == 1);
}

PSM_TEST(pool_paused_background_waits_and_resumes) {
	Jobs::Pool pool(4);
	pool.SetMemLevel(Level::Pause);
	Gate gate;
	std::atomic<int> ran {0};
	for (int i = 0; i < 6; i++) (void)pool.Submit(Jobs::Need::Later, [&] { ran++; });
	(void)pool.Submit(Jobs::Need::Spare, [&] { ran++; });
	Settle();
	PSM_CHECK(ran.load() == 0); // negative control: nothing in the background starts while paused
	PSM_CHECK(pool.GetCounts().queued == 7);
	pool.SetMemLevel(Level::Full);
	for (int i = 0; i < 50 && ran.load() < 7; i++) Settle();
	PSM_CHECK(ran.load() == 7);
}

PSM_TEST(pool_paused_a_needed_build_still_runs_alone) {
	Jobs::Pool pool(4);
	Gate       back;
	for (int i = 0; i < 3; i++) (void)pool.Submit(Jobs::Need::Later, [&] { back.Wait(); }); // (3 of 4: one kept)
	PSM_CHECK(back.Inside(3));
	pool.SetMemLevel(Level::Pause); // three background builds were already running
	std::atomic<int> now {0}, soon {0};
	(void)pool.Submit(Jobs::Need::Now, [&] { now++; });
	for (int i = 0; i < 50 && now.load() == 0; i++) Settle();
	PSM_CHECK(now.load() == 1); // the game waits for it: it starts even with three running
	(void)pool.Submit(Jobs::Need::Soon, [&] { soon++; });
	Settle();
	PSM_CHECK(soon.load() == 0); // needed, but not now: at least one at once, and three run
	back.Open();
	for (int i = 0; i < 50 && soon.load() == 0; i++) Settle();
	PSM_CHECK(soon.load() == 1); // ... alone once they finished
}

PSM_TEST(pool_held_first_draw_never_deadlocks_when_paused) {
	Jobs::Pool pool(2);
	pool.Boost(8); // the first draw waits for all of it
	pool.SetMemLevel(Level::Pause);
	Gate gate;
	for (int i = 0; i < 6; i++) (void)pool.Submit(Jobs::Need::Ahead, [&] { gate.Wait(); });
	PSM_CHECK(gate.Inside(1)); // what the first draw waits for keeps building ...
	Settle();
	PSM_CHECK(gate.Now() == 1); // ... one at a time
	gate.Open();
	PSM_CHECK(gate.Finished(6));
	PSM_CHECK(gate.Most() == 1);
	// the boost is over (the game draws): the same kind is background now and waits while paused
	pool.Boost(0);
	std::atomic<int> ran {0};
	(void)pool.Submit(Jobs::Need::Ahead, [&] { ran++; });
	Settle();
	PSM_CHECK(ran.load() == 0);
	pool.SetMemLevel(Level::Half);
	for (int i = 0; i < 50 && ran.load() == 0; i++) Settle();
	PSM_CHECK(ran.load() == 1);
}

PSM_TEST(pool_capped_the_game_waits_past_the_boost) {
	Jobs::Pool pool(3);
	pool.Boost(2);
	Gate gate;
	for (int i = 0; i < 2; i++) (void)pool.Submit(Jobs::Need::Ahead, [&] { gate.Wait(); });
	PSM_CHECK(gate.Inside(2)); // the boost's two run
	pool.SetMemLevel(Level::One);
	std::atomic<int> now {0};
	(void)pool.Submit(Jobs::Need::Now, [&] { now++; });
	for (int i = 0; i < 50 && now.load() == 0; i++) Settle();
	PSM_CHECK(now.load() == 1); // a draw waits for it: the third thread builds it now
	gate.Open();
	PSM_CHECK(gate.Finished(2));
}

PSM_TEST(pool_full_level_is_as_before) {
	// negative control: at Full the kept thread rule is unchanged (4 threads: 3 ahead builds at once)
	Jobs::Pool pool(4);
	Gate       gate;
	for (int i = 0; i < 6; i++) (void)pool.Submit(Jobs::Need::Later, [&] { gate.Wait(); });
	PSM_CHECK(gate.Inside(3));
	Settle();
	PSM_CHECK(gate.Now() == 3);
	gate.Open();
	PSM_CHECK(gate.Finished(6));
}

PSM_TEST_MAIN()
