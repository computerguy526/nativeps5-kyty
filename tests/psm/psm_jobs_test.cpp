// The pool that builds shaders and pipelines (psm_jobs.h): order, the thread kept for the game, jobs
// taken back, shutting down; and when the card shows. No GPU.
#include "graphics/psm/psm_jobs.h"
#include "psm_test.h"

#include <atomic>
#include <string>

using namespace Libs::Graphics::Psm::Jobs;

namespace {

// A job that runs until it is let go.
struct Gate {
	std::mutex              mutex;
	std::condition_variable cv;
	bool                    open = false;
	std::atomic<int>        inside {0};

	void Wait() {
		std::unique_lock lock(mutex);
		inside++;
		cv.notify_all();
		cv.wait(lock, [&] { return open; });
	}
	void Open() {
		std::scoped_lock lock(mutex);
		open = true;
		cv.notify_all();
	}
	bool Inside(int n) { // at least n jobs are in it, within 5 s
		std::unique_lock lock(mutex);
		return cv.wait_for(lock, std::chrono::seconds(5), [&] { return inside.load() >= n; });
	}
};

struct Log {
	std::mutex              mutex;
	std::condition_variable cv;
	std::string             text;
	void Add(char c) {
		std::scoped_lock lock(mutex);
		text += c;
		cv.notify_all();
	}
	bool Has(size_t n) {
		std::unique_lock lock(mutex);
		return cv.wait_for(lock, std::chrono::seconds(5), [&] { return text.size() >= n; });
	}
};

} // namespace

PSM_TEST(the_most_needed_first_and_in_order) {
	Gate gate;
	Log  log;
	Pool pool(1);
	(void)pool.Submit(Need::Now, [&] { gate.Wait(); });
	PSM_CHECK(gate.Inside(1));
	const std::pair<Need, char> jobs[] {{Need::Later, 'x'}, {Need::Ahead, 'a'}, {Need::Soon, 's'}, {Need::Later, 'y'},
	                                    {Need::Spare, 'r'}, {Need::Now, 'n'},   {Need::Ahead, 'b'}, {Need::Now, 'm'}};
	for (const auto& job: jobs) {
		(void)pool.Submit(job.first, [&log, name = job.second] { log.Add(name); });
	}
	gate.Open();
	PSM_CHECK(log.Has(8));
	PSM_CHECK(log.text == "nmsabrxy");
}

// Builds for later fill all threads but one, so that what the game asks for starts at once.
PSM_TEST(one_thread_is_kept_for_the_game) {
	Gate later, now;
	Pool pool(4);
	for (int i = 0; i < 8; i++) {
		(void)pool.Submit(i % 2 != 0 ? Need::Later : Need::Ahead, [&] { later.Wait(); });
	}
	PSM_CHECK(later.Inside(3));
	(void)pool.Submit(Need::Soon, [&] { now.Wait(); });
	PSM_CHECK(now.Inside(1));
	PSM_CHECK(later.inside.load() == 3);
	now.Open();
	later.Open();
	for (int i = 0; i < 500 && pool.GetCounts().done < 9; i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
	PSM_CHECK(pool.GetCounts().done == 9);
}

// Before the game starts all threads build, and more of them; then it is as it was.
PSM_TEST(more_threads_while_the_game_waits) {
	Gate later;
	Pool pool(2);
	pool.Boost(6);
	for (int i = 0; i < 6; i++) (void)pool.Submit(Need::Later, [&] { later.Wait(); });
	PSM_CHECK(later.Inside(6));
	pool.Boost(0);
	Gate again;
	for (int i = 0; i < 3; i++) (void)pool.Submit(Need::Ahead, [&] { again.Wait(); });
	later.Open();
	PSM_CHECK(again.Inside(1));
	for (int i = 0; i < 500 && pool.GetCounts().done < 6; i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
	std::this_thread::sleep_for(std::chrono::milliseconds(50));
	PSM_CHECK(again.inside.load() == 1); // (one of two is kept for the game)
	Gate now;
	(void)pool.Submit(Need::Now, [&] { now.Wait(); });
	PSM_CHECK(now.Inside(1));
	now.Open();
	again.Open();
	for (int i = 0; i < 500 && pool.GetCounts().done < 10; i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
	PSM_CHECK(pool.GetCounts().done == 10);
}

PSM_TEST(one_thread_alone_does_everything) {
	Log  log;
	Pool pool(1);
	(void)pool.Submit(Need::Later, [&] { log.Add('l'); });
	PSM_CHECK(log.Has(1));
	(void)pool.Submit(Need::Ahead, [&] { log.Add('a'); });
	PSM_CHECK(log.Has(2));
}

PSM_TEST(a_job_is_raised_or_taken_back) {
	Gate gate;
	Log  log;
	Pool pool(1);
	auto running = pool.Submit(Need::Now, [&] { gate.Wait(); });
	PSM_CHECK(gate.Inside(1));
	(void)pool.Submit(Need::Soon, [&] { log.Add('s'); });
	auto raised = pool.Submit(Need::Later, [&] { log.Add('r'); });
	auto taken  = pool.Submit(Need::Now, [&] { log.Add('t'); });
	pool.Raise(raised, Need::Now);
	pool.Raise(raised, Need::Soon); // not back
	pool.Raise(nullptr, Need::Now);
	PSM_CHECK(!pool.Take(running) && !pool.Take(nullptr));
	const auto work = pool.Take(taken);
	PSM_CHECK(static_cast<bool>(work));
	PSM_CHECK(!pool.Take(taken)); // once
	gate.Open();
	PSM_CHECK(log.Has(2));
	PSM_CHECK(log.text == "rs");
	work();
	PSM_CHECK(log.text == "rst");
}

// What was queued at the end is somebody else's to do, or nobody's; what ran is finished.
PSM_TEST(stopping) {
	Gate        gate;
	Log         log;
	Pool        pool(2);
	auto        a = pool.Submit(Need::Now, [&] { gate.Wait(); });
	auto        b = pool.Submit(Need::Soon, [&] { gate.Wait(); });
	auto        c = pool.Submit(Need::Soon, [&] { log.Add('c'); });
	PSM_CHECK(gate.Inside(2));
	std::thread stop([&] { pool.Stop(); });
	for (int i = 0; i < 500 && !pool.Dropped(c); i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
	PSM_CHECK(pool.Dropped(c) && !pool.Dropped(a) && !pool.Dropped(nullptr));
	auto d = pool.Submit(Need::Now, [&] { log.Add('d'); });
	PSM_CHECK(pool.Dropped(d));
	gate.Open();
	stop.join();
	PSM_CHECK(pool.GetCounts().running == 0 && log.text.empty());
	const auto work = pool.Take(d);
	PSM_CHECK(static_cast<bool>(work));
	work();
	PSM_CHECK(log.text == "d");
	(void)b;
}

PSM_TEST(many_threads_submit_raise_and_take) {
	std::atomic<uint32_t> ran {0};
	{
		Pool                     pool(6);
		std::vector<std::thread> threads;
		for (int t = 0; t < 4; t++) {
			threads.emplace_back([&, t] {
				for (int i = 0; i < 2000; i++) {
					auto job = pool.Submit(static_cast<Need>((i + t) % 4), [&] { ran++; });
					if (i % 3 == 0) pool.Raise(job, Need::Now);
					if (i % 5 == 0) {
						if (const auto work = pool.Take(job)) work();
					}
				}
			});
		}
		for (auto& t: threads) t.join();
		for (int i = 0; i < 1000 && ran.load() < 8000; i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
	}
	PSM_CHECK(ran.load() == 8000); // each once
}

PSM_TEST(threads_by_default) {
	PSM_CHECK(FastCores() >= 2);
	setenv("NPS5_PSM_JOB_THREADS", "1", 1);
	PSM_CHECK(DefaultThreads() == 1);
	setenv("NPS5_PSM_JOB_THREADS", "99", 1);
	PSM_CHECK(DefaultThreads() == 12);
	unsetenv("NPS5_PSM_JOB_THREADS");
	PSM_CHECK(DefaultThreads() >= 2 && DefaultThreads() <= 12);
}

// The cores this Mac has on; the count of a prepare itself is tested in psm_prepare_tune_test.
PSM_TEST(active_cores) {
	PSM_CHECK(ActiveCores() >= 1);
}

// Boost(n) runs n at once, also fewer than the pool's own count, and can be lowered while it runs.
PSM_TEST(boost_limits_what_runs_at_once) {
	Pool                  pool(4);
	std::atomic<int>      now {0}, most {0}, done {0};
	const auto            job = [&] {
        const int n = ++now;
        for (int m = most.load(); n > m && !most.compare_exchange_weak(m, n);) {}
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        --now;
        ++done;
	};
	pool.Boost(2);
	for (int i = 0; i < 20; i++) pool.Submit(Need::Spare, job);
	for (int i = 0; i < 400 && done.load() < 20; i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
	PSM_CHECK(done.load() == 20);
	PSM_CHECK(most.load() == 2);
	pool.Boost(0);
	pool.Stop();
}

PSM_TEST(waits_add_up_once) {
	auto&      waits  = TheWaits();
	const auto before = waits.TotalNs();
	{
		WaitScope outer;
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
		PSM_CHECK(waits.TotalNs() - before >= 15'000'000u);
		WaitScope inner; // the draw stage's, at the same time
	}
	const auto after = waits.TotalNs();
	PSM_CHECK(after - before >= 15'000'000u);
	std::this_thread::sleep_for(std::chrono::milliseconds(5));
	PSM_CHECK(waits.TotalNs() == after);
}

// One tick is 100 ms.
PSM_TEST(the_card_shows_while_the_game_waits) {
	constexpr uint64_t Ms = 1'000'000;
	{ // a game that never waits, or a little
		CardRule rule;
		uint64_t total = 5000 * Ms; // (what was before does not count)
		for (int i = 0; i < 50; i++) PSM_CHECK(!rule.Tick(total));
		for (int i = 0; i < 50; i++) PSM_CHECK(!rule.Tick(total += 6 * Ms));
	}
	{ // one long wait
		CardRule rule;
		uint64_t total = 0;
		PSM_CHECK(!rule.Tick(total));
		int shown = 0;
		for (int i = 0; i < 20; i++) shown += rule.Tick(total += 100 * Ms) ? 1 : 0;
		PSM_CHECK(shown == 18); // from 300 ms on
		for (int i = 0; i < 20; i++) shown += rule.Tick(total) ? 1 : 0;
		PSM_CHECK(shown >= 25 && shown <= 28); // gone within a second of its end
		PSM_CHECK(!rule.Tick(total));
	}
	{ // many short ones: 40 ms of every 100
		CardRule rule;
		uint64_t total = 0;
		int      shown = 0;
		for (int i = 0; i < 30; i++) shown += rule.Tick(total += 40 * Ms) ? 1 : 0;
		PSM_CHECK(shown >= 20);
	}
}

// DRR load stall: while the memory controller pauses background builds, a job the first draw waits for (first) is never held
// at 0, not even behind a background head; background jobs stay held. Full level: nothing changes.
PSM_TEST(first_draw_jobs_run_while_the_memory_is_paused) {
	Pool pool(4);
	pool.SetMemLevel(Libs::Graphics::Psm::MemCap::Level::Pause);
	std::atomic<int> background {0}, first {0};
	Gate             gate;
	// a background head (Ahead without a boost, then Later) in front of the first-draw jobs
	(void)pool.Submit(Need::Ahead, [&] { background++; });
	(void)pool.Submit(Need::Later, [&] { background++; });
	auto a = pool.Submit(Need::Later, [&] { first++; gate.Wait(); }, true);
	PSM_CHECK(gate.Inside(1));
	PSM_CHECK(a != nullptr && first.load() == 1 && background.load() == 0);
	// one at a time (the pause cap for a needed job is 1): the next first job waits for the first
	std::atomic<int> second {0};
	(void)pool.Submit(Need::Later, [&] { second++; }, true);
	std::this_thread::sleep_for(std::chrono::milliseconds(80));
	PSM_CHECK(second.load() == 0 && background.load() == 0);
	gate.Open();
	for (int i = 0; i < 500 && second.load() == 0; i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
	PSM_CHECK(second.load() == 1 && background.load() == 0);
	// memory back: the background goes on
	pool.SetMemLevel(Libs::Graphics::Psm::MemCap::Level::Full);
	for (int i = 0; i < 500 && background.load() < 2; i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
	PSM_CHECK(background.load() == 2);
}

PSM_TEST(first_draw_jobs_keep_their_place_when_memory_is_full) {
	Gate gate;
	Log  log;
	Pool pool(1);
	(void)pool.Submit(Need::Now, [&] { gate.Wait(); });
	PSM_CHECK(gate.Inside(1));
	(void)pool.Submit(Need::Ahead, [&] { log.Add('a'); });
	(void)pool.Submit(Need::Ahead, [&] { log.Add('f'); }, true);
	gate.Open();
	PSM_CHECK(log.Has(2));
	PSM_CHECK(log.text == "af"); // (by need and submit order, as without the flag)
}

PSM_TEST(build_qos_word) {
	namespace BQ = Libs::Graphics::Psm::Jobs::BuildQos;
	PSM_CHECK(BQ::Parse("1"));
	PSM_CHECK(!BQ::Parse("0") && !BQ::Parse("") && !BQ::Parse(nullptr) && !BQ::Parse("2"));
	// negative control: without the word background builds stay at UTILITY unless boosted
	PSM_CHECK(!BQ::Want(true, false, false));
	PSM_CHECK(BQ::Want(true, true, false));
	PSM_CHECK(BQ::Want(false, false, false));
	// with the word every build is USER_INITIATED
	PSM_CHECK(BQ::Want(true, false, true));
	PSM_CHECK(BQ::Want(false, false, true));
}

PSM_TEST_MAIN()
