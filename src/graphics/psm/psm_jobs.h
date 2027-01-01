#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_JOBS_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_JOBS_H_

// psmetal: the background threads that build shaders and pipelines: one pool for draws, dispatches
// and what is built ahead, the most needed first. Header only (tests/psm/psm_jobs_test.cpp).
//
//   NPS5_PSM_JOB_THREADS=<n>   threads (default: the Mac's fast cores - 2, 2 to 12)

#include "graphics/psm/psm_memcap.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <pthread/qos.h>
#include <string>
#include <sys/sysctl.h>
#include <thread>
#include <utility>
#include <vector>

namespace Libs::Graphics::Psm::Jobs {

namespace BuildQos {
[[nodiscard]] inline bool Parse(const char* text) { return text != nullptr && std::strtol(text, nullptr, 10) == 1; }
[[nodiscard]] inline bool On() {
	static const bool on = Parse(std::getenv("NPS5_PSM_BUILD_QOS"));
	return on;
}
// Whether a build runs at USER_INITIATED (else UTILITY): what the game asked for soon, during a boost, or all with the word.
[[nodiscard]] inline bool Want(bool background, bool boost, bool word) { return !background || boost || word; }
} // namespace BuildQos

// Why something is built, the most urgent first.
enum class Need : uint8_t {
	Now,   // the game waits for it
	Soon,  // the game asked for it and goes on without it
	Ahead, // it will be needed at the start (earlier sessions used it)
	Spare, // the game asked for it, and does as well without it
	Later, // it may be needed (a list's)
};

struct Job {
	enum class State : uint8_t { Queued, Running, Done, Dropped };
	std::function<void()> work;
	Need                  need  = Need::Later; // (the pool's mutex: all of these)
	uint64_t              order = 0;
	State                 state = State::Queued;
	bool                  first = false; // the first draw waits for it (psm_cache_prepare.mm First/ListFirst): the memory levels never hold it at 0
};
using Handle = std::shared_ptr<Job>;

// The cores that are not efficiency cores (Apple's fast ones have one name or two).
inline uint32_t FastCores() {
	uint32_t total = 0;
	for (int level = 0; level < 4; level++) {
		const std::string base      = "hw.perflevel" + std::to_string(level);
		char              name[64]  = {};
		size_t            name_size = sizeof(name) - 1;
		int               cores     = 0;
		size_t            size      = sizeof(cores);
		if (sysctlbyname((base + ".physicalcpu").c_str(), &cores, &size, nullptr, 0) != 0) {
			break;
		}
		if (sysctlbyname((base + ".name").c_str(), name, &name_size, nullptr, 0) == 0 &&
		    std::strcmp(name, "Efficiency") == 0) {
			continue;
		}
		total += static_cast<uint32_t>(std::max(cores, 0));
	}
	return total != 0 ? total : 4;
}

inline uint32_t DefaultThreads() {
	const char*   v    = std::getenv("NPS5_PSM_JOB_THREADS");
	const int64_t want = v != nullptr && *v != 0 ? std::strtoll(v, nullptr, 0) : static_cast<int64_t>(FastCores()) - 2;
	return static_cast<uint32_t>(std::clamp<int64_t>(want, v != nullptr ? 1 : 2, 12));
}

// The cores this process may use now (hw.activecpu: those that are on, not hw.ncpu). 0: unknown.
inline uint32_t ActiveCores() {
	int    cores = 0;
	size_t size  = sizeof(cores);
	return sysctlbyname("hw.activecpu", &cores, &size, nullptr, 0) == 0 && cores > 0 ? static_cast<uint32_t>(cores) : 0u;
}

class Pool {
public:
	explicit Pool(uint32_t threads): m_count(std::max(threads, 1u)) {}
	~Pool() { Stop(); }
	Pool(const Pool&)            = delete;
	Pool& operator=(const Pool&) = delete;

	// Any thread. After Stop(): the job is dropped.
	Handle Submit(Need need, std::function<void()> work, bool first = false) {
		auto job   = std::make_shared<Job>();
		job->work  = std::move(work);
		job->need  = need;
		job->first = first;
		{
			std::scoped_lock lock(m_mutex);
			if (m_stop) {
				job->state = Job::State::Dropped;
				return job;
			}
			job->order = ++m_order;
			m_queue.emplace(KeyOf(*job), job);
			while (m_threads.size() < m_count) {
				m_threads.emplace_back([this] { Worker(); });
			}
		}
		m_work.notify_one();
		return job;
	}
	// A queued job that is needed more urgently now. (A running one is not affected.)
	void Raise(const Handle& job, Need need) {
		std::scoped_lock lock(m_mutex);
		if (job == nullptr || job->state != Job::State::Queued || job->need <= need) {
			return;
		}
		m_queue.erase(KeyOf(*job));
		job->need = need;
		m_queue.emplace(KeyOf(*job), job);
		m_work.notify_one();
	}
	// The work of a job that had not started, and never will here: the caller does it. Empty: it
	// runs or ran.
	std::function<void()> Take(const Handle& job) {
		std::scoped_lock lock(m_mutex);
		if (job == nullptr || (job->state != Job::State::Queued && job->state != Job::State::Dropped)) {
			return {};
		}
		if (job->state == Job::State::Queued) {
			m_queue.erase(KeyOf(*job));
		}
		job->state = Job::State::Done;
		return std::exchange(job->work, {});
	}
	// Stop() came before it started: nobody will do its work.
	[[nodiscard]] bool Dropped(const Handle& job) {
		std::scoped_lock lock(m_mutex);
		return job != nullptr && job->state == Job::State::Dropped;
	}
	// What runs is finished, what is queued is dropped. Not from a job.
	void Stop() {
		std::vector<std::thread> threads;
		{
			std::scoped_lock lock(m_mutex);
			m_stop = true;
			for (auto& [key, job]: m_queue) {
				job->state = Job::State::Dropped;
			}
			m_queue.clear();
			threads.swap(m_threads);
		}
		m_work.notify_all();
		for (auto& t: threads) {
			t.join();
		}
	}

	// While the game waits for all of it (before it starts): this many threads, none of them kept free, at the
	// game's own priority. 0: as before again (jobs that run are finished).
	void Boost(uint32_t threads) {
		{
			std::scoped_lock lock(m_mutex);
			if (m_stop) {
				return;
			}
			m_boost = threads;
			while (m_threads.size() < std::max(m_count, m_boost)) {
				m_threads.emplace_back([this] { Worker(); });
			}
		}
		m_work.notify_all();
	}

	struct Counts {
		uint64_t queued = 0, running = 0, done = 0;
	};
	[[nodiscard]] Counts GetCounts() {
		std::scoped_lock lock(m_mutex);
		return {m_queue.size(), m_running, m_done};
	}
	[[nodiscard]] uint32_t Threads() const { return m_count; }

	// The memory controller's level (psm_memcap.h): how many builds may start while the process nears its memory limit.
	// Builds that something waits for keep at least one; one the game waits for now always starts when no other such
	// build runs. Tighter levels let what runs finish.
	void SetMemLevel(MemCap::Level level) {
		{
			std::scoped_lock lock(m_mutex);
			m_mem = level;
		}
		m_work.notify_all();
	}
	[[nodiscard]] MemCap::Level MemLevel() {
		std::scoped_lock lock(m_mutex);
		return m_mem;
	}
	// The count the memory levels are a part of: the boost while the game waits for all of it, else the threads.
	[[nodiscard]] uint32_t FullCount() {
		std::scoped_lock lock(m_mutex);
		return m_boost != 0 ? m_boost : m_count;
	}

private:
	using Key = std::pair<uint8_t, uint64_t>;
	static Key  KeyOf(const Job& job) { return {static_cast<uint8_t>(job.need), job.order}; }
	static bool IsAhead(const Job& job) { return job.need >= Need::Ahead; }

	// A build takes up to seconds and cannot be interrupted: one thread is kept for what the game
	// asks for.
	[[nodiscard]] bool MayStart() const {
		return Pick() != m_queue.end();
	}

	// The queued job to start now, or end(). The head by order (need, then submit order), as before; except that while the
	// memory controller holds background builds back, a job the first draw waits for (Job::first) is never held at 0: when
	// the head may not start, the first such job behind it may (DRR load stall: they are what the held first draw waits on,
	// and a background head must not starve them).
	[[nodiscard]] std::map<Key, Handle>::const_iterator Pick() const {
		if (m_queue.empty()) {
			return m_queue.end();
		}
		const auto head = m_queue.begin();
		if (MayStartJob(*head->second)) {
			return head;
		}
		if (m_mem != MemCap::Level::Full && !head->second->first) {
			for (auto it = std::next(head); it != m_queue.end(); ++it) {
				if (it->second->first && MayStartJob(*it->second)) {
					return it;
				}
			}
		}
		return m_queue.end();
	}

	[[nodiscard]] bool MayStartJob(const Job& head) const {
		if (m_mem != MemCap::Level::Full) {
			const bool needed = head.need <= Need::Soon || head.first || (m_boost != 0 && head.need == Need::Ahead);
			const auto cap    = MemCap::Cap(m_mem, m_boost != 0 ? m_boost : m_count, needed);
			if (m_running >= cap && !(head.need == Need::Now && m_running_now == 0)) {
				return false;
			}
			if (head.need == Need::Now && m_running_now == 0) {
				return true; // (the game waits for it: past the boost and the kept thread too)
			}
		}
		if (m_boost != 0) {
			return m_running < m_boost; // (Boost() may lower it while threads run: they finish their item and wait)
		}
		if (!IsAhead(head)) {
			return true;
		}
		return m_count == 1 ? m_ahead == 0 : m_ahead + 1 < m_count;
	}

	void Worker() {
		pthread_setname_np("psm-build");
		auto qos = QOS_CLASS_UNSPECIFIED;
		for (;;) {
			Handle job;
			bool   ahead = false, boost = false, now = false;
			{
				std::unique_lock lock(m_mutex);
				m_work.wait(lock, [&] { return m_stop || MayStart(); });
				if (m_stop) {
					return;
				}
				const auto pick = Pick();
				job             = pick->second;
				m_queue.erase(pick);
				job->state = Job::State::Running;
				ahead      = IsAhead(*job);
				m_ahead += ahead ? 1 : 0;
				now = job->need == Need::Now;
				m_running_now += now ? 1 : 0;
				m_running++;
				boost = m_boost != 0;
			}
			// (Metal's compiler service takes the caller's class: what may be needed runs beside
			// the game, not instead of it.)
			// NPS5_PSM_BUILD_QOS=1 (wolvperf21): every build at USER_INITIATED, background ones too (Metal's compiler service
			// takes the caller's class: at UTILITY it runs on the efficiency cores while the game fills the others).
			if (const auto want = BuildQos::Want(job->need >= Need::Spare, boost, BuildQos::On()) ? QOS_CLASS_USER_INITIATED : QOS_CLASS_UTILITY; want != qos) {
				qos = want;
				pthread_set_qos_class_self_np(want, 0);
			}
			job->work();
			job->work = nullptr;
			{
				std::scoped_lock lock(m_mutex);
				job->state = Job::State::Done;
				m_ahead -= ahead ? 1 : 0;
				m_running_now -= now ? 1 : 0;
				m_running--;
				m_done++;
			}
			m_work.notify_one(); // (one that could not start before)
		}
	}

	std::mutex               m_mutex;
	std::condition_variable  m_work;
	std::map<Key, Handle>    m_queue;
	std::vector<std::thread> m_threads;
	uint32_t                 m_count = 1, m_boost = 0, m_ahead = 0;
	uint64_t                 m_order = 0, m_running = 0, m_done = 0, m_running_now = 0;
	MemCap::Level            m_mem = MemCap::Level::Full;
	bool                     m_stop = false;
};

inline Pool& ThePool() {
	static auto* pool = new Pool(DefaultThreads()); // never destroyed: its threads may outlive main()
	return *pool;
}

// --- the game's waits --------------------------------------------------------------------------

// The game's time spent waiting for builds (its recording thread's, or its draw stage's), for the
// card. Any thread.
class Waits {
public:
	void Begin() {
		std::scoped_lock lock(m_mutex);
		if (m_waiting++ == 0) {
			m_since = Now();
		}
	}
	void End() {
		std::scoped_lock lock(m_mutex);
		if (--m_waiting == 0) {
			m_total += Now() - m_since;
		}
	}
	// All of it, the one in progress included.
	[[nodiscard]] uint64_t TotalNs() {
		std::scoped_lock lock(m_mutex);
		return m_total + (m_waiting != 0 ? Now() - m_since : 0);
	}
	static uint64_t Now() {
		return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
		                                 std::chrono::steady_clock::now().time_since_epoch())
		                                 .count());
	}

private:
	std::mutex m_mutex;
	uint32_t   m_waiting = 0;
	uint64_t   m_since = 0, m_total = 0;
};
inline Waits& TheWaits() {
	static auto* waits = new Waits; // never destroyed: as the pool
	return *waits;
}
struct WaitScope {
	WaitScope() { TheWaits().Begin(); }
	~WaitScope() { TheWaits().End(); }
	WaitScope(const WaitScope&)            = delete;
	WaitScope& operator=(const WaitScope&) = delete;
};

// Whether the "compiling" card shows, asked every 100 ms: the game waited 300 ms of the last
// second (many short waits stop a picture as one long one does), until it waits less than 50.
class CardRule {
public:
	bool Tick(uint64_t total_wait_ns) {
		const uint64_t before = m_ticks < Ticks ? m_at[0] : m_at[m_ticks % Ticks];
		const uint64_t recent = m_ticks == 0 ? 0 : total_wait_ns - before;
		m_at[m_ticks % Ticks] = total_wait_ns;
		m_ticks++;
		m_shown = recent >= (m_shown ? 50u : 300u) * uint64_t {1000000};
		return m_shown;
	}

private:
	static constexpr uint32_t Ticks = 10;
	uint64_t                  m_at[Ticks] {};
	uint64_t                  m_ticks = 0;
	bool                      m_shown = false;
};

} // namespace Libs::Graphics::Psm::Jobs

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_JOBS_H_
