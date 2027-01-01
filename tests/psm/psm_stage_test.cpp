// psmetal: the ring and the two hand-overs of the draw stage (psm_stage.h). Meant to run under
// ThreadSanitizer too (clang++ -fsanitize=thread). Everything the stage "owns" here is plain,
// unsynchronized memory, as the renderer's is.
#include "psm_test.h"

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_flush.h"
#include "graphics/psm/psm_stage.h"

#include <chrono>

#include <cstdint>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

using Libs::Graphics::Psm::StageQueue;

namespace {

// A renderer in small: resources that are renamed and grow, a tick that commits, pending writes.
// Only whoever owns it touches it: the stage between Publish and Drain, else the producer.
struct Renderer {
	uint64_t                                              hash = 1;
	uint64_t                                              tick = 1;
	uint64_t                                              draws = 0;
	std::vector<uint32_t>                                 ring {16};   // the upload ring: grows, moves
	std::unordered_map<uint32_t, std::vector<uint32_t>>   resources;   // renamed: freed and made again
	bool                                                  on_stage = false;

	void Mix(uint64_t v) { hash = (hash ^ v) * 0x9e3779b97f4a7c15ull + (hash >> 29u); }
	void Draw(const std::vector<uint32_t>& data, uint32_t resource) {
		auto& r = resources[resource % 97u];
		if (r.size() < data.size()) r.assign(data.begin(), data.end()); // a new texture
		else for (size_t i = 0; i < data.size(); i++) r[i] ^= data[i];
		for (const auto v: r) Mix(v);
		ring.insert(ring.end(), data.begin(), data.end());
		if (ring.size() > 5000) { // an upload that commits in the middle of a draw
			ring = std::vector<uint32_t>(16);
			Commit();
		}
		draws++;
	}
	void Commit() { Mix(++tick); }
	void Rename(uint32_t resource) { resources.erase(resource % 97u); Mix(resource); }
	uint64_t Wait() { Mix(draws); return hash; }
};

struct Job {
	std::vector<uint32_t> data; // keeps its memory from draw to draw
	uint32_t              resource = 0;
};

constexpr uint32_t Slots = 16;

struct Stage {
	Renderer   r;
	Job        jobs[Slots];
	StageQueue queue {Slots, Run, this, "test stage"};
	static void Run(void* self, uint32_t slot) {
		auto& s = *static_cast<Stage*>(self);
		s.r.Draw(s.jobs[slot].data, s.jobs[slot].resource);
		if ((s.r.draws & 1023u) == 0) std::this_thread::sleep_for(std::chrono::microseconds(150)); // a long upload
	}
};

// The same stream of commands with and without the stage. Returns what a guest would see: a hash at
// every wait.
std::vector<uint64_t> Play(uint32_t seed, uint32_t commands, bool threaded, uint64_t* drains = nullptr) {
	std::vector<uint64_t> seen;
	std::mt19937          rng(seed);
	Stage                 s;
	for (uint32_t i = 0; i < commands; i++) {
		const auto what = rng() % 1000u;
		if (what < 940) { // a draw
			const uint32_t size = rng() % 64u, seed2 = rng(), resource = rng();
			Job            local;
			Job&           job = threaded ? s.jobs[s.queue.Reserve()] : local;
			job.data.resize(size);
			for (uint32_t k = 0; k < size; k++) job.data[k] = seed2 * (k + 1u);
			job.resource = resource;
			if (rng() % 50u == 0) continue; // prepared, then nothing to draw: not published
			if (threaded) s.queue.Publish();
			else s.r.Draw(job.data, job.resource);
			continue;
		}
		const auto arg = rng();
		if (threaded) s.queue.Drain();
		if (what < 960) s.r.Commit();                  // a label
		else if (what < 980) s.r.Rename(arg);          // memory unmapped or used for something else
		else if (what < 998) seen.push_back(s.r.Wait()); // a CPU read that waits
		else std::this_thread::sleep_for(std::chrono::microseconds(arg % 400u)); // the producer idles: the stage parks
	}
	if (threaded) s.queue.Drain();
	seen.push_back(s.r.Wait());
	seen.push_back(s.r.draws);
	if (drains != nullptr) *drains = s.queue.drains;
	return seen;
}

// Three threads (NPS5_PSM_THREADS=3): the producer publishes to one that prepares, which publishes the same slots to the
// stage. What preparing uses is its own, or the producer's once both are drained, or the stage's for a job left whole.
struct Chain {
	struct Work {
		std::vector<uint32_t> raw;
		Job                   job;
		bool                  skip = false, whole = false;
	};
	Renderer                               r;
	std::unordered_map<uint32_t, uint64_t> caches; // what preparing uses
	uint64_t                               prepared = 0;
	Work                                   work[Slots];
	StageQueue                             queue {Slots, Run, this, "test stage"};
	StageQueue                             ahead {Slots, RunAhead, this, "test ahead", false};

	void Prepare(Work& w) {
		w.job.data.resize(w.raw.size());
		for (size_t i = 0; i < w.raw.size(); i++) {
			auto& known = caches[w.raw[i] % 61u];
			known       = known * 31u + w.raw[i];
			w.job.data[i] = static_cast<uint32_t>(known);
		}
		w.job.resource = w.raw.empty() ? 0 : w.raw[0] / 7u;
		w.skip         = w.raw.size() % 13u == 5u;
		prepared++;
	}
	void Record(Work& w) {
		if (!w.skip) r.Draw(w.job.data, w.job.resource);
	}
	static void RunAhead(void* self, uint32_t slot) {
		auto& c = *static_cast<Chain*>(self);
		auto& w = c.work[slot];
		w.whole = !w.raw.empty() && w.raw[0] % 41u == 3u;
		if (!w.whole) c.Prepare(w);
		const bool again = c.queue.Reserve() == slot;
		PSM_CHECK(again && StageQueue::OnAhead() && !StageQueue::OnStage());
		c.queue.Publish();
		if (w.whole || w.raw.size() % 29u == 7u) c.queue.Drain();
	}
	static void Run(void* self, uint32_t slot) {
		auto& c = *static_cast<Chain*>(self);
		auto& w = c.work[slot];
		if (w.whole) c.Prepare(w);
		c.Record(w);
		if ((c.r.draws & 1023u) == 0) std::this_thread::sleep_for(std::chrono::microseconds(150));
	}
	void Drain() {
		ahead.Drain();
		queue.Drain();
	}
};

std::vector<uint64_t> PlayChain(uint32_t seed, uint32_t commands, bool threaded) {
	std::vector<uint64_t> seen;
	std::mt19937          rng(seed);
	Chain                 c;
	Chain::Work           local;
	for (uint32_t i = 0; i < commands; i++) {
		const auto what = rng() % 1000u;
		if (what < 950) {
			const uint32_t size = rng() % 48u, seed2 = rng();
			const auto     queued = [&] { return c.ahead.published - c.queue.Done(); };
			if (threaded && queued() >= Slots) StageQueue::SleepUntil([&] { return queued() <= Slots * 3u / 4u; });
			auto& w = threaded ? c.work[c.ahead.Reserve()] : local;
			w.raw.resize(size);
			for (uint32_t k = 0; k < size; k++) w.raw[k] = seed2 * (k + 1u);
			if (threaded) {
				c.ahead.Publish();
				if (seed2 % 61u == 0) c.ahead.Drain(); // its stores are noted, then
			} else {
				c.Prepare(w);
				c.Record(w);
			}
			continue;
		}
		const auto arg = rng();
		if (threaded) c.Drain();
		if (what < 965) c.r.Commit();
		else if (what < 980) c.caches.erase(arg % 61u); // the producer itself prepares something
		else if (what < 998) seen.push_back(c.r.Wait());
		else std::this_thread::sleep_for(std::chrono::microseconds(arg % 400u));
	}
	if (threaded) c.Drain();
	seen.push_back(c.r.Wait());
	seen.push_back(c.r.draws);
	seen.push_back(c.prepared);
	return seen;
}

} // namespace

PSM_TEST(stage_runs_everything_in_order) {
	struct Ctx {
		std::vector<uint32_t> in = std::vector<uint32_t>(8), out;
	} c;
	StageQueue q(8, [](void* p, uint32_t slot) { auto& x = *static_cast<Ctx*>(p); x.out.push_back(x.in[slot]); }, &c, "order");
	for (uint32_t i = 0; i < 100000; i++) {
		c.in[q.Reserve()] = i;
		q.Publish();
	}
	q.Drain();
	PSM_EQ(c.out.size(), size_t {100000});
	bool ordered = true;
	for (uint32_t i = 0; i < c.out.size(); i++) ordered &= c.out[i] == i;
	PSM_CHECK(ordered);
	PSM_CHECK(!q.Busy());
}

PSM_TEST(stage_a_reserved_slot_is_given_again) {
	struct Ctx { int runs = 0; } c;
	StageQueue q(4, [](void* p, uint32_t) { static_cast<Ctx*>(p)->runs++; }, &c, "reserve");
	const auto a = q.Reserve(), b = q.Reserve();
	PSM_EQ(a, b);
	PSM_CHECK(!q.Busy());
	q.Publish();
	q.Drain();
	PSM_EQ(c.runs, 1);
}

PSM_TEST(stage_is_known_by_its_thread) {
	struct Ctx { bool on = false, ahead = false; } c, d;
	const auto look = [](void* p, uint32_t) { *static_cast<Ctx*>(p) = {StageQueue::OnStage(), StageQueue::OnAhead()}; };
	StageQueue q(4, look, &c, "thread"), before(4, look, &d, "ahead", false);
	for (auto* queue: {&q, &before}) {
		(void)queue->Reserve();
		queue->Publish();
		queue->Drain();
		PSM_EQ(queue->Done(), 1u);
	}
	PSM_CHECK(c.on && !c.ahead && !d.on && d.ahead);
	PSM_CHECK(!StageQueue::OnStage() && !StageQueue::OnAhead());
}

PSM_TEST(stage_wakes_after_it_slept) {
	struct Ctx { int runs = 0; } c;
	StageQueue q(4, [](void* p, uint32_t) { static_cast<Ctx*>(p)->runs++; }, &c, "park");
	for (int i = 0; i < 200; i++) {
		std::this_thread::sleep_for(std::chrono::microseconds(i % 2 == 0 ? 300 : 60)); // around its spin time
		(void)q.Reserve();
		q.Publish();
		q.Drain();
	}
	PSM_EQ(c.runs, 200);
}

PSM_TEST(stage_park_full_ring_releases_just_one_slot) {
	struct Ctx {
		std::atomic<bool>     first {false}, second {false};
		uint32_t              data[2] {};
		std::vector<uint32_t> out;
	} c;
	StageQueue q(2, [](void* p, uint32_t slot) {
		auto& x    = *static_cast<Ctx*>(p);
		auto& gate = slot == 0 ? x.first : x.second;
		gate.wait(false);
		x.out.push_back(x.data[slot]);
	}, &c, "full", true, true);
	while (q.parks.load() == 0) std::this_thread::yield(); // publish to an idle worker
	for (uint32_t i = 1; i <= 2; i++) {
		c.data[q.Reserve()] = i;
		q.Publish();
	}
	std::thread release([&] {
		std::this_thread::sleep_for(std::chrono::milliseconds(2));
		c.first.store(true);
		c.first.notify_one();
	});
	const auto slot = q.Reserve(); // second job cannot finish until this returns
	PSM_EQ(slot, 0u);
	PSM_EQ(q.Done(), uint64_t {1});
	c.data[slot] = 3;
	q.Publish();
	release.join();
	c.second.store(true);
	c.second.notify_one();
	q.Drain();
	PSM_CHECK((c.out == std::vector<uint32_t> {1, 2, 3}));
	PSM_EQ(q.Done(), q.published);
}

PSM_TEST(stage_park_matches_spin_across_wraps_drains_and_stop) {
	const auto play = [](bool park) {
		struct Ctx {
			uint32_t              data[8] {};
			std::vector<uint32_t> out;
		} c;
		{
			StageQueue q(8, [](void* p, uint32_t slot) {
				auto& x = *static_cast<Ctx*>(p);
				if (x.data[slot] % 113u == 0) std::this_thread::sleep_for(std::chrono::microseconds(80));
				x.out.push_back(x.data[slot]);
			}, &c, "bursts", true, park);
			for (uint32_t i = 0; i < 8192; i++) {
				c.data[q.Reserve()] = i;
				q.Publish();
				if (i % 23u == 0) {
					q.Drain();
					PSM_EQ(c.out.size(), size_t {i + 1u});
					PSM_EQ(c.out.back(), i);
				}
			}
			// Destroy without draining the last burst.
		}
		return c.out;
	};
	const auto parked = play(true);
	PSM_EQ(parked.size(), size_t {8192});
	PSM_CHECK(parked == play(false));
}

PSM_TEST(stage_random_streams_give_what_one_thread_gives) {
	for (uint32_t seed = 1; seed <= 12; seed++) {
		uint64_t   drains = 0;
		const auto one = Play(seed, 20000, false), two = Play(seed, 20000, true, &drains);
		PSM_CHECK(one == two);
		PSM_CHECK(drains > 100);
	}
}

PSM_TEST(stage_behind_one_that_prepares_gives_what_one_thread_gives) {
	for (uint32_t seed = 1; seed <= 12; seed++) {
		PSM_CHECK(PlayChain(seed, 20000, false) == PlayChain(seed, 20000, true));
	}
}

PSM_TEST(stage_the_quick_clock_runs_like_the_slow_one) {
	const auto quick = Libs::Graphics::Psm::ClockNs();
	const auto slow  = std::chrono::steady_clock::now();
	std::this_thread::sleep_for(std::chrono::milliseconds(60));
	const auto a = static_cast<double>(Libs::Graphics::Psm::ClockNs() - quick);
	const auto b = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - slow).count();
	PSM_NEAR(a / b, 1.0, 0.02);
}

PSM_TEST(stage_stops_with_work_left) {
	struct Ctx { int runs = 0; } c;
	{
		StageQueue q(8, [](void* p, uint32_t) { static_cast<Ctx*>(p)->runs++; }, &c, "stop");
		for (int i = 0; i < 5; i++) {
			(void)q.Reserve();
			q.Publish();
		}
		q.Drain();
	}
	PSM_EQ(c.runs, 5);
}

PSM_TEST(stage_says_who_touches_what_is_not_theirs) {
	using namespace Libs::Graphics::Psm;
	struct Ctx { std::atomic<bool> go {false}; } c;
	StageQueue q(8, [](void* p, uint32_t) {
		CheckOwner("the stage itself"); // never counts
		while (!static_cast<Ctx*>(p)->go) std::this_thread::yield();
	}, &c, "owner");
	CheckOwner("off");
	g_owner_check.queue = &q;
	CheckOwner("nothing queued");
	PSM_EQ(g_owner_check.found.load(), uint64_t {0});
	(void)q.Reserve();
	q.Publish();
	CheckOwner("the producer while one runs");
	PSM_EQ(g_owner_check.found.load(), uint64_t {1});
	std::thread([] { CheckOwner("a thread that publishes nothing"); }).join();
	PSM_EQ(g_owner_check.found.load(), uint64_t {1});
	c.go = true;
	q.Drain();
	CheckOwner("drained");
	PSM_EQ(g_owner_check.found.load(), uint64_t {1});
	g_owner_check.queue = nullptr;
	g_owner_check.found = 0;
}

namespace Flush = Libs::Graphics::Psm;
using Flush::FlushAnswer;

using Libs::Graphics::Psm::StoredRanges;

PSM_TEST(stored_ranges_say_where_draws_may_store) {
	StoredRanges r;
	PSM_CHECK(!r.May(0, ~uint64_t {0}, 5));
	r.Add(1000, 2000);
	r.Add(1100, 1200); // inside
	PSM_EQ(r.Count(), 1u);
	PSM_CHECK(r.May(1999, 2003, 5) && r.May(900, 1001, 5) && r.May(0, 5000, 5) && r.May(1500, 1504, 5));
	PSM_CHECK(!r.May(2000, 2004, 5) && !r.May(996, 1000, 5));
	r.AddUnknown(70);
	PSM_CHECK(r.May(2000, 2004, 70) && r.May(2000, 2004, 70 + StoredRanges::Lately) && !r.May(2000, 2004, 71 + StoredRanges::Lately));
	for (uint64_t i = 0; i < StoredRanges::Most - 1u; i++) r.Add(10000 + i * 100, 10004 + i * 100);
	PSM_EQ(r.Count(), StoredRanges::Most);
	PSM_CHECK(!r.May(2000, 2004, 10000000) && r.May(10000 + (StoredRanges::Most - 2u) * 100, 10001 + (StoredRanges::Most - 2u) * 100, 10000000));
	r.Add(1200, 1300); // still inside
	PSM_CHECK(!r.May(2000, 2004, 10000000));
	for (int i = 0; i < 3; i++) r.Add(5, 6); // too many
	PSM_CHECK(r.May(2000, 2004, 10000000));
}

PSM_TEST(stored_ranges_are_seen_by_another_thread) {
	StoredRanges          r;
	std::atomic<uint64_t> added {0};
	std::thread           adds([&] {
        for (uint64_t i = 0; i < 200; i++) {
            r.Add(i * 100, i * 100 + 10);
            added.store(i + 1, std::memory_order_relaxed);
            if (i == 150) r.AddUnknown(1);
        }
    });
	uint64_t wrong = 0;
	while (added.load(std::memory_order_relaxed) < 200) {
		const auto n = r.Count();
		if (n != 0) wrong += r.May((n - 1) * 100, (n - 1) * 100 + 1, 1000000) ? 0 : 1;
	}
	adds.join();
	PSM_EQ(wrong, uint64_t {0});
}

PSM_TEST(flush_as_before_without_the_word) {
	for (uint64_t backlog = 0; backlog < 5; backlog++) {
		Flush::FlushQuestion q;
		q.backlog = backlog;
		PSM_CHECK(Flush::AskFlush(q) == FlushAnswer::Commit);
		PSM_EQ(Flush::BacklogFor(q), backlog);
		q.idle = true;
		PSM_CHECK(Flush::AskFlush(q) == (backlog >= 2 ? FlushAnswer::Wait : FlushAnswer::Commit));
		q.pass = true;
		PSM_CHECK(Flush::AskFlush(q) == (backlog >= 1 ? FlushAnswer::Wait : FlushAnswer::Commit));
		q.idle = false;
		PSM_CHECK(Flush::AskFlush(q) == FlushAnswer::Hold);
		PSM_EQ(Flush::BacklogFor(q), uint64_t {64});
		q.lazy = 0;
		PSM_CHECK(Flush::AskFlush(q) == FlushAnswer::Commit);
		PSM_EQ(Flush::BacklogFor(q), backlog);
	}
}

PSM_TEST(flush_holds_outside_passes_while_the_gpu_has_work) {
	Flush::FlushQuestion q;
	q.hold = 3;
	for (uint64_t backlog = 0; backlog < 6; backlog++) {
		q.backlog = backlog;
		q.flip    = false;
		PSM_CHECK(Flush::AskFlush(q) == (backlog >= 3 ? FlushAnswer::Hold : FlushAnswer::Commit));
		// A held recording goes as soon as a flush would: the front end lets it go at 1 or less.
		PSM_EQ(Flush::BacklogFor(q) > 1, backlog >= 3);
		q.flip = true;
		PSM_CHECK(Flush::AskFlush(q) == FlushAnswer::Commit);
	}
}

PSM_TEST(flush_commits_before_a_pass_when_the_gpu_has_little_left) {
	Flush::FlushQuestion q;
	for (uint64_t backlog = 0; backlog < 6; backlog++) {
		q.backlog = backlog;
		q.hold    = 0;
		PSM_CHECK(!Flush::CommitBeforePass(q));
		q.hold = 3;
		PSM_EQ(Flush::CommitBeforePass(q), backlog < 3);
	}
}

PSM_TEST(flush_of_what_a_thread_waits_for_is_not_held) {
	Flush::FlushQuestion q;
	q.hold   = 3;
	q.wanted = true;
	for (uint64_t backlog = 0; backlog < 6; backlog++) {
		q.backlog = backlog;
		q.pass = q.idle = false;
		PSM_CHECK(Flush::AskFlush(q) == FlushAnswer::Commit);
		PSM_EQ(Flush::BacklogFor(q), uint64_t {0}); // nor by the front end's rules
		PSM_CHECK(Flush::CommitBeforePass(q));
		// A pass is not cut for it while there is more to record.
		q.pass = true;
		PSM_CHECK(Flush::AskFlush(q) == FlushAnswer::Hold);
		PSM_EQ(Flush::BacklogFor(q), uint64_t {64});
		q.idle = true;
		PSM_CHECK(Flush::AskFlush(q) == FlushAnswer::Commit);
	}
}
PSM_TEST(flush_when_the_gpu_has_run_dry) {
	Flush::FlushDry dry;
	uint64_t        backlog = 1;
	uint32_t        asked   = 0;
	const auto      gpu     = [&] { asked++; return backlog; };
	for (int i = 0; i < 1000; i++) PSM_CHECK(!dry.BeforeDraw(7, 0, gpu)); // off
	PSM_EQ(asked, 0u);
	for (int i = 0; i < 400; i++) PSM_CHECK(!dry.BeforeDraw(8, 300, gpu)); // it has work
	PSM_CHECK(asked > 0 && asked < 10);
	backlog      = 0;
	int  waited  = 0;
	while (!dry.BeforeDraw(8, 300, gpu)) waited++;
	PSM_CHECK(waited < 16);
	// Committed: the next ones count again.
	int draws = 0;
	while (!dry.BeforeDraw(9, 300, gpu)) draws++;
	PSM_CHECK(draws >= 300 && draws < 316);
}
PSM_TEST(flush_word_is_a_number_or_turns_of_several) {
	PSM_EQ(Flush::FlushWord(nullptr).At(900), int64_t {0});
	PSM_EQ(Flush::FlushWord("").At(900), int64_t {0});
	PSM_EQ(Flush::FlushWord("3").At(0), int64_t {3});
	PSM_EQ(Flush::FlushWord("3").At(900), int64_t {3});
	const Flush::FlushWord turns("0,3,12");
	PSM_EQ(turns.At(199), int64_t {0});
	PSM_EQ(turns.At(200), int64_t {3});
	PSM_EQ(turns.At(599), int64_t {12});
	PSM_EQ(turns.At(600), int64_t {0});
	PSM_EQ(Flush::FlushWord("1,2,3,4,5,6,7,8,9").count, 8u);
	PSM_EQ(Flush::FlushWord("4,").count, 1u);
}

PSM_TEST_MAIN()
