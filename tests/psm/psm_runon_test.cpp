// psm_runon.h and the flush rule it belongs to (psm_flush.h), on a model of the front end's command loop: the selection of a
// queue, the stopped ones that are tried again when something happens, the flushes of a slice and of the idle loop. No GPU.
#include "graphics/psm/psm_flush.h"
#include "graphics/psm/psm_runon.h"
#include "psm_test.h"

#include <algorithm>
#include <array>
#include <deque>
#include <map>
#include <string>
#include <vector>

using namespace Libs::Graphics::Psm;

namespace {

struct Op {
	enum Kind { Work, Write, Wait } kind = Work;
	int label = 0, value = 0;
};
struct Submission {
	std::string     name;
	std::vector<Op> ops;
	size_t          at      = 0;
	bool            stopped = false, fenced = false;
};

// Times in microseconds, about what they are: a try 2, work 5, a sleep of 100 that takes 150.
struct Loop {
	static constexpr int Queues = 4; // 0: the main one

	std::array<std::deque<Submission>, Queues> queues;
	std::map<int, int>                         labels;
	std::multimap<double, Op>                  gpu; // what the GPU (or the game) writes, when; Work: something finished
	int                                        commands = 0;
	bool                                       word     = false;
	double                                     now      = 0;
	int                                        sleeps = 0, long_sleeps = 0, tries = 0, went_on = 0;
	std::vector<std::string>                   done; // in the order they ended

	void Add(int queue, const char* name, std::vector<Op> ops, bool fenced = false) {
		queues[queue].push_back({name, std::move(ops), 0, false, fenced});
	}
	bool Run(double until) {
		while (now < until) {
			Deliver();
			if (commands > 0) {
				commands--, progress++, now += 2;
				continue;
			}
			bool any = false;
			int  id  = -1;
			for (int i = 0; i < Queues && id < 0; i++) {
				const int candidate = (next + i) % Queues;
				any |= !queues[candidate].empty();
				id = CanRun(State(candidate)) ? candidate : -1;
			}
			if (!any) {
				return true;
			}
			if (id < 0 && held) {
				Flush(); // the idle loop
				if (!went_on_last && sleeps_before == sleeps) now += 2;
				sleeps_before = sleeps;
				continue;
			}
			if (id < 0) {
				long_sleeps++;
				const auto soon = gpu.upper_bound(now);
				now             = soon != gpu.end() && soon->first < now + 1000 ? soon->first : now + 1000;
				Again();
				continue;
			}
			next   = (id + 1) % Queues;
			auto s = std::move(queues[id].front());
			queues[id].pop_front();
			const auto before = s.at;
			Slice(s);
			const bool complete = s.at == s.ops.size();
			if (s.at != before) {
				progress++;
				Flush(); // the end of a slice that got somewhere
			}
			if (complete) {
				done.push_back(s.name);
				Again();
			} else {
				s.stopped = true;
				queues[id].push_front(std::move(s));
			}
		}
		return false;
	}

private:
	int      next = 0, sleeps_before = 0;
	bool     held = false, went_on_last = false;
	uint64_t activity = 0, held_activity = 0, progress = 0;
	RunOn    run_on;

	QueueState State(int id) const {
		const auto& q = queues[id];
		return {!q.empty(), !q.empty() && q.front().stopped, !q.empty() && q.front().fenced};
	}
	bool Any() const {
		for (int i = 0; i < Queues; i++) {
			if (CanRun(State(i))) return true;
		}
		return commands > 0;
	}
	void Again() {
		for (auto& q: queues) {
			if (!q.empty()) q.front().stopped = false;
		}
	}
	void Deliver() {
		while (!gpu.empty() && gpu.begin()->first <= now) {
			const auto op = gpu.begin()->second;
			gpu.erase(gpu.begin());
			if (op.kind == Op::Write) {
				labels[op.label] = op.value;
				for (auto& q: queues) {
					if (!q.empty()) q.front().fenced = false;
				}
			}
			Again();
		}
	}
	void Slice(Submission& s) {
		tries++, now += 2;
		for (; s.at < s.ops.size(); s.at++) {
			const auto& op = s.ops[s.at];
			switch (op.kind) {
				case Op::Work: activity++, now += 5; break;
				case Op::Write: labels[op.label] = op.value; break;
				case Op::Wait:
					if (labels[op.label] < op.value) {
						Flush(); // what it waits for may be in the recording
						return;
					}
			}
		}
	}
	void Flush() {
		FlushQuestion q;
		q.pass    = true; // a pass is open and the GPU has enough to do: the recording is held back
		q.backlog = 3;
		q.idle    = held && activity == held_activity;
		switch (AskFlush(q)) {
			case FlushAnswer::Hold: held = true, held_activity = activity; return;
			case FlushAnswer::Commit: held = false; return;
			case FlushAnswer::Wait: break;
		}
		went_on_last = word && run_on.GoesOn(Any(), progress);
		if (went_on_last) {
			went_on++;
		} else {
			sleeps++, now += 150;
		}
	}
};

std::vector<Op> Ops(std::initializer_list<Op> ops) { return ops; }
constexpr Op W {Op::Work};
Op Write(int label, int value) { return {Op::Write, label, value}; }
Op Wait(int label, int value) { return {Op::Wait, label, value}; }

std::vector<std::string> Of(const std::vector<std::string>& done, char queue) {
	std::vector<std::string> out;
	for (const auto& name: done) {
		if (name[0] == queue) out.push_back(name);
	}
	return out;
}

// A frame of such a game: the main queue writes its progress at every step, each side queue waits for some of the steps and
// the main queue for a side queue once.
void Frame(Loop& l) {
	for (int i = 1; i <= 60; i++) {
		l.Add(0, ("m" + std::to_string(i)).c_str(), i == 40 ? Ops({Wait(1, 2), W, Write(0, i)}) : Ops({W, Write(0, i)}));
	}
	for (int i = 1; i <= 4; i++) l.Add(1, ("a" + std::to_string(i)).c_str(), Ops({Wait(0, i * 15), W, Write(1, i)}));
	for (int i = 1; i <= 3; i++) l.Add(2, ("b" + std::to_string(i)).c_str(), Ops({Wait(0, i * 20), W, Write(2, i)}));
	l.Add(3, "c1", Ops({Wait(2, 3), W}));
}

} // namespace

PSM_TEST(a_stopped_side_queue_does_not_hold_the_main_one_up) {
	Loop before, after;
	after.word = true;
	Frame(before);
	Frame(after);
	PSM_CHECK(before.Run(1e6) && after.Run(1e6));
	PSM_CHECK(before.sleeps > 40); // as it was: a sleep for about every step
	PSM_EQ(after.sleeps, 0);
	PSM_CHECK(after.went_on > 0 && after.now < before.now / 4);
	PSM_EQ(after.long_sleeps, 0);
}

PSM_TEST(every_queue_keeps_its_order) {
	Loop before, after;
	after.word = true;
	Frame(before);
	Frame(after);
	PSM_CHECK(before.Run(1e6) && after.Run(1e6));
	PSM_CHECK(before.done.size() == 68 && after.done.size() == 68);
	for (const char queue: {'m', 'a', 'b', 'c'}) {
		const auto mine = Of(after.done, queue);
		PSM_CHECK(mine == Of(before.done, queue));
		for (size_t i = 0; i < mine.size(); i++) PSM_CHECK(mine[i] == queue + std::to_string(i + 1));
	}
	// What waits comes after what it waits for.
	const auto at = [&](const char* name) { return std::find(after.done.begin(), after.done.end(), name) - after.done.begin(); };
	PSM_CHECK(at("a1") > at("m15") && at("a4") > at("m60") && at("b2") > at("m40") && at("m40") > at("a2") && at("c1") > at("b3"));
}

PSM_TEST(a_stopped_main_queue_does_not_hold_a_side_one_up) {
	Loop before, after;
	after.word = true;
	for (auto* l: {&before, &after}) {
		l->Add(0, "m1", Ops({W, Wait(1, 20), W}));
		for (int i = 1; i <= 20; i++) l->Add(1, "a", Ops({W, Write(1, i)}));
		l->Add(2, "b1", Ops({Wait(1, 19), W}));
		PSM_CHECK(l->Run(1e6));
		PSM_CHECK(l->done[l->done.size() - 1] == "m1" || l->done[l->done.size() - 1] == "b1");
	}
	PSM_CHECK(before.sleeps > 10);
	PSM_EQ(after.sleeps, 0);
}

// Nothing can go on until the GPU (or a thread of the game's) has written: the sleep is right, with the word as without.
PSM_TEST(when_every_queue_is_stopped_it_sleeps) {
	for (const bool word: {false, true}) {
		Loop l;
		l.word = word;
		l.Add(0, "m1", Ops({W, Wait(5, 1), W}));
		l.Add(1, "a1", Ops({Wait(5, 1)}));
		l.Add(2, "b1", Ops({Wait(5, 1)}));
		l.gpu.emplace(6000.0, Op {Op::Write, 5, 1});
		PSM_CHECK(l.Run(1e6));
		PSM_CHECK(l.now < 6400);
		PSM_CHECK(l.sleeps + l.long_sleeps * 6 >= 30); // asleep nearly all of the time
		PSM_CHECK(l.tries <= 3 + 3 + 3 * (l.long_sleeps + 1));
	}
}

// The main queue must not start yet (the frame before it is not through): that is no work either.
PSM_TEST(a_fenced_queue_cannot_go_on) {
	PSM_CHECK(!CanRun({}) && CanRun({.waiting = true}) && !CanRun({.waiting = true, .stopped = true}) &&
	          !CanRun({.waiting = true, .fenced = true}) && !CanRun({.waiting = false, .stopped = true}));
	Loop l;
	l.word = true;
	l.Add(1, "a1", Ops({W, Wait(0, 1), W}));
	l.Add(0, "m1", Ops({W, Write(0, 1)}), true);
	l.gpu.emplace(3000.0, Op {Op::Write, 9, 1});
	PSM_CHECK(l.Run(1e6));
	PSM_CHECK(l.sleeps >= 15 && l.now < 3400 && l.tries < 12);
	PSM_CHECK((l.done == std::vector<std::string> {"m1", "a1"}));
}

// Things keep finishing on the GPU, none of them what anybody waits for: every time the queues are tried again and stop
// again. The thread must not go round and round: it sleeps nearly all of the time.
PSM_TEST(no_busy_rounds_when_nothing_gets_done) {
	for (const bool word: {false, true}) {
		Loop l;
		l.word = word;
		l.Add(0, "m1", Ops({W, Wait(5, 1)}));
		l.Add(1, "a1", Ops({Wait(5, 1)}));
		l.Add(2, "b1", Ops({Wait(5, 1)}));
		for (int i = 1; i <= 30000; i++) l.gpu.emplace(i * 2.0, Op {}); // (before all three have been tried once)
		PSM_CHECK(!l.Run(50000));
		PSM_CHECK(l.sleeps > 150);
		PSM_CHECK(l.tries < l.sleeps * static_cast<int>(RunOn::Most + 4));
		PSM_CHECK(l.sleeps * 150.0 > 0.6 * 50000);
	}
}

PSM_TEST(at_most_so_often_in_a_row) {
	RunOn r;
	PSM_CHECK(!r.GoesOn(false, 1)); // nothing can: it sleeps
	for (int round = 0; round < 3; round++) {
		for (uint32_t i = 0; i < RunOn::Most; i++) PSM_CHECK(r.GoesOn(true, 1));
		PSM_CHECK(!r.GoesOn(true, 1)); // something could, but nothing got done
	}
	for (uint32_t i = 0; i < 100; i++) PSM_CHECK(r.GoesOn(true, 2 + i)); // something got done each time
	for (uint32_t i = 1; i < RunOn::Most; i++) PSM_CHECK(r.GoesOn(true, 101));
	PSM_CHECK(!r.GoesOn(true, 101));
	PSM_CHECK(r.GoesOn(true, 101) && !r.GoesOn(false, 101)); // a sleep starts it anew
	for (uint32_t i = 0; i < RunOn::Most; i++) PSM_CHECK(r.GoesOn(true, 101));
	PSM_CHECK(!r.GoesOn(true, 101));
}

// Another thread's command (a label of a finished command buffer) is work.
PSM_TEST(a_command_of_another_thread_is_not_slept_over) {
	Loop l;
	l.word = true;
	l.Add(0, "m1", Ops({W, Wait(5, 1), W}));
	l.Add(1, "a1", Ops({Wait(5, 1)}));
	l.commands = 3;
	l.gpu.emplace(400.0, Op {Op::Write, 5, 1});
	PSM_CHECK(l.Run(1e6));
	PSM_CHECK(l.now < 800 && l.commands == 0);
}

PSM_TEST_MAIN()
