// The CP sequencer's thread (graphics/guest_gpu/command_processor/cpSequencer.h): its waits for a register snapshot, with
// KYTY_CP_SEQ_WAKE=<n> (it sleeps until n are free) and without (it spins), no GPU and no game. The process runs each
// setting in a process of its own (the words are read once):
//  - no wake-up is lost and the order is kept: a resolver that takes its time, or none at all, in random turns, with lockstep
//    answers in between;
//  - it stops while it sleeps, for a snapshot, for an answer and for a submission;
//  - --bench: what it costs (CPU time of the sequencer and the resolver) and how late it wakes.

#include "graphics/guest_gpu/command_processor/cpOps.h"
#include "graphics/guest_gpu/command_processor/cpSequencer.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <future>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <time.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#endif

// commandStream.cpp includes vulkan.hpp's dispatcher declarations; the tests never call Vulkan.
VULKAN_HPP_DEFAULT_DISPATCH_LOADER_DYNAMIC_STORAGE

namespace {
// What the sequencer's thread does with a submission.
std::function<bool(const Libs::Graphics::CpSeq::Intake&)> g_parse;
} // namespace

bool Libs::Graphics::CommandProcessor::SequenceSubmission(const CpSeq::Intake& intake) {
	return g_parse(intake);
}

namespace {

using namespace Libs::Graphics;
using namespace Libs::Graphics::CpSeq;
using Clock = std::chrono::steady_clock;

int g_failures = 0;

void Check(bool condition, const char* what) {
	if (!condition) {
		std::printf("FAILED: %s\n", what);
		++g_failures;
	}
}

// The sequencer never looks into the processor here.
CommandProcessor& NoProcessor() {
	static std::byte bytes[64] {};
	return reinterpret_cast<CommandProcessor&>(bytes);
}

double ThreadCpuMs() {
	timespec t {};
	clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
	return double(t.tv_sec) * 1e3 + double(t.tv_nsec) / 1e6;
}
double Ms(Clock::duration d) {
	return std::chrono::duration<double, std::milli>(d).count();
}
void SpinFor(std::chrono::nanoseconds time) {
	for (const auto end = Clock::now() + time; Clock::now() < end;) {
	}
}

// A test that hangs is a failure, not a wait for ever.
void Within(int seconds, const char* what, const std::function<void()>& run) {
	std::atomic<bool> done {false};
	std::thread       guard([&] {
        for (int i = 0; i < seconds * 100 && !done.load(); i++) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        if (!done.load()) {
            std::printf("FAILED: %s: still waiting after %d s\n", what, seconds);
            std::fflush(stdout);
            std::_Exit(EXIT_FAILURE);
        }
    });
	run();
	done.store(true);
	guard.join();
}

// The front and the resolver of a stream of ops, some with a snapshot, some answered (lockstep).
struct Stream {
	Sequencer                          sequencer {NoProcessor()};
	std::deque<uint64_t>               holders;     // the front's: ops that hold a snapshot
	uint64_t                           emitted = 0; // the front's
	std::atomic<uint64_t>              visible {0}; // ops the resolver may execute
	std::vector<std::atomic<uint32_t>> kinds;       // 0 nothing, 1 snapshot, 2 lockstep; by op
	uint64_t                           snapshots = 0;
	double                             front_cpu = 0, back_cpu = 0;

	explicit Stream(uint64_t ops): kinds(ops) {}
	void Emit(uint32_t kind) {
		kinds[emitted].store(kind, std::memory_order_relaxed);
		emitted++;
		visible.store(emitted, std::memory_order_release);
	}
	// As CommandProcessor::TakeSnapshot.
	bool Draw() {
		auto& ring = sequencer.Snapshots();
		if (!sequencer.AwaitSnapshot(holders)) {
			return false;
		}
		holders.push_back(emitted);
		if (holders.size() > 2u * ring.Capacity()) {
			(void)sequencer.FreedBy(holders);
		}
		ring.Entry(ring.Acquire()).context.SetPsInControl(static_cast<uint32_t>(snapshots++));
		Emit(1);
		return true;
	}
	// `pause(op)`: what an op takes.
	void Resolve(uint64_t ops, const std::function<void(uint64_t)>& pause, bool& ordered) {
		const auto begin = ThreadCpuMs();
		uint64_t   taken = 0;
		for (uint64_t op = 0; op < ops; op++) {
			while (visible.load(std::memory_order_acquire) <= op) {
				std::this_thread::yield();
			}
			pause(op);
			const auto kind = kinds[op].load(std::memory_order_relaxed);
			if (kind == 1) {
				auto& ring = sequencer.Snapshots();
				ordered    = ordered && ring.Entry(static_cast<uint32_t>(taken % ring.Capacity())).context.GetShaderRegisters().ps_in_control == static_cast<uint32_t>(taken);
				taken++;
				ring.Release();
			} else if (kind == 2) {
				sequencer.Answer(op, op * 3u + 1u);
			}
			sequencer.NoteExecuted(op + 1u);
		}
		back_cpu = ThreadCpuMs() - begin;
	}
};

void TestNoLostWakeUp() {
	constexpr uint64_t Ops = 60000;
	for (uint32_t seed = 1; seed <= 6; seed++) {
		Within(60, "a stream of ops", [&] {
			Stream       s(Ops);
			bool         ordered = true, answered = true, went = true;
			std::mt19937 front(seed), back(seed * 77u);
			std::thread  resolver([&] {
                s.Resolve(Ops, [&](uint64_t) {
                    const auto what = back() % 2000u;
                    if (what == 0) std::this_thread::sleep_for(std::chrono::microseconds(back() % 500u));
                    else if (what < 400) SpinFor(std::chrono::nanoseconds(back() % 4000u));
                }, ordered);
            });
			while (s.emitted < Ops && went) {
				const auto what = front() % 1000u;
				if (what < 5) {
					const auto op = s.emitted;
					s.Emit(2);
					answered = answered && s.sequencer.AwaitAnswer(op) == op * 3u + 1u;
				} else if (what < 300) {
					s.Emit(0);
				} else if (what == 999) {
					std::this_thread::sleep_for(std::chrono::microseconds(front() % 300u));
				} else {
					went = s.Draw();
				}
			}
			resolver.join();
			Check(went && s.emitted == Ops, "every op was emitted");
			Check(ordered, "the snapshots came in order");
			Check(answered, "each lockstep op got its own answer");
		});
	}
}

// The resolver does nothing until the ring is full and the front sleeps, then runs an op at a time.
void TestOneAtATime() {
	Within(30, "one op at a time", [] {
		constexpr uint64_t Ops = 600;
		Stream             s(Ops);
		std::atomic<bool>  over {false};
		std::thread        front([&] {
            while (s.emitted < Ops && s.Draw()) {
            }
            over.store(true);
        });
		bool ordered = true;
		s.Resolve(Ops, [](uint64_t op) { std::this_thread::sleep_for(std::chrono::microseconds(op < 70 ? 1000 : 100)); }, ordered);
		front.join();
		Check(ordered && over.load() && s.emitted == Ops, "one op at a time: all of them, in order");
	});
}

void TestFreedBy() {
	Sequencer            sequencer {NoProcessor()};
	std::deque<uint64_t> ops {3, 5, 8, 13};
	Check(sequencer.FreedBy(ops) == 4 && sequencer.FreedBy(ops, 3) == 9 && sequencer.FreedBy(ops, 4) == 14, "what frees the n-th");
	Check(sequencer.FreedBy(ops, 5) == 4, "fewer than asked for: the oldest");
	sequencer.NoteExecuted(6);
	Check(sequencer.FreedBy(ops) == 9 && ops.size() == 2 && sequencer.FreedBy(ops, 2) == 14, "executed ones are dropped");
	sequencer.NoteExecuted(20);
	Check(sequencer.FreedBy(ops, 2) == 0 && ops.empty(), "none left");
	SnapshotRing ring(4);
	Check(ring.Free() == 4, "all free");
	(void)ring.Acquire();
	(void)ring.Acquire();
	Check(ring.Free() == 2, "two free");
	ring.Release();
	Check(ring.Free() == 3, "three free");
}

// The sequencer's own thread: stopped while it waits for a snapshot, an answer, a submission.
void TestStop() {
	for (const int where: {0, 1, 2}) {
		Within(20, "stopping", [&] {
			Stream             s(100000);
			std::promise<void> waits;
			std::atomic<int>   returned {-1};
			g_parse = [&](const Intake&) {
				waits.set_value();
				if (where == 0) {
					while (s.Draw()) { // nobody executes anything
					}
					returned.store(1);
					return false;
				}
				if (where == 1) {
					(void)s.sequencer.AwaitAnswer(7);
					returned.store(1);
					return false;
				}
				returned.store(1);
				return true;
			};
			s.sequencer.Start();
			s.sequencer.Admit({.sequence = 1});
			waits.get_future().wait();
			std::this_thread::sleep_for(std::chrono::milliseconds(30)); // (it has gone to sleep)
			const auto begin = Clock::now();
			s.sequencer.Stop();
			Check(Ms(Clock::now() - begin) < 200.0, "stopped at once");
			Check(returned.load() == 1, "the thread came back from its wait");
			g_parse = {};
		});
	}
}

#if defined(__APPLE__)
void RealTime(double period_ms, double computation_ms) {
	mach_timebase_info_data_t base {};
	mach_timebase_info(&base);
	const auto abs = [&](double ms) { return static_cast<uint32_t>(ms * 1e6 * base.denom / base.numer); };
	thread_time_constraint_policy_data_t policy {abs(period_ms), abs(computation_ms), abs(period_ms), 1};
	(void)thread_policy_set(mach_thread_self(), THREAD_TIME_CONSTRAINT_POLICY, reinterpret_cast<thread_policy_t>(&policy), THREAD_TIME_CONSTRAINT_POLICY_COUNT);
}
#endif

double At(std::vector<double> v, double q) {
	std::sort(v.begin(), v.end());
	return v.empty() ? 0.0 : v[std::min(v.size() - 1, size_t(q * double(v.size())))];
}

// Frames of 5,000 draws that take the resolver `us` each, front work of 0.6 us a draw; `load` busy threads beside them.
void Bench(double us, int load, bool real_time) {
	constexpr uint64_t Frames = 60, Draws = 5000;
	Stream             s(Frames * Draws);
	std::atomic<bool>  over {false};
	std::vector<std::thread> busy;
	for (int i = 0; i < load; i++) {
		busy.emplace_back([&] {
#if defined(__APPLE__)
			pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
			while (!over.load(std::memory_order_relaxed)) SpinFor(std::chrono::microseconds(200));
		});
	}
	double             front_cpu = 0, starved = 0;
	std::atomic<uint64_t> starts {0};
	std::thread        front([&] {
#if defined(__APPLE__)
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        if (real_time) RealTime(20, 8);
#endif
        const auto begin = ThreadCpuMs();
        while (s.emitted < Frames * Draws && s.Draw()) SpinFor(std::chrono::nanoseconds(600));
        front_cpu = ThreadCpuMs() - begin;
    });
	bool        ordered = true;
	double      back_cpu = 0;
	const auto  begin = Clock::now();
	std::thread back([&] {
#if defined(__APPLE__)
		pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
		RealTime(20, 16); // (as the command processor's thread is)
#endif
		const auto cpu = ThreadCpuMs();
		uint64_t   taken = 0;
		for (uint64_t op = 0; op < Frames * Draws; op++) {
			if (s.visible.load(std::memory_order_acquire) <= op) {
				const auto wait = Clock::now();
				while (s.visible.load(std::memory_order_acquire) <= op) {
				}
				if (op > 64) starved += Ms(Clock::now() - wait);
			}
			SpinFor(std::chrono::nanoseconds(int64_t(us * 1e3)));
			auto& ring = s.sequencer.Snapshots();
			ordered    = ordered && ring.Entry(uint32_t(taken++ % ring.Capacity())).context.GetShaderRegisters().ps_in_control == uint32_t(op);
			ring.Release();
			s.sequencer.NoteExecuted(op + 1u);
		}
		back_cpu = ThreadCpuMs() - cpu;
	});
	front.join();
	back.join();
	const double wall = Ms(Clock::now() - begin);
	over.store(true);
	for (auto& t: busy) t.join();
	Check(ordered, "bench: in order");
	std::printf("  %.1f us a draw, %2d busy threads, front %s: frame %.2f ms, front %.2f ms CPU a frame, resolver %.2f, resolver without work %.3f\n", us, load,
	            real_time ? "real-time " : "interactive", wall / Frames, front_cpu / Frames, back_cpu / Frames, starved / Frames);
}

// From the admission of a submission to its first packet (the thread sleeps between them in every setting).
void BenchAdmission(int load, bool real_time) {
	Sequencer           sequencer {NoProcessor()};
	std::atomic<bool>   over {false}, first {true};
	std::atomic<int64_t> seen {0};
	g_parse = [&](const Intake&) {
#if defined(__APPLE__)
		if (first.exchange(false) && real_time) RealTime(20, 8);
#endif
		seen.store(Clock::now().time_since_epoch().count(), std::memory_order_release);
		return true;
	};
	std::vector<std::thread> busy;
	for (int i = 0; i < load; i++) {
		busy.emplace_back([&] {
#if defined(__APPLE__)
			pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
			while (!over.load(std::memory_order_relaxed)) SpinFor(std::chrono::microseconds(200));
		});
	}
	sequencer.Start();
	std::vector<double> us;
	for (uint64_t i = 1; i <= 600; i++) {
		std::this_thread::sleep_for(std::chrono::microseconds(1500));
		seen.store(0);
		const auto begin = Clock::now();
		sequencer.Admit({.sequence = i});
		while (seen.load(std::memory_order_acquire) == 0) {
		}
		us.push_back(double(seen.load() - begin.time_since_epoch().count()) / 1e3);
	}
	over.store(true);
	for (auto& t: busy) t.join();
	sequencer.Stop();
	g_parse = {};
	us.erase(us.begin(), us.begin() + 20);
	std::printf("  admission to first packet, %2d busy threads, %s: median %.1f us, 95 %% %.1f, 99 %% %.1f\n", load, real_time ? "real-time " : "interactive",
	            At(us, 0.5), At(us, 0.95), At(us, 0.99));
}

int Run(bool bench) {
	if (bench) {
		const int cores = int(std::thread::hardware_concurrency());
		std::printf("KYTY_CP_SEQ_WAKE=%u, %u snapshots\n", SnapshotWake(), SnapshotCount());
		for (const bool real_time: {true, false}) {
			for (const int load: {0, cores}) {
				for (const double us: {3.0, 1.0}) Bench(us, load, real_time);
			}
		}
		for (const bool real_time: {true, false}) {
			for (const int load: {0, cores}) BenchAdmission(load, real_time);
		}
	} else {
		TestFreedBy();
		TestNoLostWakeUp();
		TestOneAtATime();
		TestStop();
	}
	if (g_failures != 0) {
		std::printf("cp sequencer wait tests (KYTY_CP_SEQ_WAKE=%u of %u): %d failure(s)\n", SnapshotWake(), SnapshotCount(), g_failures);
		return EXIT_FAILURE;
	}
	if (!bench) std::printf("cp sequencer wait tests (KYTY_CP_SEQ_WAKE=%u of %u) passed\n", SnapshotWake(), SnapshotCount());
	return EXIT_SUCCESS;
}

} // namespace

int main(int argc, char** argv) {
	if (argc > 1 && std::string(argv[1]) == "--bench") {
		return Run(true);
	}
	if (argc > 1 && std::string(argv[1]) == "--one") {
		return Run(false);
	}
	// Each setting in a process of its own.
	for (const char* words: {"", "KYTY_CP_SEQ_WAKE=1", "KYTY_CP_SEQ_WAKE=16", "KYTY_CP_SEQ_WAKE=64", "KYTY_CP_SEQ_WAKE=128 KYTY_CP_SEQ_SNAPSHOTS=512",
	                         "KYTY_CP_SEQ_WAKE=3 KYTY_CP_SEQ_SNAPSHOTS=4", "KYTY_CP_SEQ_WAKE=16 KYTY_HANDOFF_LEAN=1"}) {
		const std::string command = std::string(words) + (words[0] != 0 ? " \"" : "\"") + argv[0] + "\" --one";
		if (std::system(command.c_str()) != 0) {
			return EXIT_FAILURE;
		}
	}
	return EXIT_SUCCESS;
}
