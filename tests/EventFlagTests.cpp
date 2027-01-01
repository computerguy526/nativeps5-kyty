// Kernel event flags (kernel/eventFlag.cpp): wait modes and clear patterns, timeouts, cancel and
// delete, and a waiter that arrives while a Cancel is still draining (it used to hang the flag).

#include "common/gthreadStats.h"
#include "kernel/eventFlag.h"
#include "kernel/pthread.h"
#include "libs/errno.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace Libs::Posix {
KYTY_SYSV_ABI int* GetErrorAddr() {
	static thread_local int error = 0;
	return &error;
}
} // namespace Libs::Posix

namespace {

namespace Evf = Libs::LibKernel::EventFlag;
using Libs::LibKernel::KERNEL_ERROR_EACCES;
using Libs::LibKernel::KERNEL_ERROR_EBUSY;
using Libs::LibKernel::KERNEL_ERROR_ECANCELED;
using Libs::LibKernel::KERNEL_ERROR_ETIMEDOUT;

constexpr int      OK       = 0;
constexpr uint32_t kAnd     = 0x01;
constexpr uint32_t kOr      = 0x02;
constexpr uint32_t kClrAll  = 0x10;
constexpr uint32_t kClrBits = 0x20;

void Check(bool value, const char* text) {
	if (!value) {
		std::fprintf(stderr, "EventFlagTests: failed: %s\n", text);
		std::fflush(stderr);
		std::abort();
	}
}

Evf::KernelEventFlag Create(uint64_t init, uint32_t attr = 0x20 /* multi-waiter */) {
	Evf::KernelEventFlag ef = nullptr;
	Check(Evf::KernelCreateEventFlag(&ef, "test", attr, init, nullptr) == OK, "create");
	return ef;
}

void TestModesAndClear() {
	auto     ef     = Create(0x6);
	uint64_t result = 0;
	Check(Evf::KernelPollEventFlag(ef, 0x7, kAnd, &result) == KERNEL_ERROR_EBUSY, "AND needs every bit");
	Check(Evf::KernelPollEventFlag(ef, 0x3, kOr, &result) == OK && result == 0x6, "OR needs one bit; result is the pattern");
	Check(Evf::KernelPollEventFlag(ef, 0x6, kAnd | kClrBits, &result) == OK && result == 0x6, "AND + clear bits");
	Check(Evf::KernelPollEventFlag(ef, 0x6, kOr, &result) == KERNEL_ERROR_EBUSY, "bits were cleared");
	Check(Evf::KernelSetEventFlag(ef, 0xf1) == OK, "set");
	Check(Evf::KernelPollEventFlag(ef, 0x1, kAnd | kClrBits, &result) == OK && result == 0xf1, "clear bits leaves the rest");
	Check(Evf::KernelPollEventFlag(ef, 0xf0, kAnd | kClrAll, &result) == OK && result == 0xf0, "clear all");
	Check(Evf::KernelPollEventFlag(ef, 0x1, kOr, &result) == KERNEL_ERROR_EBUSY, "nothing left");
	Check(Evf::KernelSetEventFlag(ef, 0xff) == OK && Evf::KernelClearEventFlag(ef, 0x0f) == OK, "clear is AND with the pattern");
	Check(Evf::KernelPollEventFlag(ef, 0xf0, kAnd, &result) == KERNEL_ERROR_EBUSY, "the other bits are gone");
	Check(Evf::KernelPollEventFlag(ef, 0x0f, kAnd, &result) == OK && result == 0x0f, "the pattern's bits stay");
	Check(Evf::KernelDeleteEventFlag(ef) == OK, "delete");
}

void TestWaitWakesOnSetOnly() {
	auto              ef = Create(0);
	std::atomic<int>  state {0};
	std::atomic<int>  ret {-1};
	uint64_t          result = 0;
	std::thread       waiter([&] {
        state = 1;
        ret   = Evf::KernelWaitEventFlag(ef, 0x3, kAnd | kClrAll, &result, nullptr);
        state = 2;
    });
	while (state.load() != 1) {
		std::this_thread::yield();
	}
	std::this_thread::sleep_for(std::chrono::milliseconds(30));
	Check(Evf::KernelSetEventFlag(ef, 0x1) == OK, "set one of two bits");
	std::this_thread::sleep_for(std::chrono::milliseconds(50));
	Check(state.load() == 1, "an AND waiter does not wake on half its pattern");
	Check(Evf::KernelSetEventFlag(ef, 0x2) == OK, "set the other bit");
	waiter.join();
	Check(ret.load() == OK && result == 0x3, "woke with the full pattern");
	uint64_t after = 0;
	Check(Evf::KernelPollEventFlag(ef, 0x3, kOr, &after) == KERNEL_ERROR_EBUSY, "waiter cleared the flag on wake");
	Check(Evf::KernelDeleteEventFlag(ef) == OK, "delete");
}

void TestTimeout() {
	auto                              ef      = Create(0);
	Libs::LibKernel::KernelUseconds   timeout = 40000;
	uint64_t                          result  = 5;
	const auto                        begin   = std::chrono::steady_clock::now();
	Check(Evf::KernelWaitEventFlag(ef, 0x1, kOr, &result, &timeout) == KERNEL_ERROR_ETIMEDOUT, "times out");
	const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - begin).count();
	Check(ms >= 38, "not before the timeout");
	Check(Evf::KernelDeleteEventFlag(ef) == OK, "delete");
}

void TestCancelAndDelete() {
	auto             ef = Create(0);
	std::atomic<int> ret[2] = {-1, -1};
	std::vector<std::thread> waiters;
	for (int i = 0; i < 2; i++) {
		waiters.emplace_back([&, i] { ret[i] = Evf::KernelWaitEventFlag(ef, 0x8, kOr, nullptr, nullptr); });
	}
	std::this_thread::sleep_for(std::chrono::milliseconds(80));
	int count = 0;
	Check(Evf::KernelCancelEventFlag(ef, 0x4, &count) == OK && count == 2, "cancel reports two waiters");
	for (auto& t: waiters) {
		t.join();
	}
	Check(ret[0] == KERNEL_ERROR_ECANCELED && ret[1] == KERNEL_ERROR_ECANCELED, "cancel wakes with ECANCELED");
	uint64_t result = 0;
	Check(Evf::KernelPollEventFlag(ef, 0x4, kAnd, &result) == OK, "cancel sets the pattern");
	std::atomic<int> deleted {-1};
	std::thread      waiter([&] { deleted = Evf::KernelWaitEventFlag(ef, 0x80, kOr, nullptr, nullptr); });
	std::this_thread::sleep_for(std::chrono::milliseconds(50));
	Check(Evf::KernelDeleteEventFlag(ef) == OK, "delete with a waiter");
	waiter.join();
	Check(deleted.load() == KERNEL_ERROR_EACCES, "delete wakes with EACCES");
}

// A waiter that enters while Cancel is draining used to queue after the SignalAll: the drain never
// saw the waiter count reach zero, and Cancel and every Set spun for ever. Waiter C re-enters the
// wait the moment each cancel wakes it, which lands in the drain window.
void TestWaiterDuringCancelDrain() {
	auto              ef = Create(0);
	std::atomic<bool> stop {false};
	std::atomic<bool> finished {false};
	std::atomic<int>  cancels {0};
	std::thread       watchdog([&] {
        for (int i = 0; i < 400 && !finished.load(); i++) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (!finished.load()) {
            std::fprintf(stderr, "EventFlagTests: failed: Cancel hung with a waiter that arrived while it drained (after %d cancels)\n", cancels.load());
            std::fflush(stderr);
            std::abort();
        }
    });
	std::vector<std::thread> waiters;
	for (int i = 0; i < 24; i++) {
		waiters.emplace_back([&] {
			while (!stop.load()) {
				(void)Evf::KernelWaitEventFlag(ef, 0x100, kOr, nullptr, nullptr);
			}
		});
	}
	for (int i = 0; i < 20000; i++) {
		int count = 0;
		Check(Evf::KernelCancelEventFlag(ef, 0, &count) == OK, "cancel");
		cancels++;
	}
	stop = true;
	// Release the waiters that are parked: a cancel wakes every current waiter, the loop exits.
	for (int i = 0; i < 50; i++) {
		int count = 0;
		(void)Evf::KernelCancelEventFlag(ef, 0, &count);
		std::this_thread::sleep_for(std::chrono::milliseconds(2));
	}
	for (auto& t: waiters) {
		t.join();
	}
	finished = true;
	watchdog.join();
	Check(Evf::KernelDeleteEventFlag(ef) == OK, "delete");
}

} // namespace

int main() {
	TestModesAndClear();
	TestWaitWakesOnSetOnly();
	TestTimeout();
	TestCancelAndDelete();
	TestWaiterDuringCancelDrain();
	std::printf("EventFlagTests: all passed\n");
	return 0;
}
