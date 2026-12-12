#include "graphics/psm/psm_stallsample_run.h"

#include "graphics/psm/psm_stallsample.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mutex>
#include <pthread.h>
#include <thread>
#include <time.h>
#include <vector>

namespace Libs::Graphics::Psm::StallSampleRun {

namespace {

std::atomic<uint64_t> g_last_frame {0};
std::mutex            g_mutex;
StallSample::Counts   g_counts;
std::atomic<bool>     g_started {false};

uint64_t Now() {
	return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

struct Regs {
	uint64_t pc = 0, x[4] {};
	bool     ok = false;
};

// The registers of a running thread. Nothing here may take a lock another thread could hold: the thread is stopped for the
// time (no allocation, no logging).
Regs Look(thread_act_t t) {
	Regs r;
	if (thread_suspend(t) != KERN_SUCCESS) return r;
	arm_thread_state64_t   st {};
	mach_msg_type_number_t n = ARM_THREAD_STATE64_COUNT;
	if (thread_get_state(t, ARM_THREAD_STATE64, reinterpret_cast<thread_state_t>(&st), &n) == KERN_SUCCESS) {
		r.ok = true;
		r.pc = arm_thread_state64_get_pc(st);
		for (int i = 0; i < 4; i++) r.x[i] = st.__x[i];
	}
	thread_resume(t);
	return r;
}

std::string CodeName(uint64_t pc) {
	Dl_info info {};
	if (dladdr(reinterpret_cast<void*>(pc), &info) != 0 && info.dli_sname != nullptr) {
		const char* image = info.dli_fname != nullptr ? info.dli_fname : "?";
		if (const char* slash = std::strrchr(image, '/')) image = slash + 1;
		char buf[256];
		std::snprintf(buf, sizeof(buf), "%s`%s+%llu", image, info.dli_sname,
		              static_cast<unsigned long long>(pc - reinterpret_cast<uint64_t>(info.dli_saddr)));
		return buf;
	}
	char buf[64];
	std::snprintf(buf, sizeof(buf), "pc 0x%llx", static_cast<unsigned long long>(pc));
	return buf;
}

void SampleOnce(std::string (*describe)(uint64_t)) {
	thread_act_array_t     threads = nullptr;
	mach_msg_type_number_t count   = 0;
	if (task_threads(mach_task_self(), &threads, &count) != KERN_SUCCESS) return;
	const thread_act_t self = mach_thread_self();
	struct Got {
		thread_act_t t;
		Regs         r;
	};
	std::vector<Got> got;
	got.reserve(count); // before anything is stopped
	for (mach_msg_type_number_t i = 0; i < count; i++) {
		if (threads[i] == self) continue;
		thread_basic_info_data_t info {};
		mach_msg_type_number_t   n = THREAD_BASIC_INFO_COUNT;
		if (thread_info(threads[i], THREAD_BASIC_INFO, reinterpret_cast<thread_info_t>(&info), &n) != KERN_SUCCESS ||
		    info.run_state != TH_STATE_RUNNING) {
			continue;
		}
		got.push_back({threads[i], Look(threads[i])});
	}
	for (const auto& g: got) {
		if (!g.r.ok) continue;
		StallSample::Sample s;
		char                name[64] = "";
		if (const pthread_t pt = pthread_from_mach_thread_np(g.t); pt != nullptr) (void)pthread_getname_np(pt, name, sizeof(name));
		s.thread = name[0] != 0 ? name : "?";
		s.code   = CodeName(g.r.pc);
		for (int i = 0; i < 4 && s.memory.empty(); i++) s.memory = describe != nullptr ? describe(g.r.x[i]) : std::string();
		const std::lock_guard lock(g_mutex);
		g_counts.Add(s);
	}
	for (mach_msg_type_number_t i = 0; i < count; i++) mach_port_deallocate(mach_task_self(), threads[i]);
	mach_port_deallocate(mach_task_self(), self);
	vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(threads), count * sizeof(thread_t));
}

} // namespace

void Start(uint64_t threshold_ms, std::string (*describe)(uint64_t)) {
	if (threshold_ms == 0 || g_started.exchange(true)) return;
	std::thread([threshold_ms, describe] {
		pthread_setname_np("psm-stallsample");
		for (;;) {
			std::this_thread::sleep_for(std::chrono::milliseconds(4));
			if (StallSample::Overdue(Now(), g_last_frame.load(std::memory_order_relaxed), threshold_ms)) SampleOnce(describe);
		}
	}).detach();
}

void NoteFrame(uint64_t now_ns) noexcept {
	g_last_frame.store(now_ns, std::memory_order_relaxed);
}

std::string Take() {
	const std::lock_guard lock(g_mutex);
	return g_counts.Take();
}

} // namespace Libs::Graphics::Psm::StallSampleRun
