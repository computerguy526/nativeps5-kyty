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
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::Psm::StallSampleRun {

namespace {

std::atomic<uint64_t> g_last_frame {0};
std::mutex            g_mutex;
StallSample::Counts   g_counts;
std::atomic<bool>     g_started {false};
int                   g_mode = 1;
constexpr int         MaxFrames = 28;

uint64_t Now() {
	return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

struct Regs {
	uint64_t pc = 0, x[4] {};
	uint64_t chain[MaxFrames] {}; // mode 2: the return addresses, the innermost first
	int      frames = 0;
	bool     ok = false;
};

// Reads 16 bytes of this process without a fault when the address is bad (a frame pointer may hold anything).
bool ReadPair(uint64_t at, uint64_t out[2]) {
	if (at == 0 || (at & 7u) != 0) return false;
	vm_size_t got = 0;
	return vm_read_overwrite(mach_task_self(), static_cast<vm_address_t>(at), 16, reinterpret_cast<vm_address_t>(out), &got) ==
	           KERN_SUCCESS &&
	       got == 16;
}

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
		if (g_mode >= 2) {
			constexpr uint64_t mask = 0x00007fffffffffffull;
			r.chain[r.frames++]     = arm_thread_state64_get_lr(st) & mask;
			uint64_t fp             = arm_thread_state64_get_fp(st);
			uint64_t pair[2];
			while (r.frames < MaxFrames && ReadPair(fp, pair)) {
				if ((pair[1] & mask) == 0) break;
				r.chain[r.frames++] = pair[1] & mask;
				if (pair[0] <= fp) break; // the stack grows down: a caller's frame is above
				fp = pair[0];
			}
		}
	}
	thread_resume(t);
	return r;
}

std::string CodeNameSlow(uint64_t pc);
// Only the sampler thread asks: no lock.
const std::string& CodeName(uint64_t pc) {
	static auto* names = new std::unordered_map<uint64_t, std::string>;
	auto         it    = names->find(pc);
	if (it == names->end()) it = names->emplace(pc, CodeNameSlow(pc)).first;
	return it->second;
}
std::string CodeNameSlow(uint64_t pc) {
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
		bool         running;
		bool         first;
	};
	std::vector<Got> got;
	got.reserve(count); // before anything is stopped
	for (mach_msg_type_number_t i = 0; i < count; i++) {
		if (threads[i] == self) continue;
		thread_basic_info_data_t info {};
		mach_msg_type_number_t   n = THREAD_BASIC_INFO_COUNT;
		if (thread_info(threads[i], THREAD_BASIC_INFO, reinterpret_cast<thread_info_t>(&info), &n) != KERN_SUCCESS) continue;
		const bool running = info.run_state == TH_STATE_RUNNING;
		if (!running || g_mode >= 3) { // mode 3: only the frame's own threads, running or not
			if (g_mode < 2) continue;
			char name[64] = "";
			if (const pthread_t pt = pthread_from_mach_thread_np(threads[i]); pt != nullptr) (void)pthread_getname_np(pt, name, sizeof(name));
			if (!StallSample::StackThread(name, i == 0)) continue;
		}
		got.push_back({threads[i], Look(threads[i]), running, i == 0});
	}
	for (const auto& g: got) {
		if (!g.r.ok) continue;
		StallSample::Sample s;
		char                name[64] = "";
		if (const pthread_t pt = pthread_from_mach_thread_np(g.t); pt != nullptr) (void)pthread_getname_np(pt, name, sizeof(name));
		s.thread = name[0] != 0 ? name : (g.first ? "main" : "?");
		if (!g.running) s.thread += " (waiting)";
		s.code = CodeName(g.r.pc);
		if (g_mode >= 2) {
			std::vector<std::string> frames {s.code};
			for (int i = 0; i < g.r.frames; i++) frames.push_back(CodeName(g.r.chain[i]));
			s.code = StallSample::JoinStack(frames);
		}
		for (int i = 0; i < 4 && s.memory.empty(); i++) s.memory = describe != nullptr ? describe(g.r.x[i]) : std::string();
		const std::lock_guard lock(g_mutex);
		g_counts.Add(s);
	}
	for (mach_msg_type_number_t i = 0; i < count; i++) mach_port_deallocate(mach_task_self(), threads[i]);
	mach_port_deallocate(mach_task_self(), self);
	vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(threads), count * sizeof(thread_t));
}

} // namespace

void Start(uint64_t threshold_ms, std::string (*describe)(uint64_t), int mode) {
	if (threshold_ms == 0 || g_started.exchange(true)) return;
	g_mode = mode;
	std::thread([threshold_ms, describe] {
		pthread_setname_np("psm-stallsample");
		for (;;) {
			std::this_thread::sleep_for(std::chrono::milliseconds(g_mode >= 2 ? 2 : 4));
			if (StallSample::Overdue(Now(), g_last_frame.load(std::memory_order_relaxed), threshold_ms)) SampleOnce(describe);
		}
	}).detach();
}

void NoteFrame(uint64_t now_ns) noexcept {
	g_last_frame.store(now_ns, std::memory_order_relaxed);
}

std::string Take() {
	const std::lock_guard lock(g_mutex);
	return g_counts.Take(g_mode >= 2 ? 40 : 6);
}

} // namespace Libs::Graphics::Psm::StallSampleRun
