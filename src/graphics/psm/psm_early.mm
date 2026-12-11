// psm: whether the game writes over memory that the GPU has yet to read (psm_early.h).

#include "graphics/psm/psm_early.h"

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_sync.h"

#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#include <vector>

namespace Libs::Graphics::Psm::Early {

namespace {

struct State {
	std::mutex         mutex; // what is for the watch, and its counts
	std::vector<Read>  reads;
	std::vector<Write> writes;
	bool               anywhere = false;
	Watch::Counts      counts;
	uint64_t           frames = 0;
	std::atomic<bool>  on {false};
};
State& S() {
	static auto* state = new State; // never destroyed: its thread uses it
	return *state;
}

uint64_t Frame() {
	return GetCounters().presents.load(std::memory_order_relaxed);
}

// The recording thread.
void NoteRead(uint64_t address, uint64_t size) {
	static uint64_t count = 0;
	if (size < 16u || size > Largest || ++count % OneIn != 0) {
		return;
	}
	Read read;
	read.address = address;
	read.tick    = Sync::CurrentTick();
	read.frame   = Frame();
	read.size    = static_cast<uint32_t>(std::min<uint64_t>(size, Bytes));
	if (const auto tick = Memory::GpuWriteTick(address, read.size); tick != 0 && !Sync::IsFree(tick)) {
		return; // (what it reads is not there yet)
	}
	if (!Memory::Read(address, read.bytes, read.size)) {
		return;
	}
	auto&           s = S();
	std::lock_guard lock(s.mutex);
	if (s.reads.size() < Most) {
		s.reads.push_back(read);
	}
}
void NoteWrite(uint64_t address, uint64_t size) {
	auto&           s = S();
	std::lock_guard lock(s.mutex);
	s.writes.push_back({address, size});
}
void NoteWritesAnywhere() {
	auto&           s = S();
	std::lock_guard lock(s.mutex);
	s.anywhere = true;
}

void Run() {
	pthread_setname_np("psm early check");
	auto&              s = S();
	Watch              watch;
	std::vector<Read>  reads;
	std::vector<Write> writes;
	for (;;) {
		std::this_thread::sleep_for(std::chrono::microseconds(500));
		bool anywhere = false;
		{
			std::lock_guard lock(s.mutex);
			reads.swap(s.reads);
			writes.swap(s.writes);
			anywhere   = s.anywhere;
			s.anywhere = false;
		}
		for (const auto& read: reads) {
			watch.Add(read);
		}
		for (const auto& write: writes) {
			watch.GpuWrites(write);
		}
		if (anywhere) {
			watch.GpuWritesAnywhere();
		}
		reads.clear();
		writes.clear();
		watch.Look(Frame(), [](uint64_t tick) { return Sync::IsFree(tick); },
		           [](uint64_t address, void* out, uint64_t size) { return Memory::Read(address, out, size); });
		std::lock_guard lock(s.mutex);
		s.counts = watch.Get();
	}
}

Watch::Counts Counts() {
	auto&           s = S();
	std::lock_guard lock(s.mutex);
	return s.counts;
}

} // namespace

void Init() {
	if (!EnvBool("NPS5_PSM_EARLY_CHECK", false) || S().on.exchange(true)) {
		return;
	}
	Sync::AddMemoryHooks({NoteWrite, NoteWritesAnywhere, NoteRead});
	std::thread(Run).detach();
	PSM_LOG("early: NPS5_PSM_EARLY_CHECK, memory that the GPU has yet to read is watched");
}

void FrameEnd() {
	auto& s = S();
	if (!s.on.load(std::memory_order_relaxed) || ++s.frames % 300u != 0) {
		return;
	}
	const auto c = Counts();
	PSM_LOG("early: of %llu reads watched until the GPU was done, the game had WRITTEN OVER %llu (in their frame %llu, in the next %llu, later %llu; the last "
	        "0x%llx %08x -> %08x) | given up: the GPU writes there %llu, too many %llu",
	        static_cast<unsigned long long>(c.seen), static_cast<unsigned long long>(c.early), static_cast<unsigned long long>(c.age[0]),
	        static_cast<unsigned long long>(c.age[1]), static_cast<unsigned long long>(c.age[2]), static_cast<unsigned long long>(c.address), c.was, c.is,
	        static_cast<unsigned long long>(c.gpu), static_cast<unsigned long long>(c.dropped));
}

uint64_t CountEarly() noexcept {
	return Counts().early;
}
uint64_t CountSeen() noexcept {
	return Counts().seen;
}

} // namespace Libs::Graphics::Psm::Early
