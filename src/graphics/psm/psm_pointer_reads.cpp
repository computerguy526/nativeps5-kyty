// psm: CPU reads while the GPU stores through guest pointers (psm_pointer_reads.h).

#include "graphics/psm/psm_pointer_reads.h"

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_read_watch.h"
#include "graphics/psm/psm_sync.h"

#include <mutex>
#include <vector>
#include <cstring>
#include <cstdio>
#include <atomic>

namespace Libs::Graphics::Psm {

namespace {

constexpr uint64_t MaxRead = 256; // a record, a count, a predicate

PointerReads& Reads() {
	static auto* reads = new PointerReads; // recording thread
	return *reads;
}

bool Learning() noexcept {
	static const bool on = EnvBool("NPS5_PSM_PTR_LEARN", false);
	return on;
}

uint64_t Digest(uint64_t address, uint64_t size) {
	uint8_t bytes[MaxRead] {};
	(void)Memory::Read(address, bytes, size);
	uint64_t h = 0xcbf29ce484222325ull;
	for (uint64_t i = 0; i < size; i++) {
		h = (h ^ bytes[i]) * 0x100000001b3ull;
	}
	return h;
}

// The newest uncompleted tick that stores through guest pointers, 0: none.
uint64_t StoreTick() noexcept {
	return Memory::GpuWriteTickAny(0, 0);
}

} // namespace

bool PointerStoresPending() noexcept {
	return Learning() && StoreTick() != 0;
}

bool PointerMayWrite(uint64_t address) noexcept {
	return PointerStoresPending() && Reads().WouldWait(address);
}

void BeforeCpRead(uint64_t address, uint64_t size) {
	if (!Learning() || address == 0 || size == 0 || size > MaxRead) {
		return;
	}
	auto& reads = Reads();
	if (reads.HasEarly()) {
		reads.Check(Sync::KnownGpuTick(), Digest);
	}
	if (StoreTick() == 0) {
		return;
	}
	(void)Sync::OnCpuRead(address, size); // what is known to write it comes first
	const auto tick = StoreTick();
	if (tick == 0) {
		return;
	}
	const auto before = Digest(address, size);
	if (!reads.Ask(address, static_cast<uint32_t>(size), before, tick,
	               GetCounters().presents.load(std::memory_order_relaxed))) {
		return;
	}
	Sync::Wait(tick, Sync::WaitReason::CpuRead);
	reads.Waited(address, before, Digest(address, size));
	static uint64_t logged = 0;
	const auto&     stats  = reads.GetStats();
	if (stats.waits <= 8 || stats.waits >= logged + 1000) {
		logged = stats.waits;
		PSM_LOG("pointer reads: 0x%llx+%llu waited; %llu waits (%llu changed), %llu early (%llu were stale), "
		        "%llu let go",
		        static_cast<unsigned long long>(address), static_cast<unsigned long long>(size),
		        static_cast<unsigned long long>(stats.waits), static_cast<unsigned long long>(stats.changed),
		        static_cast<unsigned long long>(stats.early), static_cast<unsigned long long>(stats.missed),
		        static_cast<unsigned long long>(stats.forgotten));
	}
}

// --- NPS5_PSM_READ_WATCH (psm_read_watch.h) --------------------------------------------------------------------

namespace {
bool ReadWatchOn() noexcept {
	static const bool on = [] {
		const bool value = EnvBool("NPS5_PSM_READ_WATCH", false);
		if (value) {
			PSM_LOG("read watch: the command processor's CPU reads are compared again once the GPU caught up "
			        "(NPS5_PSM_READ_WATCH=1)");
		}
		return value;
	}();
	return on;
}
std::mutex g_watch_mutex;
ReadWatch& Watch() {
	static auto* watch = new ReadWatch;
	return *watch;
}
void Words(char* out, size_t cap, const uint8_t* bytes, uint32_t size) {
	size_t at = 0;
	out[0]    = 0;
	for (uint32_t i = 0; i + 4u <= size && at + 12u < cap; i += 4u) {
		uint32_t word = 0;
		std::memcpy(&word, bytes + i, 4);
		at += static_cast<size_t>(std::snprintf(out + at, cap - at, "%s%x", i == 0 ? "" : " ", word));
	}
}
void LogEarly(const ReadWatch::Early& e, uint64_t count) {
	char read[128], now[128];
	Words(read, sizeof(read), e.read.bytes.data(), e.read.size);
	Words(now, sizeof(now), e.now.data(), e.read.size);
	PSM_LOG("read watch: 0x%llx+%u read [%s] at tick %llu (frame %llu); with the GPU at %llu the bytes are [%s]%s",
	        static_cast<unsigned long long>(e.read.address), e.read.size, read,
	        static_cast<unsigned long long>(e.read.tick), static_cast<unsigned long long>(e.read.frame),
	        static_cast<unsigned long long>(e.done), now, count > 1 ? " (again)" : "");
}
} // namespace

void AfterCpRead(uint64_t address, const void* bytes, uint64_t size) {
	if (!ReadWatchOn()) [[likely]] {
		return;
	}
	const auto                    done = Sync::KnownGpuTick();
	std::vector<ReadWatch::Early> early;
	ReadWatch::Stats              stats;
	{
		std::lock_guard lock(g_watch_mutex);
		auto&           watch = Watch();
		if (watch.Due(done)) {
			watch.Check(done, [](uint64_t a, uint8_t* out, uint32_t n) { return Memory::Read(a, out, n); }, &early);
		}
		watch.Note(address, bytes, size, Sync::CurrentTick(), GetCounters().presents.load(std::memory_order_relaxed));
		stats = watch.GetStats();
	}
	static std::atomic<uint64_t> logged {0};
	for (const auto& e: early) {
		if (logged.fetch_add(1, std::memory_order_relaxed) < 48) {
			LogEarly(e, 1);
		}
	}
	static std::atomic<uint64_t> next {100000};
	if (auto at = next.load(std::memory_order_relaxed); stats.reads >= at && next.compare_exchange_strong(at, at * 2u)) {
		LogReadWatch("so far");
	}
}

void LogReadWatch(const char* when) {
	if (!ReadWatchOn()) {
		return;
	}
	std::vector<std::pair<uint64_t, ReadWatch::Site>> sites;
	ReadWatch::Stats                                  stats;
	size_t                                            pending = 0;
	{
		std::lock_guard lock(g_watch_mutex);
		auto&           watch = Watch();
		// What can be checked now (the tick that failed counts as run: its work is over).
		watch.Check(Sync::KnownGpuTick(), [](uint64_t a, uint8_t* out, uint32_t n) { return Memory::Read(a, out, n); });
		sites   = watch.Sites(12);
		stats   = watch.GetStats();
		pending = watch.Pending();
	}
	PSM_LOG("read watch %s: %llu reads, %llu compared, %llu were early, %llu not watched, %zu not yet compared",
	        when, static_cast<unsigned long long>(stats.reads), static_cast<unsigned long long>(stats.checked),
	        static_cast<unsigned long long>(stats.early), static_cast<unsigned long long>(stats.unwatched), pending);
	for (const auto& [address, site]: sites) {
		PSM_LOG("read watch:   %llu early reads of 0x%llx; the last:", static_cast<unsigned long long>(site.count),
		        static_cast<unsigned long long>(address));
		LogEarly(site.last, site.count);
	}
}

} // namespace Libs::Graphics::Psm
