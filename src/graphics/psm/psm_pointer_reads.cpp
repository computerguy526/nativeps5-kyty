// psm: CPU reads while the GPU stores through guest pointers (psm_pointer_reads.h).

#include "graphics/psm/psm_pointer_reads.h"

#include "graphics/psm/psm.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_sync.h"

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

} // namespace Libs::Graphics::Psm
