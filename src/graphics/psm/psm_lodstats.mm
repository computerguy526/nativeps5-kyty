// psmetal: GET_LOD_STATS (psm_lodstats.h).

#include "graphics/psm/psm_lodstats.h"

#include "graphics/host_gpu/renderer/lodStats.h"
#include "graphics/psm/psm.h"
#include "graphics/psm/psm_device.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_sync.h"

#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>

namespace Libs::Graphics {

namespace Psm::LodStats {

namespace {

struct State {
	id<MTLBuffer> buffer = nil;
	CounterRing   ring;
	Repeats       repeats; // the thread of the priority operations
	uint64_t      reports = 0, missed = 0; // recording thread
};

// A draw since the last report was to count and did not.
std::atomic<bool> g_left_out {false};

State& S() {
	static auto* state = [] {
		auto* s   = new State; // never destroyed: the GPU uses it
		s->buffer = [Device() newBufferWithLength:CounterRing::Bytes
		                                 options:MTLResourceStorageModeShared |
		                                         MTLResourceHazardTrackingModeUntracked];
		s->buffer.label = @"psm mip statistics";
		Memory::AddResident(s->buffer, Memory::ResidencyClass::Static);
		s->ring.Init(s->buffer.contents);
		PSM_LOG("mip statistics: on (GET_LOD_STATS is answered)");
		return s;
	}();
	return *state;
}

} // namespace

bool Enabled() noexcept {
	static const bool enabled = [] {
		const char* mode = std::getenv("KYTY_LOD_STATS_MODE");
		return EnvBool("NPS5_PSM_LODSTATS", false) &&
		       (mode == nullptr || *mode == 0 || std::strcmp(mode, "gpu") == 0);
	}();
	return enabled;
}

bool Counting() noexcept {
	static const auto every = static_cast<uint32_t>(std::clamp<int64_t>(EnvInt("NPS5_PSM_LODSTATS_EVERY", 1), 1, 64));
	return CountsIn(GetCounters().presents.load(std::memory_order_relaxed), every);
}

void NoteLeftOut() noexcept {
	g_left_out.store(true, std::memory_order_relaxed);
}

bool Waits() noexcept {
	static const bool waits = EnvBool("NPS5_PSM_LODSTATS_WAIT", false) || EnvInt("NPS5_PSM_PIPE_WAIT_MS", 0) < 0;
	return waits;
}

bool CountClamped() noexcept {
	static const bool clamped = Format::ParseCountClamped(std::getenv("KYTY_LOD_STATS_COUNT"));
	return clamped;
}

uint64_t CounterAddress() {
	auto& s = S();
	return s.buffer.gpuAddress + uint64_t {s.ring.Current()} * CounterRing::SlotBytes;
}

} // namespace Psm::LodStats

// GET_LOD_STATS at this point of the stream. An empty one (no buffer, no reset) only asks.
void LodStatsCounter::Report(uint64_t destination, uint32_t size, uint32_t control) { Psm::LodReport(destination, size, control); }

void Psm::LodReport(uint64_t destination, uint32_t size, uint32_t control) {
	if (!LodStats::Enabled()) {
		static bool logged = false;
		if (!logged) {
			logged = true;
			PSM_LOG("mip statistics: GET_LOD_STATS is not answered (NPS5_PSM_LODSTATS=1 turns it on)");
		}
		return;
	}
	const bool writes = destination != 0 && size >= sizeof(uint32_t);
	const bool reset  = LodStats::Resets(control);
	if (!writes && !reset) {
		return;
	}
	auto&     s    = LodStats::S();
	const int slot = s.ring.Take();
	if (slot < 0) { // the game keeps what the last report said
		if (s.missed++ == 0) {
			PSM_LOG("mip statistics: a report left out, the GPU is %u reports behind",
			        LodStats::CounterRing::Slots - 1u);
		}
		return;
	}
	s.reports++;
	const bool part = LodStats::g_left_out.exchange(false, std::memory_order_relaxed);
	Sync::DeferPriorityOperation([ring = &s.ring, repeats = &s.repeats, slot, reset, writes, part, destination, size] {
		LodStats::Repeats::Report report;
		if (const auto* whole = part ? repeats->Next() : nullptr; whole != nullptr) {
			ring->Discard(static_cast<uint32_t>(slot), reset);
			report = *whole;
		} else {
			ring->Finish(static_cast<uint32_t>(slot), reset, report.data());
			if (!part) {
				repeats->Keep(report);
			}
		}
		if (writes) {
			(void)Memory::Write(destination, report.data(), std::min<uint64_t>(size, report.size()));
		}
	});
}

} // namespace Libs::Graphics
