#ifndef KYTY_GRAPHICS_PSM_LEAD_H_
#define KYTY_GRAPHICS_PSM_LEAD_H_

// NPS5_PSM_LEAD_MAX=<n> (diagnosis, default 0 = off; 1..64): after a flush the command processor waits for the GPU only
// when the open tick is more than n ticks ahead of the newest completed one, and then until it is n ahead. n = 1 is
// NPS5_PSM_SERIAL=1 (every committed tick completed); larger n let n-1 committed ticks run behind the CPU. Bounds how far
// the guest CPU (and our record-time steps) can run ahead of GPU work that still reads zero-copy guest memory.

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics::Psm {

inline constexpr uint64_t LeadMaxLimit = 64;

// The word's value: 0 (off) for unset, empty, non-numeric or <= 0; larger values are clamped to LeadMaxLimit.
[[nodiscard]] inline uint64_t ParseLeadMax(const char* text) noexcept {
	if (text == nullptr || *text == '\0') {
		return 0;
	}
	char*      end = nullptr;
	const long v   = std::strtol(text, &end, 10);
	if (end == text || v <= 0) {
		return 0;
	}
	return std::min<uint64_t>(static_cast<uint64_t>(v), LeadMaxLimit);
}

// open: the tick being recorded (Sync::CurrentTick), completed: the newest completed one (Sync::KnownGpuTick).
// Returns the tick to wait for, 0: no wait (off, or the lead is within the bound).
[[nodiscard]] constexpr uint64_t LeadWaitTick(uint64_t open, uint64_t completed, uint64_t max_lead) noexcept {
	if (max_lead == 0 || open <= max_lead || open - completed <= max_lead) {
		return 0;
	}
	return open - max_lead;
}

} // namespace Libs::Graphics::Psm

#endif // KYTY_GRAPHICS_PSM_LEAD_H_
