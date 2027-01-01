#ifndef KYTY_GRAPHICS_PSM_WRITELOG_H_
#define KYTY_GRAPHICS_PSM_WRITELOG_H_

// NPS5_PSM_WRITE_LOG=<lo>-<hi> (a diagnostic; guest addresses, hex): a line for everything of the renderer's that writes guest
// memory in there (psm_memory.mm LogGuestWrite): GPU work when it is recorded, labels and reports when they are written, the
// command stream's own writes; and for the game's mapping and unmapping there. And, for the first 64 times wherever it is, a
// range that the game unmaps while GPU work that writes it is still to come: on the console that is over by then, here it is
// a write that lands in whatever the game makes of the memory next. Stores through pointers have no address to log.
// Pure: tests/psm/psm_writelog_test.cpp.

#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics::Psm::WriteLog {

struct Range {
	uint64_t lo = 0, hi = 0; // [lo, hi); empty: off

	[[nodiscard]] constexpr bool On() const { return lo < hi; }
	[[nodiscard]] constexpr bool Hits(uint64_t address, uint64_t size) const {
		return On() && size != 0 && address < hi && (lo < address || lo - address < size);
	}
};

[[nodiscard]] inline Range Parse(const char* text) {
	if (text == nullptr || *text == 0) {
		return {};
	}
	char*          end = nullptr;
	const uint64_t lo  = std::strtoull(text, &end, 16);
	if (end == text || *end != '-') {
		return {};
	}
	const char*    second = end + 1;
	const uint64_t hi     = std::strtoull(second, &end, 16);
	return end == second || *end != 0 || lo >= hi ? Range {} : Range {lo, hi};
}

} // namespace Libs::Graphics::Psm::WriteLog

#endif // KYTY_GRAPHICS_PSM_WRITELOG_H_
