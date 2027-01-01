// psm: a bindless heap that is checked again in the same tick with unchanged guest bytes is not read again
// (NPS5_PSM_BINDLESS_SAME_TICK, default 0). Pure: tests/psm/psm_bindless_sametick_test.cpp.
//
// BindlessTable::Update reads the T# of every key of a heap at every stage that uses the heap (wolvcp: Wolverine
// combat, ~2,200 bindless stages, ~36 ticks and ~1,000 keys a stage = ~2.3 M T# reads and compares a frame, BULK on).
// Inside one tick a key whose T# is the same is skipped anyway (no lookup); the read only finds T#s the guest changed
// between two stages of the tick. The page versions of the heap's span (Memory::Version: CPU stores trap, host and GPU
// buffer writes advance it) say the same without reading: when the version of the span, the key set and the tick are
// those of the last full check, and every key was resolved then, the update is a no-op and is left out. A new tick,
// a key added or forgotten, a key still pending (budget), a record-pointer heap (no one span) or a span not known: the
// heap is read as before. Stores through guest pointers (MarkGpuWrittenAnywhere) do not advance versions; they are
// only seen at the next tick (as an in-flight store already was: the bytes are read at record time).
//
// =2 (wolvcp: one GPU page fault in five =1 runs, none in the base runs; =1 trusts the CPU-write watch for memory the
// game writes all the time, which an alias mapping or a store the watch does not see would get past): the span's
// bytes are compared in place with a copy taken before the last full check (memcmp of ~32 KiB), so a skip happens
// exactly where every key's read would have found its word unchanged.
//
// The targets of a heap (keys whose texture the GPU writes) are kept as a list that changes only when a key's target
// does, instead of a walk over every key in every Prepare.
#ifndef KYTY_GRAPHICS_PSM_PSM_BINDLESS_SAMETICK_H_
#define KYTY_GRAPHICS_PSM_PSM_BINDLESS_SAMETICK_H_

#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics::Psm::BindlessSameTick {

// 0 off, 1 page versions (Memory::Version), 2 bytes compared with a copy (exact: the reads it leaves out would find the
// same words). Anything else: off.
[[nodiscard]] inline int ParseMode(const char* text) {
	if (text == nullptr) {
		return 0;
	}
	const long v = std::strtol(text, nullptr, 10);
	return v == 1 || v == 2 ? static_cast<int>(v) : 0;
}
[[nodiscard]] inline bool Enabled(const char* text) {
	return ParseMode(text) != 0;
}
// =2 copies at most this much of a heap's span (a sparse heap past it is read as before).
inline constexpr uint64_t MaxCopyBytes = 1u << 20u;

// What the last full check of a heap saw.
struct Seen {
	uint64_t tick    = 0; // 0: none (ticks start at 1)
	uint64_t version = 0; // of the span (0: not known: never skipped)
	uint64_t keys    = 0; // the heap's key-set epoch
	bool     all     = false; // every key was resolved
};

// Whether an update of the heap in `tick` may be left out. `version` 0: the span is not known.
[[nodiscard]] inline bool Skip(const Seen& seen, uint64_t tick, uint64_t version, uint64_t keys) {
	return seen.tick != 0 && seen.tick == tick && seen.version != 0 && seen.version == version && seen.keys == keys &&
	       seen.all;
}

// The guest span of a plain heap's keys [low, high] (bytes from the first T#); 0 when there is none.
[[nodiscard]] inline uint64_t SpanBytes(uint32_t low, uint32_t high, uint32_t stride) {
	return high < low ? 0 : uint64_t {high - low} * stride + 32u;
}

} // namespace Libs::Graphics::Psm::BindlessSameTick

#endif // KYTY_GRAPHICS_PSM_PSM_BINDLESS_SAMETICK_H_
