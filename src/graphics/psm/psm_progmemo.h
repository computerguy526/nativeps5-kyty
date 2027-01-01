#ifndef KYTY_GRAPHICS_PSM_PROGMEMO_H_
#define KYTY_GRAPHICS_PSM_PROGMEMO_H_

// psm: the program-lookup memo (NPS5_PSM_PROG_MEMO; psm_program.cpp). A draw's program is found by its source key
// (stage, guest hash, user-data count, code size, the stage's static register state) and then by the permutation its
// resources ask for. The memo keeps, per thread, the last sources by the hash of that key, compared in full (never by
// hash alone), so a hit skips the program table's lock and its hash-map probe; the permutation is checked against the
// source's last one, outside the lock. A miss (or any doubt) takes the ordinary path.
//   NPS5_PSM_PROG_MEMO=1  memo; =2 shadow: memo AND the ordinary lookup, compared (`prog memo:` lines, wrong must be 0).
// No Metal in here: tests/psm/psm_progmemo_test.cpp.

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace Libs::Graphics::Psm::ProgMemo {

// Direct-mapped, N a power of two. Key needs ==; Value is copied.
template <typename Key, typename Value, size_t N>
class Table {
	static_assert((N & (N - 1)) == 0, "N: a power of two");

public:
	[[nodiscard]] const Value* Find(size_t hash, const Key& key) {
		auto& slot = slots_[hash & (N - 1)];
		if (slot.used && slot.hash == hash && slot.key == key) {
			hits_++;
			return &slot.value;
		}
		misses_++;
		return nullptr;
	}
	void Put(size_t hash, const Key& key, const Value& value) {
		auto& slot = slots_[hash & (N - 1)];
		if (slot.used && slot.hash == hash && slot.key == key) {
			slot.value = value;
			return;
		}
		evictions_ += slot.used ? 1 : 0;
		slot.used  = true;
		slot.hash  = hash;
		slot.key   = key;
		slot.value = value;
	}
	[[nodiscard]] uint64_t Hits() const { return hits_; }
	[[nodiscard]] uint64_t Misses() const { return misses_; }
	[[nodiscard]] uint64_t Evictions() const { return evictions_; }

private:
	struct Slot {
		bool   used = false;
		size_t hash = 0;
		Key    key {};
		Value  value {};
	};
	std::array<Slot, N> slots_ {};
	uint64_t            hits_ = 0, misses_ = 0, evictions_ = 0;
};

// A source's last bound permutation answers a lookup only if it is the one this draw asks for: the same push-data
// start for the draw's push cursor and the same specialization bytes. Anything else (the program changed) is a miss
// and takes the ordinary path, which binds the new one as the source's last.
template <typename Spec>
[[nodiscard]] inline bool LastFits(uint32_t last_push_start, uint32_t wanted_push_start, const Spec& last_spec, const Spec& wanted_spec) {
	return last_push_start == wanted_push_start && last_spec == wanted_spec;
}

// The shadow mode's tally, all threads.
struct Tally {
	std::atomic<uint64_t> compared {0}, wrong {0}, fast {0}, missed {0};
	// One comparison: `fast` is the memo's answer (null: it had none), `full` the ordinary lookup's; the push-data
	// cursors each left. Returns true when they disagree (a memo answer that is not the ordinary one).
	bool Compare(const void* fast_answer, uint32_t fast_cursor, const void* full_answer, uint32_t full_cursor) {
		compared.fetch_add(1, std::memory_order_relaxed);
		if (fast_answer == nullptr) {
			missed.fetch_add(1, std::memory_order_relaxed);
			return false;
		}
		this->fast.fetch_add(1, std::memory_order_relaxed);
		if (fast_answer != full_answer || fast_cursor != full_cursor) {
			wrong.fetch_add(1, std::memory_order_relaxed);
			return true;
		}
		return false;
	}
};

} // namespace Libs::Graphics::Psm::ProgMemo

#endif // KYTY_GRAPHICS_PSM_PROGMEMO_H_
