// psm: when a texture may be named to work the GPU has not finished (NPS5_PSM_BINDLESS_RESIDENT_FIRST). Pure:
// tests/psm/psm_bindless_publish_test.cpp.
//
// The bindless translation table is shared by every tick: a key that was pending when a tick was recorded is given
// its slot in place (BindlessTable::SetEntry), and a committed tick that has not run yet reads the new word. The
// texture behind it was made a moment ago: it is in the residency set, but the set is committed only with the next
// command buffer. A texture that has never been resident and is read through its resource id is a GPU address
// fault (kIOGPUCommandBufferCallbackErrorPageFault) on Apple GPUs (a buffer read the same way is not); with the
// set committed before the word is written, the same read is fine (probes: wolvperf13). Completion labels hide it:
// the CP records while the GPU is idle. With NPS5_PSM_LABELS=auto a tick is in flight nearly always.
//
// Mode (default 1 since wolvperf16): 0 only counts such publications; 1 commits the residency sets first, once for all
// the words one Prepare publishes (the words wait until every heap of the stage is resolved); 2 the same, one commit
// per word (wolvperf13's first version, for A-B).
//
// 3 (wolvcp2, opt-in): as 1, and such a word is written into a new copy of its heap's region (copy on write) when a tick
// older than the one being recorded, not known complete, reads the region. A commit reaches the command buffers the GPU
// has not started; one that is already running keeps the residency it started with, and a key it flagged itself (a
// pending key, sampled by its first passes) would be named under it for its later passes. Wolverine wcprun_b3: the
// first 27 keys of the level's heap were published while tick 47745 ran (17 ms, recording 47746, done 47744); 47745
// faulted in its next render pass (kIOGPUCommandBufferCallbackErrorPageFault). The old region keeps the pending word
// for every tick in flight; the copy is taken at most once per heap and Prepare (~200 a Wolverine run).
#ifndef KYTY_GRAPHICS_PSM_PSM_BINDLESS_PUBLISH_H_
#define KYTY_GRAPHICS_PSM_PSM_BINDLESS_PUBLISH_H_

#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics::Psm::BindlessPublish {

enum class Mode : uint8_t { Count = 0, ResidentFirst = 1, PerWord = 2, CopyFirst = 3 };

// Unset, empty or unknown: ResidentFirst (the safe default). "0" is the off switch.
inline Mode ParseMode(const char* text) {
	if (text == nullptr || *text == '\0') return Mode::ResidentFirst;
	char*      end   = nullptr;
	const long value = std::strtol(text, &end, 10);
	if (end == text) return Mode::ResidentFirst;
	return value == 0 ? Mode::Count : value == 2 ? Mode::PerWord : value == 3 ? Mode::CopyFirst : Mode::ResidentFirst;
}

// Whether a word that needs a commit waits for the one commit of its Prepare.
[[nodiscard]] constexpr bool Batched(Mode mode) noexcept {
	return mode == Mode::ResidentFirst || mode == Mode::CopyFirst;
}

// `tick` is the one being recorded, `completed` the newest the GPU is known to have finished: every tick between
// them is committed and may still run.
[[nodiscard]] constexpr bool InFlight(uint64_t tick, uint64_t completed) noexcept {
	return tick > completed + 1u;
}

enum class Verdict : uint8_t {
	Safe,   // nothing to do
	Hazard, // a tick in flight can read a texture that is not resident yet (Mode::Count: left as it is)
	Commit, // the residency sets are committed before the word is written (Mode::ResidentFirst: one commit per Prepare)
};

// names_texture: the word names a real slot (not null, not pending). dirty: an allocation was added to a residency
// set since its last commit.
[[nodiscard]] constexpr Verdict Decide(Mode mode, bool names_texture, bool dirty, uint64_t tick, uint64_t completed) noexcept {
	if (!names_texture || !dirty || !InFlight(tick, completed)) {
		return Verdict::Safe;
	}
	return mode == Mode::Count ? Verdict::Hazard : Verdict::Commit;
}

// Mode::CopyFirst: whether a word that needed the residency commit (`needed_commit`: Verdict::Commit, or a word that
// waited for the Prepare's one commit) goes into a new copy of its region first. `older_use`: the newest tick before the
// one being recorded that read this version of the region (0: none); `completed` as above. Runtime heaps keep their
// region (their indices are published in the runtime table).
[[nodiscard]] constexpr bool CopyFirst(Mode mode, bool needed_commit, bool runtime, uint64_t older_use,
                                       uint64_t completed) noexcept {
	return mode == Mode::CopyFirst && needed_commit && !runtime && older_use != 0 && older_use > completed;
}

} // namespace Libs::Graphics::Psm::BindlessPublish

#endif // KYTY_GRAPHICS_PSM_PSM_BINDLESS_PUBLISH_H_
