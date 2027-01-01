#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_BLANK_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_BLANK_H_

// psmetal: blank / black video-out flips (sceVideoOutSubmitFlip with buffer index -1 BLANK or -2 BLACK).
// The old path (videoOut.cpp FlipQueue::Prepare -> Presenter::PrepareBlankFrame, swapchain.cpp) clears a
// frame to black in the flip's command buffer and presents it like any other flip; psm only recorded a
// flag, so the previous picture stayed on the screen at fades, loads and between logos.
//
// NPS5_PSM_BLANK_FLIPS=1 (default) | 0: a blank flip of the GPU thread (it has the flip's command buffer)
// presents a black drawable at the flip packet, the moment a real frame would be shown. Kept as before:
// - the vblank thread's blank frame (no command buffer: no video-out port open yet; psm records nothing
//   from that thread),
// - blank flips before the game's first picture (the window is black or shows the shader card then, and
//   the card leaves the centre at the first present),
// - every blank flip once a blank frame was seen on a bus other than the main one (psm shows one bus;
//   a black second screen must not black out the main picture).
// Header only (tests/psm/psm_blank_test.cpp).

#include <atomic>
#include <cstdint>
#include <cstdio>

namespace Libs::Graphics::Psm::Blank {

enum class Verdict : uint8_t { Show, Off, NoProducer, BeforePicture, OtherBus };

[[nodiscard]] constexpr Verdict Decide(bool word_on, bool has_producer, uint64_t presents_so_far,
                                       bool other_bus_seen) noexcept {
	if (!word_on) {
		return Verdict::Off;
	}
	if (!has_producer) {
		return Verdict::NoProducer;
	}
	if (presents_so_far == 0) {
		return Verdict::BeforePicture;
	}
	if (other_bus_seen) {
		return Verdict::OtherBus;
	}
	return Verdict::Show;
}

[[nodiscard]] constexpr const char* Name(Verdict v) noexcept {
	switch (v) {
		case Verdict::Show: return "shown black";
		case Verdict::Off: return "kept (NPS5_PSM_BLANK_FLIPS=0)";
		case Verdict::NoProducer: return "kept (vblank thread, no port open)";
		case Verdict::BeforePicture: return "kept (before the first picture)";
		case Verdict::OtherBus: return "kept (a blank frame was seen on another bus)";
	}
	return "?";
}

// Counts per verdict, any thread.
struct Counts {
	std::atomic<uint64_t> by[5] {};
	std::atomic<uint64_t> black {0}, blank {0}; // index -2 (opaque) / -1
	std::atomic<uint64_t> lines {0};

	// Returns the total after this one.
	uint64_t Note(Verdict v, bool opaque) noexcept {
		by[static_cast<int>(v)].fetch_add(1, std::memory_order_relaxed);
		(opaque ? black : blank).fetch_add(1, std::memory_order_relaxed);
		return Total();
	}
	[[nodiscard]] uint64_t Total() const noexcept {
		uint64_t t = 0;
		for (const auto& b: by) {
			t += b.load(std::memory_order_relaxed);
		}
		return t;
	}
	[[nodiscard]] uint64_t Of(Verdict v) const noexcept {
		return by[static_cast<int>(v)].load(std::memory_order_relaxed);
	}
	// The summary line's text: "N (black B, blank K): shown S, off O, no port P, before picture F, other bus X".
	int Text(char* out, size_t size) const noexcept {
		return std::snprintf(out, size,
		                     "%llu (black %llu, blank %llu): shown %llu, off %llu, no port %llu, before picture %llu, other bus %llu",
		                     static_cast<unsigned long long>(Total()), static_cast<unsigned long long>(black.load()),
		                     static_cast<unsigned long long>(blank.load()), static_cast<unsigned long long>(Of(Verdict::Show)),
		                     static_cast<unsigned long long>(Of(Verdict::Off)),
		                     static_cast<unsigned long long>(Of(Verdict::NoProducer)),
		                     static_cast<unsigned long long>(Of(Verdict::BeforePicture)),
		                     static_cast<unsigned long long>(Of(Verdict::OtherBus)));
	}
};

// Which blank flips get a line of their own: the first 8, then one in 64 (a title that blanks every frame
// stays readable), plus every verdict change.
[[nodiscard]] constexpr bool LineDue(uint64_t total_after, bool verdict_changed) noexcept {
	return verdict_changed || total_after <= 8 || total_after % 64 == 0;
}

} // namespace Libs::Graphics::Psm::Blank

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_BLANK_H_
