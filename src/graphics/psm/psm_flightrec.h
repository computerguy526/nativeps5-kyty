#ifndef KYTY_GRAPHICS_PSM_PSM_FLIGHTREC_H_
#define KYTY_GRAPHICS_PSM_PSM_FLIGHTREC_H_

// psm: the flight recorder's psm events (common/flightRec.h EvPsm*, EvDraw, EvDispatch, EvPresent/EvFrame).
// KYTY_FLIGHTREC=1 (light): per present EvPsmFrame (encoders, commits, draws, dispatches, waits of the frame), every
// command buffer commit/completion (EvPsmCommit/EvPsmComplete, GPU time, error code), waits >= 1 ms, guard events; the
// per-draw/per-encoder events are counted only (1 Hz EvCounters). KYTY_FLIGHTREC=2 (verbose): also every encoder
// (EvPsmEncoder: kind, size, format, load actions), draw (EvDraw: vs/ps hash, index in the frame, pass serial),
// dispatch (EvDispatch), fill (EvPsmFill) and pending clear taken by a pass (EvPsmTake).
// Dumps: a GPU error dumps once ("gpuerror"), a fatal GPU end (psm watchdog, guard leaving, FatalGpu) dumps
// synchronously before the process leaves ("gpufatal" / "guard"); the recorder's own triggers (present gap, main-thread
// gap, slow frame, memory limit, SIGTERM/SIGABRT/SEGV, SIGINFO, KYTY_FLIGHTREC_CTL, KYTY_FLIGHTREC_TRIGGER) work as on
// the Vulkan path because psm now calls FlightRec::NotePresent.
// Off: every hook is one relaxed load and a branch. The pack functions are pure (tests/psm/psm_flightrec_test.cpp).

#include "common/flightRec.h"

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace Libs::Graphics::Psm::Fr {

enum : uint64_t { KindRender = 1, KindCompute = 2, KindBlit = 3 };
enum : uint64_t { CauseFrame = 1, CausePresent = 2, CauseSplit = 3, CauseOther = 4 };
enum : uint64_t { FillSurface = 1, FillProven = 2, FillEncoded = 3 };
enum : uint64_t { TakeSurfaceFill = 1, TakeMetaClear = 2, TakeColorClear = 3 };
enum : uint64_t { GuardStall = 1, GuardRecovered = 2, GuardError = 3, GuardLeave = 4, GuardFatal = 5 };

[[nodiscard]] constexpr uint64_t Sat(uint64_t v, unsigned bits) noexcept {
	const uint64_t most = bits >= 64 ? ~0ull : (1ull << bits) - 1u;
	return v > most ? most : v;
}
[[nodiscard]] constexpr uint64_t PackEncoder(uint64_t kind, uint64_t serial) noexcept {
	return (kind & 0xffu) | (Sat(serial, 56) << 8u);
}
[[nodiscard]] constexpr uint64_t PackSize(uint64_t format, uint64_t width, uint64_t height) noexcept {
	return (Sat(format, 32) << 32u) | (Sat(width, 16) << 16u) | Sat(height, 16);
}
// Metal load action (0 dont care, 1 load, 2 clear) -> 2-bit code; no attachment: 0.
[[nodiscard]] constexpr uint64_t LoadCode(int load_action) noexcept {
	return load_action == 1 ? 1u : load_action == 2 ? 2u : 0u;
}
// codes[0..7] colour slots, [8] depth, [9] stencil (LoadCode), attachments = how many are bound.
[[nodiscard]] constexpr uint64_t PackLoads(const uint8_t (&codes)[10], uint64_t attachments) noexcept {
	uint64_t v = 0;
	for (unsigned i = 0; i < 10; i++) {
		v |= static_cast<uint64_t>(codes[i] & 3u) << (2u * i);
	}
	return v | (Sat(attachments, 8) << 24u);
}
[[nodiscard]] constexpr unsigned LoadOf(uint64_t packed, unsigned slot) noexcept {
	return static_cast<unsigned>((packed >> (2u * slot)) & 3u);
}
[[nodiscard]] constexpr uint64_t PackEncoders(uint64_t render, uint64_t compute, uint64_t blit, uint64_t commits = 0) noexcept {
	return Sat(render, 16) | (Sat(compute, 16) << 16u) | (Sat(blit, 16) << 32u) | (Sat(commits, 16) << 48u);
}
[[nodiscard]] constexpr uint64_t PackPair(uint64_t low, uint64_t high) noexcept {
	return Sat(low, 32) | (Sat(high, 32) << 32u);
}
[[nodiscard]] constexpr uint64_t PackWaits(uint64_t waits, uint64_t wait_us) noexcept {
	return Sat(waits, 16) | (Sat(wait_us, 48) << 16u);
}
// status: MTLCommandBufferStatus; code: NSError code (-1 none).
[[nodiscard]] constexpr uint64_t PackStatus(uint64_t status, int64_t code, bool error) noexcept {
	return (status & 0xffu) | (code >= 0 ? (Sat(static_cast<uint64_t>(code) + 1u, 23) << 8u) : 0u) | (error ? 1ull << 31u : 0u);
}
[[nodiscard]] constexpr uint64_t PackGroups(uint64_t x, uint64_t y, uint64_t z) noexcept {
	return Sat(x, 21) | (Sat(y, 21) << 21u) | (Sat(z, 21) << 42u);
}

// Waits shorter than this are only counted in light mode.
inline constexpr uint64_t kLongWaitUs = 1000;

// The frame's tally. Atomics, relaxed (rcreview 12-15): with NPS5_PSM_THREADS the draw stage encodes draws and passes while the
// recording thread commits and presents (resets); waits come from any thread.
struct Tally {
	std::atomic<uint64_t> render {0}, compute {0}, blit {0}, commits {0}, draws {0}, dispatches {0};
	std::atomic<uint64_t> waits {0}, wait_us {0};
};
inline uint64_t Bump(std::atomic<uint64_t>& v) noexcept {
	return v.fetch_add(1, std::memory_order_relaxed);
}
inline uint64_t TakeCount(std::atomic<uint64_t>& v) noexcept {
	return v.exchange(0, std::memory_order_relaxed);
}
inline Tally& FrameTally() noexcept {
	static Tally t;
	return t;
}
// The open command buffer's encoders (EvPsmCommit a2).
struct CbTally {
	std::atomic<uint64_t> render {0}, compute {0}, blit {0};
};
inline CbTally& OpenCb() noexcept {
	static CbTally t;
	return t;
}

[[nodiscard]] inline bool On() noexcept {
	return FlightRec::On();
}

inline void Encoder(uint64_t kind, uint64_t serial, uint64_t size = 0, uint64_t loads = 0, uint64_t present = 0) noexcept {
	if (!On()) [[likely]] {
		return;
	}
	auto& f = FrameTally();
	auto& c = OpenCb();
	if (kind == KindRender) {
		Bump(f.render);
		Bump(c.render);
	} else if (kind == KindCompute) {
		Bump(f.compute);
		Bump(c.compute);
	} else {
		Bump(f.blit);
		Bump(c.blit);
	}
	FlightRec::Rec(FlightRec::EvPsmEncoder, PackEncoder(kind, serial), size, loads, present);
}

inline void Commit(uint64_t serial, uint64_t tick, uint64_t cause) noexcept {
	if (!On()) [[likely]] {
		return;
	}
	auto& c = OpenCb();
	Bump(FrameTally().commits);
	const uint64_t render = TakeCount(c.render), compute = TakeCount(c.compute), blit = TakeCount(c.blit);
	FlightRec::Rec(FlightRec::EvPsmCommit, serial, tick, PackEncoders(render, compute, blit), cause);
}

// Metal's completion thread: the shared ring (no thread ring per completion thread).
inline void Complete(uint64_t serial, uint64_t gpu_us, uint64_t status, int64_t code, bool error, uint64_t latency_us) noexcept {
	if (!On()) [[likely]] {
		return;
	}
	FlightRec::RecShared(FlightRec::EvPsmComplete, serial, gpu_us, PackStatus(status, code, error), latency_us);
}

inline void Wait(uint64_t reason, uint64_t us, uint64_t tick, uint64_t completed) noexcept {
	if (!On()) [[likely]] {
		return;
	}
	auto& f = FrameTally();
	f.waits.fetch_add(1, std::memory_order_relaxed);
	f.wait_us.fetch_add(us, std::memory_order_relaxed);
	if (us >= kLongWaitUs || FlightRec::Verbose()) {
		FlightRec::Rec(FlightRec::EvPsmWait, reason + 1u, us, tick, completed);
	}
}

inline void Draw(uint64_t vs, uint64_t ps, uint64_t index_count, uint64_t pass_serial) noexcept {
	if (!On()) [[likely]] {
		return;
	}
	const uint64_t index = Bump(FrameTally().draws);
	// (flightRecDrawPack.h PackA2 layout: index << 32 | count << 8 | stages)
	FlightRec::Rec(FlightRec::EvDraw, vs, ps, (Sat(index, 32) << 32u) | (Sat(index_count, 23) << 8u) | (ps != 0 ? 2u : 1u),
	               pass_serial);
}

inline void Dispatch(uint64_t cs, uint64_t x, uint64_t y, uint64_t z, uint64_t tick) noexcept {
	if (!On()) [[likely]] {
		return;
	}
	const uint64_t index = Bump(FrameTally().dispatches);
	FlightRec::Rec(FlightRec::EvDispatch, cs, PackGroups(x, y, z), Sat(index, 32) << 32u, tick);
}

inline void Fill(uint64_t address, uint64_t bytes, uint64_t word, uint64_t kind) noexcept {
	if (!On()) [[likely]] {
		return;
	}
	FlightRec::Rec(FlightRec::EvPsmFill, address, bytes, word, kind);
}

inline void Take(uint64_t address, uint64_t kind, uint64_t slot, uint64_t pass_serial) noexcept {
	if (!On()) [[likely]] {
		return;
	}
	FlightRec::Rec(FlightRec::EvPsmTake, address, kind, slot, pass_serial);
}

inline void Guard(uint64_t kind, uint64_t value, uint64_t id = 0, uint64_t extra = 0) noexcept {
	if (!On()) [[likely]] {
		return;
	}
	FlightRec::RecShared(FlightRec::EvPsmGuard, kind, value, id, extra); // (any thread, the guard's lock may be held)
}

// After each present: EvPsmFrame of the frame that ended, the recorder's present (EvPresent/EvFrame, present-gap and
// slow-frame triggers), a fresh tally.
inline void Present(uint64_t present) noexcept {
	if (!On()) [[likely]] {
		return;
	}
	auto& f = FrameTally();
	const uint64_t render = TakeCount(f.render), compute = TakeCount(f.compute), blit = TakeCount(f.blit), commits = TakeCount(f.commits);
	const uint64_t draws = TakeCount(f.draws), dispatches = TakeCount(f.dispatches);
	FlightRec::Rec(FlightRec::EvPsmFrame, present, PackEncoders(render, compute, blit, commits), PackPair(draws, dispatches),
	               PackWaits(TakeCount(f.waits), TakeCount(f.wait_us)));
	FlightRec::NotePresent();
}

// A GPU error that the process may survive: one asynchronous dump per run (at most 2).
inline void ErrorDump() noexcept {
	static std::atomic<int> dumps {0};
	if (On() && dumps.fetch_add(1, std::memory_order_relaxed) < 2) {
		FlightRec::Trigger("gpuerror");
	}
}
// The process is about to leave for a GPU reason: one synchronous dump (whichever path comes first).
inline void FatalDump(const char* why) noexcept {
	static std::atomic<bool> dumped {false};
	if (On() && !dumped.exchange(true)) {
		FlightRec::DumpNow(why, 0);
	}
}

} // namespace Libs::Graphics::Psm::Fr

#endif // KYTY_GRAPHICS_PSM_PSM_FLIGHTREC_H_
