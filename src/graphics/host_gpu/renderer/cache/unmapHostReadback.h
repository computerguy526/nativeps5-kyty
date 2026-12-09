#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_UNMAPHOSTREADBACK_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_UNMAPHOSTREADBACK_H_

// nps5 ryhitch2: KYTY_UNMAP_HOST_READBACK=0|1|2|3|count|verify (live, default 0 = off;
// KYTY_UNMAP_DRAIN_SKIP=1 path): a guest unmap of a range holding GPU-dirty buffer bytes without a
// full GPU drain.
//
// With KYTY_UNMAP_DRAIN_SKIP=1 an unmap (RenderContext::UnmapMemory, GPU thread) skips the drain
// unless the range holds GPU-dirty buffer bytes, a GPU-modified image, a pending publication or a
// deferred label. For the first condition the drain (CommandScheduler::Finish: submit the
// recording, wait for every submitted tick) exists so that the unmap's InvalidateMemory flush
// (ReadMemory -> ReadMemoryDrain -> a host copy with KYTY_FAULT_HOST_READBACK) reads the bytes with
// every writer complete. Only the WRITERS of those bytes have to be complete, not the backlog
// behind them: their newest write tick is known per range (the facts KYTY_FAULT_HOST_READBACK /
// KYTY_SIDE_HOST_READBACK decide on, sideHostReadback.h). PPSA34056 walking: 230-355 such drains
// per 10 s, 1.3-1.5 ms each plus the GPU bubble.
//
// Per cache buffer the range touches (a part), the class (worst first in the enum order below is
// the mildest):
//   clean      no GPU-owned tracker page (only lagging marks on CPU-owned pages: the flush never
//   runs for those) complete   every writer of the part's GPU-dirty bytes is known complete queued
//   the newest writer is submitted, not complete current    the newest writer is in the unsubmitted
//   recording unbounded  an address-writing shader is not known complete (its bytes carry no write
//   tick) unaligned  the part is not whole tracker pages pending    a backing publication or side
//   readback is pending over the part image      a GPU-written image overlaps the part nodirty
//   GPU-owned pages without exact GPU-dirty bytes
// The unmap takes its worst part. `unbacked`: no 16 KiB page under the parts' GPU-dirty bytes has a
// backing any more (HostedUnregister cuts the hosted range before the renderer unmap unless
// KYTY_UNMAP_GPU_FIRST): the drain path's readback then has nowhere to land (WriteBacking drops the
// bytes with KYTY_SKIP_INVALID, exits without it).
//   1       clean / complete: host copy now (no wait); else the full drain as before.
//   2       also queued: wait for the newest writer's tick (not the backlog behind it), then host
//   copy. 3       also, when unbacked and KYTY_SKIP_INVALID is on: drop the range's GPU-dirty marks
//   without a wait or copy
//           (HostOverwriteDiscard::DropGpuPages), for every class up to unbounded: the backing ends
//           as with the drain.
//   count   classify and count (the "UnmapHostReadback 10s:" line), always the full drain (the A
//   arm of an A/B). verify  the full drain as before; before it the decision of 3 is taken, a
//   queued writer's tick is waited for and
//           the bytes the host copy would publish are read from the device buffer; right after the
//           drain they are read again: a differing byte is a MISS (a GPU write the writer wait did
//           not cover; must be 0). An unbacked unmap whose backing became writable during the drain
//           is "rebacked" (must be 0).
// Never (full drain as before): range invalid, scheduler inactive, not the GPU thread, a
// GPU-modified image, a pending publication or a deferred label over the range, a guest reader
// without a precise query (BufferCache::HasUncheckedGuestReaders), or a part left GPU-owned after
// the copy (residue). Deferred stream copies and staging jobs reading the range finish first (as
// KYTY_UNMAP_DRAIN_SKIP=2 does).
//
// Header only, no project includes (tests/UnmapHostReadbackTests.cpp).

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace Libs::Graphics::UnmapHostReadback {

enum class Mode : uint8_t {
	Off        = 0,
	Complete   = 1, // host copy when every writer is complete
	WaitWriter = 2, // + wait for a submitted writer's tick
	Drop       = 3, // + drop the marks of an unbacked range
	Count      = 4, // classify, full drain
	Verify     = 5, // classify as 3, full drain, byte check
};

// "1", "2", "3", "count", "verify"; anything else (unset, "0", "on") is off.
[[nodiscard]] inline Mode ParseMode(const char* value) {
	if (value == nullptr || value[0] == '\0') {
		return Mode::Off;
	}
	if (std::strcmp(value, "1") == 0) return Mode::Complete;
	if (std::strcmp(value, "2") == 0) return Mode::WaitWriter;
	if (std::strcmp(value, "3") == 0) return Mode::Drop;
	if (std::strcmp(value, "count") == 0) return Mode::Count;
	if (std::strcmp(value, "verify") == 0) return Mode::Verify;
	return Mode::Off;
}
// The Live::Switch parser.
[[nodiscard]] inline int64_t ParseLive(const char* value) {
	return static_cast<int64_t>(ParseMode(value));
}
[[nodiscard]] inline Mode FromLive(int64_t value) {
	return value >= 0 && value <= 5 ? static_cast<Mode>(value) : Mode::Off;
}
[[nodiscard]] constexpr const char* ModeName(Mode mode) {
	switch (mode) {
		case Mode::Off: return "0";
		case Mode::Complete: return "1";
		case Mode::WaitWriter: return "2";
		case Mode::Drop: return "3";
		case Mode::Count: return "count";
		case Mode::Verify: return "verify";
	}
	return "?";
}

enum class Class : uint8_t {
	Clean     = 0,
	Complete  = 1,
	Queued    = 2,
	Current   = 3,
	Unbounded = 4,
	Unaligned = 5,
	Pending   = 6,
	Image     = 7,
	NoDirty   = 8,
	Count     = 9,
};
[[nodiscard]] constexpr const char* ClassName(Class c) {
	switch (c) {
		case Class::Clean: return "clean";
		case Class::Complete: return "complete";
		case Class::Queued: return "queued";
		case Class::Current: return "current";
		case Class::Unbounded: return "unbounded";
		case Class::Unaligned: return "unaligned";
		case Class::Pending: return "pending";
		case Class::Image: return "image";
		case Class::NoDirty: return "nodirty";
		case Class::Count: break;
	}
	return "?";
}

// One part: the unmapped range inside one cache buffer.
struct PartFacts {
	bool     gpu_owned         = false; // a GPU-owned tracker page in the part
	bool     aligned           = true;  // whole tracker pages
	bool     unbounded_pending = false; // address-writing shader not known complete
	bool     pending           = false; // publication or side readback over the part
	bool     gpu_image         = false; // GPU-written image over the part
	bool     has_dirty         = false; // exact GPU-dirty bytes on the GPU-owned pages
	uint64_t newest            = 0;     // newest write tick of those bytes
	uint64_t current           = 0;     // the unsubmitted recording's tick
	uint64_t known             = 0;     // newest tick known complete
};

// Same order of guards as SideHostReadback::Decide, after `clean` and `unaligned`.
[[nodiscard]] constexpr Class Classify(const PartFacts& p) {
	if (!p.gpu_owned) {
		return Class::Clean;
	}
	if (!p.aligned) {
		return Class::Unaligned;
	}
	if (p.unbounded_pending) {
		return Class::Unbounded;
	}
	if (p.pending) {
		return Class::Pending;
	}
	if (p.gpu_image) {
		return Class::Image;
	}
	if (!p.has_dirty) {
		return Class::NoDirty;
	}
	if (p.newest > p.known) {
		return p.newest >= p.current ? Class::Current : Class::Queued;
	}
	return Class::Complete;
}

[[nodiscard]] constexpr Class Worst(Class a, Class b) {
	return static_cast<uint8_t>(a) >= static_cast<uint8_t>(b) ? a : b;
}

struct Facts {
	bool  active       = false; // scheduler active
	bool  valid        = false; // valid guest range
	bool  gpu_thread   = false;
	bool  dirty        = false; // GPU-dirty buffer bytes in the range (the =1 condition)
	bool  image        = false; // the other three =1 conditions
	bool  publication  = false;
	bool  label        = false;
	bool  unchecked    = false; // a guest reader without a precise query
	Class worst        = Class::Clean;
	bool  unbacked     = false; // no page under the GPU-dirty bytes has a backing
	bool  skip_invalid = false; // KYTY_SKIP_INVALID (WriteBacking drops instead of exiting)
};

enum class Action : uint8_t {
	FullDrain    = 0, // as before
	HostCopy     = 1, // host copy, no wait
	WaitThenCopy = 2, // wait for the newest writer's tick, then host copy
	Drop         = 3, // drop the GPU-dirty marks (unbacked)
	Count        = 4,
};
[[nodiscard]] constexpr const char* ActionName(Action a) {
	switch (a) {
		case Action::FullDrain: return "drain";
		case Action::HostCopy: return "copy";
		case Action::WaitThenCopy: return "wait";
		case Action::Drop: return "drop";
		case Action::Count: break;
	}
	return "?";
}

struct Decision {
	Action would =
	    Action::FullDrain; // what the precise path does (mode 3's rules for count / verify)
	Action taken    = Action::FullDrain; // what this unmap does
	bool   verify   = false;             // verify: snapshot before, compare after the drain
	bool   eligible = false;             // reached the class rules (not refused by the guards)
};

// The rules for one action level: 1, 2 or 3.
[[nodiscard]] constexpr Action ActionFor(Mode level, const Facts& f) {
	const bool drop = level == Mode::Drop && f.unbacked && f.skip_invalid;
	switch (f.worst) {
		case Class::Clean:
		case Class::Complete: return drop ? Action::Drop : Action::HostCopy;
		case Class::Queued:
			if (drop) return Action::Drop;
			return level == Mode::WaitWriter || level == Mode::Drop ? Action::WaitThenCopy
			                                                        : Action::FullDrain;
		case Class::Current:
		case Class::Unbounded: return drop ? Action::Drop : Action::FullDrain;
		default: return Action::FullDrain;
	}
}

[[nodiscard]] constexpr Decision Decide(Mode mode, const Facts& f) {
	Decision d;
	if (mode == Mode::Off || !f.active || !f.valid || !f.gpu_thread || !f.dirty || f.image ||
	    f.publication || f.label || f.unchecked) {
		return d;
	}
	d.eligible = true;
	if (mode == Mode::Count || mode == Mode::Verify) {
		d.would  = ActionFor(Mode::Drop, f);
		d.taken  = Action::FullDrain;
		d.verify = mode == Mode::Verify;
		return d;
	}
	d.would = d.taken = ActionFor(mode, f);
	return d;
}

struct Counts {
	uint64_t unmaps  = 0; // eligible (dirty-only) unmaps
	uint64_t refused = 0; // dirty, but another condition / guard: full drain
	uint64_t by_class[static_cast<int>(Class::Count)] {}; // eligible, by worst part
	uint64_t unbacked = 0;
	uint64_t parts    = 0;
	uint64_t would[static_cast<int>(Action::Count)] {};
	uint64_t taken[static_cast<int>(Action::Count)] {};
	uint64_t residue       = 0; // a copy left GPU-owned pages: full drain after it
	uint64_t copied_bytes  = 0;
	uint64_t dropped_bytes = 0;
	uint64_t wait_ns       = 0; // writer waits
	uint64_t drain_ns      = 0; // full drains of eligible unmaps
	uint64_t queued_ticks =
	    0; // sum of (current - 1 - newest) over queued unmaps: backlog a writer wait skips
	uint64_t verify_unmaps = 0, verify_bytes = 0, verify_miss_bytes = 0, verify_miss_unmaps = 0,
	         verify_rebacked   = 0;
	uint64_t verify_unreadable = 0; // the device buffer could not be read on the host
};

inline void Add(Counts& into, const Counts& one) {
	into.unmaps += one.unmaps;
	into.refused += one.refused;
	for (int i = 0; i < static_cast<int>(Class::Count); i++)
		into.by_class[i] += one.by_class[i];
	into.unbacked += one.unbacked;
	into.parts += one.parts;
	for (int i = 0; i < static_cast<int>(Action::Count); i++) {
		into.would[i] += one.would[i];
		into.taken[i] += one.taken[i];
	}
	into.residue += one.residue;
	into.copied_bytes += one.copied_bytes;
	into.dropped_bytes += one.dropped_bytes;
	into.wait_ns += one.wait_ns;
	into.drain_ns += one.drain_ns;
	into.queued_ticks += one.queued_ticks;
	into.verify_unmaps += one.verify_unmaps;
	into.verify_bytes += one.verify_bytes;
	into.verify_miss_bytes += one.verify_miss_bytes;
	into.verify_miss_unmaps += one.verify_miss_unmaps;
	into.verify_rebacked += one.verify_rebacked;
	into.verify_unreadable += one.verify_unreadable;
}

// "UnmapHostReadback <label>: mode M | unmaps N refused R | clean .. complete .. queued .. current
// .. unbounded ..
//  unaligned .. pending .. image .. nodirty .. | unbacked U parts P | would: drain .. copy .. wait
//  .. drop .. | taken: drain .. (X ms) copy .. wait .. (Y ms) drop .. residue .. | KiB copied ..
//  dropped .. | queued backlog T ticks | verify: unmaps .. KiB .. miss .. B in .. rebacked ..
//  unreadable .."
inline int FormatLine(char* out, size_t size, const char* label, Mode mode, const Counts& c) {
	const auto  u  = [](uint64_t v) { return static_cast<unsigned long long>(v); };
	const auto  ms = [](uint64_t ns) { return static_cast<double>(ns) * 1e-6; };
	const auto* k  = c.by_class;
	return std::snprintf(
	    out, size,
	    "UnmapHostReadback %s: mode %s | unmaps %llu refused %llu | clean %llu complete %llu "
	    "queued %llu current %llu "
	    "unbounded %llu unaligned %llu pending %llu image %llu nodirty %llu | unbacked %llu parts "
	    "%llu | would: drain %llu "
	    "copy %llu wait %llu drop %llu | taken: drain %llu (%.1f ms) copy %llu wait %llu (%.1f ms) "
	    "drop %llu residue %llu | "
	    "KiB copied %.1f dropped %.1f | queued backlog %llu ticks | verify: unmaps %llu KiB %.1f "
	    "miss %llu B in %llu "
	    "rebacked %llu unreadable %llu",
	    label, ModeName(mode), u(c.unmaps), u(c.refused), u(k[0]), u(k[1]), u(k[2]), u(k[3]),
	    u(k[4]), u(k[5]), u(k[6]), u(k[7]), u(k[8]), u(c.unbacked), u(c.parts), u(c.would[0]),
	    u(c.would[1]), u(c.would[2]), u(c.would[3]), u(c.taken[0]), ms(c.drain_ns), u(c.taken[1]),
	    u(c.taken[2]), ms(c.wait_ns), u(c.taken[3]), u(c.residue),
	    static_cast<double>(c.copied_bytes) / 1024.0, static_cast<double>(c.dropped_bytes) / 1024.0,
	    u(c.queued_ticks), u(c.verify_unmaps), static_cast<double>(c.verify_bytes) / 1024.0,
	    u(c.verify_miss_bytes), u(c.verify_miss_unmaps), u(c.verify_rebacked),
	    u(c.verify_unreadable));
}

} // namespace Libs::Graphics::UnmapHostReadback

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_CACHE_UNMAPHOSTREADBACK_H_
