#pragma once

// KYTY_STREAM_COPY_AUDIT=1 (diagnostic, default off): checks every deferred stream copy
// (KYTY_STREAM_COPY_DEFER, bufferCache.h) for guest bytes that changed between the command
// processor's draw and the recorder's copy.
//
// With the deferral the command processor reserves the stream-ring space of a small CPU-dirty read
// binding and the recorder thread copies the guest bytes later, in stream order. A write between
// the two that nothing orders against the pending copy reaches the draw: the source unmapped
// meanwhile (KYTY_UNMAP_DRAIN_SKIP=1 does not look at deferred copies; the copy reads zeros),
// unmapped and mapped again (the copy reads another page's bytes), or written by a guest CPU thread
// (stream pages stay CPU-dirty, so the write does not fault). With the audit the command processor
// keeps its own copy of the bytes when it defers one (BufferCache::TryDeferStreamCopy, before the
// copy is encoded) and the recorder compares the bytes it copied with it (CommandRecorder
// hostCopy). Each difference is counted by kind; up to 8 per flip are logged on stderr (interleaved
// with the [kyty-dump] frame lines) with the guest range, the binding (program hash, stage, slot),
// the flips at the defer and at the copy and the first differing dwords. Also counted: guest unmaps
// that let a deferred copy over their range stay pending (=1 skipped the drain), and a line per
// flip with any. Costs one host copy per deferred binding on the command processor (what the
// deferral saves) and a compare on the recorder: for diagnostic runs only.
//
// The decisions below are pure (CPU-tested: tests/StreamCopyAuditTests.cpp); streamCopyAudit.cpp
// keeps the pending entries and prints.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace Libs::Graphics::StreamCopyAudit {

// KYTY_STREAM_COPY_AUDIT: "1" on; anything else (or unset) off.
[[nodiscard]] constexpr bool ParseEnabled(const char* value) {
	return value != nullptr && value[0] == '1' && value[1] == '\0';
}

// [a, a + an) and [b, b + bn) share a byte (touching ranges do not; empty ranges never do).
[[nodiscard]] constexpr bool Overlaps(uint64_t a, uint64_t an, uint64_t b, uint64_t bn) {
	return an != 0 && bn != 0 && a < b + bn && b < a + an;
}

// The guest unmaps noted since the start, newest last; the oldest are dropped when full.
class UnmapRing {
public:
	static constexpr size_t Capacity = 4096;
	enum class Overlap : uint8_t { No, Yes, Unknown };

	// Returns the unmap's serial (1, 2, ...).
	uint64_t Note(uint64_t vaddr, uint64_t size) {
		const uint64_t serial        = ++m_last;
		m_entries[serial % Capacity] = {serial, vaddr, size};
		return serial;
	}
	// The serial of the newest unmap (0: none yet).
	[[nodiscard]] uint64_t Last() const { return m_last; }
	// Whether an unmap newer than `since` overlaps [vaddr, vaddr + size). Unknown when some of the
	// newer ones were dropped (more than Capacity since) and none of the kept ones overlaps.
	[[nodiscard]] Overlap OverlapSince(uint64_t since, uint64_t vaddr, uint64_t size) const {
		if (since >= m_last) {
			return Overlap::No;
		}
		const uint64_t oldest_kept = m_last >= Capacity ? m_last - Capacity + 1 : 1;
		const uint64_t first       = since + 1 > oldest_kept ? since + 1 : oldest_kept;
		for (uint64_t serial = first; serial <= m_last; serial++) {
			const auto& e = m_entries[serial % Capacity];
			if (e.serial == serial && Overlaps(e.vaddr, e.size, vaddr, size)) {
				return Overlap::Yes;
			}
		}
		return since + 1 < oldest_kept ? Overlap::Unknown : Overlap::No;
	}

private:
	struct Entry {
		uint64_t serial = 0;
		uint64_t vaddr  = 0;
		uint64_t size   = 0;
	};
	std::array<Entry, Capacity> m_entries {};
	uint64_t                    m_last = 0;
};

// Where two byte strings of the same size differ: the number of differing 4-byte words (a short
// tail counts as one word) and the byte offsets of the first and the last differing byte.
struct Diff {
	uint64_t           words = 0;
	uint64_t           first = 0;
	uint64_t           last  = 0;
	[[nodiscard]] bool Same() const { return words == 0; }
};

[[nodiscard]] inline Diff Compare(const uint8_t* a, const uint8_t* b, uint64_t size) {
	Diff d;
	for (uint64_t off = 0; off < size; off += 4) {
		const uint64_t n = size - off < 4 ? size - off : 4;
		if (std::memcmp(a + off, b + off, n) == 0) {
			continue;
		}
		uint64_t lo = off;
		while (a[lo] == b[lo]) {
			lo++;
		}
		uint64_t hi = off + n - 1;
		while (a[hi] == b[hi]) {
			hi--;
		}
		if (d.words == 0) {
			d.first = lo;
		}
		d.last = hi;
		d.words++;
	}
	return d;
}

enum class Kind : uint8_t {
	Same,        // the recorder copied the bytes the command processor saw
	Zero,        // the source was unreadable at the copy (unmapped): zeros reached the draw
	Remapped,    // an unmap over the source came after the defer: another mapping's bytes
	Written,     // no unmap over it since the defer: a writer the drain does not order
	Unknown,     // differs; the unmap ring dropped entries newer than the defer
	CpUnreadable // the command processor could not read the source itself (no reference)
};

[[nodiscard]] constexpr const char* KindName(Kind kind) {
	switch (kind) {
		case Kind::Same: return "same";
		case Kind::Zero: return "zero";
		case Kind::Remapped: return "remapped";
		case Kind::Written: return "written";
		case Kind::Unknown: return "unknown";
		case Kind::CpUnreadable: return "cp-unreadable";
	}
	return "?";
}

[[nodiscard]] constexpr Kind Classify(bool cp_unreadable, bool same, bool unreadable,
                                      UnmapRing::Overlap overlap) {
	if (cp_unreadable) {
		return Kind::CpUnreadable;
	}
	if (same) {
		return Kind::Same;
	}
	if (unreadable) {
		return Kind::Zero;
	}
	switch (overlap) {
		case UnmapRing::Overlap::Yes: return Kind::Remapped;
		case UnmapRing::Overlap::Unknown: return Kind::Unknown;
		case UnmapRing::Overlap::No: break;
	}
	return Kind::Written;
}

// Runtime (streamCopyAudit.cpp). All no-ops unless KYTY_STREAM_COPY_AUDIT=1.
[[nodiscard]] bool Enabled();
// GPU thread: the binding being obtained (descriptors.cpp RebindBuffers), named in the log.
void SetBinding(uint64_t program_hash, uint32_t stage, uint32_t slot) noexcept;
void ClearBinding() noexcept;
// GPU thread, before the copy is encoded: keeps the guest bytes of [vaddr, vaddr + size).
void NoteDeferred(const void* destination, uint64_t vaddr, uint64_t size);
// GPU thread: the copy was not encoded after all (the caller copies itself).
void Forget(const void* destination);
// Recorder thread, after the copy into `destination` (zero-filled when `unreadable`).
void Check(const void* destination, uint64_t source, uint64_t size, bool unreadable);
// GPU thread, at a guest unmap of GPU-mapped memory: `drain_skipped` (=1 skipped the full drain),
// `pending_copy` (a deferred copy over the range was pending).
void NoteUnmap(uint64_t vaddr, uint64_t size, bool drain_skipped, bool pending_copy);
// GPU thread, at a flip: the flip counter and the per-flip line.
void NoteFlip();

} // namespace Libs::Graphics::StreamCopyAudit
