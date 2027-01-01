// SPDX-License-Identifier: GPL-2.0-only
// keel_cp labels: pure core of the split-label rules. No renderer, no guest memory, no threads of its own
// (callers serialise; Kyty's table sat under m_queue_mutex). Ported from Kyty's live configuration
// (KYTY_LABEL_MODE=split): GuestGpu::*DeferredLabel*/*CpVisibleLabel* (graphicsRun.cpp 914-1040),
// CommandProcessor::TryDeferLabel (5127-5300) and psm_seam_sync.mm 374-700 (+ psm_labels.h, Policy).
// The rules are written down, with their source lines, in work/research/keel-cp-labels-rules-2026-12-11.md.
#ifndef KEEL_CP_LABELS_H_
#define KEEL_CP_LABELS_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <unordered_map>

namespace Keel::Cp::labels {

using LabelId = uint64_t; // 0 = none

// Who writes the guest bytes when the label's tick completed.
enum class Kind : uint8_t {
	CpWrite,  // the CP's value, written to guest memory at completion (TryDeferLabel, DeferLabelWrite)
	Timeline, // the GPU itself wrote it (RegisterLabel after label_fill / write_data): completion only wakes
	Gds,      // a GDS snapshot: bytes owned by the caller, never CP-visible
};

struct Entry {
	LabelId  id = 0; // strictly monotonic registration sequence (defines "newer" per overlapping address: a.id < b.id)
	uint64_t address = 0, size = 0, tick = 0, value = 0;
	Kind     kind = Kind::CpWrite;
	bool     cp_visible = false, cp_waited = false, superseded = false;
	uint8_t  superseded_mask = 0; // KEEL_CP_LABEL_ORDER: per-byte mask for size <= 8 covered by a newer completed label
	// KEEL_CP_WAIT_TRACE: producer identity recorded at registration (UINT32_MAX / 0 when trace is off)
	uint32_t producer_q = UINT32_MAX;
	uint64_t producer_sub = 0, producer_packet = 0;
};

// What completing a label asks of the caller (the completion runner).
struct Completion {
	bool     found = false;
	Kind     kind = Kind::CpWrite;
	bool     write_guest = false; // write `value` (CpWrite) / the snapshot (Gds) to guest memory now
	bool     wake = false;        // then wake sleepers on the word (WakeAfterEmulatorWrite)
	bool     notify_progress = true; // a CP queue suspended on a label may run (RemoveDeferredLabel)
	uint64_t address = 0, size = 0, value = 0;
};

class Table {
public:
	// Adds. `cp_visible` only counts for size <= 8 (AddDeferredLabel: cp_visible && size <= sizeof value).
	LabelId AddCpWrite(uint64_t address, uint32_t size, uint64_t tick, uint64_t value, bool cp_visible = true);
	LabelId AddTimeline(uint64_t address, uint32_t size, uint64_t tick, uint64_t value);
	LabelId AddGds(uint64_t address, uint32_t size, uint64_t tick);
	// The tick completed: remove and say what to do. Superseded CpWrite labels are not written (and not woken).
	Completion Complete(LabelId id);

	[[nodiscard]] bool     Pending() const noexcept { return !m_entries.empty(); }
	[[nodiscard]] size_t   Count() const noexcept { return m_entries.size(); }
	// Newest tick of a pending label overlapping the range, 0 if none (DeferredLabelTick).
	[[nodiscard]] uint64_t NewestTick(uint64_t address, uint64_t size) const;
	// Bytes of the CP-visible labels over `bytes` (which hold guest memory); oldest first, newer replace older.
	// False when none overlaps (CpVisibleLabelValue).
	[[nodiscard]] bool CpVisibleValue(uint64_t address, uint32_t size, void* bytes) const;
	[[nodiscard]] bool CpVisibleOverlaps(uint64_t address, uint64_t size) const;
	// A label NOT written by the GPU timeline overlaps (psm CpuLabelPending): a timeline write now would land before it.
	[[nodiscard]] bool CpuLabelPending(uint64_t address, uint64_t size) const;
	// A WAIT_REG_MEM passed on the visible labels over the range.
	void NoteWaited(uint64_t address, uint64_t size);
	// A CP write to the range (NoteCpWrite): overlapping visible labels stop being what the CP reads; one a CP wait
	// passed on is superseded (hardware wrote it before the wait passed). Returns how many were dropped.
	uint32_t DropCpVisible(uint64_t address, uint64_t size);
	[[nodiscard]] bool Superseded(LabelId id) const;
	[[nodiscard]] const Entry* Find(LabelId id) const;

	// Completions that overtook an older overlapping pending label (should stay 0: write order per address).
	[[nodiscard]] uint64_t OrderInversions() const noexcept { return m_inversions; }
	[[nodiscard]] uint64_t Dropped() const noexcept { return m_dropped; }
	// KEEL_CP_LABEL_ORDER (default off): when on, completing label B (registration sequence B.id) supersedes every
	// overlapping byte of any older pending label A (A.id < B.id), so an older completion callback never overwrites a
	// newer value while preserving EOP deferral, CP visibility of live bytes, notify_progress and interrupts.
	void                   SetOrderWrites(bool on) noexcept { m_order_writes = on; }
	[[nodiscard]] bool     OrderWrites() const noexcept { return m_order_writes; }
	[[nodiscard]] uint64_t OrderSuppressed() const noexcept { return m_suppressed; }
	// KEEL_CP_WAIT_TRACE: record producer metadata on a pending entry and expose pending entries for ReportStuck.
	void SetProducer(LabelId id, uint32_t q, uint64_t sub, uint64_t packet) noexcept;
	[[nodiscard]] const std::deque<Entry>& Entries() const noexcept { return m_entries; }

private:
	LabelId Add(const Entry& e);
	std::deque<Entry> m_entries; // registration order
	LabelId           m_next = 1;
	uint64_t          m_inversions = 0, m_dropped = 0, m_suppressed = 0;
	bool              m_order_writes = false;
};

// KEEL_CP_LABEL_ORDER env parser (default off).
[[nodiscard]] bool LabelOrderFromGetter(const char* (*get)(const char*)) noexcept;

// ---- the word policy (psm_labels.h Policy, NPS5_PSM_LABELS) ----
enum class Mode : uint8_t { Split, Auto };
enum class Action : uint8_t { CpNow, Timeline, BehindLabel };
enum class Writer : uint8_t { Unknown, Stream, Cpu };

struct PolicyStats {
	uint64_t cpu_now_reset = 0, cpu_now_class = 0, timeline = 0, behind = 0, cpu_words = 0, late_risk = 0, forgotten = 0;
};

class Policy {
public:
	explicit Policy(Mode mode = Mode::Split, bool reset_now = false) : m_mode(mode), m_reset_now(reset_now) {}
	[[nodiscard]] Mode GetMode() const { return m_mode; }
	void SetLimit(size_t words) { m_limit = words < 2 ? 2 : words; }
	// An end-of-pipe label targets the word (values may be clocks: never taken for CPU-written).
	void OnEndOfPipe(uint64_t address, uint32_t size, uint64_t value);
	// WRITE_DATA / DMA fill of 4 or 8 bytes. memory: the bytes now (used only when nothing is pending).
	Action OnStreamWrite(uint64_t address, uint32_t size, uint64_t value, uint64_t memory, bool eop_pending,
	                     bool gpu_written, bool timeline_pending, bool* new_cpu_word = nullptr);
	[[nodiscard]] Writer      Class(uint64_t address) const;
	[[nodiscard]] PolicyStats Stats() const { return m_stats; }
	[[nodiscard]] size_t      Words() const { return m_words.size(); }

private:
	struct Word {
		std::array<uint64_t, 4> values {};
		uint8_t  count = 0;
		bool     varying = false, end_of_pipe = false;
		Writer   writer = Writer::Unknown;
		uint64_t seen = 0;
	};
	Word& Touch(uint64_t address);
	Mode                               m_mode;
	bool                               m_reset_now;
	std::unordered_map<uint64_t, Word> m_words;
	PolicyStats                        m_stats;
	size_t                             m_limit = size_t {1} << 18;
	uint64_t                           m_clock = 0;
};

// ---- the engine: table + policy + the queued timeline labels, i.e. what psm_seam_sync.mm does around them ----
struct StreamWrite {
	uint64_t address = 0, value = 0;
	uint32_t size = 0;
	bool     gpu_written = false; // !mapped || renderer.is_gpu_written
	uint64_t memory = 0;          // guest bytes now; only needed when WantsMemory()
};

class Engine {
public:
	explicit Engine(Mode mode = Mode::Split, bool reset_now = false, bool order_writes = false) : m_policy(mode, reset_now) {
		m_table.SetOrderWrites(order_writes);
	}
	Table&        table() { return m_table; }
	const Table&  table() const { return m_table; }
	Policy&       policy() { return m_policy; }

	// Whether Decide needs the guest bytes (nothing pending over the word and memory not GPU-written).
	[[nodiscard]] bool WantsMemory(uint64_t address, uint32_t size, bool gpu_written) const;
	// DecideLabel (psm_seam_sync.mm 577): where a stream write of a 4/8 byte word goes.
	Action Decide(const StreamWrite& w, bool* new_cpu_word = nullptr);

	// End-of-pipe label of the packet (TryDeferLabel in split mode defers every one). In Auto mode the policy learns the word.
	LabelId OnEndOfPipe(uint64_t address, uint32_t size, uint64_t tick, uint64_t value);
	LabelId OnGdsEop(uint64_t address, uint32_t size, uint64_t tick) { return m_table.AddGds(address, size, tick); }
	// Action::BehindLabel for a DMA fill (DeferLabelWrite) or a WRITE_DATA deferred behind an overlapping visible label.
	LabelId OnBehind(uint64_t address, uint32_t size, uint64_t tick, uint64_t value);
	// Action::Timeline from a DMA fill: the GPU wrote it; the CP sees it at once, guests at completion.
	LabelId OnTimelineFill(uint64_t address, uint32_t size, uint64_t tick, uint64_t value) {
		return m_table.AddTimeline(address, size, tick, value);
	}
	// Action::Timeline from WRITE_DATA: the CP's view of older labels there is dropped now, the new label is queued
	// and only registered at the next tick boundary (g_pending_labels / RegisterPendingLabels).
	void QueueTimelineWrite(uint64_t address, uint32_t size, uint64_t value);
	[[nodiscard]] bool   HasQueued() const { return !m_queued.empty(); }
	[[nodiscard]] size_t Queued() const { return m_queued.size(); }
	// Register the queued ones at `tick`; returns the ids in order.
	size_t RegisterQueued(uint64_t tick, LabelId* ids = nullptr, size_t max_ids = 0);
	// Any CP write to guest memory (NoteCpWrite).
	uint32_t OnCpWrite(uint64_t address, uint64_t size) { return m_table.DropCpVisible(address, size); }

	// Where a WRITE_DATA that did not take the timeline goes: deferred behind a visible label (true), else written now.
	[[nodiscard]] bool WriteDataDefersBehind(uint64_t address, uint64_t bytes, bool split_write_data = true) const {
		return bytes <= 8 && split_write_data && m_table.CpVisibleOverlaps(address, bytes);
	}

private:
	struct QueuedWrite {
		uint64_t address, value;
		uint32_t size;
	};
	Table               m_table;
	Policy              m_policy;
	std::deque<QueuedWrite> m_queued;
};

// Flip label (CommandProcessor::DeferFlipLabel, G 6325; KYTY_LABEL_SPLIT_FLIPS default on): under split a flip's 4-byte label is
// deferred like any EOP label. deferred=false (dst null or split flips off): the caller writes it at record time
// (write_label_now). When `interrupt`, the caller raises the flip's interrupt after the label's write at completion.
struct FlipLabel {
	bool    deferred = false;
	LabelId id = 0;
};
FlipLabel DeferFlipLabel(Engine& e, uint64_t dst, uint32_t value, bool interrupt, uint64_t tick, bool split_flips = true);

} // namespace Keel::Cp::labels

#endif // KEEL_CP_LABELS_H_
