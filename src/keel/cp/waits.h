// SPDX-License-Identifier: GPL-2.0-only
// keel_cp waits: pure core of WAIT_REG_MEM compare, the CP-visible overlay, the wait journal (self-label idiom),
// the decision memory (front values + resolver journal), predication, COND_EXEC and conditional branch.
// Ported from Kyty (graphicsRun.cpp: TestWaitRegMemValue 1975, ExecWaitRegMemSized 2050-2200, CpDecide 255-575,
// SubmitThread 7300-7540, FrontKnown 7773, NoteLastLabel/IsSelfLabelWait 8064-8100, SetPredication 3604,
// ExecPredication 3644, ExecCondExec 7030, ExecBranch 7055; predicationDrain.h). Rules: keel-cp-labels-rules doc.
#ifndef KEEL_CP_WAITS_H_
#define KEEL_CP_WAITS_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

#include "keel/cp/labels.h"

namespace Keel::Cp::waits {

// ---- compare ----
// func 0 always, 1 <, 2 <=, 3 ==, 4 !=, 5 >=, 6 >; operands are of the wait's size (4 or 8 bytes), masked first.
// valid=false for func > 6 (Kyty: EXIT; here the caller names a bad-packet exit) and the result is false.
[[nodiscard]] bool Compare(uint64_t value, uint64_t ref, uint64_t mask, uint32_t func, uint32_t size, bool* valid = nullptr);

// ---- WAIT_REG_MEM against pending labels ----
struct WaitInput {
	uint64_t addr = 0, ref = 0, mask = 0;
	uint32_t func = 0, size = 4;
	uint64_t memory = 0;        // the value read by the decision path (journal / clean read / on_cpu_read + copy_out)
	bool     psm_prepass = true; // psm build: test the pending label value first (699493c6b)
	uint64_t current_tick = 0;  // the recording tick (flush rule)
};
struct WaitEval {
	bool     passed = false, valid = true;
	uint64_t value = 0;           // the value the decision used
	bool     overlay = false;     // a pending label's value was used
	uint64_t label_tick = 0;      // on failure: newest pending label tick over the word (0 none)
	bool     flush = false;       // on failure: submit the recording first (label_tick >= current_tick)
};
// Marks the labels as waited when the pass came through a visible label.
[[nodiscard]] WaitEval EvalWaitRegMem(labels::Table& labels, const WaitInput& in);

// ---- wait journal: the "wait for the label this stream just wrote" idiom (KYTY_CP_WAIT_JOURNAL=1) ----
// The front answers such a wait without stopping its parse; the resolver still waits in order.
class SelfLabel {
public:
	// Any submission start (graphicsRun.cpp 7950).
	void Reset() { m_known = false; }
	// EVENT_WRITE_EOP / RELEASE_MEM with a CP write range; `data_label` = the plain-data forms (source 2, or source 1
	// in the 32-bit event-type-4 form; RELEASE_MEM data_sel 1/2). Not GDS reads, not the clock.
	void NoteLabel(uint64_t begin, uint64_t size, uint64_t value, bool data_label);
	// Any other CP write (WRITE_DATA, DMA, const RAM, clock, flip label, ...): not the plain idiom any more.
	void NoteOtherWrite() { m_known = false; }
	[[nodiscard]] bool IsSelfWait(uint64_t addr, uint32_t size, uint64_t ref, uint64_t mask, uint32_t func) const;
	[[nodiscard]] bool Known() const { return m_known; }

private:
	bool     m_known = false;
	uint64_t m_begin = 0, m_value = 0;
	uint32_t m_size = 0;
};

// ---- decision memory ----
// Front values (KYTY_CP_DECISION_MEMORY bit 2, default OFF in every live profile): CP writes emitted since the last
// stop whose values are known; answer lockstep reads without stopping.
class FrontValues {
public:
	void NoteWrite(uint64_t begin, uint64_t end, const void* bytes, uint32_t size, bool label); // bytes may be null: unknown
	// All of [address, address+size) is decided by known values: true and dst filled. *pending: some value overlaps.
	// allow_labels: plain label data counts (waits only). size > 64: never.
	[[nodiscard]] bool Known(uint64_t address, uint64_t size, void* dst, bool allow_labels, bool* pending) const;
	void Clear() { m_v.clear(); }
	[[nodiscard]] size_t Count() const { return m_v.size(); }

private:
	struct V {
		uint64_t begin = 0, end = 0;
		bool     known = false, label = false;
		uint8_t  value[64] {};
	};
	std::vector<V> m_v;
};

// Resolver journal (bit 1, default OFF): values of CP writes put on the GPU timeline; 64 entries; a newer write drops
// the older ones it overlaps; a lookup needs every byte covered by entries nothing wrote over (`unwritten`).
class Journal {
public:
	using UnwrittenFn = bool (*)(void* ctx, uint64_t address, uint32_t size);
	void Record(uint64_t address, const void* data, uint64_t size);
	void Forget(uint64_t address, uint64_t size); // any CP write (NoteCpWrite)
	[[nodiscard]] bool Lookup(uint64_t address, uint64_t size, void* dst, UnwrittenFn unwritten, void* ctx);
	[[nodiscard]] size_t Valid() const;
	[[nodiscard]] uint64_t Large() const { return m_large; }

private:
	struct E {
		uint64_t address = 0;
		uint32_t size = 0;
		bool     valid = false;
		uint8_t  value[64] {};
	};
	static constexpr size_t N = 64;
	E        m_e[N];
	size_t   m_next = 0;
	uint64_t m_large = 0;
};

// ---- predication ----
// KYTY_PREDICATION_NO_DRAIN: 0 always drain on wait_op, 1 never, 2 drain unless no label covers it and a clean read worked.
[[nodiscard]] int  ParseNoDrain(const char* text) noexcept;
[[nodiscard]] bool ShouldDrain(int mode, bool wait_op_set, bool deferred_label, bool clean_read) noexcept;

struct BoolPredicate {
	bool drain = false;       // flush the GPU and wait before reading
	bool wait_labels = false; // after the drain: run the completion runner's label writes before the read
};
// Memory (bool) predication, op 0x03. journal_known: decision-memory bit 1 holds the value (no label over it).
[[nodiscard]] BoolPredicate PlanBoolPredicate(int no_drain_mode, bool wait_op, bool label_pending, bool clean_read,
                                              bool journal_known, bool journal_enabled);
// Occlusion predicate, op 0x01: sums end-begin of 16 DBs (32 qwords: begin, end pairs), needs bit 63 of both.
struct OcclusionResult {
	bool     ready = false;
	uint64_t value = 0;
	bool     retry = false; // not ready and wait_op == 0 (PM4: 0 = wait): suspended, retried
};
[[nodiscard]] OcclusionResult OcclusionPredicate(const uint64_t results[32], uint32_t wait_op);
// condition 0: skip if value != 0; 1: skip if value == 0. valid=false otherwise.
[[nodiscard]] bool PredicateSkip(uint32_t condition, uint64_t value, bool* valid = nullptr);

// The front's predicate flag (SET_PREDICATION op 0 clears; a result sets; a suspended one leaves it).
class Predicate {
public:
	void Clear() { m_skip = false; }
	void Set(bool skip) { m_skip = skip; }
	// A packet with header bit 0 set is skipped while the flag is on (graphicsRun.cpp 3374).
	[[nodiscard]] bool SkipsPacket(uint32_t header) const { return (header & 1u) != 0 && m_skip; }
	[[nodiscard]] bool Skip() const { return m_skip; }

private:
	bool m_skip = false;
};

// ---- COND_EXEC and branch ----
[[nodiscard]] inline bool CondExecValue(uint32_t dword) { return dword != 0; }
// Conditional INDIRECT_BUFFER: taken when the 64-bit compare passes.
[[nodiscard]] bool BranchTaken(uint64_t value, uint64_t ref, uint64_t mask, uint32_t func, bool* valid = nullptr);

// ---- wait / producer trace ring (KEEL_CP_WAIT_TRACE, default off) ----
enum class WaitTraceOp : uint8_t {
	None = 0,
	Step,
	LabelReg,
	LabelComplete,
	WaitPass,
	WaitFail,
	SliceEnd,
	FenceHold,
	FenceTimeout,
	SchedReleaseHeld,
	SchedFlushCarry,
};
[[nodiscard]] const char* WaitTraceOpName(WaitTraceOp op) noexcept;

struct WaitTraceEntry {
	uint64_t    seq             = 0;
	uint64_t    sub             = 0;
	uint64_t    packet          = 0;
	uint64_t    addr            = 0;
	uint64_t    value           = 0;
	uint64_t    ref             = 0;
	uint64_t    label_id        = 0;
	uint64_t    tick            = 0;
	uint64_t    frame_fence     = 0;
	uint64_t    oldest_inflight = 0;
	uint64_t    inversions      = 0;
	uint32_t    q               = UINT32_MAX;
	WaitTraceOp op              = WaitTraceOp::None;
	uint8_t     write_guest     = 0;
	uint8_t     owed            = 0;
	uint8_t     ask             = 0;
	uint8_t     answer          = 0; // 0 none, 1 Commit, 2 Hold, 3 Wait
	uint8_t     held            = 0;
	uint8_t     carry           = 0;
	uint8_t     aux             = 0; // optional sub-kind (e.g. OpKind for Step, label kind for LabelReg/Complete)
};
static_assert(std::is_trivially_copyable_v<WaitTraceEntry>);

// Thread-local execution context populated on the recorder thread only when wait tracing is enabled.
struct WaitTraceContext {
	uint32_t q               = UINT32_MAX;
	uint64_t sub             = 0;
	uint64_t packet          = 0;
	uint64_t frame_fence     = 0;
	uint64_t oldest_inflight = 0;
};
[[nodiscard]] WaitTraceContext& CurrentWaitTraceContext() noexcept;

// Bounded, lock-free multi-producer ring buffer (atomic-word seqlock slots: TSan-clean, safe from recorder + completion threads).
class WaitTraceRing {
public:
	static constexpr size_t kDefaultCapacity = 4096;
	static constexpr size_t kEntryWords      = (sizeof(WaitTraceEntry) + sizeof(uint64_t) - 1) / sizeof(uint64_t);

	explicit WaitTraceRing(size_t capacity = kDefaultCapacity);
	WaitTraceRing(const WaitTraceRing&)            = delete;
	WaitTraceRing& operator=(const WaitTraceRing&) = delete;

	void Record(const WaitTraceEntry& e) noexcept;
	// Copies up to `max_out` newest consistent entries in chronological order (oldest -> newest).
	size_t Snapshot(WaitTraceEntry* out, size_t max_out) const noexcept;
	void   Reset() noexcept;

	[[nodiscard]] uint64_t TotalRecorded() const noexcept { return m_write.load(std::memory_order_acquire); }
	[[nodiscard]] size_t   Capacity() const noexcept { return m_mask + 1; }

private:
	struct Slot {
		std::atomic<uint64_t> seq {0}; // 0 empty, odd writing, even 2*(idx+1) published
		std::atomic<uint64_t> words[kEntryWords] {};
	};
	std::unique_ptr<Slot[]> m_slots;
	size_t                  m_mask = 0;
	std::atomic<uint64_t>   m_write {0};
};

// Format one WaitTraceEntry into `out` (returns snprintf length).
int FormatWaitTraceEntry(const WaitTraceEntry& e, char* out, size_t cap) noexcept;

namespace detail { extern std::atomic<WaitTraceRing*> g_wait_trace; }
// Fast path: one relaxed atomic pointer load; nullptr when KEEL_CP_WAIT_TRACE is off (0 heap allocation when off).
[[nodiscard]] inline WaitTraceRing* ActiveWaitTrace() noexcept {
	return detail::g_wait_trace.load(std::memory_order_relaxed);
}
[[nodiscard]] inline bool WaitTraceEnabled() noexcept { return ActiveWaitTrace() != nullptr; }
[[nodiscard]] bool        WaitTraceFromGetter(const char* (*get)(const char*)) noexcept;
void                      EnableWaitTrace(bool on) noexcept;
// Tests: install a custom ring (e.g. small capacity for wrap tests) or nullptr to disable.
void                      SetActiveWaitTrace(WaitTraceRing* ring) noexcept;

// ---- pending producer/wait PM4 packet scanner (used by ReportStuck under KEEL_CP_WAIT_TRACE=1) ----
enum class PendingPacketKind : uint8_t {
	WaitRegMem32,
	WaitRegMem64,
	EventWriteEop,
	EventWriteEos,
	ReleaseMem,
	WriteData,
	DmaData,
	MemSemaphore,
	Flip,
};
[[nodiscard]] const char* PendingPacketKindName(PendingPacketKind k) noexcept;

struct PendingPacket {
	PendingPacketKind kind      = PendingPacketKind::WaitRegMem32;
	uint32_t          offset_dw = 0;
	uint32_t          size      = 0;
	uint32_t          func      = 0; // WAIT_REG_MEM func or MEM_SEMAPHORE op
	uint64_t          addr      = 0;
	uint64_t          value     = 0; // write value or wait ref
};
// Scans up to `max_packets` PM4 packets in `words[0..dwords)` for pending producers/waits. Bounded and read-only.
size_t ScanPendingProducers(const uint32_t* words, size_t dwords, PendingPacket* out, size_t max_out,
                            size_t max_packets = 256) noexcept;

} // namespace Keel::Cp::waits

#endif // KEEL_CP_WAITS_H_
