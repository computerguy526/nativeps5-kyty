#ifndef EMULATOR_SRC_COMMON_JOBDIAG_H_
#define EMULATOR_SRC_COMMON_JOBDIAG_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// NPS5_CRASH_JOBDIAG=1 (default off; local diagnostics, never in a release preset): a guest crash
// in a title's own job system (a use-after-reuse of a job array: the guest PC faults while loading
// through a pointer the job system already recycled) is explained by the order of kernel sync
// events that led to it. Generic, nothing is specific to one game.
//
//  - a lock-free per-process ring of the last N sceKernel sync events: thread, call, object,
//    argument, result, caller (the guest return address) and a nanosecond timestamp. Waits record
//    a Begin and an End, so a wait that never returned shows as an open Begin.
//  - NPS5_CRASH_JOBDIAG_PC=lo-hi (hex, 0x optional): when a guest fault's PC is inside the range,
//    the unhandled-fault report is preceded by the ring (oldest first), the rbp call chain of the
//    faulting thread and a hex dump around every register that points to readable memory, plus one
//    level of the pointers stored in the first words of those blocks (the job record and the
//    arrays it points to). Without the PC word any fault is dumped.
//  - NPS5_CRASH_JOBDIAG_RING=n (default 8192, rounded up to a power of two), NPS5_CRASH_JOBDIAG_MUTEX=1
//    also records mutex lock/unlock (high rate: shortens the history).
//  - NPS5_THREAD_DELAY_NAME=a,b + NPS5_THREAD_DELAY_US=n (independent of the switch above): a guest
//    thread whose name contains one of the substrings sleeps n microseconds before its entry
//    function runs, to widen a race window between producer and consumer threads.
namespace Common::JobDiag {

enum class Call : uint8_t {
	None,
	EvfWait,
	EvfPoll,
	EvfSet,
	EvfClear,
	EvfCancel,
	EqWait,
	EqTrigger,
	SemaWait,
	SemaPoll,
	SemaSignal,
	SemaCancel,
	CondWait,
	CondTimedwait,
	CondSignal,
	CondBroadcast,
	MutexLock,
	MutexUnlock,
	Usleep,
	Nanosleep,
	ThreadStart,
	ThreadExit,
	Count
};

// Begin/End bracket a call that can block; Point is a call that cannot.
enum class Phase : uint8_t { Point, Begin, End };

struct Event {
	uint64_t t_ns   = 0;
	uint64_t obj    = 0; // the sync object (event flag, queue handle, semaphore, cond, mutex)
	uint64_t arg    = 0; // bit pattern, ident, count, timeout (us) ...
	int64_t  result = 0; // return code (0 = OK) or an event count; Begin: 0
	uint64_t caller = 0; // guest return address of the call (0 = unknown)
	uint32_t tid    = 0;
	Call     call   = Call::None;
	Phase    phase  = Phase::Point;
	uint64_t seq    = 0; // 1-based position in the ring's history, set by Snapshot
};

[[nodiscard]] const char* CallName(Call call) noexcept;

// Lock-free multi-writer ring (a seqlock per slot): Push never blocks and never allocates;
// Snapshot, safe from a signal handler once its vector has been reserved, skips slots that are
// being rewritten.
class Ring {
public:
	explicit Ring(size_t capacity);
	~Ring();
	Ring(const Ring&)            = delete;
	Ring& operator=(const Ring&) = delete;

	[[nodiscard]] size_t   Capacity() const noexcept { return m_mask + 1; }
	[[nodiscard]] uint64_t Written() const noexcept { return m_head.load(std::memory_order_acquire); }

	void Push(const Event& event) noexcept;
	// Appends up to Capacity() events, oldest first.
	void Snapshot(std::vector<Event>& out) const;

private:
	struct Slot;
	Slot*                 m_slots;
	size_t                m_mask;
	std::atomic<uint64_t> m_head {0};
};

// --- process-wide switch and ring ----------------------------------------------------------------

extern std::atomic<bool> g_enabled;

[[nodiscard]] inline bool Enabled() noexcept {
	return g_enabled.load(std::memory_order_relaxed);
}
void SetEnabledForTests(bool on) noexcept;
[[nodiscard]] bool MutexEventsEnabled() noexcept;

void NoteSlow(Call call, Phase phase, uint64_t obj, uint64_t arg, int64_t result,
              uint64_t caller) noexcept;

// One relaxed load when off.
inline void Note(Call call, Phase phase, uint64_t obj, uint64_t arg = 0, int64_t result = 0,
                 uint64_t caller = 0) noexcept {
	if (Enabled()) [[unlikely]] {
		NoteSlow(call, phase, obj, arg, result, caller);
	}
}

// Remembers the name of a guest thread for the report (also called on rename).
void NoteThreadName(uint32_t tid, const char* name) noexcept;

// --- fault dump ----------------------------------------------------------------------------------

[[nodiscard]] bool ParseRange(const char* text, uint64_t* lo, uint64_t* hi) noexcept;

// Armed (switch on) and `pc` inside NPS5_CRASH_JOBDIAG_PC (every pc when the word is unset); the
// first matching fault only.
[[nodiscard]] bool ShouldDumpFault(uint64_t pc) noexcept;
void               ResetFaultLatchForTests() noexcept;

struct NamedValue {
	const char* name;
	uint64_t    value;
};

// Reads `size` bytes of the faulting process at `address`; false when not readable.
using ReadFn = bool (*)(uint64_t address, void* destination, size_t size);

struct FaultDumpOptions {
	size_t window_before  = 64;  // bytes dumped before a register's value
	size_t window_after   = 192; // ... and from it on
	size_t deref_words    = 16;  // pointer words scanned at the start of each window
	size_t deref_bytes    = 64;  // bytes dumped at each pointer found there
	size_t deref_max      = 48;  // pointers followed in total
	size_t chain_frames   = 16;  // rbp frames
	size_t ring_events    = 256; // newest events printed
};

[[nodiscard]] std::string FormatEvent(const Event& event);
[[nodiscard]] std::string FormatEvents(const std::vector<Event>& events, size_t newest);
[[nodiscard]] std::string FormatHexWindow(uint64_t address, const uint8_t* bytes, size_t size);
[[nodiscard]] std::string FormatRbpChain(uint64_t rbp, ReadFn read, size_t max_frames);
[[nodiscard]] std::string BuildFaultReport(uint64_t pc, uint64_t fault_address, uint64_t rbp,
                                           const NamedValue* registers, size_t register_count,
                                           ReadFn read, const std::vector<Event>& events,
                                           const FaultDumpOptions& options = {});

// Snapshots the process ring and builds the report for the live process.
[[nodiscard]] std::string BuildLiveFaultReport(uint64_t pc, uint64_t fault_address, uint64_t rbp,
                                               const NamedValue* registers, size_t register_count,
                                               ReadFn read);

// --- start delay ---------------------------------------------------------------------------------

// True when `thread_name` contains one of the comma-separated substrings in `names`.
[[nodiscard]] bool NameMatches(const char* names, const char* thread_name) noexcept;
// Microseconds NPS5_THREAD_DELAY_US asks this thread to wait before its entry runs (0 = none).
[[nodiscard]] uint32_t ThreadStartDelayUs(const char* thread_name) noexcept;

} // namespace Common::JobDiag

#endif // EMULATOR_SRC_COMMON_JOBDIAG_H_
