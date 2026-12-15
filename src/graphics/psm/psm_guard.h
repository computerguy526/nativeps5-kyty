#ifndef KYTY_GRAPHICS_PSM_PSM_GUARD_H_
#define KYTY_GRAPHICS_PSM_PSM_GUARD_H_

// psmetal guard: the last line of defence against a GPU hang that takes the window server down.
// Self-contained (Metal + libc only), any thread unless noted.
//
//  - Watch(cb) right before EVERY [cb commit] of the process: the guard tracks the buffer and adds
//    its own completion handler.
//  - A watchdog thread (100 ms period): while a buffer is in flight and none completed for
//    stop_ms -> MaySubmit() turns false (stop encoding/committing) until one does; for exit_ms ->
//    report + learned deny list + exit 88. Killing the process makes the kernel drop its GPU work
//    before the system's own GPU timeout reaches the window server. How long: StallTable, by the GPU's family.
//  - Any command buffer error other than a tolerated out-of-memory: MaySubmit() false at once,
//    report, exit 89 (86 when it is out of memory all the time). No retries.
//  - Why it left: one line in a file for the launcher (hybrid/exitReason.h, which has the codes too).
//  - Memory: MemoryOk() is false once the device has allocated more than mem_percent (80) of
//    recommendedMaxWorkingSetSize; the caller sheds caches / stops.
//  - Work budget per command buffer: AddWork(units) -> true when the open buffer should be
//    committed (split) before more is encoded; ResetWork() at commit.
//  - Clamps for counts that come from guest or GPU memory.
//  - Deny list: shaders noted with NoteShader() while a buffer was in flight at a stall or error
//    are appended to <dir>/psm_deny.learned and denied from the next start on.
//
// Env: NPS5_PSM_GUARD=0 (off; only in tests: psm_settings.h ApplySafety) · NPS5_PSM_GUARD_STOP_MS · NPS5_PSM_GUARD_EXIT_MS (over StallTable) ·
//      NPS5_PSM_GUARD_MEM_PCT · NPS5_PSM_GUARD_DIR (deny list + report; default NPS5_PSM_CACHE_DIR
//      or $HOME/.nps5/psm) · NPS5_PSM_GUARD_WORK (units a command buffer, default 4e9)
//      NPS5_PSM_GUARD_BLAME=oldest|strike (default off = today) · NPS5_PSM_GUARD_VERSION (learned entry version tag) ·
//      NPS5_PSM_GUARD_DENY_TTL_S (learned entry expiry in seconds, default 2592000 = 30d, 0 = none)
//      NPS5_PSM_GUARD_INJECT=fault:<n>|victim:<n> (box tests only): the n-th frame buffer is reported as failed

#include <cstddef>
#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::Psm::Guard {

struct Limits {
	uint32_t max_instances      = 1u << 16;  // instances of one draw
	uint32_t max_vertices       = 1u << 24;  // vertices/indices of one draw
	uint32_t max_draw_count     = 1u << 12;  // draws of one multi-draw
	uint32_t max_dispatch_axis  = 1u << 12;  // thread groups on one axis
	uint64_t max_dispatch_total = 1u << 22;  // thread groups of one dispatch
	uint32_t max_mesh_groups    = 1u << 16;  // mesh thread groups of one draw
};
[[nodiscard]] const Limits& GetLimits() noexcept;

// Clamps: return the value to use; `*clamped` counts (logged once per call site name).
[[nodiscard]] uint32_t ClampCount(const char* what, uint64_t value, uint32_t limit) noexcept;
// Draw: false = drop the draw (count 0 or absurd beyond clamping: index range outside the buffer).
[[nodiscard]] bool ClampDraw(uint32_t& vertices, uint32_t& instances) noexcept;
// Dispatch: clamps each axis and the product. false = drop (a zero axis).
[[nodiscard]] bool ClampDispatch(uint32_t& x, uint32_t& y, uint32_t& z) noexcept;
// An indexed draw's range against its index buffer: false = drop.
[[nodiscard]] bool IndexRangeOk(uint64_t first, uint64_t count, uint64_t index_size,
                                uint64_t buffer_bytes) noexcept;

// Work units of the open command buffer (a unit ~ one shader invocation: pixels x overdraw,
// vertices x instances, threads). True: commit before encoding more.
[[nodiscard]] bool AddWork(uint64_t units) noexcept;
void               ResetWork() noexcept;

// False while the guard stopped the renderer (stall, error): encode and commit nothing more.
[[nodiscard]] bool MaySubmit() noexcept;
// Recording thread, when MaySubmit() is false: waits until the stalled buffer completes (true: go on,
// nothing was lost) or the guard leaves the process. False: stopped for good (an error).
[[nodiscard]] bool AwaitRecovery() noexcept;
// Guest shader used by the open command buffer (recording thread; cheap, deduplicated per buffer;
// nothing without a guard).
void NoteShader(uint64_t guest_hash) noexcept;
// Built-in + NPS5_PSM_SHADER_DENY is psm_shader's; this is the learned list only.
[[nodiscard]] bool Denied(uint64_t guest_hash) noexcept;
// Lib/translator version tag written to learned deny entries (entries from other versions are ignored).
void SetVersionTag(const char* tag) noexcept;
[[nodiscard]] bool MemoryOk() noexcept;

// How long nothing may come back from the GPU before the guard stops and leaves, by the GPU's family (MTLGPUFamilyApple<n>).
// A family that has no row gets the least of every column. 1500 / 3000 were the limits of all of them until 2026-12-11;
// no row is above those.
//   7-9   M1 to M4. A compute job on an M4 Pro was ended by the SYSTEM between 0.4 and 1.4 s after the last good frame, so
//         1500 / 3000 is too late there. 750 / 1500, half of that, is NOT PROVEN ON THE M4: nobody has measured how long the
//         system waits there, and it was faster than 1.5 s once. All that is known: a stall of 1.5 s has never been seen in
//         a clean run on an M4 Pro (16 runs and a play of 26 minutes: the old stop at 1500 never spoke), so leaving then ends
//         nothing that would have gone on.
//   10    M5: stalls over 1.5 s went on by themselves.
//   11    M6: compute jobs of 2 s came back, and endless ones ran until the guard left at 3 s without a report of the system.
struct StallLimits {
	uint32_t stop_ms = 0, exit_ms = 0;
};
struct FamilyLimits {
	int         family;
	StallLimits limits;
};
inline constexpr int          NewestFamily = 11;
inline constexpr FamilyLimits StallTable[] = {
    {7, {750, 1500}}, {8, {750, 1500}}, {9, {750, 1500}}, {10, {1500, 3000}}, {11, {1500, 3000}},
};
[[nodiscard]] StallLimits StallLimitsOf(int family) noexcept;
// Work longer than the limits has been seen to come back on that family: the guard is the first to act there.
[[nodiscard]] constexpr bool StallLimitsProven(int family) noexcept { return family == 10 || family == 11; }
// The longest time (so far) in which no command buffer came back while one was out, in ms (no lock).
[[nodiscard]] uint64_t LongestStallMs() noexcept;

struct Stats {
	uint64_t watched = 0, completed = 0, errors = 0, oom = 0, clamps = 0, splits = 0;
	uint64_t max_stall_ms = 0, learned = 0;
	uint64_t recovered = 0;    // stalls that ended by themselves after the stop
	uint64_t open_shaders = 0; // noted for the buffer being recorded
	bool     stopped = false;
};
[[nodiscard]] Stats GetStats() noexcept;

enum class ErrorVerdict { NotGuarded = 0, Tolerated = 1, Fatal = 2 };
// A fatal GPU state that is not a command buffer's error (a timeout of the renderer's own): the guard's report of what
// is in flight, the learned deny entry as for a stall, exit 88. False without a guard: the caller's own exit.
bool Fatal(const char* why) noexcept;
// An error or a stall has decided that the process ends: nothing is committed any more, side buffers neither.
[[nodiscard]] bool Leaving() noexcept;

// Tests: the exit function (default _exit) and the clock can be replaced.
using ExitFn = void (*)(int code);
void SetExitForTest(ExitFn fn) noexcept;
// One watchdog step at time `now_ns` (tests drive it by hand with NPS5_PSM_GUARD_THREAD=0).
void StepForTest(uint64_t now_ns) noexcept;
// Bookkeeping without Metal (tests): a buffer committed / completed at `now_ns`.
uint64_t NoteCommitForTest(uint64_t now_ns) noexcept;
// A buffer of its own beside the one being recorded (uploads, dumps): Watch(cb, true).
uint64_t NoteSideCommitForTest(uint64_t now_ns) noexcept;
void     NoteCompleteForTest(uint64_t id, uint64_t now_ns, int error_code) noexcept;
// An error with its text (a victim is known by it) and one encoder; returns the ErrorVerdict as an int.
int      NoteErrorForTest(uint64_t id, uint64_t now_ns, int code, const char* description, const char* encoder = nullptr,
                          int encoder_state = 0) noexcept;
uint64_t NoteLabelledCommitForTest(uint64_t now_ns, const char* label) noexcept;
// The GPU's family, from the next ResetForTest on (0: not known).
void     SetFamilyForTest(int family) noexcept;
// Override wall-clock seconds for learned entry expiry (0: use real time()).
void     SetWallTimeForTest(int64_t now_s) noexcept;
[[nodiscard]] uint32_t StrikesForTest(uint64_t guest_hash) noexcept;
void     ResetForTest(const char* dir) noexcept;

#ifdef __OBJC__
// The device's MTLGPUFamilyApple<n>; 0: newer than every row of StallTable, or none of them.
[[nodiscard]] int AppleFamily(id<MTLDevice> device) noexcept;
// Once, before the first command buffer. Loads the learned deny list, starts the watchdog.
void Init(id<MTLDevice> device);
// Right before [cb commit]. Returns false when the buffer must NOT be committed (guard stopped).
// side: a buffer beside the one being recorded (texture uploads, dumps, clears of its own): the
// shaders noted so far and the work counted stay with the recorded buffer, whose draws they are.
// label: what a side buffer is, for the report ("psm uploads"); a static string.
[[nodiscard]] bool Watch(id<MTLCommandBuffer> cb, bool side = false, const char* label = nullptr);
// The same for a side buffer, which is committed even while the guard holds back frames (a stall may end, and others wait
// for it): false only when the process ends (Leaving).
[[nodiscard]] inline bool WatchSide(id<MTLCommandBuffer> cb, const char* label = nullptr) {
	return Watch(cb, true, label) || !Leaving();
}
// THE door for a command buffer that came back with an error, from any completion handler (psm_sync's and psm_device's
// run before the guard's own): once a buffer, whoever comes first. Tolerated: an out-of-memory within the allowance (32 a
// minute), go on. Fatal: the guard has stopped the renderer and leaves the process itself (89) with its report - at once
// when this buffer is the one at fault, within 250 ms when it is a victim of another's fault ("InnocentVictim": the
// report then names the buffer at fault if it reports in that time, and never denies a victim's shaders). The caller
// returns and does not exit. NotGuarded: no guard (NPS5_PSM_GUARD_ON=0): the caller's own handling.
[[nodiscard]] ErrorVerdict OnError(id<MTLCommandBuffer> done, const char* who);
// A test says that this buffer failed (NPS5_PSM_GUARD_INJECT): whoever looks at a buffer's status asks.
[[nodiscard]] bool Injected(id<MTLCommandBuffer> done) noexcept;
#endif

} // namespace Libs::Graphics::Psm::Guard

#endif // KYTY_GRAPHICS_PSM_PSM_GUARD_H_
