#ifndef KYTY_GRAPHICS_PSM_SYNC_H_
#define KYTY_GRAPHICS_PSM_SYNC_H_

// psm: the GPU timeline (ticks), completion operations (labels, interrupts, flips), barriers,
// DMA/WRITE_DATA/GDS work and CPU readback waits of the direct Metal renderer.
//
// Timeline model (the semantics of host_gpu's CommandScheduler + MasterSemaphore, so guest_gpu's
// label/interrupt/flip code works unchanged on it):
//  - a tick is one MTLCommandBuffer. CurrentTick() is the tick of the buffer being recorded
//    (starts at 1), KnownGpuTick() the newest tick whose buffer and all older ones completed.
//  - the encoder owner (psm_device) calls OnCommit(cb) right before [cb commit]: it advances the
//    tick and adds the completed handler (error check, completion).
//  - a priority operation (label write, EOP interrupt, flip completion) deferred while tick T
//    records runs on the completion runner thread once T completed, in FIFO order. Never early.
//  - a normal operation (resource retirement) runs on the recording thread, popped by
//    PopReadyOperations()/PopPendingOperations().
// Diagnosis switches: NPS5_PSM_LEAD_MAX=<n> (psm_lead.h), NPS5_PSM_SERIAL=1 (every flush waits for the GPU: the CPU never overwrites
// memory the GPU still reads), NPS5_PSM_SYNC_ALL=1 (no overlap of encoders), NPS5_PSM_FENCES=0.
// All functions: recording (GPU) thread unless noted "any thread".

#include "common/uniqueFunction.h"
#include "graphics/psm/psm_flush.h"
#include "graphics/psm/psm_order.h"

#include <atomic>
#include <cstdint>
#include <functional>
#include <span>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::Psm::Sync {

enum class WaitReason : uint8_t {
	CpuRead,   // a CPU read of bytes the GPU writes in an uncompleted tick
	CpuWrite,  // a CPU write that must wait for GPU readers
	Tick,      // an explicit Wait(tick) (fences, guest waits)
	Idle,      // WaitIdle: SubmitDone, Finish
	LeadBound, // CP lead / ring back-pressure
	Upload,    // upload ring full
	Gds,       // GDS read by the CP
	Unmap,     // guest memory unmapped/remapped under pending GPU work
	Shutdown,
	Count
};
enum class FlushCause : uint8_t {
	SliceEnd,
	Eop,
	Flip,
	CpuRead,
	ProxyLabel,
	Finish,
	Wait,
	Other,
	Pass, // before a pass, the GPU has little left (psm_flush.h)
	Dry,  // before a draw, the GPU has nothing left
	Count
};
enum class BarrierKind : uint8_t {
	GfxEop,         // EVENT_WRITE_EOP/RELEASE_MEM of the graphics queue
	ComputeRelease, // RELEASE_MEM of a compute queue
	AcquireMem,     // ACQUIRE_MEM / SURFACE_SYNC
	CsPartialFlush,
	PsPartialFlush,
	DmaSync, // DMA_DATA CP_SYNC
	All,
	Count
};
// Attribution only; same completion boundary.
enum class OpKind : uint8_t { Generic, EopInterrupt };

// --- life cycle -------------------------------------------------------------------------------
void Initialize(); // after psm_device has its MTLDevice/MTLCommandQueue
void Shutdown();   // commits, waits for every tick, runs every operation, joins the runner

// --- ticks (any thread for the getters) -------------------------------------------------------
[[nodiscard]] uint64_t CurrentTick() noexcept;
[[nodiscard]] uint64_t KnownGpuTick() noexcept;
[[nodiscard]] inline bool IsFree(uint64_t tick) noexcept { return KnownGpuTick() >= tick; }
// Committed ticks the GPU has not completed.
[[nodiscard]] uint64_t Backlog() noexcept;
// The front end reads the ticks inline (MasterSemaphore): these two follow them exactly. Null: none.
void SetTickMirror(std::atomic<uint64_t>* current, std::atomic<uint64_t>* completed) noexcept;
// The same for "a render pass is open" (CommandBuffer::ActiveRenderingSerial: the front end's
// submit rules do not flush inside a pass).
void SetPassMirror(bool* open, uint64_t* serial) noexcept;
// Which thread records (the seam: GuestGpu::IsGpuThread). Any other thread that waits for the open
// tick cannot commit it: it waits (at most 100 ms) for the recording thread to.
void SetRecordingThreadCheck(bool (*is_recording_thread)()) noexcept;
// What Flush and Wait call first: the calling thread's queued draws are recorded (psm_stage.h).
void SetDrawDrain(void (*drain)()) noexcept;
// psm_records, psm_early: told of guest memory that the GPU writes (before what writes it is recorded), of writes of which
// nobody knows where they go, of memory that a binding reads, and when a packet's own GPU write has been recorded. The
// recording thread. Any of them may be null.
struct MemoryHooks {
	void (*wrote)(uint64_t address, uint64_t size) = nullptr;
	void (*wrote_anywhere)()                       = nullptr;
	void (*reads)(uint64_t address, uint64_t size) = nullptr;
	void (*packet_wrote)()                         = nullptr;
};
void AddMemoryHooks(const MemoryHooks& hooks) noexcept; // two at most
// Operations deferred behind queued draws: queued() counts the draws the calling thread has queued
// (0: not the thread that queues); recording() is the number, from 1, of the draw the calling thread
// records for it (UINT64_MAX: none). A commit in the middle of draw n moves the operations deferred
// behind it to the next tick, which holds the rest of the draw.
void SetDrawOrder(uint64_t (*queued)(), uint64_t (*recording)()) noexcept;
// Queued draws that write guest memory (null: none): OnCpuRead and GpuWritePending call settle
// first, which has them recorded when it is the calling thread that queued them and one of them
// may write the range.
void SetQueuedWrites(void (*settle)(uint64_t address, uint64_t size)) noexcept;
// Commits the open command buffer when it holds commands or an operation waits for its tick
// (force: always). Returns the newest committed tick.
uint64_t Flush(FlushCause cause, bool force = false);
// Blocks until `tick` completed; flushes first when it is the open one. Counted by reason.
void Wait(uint64_t tick, WaitReason reason);
void WaitIdle(WaitReason reason = WaitReason::Idle); // Flush + wait + priority ops + pending ops
// Grows with everything recorded or deferred (recording thread): unchanged = nothing happened.
[[nodiscard]] uint64_t Activity() noexcept;
// Waits at most `us` for any tick to complete (a held flush polling the GPU's progress).
void WaitProgress(uint32_t us);
// KYTY-style split: submit the frame's work (SubmitDone) without waiting.
inline void SubmitDone() { (void)Flush(FlushCause::SliceEnd); }
// NPS5_PSM_FRAME_DONE=1 (off; on with NPS5_PSM_NATIVE_MESH_INDIRECT=3, without whose wait in the middle of a frame all
// of it is exposed and not only its end): a game's end of frame (sceAgcSuspendPoint) also waits until the GPU has finished the
// frame it waits for. Without it that frame's packets have only been read: a game that takes the frame's memory back
// then overwrites what the GPU has not read yet, the end of the frame first (what is drawn last, a HUD).
[[nodiscard]] bool     FrameDoneWaits() noexcept;
[[nodiscard]] const std::atomic<uint64_t>* CompletedTickWord() noexcept; // what KnownGpuTick reads, to read inline
[[nodiscard]] uint64_t RecordedTick() noexcept; // recording thread: the tick that ends what is recorded now
void                   WaitFrameDone(uint64_t tick);
// A fatal command-buffer error was seen (timeout, page fault...): nothing more is committed.
[[nodiscard]] bool DeviceLost() noexcept;

// --- completion operations --------------------------------------------------------------------
void DeferPriorityOperation(Common::UniqueFunction<void>&& op, OpKind kind = OpKind::Generic);
void DeferOperation(Common::UniqueFunction<void>&& op);
void PopReadyOperations();    // never waits
void PopPendingOperations();  // each first waits for the priority operations of its tick
void DrainPriorityOperations();
void WaitPriorityOperations(uint64_t tick);
[[nodiscard]] bool CurrentTickHasPriorityWork() noexcept;
[[nodiscard]] bool InDeferredOperation() noexcept; // any thread: on the completion runner
// Called on the runner after every priority operation (NotifyGpuProgress).
using ProgressHook = void (*)(void* context);
void SetProgressHook(ProgressHook hook, void* context);

// --- barriers ---------------------------------------------------------------------------------
// A guest sync point: GPU work recorded before it is ordered before GPU work recorded after it.
// Metal's own hazard tracking does not see untracked/no-copy buffers reached through pointers, so
// this ends the current compute encoder's concurrency group (memory barrier) or, across encoder
// types, makes the next encoder wait on the previous ones' fence.
void Barrier(BarrierKind kind);

// --- CP memory packets -------------------------------------------------------------------------
// DMA_DATA. Addresses are guest addresses, or GDS byte offsets with the *_gds flag. Executed on
// the CPU at once when no recorded, uncompleted GPU work touches either range; else on the GPU
// timeline.
void FillBuffer(uint64_t dst, uint64_t bytes, uint32_t value, bool dst_gds);
// A fill psm makes itself (not a guest packet: no metadata or surface rules), always on the GPU timeline behind what is
// recorded (HtileExpand: the words the depth block would have left). False: the memory is not mapped.
bool FillOwn(uint64_t dst, uint64_t bytes, uint32_t value);
// A label-sized fill behind uncompleted GPU work, with CP-visible labels (KYTY_LABEL_MODE=split):
// recorded on the GPU timeline WITHOUT marking the bytes as GPU-written, so that the command
// processor's own wait on the label does not drain the GPU (it takes the value from the deferred
// label the caller registers) while guest threads see it in order. False: nothing was recorded.
[[nodiscard]] bool LabelFill(uint64_t dst, uint64_t bytes, uint32_t value);
void CopyBuffer(uint64_t dst, uint64_t src, uint64_t bytes, bool dst_gds, bool src_gds);
// An occlusion query's counters (EVENT_WRITE ZPASS_DONE), which are answered without the GPU: `value` into 16 qwords 16
// bytes apart. True: recorded on the GPU timeline, because a recorded write covers that memory (the game's own clear of
// the query, which would come after a write by the CPU and make everything invisible). False: the caller writes them.
// NPS5_PSM_QUERY_ORDER=0: always false.
[[nodiscard]] bool QueryResult(uint64_t address, uint64_t value);
// The answers recorded so far, before what follows may read them: a dispatch, a label, the end of the command buffer.
void FlushQueryResults();
// NPS5_PSM_QUERY_BATCH=1 (off): a WRITE_DATA of zeros over memory that has held a query's counters (the game's clear of
// the query) waits with the answers, and FlushQueryResults writes all of it with one kernel. Without it a level that asks
// thousands of queries a frame has a kernel for every clear. The command processor's thread, before ExecuteOp's
// DrawPacket; true: queued, the packet drains nothing, and TakeQueryClear says so to its TryWriteDataGpu.
[[nodiscard]] bool QueueQueryClear(uint64_t dst, const void* data, uint64_t bytes);
[[nodiscard]] bool TakeQueryClear(uint64_t dst, uint64_t bytes) noexcept;
// WRITE_DATA: true when the bytes were recorded on the GPU timeline (the destination is written by
// uncompleted GPU work); false: the caller writes them with the CPU now.
[[nodiscard]] bool TryWriteDataGpu(uint64_t dst, const void* data, uint64_t bytes);

// --- CPU readback -----------------------------------------------------------------------------
// Before the CP or a fault handler reads [address, +size) with the CPU: waits for the tick that
// last wrote it on the GPU, if that tick has not completed. Returns whether it waited.
bool OnCpuRead(uint64_t address, uint64_t size);
// Whether uncompleted GPU work writes the range (no wait; any thread).
[[nodiscard]] bool GpuWritePending(uint64_t address, uint64_t size) noexcept;
// The uncompleted tick that last wrote the range on the GPU (known writes only, no pointer stores), 0: none (no wait).
[[nodiscard]] uint64_t PendingWriteTick(uint64_t address, uint64_t size) noexcept;
// The binder: a recorded stage stores through guest pointers, to any range until its tick
// completed. Both functions above then count the read ("ptr <reads>/<ticks>" in the sync line:
// <ticks> is how many waits it would cost). They treat it as GPU-written only with
// NPS5_PSM_PTR_WAIT=1 (default 0: such a read may see bytes the GPU has not written yet).
void NotePointerWrites();

// --- GDS --------------------------------------------------------------------------------------
inline constexpr uint64_t GdsBytes = 64u * 1024u;
[[nodiscard]] uint8_t*    GdsData() noexcept; // CPU view of the shared GDS buffer
void                      ReadGds(uint32_t* dst, uint32_t dw_offset, uint32_t dw_count); // waits
void                      NoteGdsUse(); // the binder: a recorded shader uses GDS
// The range as it is at this point of the recording (copied on the GPU timeline), for a CPU that
// reads it once CurrentTick() has completed and then gives it back (ReleaseGds, any thread).
// nullptr: not possible now (ReadGds it is).
const uint8_t* SnapshotGds(uint32_t dw_offset, uint32_t dw_count);
void           ReleaseGds(const uint8_t* data) noexcept;

// --- hazard tracking (binder side) ------------------------------------------------------------
// Called by the binder for every guest range a draw/dispatch reads or writes. Serial encoders need
// no barrier from it; it feeds the write-tick map (OnCpuRead) and, with NPS5_PSM_CONCURRENT=1, the
// memory barriers of concurrent compute encoders.
void NoteGpuRead(uint64_t address, uint64_t size);
void NoteGpuWrite(uint64_t address, uint64_t size);
void NoteImageAccess(uint64_t address, bool write); // concurrent compute encoders only
// NPS5_PSM_HOLD_DISPATCH=1 (off): a dispatch whose accesses are all known does not cut the render pass that is open:
// it is held, and encoded when the pass has ended. Whatever may see what it writes, or changes what it reads, has it
// encoded first, which ends the pass: a range or an image of a draw or of another dispatch (NoteGpuRead, NoteGpuWrite,
// NoteImage, HeldWrites), any other encoder, a commit.
[[nodiscard]] bool MayHoldDispatch() noexcept; // the one whose resources were resolved last (BeginDispatchRanges)
// Why a dispatch that came while a pass was open (HoldWanted) was not held, counted on the sync line ("hold-no").
enum class HoldNo : uint8_t { Plan, Full, Unknown, Indirect, Timed, Pointers, Tick, Busy, Count };
[[nodiscard]] bool HoldWanted() noexcept; // the word is on and a pass is open
void               NoteHoldRefused(HoldNo why) noexcept;
// NPS5_PSM_HOLD_ACROSS=<n> (off; with HOLD_DISPATCH=1): up to n (2..64) dispatches stay held when the next render pass
// begins, not only inside one: the passes that only a dispatch between them keeps apart run first, the dispatches go
// into one compute encoder when something touches what they use (or n are held). The pass begins without them when its
// attachments (HeldClearOfPass) are nothing that a held dispatch reads or writes: the image itself, or the guest memory
// of it. Doubt keeps the old flush at the pass begin.
[[nodiscard]] uint32_t HoldAcross() noexcept; // 0: off
[[nodiscard]] bool     HeldClearOf(const void* image, uint64_t address, uint64_t bytes) noexcept;
void                   NoteHeldAcross() noexcept; // a pass began and the held ones stayed
[[nodiscard]] bool HoldsDispatches() noexcept;
[[nodiscard]] bool HeldWrites(uint64_t address, uint64_t size) noexcept;
// An image the GPU writes is bound (image: its allocation).
void NoteImage(const void* image, bool write);
// What is being resolved reads what later draws of the open pass may write: it is not held.
void NeedsPassEnd() noexcept;
#ifdef __OBJC__
// What encodes it: once, in a compute encoder of the same tick.
void HoldDispatch(std::function<void(id<MTLComputeCommandEncoder>)> encode);
#endif
// The open render pass stores to buffers or images from a shader (the next encoders' vertex and
// compute stages then wait for its fragment stage; a guest barrier splits the pass).
void NotePassWritesMemory();
// A vertex/mesh stage samples images: later passes' vertex stages wait for every earlier pass.
// NPS5_PSM_WAIT_ORDER=1 (off): the command processor passed a wait on a label whose GPU work has not completed
// (psm_order.h WaitOrder): the passes that follow wait for everything recorded before them. Any thread.
void NoteWaitPassedAhead() noexcept;
void NoteVertexReadsImages();
// NPS5_PSM_VERTEX_WAIT=1 (off; 2: on and off in turns of 200 presents, to measure it in one run: the
// sync line's "vertex waits" tells the blocks apart): not all later passes, only a pass whose own vertex stage samples an
// image an earlier pass drew that vertex stages are not ordered behind anyway (they are behind every
// compute and blit encoder and every pass that stored to memory).
// The mark of an image that is being written: the encoder that does, or an older one's + 1.
[[nodiscard]] uint64_t ImageWriteMark() noexcept;
// Before BeginOrContinue, for a draw whose vertex stage samples an image of this mark (UINT64_MAX: not
// known). True: the open pass must end first, the next one waits.
[[nodiscard]] bool VertexSamples(uint64_t mark) noexcept;
// The pass that is about to begin waits (psm_pass: one that had to before).
void AskVertexWait() noexcept;
// NPS5_PSM_VERTEX_WAIT=3 (off; 4: 1 and 3 in turns of 200 presents): a pass's vertex stages wait only for the
// encoders that wrote what they read, not for every compute and blit encoder before it: dispatches and the passes
// between two heavy passes then run beside the vertex work of the second. The encoders still end in their order, so
// the newest such encoder is all there is to wait for (psm_order.h). The sync line's "vertex order" counts the
// passes by what they waited for.
enum class VertexWhy : uint8_t { Range, Input, Index, Arguments, Image, Pointer, Mesh, Store, Count };
[[nodiscard]] bool     TracksWrites() noexcept;   // 3 or 4: the marks below are kept
[[nodiscard]] bool     OrdersVertices() noexcept; // for the passes of this turn
// The newest encoders that may have written the range.
[[nodiscard]] Mark     WriteMark(uint64_t address, uint64_t size) noexcept;
[[nodiscard]] Mark     MemoryMark() noexcept; // ... any memory
[[nodiscard]] uint64_t BlitMark() noexcept;   // the newest blit encoder (textures filled on the GPU timeline)
// The open pass wrote an image of this mark itself: it ends before a vertex stage samples it.
[[nodiscard]] bool WrittenInPass(uint64_t mark) noexcept;
// NPS5_PSM_COMPUTE_WAIT=1 (off; 2: in turns of 200 presents; only with NPS5_PSM_VERTEX_WAIT=3): a compute encoder
// waits only for the encoders that wrote what its kernels read, or touched what they overwrite, not for everything
// before it: a frame's first kernels then run beside the end of the frame before. Such a loose encoder (psm_order.h)
// has kernels only whose buffers are all known and that write no images; anything else gets a strict one.
struct DispatchUse {
	bool     strict         = false; // it may not be loose
	bool     reads_anywhere = false; // through pointers
	bool     images         = false; // it reads some
	uint64_t images_mark    = 0;     // StageBindings::images_mark
};
// A dispatch whose resources are resolved (BeginDispatchRanges): ComputeEncoder() then gives it the kind it gets.
void PlanDispatch(const DispatchUse& use);
void EndDispatchRanges() noexcept; // it is encoded, or left out
// psm_device's ComputeEncoder(): whether what is asked for may be loose (asked once), whether the open one will do,
// and the next that begins is loose.
[[nodiscard]] bool TakeLoose() noexcept;
[[nodiscard]] bool KeepsCompute(bool loose) noexcept;
void               BeginsLoose() noexcept;
// A draw reads the range otherwise than NoteGpuRead knows; it is encoded (reads_anywhere: through pointers, too).
void NoteDrawRead(uint64_t address, uint64_t size);
void DrawEncoded(bool reads_anywhere);

// --- statistics -------------------------------------------------------------------------------
struct Stats {
	uint64_t flushes[static_cast<int>(FlushCause::Count)] {};
	uint64_t waits[static_cast<int>(WaitReason::Count)] {};
	uint64_t wait_ns[static_cast<int>(WaitReason::Count)] {};
	uint64_t barriers[static_cast<int>(BarrierKind::Count)] {};
	uint64_t flushes_held    = 0; // slice ends that stayed open while the GPU was busy
	uint64_t encoder_splits  = 0; // encoder ends a barrier caused
	uint64_t memory_barriers = 0; // in-encoder memory barriers
	uint64_t commits         = 0;
	uint64_t fills_cpu = 0, fills_gpu = 0, fills_held = 0, copies_cpu = 0, copies_gpu = 0, writes_gpu = 0, writes_cpu = 0, label_fills = 0;
	uint64_t query_results = 0, query_flushes = 0; // NPS5_PSM_QUERY_ORDER
	uint64_t query_clears = 0;                     // NPS5_PSM_QUERY_BATCH
	uint64_t gpu_ns     = 0; // sum of GPUEndTime - GPUStartTime
	uint64_t cb_errors  = 0;
	uint64_t ptr_reads = 0, ptr_ticks = 0; // NotePointerWrites
	// Passes whose vertex stages waited for all earlier passes; that stored to memory; draws whose
	// vertex stage samples an image the GPU writes, and those whose image was not ordered yet.
	uint64_t vertex_waits = 0, memory_passes = 0, vertex_samples = 0, vertex_needs = 0;
	// NPS5_PSM_VERTEX_WAIT=3: passes whose vertex stages waited for nothing, for an encoder older than the
	// newest that stored to memory, for that one or a later one, and why the latter (VertexWhy).
	uint64_t order_none = 0, order_older = 0, order_newest = 0, order_why[static_cast<int>(VertexWhy::Count)] {};
	// NPS5_PSM_COMPUTE_WAIT: loose encoders, the dispatches in them; the encoders by the strict one they waited
	// for: none, an older one, one of the last four.
	uint64_t loose_encoders = 0, loose_dispatches = 0, loose_none = 0, loose_older = 0, loose_newest = 0;
	uint64_t dispatches_held = 0; // NPS5_PSM_HOLD_DISPATCH
	uint64_t held_across = 0, hold_no[8] {}; // pass begins that kept held dispatches (HOLD_ACROSS); refusals by HoldNo
	uint64_t progress_waits = 0, progress_ns = 0; // WaitProgress: a queue of the game's that can do nothing but wait
	uint64_t run_ons = 0; // ... another could, and did (NPS5_PSM_RUN_ON)
};
// Totals since start; the logger takes differences.
[[nodiscard]] Stats GetStats() noexcept;
void                NoteFlushHeld() noexcept;
void                NoteRunOn() noexcept;
// NPS5_PSM_CP_TRACE=<present> (a diagnostic): in the three frames (NPS5_PSM_CP_TRACE_FRAMES) from that one on (0: from the start), a line for every slice of a queue, wait
// that fails or passes, flush, commit, finished command buffer and submission: who waits for what. In memory, then logged.
[[nodiscard]] bool     TraceOn() noexcept;
void                   Trace(const char* format, ...) __attribute__((format(printf, 1, 2)));
void                   NoteFlip() noexcept; // recording thread: the open tick holds a flip
// NPS5_PSM_EOP_CBTIME (psm_eop_clock.mm): called by each command buffer's completed handler with its tick and
// GPUStartTime/GPUEndTime, before the tick counts as complete. nullptr (default): nothing is called.
using CompletionTimes = void (*)(uint64_t tick, double gpu_start, double gpu_end) noexcept;
void SetCompletionTimes(CompletionTimes hook) noexcept;
[[nodiscard]] uint64_t FlipTick() noexcept; // the last tick with one
// NPS5_PSM_FLIP_NOW=1 (off): what a flush may hold back (psm_flush.h) is neither the tick that tells the game of a
// flip nor one that a thread of the game waits for. A held one is committed with the next frame's work in it, and
// the game hears of the flip when that is done, with the next flip: in pairs. Only together with NPS5_PSM_FRAME_DONE=1,
// which it turns on (psm_settings.h Frames).
[[nodiscard]] bool FlipNow() noexcept;
// After a flip is committed. NPS5_PSM_FRAME_LEAD=<n> (off; 1 to 8): waits for the flip n before it, so that the GPU is
// never further behind. Nothing else bounds that (a game's own waits do, usually), and a game may reckon with a
// bound: one's ray kernel met a hierarchy its CPU was changing.
void BoundFrames();
// The words of psm_flush.h and the backlog (pass, idle and flip are the caller's).
[[nodiscard]] FlushQuestion FlushState() noexcept;
// The thread that records, before it resolves anything of a draw that will open another pass.
void CommitBeforePass();
void CommitDry();
// "waits cpuread=1/0.2ms ... | flushes ... | barriers ..." of the difference to the previous call.
// Returns the number of characters written (NUL-terminated).
int FormatStats(char* out, int size);

#ifdef __OBJC__
// psm_device: right before [cb commit] (recording thread). Adds the completion handler and
// advances the tick; returns the tick the buffer carries.
uint64_t      OnCommit(id<MTLCommandBuffer> cb);
id<MTLBuffer> GdsBuffer();

// psm_device's encoder manager: right after creating an encoder / right before endEncoding. The
// fence chain that orders the encoders of the queue (resources are reached through argument
// buffers, which Metal's hazard tracking does not see):
//  - a compute/blit encoder waits for every earlier encoder;
//  - a render pass's fragment stage waits for every earlier encoder; its vertex/mesh stages only
//    for earlier compute/blit encoders and passes that stored to memory, so the vertex work of a
//    pass overlaps the fragment work of the previous ones.
void OnRenderEncoderBegin(id<MTLRenderCommandEncoder> encoder);
void OnRenderEncoderEnd(id<MTLRenderCommandEncoder> encoder);
void OnComputeEncoderBegin(id<MTLComputeCommandEncoder> encoder);
void OnComputeEncoderEnd(id<MTLComputeCommandEncoder> encoder);
void OnBlitEncoderBegin(id<MTLBlitCommandEncoder> encoder);
void OnBlitEncoderEnd(id<MTLBlitCommandEncoder> encoder);

// Compute binder: before a dispatch whose accesses the binder noted (NoteGpuRead/NoteGpuWrite since
// the previous dispatch). Only a concurrent encoder (NPS5_PSM_CONCURRENT=1) gets a memory barrier.
// unknown: the dispatch reads or writes ranges nobody noted (device addresses).
void BeforeDispatch(id<MTLComputeCommandEncoder> encoder, bool unknown);
// The resources of a dispatch are resolved from here on: what is noted is what it accesses.
void BeginDispatchRanges() noexcept;
// Whether the compute encoder psm_device is about to open is an MTLDispatchTypeConcurrent one. NPS5_PSM_CONCURRENT:
// 1, or 2: in turns of 400 presents.
[[nodiscard]] bool OpenConcurrent() noexcept;
[[nodiscard]] bool ConcurrentCompute() noexcept; // some may be
// Before a draw of the open pass whose vertex stage reads what the encoders of `mark` wrote (EncoderOrder).
void VertexNeeds(id<MTLRenderCommandEncoder> encoder, const Mark& mark, VertexWhy why);
#endif
// NPS5_PSM_TRACK=1: images the GPU writes are declared to Metal per encoder (psm_bind's
// useResource), whose hazard tracking then orders render passes by what they share instead of the
// fence chain (independent passes' fragment work overlaps). Buffers keep the fences.
[[nodiscard]] bool     TrackImages() noexcept;
[[nodiscard]] uint64_t EncoderSerial() noexcept; // changes with every render/compute encoder

} // namespace Libs::Graphics::Psm::Sync

#endif // KYTY_GRAPHICS_PSM_SYNC_H_
