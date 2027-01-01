// SPDX-License-Identifier: GPL-2.0-only
#ifndef KEEL_RENDER_H_
#define KEEL_RENDER_H_

// keel/render.h (design 2.3): the table the GPU front end (command processor, AGC, VideoOut) calls to reach a renderer.
// psm implements it (graphics/psm/psm_keel.mm). Plain C++: no Objective-C, no Kyty and no psm header, so a fake renderer
// (tests/keel) can stand in. Behaviour reference for every field: the Vulkan-class seam in psm_seam*.mm that this replaces.
//
// Milestone 1 of workstream seam routes the groups whose front-end code is a pure marshalling step: draws and dispatches,
// GPU-timeline memory operations, guest memory notifications, present. The groups that are still tied to Kyty's scheduler
// state (tick and pass mirrors, labels, flush policy, end-of-pipe) stay in psm_seam_sync.mm; their fields are declared here as
// the target shape and stay null until moved (Renderer::Has() says which are set).

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "keel/regs.h"

namespace Keel {

inline constexpr uint32_t kRenderAbi = 7; // 2: Regs::dirty/serial, frame_end, sync_bindless; 4: wait_tick_for; 5: queue_query_clear; 6: recorded_tick; 7: gpu_written_newest, gpu_done_tick; 3: draw_packet, query_result, flush_query_results, snapshot_gds, release_gds, lod_report (additive; every one optional: null = nothing to do)

struct DrawAuto {
	uint32_t vertex_count = 0, instance_count = 0, first_vertex = 0, first_instance = 0;
	bool     offsets_from_args = false; // the offsets come from an indirect record read on the CPU
	uint32_t rt_slice_offset   = 0;
	uint64_t gpu_instance_address = 0;  // nonzero: the instance count is this guest dword
};
struct DrawIndex {
	uint32_t index_count = 0;
	uint64_t index_addr  = 0; // guest address
	uint32_t instance_count = 0;
	uint32_t index_type  = 0; // 0 = 16 bit, 1 = 32 bit, 2 = 8 bit (already masked)
	int32_t  base_vertex = 0;
	uint32_t first_instance = 0;
	bool     offsets_from_args = false;
	uint32_t rt_slice_offset   = 0;
	uint64_t gpu_instance_address = 0;
};
struct DrawIndirect {
	uint64_t args_addr = 0;
	uint32_t stride = 0, max_count = 1;
	uint64_t count_addr = 0; // nonzero: min(*count_addr, max_count) records
	bool     indexed = false;
	uint64_t index_base_addr = 0;
	uint32_t index_buffer_size = 0; // elements
	uint32_t index_type = 0;
};
struct Dispatch {
	uint32_t groups[3] = {1, 1, 1};
	uint32_t mode      = 0; // COMPUTE_DISPATCH_INITIATOR
	uint64_t indirect_addr = 0; // guest address of {x, y, z}; 0: direct
	bool     async     = false; // an async compute queue
};
struct EopAction { // target shape of the twelve WriteAtEndOfPipe* variants (not routed yet)
	uint64_t dst = 0, value = 0;
	uint8_t  value_bytes = 0; // 0: no write; 4 or 8
	bool     gds = false, write_back = false;
	uint32_t gds_dw_offset = 0;
	int      interrupt_id = -1;
	uint32_t interrupt_arg = 0;
	bool     flip = false;
	int      vo_handle = 0, vo_buffer = 0, vo_mode = 0;
	int64_t  flip_arg = 0;
	uint64_t flip_request = 0;
};
enum class WaitReason : uint8_t { CpuRead, Label, Flip, Unmap, Idle, Shutdown, Tick };

// Stream control (design 2.3, "stream control"), the shapes of the sync/labels/flush group:
//  - Ticks: one tick is one GPU submission. The front end reads the open tick (current_tick), the newest finished one
//    (known_gpu_tick) and a counter that grows with everything recorded (activity); StreamLink hands the renderer the front
//    end's own atomics to mirror them into, so the front end reads them inline.
//  - Slice end: slice_end(idle) is the whole decision "hold / wait for the GPU a little / go on / commit" (the renderer owns the
//    rule; the front end only remembers that it holds). flush(cause, force) is the plain submit. backlog() is what the front
//    end's own hold rules are told.
//  - Deferred work runs on the renderer's completion runner when the tick completed: defer_priority(fn, arg, kind) for end-of-pipe
//    interrupts, flips and labels (ordered ahead of defer), defer(fn, arg) for the rest; fn(arg) is called exactly once, or
//    never at shutdown. pop_ready never waits; pop_pending, drain_priority and wait_priority do.
//  - Barriers are noted behind the queued draws (barrier), and end_rendering closes the open pass.
//  - Labels: label_fill writes a word on the GPU timeline (false: the CP must write it), take_query_clear says that a
//    WRITE_DATA was a query reset the renderer took, is_gpu_written says that uncompleted GPU work owns the bytes.
enum class BarrierKind : uint8_t { GfxEop, ComputeRelease, AcquireMem, CsPartialFlush, PsPartialFlush };
enum class FlushCause : uint8_t { SliceEnd, Other };
enum class FlushAnswer : uint8_t { Commit, Hold, Wait };
enum class DeferKind : uint8_t { Generic, EopInterrupt };
struct StreamLink {
	std::atomic<uint64_t>* tick = nullptr;      // mirrors current_tick()
	std::atomic<uint64_t>* gpu_tick = nullptr;  // mirrors known_gpu_tick()
	bool*                  pass_open = nullptr; // the front end's "a render pass is open" flag
	uint64_t*              pass_serial = nullptr;
	bool (*front_is_recording_thread)() = nullptr; // the front end's GPU thread
};

struct PresentInfo {
	uint64_t address = 0;
	uint32_t width = 0, height = 0, pitch = 0, format = 0;
	bool     swap_rb = false, hdr = false;
};

struct Renderer {
	uint32_t abi  = kRenderAbi;
	uint32_t size = sizeof(Renderer);

	// lifecycle
	void (*shutdown)() = nullptr;
	// draws and dispatches (recording thread, packet order)
	void (*draw_auto)(uint64_t submit_id, const Regs&, const DrawAuto&)    = nullptr;
	void (*draw_index)(uint64_t submit_id, const Regs&, const DrawIndex&)  = nullptr;
	bool (*draw_indirect)(uint64_t submit_id, const Regs&, const DrawIndirect&) = nullptr; // false: not encoded
	void (*dispatch)(uint64_t submit_id, const Regs&, const Dispatch&)     = nullptr;
	// GPU-timeline memory operations
	void (*fill)(uint64_t dst, uint64_t bytes, uint32_t value, bool dst_gds)                          = nullptr;
	void (*copy)(uint64_t dst, uint64_t src, uint64_t bytes, bool dst_gds, bool src_gds)             = nullptr;
	bool (*write_data)(uint64_t dst, const void* data, uint64_t bytes)                                = nullptr; // false: the CP writes it on the CPU
	void (*read_gds)(uint32_t* dst, uint32_t dw_offset, uint32_t dw_count)                            = nullptr; // waits
	// guest memory (any thread; handle_fault in signal-handler context)
	void (*on_map)(uint64_t addr, uint64_t size)                  = nullptr;
	void (*on_unmap)(uint64_t addr, uint64_t size)                = nullptr; // also drops the textures over the range
	bool (*handle_fault)(uint64_t addr, bool is_write)            = nullptr;
	bool (*note_cpu_write)(uint64_t addr, uint64_t size)          = nullptr;
	bool (*is_mapped)(uint64_t addr, uint64_t size)               = nullptr;
	bool (*on_cpu_read)(uint64_t addr, uint64_t size)             = nullptr; // settle what the GPU owes there
	bool (*gpu_write_pending)(uint64_t addr, uint64_t size)       = nullptr;
	// stream control
	void (*wait_idle)(WaitReason)                                 = nullptr;
	// present (recording thread, at the flip packet)
	void (*present)(const PresentInfo&)                           = nullptr;
	// per-frame and per-submission housekeeping (ABI 2; null = nothing to do)
	void (*frame_end)()                                                 = nullptr; // a frame ended (garbage collection, counters)
	void (*sync_bindless)()                                             = nullptr; // start of a submission: refresh bindless heaps
	// ABI 4: bounded wait for a tick (the command processor's lead bound): true = the tick completed, false = timeout_ns passed first.
	// Never forces a flush (wait_tick does); null = not supported.
	bool (*wait_tick_for)(uint64_t tick, uint64_t timeout_ns)           = nullptr;
	// ABI 6: the newest tick that holds recorded work: the open tick if anything is recorded in it, else the one before
	// (psm Sync::RecordedTick; records the queued draws first). What a frame end waits for. null = not supported.
	uint64_t (*recorded_tick)()                                         = nullptr;
	// ABI 7: the two counters behind is_gpu_written, for the caller to read inline: the newest tick that writes guest memory, and
	// the newest completed tick. While *gpu_written_newest <= *gpu_done_tick no range has a pending GPU write (is_gpu_written is
	// false for every range) and the call can be left out (NothingGpuWritten). Both may only err towards "ask". null = always ask.
	const std::atomic<uint64_t>* gpu_written_newest                     = nullptr;
	const std::atomic<uint64_t>* gpu_done_tick                          = nullptr;
	[[nodiscard]] bool NothingGpuWritten() const noexcept { return NothingGpuWrittenWith(nullptr); }
	// done is read first (rcreview 12-15): both only grow, so a newest read after it is at least as new, and a write marked between
	// the two reads (another thread, at a tick above done) is seen. The other order could pair an old newest with a newer done and
	// answer "nothing" while that write is pending. between: a test hook run between the two reads.
	[[nodiscard]] bool NothingGpuWrittenWith(void (*between)()) const noexcept {
		if (gpu_written_newest == nullptr || gpu_done_tick == nullptr) return false;
		const uint64_t done = gpu_done_tick->load(std::memory_order_acquire);
		if (between != nullptr) between();
		return gpu_written_newest->load(std::memory_order_acquire) <= done;
	}
	// ABI 3 (asked by the command processor): all optional, null = nothing to do / not supported (the caller falls back)
	void (*draw_packet)(uint32_t fence)                                 = nullptr; // per-draw hint: what the packet in front of the draw touches (psm_stage.h DrawPacket)
	bool (*query_result)(uint64_t address, uint64_t value)              = nullptr; // an occlusion query result for `address`; false: not taken
	void (*flush_query_results)()                                       = nullptr; // write the batched query results
	// ABI 5 (optional, null = never queued): a WRITE_DATA of zeros over occlusion-query memory (the game's clear of a query block) is
	// queued with the batched results instead of written now (psm Sync::QueueQueryClear). true: queued; the op then drains nothing
	// (draw_packet keeps) and take_query_clear answers true for it. Recording thread only (psm keeps the queued clear per thread).
	bool (*queue_query_clear)(uint64_t dst, const void* data, uint64_t bytes) = nullptr;
	const uint8_t* (*snapshot_gds)(uint32_t dw_offset, uint32_t dw_count) = nullptr; // read GDS once the open tick completed, then release_gds; null: use read_gds
	void (*release_gds)(const uint8_t* data)                            = nullptr;
	void (*lod_report)(uint64_t dst, uint32_t size, uint32_t control)   = nullptr; // GET_LOD_STATS: report at this point of the stream (dst 0: none; size bytes; the packet's control dword: reset bits); psm answers when NPS5_PSM_LODSTATS=1
	// stream control (see above)
	void     (*connect)(const StreamLink&)                         = nullptr;
	void     (*disconnect)()                                       = nullptr;
	uint64_t (*current_tick)()                                     = nullptr;
	uint64_t (*known_gpu_tick)()                                   = nullptr;
	uint64_t (*activity)()                                         = nullptr;
	int64_t  (*lazy_lead)()                                        = nullptr; // NPS5_PSM_LAZY_SUBMIT
	void     (*wait_tick)(uint64_t tick)                           = nullptr;
	uint64_t (*flush)(FlushCause, bool force)                      = nullptr;
	FlushAnswer (*slice_end)(bool idle)                            = nullptr;
	uint64_t (*backlog)()                                          = nullptr;
	void     (*note_flush_held)()                                  = nullptr;
	void     (*set_progress_hook)(void (*hook)(void*), void* ctx)  = nullptr;
	void     (*defer_priority)(void (*fn)(void*), void* arg, DeferKind) = nullptr;
	void     (*defer)(void (*fn)(void*), void* arg)                = nullptr;
	void     (*pop_ready)()                                        = nullptr;
	void     (*pop_pending)()                                      = nullptr;
	void     (*drain_priority)()                                   = nullptr;
	void     (*wait_priority)(uint64_t tick)                       = nullptr;
	void     (*drain_draws)()                                      = nullptr;
	void     (*drain_draws_for_label)()                            = nullptr;
	void     (*end_rendering)()                                    = nullptr;
	void     (*barrier)(BarrierKind)                               = nullptr;
	bool     (*label_fill)(uint64_t dst, uint64_t bytes, uint32_t value) = nullptr;
	bool     (*take_query_clear)(uint64_t dst, uint64_t bytes)     = nullptr;
	bool     (*is_gpu_written)(uint64_t addr, uint64_t size)       = nullptr;
	void     (*log_guest_write)(const char* what, uint64_t addr, uint64_t size) = nullptr;
	uint64_t (*presents)()                                         = nullptr;
	// target shape, not routed yet (null)
	void (*end_of_pipe)(uint64_t submit_id, const EopAction&)     = nullptr;

	[[nodiscard]] bool HasCore() const noexcept {
		return draw_auto && draw_index && draw_indirect && dispatch && fill && copy && write_data && read_gds && on_map &&
		       on_unmap && handle_fault && note_cpu_write && is_mapped && on_cpu_read && gpu_write_pending && wait_idle &&
		       present && shutdown;
	}
	// The stream-control group (everything psm_seam_sync.mm needs of the renderer besides HasCore()).
	[[nodiscard]] bool HasStream() const noexcept {
		return connect && disconnect && current_tick && known_gpu_tick && activity && lazy_lead && wait_tick && flush &&
		       slice_end && backlog && note_flush_held && set_progress_hook && defer_priority && defer && pop_ready &&
		       pop_pending && drain_priority && wait_priority && drain_draws && drain_draws_for_label && end_rendering &&
		       barrier && label_fill && take_query_clear && is_gpu_written && log_guest_write && presents;
	}
};

// The renderer the front end calls. psm_keel.mm installs psm's at load; a test installs a fake. Never null once a
// renderer is installed; calls before that are a programming error (Current() returns null).
// The register state at a draw as a digest (psm_keel_regs.mm): keel/trace's TraceOptions.regs_hash. n = bytes hashed.
void            PsmRegsHash(const Regs&, uint64_t* out_hash, uint64_t* out_n);
void            SetRenderer(const Renderer* renderer) noexcept;
const Renderer* Current() noexcept;

} // namespace Keel

#endif // KEEL_RENDER_H_
