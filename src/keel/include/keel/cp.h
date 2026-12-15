// SPDX-License-Identifier: GPL-2.0-only
#ifndef KEEL_CP_H_
#define KEEL_CP_H_

// keel/cp.h (design 2.1): the public face of keel_cp, what keel_agc, the bridge and keel_vout call. KEEL_CP=0|1|2 selects
// Kyty's command processor, ours, or shadow (Kyty's result used, ours compared).

#include <cstdint>

#include "keel/cp_ports.h"
#include "keel/render.h"

namespace Keel::Cp {

enum class Mode : uint8_t { Kyty = 0, Keel = 1, Shadow = 2 };

// Every word of design 1.2 as a typed field. Filled from the KEEL_CFG registry by FromEnvironment() (back/sched own the
// fields they read; add fields here through the lead).
struct Config {
	Mode     mode                  = Mode::Kyty;
	bool     cp_seq                = true;   // KYTY_CP_SEQ: a parser thread in front of the recorder
	bool     cp_seq_prefetch       = false;  // KYTY_CP_SEQ_PREFETCH (only if M0 shows it acts)
	uint32_t seq_ring_kb           = 1024;   // KYTY_CP_SEQ_RING_KB
	uint32_t seq_snapshots         = 64;     // KYTY_CP_SEQ_SNAPSHOTS
	uint32_t seq_spin_us           = 0;      // KYTY_CP_SEQ_SPIN_US
	uint32_t seq_wake              = 0;      // KYTY_CP_SEQ_WAKE
	bool     label_split           = true;   // KYTY_LABEL_MODE=split
	bool     split_flips           = true;   // KYTY_LABEL_SPLIT_FLIPS
	bool     split_write_data      = true;   // KYTY_LABEL_SPLIT_WRITE_DATA
	bool     wait_journal          = true;   // KYTY_CP_WAIT_JOURNAL
	bool     decision_memory       = false;  // KYTY_CP_DECISION_MEMORY (0 in every live profile; only the wait journal is live)
	uint32_t eop_flush_batch       = 64;     // KYTY_EOP_FLUSH_BATCH
	bool     frame_fence           = true;   // KYTY_FRAME_FENCE
	bool     frame_done            = true;   // NPS5_PSM_FRAME_DONE (FrameEnd waits for the GPU tick)
	uint32_t agc_done_mode         = 0;      // KYTY_AGC_DONE_MODE (0 = unbounded, 1 = bounded)
	uint32_t done_bound            = 2;      // in-flight bound in bounded mode
	bool     run_on                = false;  // NPS5_PSM_RUN_ON
	uint32_t flush_hold            = 3;      // NPS5_PSM_FLUSH_HOLD
	bool     flush_dry             = false;  // NPS5_PSM_FLUSH_DRY
	bool     lazy_submit           = false;  // NPS5_PSM_LAZY_SUBMIT
	uint32_t lead_max_ms           = 0;      // KYTY_CP_LEAD_MAX_MS
	uint32_t predication_no_drain  = 0;      // KYTY_PREDICATION_NO_DRAIN (SAROS: 2)
	uint32_t gds_eop_mode          = 0;      // KYTY_GDS_EOP_MODE (0 = now, 1 = defer)
	uint32_t lod_stats_mode        = 1;      // KYTY_LOD_STATS_MODE (1 = gpu, the default as in Kyty; 0 = any other mode: zero fill)
	bool     indirect_gpu_args     = false;  // KYTY_INDIRECT_GPU_ARGS
	bool     native_indirect       = false;  // KYTY_NATIVE_INDIRECT
	bool     indirect_runs         = false;  // KYTY_INDIRECT_RUNS
	bool     indirect_draw_index   = false;  // KYTY_INDIRECT_DRAW_INDEX
	bool     bundle_compact        = false;  // KYTY_BUNDLE_COMPACT
	uint32_t gfx_slice_draws       = 0;      // GFX_SLICE_DRAWS
	bool     flush_ask             = false;  // KEEL_CP_FLUSH_ASK: the back's optional submits (idle GPU, end-of-pipe batch) ask the renderer's slice rule (hold / wait / commit) as Kyty's BufferFlush does, instead of committing
	bool     query_order           = true;   // KEEL_CP_QUERY_ORDER (parity fix, default on since keelonecp 12-13; 0 = off for A/B): occlusion dumps (EVENT_WRITE 0x39) go through Renderer::query_result and the game's clears of query memory through queue_query_clear, as Kyty's command processor does under psm (NPS5_PSM_QUERY_ORDER / _BATCH); off: the CP writes both now
	bool     carry_ask             = false;  // KEEL_CP_CARRY_ASK (keeldrain 12-14): a carried recording (a graphics submission that ended inside a pass) goes out through the slice rule (Renderer::slice_end: Hold/Wait/Commit) with its pass still open, and only while its tick is the open one, as Kyty's FlushCarry -> CommandScheduler::Flush; off: end the pass and force a commit
	bool     slice_drain           = false;  // KEEL_CP_SLICE_DRAIN: the slice-end question (Renderer::slice_end) is asked after the renderer's draw stage is drained, as Kyty's CommandScheduler::Flush does, so the renderer sees its open pass and holds instead of cutting it
	bool     wait_now              = false;  // KEEL_CP_WAIT_NOW: WAIT_REG_MEM reads its word without settling GPU work (Kyty ReadDecision SiteWait -> ReadGuestNow); a failed wait on a word the GPU owes asks the slice rule to commit, the scheduler asks again. Off: every wait read commits and waits for the GPU (SAROS: ~157 a frame)
	bool     host_threads          = true;   // KEEL_CP_HOST_THREADS (bug fix, default on; 0 = off for A/B): the host's role applier (SetRoleApplier) is installed before Start, so keel:cp-rec / keel:cp-parse get what Kyty's CP threads give themselves (priority / NPS5_QOS_GPU registration, placement)
	bool     flip_hooks            = true;   // KEEL_CP_FLIP_HOOKS (bug fix, default on; 0 = off for A/B): after each flip call Ports::after_flip, the host's frame-boundary hooks (Kyty's CpFlipHooks: live switches, scene poll; the foliage lever learns its scene there)
	bool     pred_clean            = true;   // KEEL_CP_PRED_CLEAN (bug fix, default on; 0 = off for A/B): KYTY_PREDICATION_NO_DRAIN=2 gets its "clean read" answer from Renderer::gpu_write_pending, so a boolean predicate nothing still writes is read without a forced submit and GPU wait (Kyty ExecPredication mode 2); off: every such predicate drains
	bool     stream_labels         = true;   // KEEL_CP_STREAM_LABELS (bug fix, default on; 0 = off for A/B): DMA fills and WRITE_DATA of a 4/8-byte word go through the label policy (psm_seam_sync FillLabel / TryWriteDataGpu): a reset is written at record time, a write under a pending end-of-pipe label goes behind it, the rest takes Renderer::label_fill. Off: every such word is a renderer fill / write_data
	bool     labels_auto           = false;  // NPS5_PSM_LABELS=auto: the word policy learns which words the game's CPU writes too (those are written at record time)
	bool     label_reset           = false;  // NPS5_PSM_LABEL_RESET: in split mode too, a zero is written at record time
	bool     indirect_threads      = true;   // KEEL_CP_INDIRECT_THREADS (bug fix, default on; 0 = off for A/B): a DISPATCH_INDIRECT whose counts are threads (initiator bit 5) is read by the CP and sent as a direct dispatch, as Kyty's ExecDispatchIndirect does under psm; off: the renderer gets the address and takes the counts for groups
	bool     frame_tick            = true;   // KEEL_CP_FRAME_TICK (bug fix, default on; 0 = off for A/B): a finished submission first has the renderer record its queued draws, then notes the newest tick with recorded work (Renderer::recorded_tick, as Kyty) as what FrameEnd waits for. Off: the open tick at that moment, which the draw stage can commit with draws of the submission still queued; FrameEnd then returns, the game takes the frame's memory back and the stage reads it (Rayman TNT1: a shader program of 0xffffffff words, rc 65)
	bool     callee_copy           = true;   // KEEL_CP_CALLEE_COPY (bug fix, default on; 0 = off for A/B): an INDIRECT_BUFFER / branch callee whose bytes uncompleted GPU work owns (Renderer::is_gpu_written) is read in order into a copy and parsed from it, as Kyty's CheckCommandBytes; off: parsed in place, before the GPU wrote it (conformance cpseq_commands_a_shader_wrote)
	bool     wait_ask              = false;  // KEEL_CP_WAIT_ASK (keeldrain 12-14): a failed WAIT_REG_MEM on a label of the open tick (or, with KEEL_CP_WAIT_NOW, a word the GPU owes) does not commit at once; its slice ends with the slice rule's question (Renderer::slice_end, also when the slice made no progress), as Kyty's blocked slice reaches CommandScheduler::Flush. Off: the wait forces a commit (Rayman TNT1: ~22 a frame, small command buffers that fill psm's backlog and stop its commit-before-pass feeding)
	bool     wake_parity           = false;  // KEEL_CP_WAKE_PARITY (default ON when KEEL_CP=1, set in ConfigFromGetter; 0 = off): Kyty's blocked-queue timing. When every queue waits the recorder parks 1 ms (Kyty WaitFor(1000) is MICROseconds; 100 us with KYTY_CP_WAKEUPS=0), not 1 s / 100 ms, and a present (RenderContext::NotifyGpuProgress) wakes Keel's scheduler as it wakes Kyty's GuestGpu. Off: the 12-11 port (1 s park; presents never wake Keel), which stalls ~1 s per wait when a queue sits in WAIT_FLIP_DONE / WAIT_REG_MEM with no GPU label in flight (Rayman KYTY_PACER=30: ~5 fps)
	bool     fence_trip            = false;  // KEEL_CP_FENCE_TRIP (default off): 3 frame-fence timeouts within 10 s switch the fence off for the session (one log line, a FenceLoop report); a fence that keeps timing out costs 2 s a frame
	bool     draw_stage            = false;  // KEEL_CP_DRAW_STAGE: tell the renderer what each op touches (draw_packet), so psm's draw stage (NPS5_PSM_THREADS) records draws on its own thread
	// bad packets (design 4.6)
	bool     bad_packet_exit       = false;  // KEEL_CP_BAD_PACKET=exit (default abandon)
	uint32_t bad_max               = 16;     // KEEL_CP_BAD_MAX
	const char* dump_bad_dir       = nullptr; // KEEL_CP_DUMP_BAD
	// diagnostics
	bool     stats                 = false;  // KEEL_CP_STATS: a "[keel-cp] KeelCp <n>f: ..." line on stderr every 100 frames
	uint32_t stats_every           = 100;    // frames between two lines (no word; tests set it)
	bool     signposts             = false;  // KEEL_SIGNPOSTS
	bool     shadow_exit           = false;  // KEEL_CP_SHADOW_EXIT
};

// Reads KEEL_CP and the words above once (through the KEEL_CFG registry where it is linked, getenv otherwise).
// The same, from any lookup (tests inject one); get(name) returns nullptr when unset.
[[nodiscard]] Config ConfigFromGetter(const char* (*get)(const char* name)) noexcept;
[[nodiscard]] Mode   ModeFromEnvironment() noexcept;
[[nodiscard]] Config ConfigFromEnvironment() noexcept;

bool     Start(const Renderer*, const Ports*, const Config&); // threads up; false: stays on Kyty
void     Shutdown();
void     NoteRendererReset() noexcept;                   // the renderer restarted its ticks/queues in place: drop the KEEL_CP_ASK_CACHE answer (no-op when the cache is off or Start has not run)
[[nodiscard]] bool Running() noexcept;                        // Start succeeded and Shutdown has not run

// AgcDriverSubmitDcb / SubmitMultiDcbs / SubmitAcb. Memory is borrowed until the submission completed. Any guest thread; no wait.
// queue: 0 or 0x20... Returns the admission sequence.
uint64_t Submit(uint32_t queue, uint64_t guest_addr, uint32_t dwords, uint32_t flags);
void     SubmitFlipPreparation(uint64_t request_id);          // sceVideoOutSubmitFlip path (CPU flip), ordered on queue 0
void     FrameEnd();                                          // sceAgcSuspendPoint: bounded wait / frame-done rule

// Service commands from other threads (unmap, readback, shutdown): run on the recorder between ops, in order.
void     Post(void (*fn)(void*), void* arg);
void     PostSync(void (*fn)(void*), void* arg);
bool     TryPost(void (*fn)(void*), void* arg);
void     NotifyPresent();                                     // a present happened: wakes the scheduler when KEEL_CP_WAKE_PARITY is on (else nothing)
void     NotifyProgress();                                    // something a blocked queue may wait for changed
bool     IsRecordingThread() noexcept;
bool     CanGoOn(uint64_t* progress);                         // psm's run-on question
bool     RunOnWanted() noexcept;                              // KEEL_CP_WAIT_ASK: psm's run-on asks CanGoOn (the recorder thread only)

// Driver state that AGC functions write and the CP reads (keel-agc's hand-over list, design 2.4)
void     SetRegisterDefaultsVersion(uint32_t v);
void     SetTessFactorRing(uint64_t base, uint32_t size);
void     SetHsOffchip(uint64_t a, uint64_t b, uint64_t c);

int      FormatStats(char* out, int size);                    // "cp q0 sub 41 ops 3110 snap 1062 waits 22 (label 19 flip 1 ...) ..."

} // namespace Keel::Cp

#endif // KEEL_CP_H_
