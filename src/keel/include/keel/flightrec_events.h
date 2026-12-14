// SPDX-License-Identifier: GPL-2.0-only
// Flight recorder event ids and argument enums: a copy of src/common/flightRec.h (the decoder mirrors them; append only).
// tests/keel/KeelDiagTests.cpp compares every value with FlightRec::Ev so the two cannot drift while both exist.
#ifndef KEEL_FLIGHTREC_EVENTS_H_
#define KEEL_FLIGHTREC_EVENTS_H_

#include <cstdint>

namespace Keel::Diag::FlightRec {

enum Ev : uint16_t {
	EvNone = 0,
	EvFlip,    // a0 flip index, a1 video out index, a2 buffer index, a3 flip arg
	EvPresent, // a0 present index
	EvDraw, // a0 vs hash, a1 ps hash, a2 (draw index in flip << 32) | (keyed << 31) | colours, a3
	        // scheduler tick
	EvDispatch, // a0 cs hash, a1 0, a2 dispatch index in flip << 32 | keyed << 31, a3 tick
	EvBind, // keyed: a0 guest addr, a1 size | stage << 56 | slot << 48, a2 buffer id (index << 32 |
	        // gen) | stream << 31 | written << 30, a3 FNV hash of the guest bytes (first
	        // KYTY_FLIGHTREC_HASH_KB)
	EvBindState, // keyed, before the lookup: a0 addr, a1 size, a2 flags (BindFlag), a3 tracker
	             // range signature
	EvTarget,  // keyed: a0 guest addr, a1 slot << 48 | image index << 16 | image gen, a2 format <<
	           // 32 | w << 16 | h, a3 mip << 16 | layer
	EvTexture, // keyed: a0 guest addr, a1 stage << 56 | storage << 55 | binding << 48 | image index
	           // << 16 | gen, a2 format << 32 | w << 16 | h, a3 level << 16 | layer
	EvUpload,  // a0 buffer cpu addr, a1 first copy's guest addr, a2 bytes, a3 copies | hot << 16 |
	           // late << 24 | batch << 32 | keyed << 33 | dma << 34
	EvSyncSkip,      // keyed: a0 addr, a1 size, a2 reason (SkipWhy)
	EvDownload,      // a0 addr, a1 size, a2 buffer cpu addr
	EvSideReadback,  // a0 addr, a1 size, a2 tick
	EvSideDone,      // a0 begin, a1 end, a2 eager
	EvEagerReadback, // a0 page, a1 tick, a2 result
	EvGcRetire,      // a0 addr, a1 size, a2 buffer id
	EvIdleRetire,    // a0 addr, a1 size, a2 buffer id
	EvFault,         // shared ring: a0 fault addr, a1 write
	EvRehash, // a0 addr, a1 size, a2 hash at bind, a3 hash now (only when they differ); flags = age
	          // in flips
	EvBufCreate,  // a0 addr, a1 size, a2 buffer id
	EvTrigger,    // a0 dump number
	EvFrameSum,   // a0 flip, a1 draws, a2 keyed draws, a3 rehash checks
	EvTables,     // reserved
	EvBindResult, // keyed, after the lookup: a0 addr, a1 size, a2 buffer cpu addr (0 = stream
	              // ring), a3 offset in that buffer | read-hit << 63
	// --- always-on (light) events, flightrec4 ---
	EvSubmit, // guest submit to the CP: a0 queue, a1 dwords, a2 constant dwords, a3 scheduler tick
	EvNativeSubmit, // driver vkQueueSubmit (GpuSafety::NoteSubmit): a0 last tick, a1 guest submit
	                // id, a2 debug op, a3 debug arg0
	EvCpWrite, // CP packet that writes guest memory on the CPU path: a0 CpWriteKind, a1 guest addr,
	           // a2 bytes, a3 first value / src addr
	EvIndirect,  // indirect draw/dispatch args as read: a0 kind (1 dispatch, 2 draw, 3 drawIndexed,
	             // 4 count), a1 args guest addr, a2 x|y<<32 (or count), a3 z|stride<<32
	EvSnapRead,  // a read binding served as a stream snapshot copy (high rate: counted in light
	             // mode): a0 addr, a1 size, a2 reason
	EvUploadBig, // an upload >= 256 KiB: a0 buffer cpu addr, a1 guest addr, a2 bytes, a3 flags
	EvTexUpload, // texture upload or skip: a0 guest addr, a1 bytes, a2 decision (TexDecision), a3
	             // format << 32 | w << 16 | h
	EvPipeCompile, // a0 kind (1 program, 2 pipeline, 3 cache hit, 4 stall), a1 hash/id, a2 duration
	               // us, a3 extra
	EvGcPass,      // VRAM GC pass: a0 reason, a1 buffers retired, a2 bytes, a3 duration us
	EvFileOpen,    // a kernel file open > 50 ms: a0 path hash, a1 ms, a2 result, a3 flags
	EvHeartbeat, // main-thread run-loop heartbeat sampled by the monitor: a0 gap ms (only recorded
	             // when the gap grows > 250 ms)
	EvFrame,     // per present: a0 frame ms, a1 minflt delta, a2 majflt delta, a3 present index
	EvMem, // 1 Hz: a0 footprint MB << 32 | resident MB, a1 compressed MB << 32 | swap used MB, a2
	       // majflt, a3 minflt
	EvMemExtra, // 1 Hz: a0 direct allocated MB, a1 direct mapped MB, a2 flexible MB, a3 host
	            // provider value
	EvCounters, // 1 Hz deltas: a0 draws+dispatches, a1 uploads | skips << 32, a2 faults | snapreads
	            // << 32, a3 cp writes | compiles << 32
	EvStall,    // monitor: a0 kind (1 present gap, 2 main-thread gap, 3 frame > 2 s), a1 gap ms
	EvBacktrace,    // monitor: flags = group index | kind << 5 (1 present gap, 2 main-thread gap);
	                // a0..a3 = 4 frame addresses of the main thread (pc, lr, ..; 0 ends)
	EvZcImport,     // zero-copy hook: a0 guest addr, a1 size, a2 range id, a3 flags
	EvZcUnmap,      // zero-copy hook: a0 guest addr, a1 size, a2 range id, a3 reason
	EvZcSkip,       // zero-copy hook: readback skipped / upload skipped: a0 guest addr, a1 size, a2
	                // reason, a3 range id
	EvZcEvent,      // zero-copy hook, free form: a0 tag, a1..a3 args
	EvNote,         // free form: a0 tag, a1..a3 args
	EvBusyReserved, // 46: the early-submit branch's EvBusy (decode.py "busy"); keep this slot
	// KYTY_LIMITER (common/limiter.h, renderer/limiterLogic.h packing): one pair per CP frame.
	// EvLimiter: a0 frame | hitch bucket << 40 | top reason << 48 | verdict << 56, a1 window us |
	// work us << 32, a2 gpu-wait us | idle+starved+blocked us << 32, a3 gpu busy us | present hold
	// us << 32
	EvLimiter,
	// EvLimiter2: a0 top-wait us | full drains << 32 | unmaps << 48, a1 compile us | lock us << 32,
	// a2 queue age us | guest cpu us << 32, a3 present interval us | draws << 32
	EvLimiter2,
	EvCount
};

enum BindFlag : uint64_t {
	BindCpuDirty     = 1u << 0, // a page of the range is CPU-modified (an upload is owed)
	BindGpuModified  = 1u << 1, // the range intersects the GPU-modified ranges
	BindGpuOwned     = 1u << 2, // the whole range is GPU-owned
	BindSideReadback = 1u << 3, // a side readback over the range is pending
	BindWritten      = 1u << 4, // writable binding
	BindTexel        = 1u << 5, // formatted read
	BindNoRegion     = 1u << 6, // the tracker has no region for it (signature 0)
};

enum CpWriteKind : uint64_t {
	CpWriteData         = 1, // WRITE_DATA fallback on the CPU path (no GPU-timeline write possible)
	CpWriteDataDeferred = 2,
	CpDmaFillCpu        = 3, // DMA_DATA fill by the CPU
	CpDmaCopyCpu        = 4, // DMA_DATA copy by the CPU
	CpLabelCpu          = 5, // label/EOP write on the CPU
	CpSnapshotRead      = 6,
};

enum TexDecision : uint64_t {
	TexUpload        = 1,
	TexSkipClean     = 2,
	TexSkipOwned     = 3,
	TexUploadPartial = 4
};

enum SkipWhy : uint64_t {
	SkipRelaxedClean = 1, // RelaxedNothingToUpload
	SkipWrittenOwned = 2, // KYTY_WRITTEN_SYNC_SKIP
	SkipRangeMemo    = 3, // KYTY_BUFFER_RANGE_MEMO clean hit
	SkipNothing      = 4, // the full scan collected nothing
};

} // namespace Keel::Diag::FlightRec

#endif // KEEL_FLIGHTREC_EVENTS_H_
