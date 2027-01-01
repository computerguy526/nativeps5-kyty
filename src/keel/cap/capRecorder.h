// SPDX-License-Identifier: GPL-2.0-only
// Keel capture recorder (workstream keelcap). Off unless KEEL_CAP=<file>[,<frames>[,<skip>]].
//
// It sits at the KytyGpuApi edge (hybrid/kytyGpuApi.h): WrapApi() returns a table that records and
// forwards every call, wraps the host callbacks the library receives, and (arm64 macOS) swaps the
// per-export slots of the bridge for a trampoline that records the raw argument registers and then
// jumps to the real function (the register-level view; the arguments' pointees are covered by the
// guest bytes the front end reads, see capHook.h, and by the start-of-window dump).
//
// Window: lifecycle and memory-map events are always recorded; everything else only while the window
// is open. The window opens when start_graphics returns (skip == 0) or after <skip> frame markers,
// and closes after <frames> more (0 = never). A frame marker is a call of the export named
// KEEL_CAP_FRAME_FN (default AgcSuspendPoint). Opening the window dumps the registered ranges that
// have an alias (never the armed guest view: reading it would fault) up to KEEL_CAP_DUMP_MIB
// (default 256, 0 = off), all-zero 16 KiB blocks skipped.
#pragma once

// Provenance: the ABI edge it records is src/hybrid/kytyGpuApi.h (ABI 1.x; becomes keel/abi.h), so this
// module deliberately includes that one Kyty-side header and nothing else of Kyty. The slot trampoline
// follows the pattern of KytyGpuUnboundTrap in hybrid/kytyGpuBridge.cpp (our own code). No code from
// AnyPS5 or other projects; AnyPS5's pad/user-service side is not touched by keelcap.

#include "hybrid/kytyGpuApi.h"
#include "keel/cap/capFormat.h"
#include "keel/cap/capIo.h"
#include "keel/cap/rangeTable.h"

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace Keel::Cap {

struct Options {
	std::string path;               // empty: record in memory (tests)
	uint32_t    frames        = 0;  // 0 = until shutdown
	uint32_t    skip          = 0;
	uint64_t    dump_budget   = 256ull << 20;
	uint32_t    read_cap      = 1u << 20; // a single front-end read above this is not stored
	uint64_t    read_budget   = 1ull << 30;
	std::string frame_fn      = "AgcSuspendPoint";
	uint64_t    created_unix  = 0;
	size_t      chunk_target  = 1u << 20;
	bool        async_io      = true; // file output through dispatch_io (KEEL_CAP_ASYNC=0: synchronous)
	size_t      max_inflight  = 64u << 20; // raw bytes queued for the writer before the recorder waits
};

// "file[,frames[,skip]]". false on an empty or malformed spec.
bool ParseSpec(const char* spec, Options* out);
// Options from KEEL_CAP and the KEEL_CAP_* words; false when KEEL_CAP is unset.
bool OptionsFromEnv(Options* out);

class Recorder {
public:
	explicit Recorder(const Options& o);
	~Recorder();

	bool Begin(); // opens the output

	// Appends one record under the lock. gated: dropped unless the window is open.
	void Emit(Kind kind, const Buf& payload, bool gated);
	// Signal-safe: no lock, no allocation. Drained into the file by the next Emit.
	void EmitSignalSafe(Kind kind, uint64_t a, uint64_t b, uint64_t c, uint64_t d, int32_t result);

	void NoteMapEvent(Kind kind, uint64_t base, uint64_t size, uint32_t flags, const void* alias);
	void NoteGuestRead(uint64_t addr, const void* p, uint64_t size);
	void EmitMem(uint64_t addr, const void* p, uint64_t size); // gated
	void EmitRaw(Kind kind, const uint8_t* payload, size_t n); // gated; a replayer re-recording
	void SetBias(uint64_t bias) { bias_ = bias; }
	// Words of a submitted packet: through a registered alias only (never the guest view).
	bool ReadViaAlias(uint64_t guest, void* dst, uint64_t size) const;

	void OpenWindow();          // dumps and starts recording the gated kinds
	void FrameMarker();         // a frame boundary was seen
	void Finish();              // End record, flush, close
	bool WindowOpen() const { return window_.load(std::memory_order_acquire); }
	bool Finished() const { return finished_.load(std::memory_order_acquire); }
	uint32_t Frames() const { return frames_seen_.load(); }
	uint64_t Dropped() const { return dropped_.load(); }
	uint64_t Records() const { return writer_.Records(); }
	const std::vector<uint8_t>& MemoryData() const { return writer_.MemoryData(); }
	const Options& Opt() const { return opt_; }
	// os_signpost intervals ("CaptureWindow" for the window, "CaptureFrame" per frame inside it): how many
	// were begun / ended (always balanced after Finish). Emission itself needs Instruments to observe.
	uint64_t SignpostsBegun() const { return sp_begun_.load(); }
	uint64_t SignpostsEnded() const { return sp_ended_.load(); }

private:
	struct Sig {
		std::atomic<uint32_t> state {0}; // 0 free, 1 filling, 2 ready
		uint16_t kind;
		uint64_t a, b, c, d;
		int32_t  result;
	};
	void     EmitLocked(Kind kind, const Buf& payload, uint16_t thread);
	void     DrainSignalsLocked();
	uint16_t ThreadIndexLocked();
	void     DumpLocked();

	Options                      opt_;
	Writer                       writer_;
	mutable std::mutex           mu_;
	std::atomic<bool>            window_ {false};
	std::atomic<bool>            finished_ {false};
	std::atomic<uint32_t>        frames_seen_ {0};
	std::atomic<uint64_t>        dropped_ {0};
	std::atomic<uint64_t>        sp_begun_ {0}, sp_ended_ {0};
	bool                         sp_window_open_ = false, sp_frame_open_ = false;
	void                         SignpostBegin(bool window);
	void                         SignpostEnd(bool window);
	uint64_t                     bias_       = 0;
	uint64_t                     read_spent_ = 0;
	RangeTable                   ranges_;
	std::unordered_map<uint64_t, uint64_t> read_seen_; // (addr ^ size*K) -> content hash
	std::unordered_map<uint64_t, uint16_t> threads_;
	static constexpr unsigned    kSig = 8192;
	Sig                          sig_[kSig];
	std::atomic<uint64_t>        sig_head_ {0};
	uint64_t                     sig_tail_ = 0;
};

// ---- the ABI wrapper (process-global: the table has no user pointer) ----
// slots/slot_count: the bridge's g_kyty_gpu_slots / row count (null: no register-level recording).
// Returns `real` itself when the recorder cannot start (the file cannot be opened).
const KytyGpuApi* WrapApi(const KytyGpuApi* real, const Options& opt, void** slots,
                          uint32_t slot_count);
Recorder* ActiveRecorder();
// Ends the capture (End record, close) and returns to pass-through.
void Unwrap();
// A replayer re-recording a replay: the guest bytes it applied.
void RecordMem(uint64_t addr, const void* p, uint64_t size);
void RecordRaw(Kind kind, const uint8_t* payload, size_t n);

// arm64 macOS: calls `fn` with the recorded registers. regs = x0..x8, stack = 8 words at the stack
// pointer, d = d0..d7 (raw bits). Returns x0.
uint64_t InvokeWithRegs(const void* fn, const uint64_t regs[9], const uint64_t stack[8],
                        const uint64_t d[8]);

} // namespace Keel::Cap
