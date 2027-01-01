#ifndef KYTY_GRAPHICS_PSM_MEMORY_H_
#define KYTY_GRAPHICS_PSM_MEMORY_H_

// psm: guest memory on the GPU, zero copy.
//
// Every address in this interface is a GUEST address. Guest memory is NOT identity mapped: the
// host view is guest + Guest::Bias() and can be write-protected by the page watch below. The GPU
// reads and writes the same physical pages through no-copy MTLBuffers ("windows") made over a
// private, always read-write remap of them: nothing is uploaded and nothing is read back, and
// arming or releasing a watch never touches a window.
//
//   Memory::BufferRef ref = Memory::Resolve(address, size);
//   [encoder setVertexBuffer:ref.buffer offset:ref.offset atIndex:n];   // or ref.gpu_address
//
// Windows are cached and live in ONE residency set that is attached to the queue once and
// committed only when its membership changed (CommitResidency). No useResource is needed.
//
// Versions (texture / decoded-data caches):
//   const uint64_t v = Memory::Version(address, size);   // arms the CPU write watch
//   if (v != cached) { re-read the guest bytes; cached = v; }
// The version of a range only grows: a CPU store into it (page fault), a host write
// (NoteCpuWrite) and a GPU buffer write (MarkGpuWritten) all advance it. Buffers do not need it.
//
// Threads: "any thread" where noted, otherwise the recording (GPU) thread.

#include <atomic>
#include "graphics/psm/psm_heaps.h"

#include <cstdint>
#include <string>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::Psm::Memory {

enum class Access : uint8_t { Read, Write, ReadWrite };

// --- guest mappings: what the shadow RenderContext forwards (any thread) ------------------------
// RenderContext::MapMemory / UnmapMemory. Unmap never waits for the GPU: the windows' pages stay
// wired until the ticks that may use them complete.
void               OnMap(uint64_t address, uint64_t size);
void               OnUnmap(uint64_t address, uint64_t size);
[[nodiscard]] bool IsMapped(uint64_t address, uint64_t size) noexcept; // whole range
// The bytes of [address, +size) that are mapped from `address` on (0: `address` is not mapped).
[[nodiscard]] uint64_t MappedSpan(uint64_t address, uint64_t size) noexcept;
// Changes with every map and unmap; flips so far (psm_heaps.h Walker: a heap is walked again after a change, in a later frame).
[[nodiscard]] uint64_t MapGeneration() noexcept;
[[nodiscard]] uint64_t FlipCount() noexcept;
// The heaps of the stages that were given their base (KYTY_DMA_PREFAULT_BASES_KB); OnMap tells it of new mappings.
[[nodiscard]] Heaps::Walker& HeapWalker() noexcept;

// --- CPU writes (any thread) ------------------------------------------------------------------
// RenderContext::HandleFault, in the faulting thread's signal handler. True: the access retries.
[[nodiscard]] bool HandleFault(uint64_t address, bool is_write) noexcept;
// RenderContext::InvalidateMemory / PrepareHostOverwrite / DiscardForHostOverwrite, and every write
// of guest memory by the command processor itself (it goes around the watch). Opens the pages and
// advances their version. True when something there was watched.
bool NoteCpuWrite(uint64_t address, uint64_t size) noexcept;
// (NPS5_PSM_WRITE_LOG) The program whose resources are being bound on this thread: its writes are logged as its.
void NoteWriterForLog(uint64_t program) noexcept;
// RenderContext::ResyncHostProtection (a guest mprotect replaced the host protection).
void ResyncProtection(uint64_t address, uint64_t size) noexcept;

// Arms the write watch over the range and returns its version. Never 0. The bytes read after it
// are at least as new as the version: a store it did not see gives the next call another version.
enum class WatchReason : uint8_t { Texture, Target, Count }; // what the statistics call it
[[nodiscard]] uint64_t Version(uint64_t address, uint64_t size,
                               WatchReason why = WatchReason::Texture);
// The same without arming: only meaningful next to an earlier Version() of the range.
[[nodiscard]] uint64_t PeekVersion(uint64_t address, uint64_t size) noexcept;
// The version counter of every host page of the range, in order (0 for a page nothing ever watched): which pages
// a CPU or buffer store reached between two calls, not only whether any did. Arms nothing.
void PageVersions(uint64_t address, uint64_t size, std::vector<uint64_t>& out) noexcept;
// Advances whenever any version anywhere did: unchanged since a lookup = every cached version still
// holds. One relaxed load.
[[nodiscard]] uint64_t Epoch() noexcept;
// The same for a range, one counter per 4 MiB instead of one per page: a stamp taken before a Version()
// of the range and unchanged since = nothing there changed and all of it is still watched. 0: not
// kept (NPS5_PSM_WATCH), ask Version().
[[nodiscard]] uint64_t Stamp(uint64_t address, uint64_t size) noexcept;
// NPS5_PSM_WRITE_NOTE_ONCE (0 off, 1 on, 2 shadow): Sync::NoteGpuWrite notes a range once per tick and
// encoder while nothing reads page versions of it in between. BeginWriteNote: the serial of a note about
// to be made (before its version bumps). VersionsReadSince: whether Version, PeekVersion, PageVersions or
// Stamp may have read versions of [address, +size) after the note of that serial began (4 MiB regions,
// modulo a table: errs towards yes). Without the word nothing is recorded.
[[nodiscard]] int      WriteNoteOnce() noexcept;
[[nodiscard]] uint64_t BeginWriteNote() noexcept;
[[nodiscard]] bool     VersionsReadSince(uint64_t address, uint64_t size, uint64_t serial) noexcept;
// Counted for the "| quick" part of FormatStats (other modules' share of resolving).
enum class ResolveCount : uint8_t {
	LookupNs,   // NPS5_PSM_RESOLVE_LAPS=1: in ResolveOrdered for bound buffers (Bind)
	NotesNs,    // the same: in the written-range notes of those buffers
	Notes,      // Sync::NoteGpuWrite calls
	NoteRepeats, // of them: a range noted before in this tick and encoder, nothing between read versions
	NoteResets, // the table of noted ranges dropped: versions were read
	NoteShadow, // NPS5_PSM_WRITE_NOTE_ONCE=2: repeats noted all the same and checked
	NoteWrong,  // of them: the notes changed something
	MarkNs,     // NPS5_PSM_RESOLVE_LAPS=1: in Memory::MarkGpuWritten from Sync::NoteGpuWrite
	SurfacesNs, // the same: in NoteMemoryWritten
	BdaScans,   // ScanBdaFaults calls (always counted)
	BdaScanNs,  // their time (NPS5_PSM_BDA_SCAN_WIDE: psm_bdascan.h)
	Count
};
void CountResolve(ResolveCount what, uint64_t value = 1) noexcept;
[[nodiscard]] bool ResolveLaps() noexcept; // NPS5_PSM_RESOLVE_LAPS=1 (off): the laps and note counts above
// NPS5_PSM_WATCH, a sum of (default 0):
//   1  stamps: an unchanged texture is checked by its stamp, not by a counter per page
//   2  whole ranges: a store into a watched texture opens all the pages watched with it (the texture is
//      read again as a whole in any case), not its own page and, walking on, up to 16 at once
enum : uint32_t { WatchStamps = 1, WatchRanges = 2 };
void SetWatchMode(uint32_t mode) noexcept; // tests
// A store that walks through watched memory opens up to 2^n 16 KiB pages at once (default 16); tests.
void SetFaultAheadPages(uint32_t host_pages) noexcept;

// --- GPU writes -------------------------------------------------------------------------------
// The GPU writes [address, +size) in the tick being recorded (a storage buffer V#, DMA on the GPU
// timeline, an image written back to guest memory). Advances the range's version.
void MarkGpuWritten(uint64_t address, uint64_t size);
// NPS5_PSM_WRITE_LOG (psm_writelog.h): says so if the range is in the word's. Any thread.
void LogGuestWrite(const char* what, uint64_t address, uint64_t size);
// The GPU stores through guest pointers (BDA) in the tick being recorded: anywhere. Only
// ResolveOrdered and GpuWriteTickAny take it into account.
void MarkGpuWrittenAnywhere();
// An uncompleted tick writes part of the range. Any thread.
[[nodiscard]] bool IsGpuWritten(uint64_t address, uint64_t size) noexcept;
// The newest tick that writes guest memory (never taken back): at or below the completed tick, IsGpuWritten is false for every
// range. For callers that read it inline (keel/render.h gpu_written_newest).
[[nodiscard]] const std::atomic<uint64_t>* PendingNewestWord() noexcept;
// The newest uncompleted tick writing part of the range, 0 when none. Any thread.
// Does not know stores through guest pointers (MarkGpuWrittenAnywhere).
[[nodiscard]] uint64_t GpuWriteTick(uint64_t address, uint64_t size) noexcept;
// The same, taking every uncompleted store through a guest pointer as a write of the range: for
// the few CPU reads that must not be early (indirect records, counts, predicates). Not for the
// reads of every draw: with such stores in flight each one would wait for the GPU.
[[nodiscard]] uint64_t GpuWriteTickAny(uint64_t address, uint64_t size) noexcept;
// Before a CPU read of guest bytes: waits (Timeline::wait) for the newest uncompleted tick that
// writes them. Nothing is copied: the bytes are in guest memory. Returns whether it waited.
bool ReadbackRange(uint64_t address, uint64_t size);

// --- timeline (psmlead: wire to psm_sync at start) ----------------------------------------------
struct Timeline {
	uint64_t (*current)() = nullptr;         // Sync::CurrentTick
	uint64_t (*completed)() = nullptr;       // Sync::KnownGpuTick
	void (*wait)(uint64_t tick) = nullptr;   // [](uint64_t t) { Sync::Wait(t, WaitReason::CpuRead); }
};
void SetTimeline(const Timeline& timeline);

// --- CPU access to guest bytes (the watch does not trap it) -------------------------------------
// Copies guest bytes out. False when part of the range is not mapped (the rest is zeroed).
bool Read(uint64_t address, void* out, uint64_t size);
// Whether a page of [address, +size) may hold data: false when the host never touched any of its pages (they read as
// zeroes; reading them would fill and count them). mincore on the guest mapping (NPS5_PSM_DISPCAP).
[[nodiscard]] bool MayHoldData(uint64_t address, uint64_t size);
// Writes guest bytes around the watch and advances their version.
bool Write(uint64_t address, const void* data, uint64_t size);

// --- statistics --------------------------------------------------------------------------------
struct Stats {
	uint64_t resolves = 0, resolve_fast = 0, resolve_failed = 0, clamped = 0;
	// ResolveRange's remembered windows: answered (in resolve_fast too); missed because another window changed
	// (only without NPS5_PSM_RESOLVE_WINDOWED) / this window changed / a new flip / nothing there / another
	// range there; =2: answers checked against the lock, wrong ones. versions_read: repeats VersionsReadSince turned down.
	uint64_t quick_hits = 0, quick_void_global = 0, quick_void_window = 0, quick_flip = 0, quick_empty = 0,
	         quick_other = 0, quick_shadow = 0, quick_wrong = 0, versions_read_flags = 0;
	uint64_t resolve_counts[12] {}; // by ResolveCount
	uint64_t windows = 0, window_bytes = 0, windows_made = 0, windows_retired = 0, window_ns = 0;
	uint64_t window_flushes = 0; // batched window publications (NPS5_PSM_WINDOW_BATCH)
	uint64_t premap_bytes = 0, premap_pieces = 0; // windows made ahead of use (NPS5_PSM_PREMAP)
	uint64_t window_merges = 0; // windows replaced by a larger one over a border
	uint64_t windows_cut = 0;     // large windows that gave pages to a window over their border
	uint64_t retired_peak = 0;    // most bytes of replaced windows waiting for their tick
	uint64_t window_waits = 0;      // ResolveOrdered waits for work that writes pages changing buffer
	uint64_t windows_unordered = 0; // such pages changing buffer without a wait (Resolve)
	uint64_t any_marks = 0;     // MarkGpuWrittenAnywhere calls
	uint64_t blind_queries = 0; // GpuWriteTick calls while such stores were uncompleted
	uint64_t windows_evicted = 0; // idle ones that left because the GPU's memory ran short
	uint64_t used_bytes = 0, retired_bytes = 0; // windows resolved in the last 120 frames / on their way out
	uint64_t resident_bytes = 0;                // both residency sets
	uint64_t device_bytes = 0, device_limit = 0; // currentAllocatedSize / recommendedMaxWorkingSetSize
	uint64_t alias_ranges  = 0; // second buffers over the same pages (must stay 0)
	uint64_t residency_commits = 0, residency_ns = 0, residency_count = 0;
	uint64_t uploads = 0, upload_bytes = 0, upload_chunks = 0;
	uint64_t faults = 0, fault_pages = 0, watch_calls = 0, watch_pages = 0, cpu_notes = 0;
	// The watch by reason (WatchReason): faults, arms (runs of pages protected).
	uint64_t fault_why[2] {}, arm_why[2] {};
	uint64_t fault_again = 0;  // in a page that also faulted one or two flips ago (rewritten every frame)
	uint64_t fault_ranges = 0; // faults that opened a whole watched range (WatchRanges)
	uint64_t fault_ns = 0, arm_ns = 0; // in HandleFault / in arming, the protection calls included
	uint64_t arm_failed = 0;           // pages the host would not protect: taken as written at every check
	uint64_t checks = 0, check_pages = 0, stamp_checks = 0; // Version calls, counters read; Stamp calls
	uint64_t gpu_marks = 0, readback_waits = 0;
	uint64_t pending_scans = 0, pending_scanned = 0; // GpuWriteTick: the list looked at, its entries
	uint64_t pending_wrong = 0;                      // NPS5_PSM_PENDING_INDEX=2: index answers unlike the walk
	uint64_t bda_pages = 0, bda_faults = 0, bda_faults_unmapped = 0, bda_table_rebuilds = 0;
	uint64_t bda_fault_frames = 0; // flips in which a shader met a page that was missing (it read zeros)
	uint64_t bda_window_pages = 0; // made resident around a first touch (KYTY_BDA_FAULT_NEIGHBOURS_KB)
	uint64_t mapped_bytes = 0, mapped_ranges = 0;
};
[[nodiscard]] Stats GetStats() noexcept; // totals since start (gauges: windows*, mapped*)
// "mem win 40/640MB up 12.3MB ..." of the difference to the previous call divided by `frames`.
int FormatStats(char* out, int size, uint32_t frames);
int FormatWatchStats(char* out, int size, uint32_t frames); // the write watch by reason
int FormatCensus(char* out, int size); // NPS5_PSM_CENSUS: the mapped game memory and the windows, one line

// NPS5_PSM_MEM_GROWTH (psm_mem_growth.h): recording-thread snapshot of psm_memory's live allocations.
struct AllocSnapshot {
	uint64_t windows_count     = 0, windows_bytes     = 0; // active + retiring guest-memory windows
	uint64_t upload_ring_count = 0, upload_ring_bytes = 0; // upload ring chunks (free + busy + open)
	uint64_t bda_count         = 0, bda_bytes         = 0; // BDA page table, fault bitmap, null buffer
	uint64_t mapped_ranges     = 0, mapped_bytes      = 0;
	uint64_t device_bytes      = 0;
};
[[nodiscard]] AllocSnapshot GetAllocSnapshot() noexcept;

// At a flip: releases what completed ticks used last, scans the BDA fault bitmap and lets go of
// windows nothing resolved for NPS5_PSM_RESIDENT_FRAMES flips (default 120, 0: never; with
// NPS5_PSM_RESIDENT_MB only while more than that is allocated on the device).
void FrameEnd();
// NPS5_PSM_MEMLOG=1 (psm_memlog.h): at a GPU error of `tick`, its windows and the last lifetime events (stderr). Any thread.
void DumpMemLog(uint64_t tick);
[[nodiscard]] uint64_t MemLogHoles();

#ifdef __OBJC__

// Buffers are not retained by the ref (windows outlive the tick that resolved them).
struct BufferRef {
	__unsafe_unretained id<MTLBuffer> buffer = nil; // nil: not mapped (null buffer, see Null())
	uint64_t offset                          = 0;
	uint64_t gpu_address                     = 0; // buffer.gpuAddress + offset
	uint64_t size                            = 0; // usable bytes from offset: size asked, clamped to the mapping
	bool     alias                           = false; // a second buffer over the pages (Stats::alias_ranges):
	                                                   // GPU writes made through the other one may be read old
	explicit operator bool() const noexcept { return buffer != nil; }
};

// --- set-up (psm_device) ------------------------------------------------------------------------
// Before the first Resolve. queue: gets the residency sets (nil: the caller attaches them).
void Init(id<MTLDevice> device, id<MTLCommandQueue> queue);
void Shutdown();
// Windows are hazard-tracked by Metal only without psm_sync's fences (NPS5_PSM_FENCES=0 or
// NPS5_PSM_UNTRACKED=0): tracking sees buffer bindings only, never BDA or argument-buffer pointers.
void SetUntracked(bool untracked);
// New windows enter the BDA page table together at the next CommitResidency (one residency commit for
// a burst). Default off; NPS5_PSM_WINDOW_BATCH=1.
void SetBatchPublish(bool on);
// A diagnostic: names the memory a 64-bit value points into, for a register of a stalled thread (psm_stallsample.h): a host
// pointer into a window's view or into the guest arena, or a guest address: "win <guest base>+<MB>MB <what>", "guest
// <address> no window", ... "" for anything else. Takes the window lock: never from a thread that is stopped.
std::string DescribeAddress(uint64_t value);
// NPS5_PSM_PREMAP=<file>: the guest ranges that had windows in earlier sessions are made again, at most
// `mb_per_frame` MB at each flip and `cap_mb` MB in all, while the game loads (their pages already
// touched), so the draw that needs them finds them. The file is written again at exit and every few
// minutes (earlier ranges stay). Default off. A null or empty path turns it off.
// `budget_us`: the longest a flip looks through the list (NPS5_PSM_PREMAP_US, 1500 in a game; 0: no limit).
void SetPremap(const char* path, uint64_t mb_per_frame, uint64_t cap_mb, uint64_t budget_us = 0);

// --- guest range -> buffer ----------------------------------------------------------------------
// One contiguous buffer holding [address, +size). A range running past its mapping is clamped
// (ref.size < size); an unmapped address gives a nil buffer. Write access also does
// MarkGpuWritten. A guest page has one MTLBuffer at a time (Metal 3 does not make GPU writes through
// one buffer visible through another): refs of one page taken after each other name the same buffer,
// except that a range over a window border gets a new window that takes its pages over.
BufferRef Resolve(uint64_t address, uint64_t size, Access access = Access::Read);
// For a range a shader is about to use: when its pages change buffer while uncompleted work writes
// them, that work is committed and waited for first (rare: a first use over a window border), or
// the new buffer would be read before the old one's writes are there. May end the open command
// buffer: no encoder may be held across it, and what was resolved before it (the tick changed)
// must be resolved again. Resolve itself never waits ("unordered" in the statistics).
BufferRef ResolveOrdered(uint64_t address, uint64_t size, Access access = Access::Read);
// Since the last call a Resolve gave pages another buffer while work up to this tick still wrote them
// ("unordered"); 0: none did. Who resolves several ranges of one draw asks once behind them, waits for
// the tick and resolves them again.
[[nodiscard]] uint64_t TakeUnorderedTick() noexcept;
// GPU address of one guest byte (0: not mapped).
[[nodiscard]] uint64_t GpuAddress(uint64_t address);
// A zeroed buffer for null descriptors (64 KiB; writes to it are harmless and readable).
BufferRef Null();

// --- per-draw uploads ----------------------------------------------------------------------------
struct UploadRef {
	__unsafe_unretained id<MTLBuffer> buffer = nil;
	uint64_t offset                          = 0;
	uint64_t gpu_address                     = 0;
	void*    cpu                             = nullptr; // write only, before the tick is committed
};
// Valid for the tick being recorded.
UploadRef Alloc(uint64_t size, uint64_t align = 16);
UploadRef Upload(const void* data, uint64_t size, uint64_t align = 16);

// --- guest pointers in shaders (BDA) --------------------------------------------------------------
// Kyty's SPIR-V get_bda_pointer(): descriptor kinds BdaPagetable and FaultBuffer, as it declares
// them: `ulong table[2^26]`, index = guest >> 14, entry = GPU address of that 16 KiB guest page (0:
// missing), and an atomic uint bitmap of one bit per missing page read. Both resident. The table
// object can change when guest memory is mapped: ask again for every draw/dispatch that binds it.
// Lazy: the table names the windows that exist (what bindings resolved, what pointers read before).
// A pointer to any other page reads 0 (a store is dropped) and sets its bit in the bitmap; when that
// tick has completed the window is made, resident and stays, so later work sees the page: wrong for
// the frames in flight only, but for good in a dispatch that runs once. NPS5_PSM_BDA_EAGER=1: all
// guest memory the game touched is in the table from the start.
id<MTLBuffer> BdaPageTable();
id<MTLBuffer> BdaFaultBuffer();
// Work about to be recorded reads [address, +size) through a pointer: what is mapped of it is in the
// table from now on, and stays. Returns how many pieces were missing. Before BdaPageTable().
uint32_t BackPointer(uint64_t address, uint64_t size);

// --- residency -----------------------------------------------------------------------------------
// Static: guest windows, upload chunks, BDA tables. Dynamic: textures/heaps of the other packages.
enum class ResidencyClass : uint8_t { Static, Dynamic, Count };
[[nodiscard]] id<MTLResidencySet> ResidencySet(ResidencyClass cls);
// A diagnostic for the long-frame line, called once a frame: what each set's commits since the last call carried
// ("residency: dynamic set 2 commits 44.1 ms +1061 -0 of 4203 (2100 MiB)"); "" when no commit.
std::string ResidencyDiag();
// Any thread. The allocation is held until RemoveResident's tick completed.
void AddResident(id<MTLAllocation> allocation, ResidencyClass cls = ResidencyClass::Dynamic);
void RemoveResident(id<MTLAllocation> allocation);
// psm_device: before every [cb commit]. Also releases what completed ticks used last.
void CommitResidency();
// An allocation was added to a residency set since the set's last commit (any thread).
[[nodiscard]] bool ResidencyDirty() noexcept;
// Commits the sets that have changes, nothing else (no release, no page-table flush): what was added is resident for
// committed work too from here on. The recording thread.
void CommitNewResidents();
// NPS5_PSM_WINDOW_BATCH: the windows made since the last call enter the page table now (one residency commit).
void FlushPendingBda();

#endif // __OBJC__

} // namespace Libs::Graphics::Psm::Memory

#endif // KYTY_GRAPHICS_PSM_MEMORY_H_
