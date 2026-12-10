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

#include <cstdint>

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

// --- CPU writes (any thread) ------------------------------------------------------------------
// RenderContext::HandleFault, in the faulting thread's signal handler. True: the access retries.
[[nodiscard]] bool HandleFault(uint64_t address, bool is_write) noexcept;
// RenderContext::InvalidateMemory / PrepareHostOverwrite / DiscardForHostOverwrite, and every write
// of guest memory by the command processor itself (it goes around the watch). Opens the pages and
// advances their version. True when something there was watched.
bool NoteCpuWrite(uint64_t address, uint64_t size) noexcept;
// RenderContext::ResyncHostProtection (a guest mprotect replaced the host protection).
void ResyncProtection(uint64_t address, uint64_t size) noexcept;

// Arms the write watch over the range and returns its version. Never 0.
[[nodiscard]] uint64_t Version(uint64_t address, uint64_t size);
// The same without arming: only meaningful next to an earlier Version() of the range.
[[nodiscard]] uint64_t PeekVersion(uint64_t address, uint64_t size) noexcept;
// Advances whenever any version anywhere did: unchanged since a lookup = every cached version still
// holds. One relaxed load.
[[nodiscard]] uint64_t Epoch() noexcept;
// A store that walks through watched memory opens up to 2^n 16 KiB pages at once (default 16); tests.
void SetFaultAheadPages(uint32_t host_pages) noexcept;

// --- GPU writes -------------------------------------------------------------------------------
// The GPU writes [address, +size) in the tick being recorded (a storage buffer V#, DMA on the GPU
// timeline, an image written back to guest memory). Advances the range's version.
void MarkGpuWritten(uint64_t address, uint64_t size);
// An uncompleted tick writes part of the range. Any thread.
[[nodiscard]] bool IsGpuWritten(uint64_t address, uint64_t size) noexcept;
// The newest uncompleted tick writing part of the range, 0 when none. Any thread.
[[nodiscard]] uint64_t GpuWriteTick(uint64_t address, uint64_t size) noexcept;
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
// Writes guest bytes around the watch and advances their version.
bool Write(uint64_t address, const void* data, uint64_t size);

// --- statistics --------------------------------------------------------------------------------
struct Stats {
	uint64_t resolves = 0, resolve_fast = 0, resolve_failed = 0, clamped = 0;
	uint64_t windows = 0, window_bytes = 0, windows_made = 0, windows_retired = 0, window_ns = 0;
	uint64_t window_merges = 0; // windows replaced by a larger one over a border
	uint64_t alias_ranges  = 0; // second buffers over the same pages (must stay 0)
	uint64_t residency_commits = 0, residency_ns = 0, residency_count = 0;
	uint64_t uploads = 0, upload_bytes = 0, upload_chunks = 0;
	uint64_t faults = 0, fault_pages = 0, watch_calls = 0, watch_pages = 0, cpu_notes = 0;
	uint64_t gpu_marks = 0, readback_waits = 0;
	uint64_t bda_pages = 0, bda_faults = 0, bda_faults_unmapped = 0, bda_table_rebuilds = 0;
	uint64_t mapped_bytes = 0, mapped_ranges = 0;
};
[[nodiscard]] Stats GetStats() noexcept; // totals since start (gauges: windows*, mapped*)
// "mem win 40/640MB up 12.3MB ..." of the difference to the previous call divided by `frames`.
int FormatStats(char* out, int size, uint32_t frames);

// At a flip: retires windows and upload chunks, scans the BDA fault bitmap.
void FrameEnd();

#ifdef __OBJC__

// Buffers are not retained by the ref (windows outlive the tick that resolved them).
struct BufferRef {
	__unsafe_unretained id<MTLBuffer> buffer = nil; // nil: not mapped (null buffer, see Null())
	uint64_t offset                          = 0;
	uint64_t gpu_address                     = 0; // buffer.gpuAddress + offset
	uint64_t size                            = 0; // usable bytes from offset: size asked, clamped to the mapping
	explicit operator bool() const noexcept { return buffer != nil; }
};

// --- set-up (psm_device) ------------------------------------------------------------------------
// Before the first Resolve. queue: gets the residency sets (nil: the caller attaches them).
void Init(id<MTLDevice> device, id<MTLCommandQueue> queue);
void Shutdown();
// Windows are hazard-tracked by Metal only without psm_sync's fences (NPS5_PSM_FENCES=0 or
// NPS5_PSM_UNTRACKED=0): tracking sees buffer bindings only, never BDA or argument-buffer pointers.
void SetUntracked(bool untracked);

// --- guest range -> buffer ----------------------------------------------------------------------
// One contiguous buffer holding [address, +size). A range running past its mapping is clamped
// (ref.size < size); an unmapped address gives a nil buffer. Write access also does
// MarkGpuWritten. A guest page has one MTLBuffer at a time (Metal 3 does not make GPU writes through
// one buffer visible through another): refs of one page taken after each other name the same buffer,
// except that a range over a window border replaces the windows it touches.
BufferRef Resolve(uint64_t address, uint64_t size, Access access = Access::Read);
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
// The first call makes the mapped guest memory visible to the GPU (NPS5_PSM_BDA_EAGER=0: only
// pages the bitmap reported, one frame late).
id<MTLBuffer> BdaPageTable();
id<MTLBuffer> BdaFaultBuffer();

// --- residency -----------------------------------------------------------------------------------
// Static: guest windows, upload chunks, BDA tables. Dynamic: textures/heaps of the other packages.
enum class ResidencyClass : uint8_t { Static, Dynamic, Count };
[[nodiscard]] id<MTLResidencySet> ResidencySet(ResidencyClass cls);
// Any thread. The allocation is held until RemoveResident's tick completed.
void AddResident(id<MTLAllocation> allocation, ResidencyClass cls = ResidencyClass::Dynamic);
void RemoveResident(id<MTLAllocation> allocation);
// psm_device: before every [cb commit]. Free when nothing changed.
void CommitResidency();

#endif // __OBJC__

} // namespace Libs::Graphics::Psm::Memory

#endif // KYTY_GRAPHICS_PSM_MEMORY_H_
