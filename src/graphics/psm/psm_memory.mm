// psm: guest memory on the GPU without copies (psm_memory.h).
//
// Windows. Guest memory is reached through no-copy MTLBuffers over 16 MiB aligned pieces, cut to the
// contiguous run of mapped guest memory they lie in, so a hole never gets into a buffer and nothing
// is ever zero-filled or copied. Windows never overlap: Metal 3 gives no way to make pages the GPU
// wrote through one MTLBuffer visible through another over the same pages (measured: no barrier,
// fence or event does), so every guest page has exactly one buffer, the same for bindings, BDA
// pointers and copies. A range that crosses a window border gets a new window that takes its pages
// over: small windows it touches join it whole and go (they live until the open tick completed),
// large ones keep their buffer and only lose those pages. Each window is made over a private read-write
// mach_vm_remap of the guest view: one call whatever number of mappings the range spans, and the
// page watch of the guest view (a store trap) never gets in the way of making a buffer.
//
// The idea of aligned lazily made no-copy windows, cut at holes, is PS4Recomp's (GuestBuffer in
// ps4_gnm_draw.mm, GPL-2.0-or-later); the code is not.

#import <Metal/Metal.h>

#include "common/guestAddress.h"
#if defined(KEEL_GPU)
#include "keel/cap/capHook.h"
#include "keel/render.h"
#endif
#include "graphics/psm/psm_bdascan.h"
#include "graphics/psm/psm_pendidx.h"
#include "graphics/psm/psm_memory.h"
#include "graphics/psm/psm_memlog.h"
#include "graphics/psm/psm_ptrcap.h"
#include "graphics/psm/psm_dispcap.h"
#include "graphics/psm/psm_premap.h"
#include "graphics/psm/psm_stage.h"
#include "graphics/psm/psm_writelog.h"
#include "graphics/psm/psm_inflight.h"

#ifndef PSM_MEMORY_TESTS
#include "common/virtualMemory.h"
#include "graphics/host_gpu/gpuTouchedPages.h"
#include "kernel/memory.h"
#endif

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <os/lock.h>
#include <sys/mman.h>
#include <time.h>
#include <unordered_map>
#include <utility>
#include <vector>

namespace Libs::Graphics::Psm::Memory {

namespace {

constexpr uint64_t HostPage      = 16384;
constexpr uint32_t HostPageBits  = 14;
constexpr uint64_t AddressLimit  = uint64_t {1} << 40u;
constexpr uint32_t SlotBits      = 24; // 16 MiB windows
constexpr uint64_t SlotBytes     = uint64_t {1} << SlotBits;
constexpr uint64_t SlotCount     = AddressLimit >> SlotBits;
constexpr uint64_t MergeBytes    = uint64_t {64} << 20u; // a larger window is cut, not made again
constexpr uint32_t RegionBits    = 22; // 4 MiB of versions and watches
constexpr uint64_t RegionBytes   = uint64_t {1} << RegionBits;
constexpr uint64_t RegionCount   = AddressLimit >> RegionBits;
constexpr uint32_t RegionPages   = RegionBytes / HostPage;
constexpr uint64_t UploadChunk   = uint64_t {4} << 20u;
constexpr uint64_t BdaPages      = AddressLimit / HostPage;
constexpr uint64_t BdaTableBytes = BdaPages * sizeof(uint64_t); // 512 MiB of address space
constexpr uint64_t BdaChunkBytes = uint64_t {2} << 20u;          // 4 GiB of guest memory
constexpr uint64_t BdaChunks     = BdaTableBytes / BdaChunkBytes;
constexpr uint64_t FaultBytes    = BdaPages / 8;
constexpr uint64_t NullBytes     = 65536;

struct UnfairLock {
	os_unfair_lock raw = OS_UNFAIR_LOCK_INIT;
	void           lock() noexcept { os_unfair_lock_lock(&raw); }
	void           unlock() noexcept { os_unfair_lock_unlock(&raw); }
};
using Guard = std::lock_guard<UnfairLock>;

uint64_t NowNs() noexcept {
	return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

constexpr uint64_t Down(uint64_t v, uint64_t a) {
	return v & ~(a - 1);
}
constexpr uint64_t Up(uint64_t v, uint64_t a) {
	return (v + a - 1) & ~(a - 1);
}

bool EnvOn(const char* name, bool fallback) {
	const char* v = std::getenv(name);
	return v == nullptr || *v == 0 ? fallback : !(v[0] == '0' && v[1] == 0);
}
int64_t EnvInt(const char* name, int64_t fallback) {
	const char* v = std::getenv(name);
	return v == nullptr || *v == 0 ? fallback : std::strtoll(v, nullptr, 0);
}
uint64_t EnvMb(const char* name, uint64_t fallback_mb) {
	const char* v = std::getenv(name);
	return (v == nullptr || *v == 0 ? fallback_mb : std::strtoull(v, nullptr, 0)) << 20u;
}

#ifdef PSM_MEMORY_TESTS
std::atomic<bool> g_test_refuse {false}; // no page can be protected
#endif

// The host protection of the guest's own view: writable = no trap, else the first store traps.
bool ProtectGuest(uint64_t address, uint64_t size, bool writable) noexcept {
#ifdef PSM_MEMORY_TESTS
	if (g_test_refuse && !writable) return false;
	return ::mprotect(Guest::Ptr<void>(address), size, writable ? PROT_READ | PROT_WRITE : PROT_READ) == 0;
#else
	return LibKernel::Memory::ProtectGuestHostMemory(
	    address, size,
	    writable ? Common::VirtualMemory::Mode::ReadWrite : Common::VirtualMemory::Mode::Read);
#endif
}

struct AtomicStats {
	std::atomic<uint64_t> resolves {0}, resolve_fast {0}, resolve_failed {0}, clamped {0};
	std::atomic<uint64_t> windows {0}, window_bytes {0}, windows_made {0}, windows_retired {0},
	    window_ns {0}, window_flushes {0}, premap_bytes {0}, premap_pieces {0}, window_merges {0}, alias_ranges {0},
	    windows_evicted {0}, windows_cut {0}, retired_peak {0},
	    window_waits {0}, windows_unordered {0}, any_marks {0}, blind_queries {0};
	// ResolveRange's remembered windows (NPS5_PSM_QUICK_RESOLVE / NPS5_PSM_RESOLVE_WINDOWED), by outcome.
	std::atomic<uint64_t> quick_hits {0}, quick_void_global {0}, quick_void_window {0}, quick_flip {0},
	    quick_empty {0}, quick_other {0}, quick_shadow {0}, quick_wrong {0}, versions_read_flags {0};
	std::atomic<uint64_t> residency_commits {0}, residency_ns {0}, residency_count {0};
	std::atomic<uint64_t> uploads {0}, upload_bytes {0}, upload_chunks {0};
	std::atomic<uint64_t> faults {0}, fault_pages {0}, watch_calls {0}, watch_pages {0},
	    cpu_notes {0};
	std::atomic<uint64_t> fault_why[2] {}, arm_why[2] {}, fault_again {0}, fault_ranges {0}, fault_ns {0},
	    arm_ns {0}, arm_failed {0}, checks {0}, check_pages {0}, stamp_checks {0};
	std::atomic<uint64_t> gpu_marks {0}, readback_waits {0}, pending_scans {0}, pending_scanned {0}, pending_wrong {0};
	std::atomic<uint64_t> bda_pages {0}, bda_faults {0}, bda_faults_unmapped {0},
	    bda_table_rebuilds {0}, bda_fault_frames {0}, bda_window_pages {0};
};
AtomicStats g_stats;
// NPS5_PSM_MEMLOG=1 / NPS5_PSM_RETIRE_HOLD=<ticks> / NPS5_PSM_BDA_FLAT=1 (psm_memlog.h; diagnostics, default off).
bool          g_memlog         = false;
uint64_t      g_retire_hold    = 0;
uint64_t      g_leave_hold     = 0; // NPS5_PSM_LEAVE_HOLD: the same for allocations RemoveResident let go
int           g_leave_kind     = 0; // NPS5_PSM_LEAVE_HOLD_KIND: 0 all, 1 textures only, 2 buffers only
bool          g_bda_force_flat = false;
MemLog::Log&  ML() {
	static auto* log = new MemLog::Log();
	return *log;
}
void        Add(std::atomic<uint64_t>& counter, uint64_t value = 1) noexcept {
    counter.fetch_add(value, std::memory_order_relaxed);
}

Timeline g_timeline;
uint64_t Tick() noexcept {
	return g_timeline.current != nullptr ? g_timeline.current() : 0;
}
uint64_t DoneTick() noexcept {
	return g_timeline.completed != nullptr ? g_timeline.completed() : UINT64_MAX;
}

// --- mapped guest memory -----------------------------------------------------------------------
// Contiguous runs, base -> end; neighbours are merged.
UnfairLock                   g_runs_lock;
std::map<uint64_t, uint64_t> g_runs;
std::atomic<uint64_t>        g_mapped_bytes {0};
std::atomic<uint64_t>        g_map_generation {1};

bool FindRun(uint64_t address, uint64_t& base, uint64_t& end) noexcept {
	const Guard lock(g_runs_lock);
	auto        it = g_runs.upper_bound(address);
	if (it == g_runs.begin()) return false;
	--it;
	if (address >= it->second) return false;
	base = it->first;
	end  = it->second;
	return true;
}

// Where the first range after an address that is in none begins (UINT64_MAX: there is none).
uint64_t NextRun(uint64_t address) noexcept {
	const Guard lock(g_runs_lock);
	const auto  it = g_runs.upper_bound(address);
	return it != g_runs.end() ? it->first : UINT64_MAX;
}

// --- versions and the CPU write watch ------------------------------------------------------------
struct Region {
	UnfairLock            lock;
	std::atomic<uint64_t> watched[RegionPages / 64] {};
	std::atomic<uint32_t> version[RegionPages] {};
	// Stores that walk through the region open pages ahead of themselves (HandleFault).
	std::atomic<uint32_t> walk_next {UINT32_MAX}, walk_pages {1};
	// Advances with any version of the region (Stamp).
	std::atomic<uint32_t> stamp {0};
	// Pages whose bit in `watched` is set and that are not protected yet (under `lock`).
	std::atomic<uint32_t> arming {0};
	// The range a page was watched with (WatchRanges): its first and last page here, 0: none, or the
	// page is part of two. Written under `lock`, read in the fault handler.
	std::atomic<uint32_t> range[RegionPages] {};
	std::atomic<uint32_t> fault_flip[RegionPages] {}; // statistics
	std::atomic<uint8_t>  why[RegionPages] {};
};
static_assert(sizeof(AtomicStats::fault_why) / sizeof(std::atomic<uint64_t>) == size_t(WatchReason::Count));
std::atomic<uint32_t> g_watch_mode {0};
std::atomic<uint32_t> g_flip {16};
std::atomic<Region*>  g_regions[RegionCount];
std::atomic<uint64_t> g_epoch {1};
std::atomic<uint32_t> g_fault_ahead {16};

Region* FindRegion(uint64_t address) noexcept {
	return address < AddressLimit ? g_regions[address >> RegionBits].load(std::memory_order_acquire)
	                              : nullptr;
}
Region* GetRegion(uint64_t address) {
	auto& slot   = g_regions[address >> RegionBits];
	auto* region = slot.load(std::memory_order_acquire);
	if (region == nullptr) {
		auto* made = new Region();
		if (slot.compare_exchange_strong(region, made, std::memory_order_acq_rel)) return made;
		delete made;
	}
	return region;
}

// Calls fn(region base, first page, last page) for every 4 MiB region the range touches.
template <typename Fn>
void ForEachRegion(uint64_t address, uint64_t size, Fn&& fn) {
	if (size == 0 || address >= AddressLimit) return;
	const uint64_t end = size < AddressLimit - address ? address + size : AddressLimit;
	for (uint64_t at = address; at < end;) {
		const uint64_t base  = Down(at, RegionBytes);
		const uint64_t stop  = std::min(end, base + RegionBytes);
		const auto     first = uint32_t((at - base) >> HostPageBits);
		const auto     last  = uint32_t((stop - base + HostPage - 1) >> HostPageBits);
		fn(base, first, last);
		at = stop;
	}
}

// Runs of consecutive pages of [first, last) for which take(page) is true: fn(first, last).
template <typename Take, typename Fn>
void ForEachPageRun(uint32_t first, uint32_t last, Take&& take, Fn&& fn) {
	for (uint32_t page = first; page < last;) {
		if (!take(page)) {
			page++;
			continue;
		}
		const uint32_t start = page;
		while (page < last && take(page)) page++;
		fn(start, page);
	}
}

bool Watched(const Region& r, uint32_t page) noexcept {
	return (r.watched[page / 64].load(std::memory_order_acquire) >> (page % 64u) & 1u) != 0;
}

// Opens the watched pages of [first, last) and advances their versions. Returns the pages opened.
// Async-signal context allowed. In this order: the watch bit, the version, the stamp, the protection.
// Version() reads the counters first and the bits behind them, so whoever has the new counter finds
// the bit gone and waits (the lock) until it can watch the page again; and no store gets through
// before both are out.
uint32_t ReleaseWatch(Region& r, uint64_t base, uint32_t first, uint32_t last) noexcept {
	const Guard lock(r.lock);
	uint32_t    opened = 0;
	ForEachPageRun(
	    first, last, [&](uint32_t p) { return Watched(r, p); },
	    [&](uint32_t from, uint32_t to) {
		    for (uint32_t p = from; p < to; p++) {
			    r.watched[p / 64].fetch_and(~(uint64_t {1} << (p % 64u)), std::memory_order_acq_rel);
			    r.version[p].fetch_add(1, std::memory_order_acq_rel);
		    }
		    r.stamp.fetch_add(1, std::memory_order_acq_rel);
		    opened += to - from;
		    (void)ProtectGuest(base + uint64_t {from} * HostPage, uint64_t {to - from} * HostPage,
		                       true);
	    });
	if (opened != 0) g_epoch.fetch_add(1, std::memory_order_acq_rel);
	return opened;
}

// A page that could not be protected: its stores are not seen, so each check takes it as written.
void ArmFailed(Region& r, uint32_t first, uint32_t last) noexcept {
	for (uint32_t p = first; p < last; p++) {
		r.watched[p / 64].fetch_and(~(uint64_t {1} << (p % 64u)), std::memory_order_acq_rel);
		r.version[p].fetch_add(1, std::memory_order_acq_rel);
	}
	r.stamp.fetch_add(1, std::memory_order_acq_rel);
	g_epoch.fetch_add(1, std::memory_order_acq_rel);
	Add(g_stats.arm_failed, last - first);
}

void ArmWatch(Region& r, uint64_t base, uint32_t first, uint32_t last, WatchReason why) {
	const Guard    lock(r.lock);
	const uint64_t start = NowNs();
	// The pages watched together here. A page that another range watches too belongs to neither: a store
	// into the rest of one must not open it.
	const uint32_t range = (first + 1) << 16u | last;
	for (uint32_t p = first; p < last; p++) {
		auto& at = r.range[p];
		if (!Watched(r, p)) {
			at.store(range, std::memory_order_relaxed);
		} else if (at.load(std::memory_order_relaxed) != range) {
			at.store(0, std::memory_order_relaxed);
		}
	}
	r.arming.fetch_add(1, std::memory_order_acq_rel);
	ForEachPageRun(
	    first, last, [&](uint32_t p) { return !Watched(r, p); },
	    [&](uint32_t from, uint32_t to) {
		    // Only mapped memory can be protected; holes count as never written.
		    for (uint32_t p = from; p < to; p++) {
			    r.why[p].store(uint8_t(why), std::memory_order_relaxed);
			    r.watched[p / 64].fetch_or(uint64_t {1} << (p % 64u), std::memory_order_acq_rel);
		    }
		    uint64_t       at  = base + uint64_t {from} * HostPage;
		    const uint64_t end = base + uint64_t {to} * HostPage;
		    while (at < end) {
			    uint64_t run_base = 0, run_end = 0;
			    if (!FindRun(at, run_base, run_end)) {
				    at += HostPage;
				    continue;
			    }
			    const uint64_t stop = std::min(end, Up(run_end, HostPage));
			    if (!ProtectGuest(at, stop - at, false)) {
				    (void)ProtectGuest(at, stop - at, true); // none of them half way
				    ArmFailed(r, uint32_t((at - base) >> HostPageBits),
				              uint32_t((stop - base) >> HostPageBits));
			    }
			    at = stop;
		    }
		    Add(g_stats.watch_calls);
		    Add(g_stats.watch_pages, to - from);
		    Add(g_stats.arm_why[size_t(why)]);
	    });
	r.arming.fetch_sub(1, std::memory_order_acq_rel);
	Add(g_stats.arm_ns, NowNs() - start);
}

// --- windows -------------------------------------------------------------------------------------
struct Window {
	uint64_t      base = 0, end = 0; // the guest pages it is the buffer of
	uint64_t      origin = 0;        // guest address of the buffer's first byte (<= base)
	uint64_t      gpu  = 0;          // of base
	uint64_t      tick = 0; // retired: the last tick that may use it
	uint64_t      used = 0; // frame of the last resolve
	id<MTLBuffer> buffer;
	std::shared_ptr<char> share; // held by every window of the buffer (one cut in two)
	bool          settled = false; // was cut, or took part of a cut window: joined whole next time
	bool          alias = false; // over pages that also have another buffer (counted: alias_ranges)
	bool          listed = false; // retired: still in the page table
	bool          pending = false; // made, not in the page table yet (g_bda_pending)
	uint64_t      serial  = 0;     // its generation counter: g_window_gen[serial % WindowGens]
};

// NPS5_PSM_RESOLVE_WINDOWED: what ResolveRange remembers of a window holds while that window's
// generation stays (RetireWindow, TrimWindow), not only while no window anywhere changed (the global
// g_window_changes, which a title that makes a window or two a frame moves several times a frame).
// Windows share a counter when their serials meet modulo the table: a change of one only makes the
// other's entries miss. Counters never go back, so an entry of a window that went never holds again.
constexpr uint32_t    WindowGens = 4096;
std::atomic<uint64_t> g_window_gen[WindowGens] {};
uint64_t              g_window_serial = 1; // under g_win_lock
std::atomic<uint64_t>& WindowGen(const Window* w) noexcept {
	return g_window_gen[w->serial % WindowGens];
}
void NewWindowSerial(Window* w) noexcept {
	w->serial = g_window_serial++;
}
#ifdef PSM_MEMORY_TESTS
bool g_test_no_gen_bump = false; // a window that changes without saying so (the shadow check's negative control)
#endif
void BumpWindowGen(const Window* w) noexcept {
#ifdef PSM_MEMORY_TESTS
	if (g_test_no_gen_bump) return;
#endif
	WindowGen(w).fetch_add(1, std::memory_order_acq_rel);
}

UnfairLock                  g_win_lock;
// NPS5_PSM_WINDOW_BATCH=1: new windows enter the page table together, after one residency commit
// (FlushPendingBda, at every command commit), not each after a commit of its own.
bool                        g_batch_publish = false;
std::vector<Window*>        g_bda_pending;       // under g_win_lock
std::map<uint64_t, Window*> g_windows;           // by base, never overlapping; under g_win_lock
Window*                     g_slots[SlotCount];  // the window last found for each 16 MiB of addresses
std::vector<Window*>        g_alias;             // the exceptions (a union past g_max_union)
std::vector<Window*>        g_retired;
std::vector<std::pair<uint64_t, uint64_t>> g_remap; // what an unmap left of windows: make again for BDA
uint64_t                    g_max_union = uint64_t {4} << 30u;
// Windows no one resolved for a while give their memory back to the system (EvictIdle).
uint64_t g_frame            = 1;   // flips
uint64_t g_resident_frames  = 120; // idle this long: may leave (0: never)
uint64_t g_resident_budget  = 0;   // only while more than this is allocated on the device (0: always)
uint64_t g_gpu_limit        = 0;   // recommendedMaxWorkingSetSize
uint64_t g_bda_used[SlotCount / 64] {}; // 16 MiB pieces a shader pointer was seen to read: they stay
uint64_t g_evicted_slots[SlotCount / 64] {}; // not mapped again for shader pointers on suspicion
bool     TestBit(const uint64_t* bits, uint64_t i) { return (bits[i / 64] >> (i % 64u) & 1u) != 0; }
void     SetBit(uint64_t* bits, uint64_t i) { bits[i / 64] |= uint64_t {1} << (i % 64u); }
std::map<std::pair<uint64_t, uint64_t>, uint64_t> g_refused; // ranges no buffer could be made of -> map generation

id<MTLDevice>       g_device;
id<MTLCommandQueue> g_queue;
bool                g_untracked = false;
uint64_t            g_max_window = uint64_t {1} << 30u;
id<MTLBuffer>       g_null;

// --- residency -----------------------------------------------------------------------------------
UnfairLock          g_res_lock;
id<MTLResidencySet> g_sets[int(ResidencyClass::Count)];
std::atomic<bool>   g_set_dirty[int(ResidencyClass::Count)];
// A diagnostic (ResidencyDiag): what the commits of each set carried.
std::atomic<uint64_t> g_res_added[int(ResidencyClass::Count)], g_res_removed[int(ResidencyClass::Count)],
    g_res_commit_ns[int(ResidencyClass::Count)], g_res_commits[int(ResidencyClass::Count)];
struct ResidentEntry {
	ResidencyClass    cls;
	id<MTLAllocation> held; // an address in the map is never reused by another allocation
};
std::unordered_map<const void*, ResidentEntry>      g_resident;
std::vector<std::pair<id<MTLAllocation>, uint64_t>> g_leaving; // (allocation, last tick)

// --- BDA -----------------------------------------------------------------------------------------
uint64_t*             g_bda_table = nullptr; // CPU view of the page table
mach_vm_address_t     g_bda_zero  = 0;       // one zero chunk shared by every unused chunk
bool                  g_bda_flat  = false;   // no sharing: a plain buffer
bool                  g_bda_chunk_used[BdaChunks] {};
bool                  g_bda_dirty = false; // a chunk was replaced: make the buffer again
id<MTLBuffer>         g_bda_buffer;
id<MTLBuffer>         g_bda_fault;
bool                  g_bda_eager      = false;
uint64_t              g_bda_max        = 0;
uint64_t              g_bda_generation = 0;
bool                  g_bda_scan       = true; // once a frame
bool                  g_bda_live       = false; // GPU work may be reading the table
std::vector<uint64_t> g_bda_todo; // guest addresses of pieces without a window (untouched so far)
size_t                g_bda_cursor = 0;
constexpr uint32_t    BdaScanPerFrame = 32;

Premap::Queue                g_premap_queue;
std::vector<Premap::Range>   g_premap_known; // loaded from the file (earlier sessions)
std::string                  g_premap_path;
uint64_t                     g_premap_per_frame = 0; // bytes a flip (0: off)
uint64_t                     g_premap_cap       = 0; // bytes in all
uint64_t                     g_premap_budget_ns = 0; // the longest a flip looks through the list (0: no limit)
uint64_t                     g_premap_made      = 0;
uint64_t                     g_premap_save_changes = 0; // g_window_changes at the last save
uint64_t                     g_premap_save_frame   = 0;
// NPS5_PSM_PREMAP_ALL=1 (entryhitch 12-13, default off): the list keeps every window made in the session, not only the ones alive
// at a save (a level's streaming burst is evicted before the next save: it never reached the list); windows the list makes
// ahead are kept from idle eviction for NPS5_PSM_PREMAP_GRACE flips (default 600), so they are still there when the game
// first draws from them.
bool                         g_premap_all    = false;
uint64_t                     g_premap_grace  = 0;
bool                         g_premap_making = false; // PremapStep is making windows (g_win_lock held)
std::vector<Premap::Range>   g_premap_seen;           // windows made since the last collect (with g_premap_all)
constexpr uint32_t           PremapAttempts  = 900;  // flips a piece may wait for its memory
constexpr uint32_t           PremapScan      = 64;   // pieces looked at a flip
constexpr uint64_t           PremapSaveFrames = 1800;

void                       PremapStep();
std::vector<Premap::Range> PremapCollect();
void                       PremapWrite(const std::vector<Premap::Range>& list);
void                       PremapMaybeSave();

void BdaUseChunk(uint64_t chunk) {
	if (g_bda_flat || g_bda_chunk_used[chunk]) return;
	mach_vm_address_t at = mach_vm_address_t(g_bda_table) + chunk * BdaChunkBytes;
	if (mach_vm_allocate(mach_task_self(), &at, BdaChunkBytes, VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE) !=
	    KERN_SUCCESS) {
		std::fprintf(stderr, "[psm] memory: no memory for the BDA page table\n");
		return;
	}
	g_bda_chunk_used[chunk] = true;
	g_bda_dirty             = true;
	if (g_memlog) ML().Note(MemLog::Ev::Chunk, chunk, g_bda_live ? 1 : 0, 0, Tick(), DoneTick(), NowNs());
}

// Publishes (or with `gone` takes back) a window's pages. g_win_lock held.
void BdaWindow(const Window& w, bool gone, bool count = true) {
	if (g_bda_table == nullptr || w.alias) return;
	const uint64_t first = w.base >> HostPageBits, last = w.end >> HostPageBits;
	for (uint64_t page = first; page < last; page++) {
		const uint64_t chunk = page * sizeof(uint64_t) / BdaChunkBytes;
		if (!g_bda_flat && !g_bda_chunk_used[chunk]) {
			if (gone) continue;
			BdaUseChunk(chunk);
			if (!g_bda_chunk_used[chunk]) return;
		}
		const uint64_t value = w.gpu + (page - first) * HostPage;
		if (!gone) {
			g_bda_table[page] = value;
		} else if (g_bda_table[page] == value) {
			g_bda_table[page] = 0;
		}
	}
	if (gone) {
		g_stats.bda_pages.fetch_sub(last - first, std::memory_order_relaxed);
	} else if (count) {
		Add(g_stats.bda_pages, last - first);
	}
}

void CommitSets();
void ScanBdaFaults();

// A no-copy buffer over guest [lo, hi) (host-page aligned, mapped), in no list yet. g_win_lock held.
Window* MakeWindow(uint64_t lo, uint64_t hi, bool alias) {
	const auto key = std::make_pair(lo, hi);
	if (!g_refused.empty()) {
		const auto it = g_refused.find(key);
		if (it != g_refused.end()) {
			if (it->second == g_map_generation.load(std::memory_order_acquire)) return nullptr;
			g_refused.erase(it);
		}
	}
	const uint64_t    start = NowNs();
	const uint64_t    size  = hi - lo;
	mach_vm_address_t view  = 0;
	vm_prot_t         cur = 0, max = 0;
	id<MTLBuffer>     buffer = nil;
	kern_return_t     kr =
	    mach_vm_remap(mach_task_self(), &view, size, 0, VM_FLAGS_ANYWHERE, mach_task_self(),
	                  mach_vm_address_t(Guest::Ptr<void>(lo)), FALSE, &cur, &max, VM_INHERIT_NONE);
	if (kr == KERN_SUCCESS) {
		// The view comes with the guest pages' protection of this moment (the watch).
		if (mach_vm_protect(mach_task_self(), view, size, FALSE, VM_PROT_READ | VM_PROT_WRITE) !=
		    KERN_SUCCESS) {
			(void)mach_vm_protect(mach_task_self(), view, size, FALSE, VM_PROT_READ);
		}
		const MTLResourceOptions options =
		    MTLResourceStorageModeShared |
		    (g_untracked ? MTLResourceHazardTrackingModeUntracked : MTLResourceHazardTrackingModeDefault);
		buffer = [g_device newBufferWithBytesNoCopy:reinterpret_cast<void*>(view)
		                                     length:size
		                                    options:options
		                                deallocator:^(void* p, NSUInteger n) {
			                                (void)mach_vm_deallocate(mach_task_self(),
			                                                         mach_vm_address_t(p), n);
		                                }];
		if (buffer == nil) (void)mach_vm_deallocate(mach_task_self(), view, size);
	}
	if (buffer == nil) {
		g_refused[key] = g_map_generation.load(std::memory_order_acquire);
		std::fprintf(stderr, "[psm] memory: no buffer over guest 0x%llx+0x%llx (remap %d)\n", lo, size, kr);
		return nullptr;
	}
	auto* w   = new Window();
	NewWindowSerial(w);
	w->base   = lo;
	w->end    = hi;
	w->origin = lo;
	w->share  = std::make_shared<char>();
	w->gpu    = buffer.gpuAddress;
	w->buffer = buffer;
	w->alias  = alias;
	w->used   = g_frame;
	if (g_memlog) {
		MemLog::WinInfo info;
		info.base       = lo;
		info.end        = hi;
		info.gpu        = w->gpu;
		info.buffer_gpu = buffer.gpuAddress;
		info.buffer_len = buffer.length;
		info.made       = Tick();
		ML().Made(w->serial, info);
		ML().Note(MemLog::Ev::Make, lo, hi, w->serial, Tick(), DoneTick(), NowNs());
	}
	if (g_premap_all && g_premap_per_frame != 0 && !alias) {
		g_premap_seen.push_back({lo, hi});
		if (g_premap_making) w->used = g_frame + g_premap_grace; // not idle before the game had a chance to use it
	}
	AddResident(buffer, ResidencyClass::Static);
	if (!alias) {
		// Committed work may read the page table as it changes: the memory is resident first.
		if (g_bda_live && g_batch_publish && g_bda_table != nullptr) {
			// One residency commit for the whole burst (FlushPendingBda) instead of one per window.
			// The table's pieces are made now: a draw that asks for the table next gets the one that will hold them.
			if (!g_bda_flat) {
				for (uint64_t page = lo >> HostPageBits; page < hi >> HostPageBits; page += BdaChunkBytes / sizeof(uint64_t)) {
					BdaUseChunk(page * sizeof(uint64_t) / BdaChunkBytes);
				}
				BdaUseChunk(((hi >> HostPageBits) - 1) * sizeof(uint64_t) / BdaChunkBytes);
			}
			w->pending = true;
			g_bda_pending.push_back(w);
			Add(g_stats.bda_pages, (hi - lo) >> HostPageBits);
		} else {
			if (g_bda_live) CommitSets();
			BdaWindow(*w, false);
		}
	}
	Add(g_stats.windows);
	Add(g_stats.windows_made);
	Add(g_stats.window_bytes, size);
	Add(g_stats.window_ns, NowNs() - start);
	return w;
}

// Changes when a window loses pages or goes (under g_win_lock): what ResolveRange remembers of windows
// holds as long as it does not.
std::atomic<uint64_t> g_window_changes {1};
std::atomic<bool>     g_quick_resolve {false}; // NPS5_PSM_QUICK_RESOLVE (ResolveRange)
std::atomic<int>      g_resolve_windowed {0};            // NPS5_PSM_RESOLVE_WINDOWED (ResolveRange)
std::atomic<uint32_t> g_resolve_windowed_bits {20}; // NPS5_PSM_RESOLVE_WINDOWED_BITS
std::atomic<int>      g_note_once {0};                   // NPS5_PSM_WRITE_NOTE_ONCE (VersionsReadSince)
std::atomic<bool>     g_resolve_laps {false};            // NPS5_PSM_RESOLVE_LAPS (ResolveLaps)
// With it: the serial of the newest write note (BeginWriteNote) and, per 4 MiB of addresses (modulo the
// table), the serial that was newest when something last read page versions there. A reader stores before it
// reads (one load when nothing was noted since); a note made before such a read has an older serial.
constexpr uint32_t    ReadRegionBits = 22, ReadRegions = 4096, ReadRegionsMost = 64;
std::atomic<uint64_t> g_note_serial {1};
std::atomic<uint64_t> g_read_serial[ReadRegions] {};
std::atomic<uint64_t> g_read_serial_all {0}; // a read wider than ReadRegionsMost regions
inline void NoteVersionsRead(uint64_t address, uint64_t size) noexcept {
	if (g_note_once.load(std::memory_order_relaxed) == 0 || size == 0) return;
	const uint64_t now   = g_note_serial.load(std::memory_order_seq_cst);
	const uint64_t first = address >> ReadRegionBits, last = (address + size - 1) >> ReadRegionBits;
	if (last - first >= ReadRegionsMost) {
		if (g_read_serial_all.load(std::memory_order_relaxed) != now) g_read_serial_all.store(now, std::memory_order_seq_cst);
		return;
	}
	for (uint64_t r = first; r <= last; r++) {
		auto& at = g_read_serial[r % ReadRegions];
		if (at.load(std::memory_order_relaxed) != now) at.store(now, std::memory_order_seq_cst);
	}
}

// Takes a window out of use; its buffer lives until `tick` completed. g_win_lock held; the caller
// has unlinked it. The GPU work recorded so far may read any of its pages through pointers (a page
// next to one the game unmaps): they leave the page table once that has completed, and the buffer
// lives on until what may have read the table before has completed too (ReleaseCompleted).
void RetireWindow(Window* w) {
	if (w->pending) {
		w->pending = false;
		std::erase(g_bda_pending, w);
	}
	g_window_changes.fetch_add(1, std::memory_order_acq_rel);
	BumpWindowGen(w);
	w->listed = g_bda_table != nullptr && !w->alias;
	for (uint64_t slot = w->base >> SlotBits; slot <= (w->end - 1) >> SlotBits; slot++) {
		if (g_slots[slot] == w) g_slots[slot] = nullptr;
	}
	w->tick = Tick();
	if (g_memlog) {
		ML().SetState(w->serial, MemLog::State::Retired, w->tick);
		ML().Note(MemLog::Ev::Retire, w->base, w->end, w->serial, w->tick, DoneTick(), NowNs());
	}
	g_retired.push_back(w);
	uint64_t leaving = 0;
	for (const auto* r: g_retired) leaving += r->end - r->base;
	if (leaving > g_stats.retired_peak.load(std::memory_order_relaxed)) {
		g_stats.retired_peak.store(leaving, std::memory_order_relaxed);
	}
	g_stats.windows.fetch_sub(1, std::memory_order_relaxed);
	g_stats.window_bytes.fetch_sub(w->end - w->base, std::memory_order_relaxed);
	Add(g_stats.windows_retired);
}

bool Holds(const Window* w, uint64_t address, uint64_t end) noexcept {
	return w != nullptr && address >= w->base && end <= w->end;
}

// The first window that ends behind `address`.
std::map<uint64_t, Window*>::iterator FirstBehind(uint64_t address) {
	auto it = g_windows.upper_bound(address);
	if (it != g_windows.begin() && std::prev(it)->second->end > address) --it;
	return it;
}

std::atomic<uint64_t> g_any_write_tick {0}; // MarkGpuWrittenAnywhere
std::atomic<uint64_t> g_unordered_tick {0}; // TakeUnorderedTick
// NPS5_PSM_TOUCHED=1 (off; on in NPS5_PSM_PLAY): the front end's parser (KYTY_CP_SEQ=1, every title's preset) learns which pages
// the GPU writes (gpuTouchedPages.h). It parses ahead and reads register tables and command bytes of other
// pages at once; without the marks that is all of them, so tables a shader writes are read one frame old.
// A page's very first write is still missed, as in the Vulkan renderer.
bool g_touched = false;

// The newest uncompleted tick that may write part of [lo, hi), 0 when none.
uint64_t WriteTickFor(uint64_t lo, uint64_t hi) {
	return GpuWriteTickAny(lo, hi - lo);
}

// A live window keeps [lo, hi) only; its buffer stays as it is. Another window has the other pages.
void TrimWindow(Window* w, uint64_t lo, uint64_t hi) {
	g_window_changes.fetch_add(1, std::memory_order_acq_rel);
	BumpWindowGen(w);
	for (uint64_t slot = w->base >> SlotBits; slot <= (w->end - 1) >> SlotBits; slot++) {
		if (g_slots[slot] == w) g_slots[slot] = nullptr;
	}
	const uint64_t lost = (w->end - w->base) - (hi - lo);
	g_stats.window_bytes.fetch_sub(lost, std::memory_order_relaxed);
	if (g_bda_table != nullptr) {
		g_stats.bda_pages.fetch_sub(lost / HostPage, std::memory_order_relaxed);
	}
	w->gpu += lo - w->base;
	w->base    = lo;
	w->end     = hi;
	w->settled = true;
	if (g_memlog) ML().Moved(w->serial, lo, hi, w->gpu);
}

// The window over all of [lo, hi) (host-page aligned, mapped), made new: the pages leave the
// windows that had them. [wish_lo, wish_hi): what it may take besides, as far as no window has it.
// Null: no buffer can be made of it. g_win_lock held.
// What uncompleted work writes through the buffers the pages had is not there yet for the new one
// (within a command buffer no barrier helps). Pages asked for: *wait = the tick to wait for, and
// nothing is done; without `wait` the new buffer may be read too early. Other pages of a window
// that would join are left where they are.
Window* CoverWindow(uint64_t lo, uint64_t hi, uint64_t wish_lo, uint64_t wish_hi, uint64_t* wait) {
	const auto held = FirstBehind(lo);
	if (held != g_windows.end() && held->first < hi) {
		if (const uint64_t tick = WriteTickFor(lo, hi); tick != 0) {
			if (wait != nullptr) {
				*wait = tick;
				return nullptr;
			}
			Add(g_stats.windows_unordered);
			if (tick > g_unordered_tick.load(std::memory_order_relaxed)) {
				g_unordered_tick.store(tick, std::memory_order_relaxed);
			}
		}
	}
	for (bool grew = true; grew;) {
		grew = false;
		for (auto it = FirstBehind(lo); it != g_windows.end() && it->first < hi; ++it) {
			const auto* w = it->second;
			if (w->base >= lo && w->end <= hi) continue;
			if ((w->settled || w->end - w->base <= MergeBytes) && WriteTickFor(w->base, w->end) == 0) {
				lo   = std::min(lo, w->base);
				hi   = std::max(hi, w->end);
				grew = true;
				break;
			}
		}
	}
	if (hi - lo > g_max_union) return nullptr;
	auto first = FirstBehind(lo);
	if (first == g_windows.end() || first->first >= lo) {
		const uint64_t floor = first != g_windows.begin() ? std::prev(first)->second->end : 0;
		lo                   = std::min(lo, std::max(wish_lo, floor));
	}
	{
		// The window the range ends in (cut or whole inside), else the free pages behind it.
		auto it = g_windows.lower_bound(hi);
		const bool inside = it != g_windows.begin() && std::prev(it)->second->end > hi;
		if (!inside) hi = std::max(hi, std::min(wish_hi, it != g_windows.end() ? it->first : wish_hi));
	}
	auto* made = MakeWindow(lo, hi, false);
	if (made == nullptr) return nullptr;
	uint64_t taken = 0;
	for (auto it = FirstBehind(lo); it != g_windows.end() && it->first < hi;) {
		auto*          w    = it->second;
		const uint64_t base = w->base, end = w->end;
		taken++;
		made->settled |= w->settled;
		if (base >= lo && end <= hi) {
			it = g_windows.erase(it);
			RetireWindow(w);
			continue;
		}
		made->settled = true;
		Add(g_stats.windows_cut);
		if (base < lo && end > hi) { // both ends stay: two windows of one buffer
			auto* behind = new Window(*w);
			NewWindowSerial(behind); // a window of its own from here on
			if (g_memlog) {
				MemLog::WinInfo info;
				info.base       = behind->base;
				info.end        = behind->end;
				info.gpu        = behind->gpu;
				info.buffer_gpu = behind->buffer.gpuAddress;
				info.buffer_len = behind->buffer.length;
				info.made       = Tick();
				ML().Made(behind->serial, info);
			}
			if (w->pending) g_bda_pending.push_back(behind);
			TrimWindow(behind, hi, end);
			Add(g_stats.windows);
			Add(g_stats.window_bytes, end - base);
			if (g_bda_table != nullptr) Add(g_stats.bda_pages, (end - base) / HostPage);
			TrimWindow(w, base, lo);
			g_windows[hi] = behind;
			break;
		}
		if (base < lo) {
			TrimWindow(w, base, lo);
			++it;
		} else {
			it = g_windows.erase(it);
			TrimWindow(w, hi, end);
			g_windows[hi] = w;
			break;
		}
	}
	g_windows[lo] = made;
	Add(g_stats.window_merges, taken);
	return made;
}

// The window holding [address, +size); size is cut to the mapping. g_win_lock held. wait: as for
// CoverWindow; *wait != 0: nothing was found or done, wait for the tick and ask again.
Window* FindWindow(uint64_t address, uint64_t& size, uint64_t* wait = nullptr) {
	if (address == 0 || address >= AddressLimit || size == 0) return nullptr;
	uint64_t end    = size < AddressLimit - address ? address + size : AddressLimit;
	auto*&   cached = g_slots[address >> SlotBits];
	if (Holds(cached, address, end)) {
		Add(g_stats.resolve_fast);
		cached->used = g_frame;
		return cached;
	}
	uint64_t run_base = 0, run_end = 0;
	if (!FindRun(address, run_base, run_end)) return nullptr;
	const uint64_t limit = std::min(run_end, address + g_max_window);
	if (end > limit) {
		end  = limit;
		size = end - address;
		Add(g_stats.clamped);
	}
	if (const auto it = FirstBehind(address);
	    it != g_windows.end() && Holds(it->second, address, end)) {
		it->second->used = g_frame;
		return cached = it->second;
	}
	for (auto* w: g_alias) {
		if (Holds(w, address, end)) return w;
	}
	const uint64_t lo = Down(address, HostPage), hi = Up(end, HostPage);
	auto*          w  = CoverWindow(lo, hi, std::max(Down(address, SlotBytes), Down(run_base, HostPage)),
	                                std::min(Up(end, SlotBytes), Up(run_end, HostPage)), wait);
	if (wait != nullptr && *wait != 0) return nullptr;
	// Something in there cannot be shared: just the pages asked for.
	if (w == nullptr) w = CoverWindow(lo, hi, lo, hi, nullptr);
	if (w != nullptr) return cached = w;
	// Last resort: a second buffer over pages that have one. GPU writes may be read stale.
	w = MakeWindow(Down(address, HostPage), Up(end, HostPage), true);
	if (w != nullptr) {
		g_alias.push_back(w);
		Add(g_stats.alias_ranges);
	}
	return w;
}

// Windows idle for g_resident_frames leave, the longest idle first: the source of a texture uploaded
// once, a level left behind. A shader pointer can still reach one, so it leaves the page table with
// it: such a read finds the page missing (zero; a store is dropped), the fault bitmap reports it,
// and the window comes back and stays from then on (g_bda_used). g_win_lock held.
void EvictIdle() {
	if (g_resident_frames == 0 || g_device == nil) return;
	uint64_t allocated = g_resident_budget != 0 ? uint64_t(g_device.currentAllocatedSize) : UINT64_MAX;
	if (g_resident_budget != 0) {
		for (const auto* w: g_retired) allocated -= std::min(allocated, w->end - w->base); // on their way out
		if (allocated <= g_resident_budget) return;
	}
	std::vector<Window*> idle;
	for (const auto& [base, w]: g_windows) {
		if (w->used > g_frame || g_frame - w->used < g_resident_frames) continue; // (in a premap grace: used is ahead)
		bool stays = false;
		for (uint64_t slot = w->base >> SlotBits; slot <= (w->end - 1) >> SlotBits && !stays; slot++) {
			stays = TestBit(g_bda_used, slot);
		}
		if (!stays) idle.push_back(w);
	}
	std::sort(idle.begin(), idle.end(), [](const Window* a, const Window* b) { return a->used < b->used; });
	for (auto* w: idle) {
		if (allocated <= g_resident_budget) break;
		allocated -= std::min(allocated, w->end - w->base);
		for (uint64_t slot = w->base >> SlotBits; slot <= (w->end - 1) >> SlotBits; slot++) {
			SetBit(g_evicted_slots, slot);
		}
		g_windows.erase(w->base);
		RetireWindow(w);
		Add(g_stats.windows_evicted);
	}
}

// --- GPU write ticks -------------------------------------------------------------------------------
struct PendingWrite {
	uint64_t lo, hi, tick;
};
UnfairLock                g_pending_lock;
std::vector<PendingWrite> g_pending;
uint32_t                  g_pending_slot[64] {};
uint64_t                  g_pending_done = 0; // completed writes up to here are dropped
// Lock-free answers for GpuWriteTick (tens of thousands of CPU reads a frame): the newest pending
// tick, and for every 4 KiB page (modulo 1 GiB) the newest tick that writes into it. Nothing has to
// be taken back when ticks complete. They only ever err towards "ask".
std::atomic<uint64_t> g_pending_newest {0};
// NPS5_PSM_PENDING_INDEX (psm_pendidx.h): 1 GpuWriteTick asks a bucket index of g_pending, 2 index checked against the walk.
int PendingIndexMode() {
	static const int mode = PendIdx::ParseMode(std::getenv("NPS5_PSM_PENDING_INDEX"));
	return mode;
}
PendIdx::Index g_pending_index; // g_pending_lock held; entries are indices into g_pending
constexpr uint32_t    MarkBits  = 12;
constexpr uint64_t    MarkSlots = uint64_t {1} << 18u;
constexpr uint64_t    MarkMost  = uint64_t {64} << 20u; // a larger write counts as one of everything
std::atomic<uint32_t> g_page_tick[MarkSlots] {};
std::atomic<uint32_t> g_wide_tick {0};
size_t                g_prune_at = 256;

// g_pending_lock held.
void MarkPages(uint64_t lo, uint64_t hi, uint64_t tick) {
	if (hi - lo > MarkMost) {
		g_wide_tick.store(static_cast<uint32_t>(tick), std::memory_order_release);
		return;
	}
	for (uint64_t page = lo >> MarkBits; page <= (hi - 1) >> MarkBits; page++) {
		g_page_tick[page % MarkSlots].store(static_cast<uint32_t>(tick), std::memory_order_release);
	}
}

// False: no uncompleted tick writes any page of [lo, hi).
bool MayBePending(uint64_t lo, uint64_t hi, uint64_t done) noexcept {
	if (hi - lo > MarkMost || g_wide_tick.load(std::memory_order_acquire) > done) {
		return true;
	}
	for (uint64_t page = lo >> MarkBits; page <= (hi - 1) >> MarkBits; page++) {
		if (g_page_tick[page % MarkSlots].load(std::memory_order_acquire) > done) {
			return true;
		}
	}
	return false;
}

// Drops the writes of completed ticks, once there are twice as many as were left the last time.
// g_pending_lock held.
void PrunePending(uint64_t done) {
	if (done <= g_pending_done || g_pending.size() < g_prune_at) return;
	g_pending_done = done;
	std::erase_if(g_pending, [&](const PendingWrite& w) { return w.tick <= done; });
	g_prune_at = std::max<size_t>(256, g_pending.size() * 2);
	if (PendingIndexMode() != 0) g_pending_index.Rebuild(g_pending);
}

// --- uploads (recording thread) -------------------------------------------------------------------
struct Chunk {
	id<MTLBuffer> buffer;
	uint8_t*      cpu  = nullptr;
	uint64_t      gpu  = 0;
	uint64_t      size = 0;
	uint64_t      tick = 0; // last tick that wrote into it
};
Chunk              g_chunk;
uint64_t           g_chunk_used = 0;
std::vector<Chunk> g_busy; // in tick order
std::vector<Chunk> g_free;

bool NextChunk(uint64_t bytes) {
	if (g_chunk.buffer != nil) {
		g_chunk.tick = Tick();
		g_busy.push_back(g_chunk);
		g_chunk = {};
	}
	const uint64_t done = g_timeline.completed != nullptr ? DoneTick() : 0;
	for (size_t i = 0; i < g_busy.size() && g_busy[i].tick <= done;) {
		if (g_busy[i].size == UploadChunk && g_free.size() < 64) {
			g_free.push_back(g_busy[i]);
		} else {
			RemoveResident(g_busy[i].buffer);
		}
		g_busy.erase(g_busy.begin() + ptrdiff_t(i));
	}
	g_chunk_used = 0;
	if (bytes <= UploadChunk && !g_free.empty()) {
		g_chunk = g_free.back();
		g_free.pop_back();
		return true;
	}
	const uint64_t size   = std::max(UploadChunk, Up(bytes, HostPage));
	id<MTLBuffer>  buffer = [g_device newBufferWithLength:size
                                                options:MTLResourceStorageModeShared |
                                                        MTLResourceCPUCacheModeWriteCombined |
                                                        MTLResourceHazardTrackingModeUntracked];
	if (buffer == nil) return false;
	AddResident(buffer, ResidencyClass::Static);
	g_chunk = {buffer, static_cast<uint8_t*>(buffer.contents), buffer.gpuAddress, size, 0};
	Add(g_stats.upload_chunks);
	return true;
}

} // namespace

// === guest mappings ==============================================================================


// === NPS5_PSM_INFLIGHT: in-flight write guard (psm_inflight.h) ==================================

static thread_local uint64_t t_writer = 0; // the program whose stage is being bound (NoteWriterForLog)

namespace {

std::atomic<int>       g_inflight {0};        // 0 off, 1 count, 2 stall
uint64_t               g_inflight_big = 0;    // ranges larger than this are noted, not watched (0: all watched)
uint64_t               g_inflight_stall_ns = 200'000'000;
uint32_t               g_inflight_log = 64;
Inflight::Table*       g_if_table = nullptr;
Inflight::Ring*        g_if_ring  = nullptr;
// Hits by kind x size class, stores that stalled / timed out and their ns, the lead (open - done) summed over stores.
std::atomic<uint64_t>  g_if_hits[size_t(Inflight::Kind::Count)][3] {};
std::atomic<uint64_t>  g_if_stalls {0}, g_if_stall_timeouts {0}, g_if_stall_ns {0}, g_if_lead_sum {0}, g_if_map_window {0};
std::atomic<uint64_t>  g_if_exact {0}, g_if_exact_open {0}; // store hits on the exact bytes of a small bound range (of the open tick)
std::atomic<uint64_t>  g_if_open {0};      // store hits whose reading tick is the open one (not committed yet)
bool                   g_inflight_stall_open = false; // NPS5_PSM_INFLIGHT_STALL_OPEN=1: stall for the open tick too
std::atomic<uint64_t>  g_if_notes {0}, g_if_armed_pages {0}, g_if_unwatched {0};
uint64_t               g_if_last_flip = 0;

const char* KindName(Inflight::Kind k) {
	static const char* const names[] = {"store", "map", "unmap", "protect", "host"};
	return names[size_t(k)];
}

// Async-signal-safe for kind Store (atomics and the ring only).
void InflightHit(Inflight::Kind kind, uint64_t address, uint64_t size, const Inflight::Table::Hit& h, uint64_t done,
                 bool stalled, bool exact = false) noexcept {
	g_if_hits[size_t(kind)][size_t(h.cls) % 3u].fetch_add(1, std::memory_order_relaxed);
	const uint64_t open = Tick();
	if (kind == Inflight::Kind::Store) g_if_lead_sum.fetch_add(open > done ? open - done : 0, std::memory_order_relaxed);
	// The ring keeps what matters: exact store hits, maps and unmaps (page-only store hits are counted, not logged).
	if (g_if_ring != nullptr && (kind != Inflight::Kind::Store || exact) && g_if_ring->Pushed() < g_inflight_log) {
		Inflight::Record r;
		r.address = address;
		r.size    = size;
		r.tick    = h.tick;
		r.done    = done;
		r.open    = open;
		r.ns      = NowNs();
		r.program = h.program;
		r.kind    = kind;
		r.cls     = h.cls;
		r.stalled = stalled;
		r.exact   = exact;
		(void)g_if_ring->Push(r);
	}
}

// The 32-bit tick of the table against the timeline's: ticks stay far below 2^32 in a session.
bool InflightPending(const Inflight::Table::Hit& h, uint64_t& done) noexcept {
	if (h.tick == 0) return false;
	done = DoneTick();
	return h.tick > static_cast<uint32_t>(done);
}

// A bound range of the tick being recorded: noted, and its pages watched (once per tick and range).
void InflightNote(uint64_t address, uint64_t size) {
	if (g_inflight.load(std::memory_order_relaxed) == 0 || size == 0 || address >= AddressLimit) return;
	static thread_local Inflight::Memo* memo = new Inflight::Memo();
	const uint64_t tick = Tick();
	const uint64_t lo = Down(address, HostPage), hi = Up(std::min(address + size, AddressLimit), HostPage);
	if (memo->Seen(lo, hi, tick)) return;
	g_if_notes.fetch_add(1, std::memory_order_relaxed);
	g_if_table->Note(lo, hi, tick, t_writer);
	if (g_inflight_big != 0 && hi - lo > g_inflight_big) {
		g_if_unwatched.fetch_add(1, std::memory_order_relaxed);
		return;
	}
	// Arm only what is not watched already (a word of 64 pages at a time): a big heap bound by every draw costs a scan.
	ForEachRegion(lo, hi - lo, [](uint64_t base, uint32_t first, uint32_t last) {
		auto* r = GetRegion(base);
		for (uint32_t p = first; p < last;) {
			const uint32_t word_end = std::min(last, (p / 64 + 1) * 64);
			uint64_t       mask     = ~uint64_t {0} << (p % 64u);
			if (word_end % 64u != 0) mask &= ~(~uint64_t {0} << (word_end % 64u));
			if ((r->watched[p / 64].load(std::memory_order_acquire) & mask) == mask) {
				p = word_end;
				continue;
			}
			uint32_t run_end = word_end;
			while (run_end < last) { // join the following words that need arming too
				const uint32_t next_end = std::min(last, run_end + 64);
				uint64_t       m        = ~uint64_t {0};
				if (next_end % 64u != 0) m &= ~(~uint64_t {0} << (next_end % 64u));
				if ((r->watched[run_end / 64].load(std::memory_order_acquire) & m) == m) break;
				run_end = next_end;
			}
			g_if_armed_pages.fetch_add(run_end - p, std::memory_order_relaxed);
			ArmWatch(*r, base, p, run_end, WatchReason::Target);
			p = run_end;
		}
	});
}

// A map, unmap, guest mprotect or announced host write of [lo, hi) (not in a signal handler).
void InflightRange(Inflight::Kind kind, uint64_t lo, uint64_t size) {
	if (g_inflight.load(std::memory_order_relaxed) == 0 || size == 0) return;
	const auto h    = g_if_table->Newest(lo, lo + size);
	uint64_t   done = 0;
	if (InflightPending(h, done)) InflightHit(kind, lo, size, h, done, false);
}

// The guest store at `address` faults on a watched page: a hit when a tick still to complete reads the page; with
// mode 2 the store waits for that tick. Signal handler context.
void InflightStore(uint64_t address) noexcept {
	const auto h    = g_if_table->Reader(address);
	uint64_t   done = 0;
	if (!InflightPending(h, done)) return;
	bool           stalled = false;
	const bool     open    = h.tick >= static_cast<uint32_t>(Tick());
	const uint64_t exact   = g_if_table->Exact(address, done);
	if (open) g_if_open.fetch_add(1, std::memory_order_relaxed);
	if (exact != 0) {
		g_if_exact.fetch_add(1, std::memory_order_relaxed);
		if (exact >= static_cast<uint32_t>(Tick())) g_if_exact_open.fetch_add(1, std::memory_order_relaxed);
	}
	const int mode = g_inflight.load(std::memory_order_relaxed);
	const uint64_t target = mode == 3 ? exact : h.tick;
	const bool     target_open = target >= static_cast<uint32_t>(Tick());
	if ((mode == 2 || (mode == 3 && exact != 0)) && (!target_open || g_inflight_stall_open)) {
		const uint64_t start = NowNs();
		const bool     ok    = Inflight::WaitFor(
		    target, [] { return static_cast<uint32_t>(DoneTick()); }, [] { return NowNs(); },
		    [](uint32_t spin) {
			    if (spin < 64) return;
			    const timespec ts {0, spin < 1024 ? 20'000 : 200'000};
			    nanosleep(&ts, nullptr);
		    },
		    g_inflight_stall_ns);
		g_if_stall_ns.fetch_add(NowNs() - start, std::memory_order_relaxed);
		(ok ? g_if_stalls : g_if_stall_timeouts).fetch_add(1, std::memory_order_relaxed);
		stalled = true;
	}
	Inflight::Table::Hit hh = h;
	if (exact != 0) hh.tick = exact;
	InflightHit(Inflight::Kind::Store, address, 1, hh, done, stalled, exact != 0);
}

// At a flip: the hits whose tick completed are logged (with the time it took), and a count line every 64 flips.
void InflightFlip() {
	if (g_inflight.load(std::memory_order_relaxed) == 0) return;
	const uint64_t done = DoneTick(), now = NowNs();
	g_if_ring->Drain([&](const Inflight::Record& r) { return static_cast<uint32_t>(done) >= r.tick || now - r.ns > 2'000'000'000ull; },
	                 [&](const Inflight::Record& r) {
		                 std::fprintf(stderr,
		                              "[psm] inflight hit: %s 0x%llx +0x%llx read by tick %llu (open %llu, done %llu, lead %llu) class %d "
		                              "program %016llx%s%s; tick done within %.2f ms, flip %u\n",
		                              KindName(r.kind), (unsigned long long)r.address, (unsigned long long)r.size,
		                              (unsigned long long)r.tick, (unsigned long long)r.open, (unsigned long long)r.done,
		                              (unsigned long long)(r.open - r.done), int(r.cls), (unsigned long long)r.program,
		                              r.exact ? " EXACT" : "", r.stalled ? " STALLED" : "",
		                              static_cast<uint32_t>(done) >= r.tick ? double(now - r.ns) / 1e6 : -1.0,
		                              g_flip.load(std::memory_order_relaxed));
	                 });
	const uint64_t flip = g_flip.load(std::memory_order_relaxed);
	if (flip - g_if_last_flip < 64) return;
	g_if_last_flip = flip;
	auto H = [](Inflight::Kind k, int c) { return (unsigned long long)g_if_hits[size_t(k)][c].load(std::memory_order_relaxed); };
	const auto stores = H(Inflight::Kind::Store, 0) + H(Inflight::Kind::Store, 1) + H(Inflight::Kind::Store, 2);
	std::fprintf(stderr,
	             "[psm] inflight: flip %llu mode %d store %llu/%llu/%llu (small/mid/big) map %llu unmap %llu protect %llu host %llu "
	             "map-over-window %llu open %llu exact %llu (open %llu) | stalls %llu timeouts %llu %.1f ms | lead avg %.2f | notes %llu armed pages %llu unwatched %llu chunks %llu\n",
	             (unsigned long long)flip, g_inflight.load(std::memory_order_relaxed), H(Inflight::Kind::Store, 0),
	             H(Inflight::Kind::Store, 1), H(Inflight::Kind::Store, 2),
	             H(Inflight::Kind::Map, 0) + H(Inflight::Kind::Map, 1) + H(Inflight::Kind::Map, 2),
	             H(Inflight::Kind::Unmap, 0) + H(Inflight::Kind::Unmap, 1) + H(Inflight::Kind::Unmap, 2),
	             H(Inflight::Kind::Protect, 0) + H(Inflight::Kind::Protect, 1) + H(Inflight::Kind::Protect, 2),
	             H(Inflight::Kind::Host, 0) + H(Inflight::Kind::Host, 1) + H(Inflight::Kind::Host, 2),
	             (unsigned long long)g_if_map_window.load(std::memory_order_relaxed),
	             (unsigned long long)g_if_open.load(std::memory_order_relaxed),
	             (unsigned long long)g_if_exact.load(std::memory_order_relaxed),
	             (unsigned long long)g_if_exact_open.load(std::memory_order_relaxed),
	             (unsigned long long)g_if_stalls.load(std::memory_order_relaxed),
	             (unsigned long long)g_if_stall_timeouts.load(std::memory_order_relaxed),
	             double(g_if_stall_ns.load(std::memory_order_relaxed)) / 1e6,
	             stores != 0 ? double(g_if_lead_sum.load(std::memory_order_relaxed)) / double(stores) : 0.0,
	             (unsigned long long)g_if_notes.load(std::memory_order_relaxed),
	             (unsigned long long)g_if_armed_pages.load(std::memory_order_relaxed),
	             (unsigned long long)g_if_unwatched.load(std::memory_order_relaxed),
	             (unsigned long long)g_if_table->Chunks());
}

void InflightInit() {
	const int mode = Inflight::ParseMode(std::getenv("NPS5_PSM_INFLIGHT"));
	if (mode == 0) return;
	g_if_table          = new Inflight::Table();
	g_if_ring           = new Inflight::Ring();
	g_inflight_big      = EnvMb("NPS5_PSM_INFLIGHT_BIG_MB", 0);
	g_inflight_stall_ns = uint64_t(std::max<int64_t>(1, EnvInt("NPS5_PSM_INFLIGHT_STALL_MS", 200))) * 1'000'000ull;
	g_inflight_stall_open = EnvOn("NPS5_PSM_INFLIGHT_STALL_OPEN", false);
	g_inflight_log      = uint32_t(std::clamp<int64_t>(EnvInt("NPS5_PSM_INFLIGHT_LOG", 64), 0, Inflight::Ring::Capacity));
	g_inflight.store(mode, std::memory_order_release);
	std::fprintf(stderr, "[psm] inflight: mode %d (%s), watched up to %llu MiB a range (0: all), stall limit %llu ms, log %u\n", mode,
	             mode == 3 ? "stall exact" : mode == 2 ? "stall" : "count", (unsigned long long)(g_inflight_big >> 20u),
	             (unsigned long long)(g_inflight_stall_ns / 1'000'000ull), g_inflight_log);
}

} // namespace

static void LogUnmap(uint64_t lo, uint64_t hi);

void OnMap(uint64_t address, uint64_t size) {
	if (size == 0 || address >= AddressLimit) return;
	LogGuestWrite("(the game maps)", address, size);
	if (g_inflight.load(std::memory_order_relaxed) != 0) {
		InflightRange(Inflight::Kind::Map, address, size);
		const Guard lock(g_win_lock);
		const auto  it = FirstBehind(address);
		if (it != g_windows.end() && it->first < address + size && it->second->end > address) {
			g_if_map_window.fetch_add(1, std::memory_order_relaxed); // a window keeps the pages it was made over
		}
	}
	{
		const Guard lock(g_runs_lock);
		uint64_t    lo = address, hi = std::min(address + size, AddressLimit);
		auto        it = g_runs.upper_bound(lo);
		if (it != g_runs.begin() && std::prev(it)->second >= lo) --it;
		while (it != g_runs.end() && it->first <= hi) {
			lo = std::min(lo, it->first);
			hi = std::max(hi, it->second);
			g_mapped_bytes.fetch_sub(it->second - it->first, std::memory_order_relaxed);
			it = g_runs.erase(it);
		}
		g_runs[lo] = hi;
		g_mapped_bytes.fetch_add(hi - lo, std::memory_order_relaxed);
		g_map_generation.fetch_add(1, std::memory_order_acq_rel);
	}
	if (HeapWalker().Bytes() != 0) (void)HeapWalker().NoteMap(address, size); // inside a walked heap: before the next stage
	// What was cached of the addresses (a hole reads as never written) is of other memory.
	ForEachRegion(address, size, [](uint64_t base, uint32_t first, uint32_t last) {
		if (auto* r = FindRegion(base); r != nullptr) (void)ReleaseWatch(*r, base, first, last);
	});
}

void OnUnmap(uint64_t address, uint64_t size) {
	if (size == 0 || address >= AddressLimit) return;
	const uint64_t lo = address, hi = std::min(address + size, AddressLimit);
	LogUnmap(lo, hi);
	InflightRange(Inflight::Kind::Unmap, lo, hi - lo);
	if (g_memlog) ML().Note(MemLog::Ev::Unmap, lo, hi, 0, Tick(), DoneTick(), NowNs());
	{
		const Guard lock(g_runs_lock);
		auto        it = g_runs.upper_bound(lo);
		if (it != g_runs.begin()) --it;
		while (it != g_runs.end() && it->first < hi) {
			const uint64_t start = it->first, stop = it->second;
			if (stop <= lo) {
				++it;
				continue;
			}
			it = g_runs.erase(it);
			if (start < lo) g_runs[start] = lo;
			if (stop > hi) g_runs[hi] = stop;
			g_mapped_bytes.fetch_sub(std::min(stop, hi) - std::max(start, lo),
			                         std::memory_order_relaxed);
			it = g_runs.lower_bound(std::min(stop, hi));
		}
		g_map_generation.fetch_add(1, std::memory_order_acq_rel);
	}
	// Every watch in the range is off before the host releases the pages.
	ForEachRegion(lo, hi - lo, [](uint64_t base, uint32_t first, uint32_t last) {
		if (auto* r = FindRegion(base); r != nullptr) (void)ReleaseWatch(*r, base, first, last);
	});
	const Guard lock(g_win_lock);
	for (auto it = FirstBehind(lo); it != g_windows.end() && it->first < hi;) {
		auto* w = it->second;
		if (g_bda_table != nullptr) {
			if (w->base < lo) g_remap.emplace_back(w->base, lo);
			if (w->end > hi) g_remap.emplace_back(hi, w->end);
		}
		it = g_windows.erase(it);
		RetireWindow(w);
	}
	for (size_t i = 0; i < g_alias.size();) {
		auto* w = g_alias[i];
		if (w->base < hi && lo < w->end) {
			g_alias[i] = g_alias.back();
			g_alias.pop_back();
			RetireWindow(w);
		} else {
			i++;
		}
	}
}

namespace {

// FindRun through the thread's last answer (the resource walk of every draw asks this a lot). Not
// in a signal handler.
bool FindRunCached(uint64_t address, uint64_t& base, uint64_t& end) noexcept {
	struct Cache {
		uint64_t generation = 0, base = 0, end = 0;
	};
	static thread_local Cache cache;
	const uint64_t            generation = g_map_generation.load(std::memory_order_acquire);
	if (cache.generation != generation || address < cache.base || address >= cache.end) {
		Cache found;
		if (!FindRun(address, found.base, found.end)) return false;
		found.generation = generation;
		cache            = found;
	}
	base = cache.base;
	end  = cache.end;
	return true;
}

} // namespace

bool IsMapped(uint64_t address, uint64_t size) noexcept {
	uint64_t base = 0, end = 0;
	return size != 0 && address != 0 && address < AddressLimit && FindRunCached(address, base, end) &&
	       size <= end - address;
}

uint64_t MapGeneration() noexcept {
	return g_map_generation.load(std::memory_order_acquire);
}
uint64_t FlipCount() noexcept {
	return g_flip.load(std::memory_order_relaxed);
}
Heaps::Walker& HeapWalker() noexcept {
	static Heaps::Walker walker(DmaPrefaultExtent::ParseBytes(std::getenv("KYTY_DMA_PREFAULT_BASES_KB")));
	return walker;
}

uint64_t MappedSpan(uint64_t address, uint64_t size) noexcept {
	uint64_t base = 0, end = 0;
	if (address == 0 || address >= AddressLimit || !FindRunCached(address, base, end)) return 0;
	return std::min(size, end - address);
}

// === CPU writes ==================================================================================

bool HandleFault(uint64_t address, bool is_write) noexcept {
	if (auto* r = FindRegion(address); r != nullptr && is_write) {
		const uint64_t base  = Down(address, RegionBytes);
		const auto     page  = uint32_t((address - base) >> HostPageBits);
		const uint32_t ahead = g_fault_ahead.load(std::memory_order_relaxed);
		if (Watched(*r, page)) {
			if (g_inflight.load(std::memory_order_relaxed) != 0) InflightStore(address);
			const uint64_t start = NowNs();
			const auto     flip  = g_flip.load(std::memory_order_relaxed);
			Add(g_stats.faults);
			Add(g_stats.fault_why[r->why[page].load(std::memory_order_relaxed) % 2u]);
			if (flip - r->fault_flip[page].exchange(flip, std::memory_order_relaxed) - 1u < 2u) {
				Add(g_stats.fault_again);
			}
			// Whole ranges: the neighbours watched together with this page. Only more is opened than
			// was stored to, never less, and all of it is of a texture that is read again anyway.
			const auto range = (g_watch_mode.load(std::memory_order_relaxed) & WatchRanges) != 0
			                       ? r->range[page].load(std::memory_order_relaxed)
			                       : 0u;
			if (range != 0) {
				uint32_t lo = page, hi = page + 1;
				while (lo > 0 && r->range[lo - 1].load(std::memory_order_relaxed) == range) lo--;
				while (hi < RegionPages && r->range[hi].load(std::memory_order_relaxed) == range) hi++;
				Add(g_stats.fault_pages, ReleaseWatch(*r, base, lo, hi));
				Add(g_stats.fault_ranges);
				Add(g_stats.fault_ns, NowNs() - start);
				return true;
			}
			// A lone store opens its own host page (a neighbour's version must not move); one that
			// goes on where the last one ended opens twice as much each time.
			uint32_t pages = 1;
			if (r->walk_next.load(std::memory_order_relaxed) == page) {
				pages = std::min(r->walk_pages.load(std::memory_order_relaxed) * 2u, ahead);
			}
			const uint32_t end = std::min(page + pages, RegionPages);
			r->walk_pages.store(pages, std::memory_order_relaxed);
			r->walk_next.store(end, std::memory_order_relaxed);
			Add(g_stats.fault_pages, ReleaseWatch(*r, base, page, end));
			Add(g_stats.fault_ns, NowNs() - start);
			return true;
		}
	}
	// Another thread opened the page meanwhile (the access retries), or a fault that is not ours.
	uint64_t base = 0, end = 0;
	return address != 0 && address < AddressLimit && FindRun(address, base, end);
}

bool NoteCpuWrite(uint64_t address, uint64_t size) noexcept {
	LogGuestWrite("the runtime notes a CPU write", address, size);
	InflightRange(Inflight::Kind::Host, address, size);
	uint32_t opened = 0;
	ForEachRegion(address, size, [&](uint64_t base, uint32_t first, uint32_t last) {
		auto* r = FindRegion(base);
		if (r == nullptr) return;
		for (uint32_t p = first; p < last; p++) {
			if (Watched(*r, p)) {
				opened += ReleaseWatch(*r, base, p, last);
				break;
			}
		}
	});
	if (opened != 0) Add(g_stats.cpu_notes);
	return opened != 0;
}

void ResyncProtection(uint64_t address, uint64_t size) noexcept {
	InflightRange(Inflight::Kind::Protect, address, size);
	(void)NoteCpuWrite(address, size);
}

uint64_t PeekVersion(uint64_t address, uint64_t size) noexcept {
	NoteVersionsRead(address, size);
	uint64_t sum = 1;
	ForEachRegion(address, size, [&](uint64_t base, uint32_t first, uint32_t last) {
		const auto* r = FindRegion(base);
		if (r == nullptr) return;
		for (uint32_t p = first; p < last; p++) sum += r->version[p].load(std::memory_order_acquire);
	});
	return sum;
}

void PageVersions(uint64_t address, uint64_t size, std::vector<uint64_t>& out) noexcept {
	NoteVersionsRead(address, size);
	out.clear();
	ForEachRegion(address, size, [&](uint64_t base, uint32_t first, uint32_t last) {
		const auto* r = FindRegion(base);
		for (uint32_t p = first; p < last; p++) out.push_back(r != nullptr ? r->version[p].load(std::memory_order_acquire) : 0);
	});
}

uint64_t Version(uint64_t address, uint64_t size, WatchReason why) {
	NoteVersionsRead(address, size);
	uint64_t sum = 1;
	Add(g_stats.checks);
	ForEachRegion(address, size, [&](uint64_t base, uint32_t first, uint32_t last) {
		auto* r   = GetRegion(base);
		bool  all = true;
		// The counters before the watch. The other way round, a page opened between the two gives its
		// new counter away while nothing watches it: the store that opened it, or a later one, lands
		// behind the caller's read and the next call finds the same counter (a write missed for good).
		for (uint32_t p = first; p < last; p++) sum += r->version[p].load(std::memory_order_acquire);
		Add(g_stats.check_pages, last - first);
		for (uint32_t word = first / 64; word <= (last - 1) / 64 && all; word++) {
			uint64_t mask = ~uint64_t {0};
			if (word == first / 64) mask &= ~uint64_t {0} << (first % 64u);
			if (word == (last - 1) / 64) mask &= ~uint64_t {0} >> (63u - (last - 1) % 64u);
			all = (r->watched[word].load(std::memory_order_acquire) & mask) == mask;
		}
		// Armed before the caller reads the bytes: a later store is seen by the next call. `arming`:
		// another thread has set the bits and not protected the pages yet (ArmWatch waits for it).
		if (!all || r->arming.load(std::memory_order_acquire) != 0) ArmWatch(*r, base, first, last, why);
	});
	return sum;
}

uint64_t Stamp(uint64_t address, uint64_t size) noexcept {
	NoteVersionsRead(address, size);
	if ((g_watch_mode.load(std::memory_order_relaxed) & WatchStamps) == 0) return 0;
	uint64_t sum = 1;
	Add(g_stats.stamp_checks);
	ForEachRegion(address, size, [&](uint64_t base, uint32_t, uint32_t) {
		if (const auto* r = FindRegion(base); r != nullptr) sum += r->stamp.load(std::memory_order_acquire);
	});
	return sum;
}

void SetWatchMode(uint32_t mode) noexcept {
	g_watch_mode.store(mode, std::memory_order_relaxed);
}

uint64_t Epoch() noexcept {
	// (not a read of any range: an unchanged epoch only skips a range's check that came after its last note)
	return g_epoch.load(std::memory_order_acquire);
}

uint64_t BeginWriteNote() noexcept {
	return g_note_serial.fetch_add(1, std::memory_order_seq_cst) + 1;
}

bool VersionsReadSince(uint64_t address, uint64_t size, uint64_t serial) noexcept {
	const uint64_t first = address >> ReadRegionBits, last = (address + size - 1) >> ReadRegionBits;
	bool           read  = size == 0 || last - first >= ReadRegionsMost ||
	              g_read_serial_all.load(std::memory_order_seq_cst) >= serial;
	for (uint64_t r = first; r <= last && !read; r++) {
		read = g_read_serial[r % ReadRegions].load(std::memory_order_seq_cst) >= serial;
	}
	if (read) Add(g_stats.versions_read_flags);
	return read;
}

std::atomic<uint64_t> g_resolve_counts[size_t(ResolveCount::Count)] {};
static_assert(size_t(ResolveCount::Count) <= std::size(Stats {}.resolve_counts));
bool ResolveLaps() noexcept {
	return g_resolve_laps.load(std::memory_order_relaxed);
}
void CountResolve(ResolveCount what, uint64_t value) noexcept {
	g_resolve_counts[size_t(what)].fetch_add(value, std::memory_order_relaxed);
}

int WriteNoteOnce() noexcept {
	return g_note_once.load(std::memory_order_relaxed);
}

void SetFaultAheadPages(uint32_t host_pages) noexcept {
	if (host_pages != 0 && (host_pages & (host_pages - 1)) == 0 && host_pages <= RegionPages) {
		g_fault_ahead.store(host_pages, std::memory_order_relaxed);
	}
}

// === GPU writes ==================================================================================

static const WriteLog::Range g_write_log = WriteLog::Parse(std::getenv("NPS5_PSM_WRITE_LOG"));

void NoteWriterForLog(uint64_t program) noexcept {
	t_writer = program;
}

void LogGuestWrite(const char* what, uint64_t address, uint64_t size) {
	if (!g_write_log.Hits(address, size)) [[likely]] return;
	// NPS5_PSM_WRITE_LOG_NOMAP=1: not the game's mapping and unmapping (a pool's pages, by the thousand).
	static const bool no_maps = std::getenv("NPS5_PSM_WRITE_LOG_NOMAP") != nullptr && std::getenv("NPS5_PSM_WRITE_LOG_NOMAP")[0] == '1';
	if (no_maps && what[0] == '(') return;
	// NPS5_PSM_WRITE_LOG_ONCE=1: each (kind, range, writer) once (a frame's buffers otherwise fill the
	// log within seconds).
	static const bool once = std::getenv("NPS5_PSM_WRITE_LOG_ONCE") != nullptr && std::getenv("NPS5_PSM_WRITE_LOG_ONCE")[0] == '1';
	if (once) {
		static std::mutex                   mutex;
		static std::unordered_set<uint64_t> seen;
		const uint64_t key = address ^ (size * 0x9e3779b97f4a7c15ull) ^ (t_writer * 0xc2b2ae3d27d4eb4full) ^
		                     reinterpret_cast<uintptr_t>(what);
		const std::scoped_lock lock(mutex);
		if (!seen.insert(key).second) return;
	}
	static std::atomic<uint32_t> lines {0};
	if (lines.fetch_add(1, std::memory_order_relaxed) < 20000) {
		std::fprintf(stderr, "[psm] guest write %.3f: %s 0x%llx +0x%llx, tick %llu, GPU at %llu, by %016llx\n", double(NowNs()) / 1e6,
		             what, (unsigned long long)address, (unsigned long long)size, (unsigned long long)Tick(),
		             (unsigned long long)DoneTick(), (unsigned long long)t_writer);
	}
}

// The game unmaps [lo, hi): is GPU work that writes it still to come?
static void LogUnmap(uint64_t lo, uint64_t hi) {
	if (!g_write_log.On()) [[likely]] return;
	LogGuestWrite("(the game unmaps)", lo, hi - lo);
	static std::atomic<uint32_t> late {0};
	if (const uint64_t tick = GpuWriteTick(lo, hi - lo); tick != 0 && late.fetch_add(1, std::memory_order_relaxed) < 64) {
		std::fprintf(stderr, "[psm] guest write %.3f: LATE: the game unmaps 0x%llx +0x%llx, a GPU write of tick %llu is still to come (GPU at %llu)\n",
		             double(NowNs()) / 1e6, (unsigned long long)lo, (unsigned long long)(hi - lo), (unsigned long long)tick,
		        (unsigned long long)DoneTick());
	}
}

void MarkGpuWritten(uint64_t address, uint64_t size) {
	if (size == 0 || address >= AddressLimit) return;
	LogGuestWrite("GPU work recorded", address, size);
	Add(g_stats.gpu_marks);
	bool bumped = false;
	ForEachRegion(address, size, [&](uint64_t base, uint32_t first, uint32_t last) {
		auto* r = FindRegion(base);
		if (r == nullptr) return; // nothing was ever cached there
		for (uint32_t p = first; p < last; p++) r->version[p].fetch_add(1, std::memory_order_acq_rel);
		r->stamp.fetch_add(1, std::memory_order_acq_rel);
		bumped = true;
	});
	if (bumped) g_epoch.fetch_add(1, std::memory_order_acq_rel);

	const uint64_t tick = Tick();
	const uint64_t hi   = size < AddressLimit - address ? address + size : AddressLimit;
#ifndef PSM_MEMORY_TESTS
	if (g_touched) {
		Graphics::GpuTouched::NoteTransition(address, hi, Graphics::GpuTouched::DiagSource::BufferDirtyAdd);
	}
#endif
	const Guard    lock(g_pending_lock);
	PrunePending(DoneTick());
	MarkPages(address, hi, tick);
	auto& slot = g_pending_slot[((address >> 8u) ^ size) & 63u];
	if (slot < g_pending.size() && g_pending[slot].lo == address && g_pending[slot].hi == hi) {
		g_pending[slot].tick = tick;
	} else {
		slot = uint32_t(g_pending.size());
		g_pending.push_back({address, hi, tick});
		if (PendingIndexMode() != 0) g_pending_index.Add(slot, address, hi);
	}
	if (tick > g_pending_newest.load(std::memory_order_relaxed)) {
		g_pending_newest.store(tick, std::memory_order_release);
	}
}

void MarkGpuWrittenAnywhere() {
	g_any_write_tick.store(Tick(), std::memory_order_release);
	Add(g_stats.any_marks);
}

uint64_t GpuWriteTickAny(uint64_t address, uint64_t size) noexcept {
	const uint64_t any = g_any_write_tick.load(std::memory_order_acquire);
	return std::max(any > DoneTick() ? any : 0, GpuWriteTick(address, size));
}

uint64_t GpuWriteTick(uint64_t address, uint64_t size) noexcept {
	if (size == 0 || address >= AddressLimit) return 0;
	const uint64_t done = DoneTick();
	// Asked about while stores through guest pointers are under way: the answer does not know them.
	if (g_any_write_tick.load(std::memory_order_relaxed) > done) Add(g_stats.blind_queries);
	if (g_pending_newest.load(std::memory_order_acquire) <= done) return 0;
	const uint64_t hi = size < AddressLimit - address ? address + size : AddressLimit;
	if (!MayBePending(address, hi, done)) return 0;
	uint64_t    tick = 0;
	const Guard lock(g_pending_lock);
	PrunePending(done);
	Add(g_stats.pending_scans);
	const int mode = PendingIndexMode();
	uint64_t  checked = 0;
	if (mode != 0 && g_pending_index.Query(g_pending, address, hi, done, tick, checked)) {
		if (mode == 1) {
			Add(g_stats.pending_scanned, checked);
			return tick;
		}
		const uint64_t walk = PendIdx::Walk(g_pending, address, hi, done);
		if (walk != tick) Add(g_stats.pending_wrong);
		Add(g_stats.pending_scanned, g_pending.size());
		return walk;
	}
	Add(g_stats.pending_scanned, g_pending.size());
	for (const auto& w: g_pending) {
		if (w.tick > done && w.tick > tick && w.lo < hi && address < w.hi) tick = w.tick;
	}
	return tick;
}

bool IsGpuWritten(uint64_t address, uint64_t size) noexcept {
	return GpuWriteTick(address, size) != 0;
}

const std::atomic<uint64_t>* PendingNewestWord() noexcept {
	return &g_pending_newest;
}

bool ReadbackRange(uint64_t address, uint64_t size) {
	const uint64_t tick = GpuWriteTick(address, size);
	if (tick == 0 || g_timeline.wait == nullptr) return false;
	Add(g_stats.readback_waits);
	g_timeline.wait(tick);
	return true;
}

void SetTimeline(const Timeline& timeline) {
	g_timeline = timeline;
}

// === CPU access ==================================================================================

bool MayHoldData(uint64_t address, uint64_t size) {
#ifdef PSM_MEMORY_TESTS
	(void)address;
	(void)size;
	return true;
#else
	if (size == 0) return false;
	const uint64_t lo = address & ~(HostPage - 1), hi = (address + size + HostPage - 1) & ~(HostPage - 1);
	char           pages[64];
	for (uint64_t at = lo; at < hi;) {
		const uint64_t n = std::min<uint64_t>((hi - at) / HostPage, sizeof pages);
		if (::mincore(Guest::Ptr<void>(at), n * HostPage, pages) != 0) return true; // (unknown: read it)
		for (uint64_t i = 0; i < n; i++) {
			if ((pages[i] & (MINCORE_INCORE | MINCORE_REFERENCED | MINCORE_MODIFIED | MINCORE_PAGED_OUT)) != 0) return true;
		}
		at += n * HostPage;
	}
	return false;
#endif
}

bool Read(uint64_t address, void* out, uint64_t size) {
	const uint64_t usable = MappedSpan(address, size);
	if (usable != size) std::memset(static_cast<uint8_t*>(out) + usable, 0, size - usable);
	if (usable == 0) return size == 0;
#ifdef PSM_MEMORY_TESTS
	std::memcpy(out, Guest::Ptr<const void>(address), usable);
#else
	if (!LibKernel::Memory::GuestReadCopyNoFault(out, address, usable)) {
		std::memset(out, 0, usable);
		return false;
	}
#endif
#if defined(KEEL_GPU)
	Keel::Cap::NoteGuestRead(address, out, usable); // keelcap: what psm read of guest memory through its own alias
#endif
	return usable == size;
}

bool Write(uint64_t address, const void* data, uint64_t size) {
	if (size == 0) return true;
	if (!IsMapped(address, size)) return false;
	LogGuestWrite("a report", address, size);
	(void)NoteCpuWrite(address, size);
#ifdef PSM_MEMORY_TESTS
	std::memcpy(Guest::Ptr<void>(address), data, size);
	const bool written = true;
#else
	const bool written = LibKernel::Memory::TryWriteBacking(address, data, size);
#endif
	// Again: a reader on another thread that watched the range in between may have the old bytes.
	(void)NoteCpuWrite(address, size);
	return written;
}

// === set-up ======================================================================================

void SetUntracked(bool untracked) {
	g_untracked = untracked;
}

std::string DescribeAddress(uint64_t value) {
	char buf[160];
	const Guard lock(g_win_lock);
	// A host pointer into a window's own view.
	for (const auto& [base, w]: g_windows) {
		const auto view = reinterpret_cast<uint64_t>(w->buffer.contents) + (w->base - w->origin);
		if (value >= view && value < view + (w->end - w->base)) {
			std::snprintf(buf, sizeof(buf), "view of win 0x%llx+%lluMB (+0x%llx)", static_cast<unsigned long long>(w->base),
			              static_cast<unsigned long long>((w->end - w->base) >> 20u), static_cast<unsigned long long>(value - view));
			return buf;
		}
	}
	// A host pointer into the guest arena, or a guest address.
	uint64_t guest = value;
	const char* kind = "guest";
	if (const uint64_t bias = Guest::Bias(); bias != 0 && value >= bias && value - bias < AddressLimit) {
		guest = value - bias;
		kind  = "arena";
	}
	if (guest == 0 || guest >= AddressLimit) return {};
	const auto it = FirstBehind(guest);
	if (it != g_windows.end() && guest >= it->second->base && guest < it->second->end) {
		std::snprintf(buf, sizeof(buf), "%s 0x%llx in win 0x%llx+%lluMB (used f-%llu)", kind, static_cast<unsigned long long>(guest),
		              static_cast<unsigned long long>(it->second->base),
		              static_cast<unsigned long long>((it->second->end - it->second->base) >> 20u),
		              static_cast<unsigned long long>(g_frame - it->second->used));
		return buf;
	}
	uint64_t run_base = 0, run_end = 0;
	if (FindRun(guest, run_base, run_end)) {
		std::snprintf(buf, sizeof(buf), "%s 0x%llx mapped (run 0x%llx+%lluMB), no window", kind, static_cast<unsigned long long>(guest),
		              static_cast<unsigned long long>(run_base), static_cast<unsigned long long>((run_end - run_base) >> 20u));
		return buf;
	}
	return {};
}

void SetBatchPublish(bool on) {
	g_batch_publish = on;
}

void SetPremap(const char* path, uint64_t mb_per_frame, uint64_t cap_mb, uint64_t budget_us) {
	const Guard lock(g_win_lock);
	g_premap_queue.Clear();
	g_premap_known.clear();
	g_premap_path.clear();
	g_premap_per_frame = 0;
	g_premap_made      = 0;
	g_premap_seen.clear();
	if (path == nullptr || *path == 0 || mb_per_frame == 0) return;
	g_premap_path      = path;
	g_premap_per_frame = mb_per_frame << 20u;
	g_premap_cap       = cap_mb << 20u;
	g_premap_budget_ns = budget_us * 1000u;
	g_premap_save_frame = g_frame;
	if (FILE* f = std::fopen(path, "r"); f != nullptr) {
		std::string text;
		char        buf[4096];
		for (size_t n; (n = std::fread(buf, 1, sizeof(buf), f)) > 0 && text.size() < (uint64_t {64} << 20u);) {
			text.append(buf, n);
		}
		std::fclose(f);
		g_premap_known = Premap::Normalize(Premap::Parse(text), HostPage);
		g_premap_queue.Load(g_premap_known, SlotBytes, PremapAttempts);
	}
}

void Init(id<MTLDevice> device, id<MTLCommandQueue> queue) {
	if (g_device != nil) return;
	g_device = device;
	g_queue  = queue;
	// psm_sync's fences order every encoder, and shaders reach the windows through pointers Metal does
	// not see: its own tracking would only add barriers.
	g_batch_publish = EnvOn("NPS5_PSM_WINDOW_BATCH", g_batch_publish);
	g_untracked  = EnvOn("NPS5_PSM_UNTRACKED", g_untracked || EnvOn("NPS5_PSM_FENCES", true));
	g_quick_resolve.store(EnvOn("NPS5_PSM_QUICK_RESOLVE", false), std::memory_order_relaxed);
	g_resolve_windowed.store(int(std::clamp<int64_t>(EnvInt("NPS5_PSM_RESOLVE_WINDOWED", 0), 0, 2)), std::memory_order_relaxed);
	g_resolve_windowed_bits.store(uint32_t(std::clamp<int64_t>(EnvInt("NPS5_PSM_RESOLVE_WINDOWED_BITS", 20), 12, 40)),
	                              std::memory_order_relaxed);
	g_note_once.store(int(std::clamp<int64_t>(EnvInt("NPS5_PSM_WRITE_NOTE_ONCE", 0), 0, 2)), std::memory_order_relaxed);
	g_resolve_laps.store(EnvOn("NPS5_PSM_RESOLVE_LAPS", false), std::memory_order_relaxed);
	g_bda_eager  = EnvOn("NPS5_PSM_BDA_EAGER", false);
	g_memlog         = EnvOn("NPS5_PSM_MEMLOG", false);
	g_retire_hold    = static_cast<uint64_t>(std::max<int64_t>(0, EnvInt("NPS5_PSM_RETIRE_HOLD", 0)));
	g_leave_hold     = static_cast<uint64_t>(std::max<int64_t>(0, EnvInt("NPS5_PSM_LEAVE_HOLD", 0)));
	g_leave_kind     = static_cast<int>(EnvInt("NPS5_PSM_LEAVE_HOLD_KIND", 0));
	g_bda_force_flat = EnvOn("NPS5_PSM_BDA_FLAT", false);
	InflightInit();
	if (g_memlog || g_retire_hold != 0 || g_leave_hold != 0 || g_bda_force_flat) {
		std::fprintf(stderr, "[psm] memlog: log %d, retire hold %llu ticks, leave hold %llu ticks (kind %d), flat page table %d\n",
		             int(g_memlog), (unsigned long long)g_retire_hold, (unsigned long long)g_leave_hold, g_leave_kind,
		             int(g_bda_force_flat));
	}
	if (const char* v = std::getenv("NPS5_PSM_PREMAP"); v != nullptr && *v != 0) {
		// (EnvMb gives bytes; SetPremap takes MB: psm-hitch4 passed the bytes on, so neither limit held in a game.)
		const char* us = std::getenv("NPS5_PSM_PREMAP_US");
		g_premap_all   = EnvOn("NPS5_PSM_PREMAP_ALL", false);
		g_premap_grace = g_premap_all ? static_cast<uint64_t>(std::max<int64_t>(0, EnvInt("NPS5_PSM_PREMAP_GRACE", 600))) : 0;
		SetPremap(v, EnvMb("NPS5_PSM_PREMAP_MB", 48) >> 20u, EnvMb("NPS5_PSM_PREMAP_CAP_MB", 3072) >> 20u,
		          us != nullptr && *us != 0 ? std::strtoull(us, nullptr, 0) : 1500);
	}
	if (g_bda_eager) g_resident_frames = 0; // it maps memory on suspicion: idle says nothing
	g_touched    = EnvOn("NPS5_PSM_TOUCHED", false);
	g_bda_max    = EnvMb("NPS5_PSM_BDA_MAX_MB", 6144);
	g_max_window = std::min<uint64_t>(EnvMb("NPS5_PSM_MAX_WINDOW_MB", 1024), device.maxBufferLength);
	g_max_union  = std::min<uint64_t>(EnvMb("NPS5_PSM_MAX_UNION_MB", 4096), device.maxBufferLength);
	g_gpu_limit  = device.recommendedMaxWorkingSetSize;
	g_resident_budget = EnvMb("NPS5_PSM_RESIDENT_MB", 0);
	if (const char* v = std::getenv("NPS5_PSM_WATCH"); v != nullptr && *v != 0) {
		SetWatchMode(uint32_t(std::strtoul(v, nullptr, 0)));
	}
	if (const char* v = std::getenv("NPS5_PSM_RESIDENT_FRAMES"); v != nullptr && *v != 0) {
		g_resident_frames = std::strtoull(v, nullptr, 0);
	}
	static const char* const names[] = {"psm static", "psm dynamic"};
	for (int i = 0; i < int(ResidencyClass::Count); i++) {
		MTLResidencySetDescriptor* d = [MTLResidencySetDescriptor new];
		d.label                      = @(names[i]);
		d.initialCapacity            = 1024;
		NSError* error               = nil;
		g_sets[i]                    = [device newResidencySetWithDescriptor:d error:&error];
		if (g_sets[i] == nil) {
			std::fprintf(stderr, "[psm] memory: no residency set: %s\n",
			             error != nil ? error.localizedDescription.UTF8String : "?");
			std::abort();
		}
		if (queue != nil) [queue addResidencySet:g_sets[i]];
	}
	g_null = [device newBufferWithLength:NullBytes options:MTLResourceStorageModeShared];
	std::memset(g_null.contents, 0, NullBytes);
	AddResident(g_null, ResidencyClass::Static);
}

void Shutdown() {
	if (g_device == nil) return;
	{
		std::vector<Premap::Range> keep;
		{
			const Guard lock(g_win_lock);
			if (g_premap_per_frame != 0) keep = PremapCollect();
		}
		PremapWrite(keep);
	}
	{
		const Guard lock(g_win_lock);
		g_premap_queue.Clear();
		g_premap_per_frame = 0;
		g_window_changes.fetch_add(1, std::memory_order_acq_rel);
		for (auto& gen: g_window_gen) gen.fetch_add(1, std::memory_order_acq_rel);
		for (auto& [base, w]: g_windows) delete w;
		for (auto* w: g_alias) delete w;
		for (auto* w: g_retired) delete w;
		g_windows.clear();
		g_alias.clear();
		g_retired.clear();
		g_refused.clear();
		g_remap.clear();
		std::fill(std::begin(g_slots), std::end(g_slots), nullptr);
		g_stats.windows      = 0;
		g_stats.window_bytes = 0;
	}
	// No watch may outlive the renderer.
	for (uint64_t i = 0; i < RegionCount; i++) {
		if (auto* r = g_regions[i].load(std::memory_order_acquire); r != nullptr) {
			(void)ReleaseWatch(*r, i << RegionBits, 0, RegionPages);
		}
	}
	g_busy.clear();
	g_free.clear();
	g_chunk      = {};
	g_chunk_used = 0;
	g_null       = nil;
	g_bda_buffer = nil;
	g_bda_fault  = nil;
	if (g_bda_table != nullptr && !g_bda_flat) {
		(void)mach_vm_deallocate(mach_task_self(), mach_vm_address_t(g_bda_table), BdaTableBytes);
		(void)mach_vm_deallocate(mach_task_self(), g_bda_zero, BdaChunkBytes);
	}
	g_bda_table      = nullptr;
	g_bda_flat       = false;
	g_bda_dirty      = false;
	g_bda_generation = 0;
	g_bda_live       = false;
	std::fill(std::begin(g_bda_chunk_used), std::end(g_bda_chunk_used), false);
	{
		const Guard lock(g_res_lock);
		g_resident.clear();
		g_leaving.clear();
		for (int i = 0; i < int(ResidencyClass::Count); i++) {
			if (g_queue != nil) [g_queue removeResidencySet:g_sets[i]];
			g_sets[i] = nil;
		}
	}
	g_queue  = nil;
	g_device = nil;
}

// === guest range -> buffer =========================================================================

namespace {

// What this thread found of a window, for this frame (a window must be seen in use once a frame:
// EvictIdle) and while g_window_changes stays. NPS5_PSM_QUICK_RESOLVE=1 (off): a draw resolves about
// twelve ranges, nearly all in windows its thread has just used; each took the lock.
// NPS5_PSM_RESOLVE_WINDOWED=1 (off): while the window's own generation stays (WindowGen) instead,
// in 64 sets of 4 (QuickEntry) of 2^NPS5_PSM_RESOLVE_WINDOWED_BITS bytes (20) instead of 64 of 16 MiB; =2: the same
// entries answer, the lock answers as well, the lock's answer is used and a difference is counted
// (quick_wrong) and logged.
struct QuickWindow {
	uint64_t changes = 0, gen = 0, serial = 0;
	uint32_t flip = 0;
	uint64_t base = 1, end = 0, origin = 0, gpu = 0;
	__unsafe_unretained id<MTLBuffer> buffer = nil;
};
constexpr uint32_t QuickEntries = 256;

constexpr uint32_t QuickWays = 4, QuickSets = QuickEntries / QuickWays;

// The entry that may answer for `address`: without the word the one of its 16 MiB (64 of them); with
// it, of the 4 ways of its set (64 sets of 2^bits bytes) the one whose window holds the address, else
// the one to fill (a way of a window that changed, else the next in turn). SAROS: several windows lie
// in one 16 MiB, and one entry each thrashed (2.5 k of 6.1 k resolves a frame went to the lock).
inline QuickWindow& QuickEntry(QuickWindow* table, uint8_t* turn, uint64_t address, int windowed) noexcept {
	if (windowed == 0) return table[(address >> SlotBits) % 64u];
	const uint32_t set = uint32_t((address >> g_resolve_windowed_bits.load(std::memory_order_relaxed)) % QuickSets);
	QuickWindow*   ways = table + set * QuickWays;
	for (uint32_t i = 0; i < QuickWays; i++) {
		if (address >= ways[i].base && address < ways[i].end) return ways[i];
	}
	for (uint32_t i = 0; i < QuickWays; i++) {
		if (ways[i].end == 0) return ways[i];
	}
	return ways[turn[set]++ % QuickWays];
}

// Whether `q` answers [address, +size) now, by the rule of the mode; the miss counted by its reason.
inline bool QuickAnswers(const QuickWindow& q, uint64_t address, uint64_t size, int windowed) noexcept {
	if (q.end == 0) {
		Add(g_stats.quick_empty);
		return false;
	}
	if (size == 0 || address < q.base || address >= q.end || size > q.end - address) {
		Add(g_stats.quick_other);
		return false;
	}
	if (q.flip != g_flip.load(std::memory_order_relaxed)) {
		Add(g_stats.quick_flip);
		return false;
	}
	const bool window_same = g_window_gen[q.serial % WindowGens].load(std::memory_order_acquire) == q.gen;
	if (windowed == 0) {
		if (q.changes == g_window_changes.load(std::memory_order_acquire)) return true;
		// another window changed (this one still holds) / this one did
		Add(window_same ? g_stats.quick_void_global : g_stats.quick_void_window);
		return false;
	}
	if (!window_same) {
		Add(g_stats.quick_void_window);
		return false;
	}
	return true;
}

BufferRef ResolveRange(uint64_t address, uint64_t size, Access access, bool may_wait) {
	BufferRef ref;
	Add(g_stats.resolves);
	const int  windowed = g_resolve_windowed.load(std::memory_order_relaxed);
	const bool quick    = windowed != 0 || g_quick_resolve.load(std::memory_order_relaxed);
	static thread_local QuickWindow remembered[QuickEntries];
	static thread_local uint8_t     turn[QuickSets];
	auto&                           q = QuickEntry(remembered, turn, address, windowed);
	BufferRef                       shadow;
	if (quick && QuickAnswers(q, address, size, windowed)) {
		Add(g_stats.quick_hits); // (counted as resolve_fast too: FormatStats)
		ref.buffer      = q.buffer;
		ref.offset      = address - q.origin;
		ref.gpu_address = q.gpu + (address - q.base);
		ref.size        = size;
		if (windowed != 2) {
			if (access != Access::Read) MarkGpuWritten(address, size);
			InflightNote(address, size);
			return ref;
		}
		shadow = ref;
		ref    = {};
	}
	may_wait = may_wait && g_timeline.wait != nullptr;
	for (bool again = true; again;) {
		again         = false;
		uint64_t tick = 0;
		{
			const Guard lock(g_win_lock);
			const auto* w = FindWindow(address, size, may_wait ? &tick : nullptr);
			if (w != nullptr) {
				if (g_memlog) ML().Used(w->serial, Tick());
				ref.buffer      = w->buffer;
				ref.offset      = address - w->origin;
				ref.gpu_address = w->gpu + (address - w->base);
				ref.size        = size;
				ref.alias       = w->alias;
				if (quick && !w->alias) {
					q = {g_window_changes.load(std::memory_order_relaxed),
					     WindowGen(w).load(std::memory_order_relaxed),
					     w->serial,
					     g_flip.load(std::memory_order_relaxed),
					     w->base,
					     w->end,
					     w->origin,
					     w->gpu,
					     w->buffer};
				}
			} else if (tick == 0) {
				Add(g_stats.resolve_failed);
				break;
			}
		}
		if (tick != 0) {
			// Outside the lock: this commits the open command buffer, which comes back here.
			Add(g_stats.window_waits);
			g_timeline.wait(tick);
			may_wait = false;
			again    = true;
		}
	}
	if (shadow.buffer != nil) {
		Add(g_stats.quick_shadow);
		if (shadow.buffer != ref.buffer || shadow.offset != ref.offset || shadow.gpu_address != ref.gpu_address ||
		    shadow.size != ref.size || ref.alias) {
			const auto wrong = g_stats.quick_wrong.fetch_add(1, std::memory_order_relaxed);
			if (wrong < 8) {
				std::fprintf(stderr,
				             "[psm] resolve windowed: WRONG 0x%llx+0x%llx remembered gpu 0x%llx size 0x%llx, lock gpu 0x%llx "
				             "size 0x%llx alias %d\n",
				             static_cast<unsigned long long>(address), static_cast<unsigned long long>(size),
				             static_cast<unsigned long long>(shadow.gpu_address),
				             static_cast<unsigned long long>(shadow.size),
				             static_cast<unsigned long long>(ref.gpu_address), static_cast<unsigned long long>(ref.size),
				             int(ref.alias));
			}
		}
	}
	if (!ref) return ref;
	if (access != Access::Read) MarkGpuWritten(address, size);
	InflightNote(address, ref.size);
	return ref;
}

} // namespace

BufferRef Resolve(uint64_t address, uint64_t size, Access access) {
	return ResolveRange(address, size, access, false);
}

BufferRef ResolveOrdered(uint64_t address, uint64_t size, Access access) {
	return ResolveRange(address, size, access, true);
}

uint64_t TakeUnorderedTick() noexcept {
	return g_unordered_tick.load(std::memory_order_relaxed) == 0
	           ? 0
	           : g_unordered_tick.exchange(0, std::memory_order_relaxed);
}

uint64_t GpuAddress(uint64_t address) {
	if (address == 0 || address >= AddressLimit) return 0;
	const Guard lock(g_win_lock);
	uint64_t    size = 1;
	const auto* w    = FindWindow(address, size);
	return w != nullptr ? w->gpu + (address - w->base) : 0;
}

BufferRef Null() {
	BufferRef ref;
	ref.buffer      = g_null;
	ref.gpu_address = g_null.gpuAddress;
	return ref;
}

// === uploads =====================================================================================

UploadRef Alloc(uint64_t size, uint64_t align) {
	CheckOwner("Memory::Alloc");
	if (size == 0) size = 4;
	uint64_t at = Up(g_chunk_used, align);
	if (g_chunk.buffer == nil || at + size > g_chunk.size) {
		if (!NextChunk(size)) return {};
		at = 0;
	}
	g_chunk_used = at + size;
	Add(g_stats.uploads);
	Add(g_stats.upload_bytes, size);
	UploadRef ref;
	ref.buffer      = g_chunk.buffer;
	ref.offset      = at;
	ref.gpu_address = g_chunk.gpu + at;
	ref.cpu         = g_chunk.cpu + at;
	return ref;
}

UploadRef Upload(const void* data, uint64_t size, uint64_t align) {
	CheckOwner("Memory::Upload");
	const auto ref = Alloc(size, align);
	if (ref.cpu != nullptr && size != 0) std::memcpy(ref.cpu, data, size);
	return ref;
}

// === BDA =========================================================================================

namespace {

id<MTLBuffer> MakeBdaBuffer() {
	return [g_device newBufferWithBytesNoCopy:g_bda_table
	                                   length:BdaTableBytes
	                                  options:MTLResourceStorageModeShared |
	                                          MTLResourceHazardTrackingModeUntracked
	                              deallocator:nil];
}

// The table's pieces for all mapped guest memory.
void BdaUseMapped() {
	const Guard lock(g_runs_lock);
	for (const auto& [lo, hi]: g_runs) {
		for (uint64_t chunk = (lo >> HostPageBits) * 8 / BdaChunkBytes;
		     chunk <= ((hi - 1) >> HostPageBits) * 8 / BdaChunkBytes; chunk++) {
			BdaUseChunk(chunk);
		}
	}
}

// The 512 MiB table as one range of address space whose unused 2 MiB pieces are all the same zero
// pages: about 2 MiB of memory per 4 GiB of guest addresses in use. g_win_lock held.
void CreateBdaTable() {
	mach_vm_address_t at = 0;
	vm_prot_t         cur = 0, max = 0;
	bool              ok = !g_bda_force_flat &&
	    mach_vm_allocate(mach_task_self(), &g_bda_zero, BdaChunkBytes, VM_FLAGS_ANYWHERE) ==
	        KERN_SUCCESS &&
	    mach_vm_allocate(mach_task_self(), &at, BdaTableBytes, VM_FLAGS_ANYWHERE) == KERN_SUCCESS;
	for (uint64_t chunk = 0; ok && chunk < BdaChunks; chunk++) {
		mach_vm_address_t piece = at + chunk * BdaChunkBytes;
		ok = mach_vm_remap(mach_task_self(), &piece, BdaChunkBytes, 0,
		                   VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, mach_task_self(), g_bda_zero, FALSE,
		                   &cur, &max, VM_INHERIT_NONE) == KERN_SUCCESS;
	}
	if (ok) {
		g_bda_table = reinterpret_cast<uint64_t*>(at);
		BdaUseMapped(); // now, not one by one: every change makes the whole buffer again
		g_bda_dirty  = false;
		g_bda_buffer = MakeBdaBuffer();
	}
	if (g_bda_buffer == nil) {
		std::fprintf(stderr, "[psm] memory: BDA page table: plain 512 MiB buffer\n");
		g_bda_flat   = true;
		g_bda_buffer = [g_device newBufferWithLength:BdaTableBytes
		                                     options:MTLResourceStorageModeShared |
		                                             MTLResourceHazardTrackingModeUntracked];
		g_bda_table  = static_cast<uint64_t*>(g_bda_buffer.contents);
	}
	AddResident(g_bda_buffer, ResidencyClass::Static);
	for (const auto& [base, w]: g_windows) BdaWindow(*w, false);
}

// Whether the guest touched any page of [lo, hi): an untouched one would be filled with zeroes and
// wired for nothing.
bool Touched(uint64_t lo, uint64_t hi) {
	constexpr uint64_t step = uint64_t {1} << 20u; // small steps: a touched page answers slowly
	char               pages[step / HostPage];
	for (uint64_t at = lo; at < hi; at += step) {
		const uint64_t size = std::min(step, hi - at);
		if (::mincore(Guest::Ptr<void>(at), size, pages) != 0) return true;
		for (uint64_t i = 0; i < size / HostPage; i++) {
			if ((pages[i] & (MINCORE_INCORE | MINCORE_REFERENCED | MINCORE_MODIFIED | MINCORE_PAGED_OUT)) != 0) {
				return true;
			}
		}
	}
	return false;
}

// Windows for what no window has of mapped [lo, hi). g_win_lock held.
void MapGaps(uint64_t lo, uint64_t hi) {
	for (uint64_t at = lo; at < hi;) {
		const auto it = FirstBehind(at);
		if (it != g_windows.end() && it->first <= at) {
			at = it->second->end;
			continue;
		}
		const uint64_t stop = std::min({hi, it != g_windows.end() ? it->first : hi,
		                                Down(at, SlotBytes) + SlotBytes});
		uint64_t       size = stop - at;
		(void)FindWindow(at, size);
		at = stop;
	}
}
bool HasGaps(uint64_t lo, uint64_t hi) {
	for (uint64_t at = lo; at < hi;) {
		const auto it = FirstBehind(at);
		if (it == g_windows.end() || it->first > at) return true;
		at = it->second->end;
	}
	return false;
}

// --- premap: windows made ahead of use from the list earlier sessions left ------------------------
// (NPS5_PSM_PREMAP). Everything under g_win_lock except the file writes.
// One flip's share. g_win_lock held.
void PremapStep() {
	if (g_premap_per_frame == 0 || g_premap_queue.Pending() == 0) return;
	uint64_t spent = 0;
	Premap::Range r;
	const Premap::StepBudget budget {g_premap_per_frame, g_premap_budget_ns};
	const uint64_t           start = NowNs();
	for (uint32_t n = 0; n < PremapScan && budget.More(n, spent, NowNs() - start) && g_premap_queue.Pop(r); n++) {
		uint64_t base = 0, end = 0;
		if (!FindRun(r.lo, base, end)) {
			(void)g_premap_queue.Defer(r); // not mapped (yet)
			continue;
		}
		const uint64_t hi = std::min(r.hi, end);
		if (hi < r.hi) (void)g_premap_queue.Defer({hi, r.hi});
		if (!HasGaps(r.lo, hi)) continue; // a window is there already
		if (!Touched(r.lo, hi)) {
			(void)g_premap_queue.Defer({r.lo, hi}); // the game has not written it: zeroes, wired for nothing
			continue;
		}
		const uint64_t size = hi - r.lo;
		if (g_premap_made + size > g_premap_cap ||
		    g_stats.window_bytes.load(std::memory_order_relaxed) + size > g_bda_max ||
		    (g_resident_budget != 0 && g_device.currentAllocatedSize > g_resident_budget)) {
			g_premap_queue.Clear(); // the memory budget is the limit: no more of the list
			return;
		}
		g_premap_making = true;
		MapGaps(r.lo, hi);
		g_premap_making = false;
		g_premap_made += size;
		spent += size;
		Add(g_stats.premap_bytes, size);
		Add(g_stats.premap_pieces);
	}
}

// The list to keep: the earlier one and every window now. g_win_lock held.
std::vector<Premap::Range> PremapCollect() {
	if (g_premap_all && !g_premap_seen.empty()) {
		g_premap_known.insert(g_premap_known.end(), g_premap_seen.begin(), g_premap_seen.end());
		g_premap_known = Premap::Normalize(std::move(g_premap_known), HostPage);
		g_premap_seen.clear();
	}
	std::vector<Premap::Range> all = g_premap_known;
	for (const auto& [base, w]: g_windows) {
		if (!w->alias) all.push_back({w->base, w->end});
	}
	return Premap::Normalize(std::move(all), HostPage);
}

void PremapWrite(const std::vector<Premap::Range>& list) {
	if (g_premap_path.empty() || list.empty()) return;
	const std::string tmp = g_premap_path + ".tmp";
	if (FILE* f = std::fopen(tmp.c_str(), "w"); f != nullptr) {
		const std::string text = Premap::Format(list);
		const bool        ok   = std::fwrite(text.data(), 1, text.size(), f) == text.size();
		const bool        shut = std::fclose(f) == 0;
		if (ok && shut) (void)std::rename(tmp.c_str(), g_premap_path.c_str());
	}
}

// At a flip, now and then: remembers what has windows. Call without g_win_lock.
void PremapMaybeSave() {
	if (g_premap_per_frame == 0) return;
	std::vector<Premap::Range> list;
	{
		const Guard lock(g_win_lock);
		const uint64_t changes = g_window_changes.load(std::memory_order_acquire);
		if (g_frame - g_premap_save_frame < PremapSaveFrames || changes == g_premap_save_changes) return;
		g_premap_save_frame   = g_frame;
		g_premap_save_changes = changes;
		list                  = PremapCollect();
	}
	PremapWrite(list);
}

// Makes the slot windows of guest memory the game has touched: everything at the first call, then a
// few pieces a frame (asking costs up to 20 us a piece). g_win_lock held.
void BdaMapTouched() {
	const auto generation = g_map_generation.load(std::memory_order_acquire);
	const bool first      = g_bda_generation == 0;
	if (g_bda_generation != generation) {
		g_bda_generation = generation;
		g_bda_todo.clear();
		g_bda_cursor = 0;
		BdaUseMapped();
		const Guard lock(g_runs_lock);
		for (const auto& [lo, hi]: g_runs) {
			for (uint64_t slot = Down(lo, SlotBytes); slot < hi; slot += SlotBytes) {
				if (!TestBit(g_evicted_slots, slot >> SlotBits)) g_bda_todo.push_back(std::max(slot, lo));
			}
		}
	}
	for (uint32_t n = 0, asked = 0; n < g_bda_todo.size() && (first || asked < BdaScanPerFrame);) {
		if (g_bda_cursor >= g_bda_todo.size()) g_bda_cursor = 0;
		const uint64_t a = g_bda_todo[g_bda_cursor];
		uint64_t       base = 0, end = 0;
		n++;
		if (!FindRun(a, base, end)) {
			g_bda_cursor++;
			continue;
		}
		const uint64_t b    = std::min(Down(a, SlotBytes) + SlotBytes, end);
		if (HasGaps(a, b)) {
			asked++;
			if (!Touched(a, Up(b, HostPage))) {
				g_bda_cursor++;
				continue;
			}
			if (g_stats.window_bytes.load(std::memory_order_relaxed) + (b - a) > g_bda_max ||
			    (g_resident_budget != 0 && g_device.currentAllocatedSize > g_resident_budget)) {
				return;
			}
			MapGaps(a, b);
		}
		g_bda_todo[g_bda_cursor] = g_bda_todo.back();
		g_bda_todo.pop_back();
	}
}

} // namespace

id<MTLBuffer> BdaPageTable() {
	const Guard lock(g_win_lock);
	if (g_bda_table == nullptr) CreateBdaTable();
	if (g_bda_eager && g_bda_scan) {
		g_bda_scan = false;
		BdaMapTouched();
	}
	while (!g_remap.empty()) {
		const auto [lo, hi] = g_remap.back();
		g_remap.pop_back();
		MapGaps(lo, hi);
	}
	if (g_bda_dirty) {
		g_bda_dirty = false;
		if (id<MTLBuffer> fresh = MakeBdaBuffer(); fresh != nil) {
			if (g_memlog) ML().Note(MemLog::Ev::Table, g_bda_buffer.gpuAddress, fresh.gpuAddress, 0, Tick(), DoneTick(), NowNs());
			RemoveResident(g_bda_buffer);
			g_bda_buffer = fresh;
			AddResident(fresh, ResidencyClass::Static);
			Add(g_stats.bda_table_rebuilds);
		}
	}
	g_bda_live = true;
	return g_bda_buffer;
}

id<MTLBuffer> BdaFaultBuffer() {
	if (g_bda_fault == nil) {
		g_bda_fault = [g_device newBufferWithLength:FaultBytes
		                                    options:MTLResourceStorageModeShared |
		                                            MTLResourceHazardTrackingModeUntracked];
		std::memset(g_bda_fault.contents, 0, FaultBytes);
		AddResident(g_bda_fault, ResidencyClass::Static);
	}
	return g_bda_fault;
}

uint32_t BackPointer(uint64_t address, uint64_t size) {
	if (address == 0 || size == 0 || address >= AddressLimit) return 0;
	const uint64_t hi   = size < AddressLimit - address ? address + size : AddressLimit;
	uint32_t       made = 0;
	const Guard    lock(g_win_lock);
	for (uint64_t at = Down(address, HostPage); at < hi;) {
		uint64_t base = 0, end = 0;
		if (!FindRun(at, base, end)) {
			at = NextRun(at);
			continue;
		}
		const uint64_t stop = std::min(end, hi);
		for (uint64_t slot = at >> SlotBits; slot <= (stop - 1) >> SlotBits; slot++) {
			SetBit(g_bda_used, slot);
		}
		if (HasGaps(at, stop)) {
			MapGaps(at, stop);
			made++;
			if (static uint32_t logged = 0; logged < 16) {
				logged++;
				std::fprintf(stderr,
				             "[psm] memory: guest 0x%llx+0x%llx put into the page table before a shader "
				             "reads it through a pointer\n",
				             at, stop - at);
			}
		}
		at = stop;
	}
	return made;
}

// === residency ===================================================================================

std::string ResidencyDiag() {
	static uint64_t last[int(ResidencyClass::Count)][4] {};
	std::string     out;
	for (int i = 0; i < int(ResidencyClass::Count); i++) {
		const uint64_t now[4] = {g_res_added[i].load(), g_res_removed[i].load(), g_res_commit_ns[i].load(), g_res_commits[i].load()};
		if (now[3] != last[i][3]) {
			uint64_t count = 0, bytes = 0;
			{
				const Guard lock(g_res_lock);
				if (g_sets[i] != nil) {
					count = g_sets[i].allocationCount;
					bytes = g_sets[i].allocatedSize;
				}
			}
			char buf[160];
			std::snprintf(buf, sizeof(buf), "%s%s set %llu commits %.1f ms +%llu -%llu of %llu (%.0f MiB)", out.empty() ? "residency: " : ", ",
			              i == int(ResidencyClass::Static) ? "static" : "dynamic", (unsigned long long)(now[3] - last[i][3]),
			              double(now[2] - last[i][2]) / 1e6, (unsigned long long)(now[0] - last[i][0]),
			              (unsigned long long)(now[1] - last[i][1]), (unsigned long long)count, double(bytes) / 1048576.0);
			out += buf;
		}
		for (int k = 0; k < 4; k++) last[i][k] = now[k];
	}
	return out;
}

id<MTLResidencySet> ResidencySet(ResidencyClass cls) {
	return g_sets[int(cls)];
}

void AddResident(id<MTLAllocation> allocation, ResidencyClass cls) {
	if (allocation == nil) return;
	const Guard lock(g_res_lock);
	if (g_sets[int(cls)] == nil) return;
	const void* key = (__bridge const void*)allocation;
	if (!g_resident.emplace(key, ResidentEntry {cls, allocation}).second) {
		// Back before its removal was carried out.
		std::erase_if(g_leaving, [&](const auto& e) { return e.first == allocation; });
		return;
	}
	[g_sets[int(cls)] addAllocation:allocation];
	g_set_dirty[int(cls)].store(true, std::memory_order_release);
	g_res_added[int(cls)].fetch_add(1, std::memory_order_relaxed);
	Add(g_stats.residency_count);
}

void RemoveResident(id<MTLAllocation> allocation) {
	if (allocation == nil) return;
	const Guard lock(g_res_lock);
	if (g_resident.find((__bridge const void*)allocation) == g_resident.end()) return;
	for (const auto& e: g_leaving) {
		if (e.first == allocation) return;
	}
	g_leaving.emplace_back(allocation, Tick());
}

namespace {

void CommitSets() {
	for (int i = 0; i < int(ResidencyClass::Count); i++) {
		if (!g_set_dirty[i].load(std::memory_order_acquire)) continue;
		const uint64_t start = NowNs();
		const Guard    lock(g_res_lock);
		g_set_dirty[i].store(false, std::memory_order_release);
		[g_sets[i] commit];
		Add(g_stats.residency_commits);
		Add(g_stats.residency_ns, NowNs() - start);
		g_res_commit_ns[i].fetch_add(NowNs() - start, std::memory_order_relaxed);
		g_res_commits[i].fetch_add(1, std::memory_order_relaxed);
	}
}

// What completed ticks were the last to use leaves its set, then is freed, outside every lock.
void ReleaseCompleted() {
	FlushPendingBda(); // a retired window's entries leave only after its replacement's are in
	const uint64_t       gpu_done = g_timeline.completed != nullptr ? DoneTick() : 0;
	const uint64_t       done     = MemLog::HeldDone(gpu_done, g_retire_hold); // NPS5_PSM_RETIRE_HOLD (0: the GPU's)
	std::vector<Window*> gone;
	{
		const Guard lock(g_win_lock);
		for (size_t i = 0; i < g_retired.size();) {
			if (auto* w = g_retired[i]; w->tick <= done && w->listed) {
				BdaWindow(*w, true); // only entries no newer window has replaced
				w->listed = false;
				w->tick   = Tick();
				if (g_memlog) {
					ML().SetState(w->serial, MemLog::State::Unlisted, w->tick);
					ML().Note(MemLog::Ev::Unlist, w->base, w->end, w->serial, w->tick, gpu_done, NowNs());
				}
				i++;
			} else if (w->tick <= done) {
				if (g_memlog) {
					if (ML().Freed(w->serial, Tick(), gpu_done, NowNs())) {
						static std::atomic<uint32_t> holes {0};
						if (holes.fetch_add(1, std::memory_order_relaxed) < 32) {
							std::fprintf(stderr, "[psm] memlog: HOLE window #%llu 0x%llx-0x%llx freed with the GPU at %llu\n",
							             (unsigned long long)w->serial, (unsigned long long)w->base, (unsigned long long)w->end,
							             (unsigned long long)gpu_done);
						}
					}
					ML().Note(MemLog::Ev::Free, w->base, w->end, w->serial, Tick(), gpu_done, NowNs());
				}
				gone.push_back(w);
				g_retired[i] = g_retired.back();
				g_retired.pop_back();
			} else {
				i++;
			}
		}
	}
	const uint64_t leave_done = MemLog::HeldDone(gpu_done, g_leave_hold); // NPS5_PSM_LEAVE_HOLD (0: the GPU's)
	std::vector<id<MTLAllocation>> left;
	{
		const Guard lock(g_res_lock);
		const auto  leave = [](id<MTLAllocation> a) {
            const auto it = g_resident.find((__bridge const void*)a);
            if (it == g_resident.end()) return;
            [g_sets[int(it->second.cls)] removeAllocation:a];
            g_res_removed[int(it->second.cls)].fetch_add(1, std::memory_order_relaxed);
            g_set_dirty[int(it->second.cls)].store(true, std::memory_order_release);
            g_resident.erase(it);
            g_stats.residency_count.fetch_sub(1, std::memory_order_relaxed);
		};
		for (auto* w: gone) {
			const auto share = std::move(w->share);
			if (share.use_count() == 1) leave(w->buffer); // no other window of the buffer
		}
		for (size_t i = 0; i < g_leaving.size();) {
			const bool held_kind = g_leave_kind == 0 ||
			                       (g_leave_kind == 1) == [g_leaving[i].first conformsToProtocol:@protocol(MTLTexture)];
			if (g_leaving[i].second > (held_kind ? leave_done : done)) {
				i++;
				continue;
			}
			left.push_back(g_leaving[i].first);
			if (g_memlog) {
				const bool    is_buffer = [left.back() conformsToProtocol:@protocol(MTLBuffer)];
				id<MTLBuffer> b         = is_buffer ? (id<MTLBuffer>)left.back() : nil;
				static std::atomic<uint32_t> told {0};
				if (told.fetch_add(1, std::memory_order_relaxed) < 200) {
					id<MTLResource> r = (id<MTLResource>)left.back();
					std::fprintf(stderr, "[psm] memlog: leave %s '%s' %llu bytes, removed at tick %llu, now %llu, gpu %llu\n",
					             is_buffer ? "buffer" : "texture", r.label != nil ? r.label.UTF8String : "",
					             (unsigned long long)r.allocatedSize, (unsigned long long)g_leaving[i].second,
					             (unsigned long long)Tick(), (unsigned long long)gpu_done);
				}
				ML().Note(MemLog::Ev::Leave, b != nil ? b.gpuAddress : 0, b != nil ? b.length : 0, g_leaving[i].second, Tick(), gpu_done,
				          NowNs());
			}
			leave(left.back());
			g_leaving[i] = g_leaving.back();
			g_leaving.pop_back();
		}
	}
	// The sets let go of the memory at their commit.
	if (!gone.empty() || !left.empty()) CommitSets();
	for (auto* w: gone) delete w;
}

} // namespace

void FlushPendingBda() {
	const Guard lock(g_win_lock);
	if (g_bda_pending.empty()) return;
	CommitSets();
	for (auto* w: g_bda_pending) {
		w->pending = false;
		BdaWindow(*w, false, false);
	}
	Add(g_stats.window_flushes);
	g_bda_pending.clear();
}

bool ResidencyDirty() noexcept {
	for (int i = 0; i < int(ResidencyClass::Count); i++) {
		if (g_set_dirty[i].load(std::memory_order_acquire)) return true;
	}
	return false;
}

void CommitNewResidents() {
	CommitSets();
}

void CommitResidency() {
	FlushPendingBda();
	// Every commit, not every flip: a loading screen can go seconds without one, with everything that
	// was replaced meanwhile still counted against the GPU's memory.
	ReleaseCompleted();
	// Missing pages shaders read come back as soon as the GPU has reported them.
	static uint64_t scanned_tick = 0, scanned_ns = 0;
	if (g_bda_fault != nil && g_timeline.completed != nullptr) {
		const uint64_t done = DoneTick(), now = NowNs();
		if (done != scanned_tick && now - scanned_ns > 2000000) {
			scanned_tick = done;
			scanned_ns   = now;
			ScanBdaFaults();
		}
	}
	FlushPendingBda(); // windows the scan just made are in the table before this commit's work runs
	CommitSets();
}

// === frames and statistics ========================================================================

namespace {

void ScanBdaFaults() {
	if (g_bda_fault == nil) return;
	const uint64_t scan_start = NowNs();
	struct Lap {
		uint64_t start;
		~Lap() {
			CountResolve(ResolveCount::BdaScans);
			CountResolve(ResolveCount::BdaScanNs, NowNs() - start);
		}
	} lap {scan_start};
	auto*                                      words = static_cast<uint32_t*>(g_bda_fault.contents);
	static const bool wide = BdaScan::ParseWide(std::getenv("NPS5_PSM_BDA_SCAN_WIDE")); // (psm_bdascan.h, off)
	static std::vector<std::pair<uint64_t, uint64_t>> merged; // wide: the runs' word ranges, of map generation merged_gen
	static uint64_t                                   merged_gen = 0;
	std::vector<std::pair<uint64_t, uint64_t>> runs;
	{
		const Guard lock(g_runs_lock);
		if (!wide) {
			runs.assign(g_runs.begin(), g_runs.end());
		} else if (const auto gen = g_map_generation.load(std::memory_order_acquire); gen != merged_gen) {
			BdaScan::MergeWordRanges(g_runs, HostPageBits + 5, merged);
			merged_gen = gen;
		}
	}
	uint64_t last_word = UINT64_MAX;
	static const uint64_t  window_bytes = DmaPrefaultExtent::ParseBytes(std::getenv("KYTY_BDA_FAULT_NEIGHBOURS_KB"));
	static Heaps::FirstTouches firsts, minute;
	static uint64_t            minute_ns = 0;
	std::vector<Heaps::Pf::Window> windows;
	const auto visit = [&](uint64_t word) {
			if (word == last_word) return;
			last_word           = word;
			const uint32_t bits = __atomic_exchange_n(&words[word], 0u, __ATOMIC_RELAXED);
			for (uint32_t b = 0; b < 32; b++) {
				if ((bits >> b & 1u) == 0) continue;
				Add(g_stats.bda_faults);
				const Guard lock(g_win_lock);
				uint64_t       size    = 1;
				const uint64_t address = ((word << 5u) + b) << HostPageBits;
				{
					const uint64_t frames = firsts.frames;
					firsts.Note(g_frame);
					minute.Note(g_frame);
					if (firsts.frames != frames) Add(g_stats.bda_fault_frames);
				}
				if (window_bytes != 0) {
					if (const auto w = Heaps::FaultWindow(address, window_bytes, uint64_t {1} << HostPageBits); w.size != 0) {
						windows.push_back(w);
					}
				}
				SetBit(g_bda_used, address >> SlotBits);
				if (static uint32_t logged = 0; logged < 32) {
					logged++;
					std::fprintf(stderr,
					             "[psm] memory: a shader pointer met missing guest page 0x%llx (read "
					             "as 0, resident from now on)\n",
					             address);
				}
				if (FindWindow(address, size) == nullptr) {
					Add(g_stats.bda_faults_unmapped);
				}
			}
	};
	if (wide) {
		for (const auto& [first, last]: merged) {
			BdaScan::EachSetWord(true, words, first, last, visit);
		}
	} else {
		for (const auto& [lo, hi]: runs) {
			BdaScan::EachSetWord(false, words, lo >> (HostPageBits + 5), (hi - 1) >> (HostPageBits + 5), visit);
		}
	}
	// A page met missing brings the pages around it: what is read through pointers is first touched a few pages at a time.
	for (const auto& w: windows) {
		const uint32_t made = BackPointer(w.start, w.size);
		if (made != 0) Add(g_stats.bda_window_pages, made);
	}
	// What the next play must be able to say: how often a kernel read zeros for a page nobody had put into the table.
	if (const uint64_t now = NowNs(); minute_ns == 0) {
		minute_ns = now;
	} else if (now - minute_ns >= 60'000'000'000ull) {
		if (minute.pages != 0 || firsts.pages != 0) {
			std::fprintf(stderr,
			             "[psm] memory: first touches in the last %.0f s: %llu pages in %llu frames (since the start: %llu in "
			             "%llu); windows made resident around them %llu\n",
			             double(now - minute_ns) * 1e-9, static_cast<unsigned long long>(minute.pages),
			             static_cast<unsigned long long>(minute.frames), static_cast<unsigned long long>(firsts.pages),
			             static_cast<unsigned long long>(firsts.frames),
			             static_cast<unsigned long long>(g_stats.bda_window_pages.load(std::memory_order_relaxed)));
		}
		minute    = {};
		minute_ns = now;
	}
}

} // namespace

void DumpMemLog(uint64_t tick) {
	if (!g_memlog) return;
	for (const auto& line: ML().Dump(tick, DoneTick(), Tick(), 96)) std::fprintf(stderr, "[psm] %s\n", line.c_str());
	std::fflush(stderr);
}

uint64_t MemLogHoles() {
	return g_memlog ? ML().Holes() : 0;
}

void FrameEnd() {
	PtrCap::OnFlip(); // NPS5_PSM_PTRCAP: no-op unless the word is set
	DispCap::OnFlip(); // NPS5_PSM_DISPCAP: likewise
	g_flip.fetch_add(1, std::memory_order_relaxed);
	{
		const Guard lock(g_win_lock);
		g_frame++;
		g_bda_scan = true;
		EvictIdle();
		PremapStep();
	}
	ReleaseCompleted();
	ScanBdaFaults();
	PremapMaybeSave();
	InflightFlip();
}

// NPS5_PSM_CENSUS (psm_texture.mm): the game memory the GPU can reach (mapped ranges), how much of it has pages (touched by anyone,
// CPU or GPU) or is compressed, the same for the part under windows, the windows by last use, and our own upload buffers.
int FormatCensus(char* out, int size) {
	std::vector<std::pair<uint64_t, uint64_t>> runs, wins;
	uint64_t win_age[3] {}, win_count[3] {}; // used in 16 flips, 16-119, 120+
	uint64_t retired = 0;
	{
		const Guard lock(g_runs_lock);
		runs.assign(g_runs.begin(), g_runs.end());
	}
	{
		const Guard lock(g_win_lock);
		for (const auto& [base, w]: g_windows) {
			wins.emplace_back(w->base, w->end);
			const uint64_t age = g_frame - w->used;
			const int      i   = age < 16 ? 0 : age < 120 ? 1 : 2;
			win_age[i] += w->end - w->base;
			win_count[i]++;
		}
		for (const auto* w: g_retired) retired += w->end - w->base;
	}
	const auto count = [](const std::vector<std::pair<uint64_t, uint64_t>>& list, uint64_t& present, uint64_t& out_pages) {
		static std::vector<int> disp;
		uint64_t                total = 0;
		for (const auto& [lo, hi]: list) {
			total += hi - lo;
			for (uint64_t at = lo & ~(HostPage - 1); at < hi;) {
				const uint64_t      stop  = std::min(hi, at + (uint64_t {64} << 20u));
				mach_vm_size_t      pages = (stop - at + HostPage - 1) / HostPage;
				disp.assign(pages, 0);
				if (mach_vm_page_range_query(mach_task_self(), mach_vm_address_t(Guest::Ptr<void>(at)), pages * HostPage,
				                             reinterpret_cast<mach_vm_address_t>(disp.data()), &pages) == KERN_SUCCESS) {
					for (mach_vm_size_t i = 0; i < pages; i++) {
						present   += (disp[i] & VM_PAGE_QUERY_PAGE_PRESENT) != 0 ? 1 : 0;
						out_pages += (disp[i] & VM_PAGE_QUERY_PAGE_PAGED_OUT) != 0 ? 1 : 0;
					}
				}
				at = stop;
			}
		}
		return total;
	};
	uint64_t       run_present = 0, run_out = 0, win_present = 0, win_out = 0;
	const uint64_t run_bytes = count(runs, run_present, run_out);
	const uint64_t win_bytes = count(wins, win_present, win_out);
	uint64_t       ring_free = 0, ring_busy = 0;
	for (const auto& c: g_free) ring_free += c.size;
	for (const auto& c: g_busy) ring_busy += c.size;
	const double mb = 1048576.0, page = double(HostPage) / mb;
	return std::snprintf(out, size_t(size),
	                     "game memory mapped for the GPU %.0f MB in %zu ranges: pages present %.0f MB, compressed %.0f MB | under windows %.0f MB in %zu: "
	                     "present %.0f compressed %.0f; windows used in 16 flips %llu (%.0f MB) 16-119 %llu (%.0f) 120+ %llu (%.0f) leaving %.0f MB | "
	                     "upload ring free %.0f busy %.0f open %.0f MB | residents %zu",
	                     double(run_bytes) / mb, runs.size(), double(run_present) * page, double(run_out) * page, double(win_bytes) / mb, wins.size(),
	                     double(win_present) * page, double(win_out) * page, (unsigned long long)win_count[0], double(win_age[0]) / mb,
	                     (unsigned long long)win_count[1], double(win_age[1]) / mb, (unsigned long long)win_count[2], double(win_age[2]) / mb,
	                     double(retired) / mb, double(ring_free) / mb, double(ring_busy) / mb, double(g_chunk.size) / mb, g_resident.size());
}

AllocSnapshot GetAllocSnapshot() noexcept {
	AllocSnapshot s;
	s.mapped_bytes = g_mapped_bytes.load(std::memory_order_relaxed);
	{
		const Guard lock(g_runs_lock);
		s.mapped_ranges = g_runs.size();
	}
	{
		const Guard lock(g_win_lock);
		for (const auto& [base, w]: g_windows) {
			s.windows_count++;
			s.windows_bytes += w->end - w->base;
		}
		for (const auto* w: g_retired) {
			s.windows_count++;
			s.windows_bytes += w->end - w->base;
		}
		if (g_bda_buffer != nil) {
			s.bda_count++;
			s.bda_bytes += g_bda_buffer.allocatedSize;
		}
		if (g_bda_fault != nil) {
			s.bda_count++;
			s.bda_bytes += g_bda_fault.allocatedSize;
		}
		if (g_null != nil) {
			s.bda_count++;
			s.bda_bytes += g_null.allocatedSize;
		}
	}
	for (const auto& c: g_free) {
		s.upload_ring_count++;
		s.upload_ring_bytes += c.size;
	}
	for (const auto& c: g_busy) {
		s.upload_ring_count++;
		s.upload_ring_bytes += c.size;
	}
	if (g_chunk.buffer != nil) {
		s.upload_ring_count++;
		s.upload_ring_bytes += g_chunk.size;
	}
	if (g_device != nil) {
		s.device_bytes = g_device.currentAllocatedSize;
	}
	return s;
}

Stats GetStats() noexcept {
	Stats s;
#define PSM_COPY(name) s.name = g_stats.name.load(std::memory_order_relaxed)
	PSM_COPY(resolves);
	PSM_COPY(resolve_fast);
	PSM_COPY(quick_hits);
	PSM_COPY(quick_void_global);
	PSM_COPY(quick_void_window);
	PSM_COPY(quick_flip);
	PSM_COPY(quick_empty);
	PSM_COPY(quick_other);
	PSM_COPY(quick_shadow);
	PSM_COPY(quick_wrong);
	PSM_COPY(versions_read_flags);
	for (size_t i = 0; i < size_t(ResolveCount::Count); i++) s.resolve_counts[i] = g_resolve_counts[i].load(std::memory_order_relaxed);
	s.resolve_fast += s.quick_hits;
	PSM_COPY(resolve_failed);
	PSM_COPY(clamped);
	PSM_COPY(windows);
	PSM_COPY(window_bytes);
	PSM_COPY(windows_made);
	PSM_COPY(windows_retired);
	PSM_COPY(window_ns);
	PSM_COPY(window_merges);
	PSM_COPY(window_flushes);
	PSM_COPY(premap_bytes);
	PSM_COPY(premap_pieces);
	PSM_COPY(alias_ranges);
	PSM_COPY(windows_evicted);
	PSM_COPY(windows_cut);
	PSM_COPY(retired_peak);
	PSM_COPY(window_waits);
	PSM_COPY(windows_unordered);
	PSM_COPY(any_marks);
	PSM_COPY(blind_queries);
	PSM_COPY(residency_commits);
	PSM_COPY(residency_ns);
	PSM_COPY(residency_count);
	PSM_COPY(uploads);
	PSM_COPY(upload_bytes);
	PSM_COPY(upload_chunks);
	PSM_COPY(faults);
	PSM_COPY(fault_pages);
	PSM_COPY(watch_calls);
	PSM_COPY(watch_pages);
	PSM_COPY(cpu_notes);
	for (int i = 0; i < 2; i++) {
		PSM_COPY(fault_why[i]);
		PSM_COPY(arm_why[i]);
	}
	PSM_COPY(fault_again);
	PSM_COPY(fault_ranges);
	PSM_COPY(fault_ns);
	PSM_COPY(arm_ns);
	PSM_COPY(arm_failed);
	PSM_COPY(checks);
	PSM_COPY(check_pages);
	PSM_COPY(stamp_checks);
	PSM_COPY(gpu_marks);
	PSM_COPY(pending_scans);
	PSM_COPY(pending_scanned);
	PSM_COPY(pending_wrong);
	PSM_COPY(readback_waits);
	PSM_COPY(bda_pages);
	PSM_COPY(bda_faults);
	PSM_COPY(bda_faults_unmapped);
	PSM_COPY(bda_fault_frames);
	PSM_COPY(bda_window_pages);
	PSM_COPY(bda_table_rebuilds);
#undef PSM_COPY
	s.mapped_bytes = g_mapped_bytes.load(std::memory_order_relaxed);
	{
		const Guard lock(g_runs_lock);
		s.mapped_ranges = g_runs.size();
	}
	{
		const Guard lock(g_win_lock);
		for (const auto& [base, w]: g_windows) {
			if (w->used > g_frame || g_frame - w->used < 120) s.used_bytes += w->end - w->base;
		}
		for (const auto* w: g_retired) s.retired_bytes += w->end - w->base;
	}
	const Guard lock(g_res_lock);
	for (auto set: g_sets) s.resident_bytes += set.allocatedSize;
	s.device_bytes = g_device.currentAllocatedSize;
	s.device_limit = g_gpu_limit;
	return s;
}

int FormatStats(char* out, int size, uint32_t frames) {
	static Stats last;
	const Stats  now = GetStats();
	const double n   = frames != 0 ? frames : 1;
	const auto   per = [&](uint64_t a, uint64_t b) { return double(a - b) / n; };
	const int    len = std::snprintf(
        out, size_t(size),
        "mem mapped %lluMB/%llu win %llu/%lluMB (+%llu -%llu %.1fms merged %llu cut %llu waits %llu unordered %llu alias_ranges %llu) resolve %.0f/f (fast %.0f fail %.1f "
        "clamp %.1f) up %.0f/f %.2fMB/f res %llu commits %.2f/f %.3fms/f faults %.1f/f watch %.1f/f "
        "gpuw %.0f/f bda %lluMB f%llu | device %llu/%lluMB resident %lluMB used %lluMB retiring %lluMB (peak %lluMB) evicted %llu | ptr stores %.1f/f blind reads %.0f/f | write scans %.0f/f of %.0f wrong %llu",
        static_cast<unsigned long long>(now.mapped_bytes >> 20u),
        static_cast<unsigned long long>(now.mapped_ranges),
        static_cast<unsigned long long>(now.windows),
        static_cast<unsigned long long>(now.window_bytes >> 20u),
        static_cast<unsigned long long>(now.windows_made - last.windows_made),
        static_cast<unsigned long long>(now.windows_retired - last.windows_retired),
        double(now.window_ns - last.window_ns) * 1e-6,
        static_cast<unsigned long long>(now.window_merges - last.window_merges),
        static_cast<unsigned long long>(now.windows_cut - last.windows_cut),
        static_cast<unsigned long long>(now.window_waits - last.window_waits),
        static_cast<unsigned long long>(now.windows_unordered - last.windows_unordered),
        static_cast<unsigned long long>(now.alias_ranges), per(now.resolves, last.resolves),
        per(now.resolve_fast, last.resolve_fast), per(now.resolve_failed, last.resolve_failed),
        per(now.clamped, last.clamped), per(now.uploads, last.uploads),
        per(now.upload_bytes, last.upload_bytes) / 1048576.0,
        static_cast<unsigned long long>(now.residency_count),
        per(now.residency_commits, last.residency_commits),
        per(now.residency_ns, last.residency_ns) * 1e-6, per(now.faults, last.faults),
        per(now.watch_calls, last.watch_calls), per(now.gpu_marks, last.gpu_marks),
        static_cast<unsigned long long>(now.bda_pages >> 6u),
        static_cast<unsigned long long>(now.bda_faults - last.bda_faults),
        static_cast<unsigned long long>(now.device_bytes >> 20u),
        static_cast<unsigned long long>(now.device_limit >> 20u),
        static_cast<unsigned long long>(now.resident_bytes >> 20u),
        static_cast<unsigned long long>(now.used_bytes >> 20u),
        static_cast<unsigned long long>(now.retired_bytes >> 20u),
        static_cast<unsigned long long>(now.retired_peak >> 20u),
        static_cast<unsigned long long>(now.windows_evicted - last.windows_evicted),
        per(now.any_marks, last.any_marks), per(now.blind_queries, last.blind_queries),
        per(now.pending_scans, last.pending_scans),
        double(now.pending_scanned - last.pending_scanned) /
            double(std::max<uint64_t>(now.pending_scans - last.pending_scans, 1)),
        static_cast<unsigned long long>(now.pending_wrong));
	int more = 0;
	if (len >= 0 && len < size && (g_quick_resolve.load(std::memory_order_relaxed) || g_resolve_windowed.load(std::memory_order_relaxed) != 0 ||
	                                   now.resolve_counts[size_t(ResolveCount::Notes)] != 0)) {
		more = std::snprintf(out + len, size_t(size - len),
		                     " | quick %s %.0f/f (void global %.1f window %.1f flip %.1f empty %.1f other %.1f) shadow %.0f/f wrong %llu "
		                     "vread %.0f/f",
		                     g_resolve_windowed.load(std::memory_order_relaxed) != 0 ? "windowed" : "global",
		                     per(now.quick_hits, last.quick_hits), per(now.quick_void_global, last.quick_void_global),
		                     per(now.quick_void_window, last.quick_void_window), per(now.quick_flip, last.quick_flip),
		                     per(now.quick_empty, last.quick_empty), per(now.quick_other, last.quick_other),
		                     per(now.quick_shadow, last.quick_shadow), static_cast<unsigned long long>(now.quick_wrong),
		                     per(now.versions_read_flags, last.versions_read_flags));
		if (more < 0) more = 0;
		const auto c = [&](ResolveCount k) { return per(now.resolve_counts[size_t(k)], last.resolve_counts[size_t(k)]); };
		if (more >= 0 && len + more < size) {
			const int extra = std::snprintf(
			    out + len + more, size_t(size - len - more),
			    " | notes %.0f/f once %d (repeats %.0f resets %.0f shadow %.0f wrong %llu) laps lookup %.3f notes %.3f (mark %.3f surfaces %.3f) ms/f | bda scan %.1f/f %.3f ms/f",
			    c(ResolveCount::Notes), g_note_once.load(std::memory_order_relaxed), c(ResolveCount::NoteRepeats),
			    c(ResolveCount::NoteResets), c(ResolveCount::NoteShadow),
			    static_cast<unsigned long long>(now.resolve_counts[size_t(ResolveCount::NoteWrong)]),
			    c(ResolveCount::LookupNs) * 1e-6, c(ResolveCount::NotesNs) * 1e-6, c(ResolveCount::MarkNs) * 1e-6,
			    c(ResolveCount::SurfacesNs) * 1e-6, c(ResolveCount::BdaScans), c(ResolveCount::BdaScanNs) * 1e-6);
			if (extra > 0) more += extra;
		}
	}
	last = now;
	return std::min(len + more, size > 0 ? size - 1 : 0);
}

int FormatWatchStats(char* out, int size, uint32_t frames) {
	static Stats last;
	const Stats  now = GetStats();
	const double n   = frames != 0 ? frames : 1;
	const auto   per = [&](uint64_t a, uint64_t b) { return double(a - b) / n; };
	const int    len = std::snprintf(
        out, size_t(size),
        "mode %u | faults texture %.1f/f target %.1f/f (again %.1f/f, whole ranges %.1f/f) pages %.1f/f "
	    "%.1f us/f | arms texture %.1f/f target %.1f/f pages %.1f/f %.1f us/f failed %llu | host writes %.1f/f | "
        "checks %.0f/f counters %.0f/f stamps %.0f/f",
        g_watch_mode.load(std::memory_order_relaxed), per(now.fault_why[0], last.fault_why[0]),
        per(now.fault_why[1], last.fault_why[1]), per(now.fault_again, last.fault_again),
        per(now.fault_ranges, last.fault_ranges), per(now.fault_pages, last.fault_pages),
        per(now.fault_ns, last.fault_ns) * 1e-3, per(now.arm_why[0], last.arm_why[0]),
        per(now.arm_why[1], last.arm_why[1]), per(now.watch_pages, last.watch_pages),
        per(now.arm_ns, last.arm_ns) * 1e-3,
        static_cast<unsigned long long>(now.arm_failed - last.arm_failed),
        per(now.cpu_notes, last.cpu_notes), per(now.checks, last.checks),
        per(now.check_pages, last.check_pages), per(now.stamp_checks, last.stamp_checks));
	last = now;
	return std::min(len, size > 0 ? size - 1 : 0);
}

} // namespace Libs::Graphics::Psm::Memory
