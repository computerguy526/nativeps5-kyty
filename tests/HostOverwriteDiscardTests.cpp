// nps5 host overwrite discard (KytyGpuApi.discard_memory, hostOverwriteDiscard.h).
//
// A host thread overwrites a whole guest range (a file read into guest memory). Before, every
// GPU-written tracker page of it took a write fault whose flush downloaded the GPU's bytes and
// waited for the GPU backlog, only to have the read overwrite them. The discard hands the whole
// pages of the range to the CPU without a download. CPU-only, no Vulkan; runs on 16 KiB-page hosts
// (guest protection is a recording stub). Synthetic pages only.
//  - the whole-page span of a range (edges partly covered are left out, overflow, empty);
//  - the tracker half as BufferCache runs it (InvalidateRegion -> DropGpuPages): one flush for the
//    range, exactly its GPU-dirty pages dropped (bits and GPU-modified byte ranges), the pages
//    CPU-dirty and opened read-write, the edge pages untouched (still GPU-dirty, not opened);
//  - CPU-clean watched pages take no flush and become CPU-dirty;
//  - after the discard the next GPU use uploads the pages and a new GPU writer takes them again.

#include "common/virtualMemory.h"
#include "graphics/host_gpu/memoryTracker.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/cache/hostOverwriteDiscard.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <tuple>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

namespace {

using Libs::Graphics::MemoryTracker;
using Libs::Graphics::PageManager;
using Libs::Graphics::RangeSet;
using Libs::Graphics::TRACKER_PAGE_SIZE;
namespace Discard = Libs::Graphics::HostOverwriteDiscard;
using Mode = Common::VirtualMemory::Mode;

int g_checks = 0;
void Check(bool value, const char* text) {
	g_checks++;
	if (!value) {
		std::fprintf(stderr, "HostOverwriteDiscardTests: failed: %s\n", text);
		std::abort();
	}
}

std::mutex                                     g_protect_mutex;
std::vector<std::tuple<uint64_t, uint64_t, Mode>> g_protect_calls;

void ClearProtectCalls() {
	std::lock_guard lock(g_protect_mutex);
	g_protect_calls.clear();
}
// The last protection recorded for the host page holding `address` (true when there is one).
bool LastProtection(uint64_t address, Mode* mode) {
	std::lock_guard lock(g_protect_mutex);
	for (auto it = g_protect_calls.rbegin(); it != g_protect_calls.rend(); ++it) {
		const auto [at, size, m] = *it;
		if (at <= address && address < at + size) {
			*mode = m;
			return true;
		}
	}
	return false;
}

struct Harness {
	Harness(): tracker(page_manager, false, MemoryTracker::FaultPolicy {}) {}
	PageManager   page_manager;
	MemoryTracker tracker;
};

// Inside the tracker's guest address space, aligned to the host page.
uint8_t* AllocateGuest(uint64_t size) {
	constexpr uintptr_t first_base = 0x0000000200080000ull;
	constexpr uintptr_t stride     = 0x0000000100000000ull;
	for (uintptr_t attempt = 0; attempt < 256; attempt++) {
		auto* wanted = reinterpret_cast<void*>(first_base + attempt * stride);
		void* raw    = ::mmap(wanted, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		if (raw == wanted) {
			return static_cast<uint8_t*>(raw);
		}
		if (raw != MAP_FAILED) {
			::munmap(raw, size);
		}
	}
	Check(false, "no free guest address found");
	return nullptr;
}

// A written upload: the range becomes GPU-dirty (BufferCache after a shader write).
void GpuWrite(MemoryTracker& tracker, uint64_t address, uint64_t size) {
	tracker.ForEachUploadRange(
	    address, size, true, [](uint64_t, uint64_t) noexcept {}, []() noexcept {});
}
// A read-only upload: CPU-dirty pages are collected (bytes returned) and become clean + watched.
uint64_t ReadUpload(MemoryTracker& tracker, uint64_t address, uint64_t size) {
	uint64_t bytes = 0;
	tracker.ForEachUploadRange(
	    address, size, false, [&](uint64_t, uint64_t n) noexcept { bytes += n; }, []() noexcept {});
	return bytes;
}

// Back to CPU ownership before UntrackMemory (it refuses GPU-dirty pages), as a readback would.
void ReleaseGpu(MemoryTracker& tracker, uint64_t address, uint64_t size) {
	tracker.UnmarkRegionAsGpuModified(address, size);
	tracker.MarkRegionAsCpuModified(address, size);
}

// BufferCache::DiscardForHostOverwrite, tracker half (the GPU-thread trip is the flush call).
struct DiscardResult {
	uint32_t flushes = 0;
	uint64_t dropped = 0;
	uint64_t reported = 0;
};
DiscardResult RunDiscard(MemoryTracker& tracker, RangeSet& gpu_ranges, uint64_t vaddr, uint64_t size) {
	DiscardResult result;
	tracker.InvalidateRegion(vaddr, size, [&] {
		result.flushes++;
		result.dropped += Discard::DropGpuPages(tracker, gpu_ranges, vaddr, size,
		                                        [&](uint64_t, uint64_t bytes) noexcept { result.reported += bytes; });
	});
	return result;
}

void TestWholePages() {
	constexpr uint64_t Page = 0x1000;
	const auto         same = Discard::WholePages(0x7f00010000ull, 0x10000, Page);
	Check(same.first == 0x7f00010000ull && same.end == 0x7f00020000ull && same.Bytes() == 0x10000,
	      "aligned range is its own span");
	const auto inner = Discard::WholePages(0x7f00010010ull, 0x3000, Page);
	Check(inner.first == 0x7f00011000ull && inner.end == 0x7f00013000ull,
	      "partly covered edge pages are left out");
	Check(Discard::WholePages(0x7f00010010ull, 0x1ff0, Page).Bytes() == 0x1000 &&
	          Discard::WholePages(0x7f00010000ull, 0x1fff, Page).Bytes() == 0x1000,
	      "one whole page between two partial ones / before a partial one");
	Check(Discard::WholePages(0x7f00010010ull, 0xff0, Page).Empty() &&
	          Discard::WholePages(0x7f00010800ull, 0x1000, Page).Empty() &&
	          Discard::WholePages(0x7f00010000ull, 0xfff, Page).Empty(),
	      "no whole page inside");
	Check(Discard::WholePages(0x200000ull, 0, Page).Empty() &&
	          Discard::WholePages(UINT64_MAX - 8, 64, Page).Empty() &&
	          Discard::WholePages(UINT64_MAX - 0x1800, 0x1000, Page).Empty() &&
	          Discard::WholePages(0x200000ull, 0x1000, 0).Empty() &&
	          Discard::WholePages(0x200000ull, 0x1000, 0x1800).Empty() &&
	          Discard::WholePages(0x200000ull, 0, Page).Bytes() == 0,
	      "empty spans (size 0, overflow, bad page size)");
}

void TestDropsExactlyTheWholeGpuPages() {
	Harness    harness;
	auto&      tracker = harness.tracker;
	const auto page    = TRACKER_PAGE_SIZE;
	const auto host    = static_cast<uint64_t>(::sysconf(_SC_PAGESIZE));
	const auto per     = std::max<uint64_t>(host / page, 1); // tracker pages per host page
	const auto pages   = per * 4;                            // four host pages
	const auto size    = page * pages;
	auto*      memory  = AllocateGuest(size);
	const auto address = reinterpret_cast<uint64_t>(memory);

	GpuWrite(tracker, address, size);
	RangeSet gpu_ranges;
	gpu_ranges.Add(address, size);
	Check(tracker.IsRegionGpuModified(address, size), "setup: range GPU-dirty");

	// The host's read covers host pages 1 and 2 whole and the last tracker page of host page 0 and
	// the first of host page 3 in part.
	const auto read_at   = address + per * page - 0x10;
	const auto read_size = 2 * per * page + 0x20;
	const auto span      = Discard::WholePages(read_at, read_size, page);
	Check(span.first == address + per * page && span.end == address + 3 * per * page,
	      "span = host pages 1 and 2");
	ClearProtectCalls();
	const auto result = RunDiscard(tracker, gpu_ranges, span.first, span.Bytes());
	Check(result.flushes == 1, "one GPU-thread trip for the whole range");
	Check(result.dropped == span.Bytes() && result.reported == span.Bytes(),
	      "every GPU-dirty byte of the span dropped and reported");
	Check(!tracker.IsRegionGpuModified(span.first, span.Bytes()) &&
	          tracker.IsRegionCpuModified(span.first, span.Bytes()),
	      "span pages are CPU-dirty, no longer GPU-dirty");
	Check(tracker.IsRegionGpuModified(address, per * page) &&
	          tracker.IsRegionGpuModified(span.end, per * page) &&
	          !tracker.IsRegionCpuModified(address, per * page) &&
	          !tracker.IsRegionCpuModified(span.end, per * page),
	      "the partly covered edge pages keep their GPU data (fault path)");
	Check(!gpu_ranges.Intersects(span.first, span.Bytes()) &&
	          gpu_ranges.Contains(address, per * page) && gpu_ranges.Contains(span.end, per * page),
	      "GPU-modified byte ranges: exactly the span left");
	Mode mode = Mode::NoAccess;
	Check(LastProtection(span.first, &mode) && mode == Mode::ReadWrite &&
	          LastProtection(span.end - 1, &mode) && mode == Mode::ReadWrite,
	      "span host pages opened read-write");
	Check(!LastProtection(address, &mode) && !LastProtection(span.end, &mode),
	      "no protection change on the edge host pages");

	// A second discard of the same span finds nothing GPU-dirty: no trip, nothing dropped.
	const auto again = RunDiscard(tracker, gpu_ranges, span.first, span.Bytes());
	Check(again.flushes == 0 && again.dropped == 0, "repeat discard is free");

	// The next GPU use uploads the discarded pages (the host's new bytes), and a new GPU writer
	// takes them again: ownership is not stuck.
	Check(ReadUpload(tracker, span.first, span.Bytes()) == span.Bytes(),
	      "the discarded pages are uploaded at their next GPU use");
	GpuWrite(tracker, span.first, span.Bytes());
	Check(tracker.IsRegionGpuModified(span.first, span.Bytes()), "a new GPU writer owns the pages");

	ReleaseGpu(tracker, address, size);
	tracker.UntrackMemory(address, size);
	::munmap(memory, size);
}

void TestCleanPagesTakeNoTrip() {
	Harness    harness;
	auto&      tracker = harness.tracker;
	const auto page    = TRACKER_PAGE_SIZE;
	const auto size    = page * 16;
	auto*      memory  = AllocateGuest(size);
	const auto address = reinterpret_cast<uint64_t>(memory);

	(void)ReadUpload(tracker, address, size); // clean, write-watched
	Check(!tracker.IsRegionCpuModified(address, size) && !tracker.IsRegionGpuModified(address, size),
	      "setup: clean pages");
	RangeSet   gpu_ranges;
	const auto result = RunDiscard(tracker, gpu_ranges, address, size);
	Check(result.flushes == 0 && result.dropped == 0, "clean pages: no GPU-thread trip");
	Check(tracker.IsRegionCpuModified(address, size), "clean pages became CPU-dirty");
	Check(gpu_ranges.Empty(), "no GPU ranges invented");

	// Mixed: one GPU-dirty page among clean ones costs one trip and drops one page.
	(void)ReadUpload(tracker, address, size);
	GpuWrite(tracker, address + 5 * page, page);
	gpu_ranges.Add(address + 5 * page + 0x100, 0x200); // exact dirty bytes inside the page
	const auto mixed = RunDiscard(tracker, gpu_ranges, address, size);
	Check(mixed.flushes == 1 && mixed.dropped == page && gpu_ranges.Empty(),
	      "mixed range: one trip, the one GPU page dropped with its exact byte range");
	Check(tracker.IsRegionCpuModified(address, size) && !tracker.IsRegionGpuModified(address, size),
	      "mixed range: all CPU-dirty");

	tracker.UntrackMemory(address, size);
	::munmap(memory, size);
}

} // namespace

namespace Libs::LibKernel::Memory {

// The tests run as the host process that owns guest memory; protection calls are recorded.
bool HostedActive() noexcept {
	return true;
}

bool ProtectGuestHostMemory(uint64_t vaddr, uint64_t size, Common::VirtualMemory::Mode mode) {
	std::lock_guard lock(g_protect_mutex);
	g_protect_calls.emplace_back(vaddr, size, mode);
	return true;
}

} // namespace Libs::LibKernel::Memory

int main() {
	TestWholePages();
	TestDropsExactlyTheWholeGpuPages();
	TestCleanPagesTakeNoTrip();
	std::printf("HostOverwriteDiscardTests: all cases passed (%d checks)\n", g_checks);
	return 0;
}
