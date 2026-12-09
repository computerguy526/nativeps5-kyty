#ifndef KYTY_GRAPHICS_HOST_GPU_RENDERER_CACHE_HOSTOVERWRITEDISCARD_H_
#define KYTY_GRAPHICS_HOST_GPU_RENDERER_CACHE_HOSTOVERWRITEDISCARD_H_

#include "graphics/host_gpu/memoryTracker.h"
#include "graphics/host_gpu/rangeSet.h"

#include <cstdint>

// nps5 host overwrite discard (KytyGpuApi.discard_memory, ABI 1.9; the host calls it, nothing else
// does).
//
// A host thread is about to overwrite every byte of a guest range with data that does not depend
// on the old contents (a file read into guest memory: the runtime's APR worker). Today each
// GPU-written tracker page of the range costs a write fault whose flush downloads the page's
// GPU-written bytes and waits for the whole GPU backlog (a drain), only for the read to overwrite
// them. With discard_memory the whole tracker pages inside the range are handed to the CPU without
// a download: their GPU-dirty bits and GPU-modified byte ranges are dropped and they become
// CPU-dirty (writable now, uploaded at their next GPU use). A page the range covers only partly
// keeps the fault path (its other bytes may hold GPU data the guest still reads).
// Header only; tests/HostOverwriteDiscardTests.cpp.

namespace Libs::Graphics::HostOverwriteDiscard {

// Pure: the whole pages [first, end) inside [vaddr, vaddr + size). Empty (first == end) when the
// range holds no whole page, is empty, overflows, or page_size is not a power of two.
struct Span {
	uint64_t               first = 0;
	uint64_t               end   = 0;
	[[nodiscard]] bool     Empty() const noexcept { return first >= end; }
	[[nodiscard]] uint64_t Bytes() const noexcept { return Empty() ? 0 : end - first; }
};
[[nodiscard]] inline Span WholePages(uint64_t vaddr, uint64_t size, uint64_t page_size) noexcept {
	if (size == 0 || page_size == 0 || (page_size & (page_size - 1)) != 0 ||
	    size > UINT64_MAX - vaddr || vaddr > UINT64_MAX - (page_size - 1)) {
		return {};
	}
	const auto first = (vaddr + page_size - 1) & ~(page_size - 1);
	const auto end   = (vaddr + size) & ~(page_size - 1);
	return first < end ? Span {first, end} : Span {};
}

// The tracker half of the discard, for a whole-page range: every GPU-dirty run of it is reported
// to on_dropped(address, bytes) (under the tracker region lock, before its bit clears), its bytes
// leave gpu_modified_ranges, and the range becomes CPU-dirty. Returns the GPU-dirty bytes dropped.
// BufferCache calls it on the GPU thread (the only thread that sets GPU-dirty bits), after pending
// publications over the range have landed.
template <typename OnDropped>
uint64_t DropGpuPages(MemoryTracker& tracker, RangeSet& gpu_modified_ranges, uint64_t vaddr,
                      uint64_t size, OnDropped&& on_dropped) {
	uint64_t dropped = 0;
	tracker.ForEachDownloadRange<true>(vaddr, size,
	                                   [&](uint64_t address, uint64_t bytes) noexcept {
		                                   on_dropped(address, bytes);
		                                   gpu_modified_ranges.Subtract(address, bytes);
		                                   dropped += bytes;
	                                   });
	tracker.MarkRegionAsCpuModified(vaddr, size);
	return dropped;
}

} // namespace Libs::Graphics::HostOverwriteDiscard

#endif /* KYTY_GRAPHICS_HOST_GPU_RENDERER_CACHE_HOSTOVERWRITEDISCARD_H_ */
