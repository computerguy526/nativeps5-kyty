#ifndef EMULATOR_SRC_KERNEL_GUESTREADNOFAULT_H_
#define EMULATOR_SRC_KERNEL_GUESTREADNOFAULT_H_

#include "kernel/hostedRanges.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif

// nps5 ryP1 (KYTY_UNMAP_SAFE_READS, graphics/host_gpu/renderer/cache/unmapDrainDecision.h): a copy of
// guest bytes on a Kyty thread that never faults. A buffer upload (BufferCache::UploadCopies ->
// LibKernel::Memory::GuestReadCopy) reads the guest view for bytes the host has not registered, or
// registered without an alias. When the guest has just unmapped such a page (a 64 KiB ring page
// between its unmap and its re-map), or Kyty watches it, that read faulted on the GPU thread: SIGBUS
// in UploadCopies (decommitted page, ry_r3) or a tracker re-entry exit (watched page, inside the
// upload callback). Here registered bytes with an alias are copied through it (as before), and every
// other byte is read with mach_vm_read_overwrite, which reports an unreadable page instead of
// faulting; such a page reads as zero (as a GPU read of unmapped memory gives nothing useful either).
namespace Common::GuestReadNoFault {

// The read granularity for unreadable bytes: the largest host page we run on (16 KiB).
constexpr uint64_t HostPage = 0x4000;

// [src, src + size) of this process to out; a page that is not mapped or not readable reads as
// zero. False when any byte read as zero that way.
inline bool CopyNoFault(uint8_t* out, const uint8_t* src, uint64_t size) noexcept {
	if (size == 0) {
		return true;
	}
#if defined(__APPLE__)
	mach_vm_size_t copied = 0;
	if (mach_vm_read_overwrite(mach_task_self(), reinterpret_cast<mach_vm_address_t>(src), size,
	                           reinterpret_cast<mach_vm_address_t>(out), &copied) == KERN_SUCCESS &&
	    copied == size) {
		return true;
	}
	// Partly unreadable: page by page.
	bool all = true;
	for (uint64_t done = 0; done < size;) {
		const auto at    = reinterpret_cast<uintptr_t>(src) + done;
		const auto bytes = std::min<uint64_t>(size - done, HostPage - (at & (HostPage - 1u)));
		copied           = 0;
		if (mach_vm_read_overwrite(mach_task_self(), at, bytes,
		                           reinterpret_cast<mach_vm_address_t>(out + done),
		                           &copied) != KERN_SUCCESS ||
		    copied != bytes) {
			std::memset(out + done, 0, bytes);
			all = false;
		}
		done += bytes;
	}
	return all;
#else
	std::memcpy(out, src, size);
	return true;
#endif
}

// [vaddr, vaddr + size) of guest memory (no overflow; caller checked): bytes of registered ranges
// with an alias through the alias, every other byte (not registered, or registered without an alias)
// from the guest view `view(address)` with CopyNoFault. Caller holds the map's shared guard, so no
// alias is freed while it is read. False when any byte read as zero.
template <typename View>
inline bool CopyUnlocked(const HostedRanges::Map& ranges, uint64_t vaddr, uint64_t size, uint8_t* out,
                         View&& view) noexcept {
	bool           all     = true;
	const uint64_t end     = vaddr + size;
	uint64_t       current = vaddr;
	auto           it      = ranges.upper_bound(vaddr);
	if (it != ranges.begin()) {
		--it;
	}
	while (current < end) {
		while (it != ranges.end() && it->first + it->second.size <= current) {
			++it;
		}
		if (it == ranges.end() || it->first > current) {
			const uint64_t stop = it == ranges.end() ? end : std::min(end, it->first);
			const bool     read = CopyNoFault(out + (current - vaddr), view(current), stop - current);
			all                 = all && read;
			current             = stop;
			continue;
		}
		const auto offset = current - it->first;
		const auto bytes  = std::min(end - current, it->second.size - offset);
		if (it->second.alias != nullptr) {
			std::memcpy(out + (current - vaddr), it->second.alias + offset, bytes);
		} else {
			const bool read = CopyNoFault(out + (current - vaddr), view(current), bytes);
			all             = all && read;
		}
		current += bytes;
		++it;
	}
	return all;
}

} // namespace Common::GuestReadNoFault

#endif // EMULATOR_SRC_KERNEL_GUESTREADNOFAULT_H_
