#ifndef KYTY_GRAPHICS_PSM_PSM_KERNEL_WAIT_H_
#define KYTY_GRAPHICS_PSM_PSM_KERNEL_WAIT_H_

// How long a compute dispatch waits for a kernel that Metal is still building (psm_compute.mm WaitKernel).
// NPS5_PSM_RT_NOWAIT=1 (default off): a ray kernel (a program with BVH instructions) is not waited for at all: the dispatch
// is left out while the kernel keeps building in the background, and the dispatches after it run once it is ready. Without
// it such a dispatch waits up to 30 s, and a title whose ray kernels take minutes to build (Metal's compiler on 600k-word
// software-RT modules) freezes in 30 s steps. What a ray kernel writes is ray results for later shading passes (pictures),
// so leaving it out costs those effects until the kernel is built. Pure; tests: tests/psm/psm_kernel_wait_test.cpp.

#include <cstdint>

namespace Libs::Graphics::Psm::KernelWait {

// What a dispatch waits for an unbuilt kernel at most (Metal's compiler is gone after this).
inline constexpr uint64_t LongestNs = 30'000'000'000ull;

// The word is on only as "1...".
[[nodiscard]] constexpr bool ParseRayNoWait(const char* value) {
	return value != nullptr && value[0] == '1';
}

// The wait limit in ns: 0 for a ray kernel under NPS5_PSM_RT_NOWAIT; the frame's remaining budget for a dispatch the frame
// can do without (picture-only, NPS5_PSM_COMPUTE_SKIP); else LongestNs.
[[nodiscard]] constexpr uint64_t LimitNs(bool may_leave_out, uint64_t budget_remaining_ns, bool ray_kernel, bool ray_nowait) {
	if (ray_kernel && ray_nowait) {
		return 0;
	}
	return may_leave_out ? budget_remaining_ns : LongestNs;
}

} // namespace Libs::Graphics::Psm::KernelWait

#endif // KYTY_GRAPHICS_PSM_PSM_KERNEL_WAIT_H_
