#ifndef KYTY_GRAPHICS_PSM_PTRCAP_H_
#define KYTY_GRAPHICS_PSM_PTRCAP_H_

// psm (diagnosis, local): NPS5_PSM_PTRCAP=<dir> captures the inputs of the kernels that read guest pointers for one frame, for
// tests/psm/val/ptr_ab.mm (keel-gmem design 5.3). Off unless the word is set; the cost when set but not armed is one relaxed load
// a dispatch and one stat a flip.
//   Arm: create <dir>/ARM (or PtrCap::Arm(), for a key handler). The NEXT frame is captured: for each dispatch whose module
//   reads the BDA page table (up to NPS5_PSM_PTRCAP_PER_KERNEL = 4 a kernel, 256 in all): the argument block, the push block,
//   the group counts. At the end of that frame: the page image of every page of the pointer table (zero pages dropped, at most
//   NPS5_PSM_PTRCAP_MAXMB = 3072 MiB of them) -> <dir>/ptrcap_<n>.ptrcap (psm_ptrcap_format.h).
//   Also set NPS5_PSM_MSL_DUMP=<dir> in the same run: the replay reads the kernels' MSL texts from it.
// The image is taken at the end of the frame, so a dispatch sees slightly newer bytes than it did in the game: for timing that is
// the same traversal work; for exactness both texts read the same image. Game data: local files only, never in git.

#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::Psm {
struct ShaderModule;
struct StageBindings;
} // namespace Libs::Graphics::Psm

namespace Libs::Graphics::Psm::PtrCap {

// The word is set (read once).
[[nodiscard]] bool Enabled() noexcept;
// A frame is being captured (one relaxed load).
[[nodiscard]] bool Capturing() noexcept;
// Captures the next frame. Any thread. False when not enabled or a capture is under way.
bool Arm() noexcept;

// psm_compute: for a dispatch about to be encoded (bindings resolved, push packed). push: PushData::DwordCount dwords or null.
void OnDispatch(const ShaderModule& module, const StageBindings& bindings, const uint32_t groups[3], const uint32_t threads[3],
                const uint32_t* push, uint32_t push_dwords) noexcept;
// psm_memory FrameEnd: ends an armed capture / starts the armed one.
void OnFlip() noexcept;

} // namespace Libs::Graphics::Psm::PtrCap

#endif
