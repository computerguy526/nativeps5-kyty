#pragma once

// nps5 ryrtfault2 KYTY_COPY_GUARD (default off, read once): bounds checks of the transfer commands
// the renderer records (CommandSink copyBuffer / copyBufferToImage / copyImageToBuffer, render.h),
// against the sizes of the buffers and images Kyty created (registered at creation: Buffer, tiler
// scratch, GraphicContext::CreateImage).
//   1 (report): each violation kind is printed with the region, the sizes and the recording
//   thread's backtrace
//     (first 16 per kind, then every power of two; "CopyGuard 10s" totals line); the command is
//     recorded unchanged.
//   2 (fix): also, a region whose buffer range overruns is dropped, and an image region that leaves
//   its mip
//     level only by its extent (BC blocks rounded up past a small mip) is clamped to the level.
//     Combined depth+stencil regions are reported only.
// Why: a GPU copy past its allocation writes other allocations' memory or faults (Metal API
// validation, PPSA34056 RT run rp2 12-08: 1,762,560 bytes copied into a 131,072-byte buffer).
// Rules: copyGuardLogic.h (pure, tested).

#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <vector>

namespace Libs::Graphics::CopyGuard {

// 0 off, 1 report, 2 fix.
[[nodiscard]] int         Mode() noexcept;
[[nodiscard]] inline bool Enabled() noexcept {
	return Mode() != 0;
}

// ryrtfault3 KYTY_COPY_SLICES=1 (default off; also on with KYTY_COPY_GUARD=2): vkCmdCopyImage
// regions between images of different formats / sample counts that span several slices (3D depth,
// 2D <-> 3D) are recorded as one region per slice. KosmicKrisp copies those through a temporary
// buffer sized for one slice and writes the other slices past it (copyGuardLogic.h
// ThroughBufferSlices). Only the image registry and the vkCmdCopyImage hook are installed for it.
[[nodiscard]] bool SlicesEnabled() noexcept;

// Registry (no-ops while off). A handle registered again replaces the old entry (Vulkan reuses
// handles).
void NoteBuffer(vk::Buffer buffer, uint64_t size) noexcept;
void ForgetBuffer(vk::Buffer buffer) noexcept;
void NoteImage(vk::Image image, const vk::ImageCreateInfo& info) noexcept;
void ForgetImage(vk::Image image) noexcept;

// Checks before recording. Return the regions to record: `regions` itself when nothing changes (or
// in report mode), else `storage` filled with the kept / clamped regions (possibly empty: record
// nothing). `via` names the check point in the report: "sink" (CommandSink, the encoding thread) or
// "vk" (the dispatcher hooks below).
[[nodiscard]] const vk::BufferImageCopy* BufferImage(bool to_image, vk::Buffer buffer,
                                                     vk::Image image, uint32_t& count,
                                                     const vk::BufferImageCopy*        regions,
                                                     std::vector<vk::BufferImageCopy>& storage,
                                                     const char* via = "sink") noexcept;
[[nodiscard]] const vk::BufferCopy*      BufferCopy(vk::Buffer source, vk::Buffer destination,
                                                    uint32_t& count, const vk::BufferCopy* regions,
                                                    std::vector<vk::BufferCopy>& storage,
                                                    const char*                  via = "sink") noexcept;

// Dispatcher hooks (VULKAN_HPP_DEFAULT_DISPATCHER, after device creation, like KYTY_CMD_GUARD):
// vkCreateBuffer / vkDestroyBuffer / vkCreateImage / vkDestroyImage feed the registry,
// vkCmdCopyBuffer / vkCmdCopyBufferToImage / vkCmdCopyImageToBuffer are checked ("vk"), so copies
// recorded on raw command-buffer handles (not through CommandSink) and buffers created outside
// Buffer / tiler scratch are covered too. With the CP recorder a CommandSink copy is checked twice
// (encode "sink" + replay "vk"); only a "vk" report without a "sink" twin is a raw-handle copy.
// vkCmdCopyImage is hooked too (ryrtfault3): "staging-slices" report (KYTY_COPY_GUARD >= 1) and the
// per-slice split (SlicesEnabled). With only KYTY_COPY_SLICES=1: vkCreateImage / vkDestroyImage +
// vkCmdCopyImage, nothing else.
void InstallHooks() noexcept;

} // namespace Libs::Graphics::CopyGuard
