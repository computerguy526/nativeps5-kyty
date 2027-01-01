#ifndef KYTY_GRAPHICS_PSM_PSM_DEVICE_H_
#define KYTY_GRAPHICS_PSM_PSM_DEVICE_H_

// psmetal: device, queue, the ONE open command buffer and its encoders, commit, present.
// Recording thread only unless noted. Objective-C++ parts under __OBJC__.
//
// Encoder rules: at most one encoder is open. RenderEncoder is opened by psm_pass through
// BeginRenderPass(); ComputeEncoder()/BlitEncoder() end any other encoder (a render pass ends via
// Psm::EndPass) and open or continue their own. Commit() ends all, calls psmtex CommitUploads(),
// Psm::Sync::OnCommit(cb), commits, and the next CommandBuffer() call opens a new one
// (-> psmtex BeginCommandBuffer(cb)).

#include "graphics/psm/psm.h"

#ifdef __OBJC__
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#endif

namespace Libs::Graphics::Psm {

// Start/stop (seam). InitDevice creates the device/queue and initialises the packages.
void InitDevice();
void ShutdownDevice();
[[nodiscard]] bool DeviceReady() noexcept;
// Whether the GPU has 64-bit min/max atomics on buffers and RG32Uint textures (Apple9 and later).
// Also before InitDevice.
[[nodiscard]] bool HasAtomic64() noexcept;

// Ends every open encoder (render pass included).
void EndEncoders();
// Commits the open command buffer if there is one (cause: static string for the log/stats).
// Returns the tick it carries (Psm::Sync), 0 when nothing was open.
uint64_t Commit(const char* cause);
[[nodiscard]] bool CommandBufferOpen() noexcept;

// NPS5_PSM_PASS_COMMIT frames (psm_device.mm): psm_compute calls NoteDispatch before it asks for the
// encoder and EndDispatch after the dispatch, so each one has a command buffer of its own.
[[nodiscard]] bool PassTimesWanted() noexcept;
void               NoteDispatch(const char* what);
void               EndDispatch();

// Flip: shows the guest display buffer (seam, from the EOP flip path). width/height of the buffer.
// hdr: it holds HDR10 (PQ), converted for the SDR window unless KYTY_HDR_TO_SDR=0.
void PresentGuestBuffer(uint64_t address, uint32_t width, uint32_t height, uint32_t pitch,
                        uint32_t guest_format, bool swap_red_blue = false, bool hdr = false);

#ifdef __OBJC__
[[nodiscard]] id<MTLDevice>       Device() noexcept;       // any thread
[[nodiscard]] id<MTLCommandQueue> Queue() noexcept;        // any thread
// The open command buffer (opened on demand).
[[nodiscard]] id<MTLCommandBuffer> CommandBuffer();
// psm_pass: begins a render encoder (ends any other encoder first) / ends it.
id<MTLRenderCommandEncoder>          BeginRenderPass(MTLRenderPassDescriptor* descriptor);
// The next BeginRenderPass does not encode the held dispatches first (NPS5_PSM_HOLD_ACROSS; psm_sync.h).
void                                 KeepHeldForNextPass() noexcept;
void                                 EndRenderPass();
[[nodiscard]] id<MTLRenderCommandEncoder> RenderEncoder() noexcept; // nil: none open
[[nodiscard]] id<MTLComputeCommandEncoder> ComputeEncoder();
// The compute encoder that is open now, nil: none (opens nothing; KYTY_DISPATCH_MERGE encodes a held run into it).
[[nodiscard]] id<MTLComputeCommandEncoder> OpenComputeEncoder() noexcept;
[[nodiscard]] id<MTLBlitCommandEncoder>    BlitEncoder();
// The window's layer (nil before the window exists).
[[nodiscard]] CAMetalLayer* Layer() noexcept;
// Presents `texture` (any size/format; scaled with a blit pass) at the end of the open command
// buffer and commits it.
void PresentTexture(id<MTLTexture> texture);
#endif

} // namespace Libs::Graphics::Psm

#endif // KYTY_GRAPHICS_PSM_PSM_DEVICE_H_
