#ifndef KYTY_GRAPHICS_PSM_DUMP_H_
#define KYTY_GRAPHICS_PSM_DUMP_H_

// psm (diagnosis): every render pass of one frame as small pictures.
//   NPS5_PSM_DUMP_PASSES=<n>[,<n>...]: the frames that begin after present n. Each colour/depth
//   attachment after each pass -> $KYTY_DUMP_DIR/p<present>_<pass>_<c0..c7|z>.bmp (480x270), and a
//   "[psm] dumppass" line with its format, size, load action and range of values.
//   NPS5_PSM_DUMP_BUSY=<n>[,<n>...]: the same for the frame after the n-th one with 30 render passes or more (a
//   level's frames, however many presents the loading screen had). These frames have the cslog and drawlog lines too.
//   NPS5_PSM_DUMP_FRAME=<n>[,<n>...]: all of the above, and the passlog lines, for the frames that begin after present n.
//   NPS5_PSM_DUMP_FRAME_S=<s>[,<s>...]: the same for NPS5_PSM_DUMP_FRAME_BURST (2) frames on end, s seconds after the first
//   frame. NPS5_PSM_DUMP_COUNT=1: instead of each picture a "count" line over all its texels (NaN, infinite, >= 65000, largest).
//   NPS5_PSM_DUMP_IMAGES=<n>: at most n pictures a frame of images that kernels and draws store into; RG32Uint ones
//   also raw (.u32: 480x270 pairs of words), and depth and R32Float ones (.f32). <n> 0: every frame.
// Local pictures of a run only; never part of a release.

#ifdef __OBJC__
#import <Metal/Metal.h>

namespace Libs::Graphics::Psm {

// psm_device: after creating a render encoder for `descriptor` / right after its endEncoding.
void DumpPassBegin(MTLRenderPassDescriptor* descriptor);
void DumpPassEnd(id<MTLCommandBuffer> cb);
// What a picture of one level and slice (of a volume: plane) reads: a 2D texture, or a volume of one level; nil: no
// picture can be taken of it.
[[nodiscard]] id<MTLTexture> DumpView(id<MTLTexture> texture, uint32_t level, uint32_t slice);
// Whether the frame being recorded is one of NPS5_PSM_DUMP_BUSY (the recording thread).
[[nodiscard]] bool DumpBusy();
// NPS5_PSM_CAPTURE_AFTER_LEVEL: the frame drawn from now to the next present is dumped (as NPS5_PSM_DUMP_FRAME's), with
// a count line (NaN, infinite, huge) next to every picture.
void DumpArmFrame();
[[nodiscard]] bool DumpArmed();
// In an armed frame: pictures and counts of an image a dispatch reads (its first, middle and last level), once a frame.
void DumpReadImage(id<MTLTexture> view, uint64_t kernel, uint32_t slot);
// A draw of the open pass stores into it / a kernel just has.
void DumpDrawImage(id<MTLTexture> texture);
void DumpKernelImage(id<MTLTexture> texture, uint64_t kernel);
// A picture of it -> $KYTY_DUMP_DIR/<name>.bmp, whatever frame this is (the recording thread; ends the open encoder).
void DumpTexture(id<MTLTexture> texture, const char* name);
// (Tests.) The last count line's numbers.
struct DumpCount {
	uint32_t nan = 0, inf = 0, huge = 0;
	float    max = 0.0f;
};
[[nodiscard]] DumpCount LastDumpCount();
// NPS5_PSM_DUMP_NO_PASSES=1: a dumped frame without pictures of its passes (its lines, and NPS5_PSM_DUMP_TEXTURES, stay).
// NPS5_PSM_DUMP_TEXTURES=<n>: at most n textures that the draws of a dumped frame sample (not drawn ones), pictured after the
// frame (the first dumped frame's; levels from the first): $KYTY_DUMP_DIR/<name>.bmp and a "dumptexture" line.
void QueueTextureDump(id<MTLTexture> texture, const char* name);
void DumpTextureQueue(); // after the frame's last command buffer

} // namespace Libs::Graphics::Psm

#endif
#endif // KYTY_GRAPHICS_PSM_DUMP_H_
