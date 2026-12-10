#ifndef KYTY_GRAPHICS_PSM_DUMP_H_
#define KYTY_GRAPHICS_PSM_DUMP_H_

// psm (diagnosis): every render pass of one frame as small pictures.
//   NPS5_PSM_DUMP_PASSES=<n>[,<n>...]: the frames that begin after present n. Each colour/depth
//   attachment after each pass -> $KYTY_DUMP_DIR/p<present>_<pass>_<c0..c7|z>.bmp (640x360), and a
//   "[psm] dumppass" line with its format, size, load action and range of values.
// Local pictures of a run only; never part of a release.

#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>

namespace Libs::Graphics::Psm {

// psm_device: after creating a render encoder for `descriptor` / right after its endEncoding.
void DumpPassBegin(MTLRenderPassDescriptor* descriptor);
void DumpPassEnd(id<MTLCommandBuffer> cb);

// GPU time of one frame by pass and dispatch: NPS5_PSM_GPUPROF=<n>: the frame after present n, each
// dispatch in an encoder of its own, "[psm] gpuprof" lines (vertex / fragment / compute ms).
[[nodiscard]] bool ProfActive();
// psm_device: before a render encoder is made (adds the timestamp samples to its descriptor).
void ProfRender(MTLRenderPassDescriptor* descriptor);
// psm_device: the descriptor of the next compute encoder (ProfActive()).
MTLComputePassDescriptor* ProfCompute();
// psm_compute: the dispatch just encoded (its own encoder then ends).
void ProfDispatch(uint64_t hash, const uint32_t groups[3]);

} // namespace Libs::Graphics::Psm

#endif
#endif // KYTY_GRAPHICS_PSM_DUMP_H_
