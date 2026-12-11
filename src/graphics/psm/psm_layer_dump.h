#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_LAYER_DUMP_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_LAYER_DUMP_H_

// psmetal (checks only, off): the layers over the picture (the card, the box, the messages, the overlay: Core Animation, in no frame
// dump) saved as a picture on a grey ground, at the times NPS5_PSM_LAYER_DUMP_AT=<s>[,<s>...] (seconds after the first call), in
// KYTY_DUMP_DIR as layers_<n>_<s>s.png. It is the app's own layers drawn into a bitmap: nothing of the desktop.

#ifdef __OBJC__
#import <QuartzCore/QuartzCore.h>
namespace Libs::Graphics::Psm {
// Main thread, every tick of the card's timer; costs one flag read when the word is not set.
void LayerDumpTick(CAMetalLayer* over);
} // namespace Libs::Graphics::Psm
#endif

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_LAYER_DUMP_H_
