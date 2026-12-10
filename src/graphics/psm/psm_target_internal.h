#ifndef KYTY_GRAPHICS_PSM_TARGET_INTERNAL_H_
#define KYTY_GRAPHICS_PSM_TARGET_INTERNAL_H_

// Between psm_target.mm and psm_pass.mm (and their tests). Not for other packages.

#include "graphics/psm/psm_target.h"

namespace Libs::Graphics::Psm {

// MTLPixelFormat values (checked against Metal in psm_pass.mm).
inline constexpr uint32_t PixelDepth16Unorm = 250;
inline constexpr uint32_t PixelDepth32Float = 252;
inline constexpr uint32_t PixelStencil8     = 253;

// The target's metadata becomes known (its fills are watched from now on).
void RegisterMeta(const SurfaceMeta& meta, uint32_t slices);
[[nodiscard]] bool MetaClearPending(const SurfaceMeta& meta, uint32_t base_layer,
                                    uint32_t layer_count);
// Takes the pending clear of these slices: true once per fill.
bool TakeMetaClear(const SurfaceMeta& meta, uint32_t base_layer, uint32_t layer_count,
                   bool& word_known, uint32_t& word);
// The same for a colour target, decoded. False: no clear (or one with no decodable colour).
bool TakeColorClear(const ColorAttachment& color, double out[4]);

[[nodiscard]] bool AnyMetaClearPending();
// A pass that only takes the target's pending clear.
void ClearTarget(const ColorAttachment& color);

bool DecodeClearWords(Prospero::BufferFormat format, uint32_t word0, uint32_t word1, double out[4]);
bool DecodeDccCode(const SurfaceMeta& meta, Prospero::BufferFormat format, uint8_t code,
                   double out[4]);

TargetCounters& MutableTargetCounters();
void            ResetTargetStateForTests();

} // namespace Libs::Graphics::Psm

#endif // KYTY_GRAPHICS_PSM_TARGET_INTERNAL_H_
