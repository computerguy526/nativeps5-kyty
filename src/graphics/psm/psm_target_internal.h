#ifndef KYTY_GRAPHICS_PSM_TARGET_INTERNAL_H_
#define KYTY_GRAPHICS_PSM_TARGET_INTERNAL_H_

// Between psm_target.mm and psm_pass.mm (and their tests). Not for other packages.

#include <string>
#include "graphics/psm/psm_target.h"

namespace Libs::Graphics::Psm {

// MTLPixelFormat values (checked against Metal in psm_pass.mm).
inline constexpr uint32_t PixelDepth16Unorm = 250;
inline constexpr uint32_t PixelDepth32Float = 252;
inline constexpr uint32_t PixelStencil8     = 253;

// The target's metadata becomes known (its fills are watched from now on).
// past: fills from before it was known count (a target's first clear comes before its first bind).
void RegisterMeta(const SurfaceMeta& meta, uint32_t slices, bool past = true);
[[nodiscard]] bool MetaClearPending(const SurfaceMeta& meta, uint32_t base_layer,
                                    uint32_t layer_count);
// Takes the pending clear of these slices: true once per fill.
bool TakeMetaClear(const SurfaceMeta& meta, uint32_t base_layer, uint32_t layer_count,
                   bool& word_known, uint32_t& word);
// The same for a colour target, decoded. False: no clear (or one with no decodable colour).
bool TakeColorClear(const ColorAttachment& color, double out[4]);
// Whether the pending clear's key says the colour (0 or 1 in each channel), not the target's registers.
[[nodiscard]] bool MetaClearNamesColour(const SurfaceMeta& meta);

[[nodiscard]] bool AnyMetaClearPending();
// NPS5_PSM_CLEAR_LOG (psm_target.mm): after each frame / what is known of the images with this compression data.
void                      ClearLogFrame();
[[nodiscard]] std::string ClearLogImages(uint64_t meta);
// A pass that only takes the target's pending clear.
void ClearTarget(const ColorAttachment& color);

// A colour/depth/stencil surface is a target (surface fills look for targets inside their range).
void NoteTargetSurface(const SurfaceDesc& surface, uint32_t bytes_per_element);
// The GPU writes the image at `address` (draw or kernel): NPS5_PSM_FILL_SUPERSEDE / _ALIAS_WRITE_SUPERSEDES end the armed fills of other surfaces over
// that memory (the fill is no longer the last writer there); NPS5_PSM_META_DROP_COVERED drops stale HTILE ranges inside it.
// Returns how many fills ended.
uint32_t NoteImageWritten(uint64_t address, uint64_t size);
// Reads NPS5_PSM_META_SIZE_RULE / _META_DROP_COVERED / _ALIAS_WRITE_SUPERSEDES again (unit tests; read once otherwise).
void MetaRulesReload();
// ConsumeSurfaceFill armed a clear of this surface.
[[nodiscard]] bool SurfaceFillPending(uint64_t address);
// NPS5_PSM_META_OVER_FILL=1 (rayflick3 12-13, default off): when an image's compression data says "cleared" and a fill of
// its memory is armed too, the clear colour is what the image shows - a pass that takes both starts from the clear colour,
// and a sampled image whose clear is made loses the armed fill. The hardware reads such an image through the compression
// data: what the fill left in its memory is not seen. Off: the fill's word is made last and wins (one title: a 0,0,0,1
// layer turned 0,0,0,0 whenever its memory had an armed fill - dark frames).
// NPS5_PSM_META_KIND_KEEP=1 (default off): RegisterMeta keeps an armed clear when the range's kind changes and the last
// arming write's word clears for the new kind too (psm_metarules.h CoveredSlices).
[[nodiscard]] bool MetaKindKeep();
void               SetMetaKindKeepForTest(int on) noexcept; // 1 / 0; -1: the environment again
// NPS5_PSM_META_LAST_WRITE=1 (presentfix 12-13, default off): a write that touches a compression-data range without
// covering a slice of its present layout (the next image's own clear of its smaller data, in memory another image's larger
// data used the frame before) is remembered. When the range becomes that image's kind, the write decides: the older arm is
// not kept (META_KIND_KEEP would keep it, with the older write's word), and the write arms the new layout with its own
// word when that clears for the new kind. One title, one start layout: a layer's DCC clear code 0x40 (0,0,0,1) written
// into a range still typed HTILE was ignored and the layer was cleared with the frame heap's zero fill, (0,0,0,0): a
// black picture every second frame.
[[nodiscard]] bool MetaLastWrite();
void               SetMetaLastWriteForTest(int on) noexcept; // 1 / 0; -1: the environment again
[[nodiscard]] bool MetaOverFill();
// NPS5_PSM_TARGET_LIMITS (psm_texture_limits.h, default off).
[[nodiscard]] bool TargetLimits();
void               SetTargetLimitsForTest(int on) noexcept; // -1: read the environment again
void               NoteTargetLimit(uint64_t address, const char* what, uint32_t asked, uint32_t kept);
[[nodiscard]] uint32_t TargetLimitNotesForTest() noexcept;
void               SetMetaOverFillForTest(int on) noexcept; // 1 / 0; -1: the environment again
// Ends the armed surface fill at this base (its memory is taken instead). Returns whether there was one.
bool DropSurfaceFill(uint64_t address);
// Clears a single-sample colour texture with a fill word in a render pass of its own, in encoding order (after the fill
// dispatch that is already encoded). False when the format cannot take the word (the caller uploads instead).
bool ClearWithFillWord(id<MTLTexture> texture, uint64_t address, uint32_t word);
// Takes it: false when it does not cover this whole level-0 slice-0 attachment, or the word is no
// value of the format. Depth and stencil: out[0].
bool TakeSurfaceFill(const SurfaceDesc& surface, uint32_t pixel_format, uint32_t mip,
                     uint32_t base_layer, uint32_t layer_count, double out[4]);
bool DecodeFillWord(uint32_t pixel_format, uint32_t word, double out[4]);
#ifdef __OBJC__
// Makes a pending surface fill of this texture now (a pass that only clears).
void MaterializeSurfaceFill(id<MTLTexture> base);
// `texture` is an image that a T# with compression names: a fast clear of that compression data is made before its next
// use (NoteSampled), as for a target.
void NoteClearableImage(id<MTLTexture> texture, const ColorAttachment& color);
// It has none (any more).
void ForgetClearableImage(id<MTLTexture> texture);
// psm_texture: the GPU wrote this texture of the address.
void MarkImageWritten(uint64_t address, id<MTLTexture> texture);
// The same for the depth buffer at `address` (or the stencil with it): a pending fast clear (HTILE)
// or fill of it. depth: the surface's texture.
void MaterializeDepthClear(uint64_t address, id<MTLTexture> depth);
#endif

bool DecodeClearWords(Prospero::BufferFormat format, uint32_t word0, uint32_t word1, double out[4]);
bool DecodeDccCode(const SurfaceMeta& meta, Prospero::BufferFormat format, uint8_t code,
                   double out[4]);

// NPS5_PSM_SURF_LOG (psm_surflog.h, a diagnostic): whether this memory is logged in this frame (psm_texture.mm), and the
// metadata ranges over it with their state (psm_target.mm).
[[nodiscard]] bool SurfLogHits(uint64_t address, uint64_t size);
void               SurfLogMeta(const char* why, uint64_t address, uint64_t size);
void               SurfLogDumped(); // psm_device: this frame is saved as a picture

TargetCounters& MutableTargetCounters();
void            ResetTargetStateForTests();

} // namespace Libs::Graphics::Psm

#endif // KYTY_GRAPHICS_PSM_TARGET_INTERNAL_H_
