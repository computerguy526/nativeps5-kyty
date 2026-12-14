#ifndef KYTY_GRAPHICS_PSM_TARGET_H_
#define KYTY_GRAPHICS_PSM_TARGET_H_

// psm: CB/DB registers -> render targets of the direct Metal renderer: register decoding, fast
// clears (CMASK/DCC/HTILE), colour/depth block operations, the video-out source.
//
// Textures belong to psmtex (psm_texture.h): one private MTLTexture per guest surface, shared by
// targets, T#s and storage images (AcquireTarget/MarkTargetWritten/FindSurface). Depth and stencil
// planes are two textures (Depth32Float/Depth16Unorm at the Z base, Stencil8 at the stencil base).
//
// Flow of a draw (psmdraw; psm_pass.h has the encoder half):
//    if (ConsumeTargetOp(ctx)) return;        // fast-clear eliminate, resolve, depth copy: not a draw
//    PassInfo pass = BuildPass(ctx);          // registers only
//    if (pass.Empty()) return;
//    ... bind textures; for every TextureRef with .target: NoteSampled(ref.base) ...
//    const ActivePass& active = BeginOrContinue(pass);
//    pipeline key from active.formats, NOT pass.formats: an open pass may hold more attachments
//    than this draw uses (pass merging) - use active.WriteMask(pass, slot) as the write mask.
//    ... encode ...  NoteDrawEncoded(pass);
//
// All functions: the recording (GPU) thread unless noted.

#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/psm/psm_texture.h"

#include <array>
#include <cstdint>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Libs::Graphics::HW {
class Context;
struct RenderTarget;
} // namespace Libs::Graphics::HW

namespace Libs::Graphics::Psm {

inline constexpr uint32_t MaxColorTargets = 8;

// --- what the registers say about a draw's attachments -------------------------------------------

enum class MetaKind : uint8_t { None, Cmask, Dcc, Htile };

struct SurfaceMeta {
	MetaKind kind    = MetaKind::None;
	uint64_t address = 0;
	uint64_t size    = 0;
	uint32_t clear_word0 = 0;
	uint32_t clear_word1 = 0;
	bool     dcc_alpha_msb      = false;
	bool     stencil_compressed = false; // HTILE also holds the stencil state
};

struct ColorAttachment {
	bool        bound = false;
	SurfaceDesc surface; // psm_texture.h
	uint32_t    pixel_format      = 0; // MTLPixelFormat
	uint32_t    bytes_per_element = 0;
	SurfaceMeta meta;
	uint32_t    mip         = 0;
	uint32_t    base_layer  = 0;
	uint32_t    layer_count = 1;
	// Register write mask (CB_TARGET_MASK nibble) in the order of the texture's components.
	uint8_t     write_mask = 0;
	// Goes into the pixel shader's input info (logical export component -> texture component).
	Prospero::ColorComponentMapping export_mapping;
};

struct DepthAttachment {
	bool        bound       = false;
	bool        has_stencil = false;
	SurfaceDesc surface; // the depth plane
	SurfaceDesc stencil; // the stencil plane (has_stencil)
	uint32_t    pixel_format      = 0;
	uint32_t    bytes_per_element = 0;
	SurfaceMeta meta;
	uint32_t    base_layer  = 0;
	uint32_t    layer_count = 1;
	bool        depth_write   = false; // the draw may write depth
	bool        stencil_write = false;
	bool        depth_clear   = false; // DB_RENDER_CONTROL.DEPTH_CLEAR_ENABLE
	bool        stencil_clear = false;
	float       depth_clear_value   = 0.0f;
	uint8_t     stencil_clear_value = 0;
};

// Everything of a pass that a pipeline state depends on.
struct TargetFormats {
	std::array<uint32_t, MaxColorTargets>                        color {}; // MTLPixelFormat
	std::array<Prospero::ColorComponentMapping, MaxColorTargets> export_mapping {};
	uint32_t depth   = 0; // MTLPixelFormat, 0: no depth attachment
	uint32_t stencil = 0;
	uint8_t  samples = 1;
	uint8_t  layered = 0; // renderTargetArrayLength > 1

	bool operator==(const TargetFormats&) const = default;
	[[nodiscard]] uint64_t Hash() const;
};

struct PassInfo {
	std::array<ColorAttachment, MaxColorTargets> color;
	DepthAttachment                              depth;
	uint32_t      width      = 0; // render area
	uint32_t      height     = 0;
	uint32_t      layers     = 1;
	uint32_t      color_mask = 0; // bound slots
	TargetFormats formats;
	// Set by psmdraw when the draw certainly covers every pixel of its colour targets: a pass it
	// begins does not load them. FullOverwriteState(ctx, pass) && a rect list (or a 3-vertex
	// triangle) without vertex buffers.
	bool          full_overwrite = false;
	// No colour or depth target, but a pixel shader that writes memory (UseNoTargets): the pass
	// has an area and no attachments.
	bool          no_targets = false;
	// A register state no target can be made for: the draw is left out (counted, logged once).
	const char*   unsupported = nullptr;

	// Nothing to draw into.
	[[nodiscard]] bool Empty() const {
		return unsupported != nullptr || (color_mask == 0 && !depth.bound && !no_targets);
	}
};

// Registers only: no Metal, no cache, unit tested on the CPU (tests/psm/psm_target_test.mm).
void BuildPass(const HW::Context& ctx, PassInfo& pass);
[[nodiscard]] inline PassInfo BuildPass(const HW::Context& ctx) {
	PassInfo pass;
	BuildPass(ctx, pass);
	return pass;
}

// psmdraw, once it has the pixel shader's program (none or inactive: slots = 0): keeps only the
// colour slots the program really exports to (its Mrt outputs' locations). Call it before
// FullOverwriteState and BeginOrContinue, then test Empty() again.
void LimitColorSlots(PassInfo& pass, uint32_t slots);

// psmdraw, for a pass that is Empty() without being unsupported, when the draw's pixel program
// writes memory (storage buffers, images or addresses): makes it a pass without attachments over
// the draw's scissors and viewport; no pipeline colour/depth formats, one sample. True: no longer
// Empty(). NPS5_PSM_NO_TARGETS=0: always false (such draws are left out).
bool UseNoTargets(const HW::Context& ctx, PassInfo& pass);

// The register half of PassInfo::full_overwrite: no blending, every component written, no kill, no
// depth/stencil rejection, viewport and scissors over the whole target.
[[nodiscard]] bool FullOverwriteState(const HW::Context& ctx, const PassInfo& pass);

// The draw packets that run a colour/depth block operation instead of drawing
// (CB_COLOR_CONTROL.MODE eliminate fast clear, resolve, decompress; DB copies). True: handled (or
// deliberately ignored), the caller must not draw.
bool ConsumeTargetOp(const HW::Context& ctx);

// --- metadata (fast clears) ----------------------------------------------------------------------

// psmsync: a DMA fill, or a dispatch with a writable buffer over [address, +size), is about to run.
// word_known: every dword written is `word` (DMA_DATA fill, a fill shader's constant). A range that
// holds a target's CMASK/DCC/HTILE arms that target's fast clear: its next pass loads with Clear.
// A fill of a small range with a known word, by a kernel or a DMA (recorded, perhaps not run yet).
void NoteSmallFill(uint64_t address, uint64_t size, uint32_t word);
// The word of the newest one that touches the range. False: none does, or it does not cover it.
[[nodiscard]] bool LastMetadataFill(uint64_t address, uint64_t size, uint32_t& word);
void NoteMetadataWrite(uint64_t address, uint64_t size, bool word_known, uint32_t word);
// A masked copy (psm_maskcopy.h) to [address, +size) is recorded, element i from 32-bit element i & mask at source: each piece
// of metadata in it gets the word that the source holds for it (mixed: no clear). A piece whose source is not one run, or
// cannot be read, keeps its state. Returns the pieces noted.
uint32_t NoteMetadataCopy(uint64_t address, uint64_t size, uint64_t source, uint32_t mask);
// psmsync: a dispatch or DMA proven to write `word` to every dword of [address, +size) is about to
// run. A live surface whose memory it covers is cleared instead (its next pass loads with Clear;
// anything that samples it before gets the clear first, through NoteSampled). True: the range is
// exactly that surface, do not run the fill. False: run it (surfaces it covers are armed all the
// same). NPS5_PSM_FILL_CLEAR=0: always false, nothing armed; =2: arms, but always false.
bool ConsumeSurfaceFill(uint64_t address, uint64_t size, uint32_t word);
// Whether the range touches the metadata of a known target (a cheap test; any dispatch may ask).
[[nodiscard]] bool IsMetadataRange(uint64_t address, uint64_t size);
// NPS5_PSM_HTILE_EXPAND=1 (psm_htile_expand.h): a draw wrote depth or stencil of the target this HTILE belongs to.
void NoteHtileDrawn(const SurfaceMeta& meta);
// A dispatch is about to bind [address, +size): HTILEs there that draws wrote since their last game write get the
// expanded word first (on the GPU, before the dispatch). Returns how many.
uint32_t ExpandHtileBeforeUse(uint64_t address, uint64_t size);
[[nodiscard]] bool     HtileExpandOn();
[[nodiscard]] uint64_t HtileExpands();

#ifdef __OBJC__
// A draw or dispatch about to be encoded samples this texture (TextureRef::base; before its
// encoder is asked for): makes a pending fast clear of it, and ends the open pass when it is one of
// the pass's attachments and the pass has written it (feedback loop), so the sample sees the
// writes.
void NoteSampled(id<MTLTexture> base);

// psmlead, at a flip: the texture with the contents of video-out buffer `address`. nil: never
// rendered to (GetTexture with a T# of the buffer uploads it from guest memory instead).
id<MTLTexture> FindFlipSource(uint64_t address, uint32_t width, uint32_t height);
#endif

// --- counters (totals since start; the perf line takes differences) ------------------------------

struct TargetCounters {
	uint64_t meta_clears = 0, meta_writes = 0, eliminates = 0, resolves = 0, depth_copies = 0,
	         unsupported = 0, feedback_breaks = 0, flip_misses = 0, sampled_clears = 0,
	         fills_consumed = 0, fills_armed = 0, fill_clears = 0,
	         meta_over_fill = 0, // NPS5_PSM_META_OVER_FILL: armed memory fills that gave way to a compression-data clear
	         meta_last_write = 0, // NPS5_PSM_META_LAST_WRITE: layouts armed by a write that only touched the layout before
	         meta_kind_kept = 0; // NPS5_PSM_META_KIND_KEEP: armed clears kept when a range's memory became another kind's
	uint64_t fill_rules = 0;     // v2ray NPS5_PSM_FILL_SIZE_RULE / _FILL_WRITE_SUPERSEDES: arms refused or ended
};
[[nodiscard]] TargetCounters GetTargetCounters();

} // namespace Libs::Graphics::Psm

#endif // KYTY_GRAPHICS_PSM_TARGET_H_
