#ifndef KYTY_GRAPHICS_PSM_TARGET_H_
#define KYTY_GRAPHICS_PSM_TARGET_H_

// psm: CB/DB registers -> render targets, and the cache of GPU-written surfaces (colour and depth
// targets, storage images) of the direct Metal renderer.
//
// Ownership of textures:
//  - every guest image the GPU WRITES (colour/depth target, storage image) is a texture of the
//    TARGET CACHE below, found by guest address. psmtex keeps only read-only (CPU-filled)
//    textures of its own. A T# is resolved as: FindSurface() first; on a miss, psmtex's cache.
//  - psmtex installs SurfaceHooks (how to upload guest bytes into a texture); none: the target
//    starts cleared to zero.
//
// Flow of a draw (psmdraw, psm_pass.h has the encoder half):
//    if (ConsumeTargetOp(ctx)) return;        // fast-clear eliminate, resolve, depth copy: not a draw
//    PassInfo pass = BuildPass(ctx);          // registers only
//    if (pass.Empty()) return;
//    ... bind textures (psmtex -> FindSurface; NoteSampled tells a feedback loop) ...
//    const ActivePass& active = BeginOrContinue(pass);
//    pipeline key from active.formats, NOT pass.formats: an open pass may hold more attachments
//    than this draw uses (pass merging) - use active.WriteMask(pass, slot) as the write mask.
//
// All functions: the recording (GPU) thread unless noted.

#include "graphics/guest_gpu/gpu_defs.h"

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

// Numeric values are MTLPixelFormat's (this header is also included by plain C++).
using PixelFormat = uint32_t;

// --- one guest surface ---------------------------------------------------------------------------

struct SurfaceDesc {
	uint64_t address = 0; // guest base (colour or depth plane)
	uint64_t size    = 0; // bytes of the tiled/linear surface, all layers
	uint32_t width   = 0;
	uint32_t height  = 0;
	uint32_t depth   = 1; // 3D only
	uint32_t layers  = 1;
	uint32_t levels  = 1;
	uint32_t samples = 1;
	uint32_t pitch   = 0; // elements
	uint32_t bytes_per_element = 0;
	Prospero::TileMode     tile_mode    = Prospero::TileMode::kLinear;
	Prospero::BufferFormat guest_format = Prospero::BufferFormat::kInvalid;
	PixelFormat            format       = 0;
	bool volume      = false;
	bool is_depth    = false;
	bool has_stencil = false;
	// Depth targets: the stencil plane.
	uint64_t stencil_address = 0;
	uint64_t stencil_size    = 0;

	[[nodiscard]] bool Valid() const { return address != 0 && width != 0 && format != 0; }
	// The same texture can serve both.
	[[nodiscard]] bool SameTexture(const SurfaceDesc& o) const {
		return address == o.address && width == o.width && height == o.height &&
		       depth == o.depth && samples == o.samples && format == o.format &&
		       volume == o.volume && tile_mode == o.tile_mode;
	}
};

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

// --- what the registers say about a draw's attachments -------------------------------------------

struct ColorAttachment {
	bool        bound = false;
	SurfaceDesc surface;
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
	bool        bound = false;
	SurfaceDesc surface;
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
	std::array<PixelFormat, MaxColorTargets>                     color {};
	std::array<Prospero::ColorComponentMapping, MaxColorTargets> export_mapping {};
	PixelFormat depth   = 0;
	PixelFormat stencil = 0;
	uint8_t     samples = 1;
	uint8_t     layered = 0; // renderTargetArrayLength > 1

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
	// A register state no target can be made for: the draw is left out (counted, logged once).
	const char*   unsupported = nullptr;

	[[nodiscard]] bool Empty() const { return unsupported != nullptr || (color_mask == 0 && !depth.bound); }
};

// Registers only: no Metal, no cache, unit tested on the CPU (tests/psm/psmTargetTests.mm).
// shader_mask: CB_SHADER_MASK & the exports the pixel shader really has (psmdraw; a slot with no
// export is still attached when the registers write it). default: every component.
void BuildPass(const HW::Context& ctx, PassInfo& pass);
[[nodiscard]] inline PassInfo BuildPass(const HW::Context& ctx) {
	PassInfo pass;
	BuildPass(ctx, pass);
	return pass;
}

// Colour target format: 0 when there is none. `mapping` as in ColorAttachment::export_mapping.
PixelFormat ColorTargetFormat(Prospero::ChannelLayout layout, Prospero::ChannelType type,
                              Prospero::ChannelOrder order, Prospero::BufferFormat& guest_format,
                              Prospero::ColorComponentMapping& mapping);
// Depth target format (Depth32Float, Depth16Unorm, Depth32Float_Stencil8).
PixelFormat DepthTargetFormat(Prospero::DepthFormat format, bool has_stencil);

// The draw packets that run a colour/depth block operation instead of drawing
// (CB_COLOR_CONTROL.MODE eliminate fast clear, resolve, decompress; DB copies). True: handled (or
// deliberately ignored), the caller must not draw.
bool ConsumeTargetOp(const HW::Context& ctx);

// --- metadata (fast clears) ----------------------------------------------------------------------

// psmsync: a DMA fill, or a dispatch with a writable buffer over [address, +size), is about to run.
// word_known: every dword written is `word` (DMA_DATA fill, a fill shader's constant). A range that
// holds a target's CMASK/DCC/HTILE arms that target's fast clear: its next pass loads with Clear.
void NoteMetadataWrite(uint64_t address, uint64_t size, bool word_known, uint32_t word);
// Whether the range touches the metadata of a known target (a cheap test; any dispatch may ask).
[[nodiscard]] bool IsMetadataRange(uint64_t address, uint64_t size);

// --- the cache of GPU-written surfaces -----------------------------------------------------------

struct SurfaceRef {
	SurfaceDesc desc;
	uint64_t    id             = 0; // unique per texture
	uint64_t    content_serial = 0; // grows with every GPU write
	bool        gpu_written    = false; // holds newer bytes than guest memory
	bool        attached       = false; // an attachment of the open render pass
	bool        sample_stencil = false; // FindSurface matched the stencil plane of a depth target
#ifdef __OBJC__
	id<MTLTexture> texture = nil;
#endif
};

enum class SurfaceUse : uint8_t {
	Sampled, // T# read: only a surface whose contents are on the GPU
	Storage, // writable image: created when missing
	Target,
};

// psmtex, for a T#: the GPU-written surface at desc.address whose texture can be read as the T#
// describes (same address, compatible extent and element size; the format may differ: make a view,
// which needs no PixelFormatView usage for sRGB <-> linear or swizzle-only views; any other view
// asks EnsureViewable()). False: not a GPU surface, use the texture cache.
bool FindSurface(const SurfaceDesc& desc, SurfaceRef& out);
// psmtex, for a storage image (and BeginOrContinue for targets): finds or creates. The initial
// contents come from guest memory through SurfaceHooks::upload.
bool AcquireSurface(const SurfaceDesc& desc, SurfaceUse use, SurfaceRef& out);
// The surface needs a view of another pixel format than sRGB/linear: recreated with PixelFormatView
// once (contents copied, counted). Updates `ref`.
bool EnsureViewable(SurfaceRef& ref);
// The GPU wrote it outside a render pass (storage image, copy).
void NoteSurfaceWritten(uint64_t id);
// A draw about to be encoded samples this surface: ends the open pass when the surface is one of
// its attachments that the pass has written (feedback loop), so the sample sees the writes.
// `draw_writes`: ... unless this same draw only tests it (read-only depth).
void NoteSampled(uint64_t id);

// Guest memory [address, +size) changed under the surfaces (CPU write seen by psmmem, buffer write
// by a dispatch/DMA seen by psmsync): the next use of a surface there uploads again.
void InvalidateSurfaces(uint64_t address, uint64_t size);
// The guest range is unmapped: its surfaces are dropped (textures released at the current tick).
void DropSurfaces(uint64_t address, uint64_t size);

// psmlead, at a flip: the texture with the contents of video-out buffer `address`, whatever its
// format. False: never rendered to (upload from guest memory instead, AcquireSurface(Sampled)).
bool FindFlipSource(uint64_t address, uint32_t width, uint32_t height, SurfaceRef& out);

#ifdef __OBJC__
struct SurfaceHooks {
	// psmtex: detile/copy guest bytes of `desc` into `texture` (recorded on the open command
	// buffer, before later work). False: not possible (the target starts cleared).
	bool (*upload)(const SurfaceDesc& desc, id<MTLTexture> texture) = nullptr;
	// psmmem: whether guest bytes of the range hold data worth loading into a new target (the CPU
	// wrote them last). nullptr: never for targets, always for storage images.
	bool (*guest_has_data)(uint64_t address, uint64_t size) = nullptr;
	// psmtex: a texture it may hold views of is gone or replaced.
	void (*retired)(uint64_t surface_id) = nullptr;
};
void SetSurfaceHooks(const SurfaceHooks& hooks);
#endif

// --- counters (totals since start; the perf line takes differences) ------------------------------

struct TargetCounters {
	uint64_t surfaces_created = 0, surfaces_retired = 0, uploads = 0, reinterprets = 0,
	         format_views = 0, meta_clears = 0, resolves = 0, unsupported = 0, feedback_breaks = 0,
	         bytes_live = 0;
};
[[nodiscard]] TargetCounters GetTargetCounters();

} // namespace Libs::Graphics::Psm

#endif // KYTY_GRAPHICS_PSM_TARGET_H_
